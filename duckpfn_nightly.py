#!/usr/bin/env python3
"""duckpfn_nightly.py — Production DuckDB -> TabPFN-4 Nightly Batch Scoring CLI.

Switch-on-tomorrow workflow:
  1. `fit-cache`   : Stream up to 4M rows from Parquet/CSV via DuckDB -> fit TabPFN-4 KV-cache -> save <1 KB pointer JSON.
  2. `score-batch` : Load persisted KV-cache pointer -> stream new nightly batch via DuckDB -> score in ~7-9s -> write Parquet alerts.
  3. `cost-check`  : Zero-token pre-flight budget audit via `tabpfn_client.estimate_cost()` (cache-build aware).

Zero API tokens are spent unless `--execute` is explicitly passed (dry-run by default).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent


def init_tabpfn(env_file: Path | None = None) -> None:
    """Load TABPFN_TOKEN from .env or environment without ever printing or logging it."""
    if env_file and env_file.exists():
        load_dotenv(env_file)
    elif (PROJECT_ROOT / ".env").exists():
        load_dotenv(PROJECT_ROOT / ".env")
    if not os.environ.get("TABPFN_TOKEN"):
        raise RuntimeError(
            "TABPFN_TOKEN not found. Export TABPFN_TOKEN or place it in .env (never commit it)."
        )
    import tabpfn_client

    tabpfn_client.init()


def parse_used_credits(usage_str: str) -> int:
    m = re.search(r"used\s+([\d,]+)\s+of", usage_str)
    if not m:
        raise RuntimeError(f"Could not parse usage string: {usage_str}")
    return int(m.group(1).replace(",", ""))


def query_duckdb(input_path: Path, sql: str | None, limit: int | None, mem_limit: str) -> tuple[pd.DataFrame, float]:
    """Run out-of-core DuckDB SQL over Parquet or CSV and return (DataFrame, elapsed_s)."""
    t0 = time.perf_counter()
    con = duckdb.connect()
    con.execute(f"SET memory_limit = '{mem_limit}';")
    if sql:
        query = sql.replace("{input}", input_path.as_posix())
    else:
        reader = "read_parquet" if input_path.suffix.lower() == ".parquet" else "read_csv_auto"
        lim_clause = f" LIMIT {int(limit)}" if limit else ""
        query = f"SELECT * FROM {reader}('{input_path.as_posix()}'){lim_clause}"
    df = con.execute(query).df()
    con.close()
    return df, round(time.perf_counter() - t0, 3)


def estimate_tokens_exact(
    n_train: int,
    n_test: int,
    n_cols: int,
    model_version: str = "v4",
    n_estimators: int = 4,
    mode: str = "cache_reuse",
) -> dict[str, int]:
    """Zero-token quote accounting for live TabPFN-4 cache-build + cache_predict billing."""
    from tabpfn_client import estimate_cost

    x_tr = np.broadcast_to(np.zeros((1, 1), dtype=np.float32), (n_train, n_cols))
    x_te = np.broadcast_to(np.zeros((1, 1), dtype=np.float32), (n_test, n_cols))
    q_std = int(
        estimate_cost(x_tr, x_te, model_version=model_version, operation="predict", n_estimators=n_estimators).estimated_cost
    )
    q_kv = int(
        estimate_cost(x_tr, x_te, model_version=model_version, operation="cache_predict", n_estimators=n_estimators).estimated_cost
    )
    if mode == "fit_cache":
        return {"fit_cache_build_est": q_std, "first_batch_predict_est": q_kv, "total_est": q_std + q_kv}
    if mode == "cache_reuse":
        return {"fit_cache_build_est": 0, "batch_predict_est": q_kv, "total_est": q_kv}
    return {"fit_cache_build_est": 0, "predict_est": q_std, "total_est": q_std}


def cmd_cost_check(args: argparse.Namespace) -> None:
    init_tabpfn(args.env_file)
    from tabpfn_client import get_api_usage

    quote = estimate_tokens_exact(
        n_train=args.train_rows,
        n_test=args.test_rows,
        n_cols=args.n_cols,
        model_version=args.model_version,
        n_estimators=args.n_estimators,
        mode=args.mode,
    )
    report = {
        "api_usage": get_api_usage(),
        "inputs": {
            "train_rows": args.train_rows,
            "test_rows": args.test_rows,
            "n_cols": args.n_cols,
            "model_version": args.model_version,
            "n_estimators": args.n_estimators,
            "mode": args.mode,
        },
        "estimate": quote,
    }
    print(json.dumps(report, indent=2))


def cmd_fit_cache(args: argparse.Namespace) -> None:
    df, etl_s = query_duckdb(args.train_input, args.sql, args.limit, args.duckdb_mem)
    if args.target_col not in df.columns:
        raise ValueError(f"Target column '{args.target_col}' not found in columns: {list(df.columns)}")
    feature_cols = [c for c in df.columns if c != args.target_col and c not in (args.drop_cols or [])]
    X_train = df[feature_cols]
    y_train = df[args.target_col].to_numpy()

    init_tabpfn(args.env_file)
    from tabpfn_client import TabPFNClassifier, TabPFNRegressor, get_api_usage

    quote = estimate_tokens_exact(
        len(X_train), args.expected_batch_rows, X_train.shape[1], "v4", args.n_estimators, mode="fit_cache"
    )
    print(
        f"DuckDB loaded {len(X_train):,} train rows x {X_train.shape[1]} features in {etl_s:.2f}s.\n"
        f"Estimated cache-build tokens: ~{quote['fit_cache_build_est']:,} "
        f"(subsequent {args.expected_batch_rows:,}-row batches: ~{quote['first_batch_predict_est']:,} each)."
    )

    if not args.execute:
        print("[DRY-RUN] Re-run with --execute to upload and build the TabPFN-4 KV-cache (0 tokens spent).")
        return

    if args.max_tokens and quote["fit_cache_build_est"] > args.max_tokens:
        raise RuntimeError(
            f"Budget guard blocked fit: est {quote['fit_cache_build_est']:,} > --max-tokens {args.max_tokens:,}"
        )

    if args.cold_timing:
        os.environ["TABPFN_CLIENT_DEDUP_DATASETS"] = "false"

    used_before = parse_used_credits(get_api_usage())
    cls = TabPFNClassifier if args.task == "classification" else TabPFNRegressor
    model = cls(model_path="v4_default", n_estimators=args.n_estimators, fit_mode="fit_with_cache")

    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    fit_s = round(time.perf_counter() - t0, 3)

    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(args.model_out)
    used_after = parse_used_credits(get_api_usage())

    ledger = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "action": "fit_cache",
        "task": args.task,
        "train_rows": len(X_train),
        "n_features": X_train.shape[1],
        "feature_cols": feature_cols,
        "model_pointer_path": str(args.model_out),
        "duckdb_etl_s": etl_s,
        "api_fit_wall_s": fit_s,
        "server_timings": model.get_timings(),
        "tokens_billed": used_after - used_before,
    }
    print(json.dumps(ledger, indent=2))


def cmd_score_batch(args: argparse.Namespace) -> None:
    if not args.model_in.exists():
        raise FileNotFoundError(f"Persisted KV-cache model pointer not found: {args.model_in}")
    meta_ptr = json.loads(args.model_in.read_text())
    ptr_params = meta_ptr.get("params", {})

    df, etl_s = query_duckdb(args.batch_input, args.sql, args.limit, args.duckdb_mem)
    feature_cols = args.feature_cols.split(",") if args.feature_cols else [
        c for c in df.columns if c not in (args.drop_cols or [])
    ]
    X_batch = df[feature_cols]

    init_tabpfn(args.env_file)
    from tabpfn_client import TabPFNClassifier, TabPFNRegressor, get_api_usage

    n_train_ref = args.train_rows_ref or meta_ptr.get("n_train_rows") or 4_000_000
    n_est_ref = ptr_params.get("n_estimators") or args.n_estimators
    quote = estimate_tokens_exact(
        n_train_ref, len(X_batch), X_batch.shape[1], "v4", n_est_ref, mode="cache_reuse"
    )
    print(
        f"Loaded KV-cache pointer {args.model_in.name} "
        f"(fit_mode={ptr_params.get('fit_mode')}, model={ptr_params.get('model_path')}, "
        f"n_train_rows={n_train_ref:,}, status={meta_ptr.get('fit_status')}).\n"
        f"DuckDB staged {len(X_batch):,} nightly rows x {X_batch.shape[1]} cols in {etl_s:.2f}s | "
        f"Est. cached predict cost: ~{quote['total_est']:,} tokens."
    )

    if not args.execute:
        print("[DRY-RUN] Re-run with --execute to score batch against the persisted KV-cache (0 tokens spent).")
        return

    if args.max_tokens and quote["total_est"] > args.max_tokens:
        raise RuntimeError(
            f"Budget guard blocked score-batch: est {quote['total_est']:,} > --max-tokens {args.max_tokens:,}"
        )

    used_before = parse_used_credits(get_api_usage())
    cls = TabPFNClassifier if args.task == "classification" else TabPFNRegressor
    model = cls.load_model(args.model_in)

    t0 = time.perf_counter()
    if args.task == "classification":
        scores = model.predict_proba(X_batch)[:, 1]
        out_df = df.copy()
        out_df["risk_score"] = scores.astype(np.float32)
        if args.top_pct is not None:
            thresh = float(np.quantile(scores, 1.0 - args.top_pct / 100.0))
            out_df["is_alert"] = (scores >= thresh).astype(np.int8)
        elif args.alert_threshold is not None:
            out_df["is_alert"] = (scores >= args.alert_threshold).astype(np.int8)
    else:
        res = model.predict(X_batch, output_type="main")
        out_df = df.copy()
        out_df["pred_mean"] = np.asarray(res["mean"], dtype=np.float32)
        out_df["pred_median"] = np.asarray(res["median"], dtype=np.float32)
        out_df["pred_p10"] = np.asarray(res["quantiles"][0], dtype=np.float32)
        out_df["pred_p90"] = np.asarray(res["quantiles"][-1], dtype=np.float32)
    pred_s = round(time.perf_counter() - t0, 3)

    used_after = parse_used_credits(get_api_usage())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(args.out, index=False)

    ledger: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "action": "score_batch",
        "task": args.task,
        "model_pointer": str(args.model_in),
        "batch_rows": len(X_batch),
        "output_parquet": str(args.out),
        "duckdb_etl_s": etl_s,
        "api_predict_wall_s": pred_s,
        "server_timings": model.get_timings(),
        "tokens_billed": used_after - used_before,
    }
    if "is_alert" in out_df.columns:
        ledger["alerts_flagged"] = int(out_df["is_alert"].sum())
    print(json.dumps(ledger, indent=2))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="duckpfn_nightly",
        description="DuckDB -> TabPFN-4 Nightly Production Pipeline with KV-Cache & Quota Guard",
    )
    p.add_argument("--env-file", type=Path, default=None, help="Path to .env containing TABPFN_TOKEN")
    sub = p.add_subparsers(dest="command", required=True)

    # cost-check
    pc = sub.add_parser("cost-check", help="Zero-token pre-flight token estimate")
    pc.add_argument("--train-rows", type=int, required=True)
    pc.add_argument("--test-rows", type=int, default=10_000)
    pc.add_argument("--n-cols", type=int, default=14)
    pc.add_argument("--model-version", choices=["v4", "v3.5"], default="v4")
    pc.add_argument("--n-estimators", type=int, default=4)
    pc.add_argument("--mode", choices=["fit_cache", "cache_reuse", "single_shot"], default="cache_reuse")
    pc.set_defaults(func=cmd_cost_check)

    # fit-cache
    pf = sub.add_parser("fit-cache", help="Build & persist TabPFN-4 KV-cache pointer from DuckDB table")
    pf.add_argument("--train-input", type=Path, required=True)
    pf.add_argument("--target-col", type=str, required=True)
    pf.add_argument("--task", choices=["classification", "regression"], default="classification")
    pf.add_argument("--model-out", type=Path, required=True)
    pf.add_argument("--sql", type=str, default=None, help="Optional DuckDB SQL using {input}")
    pf.add_argument("--drop-cols", nargs="*", default=[])
    pf.add_argument("--limit", type=int, default=4_000_000)
    pf.add_argument("--expected-batch-rows", type=int, default=10_000)
    pf.add_argument("--n-estimators", type=int, default=4)
    pf.add_argument("--max-tokens", type=int, default=3_000_000)
    pf.add_argument("--duckdb-mem", type=str, default="4GB")
    pf.add_argument("--cold-timing", action="store_true")
    pf.add_argument("--execute", action="store_true", help="Actually call TabPFN API (default is dry-run)")
    pf.set_defaults(func=cmd_fit_cache)

    # score-batch
    ps = sub.add_parser("score-batch", help="Score nightly DuckDB batch against persisted KV-cache pointer")
    ps.add_argument("--model-in", type=Path, required=True)
    ps.add_argument("--batch-input", type=Path, required=True)
    ps.add_argument("--out", type=Path, required=True)
    ps.add_argument("--task", choices=["classification", "regression"], default="classification")
    ps.add_argument("--feature-cols", type=str, default=None, help="Comma-separated feature columns")
    ps.add_argument("--drop-cols", nargs="*", default=[])
    ps.add_argument("--sql", type=str, default=None)
    ps.add_argument("--limit", type=int, default=None)
    ps.add_argument("--train-rows-ref", type=int, default=4_000_000)
    ps.add_argument("--n-estimators", type=int, default=4)
    ps.add_argument("--top-pct", type=float, default=1.0, help="Flag top X% risk scores as alerts")
    ps.add_argument("--alert-threshold", type=float, default=None)
    ps.add_argument("--max-tokens", type=int, default=650_000)
    ps.add_argument("--duckdb-mem", type=str, default="4GB")
    ps.add_argument("--execute", action="store_true", help="Actually call TabPFN API (default is dry-run)")
    ps.set_defaults(func=cmd_score_batch)

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
