"""Phase B (Day 1): IBM AML HI-Small TabPFN-4 & TabPFN-3.5 Scaling Ladder + 10k/20k Split Probe + KV-Cache."""

from __future__ import annotations

import gc
import json
import os
import platform
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# Install required packages on Kaggle Cloud CPU
subprocess.check_call(
    [sys.executable, "-m", "pip", "install", "-q", "duckdb", "python-dotenv", "tabpfn-client>=0.11.2"]
)

import duckdb
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

# Cold-upload timing honesty (disable client-side dataset deduplication)
os.environ["TABPFN_CLIENT_DEDUP_DATASETS"] = "false"

WORK_DIR = Path("/kaggle/working")
WORK_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_JSONL = WORK_DIR / "aml_day1_results.jsonl"
PREDS_DIR = WORK_DIR / "preds"
PREDS_DIR.mkdir(parents=True, exist_ok=True)

DAILY_CAP = 5_000_000
SAFETY_MULT = 1.15
N_ESTIMATORS = 4

CAT_COLS = [
    "from_bank",
    "from_account",
    "to_bank",
    "to_account",
    "receiving_currency",
    "payment_currency",
    "payment_format",
]
NUM_COLS = [
    "amount_received",
    "amount_paid",
    "tx_hour",
    "tx_dow",
    "tx_day",
    "same_bank",
    "currency_mismatch",
]
FEATURE_COLS = NUM_COLS + CAT_COLS  # 14 clean features


def init_tabpfn_from_private_dataset() -> None:
    """Load TABPFN_TOKEN strictly from private Kaggle dataset without ever printing it."""
    env_candidates = list(Path("/kaggle/input").rglob("tabpfn.env"))
    if not env_candidates:
        raise FileNotFoundError("Private tabpfn.env not found under /kaggle/input")
    load_dotenv(env_candidates[0])
    if not os.environ.get("TABPFN_TOKEN"):
        raise RuntimeError("TABPFN_TOKEN missing after loading private tabpfn.env")
    import tabpfn_client

    tabpfn_client.init()
    print(f"Authenticated tabpfn-client {tabpfn_client.__version__} (token never logged).")


def parse_used_credits(usage_str: str) -> int:
    m = re.search(r"used\s+([\d,]+)\s+of", usage_str)
    if not m:
        raise RuntimeError(f"Could not parse usage string: {usage_str}")
    return int(m.group(1).replace(",", ""))


def hardware_info() -> dict[str, object]:
    import tabpfn_client

    ram_gb = None
    try:
        with open("/proc/meminfo") as f:
            for ln in f:
                if ln.startswith("MemTotal:"):
                    ram_gb = round(int(ln.split()[1]) / (1024**2), 1)
                    break
    except Exception:
        pass
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "logical_cores": os.cpu_count(),
        "ram_gb": ram_gb,
        "duckdb": duckdb.__version__,
        "tabpfn_client": tabpfn_client.__version__,
        "dedup_datasets": os.environ.get("TABPFN_CLIENT_DEDUP_DATASETS"),
    }


def prepare_aml_splits() -> tuple[Path, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Identical deterministic DuckDB ETL as Phase A so holdout parity is 100% exact."""
    t0 = time.perf_counter()
    csv_candidates = list(Path("/kaggle/input").rglob("HI-Small_Trans.csv"))
    if not csv_candidates:
        raise FileNotFoundError("HI-Small_Trans.csv not found under /kaggle/input")
    csv_path = csv_candidates[0]

    with csv_path.open("r", encoding="utf-8") as f:
        raw_header = [c.strip() for c in f.readline().strip().split(",")]
    assert len(raw_header) == 11 and raw_header.count("Account") == 2

    con = duckdb.connect()
    con.execute("SET threads = 4;")
    con.execute("SET memory_limit = '20GB';")
    con.execute(
        f"""
        CREATE OR REPLACE VIEW clean_aml AS
        WITH raw_aml AS (
            SELECT
                strptime(Timestamp, '%Y/%m/%d %H:%M') AS ts,
                CAST(from_bank AS VARCHAR) AS from_bank,
                CAST(from_account AS VARCHAR) AS from_account,
                CAST(to_bank AS VARCHAR) AS to_bank,
                CAST(to_account AS VARCHAR) AS to_account,
                CAST(amount_received AS FLOAT) AS amount_received,
                CAST(receiving_currency AS VARCHAR) AS receiving_currency,
                CAST(amount_paid AS FLOAT) AS amount_paid,
                CAST(payment_currency AS VARCHAR) AS payment_currency,
                CAST(payment_format AS VARCHAR) AS payment_format,
                CAST(is_laundering AS TINYINT) AS is_laundering
            FROM read_csv(
                '{csv_path.as_posix()}',
                header=true,
                columns={{
                    'Timestamp': 'VARCHAR',
                    'from_bank': 'VARCHAR',
                    'from_account': 'VARCHAR',
                    'to_bank': 'VARCHAR',
                    'to_account': 'VARCHAR',
                    'amount_received': 'DOUBLE',
                    'receiving_currency': 'VARCHAR',
                    'amount_paid': 'DOUBLE',
                    'payment_currency': 'VARCHAR',
                    'payment_format': 'VARCHAR',
                    'is_laundering': 'INTEGER'
                }}
            )
        )
        SELECT
            ts,
            from_bank, from_account, to_bank, to_account,
            amount_received, receiving_currency, amount_paid, payment_currency, payment_format,
            CAST(EXTRACT(HOUR FROM ts) AS TINYINT) AS tx_hour,
            CAST(EXTRACT(ISODOW FROM ts) - 1 AS TINYINT) AS tx_dow,
            CAST(EXTRACT(DAY FROM ts) AS TINYINT) AS tx_day,
            CAST(CASE WHEN from_bank = to_bank THEN 1 ELSE 0 END AS TINYINT) AS same_bank,
            CAST(CASE WHEN receiving_currency != payment_currency THEN 1 ELSE 0 END AS TINYINT) AS currency_mismatch,
            is_laundering
        FROM raw_aml
        WHERE ts <= TIMESTAMP '2022-09-10 23:59:59';
        """
    )

    train_pool_path = WORK_DIR / "aml_train_pool_desc.parquet"
    feat_select = ", ".join(FEATURE_COLS)
    con.execute(
        f"""
        COPY (
            SELECT ts, {feat_select}, is_laundering
            FROM clean_aml
            WHERE ts <= TIMESTAMP '2022-09-08 23:59:59'
            ORDER BY ts DESC, hash(ts, from_account, to_account, amount_paid, 42)
            LIMIT 4000000
        ) TO '{train_pool_path.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);
        """
    )

    n_test_pool, n_pos_test, n_neg_test = con.execute(
        """
        SELECT COUNT(*), SUM(is_laundering), COUNT(*) - SUM(is_laundering)
        FROM clean_aml
        WHERE ts >= TIMESTAMP '2022-09-09 06:00:00'
        """
    ).fetchone()
    n_pos_test, n_neg_test = int(n_pos_test), int(n_neg_test)

    n_neg_20k = 20_000 - n_pos_test
    n_neg_10k = 10_000 - n_pos_test

    test_pos_df = con.execute(
        f"""
        SELECT ts, strftime(date_trunc('hour', ts), '%Y-%m-%d %H:00') AS hour_block,
               {feat_select}, is_laundering
        FROM clean_aml
        WHERE ts >= TIMESTAMP '2022-09-09 06:00:00' AND is_laundering = 1
        ORDER BY ts, hash(ts, from_account, to_account, amount_paid, 101)
        """
    ).df()
    test_neg_40k_df = con.execute(
        f"""
        SELECT ts, strftime(date_trunc('hour', ts), '%Y-%m-%d %H:00') AS hour_block,
               {feat_select}, is_laundering
        FROM clean_aml
        WHERE ts >= TIMESTAMP '2022-09-09 06:00:00' AND is_laundering = 0
        ORDER BY hash(ts, from_account, to_account, amount_paid, 777)
        LIMIT {n_neg_20k + 20_000}
        """
    ).df()
    con.close()

    w_neg_20k = float(n_neg_test) / float(n_neg_20k)
    w_neg_10k = float(n_neg_test) / float(n_neg_10k)

    pos_20 = test_pos_df.copy()
    pos_20["ht_weight"] = 1.0
    neg_20 = test_neg_40k_df.iloc[:n_neg_20k].copy()
    neg_20["ht_weight"] = w_neg_20k
    test_20k = pd.concat([pos_20, neg_20], ignore_index=True).sort_values("ts").reset_index(drop=True)

    pos_10 = test_pos_df.copy()
    pos_10["ht_weight"] = 1.0
    neg_10 = test_neg_40k_df.iloc[:n_neg_10k].copy()
    neg_10["ht_weight"] = w_neg_10k
    test_10k = pd.concat([pos_10, neg_10], ignore_index=True).sort_values("ts").reset_index(drop=True)

    # Disjoint nightly Batch 2 for warm KV-cache latency test (no overlap with test_20k negatives)
    nightly_batch2 = test_neg_40k_df.iloc[n_neg_20k : n_neg_20k + 20_000].reset_index(drop=True)

    print(
        f"DuckDB AML ETL ready in {time.perf_counter() - t0:.2f}s | "
        f"pos={n_pos_test:,} | neg_pool={n_neg_test:,} | test_20k={len(test_20k):,} | test_10k={len(test_10k):,}",
        flush=True,
    )
    return train_pool_path, test_20k, test_10k, nightly_batch2


def load_slice(train_pool_path: Path, n_rows: int) -> tuple[pd.DataFrame, np.ndarray, float]:
    t0 = time.perf_counter()
    con = duckdb.connect()
    cols = ", ".join(FEATURE_COLS + ["is_laundering"])
    df = con.execute(
        f"SELECT {cols} FROM read_parquet('{train_pool_path.as_posix()}') LIMIT {int(n_rows)}"
    ).df()
    con.close()
    y = df.pop("is_laundering").to_numpy(dtype=np.int32)
    return df, y, round(time.perf_counter() - t0, 3)


def compute_aml_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    ht_weight: np.ndarray,
    amount_paid: np.ndarray,
    hour_blocks: np.ndarray,
    n_boot: int = 200,
) -> dict[str, object]:
    y_true = np.asarray(y_true, dtype=np.int32)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    w = np.asarray(ht_weight, dtype=np.float64)
    amt = np.asarray(amount_paid, dtype=np.float64)

    def _single(yt, yp, wt, am):
        pr_auc = float(average_precision_score(yt, yp, sample_weight=wt))
        roc_auc = float(roc_auc_score(yt, yp, sample_weight=wt))
        ll = float(log_loss(yt, yp, sample_weight=wt, labels=[0, 1]))
        brier = float(brier_score_loss(yt, yp, sample_weight=wt))
        order = np.argsort(-yp)
        yt_s, wt_s, am_s = yt[order], wt[order], am[order]
        cum_pos = np.cumsum(yt_s * wt_s)
        total_pos = cum_pos[-1]
        cum_all = np.cumsum(wt_s)
        total_all = cum_all[-1]
        idx_90 = min(int(np.searchsorted(cum_pos, 0.90 * total_pos)), len(yt_s) - 1)
        alerts_90 = float(cum_all[idx_90] / total_all * 10_000.0)
        tot_dol = float(np.sum(am_s[yt_s == 1] * wt_s[yt_s == 1]))
        cum_dol = np.cumsum(np.where(yt_s == 1, am_s * wt_s, 0.0))
        i1 = min(int(np.searchsorted(cum_all, 0.01 * total_all)), len(yt_s) - 1)
        i5 = min(int(np.searchsorted(cum_all, 0.05 * total_all)), len(yt_s) - 1)
        return {
            "pr_auc": pr_auc,
            "roc_auc": roc_auc,
            "log_loss": ll,
            "brier": brier,
            "alerts_at_90_recall_per_10k": alerts_90,
            "dollar_recall_at_1pct_alerts": float(cum_dol[i1] / tot_dol) if tot_dol > 0 else 0.0,
            "dollar_recall_at_5pct_alerts": float(cum_dol[i5] / tot_dol) if tot_dol > 0 else 0.0,
            "dollar_recall_at_90_case_recall": float(cum_dol[idx_90] / tot_dol) if tot_dol > 0 else 0.0,
        }

    point = _single(y_true, y_prob, w, amt)
    rng = np.random.default_rng(42)
    unique_blocks, inv = np.unique(hour_blocks, return_inverse=True)
    block_indices = [np.where(inv == b)[0] for b in range(len(unique_blocks))]
    boot_vals = {k: [] for k in point}
    for _ in range(n_boot):
        chosen = rng.integers(0, len(block_indices), size=len(block_indices))
        idx = np.concatenate([block_indices[c] for c in chosen])
        if y_true[idx].sum() == 0 or y_true[idx].sum() == len(idx):
            continue
        m = _single(y_true[idx], y_prob[idx], w[idx], amt[idx])
        for k, v in m.items():
            boot_vals[k].append(v)

    ci95 = {
        k: [round(float(np.percentile(v, 2.5)), 5), round(float(np.percentile(v, 97.5)), 5)]
        for k, v in boot_vals.items()
        if v
    }
    return {**{k: round(v, 5) for k, v in point.items()}, "ci95": ci95}


def checkpoint_record(rec: dict[str, object]) -> None:
    with RESULTS_JSONL.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()


def check_circuit_breaker(
    run_id: str,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    model_version: str,
    operation: str,
    daily_used_offset: int,
) -> tuple[bool, int, int]:
    """Return (allowed, estimated_cost, remaining_daily) before making any billable API call."""
    from tabpfn_client import estimate_cost, get_api_usage

    usage_now = parse_used_credits(get_api_usage())
    daily_used = usage_now - daily_used_offset
    remaining_daily = DAILY_CAP - daily_used
    est = int(
        estimate_cost(
            X_train,
            X_test,
            model_version=model_version,
            operation=operation,
            n_estimators=N_ESTIMATORS,
        ).estimated_cost
    )
    required = int(est * SAFETY_MULT)
    if remaining_daily < required:
        print(
            f"[CIRCUIT BREAKER] Stopping before {run_id}: remaining_daily={remaining_daily:,} < "
            f"1.15 * est ({required:,}, est={est:,}). Exiting cleanly.",
            flush=True,
        )
        checkpoint_record({
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "run_id": run_id,
            "status": "circuit_breaker_stopped",
            "estimated_cost": est,
            "remaining_daily": remaining_daily,
            "monthly_used_now": usage_now,
        })
        return False, est, remaining_daily
    return True, est, remaining_daily


def main() -> None:
    init_tabpfn_from_private_dataset()
    from tabpfn_client import TabPFNClassifier, get_api_usage

    hw = hardware_info()
    start_usage_str = get_api_usage()
    start_used = parse_used_credits(start_usage_str)
    # Day 1 UTC offset: today's UTC day started at 0 monthly used (12,000 smoke test was also today UTC)
    daily_used_offset = 0
    print(f"Start usage: {start_usage_str} | Hardware: {json.dumps(hw)}", flush=True)

    train_pool_path, test_20k, test_10k, nightly_batch2 = prepare_aml_splits()

    # =========================================================================
    # GUARDRAIL #3: CRITICAL 10k-ROW fit_with_cache SPLIT PROBE ON AML-V4-100K
    # =========================================================================
    X_tr_100k, y_tr_100k, load_s = load_slice(train_pool_path, 100_000)
    X_te_20k = test_20k[FEATURE_COLS]
    ok, est_probe, rem_before = check_circuit_breaker(
        "AML-V4-100K-PROBE20K", X_tr_100k, X_te_20k, "v4", "cache_predict", daily_used_offset
    )
    if not ok:
        return

    used_before = parse_used_credits(get_api_usage())
    clf = TabPFNClassifier(
        model_path="v4_default",
        n_estimators=N_ESTIMATORS,
        fit_mode="fit_with_cache",
    )
    t0 = time.perf_counter()
    clf.fit(X_tr_100k, y_tr_100k)
    fit_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    p20 = clf.predict_proba(X_te_20k)[:, 1]
    pred_s = time.perf_counter() - t1
    timings = clf.get_timings()
    used_after = parse_used_credits(get_api_usage())
    actual_delta = used_after - used_before

    split_2x_detected = actual_delta >= int(est_probe * 1.5)
    holdout_mode = "10k" if split_2x_detected else "20k"
    probe_report = {
        "probe_run": "AML-V4-100K",
        "est_single_quote_20k": est_probe,
        "actual_billed_delta_20k": actual_delta,
        "billing_ratio": round(actual_delta / max(est_probe, 1), 3),
        "split_2x_detected": split_2x_detected,
        "selected_holdout_mode": holdout_mode,
        "server_timings": timings,
    }
    (WORK_DIR / "aml_split_probe.json").write_text(json.dumps(probe_report, indent=2))
    print("\n=== 10k-ROW fit_with_cache SPLIT PROBE RESULT ===", flush=True)
    print(json.dumps(probe_report, indent=2), flush=True)

    # Save AML-V4-100K metrics (evaluated on 20k AND, if switched, also evaluate cleanly on 10k)
    np.savez_compressed(PREDS_DIR / "AML-V4-100K_20k.npz", preds=p20.astype(np.float32))
    m20 = compute_aml_metrics(
        test_20k["is_laundering"].to_numpy(), p20,
        test_20k["ht_weight"].to_numpy(), test_20k["amount_paid"].to_numpy(),
        test_20k["hour_block"].to_numpy(),
    )
    # Also score the exact nested 10k holdout if split detected (reusing already-fitted cache -> 10k tokens, or exact index mapping!)
    # Exact index mapping: test_10k is a strict subset of test_20k! Let's predict test_10k directly if switched OR map identically.
    # Actually, let's predict test_10k directly on the already-fitted 100k model only if needed? No, mapping by row keys is 0 tokens!
    if split_2x_detected:
        # Map test_20k predictions onto exact nested test_10k rows via (ts, from_account, to_account, amount_paid)
        p20_map_df = test_20k[["ts", "from_account", "to_account", "amount_paid", "is_laundering"]].copy()
        p20_map_df["_p"] = p20
        p20_map_df["_dup"] = p20_map_df.groupby(["ts", "from_account", "to_account", "amount_paid", "is_laundering"]).cumcount()
        t10_key = test_10k[["ts", "from_account", "to_account", "amount_paid", "is_laundering"]].copy()
        t10_key["_dup"] = t10_key.groupby(["ts", "from_account", "to_account", "amount_paid", "is_laundering"]).cumcount()
        merged = t10_key.merge(p20_map_df, on=["ts", "from_account", "to_account", "amount_paid", "is_laundering", "_dup"], how="left")
        assert merged["_p"].notna().all(), "Failed exact nested 10k->20k alignment!"
        p10 = merged["_p"].to_numpy()
        np.savez_compressed(PREDS_DIR / "AML-V4-100K_10k.npz", preds=p10.astype(np.float32))
        m_active = compute_aml_metrics(
            test_10k["is_laundering"].to_numpy(), p10,
            test_10k["ht_weight"].to_numpy(), test_10k["amount_paid"].to_numpy(),
            test_10k["hour_block"].to_numpy(),
        )
    else:
        m_active = m20

    checkpoint_record({
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": "AML-V4-100K",
        "status": "ok",
        "dataset": "ibm_aml_hi_small",
        "model_version": "v4",
        "fit_mode": "fit_with_cache",
        "train_rows": len(X_tr_100k),
        "test_rows_billed": 20_000,
        "active_holdout_mode": holdout_mode,
        "n_estimators": N_ESTIMATORS,
        "kaggle_cpu_slice_load_s": load_s,
        "api_wall_s": {"fit_s": round(fit_s, 3), "predict_s": round(pred_s, 3), "total_s": round(fit_s + pred_s, 3)},
        "server_timings": timings,
        "tokens_estimated": est_probe,
        "tokens_actual_delta": actual_delta,
        "monthly_used_after": used_after,
        "daily_remaining_after": DAILY_CAP - (used_after - daily_used_offset),
        "metrics_active": m_active,
        "metrics_20k": m20,
        "hardware": hw,
    })
    print(
        f"[DONE] AML-V4-100K | mode={holdout_mode} | PR-AUC={m_active['pr_auc']:.4f} ROC={m_active['roc_auc']:.4f} "
        f"| wall={fit_s+pred_s:.1f}s | billed={actual_delta:,} (est={est_probe:,})",
        flush=True,
    )
    del X_tr_100k, y_tr_100k, clf
    gc.collect()

    # Active holdout DataFrame & nightly batch 2 sized identically to holdout_mode
    active_test_df = test_10k if holdout_mode == "10k" else test_20k
    X_te_active = active_test_df[FEATURE_COLS]
    X_batch2 = nightly_batch2.iloc[: len(active_test_df)][FEATURE_COLS]

    # =========================================================================
    # REMAINING DAY 1 AML RUNS (v4 500k/1M/4M+KV2 + v3.5 100k/500k/1M)
    # =========================================================================
    remaining_plan = [
        ("AML-V4-500K", "v4", "fit_with_cache", "cache_predict", 500_000, False),
        ("AML-V4-1M-REC", "v4", "fit_with_cache", "cache_predict", 1_000_000, False),
        ("AML-V4-FULL-4M", "v4", "fit_with_cache", "cache_predict", 4_000_000, True),  # + KV Batch 2!
        ("AML-V35-100K", "v3.5", "fit_preprocessors", "predict", 100_000, False),
        ("AML-V35-500K", "v3.5", "fit_preprocessors", "predict", 500_000, False),
        ("AML-V35-1M", "v3.5", "fit_preprocessors", "predict", 1_000_000, False),
    ]

    for run_id, ver, fit_mode, op, n_rows, do_kv_batch2 in remaining_plan:
        X_tr, y_tr, load_s = load_slice(train_pool_path, n_rows)
        ok, est, _ = check_circuit_breaker(run_id, X_tr, X_te_active, ver, op, daily_used_offset)
        if not ok:
            return

        used_before = parse_used_credits(get_api_usage())
        model_path = "v4_default" if ver == "v4" else "v3.5_default"
        clf = TabPFNClassifier(
            model_path=model_path,
            n_estimators=N_ESTIMATORS,
            fit_mode=fit_mode,
        )
        t0 = time.perf_counter()
        clf.fit(X_tr, y_tr)
        fit_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        probs = clf.predict_proba(X_te_active)[:, 1]
        pred_s = time.perf_counter() - t1
        timings = clf.get_timings()
        used_after = parse_used_credits(get_api_usage())
        actual_delta = used_after - used_before

        np.savez_compressed(PREDS_DIR / f"{run_id}_{holdout_mode}.npz", preds=probs.astype(np.float32))
        metrics = compute_aml_metrics(
            active_test_df["is_laundering"].to_numpy(),
            probs,
            active_test_df["ht_weight"].to_numpy(),
            active_test_df["amount_paid"].to_numpy(),
            active_test_df["hour_block"].to_numpy(),
        )
        checkpoint_record({
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "run_id": run_id,
            "status": "ok",
            "dataset": "ibm_aml_hi_small",
            "model_version": ver,
            "fit_mode": fit_mode,
            "train_rows": len(X_tr),
            "test_rows": len(X_te_active),
            "active_holdout_mode": holdout_mode,
            "n_estimators": N_ESTIMATORS,
            "kaggle_cpu_slice_load_s": load_s,
            "api_wall_s": {"fit_s": round(fit_s, 3), "predict_s": round(pred_s, 3), "total_s": round(fit_s + pred_s, 3)},
            "server_timings": timings,
            "tokens_estimated": est,
            "tokens_actual_delta": actual_delta,
            "monthly_used_after": used_after,
            "daily_remaining_after": DAILY_CAP - (used_after - daily_used_offset),
            "metrics": metrics,
            "hardware": hw,
        })
        print(
            f"[DONE] {run_id:<15} | n={len(X_tr):>9,} | PR-AUC={metrics['pr_auc']:.4f} ROC={metrics['roc_auc']:.4f} "
            f"LL={metrics['log_loss']:.5f} Alerts@90={metrics['alerts_at_90_recall_per_10k']:.1f}/10k "
            f"| fit={fit_s:.1f}s pred={pred_s:.1f}s | billed={actual_delta:,} (est={est:,}) | rem_day={DAILY_CAP - used_after:,}",
            flush=True,
        )

        # Warm KV-cache Nightly Batch 2 latency benchmark (zero refit!)
        if do_kv_batch2:
            ok2, est2, _ = check_circuit_breaker(
                "AML-V4-FULL-KV2", X_tr, X_batch2, "v4", "cache_predict", daily_used_offset
            )
            if ok2:
                ub2 = parse_used_credits(get_api_usage())
                tb = time.perf_counter()
                p_b2 = clf.predict_proba(X_batch2)[:, 1]
                pred_b2_s = time.perf_counter() - tb
                t_b2 = clf.get_timings()
                ua2 = parse_used_credits(get_api_usage())
                delta2 = ua2 - ub2
                np.savez_compressed(PREDS_DIR / f"AML-V4-FULL-KV2_{holdout_mode}.npz", preds=p_b2.astype(np.float32))
                checkpoint_record({
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "run_id": "AML-V4-FULL-KV2",
                    "status": "ok",
                    "dataset": "ibm_aml_hi_small",
                    "model_version": "v4",
                    "fit_mode": "fit_with_cache_reused",
                    "train_rows": len(X_tr),
                    "test_rows": len(X_batch2),
                    "active_holdout_mode": holdout_mode,
                    "n_estimators": N_ESTIMATORS,
                    "api_wall_s": {"fit_s": 0.0, "predict_s": round(pred_b2_s, 3), "total_s": round(pred_b2_s, 3)},
                    "server_timings": t_b2,
                    "tokens_estimated": est2,
                    "tokens_actual_delta": delta2,
                    "monthly_used_after": ua2,
                    "daily_remaining_after": DAILY_CAP - (ua2 - daily_used_offset),
                    "mean_pred_prob_batch2": round(float(np.mean(p_b2)), 6),
                    "hardware": hw,
                })
                print(
                    f"[DONE] AML-V4-FULL-KV2 | warm cache predict={pred_b2_s:.1f}s (fit=0.0s!) "
                    f"| billed={delta2:,} (est={est2:,}) | rem_day={DAILY_CAP - ua2:,}",
                    flush=True,
                )

        del X_tr, y_tr, clf
        gc.collect()

    print("\nPhase B Day 1 (IBM AML) COMPLETE! Final usage:", get_api_usage(), flush=True)


if __name__ == "__main__":
    main()
