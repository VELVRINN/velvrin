"""Window 2 (Post-00:00 UTC Reset): AML-V4-FULL-4M (KV-Cache Batch 1 + Batch 2) FIRST, then AML-V35 100k/500k/1M."""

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

subprocess.check_call(
    [sys.executable, "-m", "pip", "install", "-q", "duckdb", "tabpfn-client>=0.11.2"]
)

import duckdb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

# Honest cold-upload timing
os.environ["TABPFN_CLIENT_DEDUP_DATASETS"] = "false"

WORK_DIR = Path("/kaggle/working")
WORK_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_JSONL = WORK_DIR / "aml_window2_results.jsonl"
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
FEATURE_COLS = NUM_COLS + CAT_COLS

FX_TO_USD = {
    "US Dollar": 1.0,
    "Euro": 1.00,
    "UK Pound": 1.15,
    "Swiss Franc": 1.03,
    "Canadian Dollar": 0.76,
    "Australian Dollar": 0.68,
    "Yuan": 0.144,
    "Yen": 0.0070,
    "Rupee": 0.0125,
    "Ruble": 0.0165,
    "Mexican Peso": 0.050,
    "Brazil Real": 0.193,
    "Saudi Riyal": 0.266,
    "Shekel": 0.294,
    "Bitcoin": 20000.0,
}


def find_input(pattern: str) -> Path:
    matches = sorted(Path("/kaggle/input").rglob(pattern))
    if not matches:
        raise FileNotFoundError(f"Pattern '{pattern}' not found under /kaggle/input")
    return matches[0]


def init_tabpfn() -> None:
    """Authenticate tabpfn-client using Kaggle Secrets (no private token dataset)."""
    import os
    from kaggle_secrets import UserSecretsClient
    import tabpfn_client

    token = UserSecretsClient().get_secret("TABPFN_TOKEN")
    if not token:
        raise RuntimeError("Kaggle Secret 'TABPFN_TOKEN' is missing or empty.")
    os.environ["TABPFN_TOKEN"] = token
    tabpfn_client.init()
    print(f"Authenticated tabpfn-client {tabpfn_client.__version__} via Kaggle Secrets (token never logged).", flush=True)


def parse_used_credits(usage_str: str) -> int:
    m = re.search(r"used\s+([\d,]+)\s+of", usage_str)
    if not m:
        raise RuntimeError(f"Cannot parse usage string: {usage_str}")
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


def extract_timings(model: object) -> dict[str, object]:
    """Capture separated queue_wait_s, server_compute_s, raw get_timings(), fit_timings_, last_predict_timings."""
    gt = model.get_timings() if hasattr(model, "get_timings") else None
    ft = (gt or {}).get("fit") or {}
    pt = (gt or {}).get("predict") or {}
    queue_wait_s = round(
        float(ft.get("queue_wait_s") or 0.0)
        + float(pt.get("test_set_transform_queue_wait_s") or 0.0)
        + float(pt.get("predict_queue_wait_s") or 0.0),
        3,
    )
    server_compute_s = round(
        float(ft.get("train_set_transform_s") or 0.0)
        + float(ft.get("fit_s") or 0.0)
        + float(pt.get("test_set_transform_s") or 0.0)
        + float(pt.get("predict_s") or 0.0),
        3,
    )
    return {
        "queue_wait_s": queue_wait_s,
        "server_compute_s": server_compute_s,
        "get_timings": gt,
        "fit_timings_": getattr(model, "fit_timings_", None),
        "last_predict_timings": getattr(model, "last_predict_timings", None),
    }


def compute_aml_metrics(df_test: pd.DataFrame, y_prob: np.ndarray, n_boot: int = 200) -> dict[str, object]:
    yt = df_test["is_laundering"].to_numpy(dtype=np.int32)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    w = df_test["ht_weight"].to_numpy(dtype=np.float64)
    amt_raw = df_test["amount_paid"].to_numpy(dtype=np.float64)
    cur = df_test["payment_currency"].astype(str).to_numpy()
    amt_fx = amt_raw * np.array([FX_TO_USD.get(c, 1.0) for c in cur], dtype=np.float64)
    is_usd = cur == "US Dollar"
    hour_blocks = df_test["hour_block"].to_numpy()

    def _single(y, p, wt, ar, af, u):
        pr = float(average_precision_score(y, p, sample_weight=wt))
        roc = float(roc_auc_score(y, p, sample_weight=wt))
        ll = float(log_loss(y, p, sample_weight=wt, labels=[0, 1]))
        br = float(brier_score_loss(y, p, sample_weight=wt))
        order = np.argsort(-p)
        ys, ws, ars, afs, us = y[order], wt[order], ar[order], af[order], u[order]
        cp = np.cumsum(ys * ws)
        ca = np.cumsum(ws)
        i90 = min(int(np.searchsorted(cp, 0.90 * cp[-1])), len(ys) - 1)
        i1 = min(int(np.searchsorted(ca, 0.01 * ca[-1])), len(ys) - 1)
        i5 = min(int(np.searchsorted(ca, 0.05 * ca[-1])), len(ys) - 1)

        def _dr(a, m=None):
            pm = (ys == 1) if m is None else ((ys == 1) & m)
            tot = float(np.sum(a[pm] * ws[pm]))
            if tot <= 0:
                return 0.0, 0.0
            cd = np.cumsum(np.where(pm, a * ws, 0.0))
            return float(cd[i1] / tot), float(cd[i5] / tot)

        r1, r5 = _dr(ars)
        f1, f5 = _dr(afs)
        u1, u5 = _dr(ars, us)
        return {
            "pr_auc": pr,
            "roc_auc": roc,
            "log_loss": ll,
            "brier": br,
            "alerts_at_90_recall_per_10k": float(ca[i90] / ca[-1] * 10_000.0),
            "raw_amt_rec_1pct": r1,
            "fx_usd_rec_1pct": f1,
            "fx_usd_rec_5pct": f5,
            "usd_only_rec_1pct": u1,
            "usd_only_rec_5pct": u5,
        }

    point = _single(yt, yp, w, amt_raw, amt_fx, is_usd)
    rng = np.random.default_rng(42)
    ub, inv = np.unique(hour_blocks, return_inverse=True)
    bidx = [np.where(inv == b)[0] for b in range(len(ub))]
    boots = {k: [] for k in point}
    for _ in range(n_boot):
        idx = np.concatenate([bidx[c] for c in rng.integers(0, len(bidx), size=len(bidx))])
        if yt[idx].sum() == 0 or yt[idx].sum() == len(idx):
            continue
        m = _single(yt[idx], yp[idx], w[idx], amt_raw[idx], amt_fx[idx], is_usd[idx])
        for k, v in m.items():
            boots[k].append(v)
    ci95 = {
        k: [round(float(np.percentile(v, 2.5)), 5), round(float(np.percentile(v, 97.5)), 5)]
        for k, v in boots.items()
        if v
    }
    return {**{k: round(v, 5) for k, v in point.items()}, "ci95": ci95}


def checkpoint_record(rec: dict[str, object]) -> None:
    with RESULTS_JSONL.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()


def check_budget(
    run_id: str,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    model_version: str,
    fit_mode: str,
    n_batches: int,
    window_start_used: int,
) -> tuple[bool, int, int]:
    """Cache-aware quota circuit-breaker: budgets predict_quote + n_batches * cache_predict_quote for KV-cache."""
    from tabpfn_client import estimate_cost, get_api_usage

    now_used = parse_used_credits(get_api_usage())
    daily_used = now_used - window_start_used
    remaining_daily = DAILY_CAP - daily_used

    std_quote = int(
        estimate_cost(
            X_train, X_test, model_version=model_version, operation="predict", n_estimators=N_ESTIMATORS
        ).estimated_cost
    )
    if fit_mode == "fit_with_cache":
        kv_quote = int(
            estimate_cost(
                X_train, X_test, model_version=model_version, operation="cache_predict", n_estimators=N_ESTIMATORS
            ).estimated_cost
        )
        expected_total = std_quote + n_batches * kv_quote
    else:
        expected_total = std_quote

    required = int(expected_total * SAFETY_MULT)
    if remaining_daily < required:
        print(
            f"[CIRCUIT BREAKER] Stopping before {run_id}: remaining_daily={remaining_daily:,} < "
            f"1.15 * expected ({required:,}, expected={expected_total:,}). Exiting cleanly.",
            flush=True,
        )
        checkpoint_record({
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "run_id": run_id,
            "status": "circuit_breaker_stopped",
            "expected_total_tokens": expected_total,
            "remaining_daily": remaining_daily,
            "monthly_used_now": now_used,
        })
        return False, expected_total, remaining_daily
    return True, expected_total, remaining_daily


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


def build_disjoint_nightly_batch2(test_20k: pd.DataFrame, test_10k: pd.DataFrame) -> pd.DataFrame:
    """Exact 10,000-row disjoint future Sep 9-10 batch (test_20k minus nested test_10k)."""
    kcols = ["ts", "from_account", "to_account", "amount_paid", "is_laundering"]
    a = test_20k.copy()
    a["_dup"] = a.groupby(kcols).cumcount()
    b = test_10k[kcols].copy()
    b["_dup"] = b.groupby(kcols).cumcount()
    b["_in10"] = 1
    m = a.merge(b, on=kcols + ["_dup"], how="left")
    disjoint = m[m["_in10"].isna()].drop(columns=["_dup", "_in10"]).reset_index(drop=True)
    assert len(disjoint) == 10_000, f"Expected 10,000 disjoint batch2 rows, got {len(disjoint)}"
    return disjoint


def main() -> None:
    init_tabpfn()
    from tabpfn_client import TabPFNClassifier, get_api_usage

    hw = hardware_info()
    start_str = get_api_usage()
    window_start_used = parse_used_credits(start_str)
    print(f"Window 2 Start Usage: {start_str} | Hardware: {json.dumps(hw)}", flush=True)

    train_pool_path = find_input("aml_train_pool_desc.parquet")
    test_10k = pd.read_parquet(find_input("aml_test_10k.parquet"))
    test_20k = pd.read_parquet(find_input("aml_test_20k.parquet"))
    batch2_10k = build_disjoint_nightly_batch2(test_20k, test_10k)

    X_te10 = test_10k[FEATURE_COLS]
    X_b2 = batch2_10k[FEATURE_COLS]

    # =========================================================================
    # 1) STRICT FIRST RUN: AML-V4-FULL-4M (fit_with_cache + save_model + Batch 1 + Warm Batch 2)
    # =========================================================================
    X_tr4m, y_tr4m, load_4m_s = load_slice(train_pool_path, 4_000_000)
    ok, exp_4m, _ = check_budget("AML-V4-FULL-4M+KV2", X_tr4m, X_te10, "v4", "fit_with_cache", 2, window_start_used)
    if not ok:
        return

    used_before_fit = parse_used_credits(get_api_usage())
    clf4m = TabPFNClassifier(
        model_path="v4_default",
        n_estimators=N_ESTIMATORS,
        fit_mode="fit_with_cache",
    )
    t0 = time.perf_counter()
    clf4m.fit(X_tr4m, y_tr4m)
    fit_4m_s = time.perf_counter() - t0
    used_after_fit = parse_used_credits(get_api_usage())
    fit_billed = used_after_fit - used_before_fit

    # IMMEDIATELY save fitted model archive BEFORE predict so paid 4M KV-cache is never lost!
    saved_model_path = WORK_DIR / "AML-V4-FULL-4M_model.json"
    clf4m.save_model(saved_model_path)
    print(
        f"[FITTED & SAVED] AML-V4-FULL-4M -> {saved_model_path.name} | fit_wall={fit_4m_s:.1f}s | fit_billed={fit_billed:,}",
        flush=True,
    )

    # Batch 1: Main 10k Horvitz-Thompson Holdout
    t1 = time.perf_counter()
    p_b1 = clf4m.predict_proba(X_te10)[:, 1]
    pred_b1_s = time.perf_counter() - t1
    used_after_b1 = parse_used_credits(get_api_usage())
    b1_billed = used_after_b1 - used_after_fit
    timings_b1 = extract_timings(clf4m)

    np.savez_compressed(PREDS_DIR / "AML-V4-FULL-4M_10k.npz", preds=p_b1.astype(np.float32))
    m_b1 = compute_aml_metrics(test_10k, p_b1)
    checkpoint_record({
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": "AML-V4-FULL-4M",
        "status": "ok",
        "dataset": "ibm_aml_hi_small",
        "model_version": "v4",
        "fit_mode": "fit_with_cache",
        "saved_model": saved_model_path.name,
        "train_rows": len(X_tr4m),
        "test_rows": len(X_te10),
        "n_estimators": N_ESTIMATORS,
        "kaggle_cpu_slice_load_s": load_4m_s,
        "api_wall_s": {"fit_s": round(fit_4m_s, 3), "predict_s": round(pred_b1_s, 3), "total_s": round(fit_4m_s + pred_b1_s, 3)},
        "timings": timings_b1,
        "tokens_fit_billed": fit_billed,
        "tokens_predict_billed": b1_billed,
        "tokens_actual_delta": fit_billed + b1_billed,
        "monthly_used_after": used_after_b1,
        "daily_remaining_after": DAILY_CAP - (used_after_b1 - window_start_used),
        "metrics": m_b1,
        "hardware": hw,
    })
    print(
        f"[DONE] AML-V4-FULL-4M | PR-AUC={m_b1['pr_auc']:.4f} ROC={m_b1['roc_auc']:.4f} LL={m_b1['log_loss']:.5f} "
        f"Alerts@90={m_b1['alerts_at_90_recall_per_10k']:.1f}/10k FX$1%={m_b1['fx_usd_rec_1pct']:.3f} "
        f"| fit={fit_4m_s:.1f}s pred={pred_b1_s:.1f}s | fit_tok={fit_billed:,} pred_tok={b1_billed:,}",
        flush=True,
    )

    # Batch 2: Warm KV-cache Nightly Batch Latency Benchmark (zero refit, zero re-upload of 4M rows!)
    t2 = time.perf_counter()
    p_b2 = clf4m.predict_proba(X_b2)[:, 1]
    pred_b2_s = time.perf_counter() - t2
    used_after_b2 = parse_used_credits(get_api_usage())
    b2_billed = used_after_b2 - used_after_b1
    timings_b2 = extract_timings(clf4m)

    np.savez_compressed(PREDS_DIR / "AML-V4-FULL-KV2_10k.npz", preds=p_b2.astype(np.float32))
    checkpoint_record({
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": "AML-V4-FULL-KV2",
        "status": "ok",
        "dataset": "ibm_aml_hi_small",
        "model_version": "v4",
        "fit_mode": "fit_with_cache_reused",
        "train_rows": len(X_tr4m),
        "test_rows": len(X_b2),
        "n_estimators": N_ESTIMATORS,
        "api_wall_s": {"fit_s": 0.0, "predict_s": round(pred_b2_s, 3), "total_s": round(pred_b2_s, 3)},
        "timings": timings_b2,
        "tokens_actual_delta": b2_billed,
        "monthly_used_after": used_after_b2,
        "daily_remaining_after": DAILY_CAP - (used_after_b2 - window_start_used),
        "mean_pred_prob_batch2": round(float(np.mean(p_b2)), 6),
        "hardware": hw,
    })
    print(
        f"[DONE] AML-V4-FULL-KV2 | WARM predict={pred_b2_s:.1f}s (fit=0.0s) | billed={b2_billed:,} "
        f"| rem_day={DAILY_CAP - (used_after_b2 - window_start_used):,}",
        flush=True,
    )
    del X_tr4m, y_tr4m, clf4m
    gc.collect()

    # =========================================================================
    # 2) TABPFN-3.5 PARITY LADDER: 100k -> 500k -> 1M (fit_preprocessors = 1.0x!)
    # =========================================================================
    for run_id, n_rows in [("AML-V35-100K", 100_000), ("AML-V35-500K", 500_000), ("AML-V35-1M", 1_000_000)]:
        X_tr, y_tr, load_s = load_slice(train_pool_path, n_rows)
        ok, exp, _ = check_budget(run_id, X_tr, X_te10, "v3.5", "fit_preprocessors", 1, window_start_used)
        if not ok:
            return

        ub = parse_used_credits(get_api_usage())
        clf = TabPFNClassifier(
            model_path="v3.5_default",
            n_estimators=N_ESTIMATORS,
            fit_mode="fit_preprocessors",
        )
        t0 = time.perf_counter()
        clf.fit(X_tr, y_tr)
        fs = time.perf_counter() - t0
        t1 = time.perf_counter()
        probs = clf.predict_proba(X_te10)[:, 1]
        ps = time.perf_counter() - t1
        ua = parse_used_credits(get_api_usage())
        billed = ua - ub
        tm = extract_timings(clf)

        np.savez_compressed(PREDS_DIR / f"{run_id}_10k.npz", preds=probs.astype(np.float32))
        metrics = compute_aml_metrics(test_10k, probs)
        checkpoint_record({
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "run_id": run_id,
            "status": "ok",
            "dataset": "ibm_aml_hi_small",
            "model_version": "v3.5",
            "fit_mode": "fit_preprocessors",
            "train_rows": len(X_tr),
            "test_rows": len(X_te10),
            "n_estimators": N_ESTIMATORS,
            "kaggle_cpu_slice_load_s": load_s,
            "api_wall_s": {"fit_s": round(fs, 3), "predict_s": round(ps, 3), "total_s": round(fs + ps, 3)},
            "timings": tm,
            "tokens_estimated": exp,
            "tokens_actual_delta": billed,
            "monthly_used_after": ua,
            "daily_remaining_after": DAILY_CAP - (ua - window_start_used),
            "metrics": metrics,
            "hardware": hw,
        })
        print(
            f"[DONE] {run_id:<14} | PR-AUC={metrics['pr_auc']:.4f} ROC={metrics['roc_auc']:.4f} "
            f"Alerts@90={metrics['alerts_at_90_recall_per_10k']:.1f}/10k FX$1%={metrics['fx_usd_rec_1pct']:.3f} "
            f"| fit={fs:.1f}s pred={ps:.1f}s | billed={billed:,} (est={exp:,}) "
            f"| rem_day={DAILY_CAP - (ua - window_start_used):,}",
            flush=True,
        )
        del X_tr, y_tr, clf
        gc.collect()

    print("\nWindow 2 (AML Full 4M KV-Cache + v3.5 Parity) COMPLETE! Final usage:", get_api_usage(), flush=True)


if __name__ == "__main__":
    main()
