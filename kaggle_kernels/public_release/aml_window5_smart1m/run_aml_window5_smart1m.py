"""Window 5 (Track 3 Smart-1M): AML-V4-S1M-FRAUD (100% Training Positives + Time-Stratified Negatives to 1M)
with Dal Pozzolo Analytical Log-Odds Prior-Shift Recalibration (Raw vs Recalibrated Log-Loss, Brier, ECE).
Single-shot fit_preprocessors (1.0x cost ~2.0M tokens).
"""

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

os.environ["TABPFN_CLIENT_DEDUP_DATASETS"] = "false"

WORK_DIR = Path("/kaggle/working")
WORK_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_JSONL = WORK_DIR / "aml_window5_smart1m_results.jsonl"
PREDS_DIR = WORK_DIR / "preds"
PREDS_DIR.mkdir(parents=True, exist_ok=True)

DAILY_CAP = 5_000_000
SAFETY_MULT = 1.15
N_ESTIMATORS = 4
TARGET_SMART_ROWS = 1_000_000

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
    "US Dollar": 1.0, "Euro": 1.00, "UK Pound": 1.15, "Swiss Franc": 1.03,
    "Canadian Dollar": 0.76, "Australian Dollar": 0.68, "Yuan": 0.144,
    "Yen": 0.0070, "Rupee": 0.0125, "Ruble": 0.0165, "Mexican Peso": 0.050,
    "Brazil Real": 0.193, "Saudi Riyal": 0.266, "Shekel": 0.294, "Bitcoin": 20000.0,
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


def extract_timings(model: object) -> dict[str, object]:
    gt = model.get_timings() if hasattr(model, "get_timings") else None
    ft = (gt or {}).get("fit") or {}
    pt = (gt or {}).get("predict") or {}
    return {
        "queue_wait_s": round(
            float(ft.get("queue_wait_s") or 0.0)
            + float(pt.get("test_set_transform_queue_wait_s") or 0.0)
            + float(pt.get("predict_queue_wait_s") or 0.0),
            3,
        ),
        "server_compute_s": round(
            float(ft.get("train_set_transform_s") or 0.0)
            + float(ft.get("fit_s") or 0.0)
            + float(pt.get("test_set_transform_s") or 0.0)
            + float(pt.get("predict_s") or 0.0),
            3,
        ),
        "get_timings": gt,
        "fit_timings_": getattr(model, "fit_timings_", None),
        "last_predict_timings": getattr(model, "last_predict_timings", None),
    }


def dal_pozzolo_recalibrate(p_sampled: np.ndarray, pi_true: float, pi_sampled: float) -> np.ndarray:
    """Analytical log-odds prior-shift correction (Dal Pozzolo et al., 2015) using training-pool priors ONLY.

    logit(p_cal) = logit(p_s) + ln(beta), where beta = [pi_true * (1 - pi_s)] / [(1 - pi_true) * pi_s].
    """
    p = np.clip(np.asarray(p_sampled, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    beta = (pi_true * (1.0 - pi_sampled)) / ((1.0 - pi_true) * pi_sampled)
    logit_s = np.log(p / (1.0 - p))
    logit_cal = logit_s + np.log(beta)
    return 1.0 / (1.0 + np.exp(-logit_cal))


def weighted_ece(y_true: np.ndarray, y_prob: np.ndarray, weights: np.ndarray, n_bins: int = 15) -> float:
    """Horvitz-Thompson weighted Expected Calibration Error (15 equal-width bins in [0, 1])."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total_w = float(np.sum(weights))
    ece = 0.0
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (y_prob >= edges[i]) & (y_prob <= edges[i + 1])
        else:
            mask = (y_prob >= edges[i]) & (y_prob < edges[i + 1])
        if not np.any(mask):
            continue
        w_bin = float(np.sum(weights[mask]))
        if w_bin <= 0:
            continue
        avg_conf = float(np.sum(y_prob[mask] * weights[mask]) / w_bin)
        avg_acc = float(np.sum(y_true[mask] * weights[mask]) / w_bin)
        ece += (w_bin / total_w) * abs(avg_acc - avg_conf)
    return float(ece)


def evaluate_aml(df_test: pd.DataFrame, y_prob: np.ndarray, n_boot: int = 200) -> dict[str, object]:
    yt = df_test["is_laundering"].to_numpy(dtype=np.int32)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    wt = df_test["ht_weight"].to_numpy(dtype=np.float64)
    amt_raw = df_test["amount_paid"].to_numpy(dtype=np.float64)
    cur = df_test["payment_currency"].astype(str).to_numpy()
    amt_fx = amt_raw * np.array([FX_TO_USD.get(c, 1.0) for c in cur], dtype=np.float64)
    is_usd = cur == "US Dollar"
    hour_blocks = df_test["hour_block"].to_numpy()

    def _single(y, p, w, ar, af, u):
        order = np.argsort(-p)
        ys, ws, ars, afs, us = y[order], w[order], ar[order], af[order], u[order]
        cp = np.cumsum(ys * ws)
        ca = np.cumsum(ws)
        i90 = min(int(np.searchsorted(cp, 0.90 * cp[-1])), len(ys) - 1)
        i1 = min(int(np.searchsorted(ca, 0.01 * ca[-1])), len(ys) - 1)

        def _dr(a, m=None):
            pm = (ys == 1) if m is None else ((ys == 1) & m)
            tot = float(np.sum(a[pm] * ws[pm]))
            if tot <= 0:
                return 0.0
            return float(np.sum(a[: i1 + 1][pm[: i1 + 1]] * ws[: i1 + 1][pm[: i1 + 1]]) / tot)

        return {
            "pr_auc": float(average_precision_score(y, p, sample_weight=w)),
            "roc_auc": float(roc_auc_score(y, p, sample_weight=w)),
            "log_loss": float(log_loss(y, p, sample_weight=w, labels=[0, 1])),
            "brier": float(brier_score_loss(y, p, sample_weight=w)),
            "ece_15bin": weighted_ece(y, p, w, n_bins=15),
            "alerts_at_90_recall_per_10k": float(ca[i90] / ca[-1] * 10_000.0),
            "case_recall_1pct": float(cp[i1] / cp[-1]),
            "fx_usd_rec_1pct": _dr(afs),
            "usd_only_rec_1pct": _dr(ars, us),
        }

    pt = _single(yt, yp, wt, amt_raw, amt_fx, is_usd)
    rng = np.random.default_rng(42)
    ub, inv = np.unique(hour_blocks, return_inverse=True)
    bidx = [np.where(inv == b)[0] for b in range(len(ub))]
    boots = {k: [] for k in ("pr_auc", "log_loss", "brier", "alerts_at_90_recall_per_10k")}
    for _ in range(n_boot):
        idx = np.concatenate([bidx[c] for c in rng.integers(0, len(bidx), size=len(bidx))])
        if yt[idx].sum() == 0 or yt[idx].sum() == len(idx):
            continue
        m = _single(yt[idx], yp[idx], wt[idx], amt_raw[idx], amt_fx[idx], is_usd[idx])
        for k in boots:
            boots[k].append(m[k])
    ci95 = {
        k: [round(float(np.percentile(v, 2.5)), 5), round(float(np.percentile(v, 97.5)), 5)]
        for k, v in boots.items()
        if v
    }
    return {**{k: round(v, 5) for k, v in pt.items()}, "ci95": ci95}


def build_smart1m_fraud_retained(train_pool_path: Path) -> tuple[pd.DataFrame, np.ndarray, dict[str, object], float]:
    """Retain 100% of training positives from the 4M pool + time-stratified uniform negatives to 1,000,000 rows."""
    t0 = time.perf_counter()
    con = duckdb.connect()
    n_pool, n_pos_pool = con.execute(
        f"SELECT COUNT(*), SUM(is_laundering) FROM read_parquet('{train_pool_path.as_posix()}')"
    ).fetchone()
    n_pool, n_pos_pool = int(n_pool), int(n_pos_pool)
    n_neg_target = TARGET_SMART_ROWS - n_pos_pool
    n_neg_pool = n_pool - n_pos_pool
    neg_keep_frac = n_neg_target / n_neg_pool

    cols = ", ".join(FEATURE_COLS + ["is_laundering"])
    # Time-stratified uniform sampling of negatives proportional to each training day (tx_day 1..8)
    df = con.execute(
        f"""
        WITH pos_all AS (
            SELECT {cols}
            FROM read_parquet('{train_pool_path.as_posix()}')
            WHERE is_laundering = 1
        ),
        neg_ranked AS (
            SELECT
                {cols},
                ROW_NUMBER() OVER (
                    PARTITION BY tx_day
                    ORDER BY hash(ts, from_account, to_account, amount_paid, 2026)
                ) AS rn_day,
                COUNT(*) OVER (PARTITION BY tx_day) AS cnt_day
            FROM read_parquet('{train_pool_path.as_posix()}')
            WHERE is_laundering = 0
        ),
        neg_strat AS (
            SELECT {cols}
            FROM neg_ranked
            WHERE rn_day <= CAST(CEIL(cnt_day * {neg_keep_frac:.10f}) AS BIGINT)
            ORDER BY hash(from_account, to_account, amount_paid, tx_day, tx_hour, 999)
            LIMIT {n_neg_target}
        )
        SELECT * FROM pos_all
        UNION ALL
        SELECT * FROM neg_strat
        """
    ).df()
    con.close()

    assert len(df) == TARGET_SMART_ROWS, f"Expected {TARGET_SMART_ROWS}, got {len(df)}"
    assert int(df["is_laundering"].sum()) == n_pos_pool, "Did not retain 100% of training positives!"

    pi_true = n_pos_pool / n_pool
    pi_sampled = n_pos_pool / TARGET_SMART_ROWS
    beta = (pi_true * (1.0 - pi_sampled)) / ((1.0 - pi_true) * pi_sampled)

    # Shuffle rows deterministically before sending to TabPFN-4
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    y = df.pop("is_laundering").to_numpy(dtype=np.int32)
    meta = {
        "n_pool": n_pool,
        "n_pos_retained": n_pos_pool,
        "n_neg_sampled": n_neg_target,
        "pi_true_train_pool": round(pi_true, 8),
        "pi_sampled_smart1m": round(pi_sampled, 8),
        "dal_pozzolo_beta": round(beta, 8),
        "dal_pozzolo_ln_beta": round(float(np.log(beta)), 6),
    }
    return df, y, meta, round(time.perf_counter() - t0, 3)


def main() -> None:
    init_tabpfn()
    from tabpfn_client import TabPFNClassifier, estimate_cost, get_api_usage

    window_start_used = parse_used_credits(get_api_usage())
    print(f"Window 5 (Smart-1M) Start Usage: {get_api_usage()}", flush=True)

    train_pool_path = find_input("aml_train_pool_desc.parquet")
    test_10k = pd.read_parquet(find_input("aml_test_10k.parquet"))
    X_te10 = test_10k[FEATURE_COLS]

    X_tr, y_tr, s_meta, load_s = build_smart1m_fraud_retained(train_pool_path)
    print(f"Built Smart-1M fraud-retained dataset in {load_s}s: {json.dumps(s_meta)}", flush=True)

    # Single-shot fit_preprocessors (1.0x cost ~2.0M tokens!)
    est = int(
        estimate_cost(X_tr, X_te10, model_version="v4", operation="predict", n_estimators=N_ESTIMATORS).estimated_cost
    )
    now_used = parse_used_credits(get_api_usage())
    rem_daily = DAILY_CAP - (now_used - window_start_used)
    if rem_daily < int(est * SAFETY_MULT):
        print(f"[CIRCUIT BREAKER] Stopping: rem={rem_daily:,} < 1.15*{est:,}", flush=True)
        return

    ub = parse_used_credits(get_api_usage())
    clf = TabPFNClassifier(
        model_path="v4_default",
        n_estimators=N_ESTIMATORS,
        fit_mode="fit_preprocessors",
    )
    t0 = time.perf_counter()
    clf.fit(X_tr, y_tr)
    fit_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    p_raw = clf.predict_proba(X_te10)[:, 1]
    pred_s = time.perf_counter() - t1

    ua = parse_used_credits(get_api_usage())
    billed = ua - ub
    tm = extract_timings(clf)

    # Dal Pozzolo analytical recalibration strictly from training-pool priors
    p_cal = dal_pozzolo_recalibrate(
        p_raw,
        pi_true=s_meta["pi_true_train_pool"],
        pi_sampled=s_meta["pi_sampled_smart1m"],
    )

    np.savez_compressed(
        PREDS_DIR / "AML-V4-S1M-FRAUD_10k.npz",
        preds_raw=p_raw.astype(np.float32),
        preds_cal=p_cal.astype(np.float32),
    )

    m_raw = evaluate_aml(test_10k, p_raw)
    m_cal = evaluate_aml(test_10k, p_cal)

    rec = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": "AML-V4-S1M-FRAUD",
        "status": "ok",
        "dataset": "ibm_aml_hi_small",
        "model_version": "v4",
        "fit_mode": "fit_preprocessors",
        "train_rows": len(X_tr),
        "test_rows": len(X_te10),
        "n_estimators": N_ESTIMATORS,
        "sampling_meta": s_meta,
        "kaggle_cpu_slice_load_s": load_s,
        "api_wall_s": {"fit_s": round(fit_s, 3), "predict_s": round(pred_s, 3), "total_s": round(fit_s + pred_s, 3)},
        "timings": tm,
        "tokens_estimated": est,
        "tokens_actual_delta": billed,
        "monthly_used_after": ua,
        "metrics_raw": m_raw,
        "metrics_dal_pozzolo_cal": m_cal,
        "platform": platform.platform(),
    }
    with RESULTS_JSONL.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()

    print("\n=== AML-V4-S1M-FRAUD RESULTS (RAW vs DAL POZZOLO RECALIBRATED) ===")
    print(
        f"  RAW: PR-AUC={m_raw['pr_auc']:.4f} LL={m_raw['log_loss']:.5f} Brier={m_raw['brier']:.5f} "
        f"ECE={m_raw['ece_15bin']:.5f} Alerts@90={m_raw['alerts_at_90_recall_per_10k']:.1f}/10k"
    )
    print(
        f"  CAL: PR-AUC={m_cal['pr_auc']:.4f} LL={m_cal['log_loss']:.5f} Brier={m_cal['brier']:.5f} "
        f"ECE={m_cal['ece_15bin']:.5f} Alerts@90={m_cal['alerts_at_90_recall_per_10k']:.1f}/10k"
    )
    print(f"  Wall: fit={fit_s:.1f}s pred={pred_s:.1f}s | billed={billed:,} (est={est:,})", flush=True)
    del X_tr, y_tr, clf
    gc.collect()


if __name__ == "__main__":
    main()
