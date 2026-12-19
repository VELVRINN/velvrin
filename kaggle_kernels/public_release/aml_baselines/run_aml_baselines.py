"""Phase A (0 API Tokens): IBM AML HI-Small DuckDB ETL + 5 Hygiene Checks + Non-Strawman LightGBM Ladder."""

from __future__ import annotations

import gc
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# Ensure duckdb is installed on Kaggle CPU
try:
    import duckdb
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "duckdb"])
    import duckdb

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

WORK_DIR = Path("/kaggle/working")
WORK_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_JSONL = WORK_DIR / "aml_baselines_results.jsonl"
PREDS_DIR = WORK_DIR / "preds"
PREDS_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 43, 44]
SCALES = [100_000, 500_000, 1_000_000, 4_000_000]  # 4_000_000 = Full cap (<=4M KV-cache limit)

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


def find_hi_small_csv() -> Path:
    candidates = list(Path("/kaggle/input").rglob("HI-Small_Trans.csv"))
    if not candidates:
        raise FileNotFoundError("HI-Small_Trans.csv not found under /kaggle/input")
    return candidates[0]


def hardware_info() -> dict[str, object]:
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
        "lightgbm": lgb.__version__,
    }


def build_aml_datasets(csv_path: Path) -> tuple[Path, pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Run DuckDB ETL with mandatory AML hygiene checks and build 20k + nested 10k HT holdouts."""
    t0 = time.perf_counter()

    # Check 1: Verify raw header has 11 columns including duplicate Account
    with csv_path.open("r", encoding="utf-8") as f:
        raw_header = [c.strip() for c in f.readline().strip().split(",")]
    assert len(raw_header) == 11, f"Expected 11 columns, got {len(raw_header)}: {raw_header}"
    assert raw_header.count("Account") == 2, f"Expected duplicate 'Account' columns, got {raw_header}"
    assert "Patterns" not in csv_path.name, "Never join Patterns.txt!"

    con = duckdb.connect()
    con.execute("SET threads = 4;")
    con.execute("SET memory_limit = '20GB';")

    # Read raw CSV with explicit renamed columns (from_account, to_account)
    con.execute(
        f"""
        CREATE OR REPLACE VIEW raw_aml AS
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
        );
        """
    )

    total_raw, spillover_rows, spillover_pos = con.execute(
        """
        SELECT
            COUNT(*),
            SUM(CASE WHEN ts > TIMESTAMP '2022-09-10 23:59:59' THEN 1 ELSE 0 END),
            SUM(CASE WHEN ts > TIMESTAMP '2022-09-10 23:59:59' AND is_laundering = 1 THEN 1 ELSE 0 END)
        FROM raw_aml
        """
    ).fetchone()

    # Truncated clean view: ts <= 2022-09-10 23:59:59
    con.execute(
        """
        CREATE OR REPLACE VIEW clean_aml AS
        SELECT
            ts,
            from_bank,
            from_account,
            to_bank,
            to_account,
            amount_received,
            receiving_currency,
            amount_paid,
            payment_currency,
            payment_format,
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

    # Check 2: Assert truncation cutoff strictly holds
    max_ts = con.execute("SELECT MAX(ts) FROM clean_aml").fetchone()[0]
    assert max_ts <= pd.Timestamp("2022-09-10 23:59:59"), f"Spillover not truncated: {max_ts}"

    # Chronological split with 6-hour embargo:
    # Train pool: ts <= 2022-09-08 23:59:59 (ordered DESC by ts for right-anchored backward-expanding slices!)
    # Embargo:    2022-09-09 00:00:00 .. 2022-09-09 05:59:59
    # Test pool:  2022-09-09 06:00:00 .. 2022-09-10 23:59:59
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

    train_stats = con.execute(
        f"""
        SELECT COUNT(*), SUM(is_laundering), MIN(ts), MAX(ts)
        FROM read_parquet('{train_pool_path.as_posix()}')
        """
    ).fetchone()

    embargo_count = con.execute(
        """
        SELECT COUNT(*) FROM clean_aml
        WHERE ts > TIMESTAMP '2022-09-08 23:59:59' AND ts < TIMESTAMP '2022-09-09 06:00:00'
        """
    ).fetchone()[0]

    # Build full future test pool metadata & Horvitz-Thompson weighted 20k + nested 10k holdouts
    test_pool_stats = con.execute(
        """
        SELECT
            COUNT(*) AS n_total,
            SUM(is_laundering) AS n_pos,
            COUNT(*) - SUM(is_laundering) AS n_neg,
            MIN(ts) AS min_ts,
            MAX(ts) AS max_ts
        FROM clean_aml
        WHERE ts >= TIMESTAMP '2022-09-09 06:00:00'
        """
    ).fetchone()
    n_test_pool, n_pos_test, n_neg_test, test_min_ts, test_max_ts = test_pool_stats
    n_pos_test = int(n_pos_test)
    n_neg_test = int(n_neg_test)

    # Check 3: Assert strict 6h embargo between train max and test min
    gap_hours = (pd.Timestamp(test_min_ts) - pd.Timestamp(train_stats[3])).total_seconds() / 3600.0
    assert gap_hours >= 6.0, f"Embargo violated: gap={gap_hours:.2f}h"
    # Check 4: Assert no target in feature columns
    assert "is_laundering" not in FEATURE_COLS
    # Check 5: Assert no duplicate Account names remain
    assert "Account" not in FEATURE_COLS and "from_account" in FEATURE_COLS and "to_account" in FEATURE_COLS

    n_neg_20k = 20_000 - n_pos_test
    n_neg_10k = 10_000 - n_pos_test
    assert n_neg_10k > 0 and n_neg_20k > n_neg_10k

    # Deterministic Horvitz-Thompson 20k holdout (100% positives w=1.0 + uniform negatives w=N_neg/n_neg)
    test_pos_df = con.execute(
        f"""
        SELECT ts, strftime(date_trunc('hour', ts), '%Y-%m-%d %H:00') AS hour_block,
               {feat_select}, is_laundering
        FROM clean_aml
        WHERE ts >= TIMESTAMP '2022-09-09 06:00:00' AND is_laundering = 1
        ORDER BY ts, hash(ts, from_account, to_account, amount_paid, 101)
        """
    ).df()
    test_neg_20k_df = con.execute(
        f"""
        SELECT ts, strftime(date_trunc('hour', ts), '%Y-%m-%d %H:00') AS hour_block,
               {feat_select}, is_laundering
        FROM clean_aml
        WHERE ts >= TIMESTAMP '2022-09-09 06:00:00' AND is_laundering = 0
        ORDER BY hash(ts, from_account, to_account, amount_paid, 777)
        LIMIT {n_neg_20k}
        """
    ).df()
    con.close()

    w_neg_20k = float(n_neg_test) / float(n_neg_20k)
    w_neg_10k = float(n_neg_test) / float(n_neg_10k)

    pos_20 = test_pos_df.copy()
    pos_20["ht_weight"] = 1.0
    neg_20 = test_neg_20k_df.copy()
    neg_20["ht_weight"] = w_neg_20k
    test_20k = pd.concat([pos_20, neg_20], ignore_index=True).sort_values("ts").reset_index(drop=True)

    pos_10 = test_pos_df.copy()
    pos_10["ht_weight"] = 1.0
    neg_10 = test_neg_20k_df.iloc[:n_neg_10k].copy()
    neg_10["ht_weight"] = w_neg_10k
    test_10k = pd.concat([pos_10, neg_10], ignore_index=True).sort_values("ts").reset_index(drop=True)

    test_20k.to_parquet(WORK_DIR / "aml_test_20k.parquet", index=False)
    test_10k.to_parquet(WORK_DIR / "aml_test_10k.parquet", index=False)

    etl_s = round(time.perf_counter() - t0, 2)
    audit = {
        "dataset": "IBM AML HI-Small_Trans.csv",
        "raw_rows": int(total_raw),
        "dropped_spillover_rows_after_sep10": int(spillover_rows),
        "dropped_spillover_positives": int(spillover_pos),
        "train_pool_rows": int(train_stats[0]),
        "train_pool_positives": int(train_stats[1]),
        "train_pool_pos_rate": round(float(train_stats[1]) / float(train_stats[0]), 6),
        "train_min_ts": str(train_stats[2]),
        "train_max_ts": str(train_stats[3]),
        "embargo_rows_dropped": int(embargo_count),
        "embargo_gap_hours": round(gap_hours, 2),
        "future_test_pool_rows": int(n_test_pool),
        "future_test_pool_positives": n_pos_test,
        "future_test_pool_negatives": n_neg_test,
        "future_test_pos_rate": round(float(n_pos_test) / float(n_test_pool), 6),
        "test_min_ts": str(test_min_ts),
        "test_max_ts": str(test_max_ts),
        "ht_20k_neg_weight": round(w_neg_20k, 4),
        "ht_10k_neg_weight": round(w_neg_10k, 4),
        "n_features": len(FEATURE_COLS),
        "features": FEATURE_COLS,
        "duckdb_etl_s": etl_s,
        "hygiene_checks_passed": [
            "raw_header_11_cols_duplicate_account_renamed",
            "truncated_le_2022_09_10_23_59",
            "strict_6h_embargo_verified",
            "patterns_txt_never_joined",
            "target_excluded_from_features",
        ],
    }
    (WORK_DIR / "aml_hygiene_audit.json").write_text(json.dumps(audit, indent=2))
    print("=== AML HYGIENE AUDIT PASSED ===")
    print(json.dumps(audit, indent=2))
    return train_pool_path, test_20k, test_10k, audit


def compute_aml_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    ht_weight: np.ndarray,
    amount_paid: np.ndarray,
    hour_blocks: np.ndarray,
    n_boot: int = 200,
) -> dict[str, object]:
    """Compute Horvitz-Thompson weighted AML metrics + hourly block-bootstrap 95% CIs."""
    y_true = np.asarray(y_true, dtype=np.int32)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    w = np.asarray(ht_weight, dtype=np.float64)
    amt = np.asarray(amount_paid, dtype=np.float64)

    def _single(yt, yp, wt, am):
        pr_auc = float(average_precision_score(yt, yp, sample_weight=wt))
        roc_auc = float(roc_auc_score(yt, yp, sample_weight=wt))
        ll = float(log_loss(yt, yp, sample_weight=wt, labels=[0, 1]))
        brier = float(brier_score_loss(yt, yp, sample_weight=wt))

        # Sort descending by predicted risk
        order = np.argsort(-yp)
        yt_s, wt_s, am_s = yt[order], wt[order], am[order]
        cum_pos = np.cumsum(yt_s * wt_s)
        total_pos = cum_pos[-1]
        cum_all = np.cumsum(wt_s)
        total_all = cum_all[-1]

        # Alerts@90% Recall per 10k weighted transactions
        idx_90 = int(np.searchsorted(cum_pos, 0.90 * total_pos))
        idx_90 = min(idx_90, len(yt_s) - 1)
        alerts_90_per_10k = float(cum_all[idx_90] / total_all * 10_000.0)

        # Dollar-weighted recall at top 1% and top 5% weighted alert budgets
        total_pos_dollars = float(np.sum(am_s[yt_s == 1] * wt_s[yt_s == 1]))
        cum_pos_dollars = np.cumsum(np.where(yt_s == 1, am_s * wt_s, 0.0))
        idx_1pct = min(int(np.searchsorted(cum_all, 0.01 * total_all)), len(yt_s) - 1)
        idx_5pct = min(int(np.searchsorted(cum_all, 0.05 * total_all)), len(yt_s) - 1)
        dollar_rec_1pct = float(cum_pos_dollars[idx_1pct] / total_pos_dollars) if total_pos_dollars > 0 else 0.0
        dollar_rec_5pct = float(cum_pos_dollars[idx_5pct] / total_pos_dollars) if total_pos_dollars > 0 else 0.0
        dollar_rec_at_90 = float(cum_pos_dollars[idx_90] / total_pos_dollars) if total_pos_dollars > 0 else 0.0

        return {
            "pr_auc": pr_auc,
            "roc_auc": roc_auc,
            "log_loss": ll,
            "brier": brier,
            "alerts_at_90_recall_per_10k": alerts_90_per_10k,
            "dollar_recall_at_1pct_alerts": dollar_rec_1pct,
            "dollar_recall_at_5pct_alerts": dollar_rec_5pct,
            "dollar_recall_at_90_case_recall": dollar_rec_at_90,
        }

    point = _single(y_true, y_prob, w, amt)

    # Hourly block bootstrap 95% CIs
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

    ci95 = {}
    for k, vals in boot_vals.items():
        if vals:
            lo, hi = np.percentile(vals, [2.5, 97.5])
            ci95[k] = [round(float(lo), 5), round(float(hi), 5)]

    return {
        **{k: round(v, 5) for k, v in point.items()},
        "ci95": ci95,
        "n_hour_blocks": int(len(unique_blocks)),
        "n_boot": n_boot,
    }


def align_cats(
    X_train: pd.DataFrame,
    others: list[pd.DataFrame],
) -> tuple[pd.DataFrame, list[pd.DataFrame]]:
    X_tr = X_train.copy()
    aligned_others = [df.copy() for df in others]
    for col in CAT_COLS:
        X_tr[col] = X_tr[col].astype("category")
        cats = X_tr[col].cat.categories
        for o in aligned_others:
            o[col] = pd.Categorical(o[col], categories=cats)
    return X_tr, aligned_others


def load_right_anchored_slice(train_pool_path: Path, n_rows: int) -> pd.DataFrame:
    """Load the n_rows most-recent training transactions (right-anchored at embargo), returned in ascending ts order."""
    con = duckdb.connect()
    cols = ", ".join(["ts"] + FEATURE_COLS + ["is_laundering"])
    df = con.execute(
        f"""
        SELECT {cols}
        FROM (
            SELECT {cols}
            FROM read_parquet('{train_pool_path.as_posix()}')
            LIMIT {int(n_rows)}
        )
        ORDER BY ts ASC
        """
    ).df()
    con.close()
    return df


def run_lgbm_two_stage(
    train_df: pd.DataFrame,
    test_20k: pd.DataFrame,
    test_10k: pd.DataFrame,
    scale: int,
    seed: int,
) -> dict[str, object]:
    """Non-Strawman LightGBM: Stage-1 chronological Val_inner early stop + Stage-2 full-recency refit."""
    n_total = len(train_df)
    n_val = max(10_000, int(0.10 * n_total))
    n_core = n_total - n_val

    min_data = 500 if n_total >= 3_000_000 else 200
    params = dict(
        objective="binary",
        metric="binary_logloss",
        learning_rate=0.03,
        n_estimators=10_000,
        num_leaves=127,
        min_child_samples=min_data,
        min_child_weight=1e-3,  # min_sum_hessian_in_leaf=1e-3 for extreme AML imbalance
        is_unbalance=False,
        colsample_bytree=0.8,
        subsample=0.8,
        subsample_freq=1,
        reg_lambda=5.0,
        cat_smooth=20.0,
        max_cat_threshold=32,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )

    # Stage 1: Train_core -> chronological Val_inner (last 10%)
    X_core_raw = train_df.iloc[:n_core][FEATURE_COLS]
    y_core = train_df.iloc[:n_core]["is_laundering"].to_numpy(dtype=np.int32)
    X_val_raw = train_df.iloc[n_core:][FEATURE_COLS]
    y_val = train_df.iloc[n_core:]["is_laundering"].to_numpy(dtype=np.int32)

    X_core, [X_val] = align_cats(X_core_raw, [X_val_raw])
    t0 = time.perf_counter()
    m1 = lgb.LGBMClassifier(**params)
    m1.fit(
        X_core,
        y_core,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(stopping_rounds=100, verbose=False)],
    )
    stage1_s = time.perf_counter() - t0
    best_iter = int(m1.best_iteration_ or 100)
    del X_core, X_val, m1
    gc.collect()

    # Stage 2: Full-recency refit on Train_core + Val_inner (same exact recency as TabPFN-4!)
    stage2_iters = min(10_000, max(50, int(round(best_iter * (n_total / n_core)))))
    params_s2 = {**params, "n_estimators": stage2_iters}

    X_full_raw = train_df[FEATURE_COLS]
    y_full = train_df["is_laundering"].to_numpy(dtype=np.int32)
    X_full, [X_te20, X_te10] = align_cats(X_full_raw, [test_20k[FEATURE_COLS], test_10k[FEATURE_COLS]])

    t1 = time.perf_counter()
    m2 = lgb.LGBMClassifier(**params_s2)
    m2.fit(X_full, y_full)
    stage2_fit_s = time.perf_counter() - t1

    t2 = time.perf_counter()
    p20 = m2.predict_proba(X_te20)[:, 1]
    pred_20k_s = time.perf_counter() - t2

    t3 = time.perf_counter()
    p10 = m2.predict_proba(X_te10)[:, 1]
    pred_10k_s = time.perf_counter() - t3

    del X_full, X_te20, X_te10, m2
    gc.collect()

    return {
        "preds_20k": p20,
        "preds_10k": p10,
        "best_iteration_stage1": best_iter,
        "stage2_iterations": stage2_iters,
        "stage1_fit_s": round(stage1_s, 3),
        "stage2_fit_s": round(stage2_fit_s, 3),
        "predict_20k_s": round(pred_20k_s, 3),
        "predict_10k_s": round(pred_10k_s, 3),
        "total_local_compute_s": round(stage1_s + stage2_fit_s + pred_20k_s, 3),
    }


def main() -> None:
    hw = hardware_info()
    print("Hardware:", json.dumps(hw))
    csv_path = find_hi_small_csv()
    print(f"Found HI-Small_Trans.csv at: {csv_path}")

    train_pool_path, test_20k, test_10k, audit = build_aml_datasets(csv_path)

    for scale in SCALES:
        train_df = load_right_anchored_slice(train_pool_path, scale)
        actual_rows = len(train_df)
        print(f"\n=== LightGBM AML Scaling Ladder: target={scale:,} (actual={actual_rows:,}) ===")

        seed_preds_20k = []
        seed_preds_10k = []
        for seed in SEEDS:
            out = run_lgbm_two_stage(train_df, test_20k, test_10k, scale, seed)
            seed_preds_20k.append(out["preds_20k"])
            seed_preds_10k.append(out["preds_10k"])

            m20 = compute_aml_metrics(
                test_20k["is_laundering"].to_numpy(),
                out["preds_20k"],
                test_20k["ht_weight"].to_numpy(),
                test_20k["amount_paid"].to_numpy(),
                test_20k["hour_block"].to_numpy(),
            )
            m10 = compute_aml_metrics(
                test_10k["is_laundering"].to_numpy(),
                out["preds_10k"],
                test_10k["ht_weight"].to_numpy(),
                test_10k["amount_paid"].to_numpy(),
                test_10k["hour_block"].to_numpy(),
            )

            np.savez_compressed(
                PREDS_DIR / f"aml_lgbm_{actual_rows}_seed{seed}.npz",
                preds_20k=out["preds_20k"].astype(np.float32),
                preds_10k=out["preds_10k"].astype(np.float32),
            )
            rec = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "dataset": "ibm_aml_hi_small",
                "model": "lightgbm_tuned_stage2",
                "train_rows": actual_rows,
                "seed": seed,
                "best_iteration_stage1": out["best_iteration_stage1"],
                "stage2_iterations": out["stage2_iterations"],
                "kaggle_cpu_compute_s": {
                    "stage1_fit_s": out["stage1_fit_s"],
                    "stage2_fit_s": out["stage2_fit_s"],
                    "predict_20k_s": out["predict_20k_s"],
                    "predict_10k_s": out["predict_10k_s"],
                    "total_s": out["total_local_compute_s"],
                },
                "metrics_20k": m20,
                "metrics_10k": m10,
                "hardware": hw,
            }
            with RESULTS_JSONL.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

            print(
                f"  seed={seed} | s1_iter={out['best_iteration_stage1']} s2_iter={out['stage2_iterations']} "
                f"| 20k PR-AUC={m20['pr_auc']:.4f} ROC={m20['roc_auc']:.4f} LL={m20['log_loss']:.5f} "
                f"Alerts@90={m20['alerts_at_90_recall_per_10k']:.1f}/10k | 10k PR-AUC={m10['pr_auc']:.4f} "
                f"| cpu={out['total_local_compute_s']:.1f}s",
                flush=True,
            )

        # Also save 3-seed ensemble average for clean comparison
        ens20 = np.mean(seed_preds_20k, axis=0)
        ens10 = np.mean(seed_preds_10k, axis=0)
        np.savez_compressed(
            PREDS_DIR / f"aml_lgbm_{actual_rows}_ens3.npz",
            preds_20k=ens20.astype(np.float32),
            preds_10k=ens10.astype(np.float32),
        )
        m20_e = compute_aml_metrics(
            test_20k["is_laundering"].to_numpy(), ens20,
            test_20k["ht_weight"].to_numpy(), test_20k["amount_paid"].to_numpy(),
            test_20k["hour_block"].to_numpy(),
        )
        m10_e = compute_aml_metrics(
            test_10k["is_laundering"].to_numpy(), ens10,
            test_10k["ht_weight"].to_numpy(), test_10k["amount_paid"].to_numpy(),
            test_10k["hour_block"].to_numpy(),
        )
        with RESULTS_JSONL.open("a", encoding="utf-8") as f:
            f.write(json.dumps({
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "dataset": "ibm_aml_hi_small",
                "model": "lightgbm_tuned_stage2_ens3",
                "train_rows": actual_rows,
                "seed": "ens3",
                "metrics_20k": m20_e,
                "metrics_10k": m10_e,
                "hardware": hw,
            }) + "\n")
        print(
            f"  [ENS3] n={actual_rows:,} | 20k PR-AUC={m20_e['pr_auc']:.4f} ROC={m20_e['roc_auc']:.4f} "
            f"Alerts@90={m20_e['alerts_at_90_recall_per_10k']:.1f}/10k | 10k PR-AUC={m10_e['pr_auc']:.4f}",
            flush=True,
        )

        del train_df
        gc.collect()

    print("\nPhase A (IBM AML Baselines) COMPLETE!")


if __name__ == "__main__":
    main()
