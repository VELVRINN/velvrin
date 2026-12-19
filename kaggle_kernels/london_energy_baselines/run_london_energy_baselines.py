"""Phase A (0 API Tokens): Smart Meters in London Daily Panel DuckDB ETL + Hygiene + Non-Strawman LightGBM."""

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

try:
    import duckdb
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "duckdb"])
    import duckdb

import lightgbm as lgb
import numpy as np
import pandas as pd

WORK_DIR = Path("/kaggle/working")
WORK_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_JSONL = WORK_DIR / "london_energy_baselines_results.jsonl"
PREDS_DIR = WORK_DIR / "preds"
PREDS_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 43, 44]
SCALES = [100_000, 500_000, 1_000_000, 3_500_000]  # 3_500_000 loads Full (~2.85M rows)
QUANTILES = [0.1, 0.25, 0.5, 0.75, 0.9]

FORBIDDEN_LEAKAGE_COLS = {
    "energy_mean",
    "energy_median",
    "energy_max",
    "energy_min",
    "energy_std",
    "energy_count",
}

CAT_COLS = [
    "LCLid",
    "stdorToU",
    "Acorn",
    "Acorn_grouped",
    "precipType",
    "icon",
]
NUM_COLS = [
    "dow",
    "month",
    "day_of_year",
    "is_weekend",
    "is_bank_holiday",
    "temperatureMax",
    "temperatureMin",
    "temperatureHigh",
    "temperatureLow",
    "dewPoint",
    "humidity",
    "pressure",
    "windSpeed",
    "cloudCover",
    "visibility",
    "uvIndex",
    "lag_1d",
    "lag_2d",
    "lag_7d",
    "lag_14d",
    "roll_mean_7d",
    "roll_std_7d",
    "roll_mean_28d",
]
FEATURE_COLS = NUM_COLS + CAT_COLS  # 29 clean features (zero same-day stats, zero timestamp strings)


def find_file(name: str) -> Path:
    matches = [
        p for p in Path("/kaggle/input").rglob(name)
        if "halfhourly" not in str(p).lower() and "hhblock" not in str(p).lower()
    ]
    if not matches:
        raise FileNotFoundError(f"{name} not found under /kaggle/input")
    return matches[0]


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


def build_london_datasets() -> tuple[Path, pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Run DuckDB ETL over daily_dataset + household + daily weather + UK bank holidays."""
    t0 = time.perf_counter()

    daily_csv = find_file("daily_dataset.csv")
    hh_csv = find_file("informations_households.csv")
    weather_csv = find_file("weather_daily_darksky.csv")
    holidays_csv = find_file("uk_bank_holidays.csv")

    assert "halfhourly" not in str(daily_csv).lower()
    assert "hhblock" not in str(daily_csv).lower()
    assert not (FORBIDDEN_LEAKAGE_COLS.intersection(set(FEATURE_COLS))), "Leakage column in FEATURE_COLS!"

    con = duckdb.connect()
    con.execute("SET threads = 4;")
    con.execute("SET memory_limit = '20GB';")

    # Detect bank-holiday date column name dynamically
    hol_cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_csv_auto('{holidays_csv.as_posix()}')").fetchall()]
    hol_date_col = hol_cols[0]

    # Inspect raw counts & filter partial days (energy_count < 48) BEFORE dropping energy_count
    raw_count, partial_dropped = con.execute(
        f"""
        SELECT
            COUNT(*),
            SUM(CASE WHEN TRY_CAST(energy_count AS INTEGER) IS NULL OR TRY_CAST(energy_count AS INTEGER) < 48 THEN 1 ELSE 0 END)
        FROM read_csv_auto('{daily_csv.as_posix()}', nullstr=['Null', 'NA', ''])
        """
    ).fetchone()

    # Build clean panel with strictly causal >=1 day lags within LCLid (ROWS BETWEEN k PRECEDING AND 1 PRECEDING)
    con.execute(
        f"""
        CREATE OR REPLACE TABLE clean_panel AS
        WITH daily_clean AS (
            SELECT
                CAST(LCLid AS VARCHAR) AS LCLid,
                CAST(day AS DATE) AS day,
                TRY_CAST(energy_sum AS DOUBLE) AS energy_sum
            FROM read_csv_auto('{daily_csv.as_posix()}', nullstr=['Null', 'NA', ''])
            WHERE TRY_CAST(energy_count AS INTEGER) = 48
              AND TRY_CAST(energy_sum AS DOUBLE) IS NOT NULL
              AND TRY_CAST(energy_sum AS DOUBLE) >= 0.0
              AND CAST(day AS DATE) >= DATE '2011-11-01'
              AND CAST(day AS DATE) <= DATE '2014-02-28'
        ),
        lagged AS (
            SELECT
                LCLid,
                day,
                CAST(energy_sum AS FLOAT) AS energy_sum,
                CAST(LAG(energy_sum, 1) OVER (PARTITION BY LCLid ORDER BY day) AS FLOAT) AS lag_1d,
                CAST(LAG(energy_sum, 2) OVER (PARTITION BY LCLid ORDER BY day) AS FLOAT) AS lag_2d,
                CAST(LAG(energy_sum, 7) OVER (PARTITION BY LCLid ORDER BY day) AS FLOAT) AS lag_7d,
                CAST(LAG(energy_sum, 14) OVER (PARTITION BY LCLid ORDER BY day) AS FLOAT) AS lag_14d,
                CAST(AVG(energy_sum) OVER (PARTITION BY LCLid ORDER BY day ROWS BETWEEN 7 PRECEDING AND 1 PRECEDING) AS FLOAT) AS roll_mean_7d,
                CAST(STDDEV_SAMP(energy_sum) OVER (PARTITION BY LCLid ORDER BY day ROWS BETWEEN 7 PRECEDING AND 1 PRECEDING) AS FLOAT) AS roll_std_7d,
                CAST(AVG(energy_sum) OVER (PARTITION BY LCLid ORDER BY day ROWS BETWEEN 28 PRECEDING AND 1 PRECEDING) AS FLOAT) AS roll_mean_28d
            FROM daily_clean
        ),
        hh AS (
            SELECT
                CAST(LCLid AS VARCHAR) AS LCLid,
                COALESCE(CAST(stdorToU AS VARCHAR), 'Unknown') AS stdorToU,
                COALESCE(CAST(Acorn AS VARCHAR), 'Unknown') AS Acorn,
                COALESCE(CAST(Acorn_grouped AS VARCHAR), 'Unknown') AS Acorn_grouped
            FROM read_csv_auto('{hh_csv.as_posix()}', nullstr=['Null', 'NA', ''])
        ),
        weather AS (
            SELECT
                CAST(TRY_CAST(time AS TIMESTAMP) AS DATE) AS w_day,
                CAST(TRY_CAST(temperatureMax AS FLOAT) AS FLOAT) AS temperatureMax,
                CAST(TRY_CAST(temperatureMin AS FLOAT) AS FLOAT) AS temperatureMin,
                CAST(TRY_CAST(temperatureHigh AS FLOAT) AS FLOAT) AS temperatureHigh,
                CAST(TRY_CAST(temperatureLow AS FLOAT) AS FLOAT) AS temperatureLow,
                CAST(TRY_CAST(dewPoint AS FLOAT) AS FLOAT) AS dewPoint,
                CAST(TRY_CAST(humidity AS FLOAT) AS FLOAT) AS humidity,
                CAST(TRY_CAST(pressure AS FLOAT) AS FLOAT) AS pressure,
                CAST(TRY_CAST(windSpeed AS FLOAT) AS FLOAT) AS windSpeed,
                CAST(TRY_CAST(cloudCover AS FLOAT) AS FLOAT) AS cloudCover,
                CAST(TRY_CAST(visibility AS FLOAT) AS FLOAT) AS visibility,
                CAST(TRY_CAST(uvIndex AS FLOAT) AS FLOAT) AS uvIndex,
                COALESCE(CAST(precipType AS VARCHAR), 'Unknown') AS precipType,
                COALESCE(CAST(icon AS VARCHAR), 'Unknown') AS icon
            FROM read_csv_auto('{weather_csv.as_posix()}', nullstr=['Null', 'NA', ''])
            QUALIFY ROW_NUMBER() OVER (PARTITION BY CAST(TRY_CAST(time AS TIMESTAMP) AS DATE) ORDER BY time) = 1
        ),
        holidays AS (
            SELECT DISTINCT TRY_CAST("{hol_date_col}" AS DATE) AS h_day
            FROM read_csv_auto('{holidays_csv.as_posix()}')
            WHERE TRY_CAST("{hol_date_col}" AS DATE) IS NOT NULL
        )
        SELECT
            l.day,
            CAST(EXTRACT(ISODOW FROM l.day) - 1 AS TINYINT) AS dow,
            CAST(EXTRACT(MONTH FROM l.day) AS TINYINT) AS month,
            CAST(EXTRACT(DOY FROM l.day) AS SMALLINT) AS day_of_year,
            CAST(CASE WHEN EXTRACT(ISODOW FROM l.day) IN (6, 7) THEN 1 ELSE 0 END AS TINYINT) AS is_weekend,
            CAST(CASE WHEN hol.h_day IS NOT NULL THEN 1 ELSE 0 END AS TINYINT) AS is_bank_holiday,
            w.temperatureMax,
            w.temperatureMin,
            w.temperatureHigh,
            w.temperatureLow,
            w.dewPoint,
            w.humidity,
            w.pressure,
            w.windSpeed,
            w.cloudCover,
            w.visibility,
            w.uvIndex,
            l.lag_1d,
            l.lag_2d,
            l.lag_7d,
            l.lag_14d,
            l.roll_mean_7d,
            l.roll_std_7d,
            l.roll_mean_28d,
            l.LCLid,
            COALESCE(h.stdorToU, 'Unknown') AS stdorToU,
            COALESCE(h.Acorn, 'Unknown') AS Acorn,
            COALESCE(h.Acorn_grouped, 'Unknown') AS Acorn_grouped,
            COALESCE(w.precipType, 'Unknown') AS precipType,
            COALESCE(w.icon, 'Unknown') AS icon,
            l.energy_sum
        FROM lagged l
        LEFT JOIN hh h ON l.LCLid = h.LCLid
        LEFT JOIN weather w ON l.day = w.w_day
        LEFT JOIN holidays hol ON l.day = hol.h_day;
        """
    )

    # Check schema contains ZERO forbidden same-day leakage columns
    panel_cols = {r[0] for r in con.execute("DESCRIBE clean_panel").fetchall()}
    assert not FORBIDDEN_LEAKAGE_COLS.intersection(panel_cols), "Forbidden leakage columns persisted!"
    assert "stdorToU" in panel_cols

    # Chronological split:
    # Train: Nov 1, 2011 - Oct 29, 2013 (~2.85M rows, 2 full prior winters)
    # 48h Embargo: Oct 30 - Oct 31, 2013
    # Holdout Test Pool: Nov 1, 2013 - Feb 28, 2014 (unseen winter)
    train_pool_path = WORK_DIR / "london_train_pool_desc.parquet"
    feat_select = ", ".join(FEATURE_COLS)

    con.execute(
        f"""
        COPY (
            SELECT day, {feat_select}, energy_sum
            FROM clean_panel
            WHERE day <= DATE '2013-10-29'
            ORDER BY day DESC, hash(day, LCLid, 42)
        ) TO '{train_pool_path.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);
        """
    )

    train_stats = con.execute(
        f"SELECT COUNT(*), MIN(day), MAX(day), AVG(energy_sum) FROM read_parquet('{train_pool_path.as_posix()}')"
    ).fetchone()
    embargo_rows = con.execute(
        "SELECT COUNT(*) FROM clean_panel WHERE day > DATE '2013-10-29' AND day < DATE '2013-11-01'"
    ).fetchone()[0]
    test_pool_stats = con.execute(
        "SELECT COUNT(*), COUNT(DISTINCT day), MIN(day), MAX(day) FROM clean_panel WHERE day >= DATE '2013-11-01'"
    ).fetchone()

    # Assert strict 48h embargo gap (Oct 29 -> Nov 1 = 3 calendar days, 2 full embargo days)
    gap_days = (pd.Timestamp(test_pool_stats[2]) - pd.Timestamp(train_stats[2])).days
    assert gap_days >= 3, f"48h embargo violated: gap_days={gap_days}"

    # 1) Fixed date-stratified 20,000-row winter holdout across ALL days in Nov 2013 - Feb 2014
    n_winter_days = int(test_pool_stats[1])
    per_day = int(np.ceil(20_000 / n_winter_days))
    test_20k = con.execute(
        f"""
        WITH ranked AS (
            SELECT
                day, {feat_select}, energy_sum,
                ROW_NUMBER() OVER (PARTITION BY day ORDER BY hash(day, LCLid, 777)) AS rn
            FROM clean_panel
            WHERE day >= DATE '2013-11-01'
        )
        SELECT day, {feat_select}, energy_sum
        FROM ranked
        WHERE rn <= {per_day}
        ORDER BY rn, hash(day, LCLid, 999)
        LIMIT 20000
        """
    ).df()
    test_20k = test_20k.sort_values(["day", "LCLid"]).reset_index(drop=True)

    # 2) Separate Full-Grid Peak-Day slice: ALL active households on the 3 coldest winter days
    #    Selected strictly via weather temperatureMin (zero target peeking!)
    peak_days = [
        str(r[0])
        for r in con.execute(
            """
            SELECT day, MIN(temperatureMin) AS min_t
            FROM clean_panel
            WHERE day >= DATE '2013-11-01' AND temperatureMin IS NOT NULL
            GROUP BY day
            ORDER BY min_t ASC, day ASC
            LIMIT 3
            """
        ).fetchall()
    ]
    peak_in = ", ".join(f"DATE '{d}'" for d in peak_days)
    test_peak = con.execute(
        f"""
        SELECT day, {feat_select}, energy_sum
        FROM clean_panel
        WHERE day IN ({peak_in})
        ORDER BY day, LCLid
        """
    ).df()
    con.close()

    test_20k.to_parquet(WORK_DIR / "london_test_20k.parquet", index=False)
    test_peak.to_parquet(WORK_DIR / "london_test_peak.parquet", index=False)

    etl_s = round(time.perf_counter() - t0, 2)
    audit = {
        "dataset": "Smart Meters in London Daily Panel",
        "raw_daily_rows": int(raw_count),
        "dropped_partial_days_energy_count_lt_48": int(partial_dropped),
        "train_pool_rows": int(train_stats[0]),
        "train_min_day": str(train_stats[1]),
        "train_max_day": str(train_stats[2]),
        "train_mean_kwh": round(float(train_stats[3]), 4),
        "embargo_rows_oct30_31": int(embargo_rows),
        "embargo_gap_days": int(gap_days),
        "winter_test_pool_rows": int(test_pool_stats[0]),
        "winter_test_days": n_winter_days,
        "test_20k_rows": int(len(test_20k)),
        "test_20k_unique_days": int(test_20k["day"].nunique()),
        "peak_days_selected_by_weather_tempMin": peak_days,
        "test_peak_rows": int(len(test_peak)),
        "n_features": len(FEATURE_COLS),
        "features": FEATURE_COLS,
        "duckdb_etl_s": etl_s,
        "hygiene_checks_passed": [
            "halfhourly_files_never_loaded",
            "partial_days_energy_count_lt_48_filtered_before_drop",
            "all_6_same_day_energy_stats_hard_dropped",
            "weather_timestamp_strings_dropped_stdorToU_kept",
            "strict_ge_1d_lags_and_48h_embargo_verified",
        ],
    }
    (WORK_DIR / "london_hygiene_audit.json").write_text(json.dumps(audit, indent=2))
    print("=== LONDON ENERGY HYGIENE AUDIT PASSED ===")
    print(json.dumps(audit, indent=2))
    return train_pool_path, test_20k, test_peak, audit


def compute_energy_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    days: np.ndarray,
    peak_true: np.ndarray,
    peak_pred: np.ndarray,
    peak_days: np.ndarray,
    q_preds: dict[float, np.ndarray] | None = None,
    n_boot: int = 200,
) -> dict[str, object]:
    """Compute MAE, RMSE, WAPE, Aggregated Grid Peak-Day Error (%), Pinball/CRPS + day-clustered 95% CIs."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)

    def _single(a, b):
        err = a - b
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err**2)))
        wape = float(100.0 * np.sum(np.abs(err)) / np.sum(np.abs(a)))
        return {"mae": mae, "rmse": rmse, "wape_pct": wape}

    point = _single(yt, yp)

    # Pinball loss & approximate CRPS across quantiles
    pinball_by_q = {}
    if q_preds:
        pb_list = []
        for q, qp in sorted(q_preds.items()):
            diff = yt - np.asarray(qp, dtype=np.float64)
            loss = float(np.mean(np.maximum(q * diff, (q - 1.0) * diff)))
            pinball_by_q[str(q)] = round(loss, 5)
            pb_list.append(loss)
        # Standard discrete CRPS approximation = 2 * mean(pinball loss across symmetric quantiles)
        point["mean_pinball"] = float(np.mean(pb_list))
        point["crps_approx"] = float(2.0 * np.mean(pb_list))

    # Aggregated Grid Peak-Day Error (%) across full-grid peak cold days
    peak_df = pd.DataFrame({"day": peak_days, "yt": peak_true, "yp": peak_pred})
    daily_agg = peak_df.groupby("day", as_index=False).sum()
    daily_agg["pct_err"] = 100.0 * np.abs(daily_agg["yp"] - daily_agg["yt"]) / daily_agg["yt"]
    peak_day_mean_pct_err = float(daily_agg["pct_err"].mean())
    peak_day_breakdown = {
        str(r["day"])[:10]: {
            "actual_grid_kwh": round(float(r["yt"]), 1),
            "pred_grid_kwh": round(float(r["yp"]), 1),
            "abs_pct_err": round(float(r["pct_err"]), 3),
        }
        for _, r in daily_agg.iterrows()
    }

    # Day-clustered block-bootstrap 95% CIs
    rng = np.random.default_rng(42)
    unique_days, inv = np.unique(days, return_inverse=True)
    day_indices = [np.where(inv == d)[0] for d in range(len(unique_days))]
    boot_vals = {"mae": [], "rmse": [], "wape_pct": []}
    for _ in range(n_boot):
        chosen = rng.integers(0, len(day_indices), size=len(day_indices))
        idx = np.concatenate([day_indices[c] for c in chosen])
        m = _single(yt[idx], yp[idx])
        for k in boot_vals:
            boot_vals[k].append(m[k])

    ci95 = {
        k: [round(float(np.percentile(v, 2.5)), 5), round(float(np.percentile(v, 97.5)), 5)]
        for k, v in boot_vals.items()
    }

    return {
        **{k: round(v, 5) for k, v in point.items()},
        "grid_peak_day_abs_pct_err": round(peak_day_mean_pct_err, 4),
        "grid_peak_day_breakdown": peak_day_breakdown,
        "pinball_by_q": pinball_by_q,
        "ci95": ci95,
        "n_day_clusters": int(len(unique_days)),
        "n_boot": n_boot,
    }


def align_cats(
    X_train: pd.DataFrame, others: list[pd.DataFrame]
) -> tuple[pd.DataFrame, list[pd.DataFrame]]:
    X_tr = X_train.copy()
    aligned = [o.copy() for o in others]
    for col in CAT_COLS:
        X_tr[col] = X_tr[col].astype("category")
        cats = X_tr[col].cat.categories
        for o in aligned:
            o[col] = pd.Categorical(o[col], categories=cats)
    return X_tr, aligned


def load_right_anchored_slice(train_pool_path: Path, n_rows: int) -> pd.DataFrame:
    con = duckdb.connect()
    cols = ", ".join(["day"] + FEATURE_COLS + ["energy_sum"])
    df = con.execute(
        f"""
        SELECT {cols}
        FROM (
            SELECT {cols}
            FROM read_parquet('{train_pool_path.as_posix()}')
            LIMIT {int(n_rows)}
        )
        ORDER BY day ASC
        """
    ).df()
    con.close()
    return df


def run_lgbm_two_stage(
    train_df: pd.DataFrame,
    test_20k: pd.DataFrame,
    test_peak: pd.DataFrame,
    seed: int,
    fit_quantiles: bool = False,
) -> dict[str, object]:
    """Non-Strawman LightGBM Regression: Stage-1 chronological Val_inner + Stage-2 full-recency refit."""
    n_total = len(train_df)
    n_val = max(10_000, int(0.10 * n_total))
    n_core = n_total - n_val
    min_data = 500 if n_total >= 2_500_000 else 200

    base_params = dict(
        learning_rate=0.03,
        n_estimators=10_000,
        num_leaves=127,
        min_child_samples=min_data,
        min_child_weight=10.0,  # min_sum_hessian_in_leaf=10.0 for Energy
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

    X_core_raw = train_df.iloc[:n_core][FEATURE_COLS]
    y_core = train_df.iloc[:n_core]["energy_sum"].to_numpy(dtype=np.float32)
    X_val_raw = train_df.iloc[n_core:][FEATURE_COLS]
    y_val = train_df.iloc[n_core:]["energy_sum"].to_numpy(dtype=np.float32)

    X_core, [X_val] = align_cats(X_core_raw, [X_val_raw])
    t0 = time.perf_counter()
    m1 = lgb.LGBMRegressor(objective="regression", metric="rmse", **base_params)
    m1.fit(
        X_core,
        y_core,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(stopping_rounds=100, verbose=False)],
    )
    s1_s = time.perf_counter() - t0
    best_iter = int(m1.best_iteration_ or 100)
    del X_core, X_val, m1
    gc.collect()

    s2_iters = min(10_000, max(50, int(round(best_iter * (n_total / n_core)))))
    X_full, [X_te20, X_tepk] = align_cats(
        train_df[FEATURE_COLS], [test_20k[FEATURE_COLS], test_peak[FEATURE_COLS]]
    )
    y_full = train_df["energy_sum"].to_numpy(dtype=np.float32)

    t1 = time.perf_counter()
    m2 = lgb.LGBMRegressor(objective="regression", **{**base_params, "n_estimators": s2_iters})
    m2.fit(X_full, y_full)
    s2_s = time.perf_counter() - t1

    t2 = time.perf_counter()
    p20 = np.clip(m2.predict(X_te20), 0.0, None)
    pred_20_s = time.perf_counter() - t2

    t3 = time.perf_counter()
    ppk = np.clip(m2.predict(X_tepk), 0.0, None)
    pred_pk_s = time.perf_counter() - t3
    del m2

    # Optional quantile models on seed 42 for exact Pinball Loss / CRPS parity
    q_preds = {}
    q_time_s = 0.0
    if fit_quantiles:
        tq = time.perf_counter()
        q_iters = min(s2_iters, 1500)
        for q in QUANTILES:
            mq = lgb.LGBMRegressor(
                objective="quantile",
                alpha=q,
                **{**base_params, "n_estimators": q_iters},
            )
            mq.fit(X_full, y_full)
            q_preds[q] = np.clip(mq.predict(X_te20), 0.0, None)
            del mq
        q_time_s = time.perf_counter() - tq

    del X_full, X_te20, X_tepk
    gc.collect()

    return {
        "preds_20k": p20,
        "preds_peak": ppk,
        "q_preds": q_preds if fit_quantiles else None,
        "best_iteration_stage1": best_iter,
        "stage2_iterations": s2_iters,
        "stage1_fit_s": round(s1_s, 3),
        "stage2_fit_s": round(s2_s, 3),
        "predict_20k_s": round(pred_20_s, 3),
        "predict_peak_s": round(pred_pk_s, 3),
        "quantiles_fit_predict_s": round(q_time_s, 3),
        "total_local_compute_s": round(s1_s + s2_s + pred_20_s + pred_pk_s, 3),
    }


def main() -> None:
    hw = hardware_info()
    print("Hardware:", json.dumps(hw))
    train_pool_path, test_20k, test_peak, audit = build_london_datasets()

    for scale in SCALES:
        train_df = load_right_anchored_slice(train_pool_path, scale)
        actual_rows = len(train_df)
        print(f"\n=== LightGBM London Energy Ladder: target={scale:,} (actual={actual_rows:,}) ===")

        seed_p20, seed_ppk = [], []
        seed0_q = None
        for idx_s, seed in enumerate(SEEDS):
            out = run_lgbm_two_stage(
                train_df, test_20k, test_peak, seed=seed, fit_quantiles=(idx_s == 0)
            )
            seed_p20.append(out["preds_20k"])
            seed_ppk.append(out["preds_peak"])
            if idx_s == 0:
                seed0_q = out["q_preds"]

            metrics = compute_energy_metrics(
                test_20k["energy_sum"].to_numpy(),
                out["preds_20k"],
                test_20k["day"].astype(str).to_numpy(),
                test_peak["energy_sum"].to_numpy(),
                out["preds_peak"],
                test_peak["day"].astype(str).to_numpy(),
                q_preds=out["q_preds"],
            )
            save_dict = {
                "preds_20k": out["preds_20k"].astype(np.float32),
                "preds_peak": out["preds_peak"].astype(np.float32),
            }
            if out["q_preds"]:
                for q, arr in out["q_preds"].items():
                    save_dict[f"q_{q}"] = arr.astype(np.float32)
            np.savez_compressed(PREDS_DIR / f"energy_lgbm_{actual_rows}_seed{seed}.npz", **save_dict)

            rec = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "dataset": "london_smart_meters_daily",
                "model": "lightgbm_tuned_stage2",
                "train_rows": actual_rows,
                "seed": seed,
                "best_iteration_stage1": out["best_iteration_stage1"],
                "stage2_iterations": out["stage2_iterations"],
                "kaggle_cpu_compute_s": {
                    "stage1_fit_s": out["stage1_fit_s"],
                    "stage2_fit_s": out["stage2_fit_s"],
                    "predict_20k_s": out["predict_20k_s"],
                    "predict_peak_s": out["predict_peak_s"],
                    "quantiles_s": out["quantiles_fit_predict_s"],
                    "total_s": out["total_local_compute_s"],
                },
                "metrics": metrics,
                "hardware": hw,
            }
            with RESULTS_JSONL.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

            print(
                f"  seed={seed} | s1_iter={out['best_iteration_stage1']} s2_iter={out['stage2_iterations']} "
                f"| MAE={metrics['mae']:.4f} RMSE={metrics['rmse']:.4f} WAPE={metrics['wape_pct']:.2f}% "
                f"| PeakGridErr={metrics['grid_peak_day_abs_pct_err']:.2f}% "
                f"| CRPS={metrics.get('crps_approx', '—')} | cpu={out['total_local_compute_s']:.1f}s",
                flush=True,
            )

        ens20 = np.mean(seed_p20, axis=0)
        enspk = np.mean(seed_ppk, axis=0)
        np.savez_compressed(
            PREDS_DIR / f"energy_lgbm_{actual_rows}_ens3.npz",
            preds_20k=ens20.astype(np.float32),
            preds_peak=enspk.astype(np.float32),
        )
        m_e = compute_energy_metrics(
            test_20k["energy_sum"].to_numpy(),
            ens20,
            test_20k["day"].astype(str).to_numpy(),
            test_peak["energy_sum"].to_numpy(),
            enspk,
            test_peak["day"].astype(str).to_numpy(),
            q_preds=seed0_q,
        )
        with RESULTS_JSONL.open("a", encoding="utf-8") as f:
            f.write(json.dumps({
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "dataset": "london_smart_meters_daily",
                "model": "lightgbm_tuned_stage2_ens3",
                "train_rows": actual_rows,
                "seed": "ens3",
                "metrics": m_e,
                "hardware": hw,
            }) + "\n")
        print(
            f"  [ENS3] n={actual_rows:,} | MAE={m_e['mae']:.4f} RMSE={m_e['rmse']:.4f} "
            f"WAPE={m_e['wape_pct']:.2f}% | PeakGridErr={m_e['grid_peak_day_abs_pct_err']:.2f}%",
            flush=True,
        )

        del train_df
        gc.collect()

    print("\nPhase A (London Energy Baselines) COMPLETE!")


if __name__ == "__main__":
    main()
