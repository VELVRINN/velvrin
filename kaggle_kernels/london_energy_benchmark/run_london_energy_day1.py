"""Phase B (Day 1): Smart Meters in London TabPFN-4 Scaling Ladder + KV-Cache Peak-Day Slice + v3.5 100k."""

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
    [sys.executable, "-m", "pip", "install", "-q", "duckdb", "python-dotenv", "tabpfn-client>=0.11.2"]
)

import duckdb
import numpy as np
import pandas as pd
from dotenv import load_dotenv

os.environ["TABPFN_CLIENT_DEDUP_DATASETS"] = "false"

WORK_DIR = Path("/kaggle/working")
WORK_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_JSONL = WORK_DIR / "london_energy_day1_results.jsonl"
PREDS_DIR = WORK_DIR / "preds"
PREDS_DIR.mkdir(parents=True, exist_ok=True)

DAILY_CAP = 5_000_000
SAFETY_MULT = 1.15
N_ESTIMATORS = 4
QUANTILES_DEFAULT = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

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
FEATURE_COLS = NUM_COLS + CAT_COLS  # 29 clean features


def init_tabpfn_from_private_dataset() -> None:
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


def find_file(name: str) -> Path:
    matches = [
        p for p in Path("/kaggle/input").rglob(name)
        if "halfhourly" not in str(p).lower() and "hhblock" not in str(p).lower()
    ]
    if not matches:
        raise FileNotFoundError(f"{name} not found under /kaggle/input")
    return matches[0]


def prepare_london_splits() -> tuple[Path, pd.DataFrame, pd.DataFrame]:
    """Identical deterministic DuckDB ETL as Phase A for 100% holdout parity."""
    t0 = time.perf_counter()
    daily_csv = find_file("daily_dataset.csv")
    hh_csv = find_file("informations_households.csv")
    weather_csv = find_file("weather_daily_darksky.csv")
    holidays_csv = find_file("uk_bank_holidays.csv")

    con = duckdb.connect()
    con.execute("SET threads = 4;")
    con.execute("SET memory_limit = '20GB';")
    hol_date_col = con.execute(
        f"DESCRIBE SELECT * FROM read_csv_auto('{holidays_csv.as_posix()}')"
    ).fetchone()[0]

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
                LCLid, day,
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
            w.temperatureMax, w.temperatureMin, w.temperatureHigh, w.temperatureLow,
            w.dewPoint, w.humidity, w.pressure, w.windSpeed, w.cloudCover, w.visibility, w.uvIndex,
            l.lag_1d, l.lag_2d, l.lag_7d, l.lag_14d, l.roll_mean_7d, l.roll_std_7d, l.roll_mean_28d,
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

    n_winter_days = int(
        con.execute("SELECT COUNT(DISTINCT day) FROM clean_panel WHERE day >= DATE '2013-11-01'").fetchone()[0]
    )
    per_day = int(np.ceil(20_000 / n_winter_days))
    test_20k = con.execute(
        f"""
        WITH ranked AS (
            SELECT day, {feat_select}, energy_sum,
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
    ).df().sort_values(["day", "LCLid"]).reset_index(drop=True)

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
        f"SELECT day, {feat_select}, energy_sum FROM clean_panel WHERE day IN ({peak_in}) ORDER BY day, LCLid"
    ).df()
    con.close()

    print(
        f"DuckDB London Energy ETL ready in {time.perf_counter() - t0:.2f}s | "
        f"test_20k={len(test_20k):,} | test_peak={len(test_peak):,} ({peak_days})",
        flush=True,
    )
    return train_pool_path, test_20k, test_peak


def load_slice(train_pool_path: Path, n_rows: int) -> tuple[pd.DataFrame, np.ndarray, float]:
    t0 = time.perf_counter()
    con = duckdb.connect()
    cols = ", ".join(FEATURE_COLS + ["energy_sum"])
    df = con.execute(
        f"SELECT {cols} FROM read_parquet('{train_pool_path.as_posix()}') LIMIT {int(n_rows)}"
    ).df()
    con.close()
    y = df.pop("energy_sum").to_numpy(dtype=np.float32)
    return df, y, round(time.perf_counter() - t0, 3)


def compute_energy_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    days: np.ndarray,
    q_list: list[np.ndarray] | None = None,
    peak_df_eval: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    n_boot: int = 200,
) -> dict[str, object]:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.clip(np.asarray(y_pred, dtype=np.float64), 0.0, None)

    def _single(a, b):
        err = a - b
        return {
            "mae": float(np.mean(np.abs(err))),
            "rmse": float(np.sqrt(np.mean(err**2))),
            "wape_pct": float(100.0 * np.sum(np.abs(err)) / np.sum(np.abs(a))),
        }

    point = _single(yt, yp)
    pinball_by_q = {}
    if q_list is not None and len(q_list) == len(QUANTILES_DEFAULT):
        pbs = []
        for q, qp in zip(QUANTILES_DEFAULT, q_list):
            diff = yt - np.clip(np.asarray(qp, dtype=np.float64), 0.0, None)
            loss = float(np.mean(np.maximum(q * diff, (q - 1.0) * diff)))
            pinball_by_q[str(q)] = round(loss, 5)
            pbs.append(loss)
        point["mean_pinball"] = float(np.mean(pbs))
        point["crps_approx"] = float(2.0 * np.mean(pbs))

    out: dict[str, object] = {**{k: round(v, 5) for k, v in point.items()}, "pinball_by_q": pinball_by_q}

    if peak_df_eval is not None:
        pk_true, pk_pred, pk_days = peak_df_eval
        pdf = pd.DataFrame({"day": pk_days, "yt": pk_true, "yp": np.clip(pk_pred, 0.0, None)})
        agg = pdf.groupby("day", as_index=False).sum()
        agg["pct_err"] = 100.0 * np.abs(agg["yp"] - agg["yt"]) / agg["yt"]
        out["grid_peak_day_abs_pct_err"] = round(float(agg["pct_err"].mean()), 4)
        out["grid_peak_day_breakdown"] = {
            str(r["day"])[:10]: {
                "actual_grid_kwh": round(float(r["yt"]), 1),
                "pred_grid_kwh": round(float(r["yp"]), 1),
                "abs_pct_err": round(float(r["pct_err"]), 3),
            }
            for _, r in agg.iterrows()
        }

    rng = np.random.default_rng(42)
    unique_days, inv = np.unique(days, return_inverse=True)
    day_indices = [np.where(inv == d)[0] for d in range(len(unique_days))]
    boot = {"mae": [], "rmse": [], "wape_pct": []}
    for _ in range(n_boot):
        chosen = rng.integers(0, len(day_indices), size=len(day_indices))
        idx = np.concatenate([day_indices[c] for c in chosen])
        m = _single(yt[idx], yp[idx])
        for k in boot:
            boot[k].append(m[k])
    out["ci95"] = {
        k: [round(float(np.percentile(v, 2.5)), 5), round(float(np.percentile(v, 97.5)), 5)]
        for k, v in boot.items()
    }
    return out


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
) -> tuple[bool, int]:
    from tabpfn_client import estimate_cost, get_api_usage

    usage_now = parse_used_credits(get_api_usage())
    remaining_daily = DAILY_CAP - (usage_now - daily_used_offset)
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
        return False, est
    return True, est


def main() -> None:
    init_tabpfn_from_private_dataset()
    from tabpfn_client import TabPFNRegressor, get_api_usage

    hw = hardware_info()
    daily_used_offset = 0  # Day 1 UTC day started at 0 monthly used
    print(f"Start usage: {get_api_usage()} | Hardware: {json.dumps(hw)}", flush=True)

    train_pool_path, test_20k, test_peak = prepare_london_splits()
    X_te_20k = test_20k[FEATURE_COLS]
    X_te_peak = test_peak[FEATURE_COLS]

    # Day 1 London Energy Plan:
    # v4 100k -> 500k -> 1M -> Full (~2.85M) + Reused KV-Cache Peak-Day Slice + v3.5 100k
    plan = [
        ("ENG-V4-100K", "v4", "fit_with_cache", "cache_predict", 100_000, False),
        ("ENG-V4-500K", "v4", "fit_with_cache", "cache_predict", 500_000, False),
        ("ENG-V4-1M-REC", "v4", "fit_with_cache", "cache_predict", 1_000_000, False),
        ("ENG-V4-FULL-2.85M", "v4", "fit_with_cache", "cache_predict", 3_500_000, True),
        ("ENG-V35-100K", "v3.5", "fit_preprocessors", "predict", 100_000, False),
    ]

    for run_id, ver, fit_mode, op, n_rows, do_peak_kv in plan:
        X_tr, y_tr, load_s = load_slice(train_pool_path, n_rows)
        ok, est = check_circuit_breaker(run_id, X_tr, X_te_20k, ver, op, daily_used_offset)
        if not ok:
            return

        used_before = parse_used_credits(get_api_usage())
        model_path = "v4_default" if ver == "v4" else "v3.5_default"
        reg = TabPFNRegressor(
            model_path=model_path,
            n_estimators=N_ESTIMATORS,
            fit_mode=fit_mode,
        )
        t0 = time.perf_counter()
        reg.fit(X_tr, y_tr)
        fit_s = time.perf_counter() - t0

        # output_type="main" returns mean + median + [0.1..0.9] quantiles in ONE single API call!
        t1 = time.perf_counter()
        out_main = reg.predict(X_te_20k, output_type="main")
        pred_s = time.perf_counter() - t1
        timings = reg.get_timings()
        used_after = parse_used_credits(get_api_usage())
        actual_delta = used_after - used_before

        y_mean = np.asarray(out_main["mean"], dtype=np.float32)
        y_median = np.asarray(out_main["median"], dtype=np.float32)
        q_list = [np.asarray(q, dtype=np.float32) for q in out_main["quantiles"]]

        save_dict = {"mean": y_mean, "median": y_median}
        for q, arr in zip(QUANTILES_DEFAULT, q_list):
            save_dict[f"q_{q}"] = arr
        np.savez_compressed(PREDS_DIR / f"{run_id}_20k.npz", **save_dict)

        peak_eval = None
        peak_rec = None
        if do_peak_kv:
            ok_pk, est_pk = check_circuit_breaker(
                "ENG-V4-PEAK-KV", X_tr, X_te_peak, "v4", "cache_predict", daily_used_offset
            )
            if ok_pk:
                ub_pk = parse_used_credits(get_api_usage())
                tp = time.perf_counter()
                out_pk = reg.predict(X_te_peak, output_type="main")
                pred_pk_s = time.perf_counter() - tp
                t_pk = reg.get_timings()
                ua_pk = parse_used_credits(get_api_usage())
                delta_pk = ua_pk - ub_pk

                pk_mean = np.asarray(out_pk["mean"], dtype=np.float32)
                np.savez_compressed(PREDS_DIR / "ENG-V4-PEAK-KV.npz", mean=pk_mean)
                peak_eval = (
                    test_peak["energy_sum"].to_numpy(),
                    pk_mean,
                    test_peak["day"].astype(str).to_numpy(),
                )
                peak_rec = {
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "run_id": "ENG-V4-PEAK-KV",
                    "status": "ok",
                    "dataset": "london_smart_meters_daily",
                    "model_version": "v4",
                    "fit_mode": "fit_with_cache_reused",
                    "train_rows": len(X_tr),
                    "test_rows": len(X_te_peak),
                    "n_estimators": N_ESTIMATORS,
                    "api_wall_s": {"fit_s": 0.0, "predict_s": round(pred_pk_s, 3), "total_s": round(pred_pk_s, 3)},
                    "server_timings": t_pk,
                    "tokens_estimated": est_pk,
                    "tokens_actual_delta": delta_pk,
                    "monthly_used_after": ua_pk,
                    "daily_remaining_after": DAILY_CAP - (ua_pk - daily_used_offset),
                    "hardware": hw,
                }

        metrics = compute_energy_metrics(
            test_20k["energy_sum"].to_numpy(),
            y_mean,
            test_20k["day"].astype(str).to_numpy(),
            q_list=q_list,
            peak_df_eval=peak_eval,
        )
        checkpoint_record({
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "run_id": run_id,
            "status": "ok",
            "dataset": "london_smart_meters_daily",
            "model_version": ver,
            "fit_mode": fit_mode,
            "train_rows": len(X_tr),
            "test_rows": len(X_te_20k),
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
        if peak_rec is not None:
            peak_rec["grid_peak_day_abs_pct_err"] = metrics.get("grid_peak_day_abs_pct_err")
            peak_rec["grid_peak_day_breakdown"] = metrics.get("grid_peak_day_breakdown")
            checkpoint_record(peak_rec)

        print(
            f"[DONE] {run_id:<17} | n={len(X_tr):>9,} | MAE={metrics['mae']:.4f} RMSE={metrics['rmse']:.4f} "
            f"WAPE={metrics['wape_pct']:.2f}% CRPS={metrics.get('crps_approx', '—')} "
            f"| fit={fit_s:.1f}s pred={pred_s:.1f}s | billed={actual_delta:,} (est={est:,}) "
            f"| rem_day={DAILY_CAP - used_after:,}",
            flush=True,
        )
        del X_tr, y_tr, reg
        gc.collect()

    print("\nPhase B Day 1 (London Energy) COMPLETE! Final usage:", get_api_usage(), flush=True)


if __name__ == "__main__":
    main()
