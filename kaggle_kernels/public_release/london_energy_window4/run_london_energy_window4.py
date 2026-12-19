"""Window 4: London Smart Meters Full ~2.86M Single-Call Combined Winter (20k) + Full-Grid Peak (15.3k).

Uses fit_preprocessors on concatenated X_combined (35,310 rows -> chunks=None, 1 single API call, ~2.13M tokens),
saving ~1.92M tokens vs 4-chunk fit_with_cache while capturing exact 5-quantile parity [0.1, 0.25, 0.5, 0.75, 0.9]
for both MAE/RMSE/WAPE/Peak-Day Error AND Mean Pinball Loss / CRPS in ONE forward pass.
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

os.environ["TABPFN_CLIENT_DEDUP_DATASETS"] = "false"

WORK_DIR = Path("/kaggle/working")
WORK_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_JSONL = WORK_DIR / "london_energy_window4_results.jsonl"
PREDS_DIR = WORK_DIR / "preds"
PREDS_DIR.mkdir(parents=True, exist_ok=True)

DAILY_CAP = 5_000_000
SAFETY_MULT = 1.15
N_ESTIMATORS = 4
QUANTILES_PARITY = [0.1, 0.25, 0.5, 0.75, 0.9]

CAT_COLS = ["LCLid", "stdorToU", "Acorn", "Acorn_grouped", "precipType", "icon"]
NUM_COLS = [
    "dow", "month", "day_of_year", "is_weekend", "is_bank_holiday",
    "temperatureMax", "temperatureMin", "temperatureHigh", "temperatureLow",
    "dewPoint", "humidity", "pressure", "windSpeed", "cloudCover", "visibility", "uvIndex",
    "lag_1d", "lag_2d", "lag_7d", "lag_14d", "roll_mean_7d", "roll_std_7d", "roll_mean_28d",
]
FEATURE_COLS = NUM_COLS + CAT_COLS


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


def extract_quantiles(out_main: dict[str, object], n_q: int, n_rows: int) -> list[np.ndarray]:
    raw = out_main["quantiles"]
    if isinstance(raw, list):
        arrs = [np.asarray(a, dtype=np.float32).reshape(-1) for a in raw]
    else:
        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim == 2 and arr.shape == (n_q, n_rows):
            arrs = [arr[i] for i in range(n_q)]
        elif arr.ndim == 2 and arr.shape == (n_rows, n_q):
            arrs = [arr[:, i] for i in range(n_q)]
        else:
            raise ValueError(f"Unexpected quantiles shape: {arr.shape} for (n_q={n_q}, n_rows={n_rows})")
    assert len(arrs) == n_q and all(len(a) == n_rows for a in arrs), "Quantile length mismatch"
    return arrs


def checkpoint(rec: dict[str, object]) -> None:
    with RESULTS_JSONL.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()


def main() -> None:
    init_tabpfn()
    from tabpfn_client import TabPFNRegressor, estimate_cost, get_api_usage

    window_start_used = parse_used_credits(get_api_usage())
    print(f"Window 4 Start Usage: {get_api_usage()}", flush=True)

    pool_path = find_input("london_train_pool_desc.parquet")
    test_20k = pd.read_parquet(find_input("london_test_20k.parquet"))
    test_peak = pd.read_parquet(find_input("london_test_peak.parquet"))

    t_load = time.perf_counter()
    con = duckdb.connect()
    cols = ", ".join(FEATURE_COLS + ["energy_sum"])
    df_full = con.execute(f"SELECT {cols} FROM read_parquet('{pool_path.as_posix()}')").df()
    con.close()
    y_full = df_full.pop("energy_sum").to_numpy(dtype=np.float32)
    load_s = round(time.perf_counter() - t_load, 3)

    n_winter = len(test_20k)
    X_combined = pd.concat([test_20k[FEATURE_COLS], test_peak[FEATURE_COLS]], ignore_index=True)

    # Single-call fit_preprocessors circuit breaker (chunks=None -> ~2.13M tokens total, saves ~1.92M!)
    est = int(
        estimate_cost(df_full, X_combined, model_version="v4", operation="predict", n_estimators=N_ESTIMATORS).estimated_cost
    )
    rem_daily = DAILY_CAP - (parse_used_credits(get_api_usage()) - window_start_used)
    if rem_daily < int(est * SAFETY_MULT):
        print(f"[CIRCUIT BREAKER] Stopping: rem={rem_daily:,} < 1.15*{est:,}", flush=True)
        checkpoint({"run_id": "ENG-V4-FULL-2.85M", "status": "circuit_breaker_stopped", "est": est})
        return

    ub = parse_used_credits(get_api_usage())
    reg = TabPFNRegressor(
        model_path="v4_default",
        n_estimators=N_ESTIMATORS,
        fit_mode="fit_preprocessors",
    )
    t0 = time.perf_counter()
    reg.fit(df_full, y_full)
    fit_s = time.perf_counter() - t0

    # Persist model JSON immediately after fit()
    saved_path = WORK_DIR / "ENG-V4-FULL-2.85M_model.json"
    reg.save_model(saved_path)
    print(f"[FITTED & SAVED] ENG-V4-FULL-2.85M ({len(df_full):,} rows) -> {saved_path.name} | fit={fit_s:.1f}s", flush=True)

    # ONE single predict call for BOTH 20k winter + 15.3k full-grid peak days + 5 exact quantiles!
    t1 = time.perf_counter()
    out = reg.predict(X_combined, output_type="main", quantiles=QUANTILES_PARITY)
    pred_s = time.perf_counter() - t1
    ua = parse_used_credits(get_api_usage())
    billed = ua - ub
    tm = extract_timings(reg)

    mean_all = np.clip(np.asarray(out["mean"], dtype=np.float32), 0.0, None)
    med_all = np.clip(np.asarray(out["median"], dtype=np.float32), 0.0, None)
    q_all = [np.clip(a, 0.0, None) for a in extract_quantiles(out, len(QUANTILES_PARITY), len(X_combined))]

    y_mean = mean_all[:n_winter]
    y_med = med_all[:n_winter]
    q_winter = [a[:n_winter] for a in q_all]
    pk_mean = mean_all[n_winter:]

    np.savez_compressed(
        PREDS_DIR / "ENG-V4-FULL-2.85M_20k.npz",
        mean=y_mean,
        median=y_med,
        **{f"q_{q}": a for q, a in zip(QUANTILES_PARITY, q_winter)},
    )
    np.savez_compressed(PREDS_DIR / "ENG-V4-FULL-2.85M_peak.npz", mean=pk_mean)

    # Metrics + day-clustered 95% CIs
    yt = test_20k["energy_sum"].to_numpy(dtype=np.float64)
    days = test_20k["day"].astype(str).to_numpy()
    err = yt - y_mean
    pbs = {}
    pb_vals = []
    for q, qp in zip(QUANTILES_PARITY, q_winter):
        d = yt - qp.astype(np.float64)
        l = float(np.mean(np.maximum(q * d, (q - 1.0) * d)))
        pbs[str(q)] = round(l, 5)
        pb_vals.append(l)

    pdf = pd.DataFrame({"day": test_peak["day"].astype(str), "yt": test_peak["energy_sum"].to_numpy(), "yp": pk_mean})
    agg = pdf.groupby("day", as_index=False).sum()
    agg["pct_err"] = 100.0 * np.abs(agg["yp"] - agg["yt"]) / agg["yt"]

    rng = np.random.default_rng(42)
    ud, inv = np.unique(days, return_inverse=True)
    didx = [np.where(inv == i)[0] for i in range(len(ud))]
    boots = {"mae": [], "rmse": [], "wape_pct": []}
    for _ in range(200):
        idx = np.concatenate([didx[c] for c in rng.integers(0, len(didx), size=len(didx))])
        eb = yt[idx] - y_mean[idx]
        boots["mae"].append(float(np.mean(np.abs(eb))))
        boots["rmse"].append(float(np.sqrt(np.mean(eb**2))))
        boots["wape_pct"].append(float(100.0 * np.sum(np.abs(eb)) / np.sum(np.abs(yt[idx]))))

    metrics = {
        "mae": round(float(np.mean(np.abs(err))), 5),
        "rmse": round(float(np.sqrt(np.mean(err**2))), 5),
        "wape_pct": round(float(100.0 * np.sum(np.abs(err)) / np.sum(np.abs(yt))), 5),
        "mean_pinball": round(float(np.mean(pb_vals)), 5),
        "crps_approx": round(float(2.0 * np.mean(pb_vals)), 5),
        "pinball_by_q": pbs,
        "grid_peak_day_abs_pct_err": round(float(agg["pct_err"].mean()), 4),
        "grid_peak_day_breakdown": {
            str(r["day"])[:10]: {
                "actual_grid_kwh": round(float(r["yt"]), 1),
                "pred_grid_kwh": round(float(r["yp"]), 1),
                "abs_pct_err": round(float(r["pct_err"]), 3),
            }
            for _, r in agg.iterrows()
        },
        "ci95": {
            k: [round(float(np.percentile(v, 2.5)), 5), round(float(np.percentile(v, 97.5)), 5)]
            for k, v in boots.items()
        },
    }

    checkpoint({
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": "ENG-V4-FULL-2.85M",
        "status": "ok",
        "dataset": "london_smart_meters_daily",
        "model_version": "v4",
        "fit_mode": "fit_preprocessors",
        "saved_model": saved_path.name,
        "train_rows": len(df_full),
        "test_rows_winter": n_winter,
        "test_rows_peak": len(test_peak),
        "test_rows_combined": len(X_combined),
        "n_estimators": N_ESTIMATORS,
        "quantiles": QUANTILES_PARITY,
        "kaggle_cpu_slice_load_s": load_s,
        "api_wall_s": {"fit_s": round(fit_s, 3), "predict_combined_35k_s": round(pred_s, 3), "total_s": round(fit_s + pred_s, 3)},
        "timings": tm,
        "tokens_estimated": est,
        "tokens_actual_delta": billed,
        "monthly_used_after": ua,
        "daily_remaining_after": DAILY_CAP - (ua - window_start_used),
        "metrics": metrics,
        "platform": platform.platform(),
    })
    print(
        f"[DONE] ENG-V4-FULL-2.85M (combined 35.3k) | MAE={metrics['mae']:.4f} RMSE={metrics['rmse']:.4f} "
        f"WAPE={metrics['wape_pct']:.2f}% CRPS={metrics['crps_approx']:.4f} PeakGridErr={metrics['grid_peak_day_abs_pct_err']:.2f}% "
        f"| fit={fit_s:.1f}s pred={pred_s:.1f}s | billed={billed:,} (est={est:,})",
        flush=True,
    )
    del df_full, y_full, reg
    gc.collect()
    print("\nWindow 4 COMPLETE! Final usage:", get_api_usage(), flush=True)


if __name__ == "__main__":
    main()
