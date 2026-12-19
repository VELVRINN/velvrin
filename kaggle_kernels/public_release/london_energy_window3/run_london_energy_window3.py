"""Window 3: London Smart Meters Single-Shot Scaling Ladder (v4 100k/500k/1M + v3.5 100k/500k/1M via fit_preprocessors)."""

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
RESULTS_JSONL = WORK_DIR / "london_energy_window3_results.jsonl"
PREDS_DIR = WORK_DIR / "preds"
PREDS_DIR.mkdir(parents=True, exist_ok=True)

DAILY_CAP = 5_000_000
SAFETY_MULT = 1.15
N_ESTIMATORS = 4
# Exact 5-quantile parity with Phase A LightGBM (evaluated in ONE single output_type="main" API call)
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


def hardware_info() -> dict[str, object]:
    import tabpfn_client

    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "logical_cores": os.cpu_count(),
        "duckdb": duckdb.__version__,
        "tabpfn_client": tabpfn_client.__version__,
        "dedup_datasets": os.environ.get("TABPFN_CLIENT_DEDUP_DATASETS"),
    }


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
    """Safely normalize out_main['quantiles'] whether returned as list[1D] or 2D ndarray."""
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


def compute_energy_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, days: np.ndarray, q_list: list[np.ndarray], n_boot: int = 200
) -> dict[str, object]:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.clip(np.asarray(y_pred, dtype=np.float64), 0.0, None)

    def _s(a, b):
        e = a - b
        return {
            "mae": float(np.mean(np.abs(e))),
            "rmse": float(np.sqrt(np.mean(e**2))),
            "wape_pct": float(100.0 * np.sum(np.abs(e)) / np.sum(np.abs(a))),
        }

    pt = _s(yt, yp)
    pbs = []
    pb_q = {}
    for q, qp in zip(QUANTILES_PARITY, q_list):
        d = yt - np.clip(np.asarray(qp, dtype=np.float64), 0.0, None)
        l = float(np.mean(np.maximum(q * d, (q - 1.0) * d)))
        pb_q[str(q)] = round(l, 5)
        pbs.append(l)
    pt["mean_pinball"] = float(np.mean(pbs))
    pt["crps_approx"] = float(2.0 * np.mean(pbs))

    rng = np.random.default_rng(42)
    ud, inv = np.unique(days, return_inverse=True)
    didx = [np.where(inv == i)[0] for i in range(len(ud))]
    boots = {"mae": [], "rmse": [], "wape_pct": []}
    for _ in range(n_boot):
        idx = np.concatenate([didx[c] for c in rng.integers(0, len(didx), size=len(didx))])
        m = _s(yt[idx], yp[idx])
        for k in boots:
            boots[k].append(m[k])
    ci95 = {
        k: [round(float(np.percentile(v, 2.5)), 5), round(float(np.percentile(v, 97.5)), 5)]
        for k, v in boots.items()
    }
    return {**{k: round(v, 5) for k, v in pt.items()}, "pinball_by_q": pb_q, "ci95": ci95}


def checkpoint(rec: dict[str, object]) -> None:
    with RESULTS_JSONL.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()


def load_slice(pool_path: Path, n_rows: int) -> tuple[pd.DataFrame, np.ndarray, float]:
    t0 = time.perf_counter()
    con = duckdb.connect()
    cols = ", ".join(FEATURE_COLS + ["energy_sum"])
    df = con.execute(f"SELECT {cols} FROM read_parquet('{pool_path.as_posix()}') LIMIT {int(n_rows)}").df()
    con.close()
    y = df.pop("energy_sum").to_numpy(dtype=np.float32)
    return df, y, round(time.perf_counter() - t0, 3)


def main() -> None:
    init_tabpfn()
    from tabpfn_client import TabPFNRegressor, estimate_cost, get_api_usage

    hw = hardware_info()
    window_start_used = parse_used_credits(get_api_usage())
    print(f"Window 3 Start Usage: {get_api_usage()}", flush=True)

    pool_path = find_input("london_train_pool_desc.parquet")
    test_20k = pd.read_parquet(find_input("london_test_20k.parquet"))
    X_te20 = test_20k[FEATURE_COLS]

    # Single-shot runs use fit_preprocessors (1.0x total cost, saves 25% vs fit_with_cache!)
    plan = [
        ("ENG-V4-100K", "v4", 100_000),
        ("ENG-V4-500K", "v4", 500_000),
        ("ENG-V4-1M-REC", "v4", 1_000_000),
        ("ENG-V35-100K", "v3.5", 100_000),
        ("ENG-V35-500K", "v3.5", 500_000),
        ("ENG-V35-1M", "v3.5", 1_000_000),
    ]

    for run_id, ver, n_rows in plan:
        X_tr, y_tr, load_s = load_slice(pool_path, n_rows)
        now_used = parse_used_credits(get_api_usage())
        rem_daily = DAILY_CAP - (now_used - window_start_used)
        est = int(
            estimate_cost(X_tr, X_te20, model_version=ver, operation="predict", n_estimators=N_ESTIMATORS).estimated_cost
        )
        if rem_daily < int(est * SAFETY_MULT):
            print(f"[CIRCUIT BREAKER] Stopping before {run_id}: rem={rem_daily:,} < 1.15*{est:,}", flush=True)
            checkpoint({"run_id": run_id, "status": "circuit_breaker_stopped", "est": est, "rem_daily": rem_daily})
            return

        ub = parse_used_credits(get_api_usage())
        reg = TabPFNRegressor(
            model_path="v4_default" if ver == "v4" else "v3.5_default",
            n_estimators=N_ESTIMATORS,
            fit_mode="fit_preprocessors",
        )
        t0 = time.perf_counter()
        reg.fit(X_tr, y_tr)
        fs = time.perf_counter() - t0
        t1 = time.perf_counter()
        out = reg.predict(X_te20, output_type="main", quantiles=QUANTILES_PARITY)
        ps = time.perf_counter() - t1
        ua = parse_used_credits(get_api_usage())
        billed = ua - ub
        tm = extract_timings(reg)

        y_mean = np.asarray(out["mean"], dtype=np.float32)
        y_med = np.asarray(out["median"], dtype=np.float32)
        q_list = extract_quantiles(out, len(QUANTILES_PARITY), len(X_te20))
        sd = {"mean": y_mean, "median": y_med, **{f"q_{q}": a for q, a in zip(QUANTILES_PARITY, q_list)}}
        np.savez_compressed(PREDS_DIR / f"{run_id}_20k.npz", **sd)

        metrics = compute_energy_metrics(
            test_20k["energy_sum"].to_numpy(), y_mean, test_20k["day"].astype(str).to_numpy(), q_list
        )
        checkpoint({
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "run_id": run_id,
            "status": "ok",
            "dataset": "london_smart_meters_daily",
            "model_version": ver,
            "fit_mode": "fit_preprocessors",
            "train_rows": len(X_tr),
            "test_rows": len(X_te20),
            "n_estimators": N_ESTIMATORS,
            "kaggle_cpu_slice_load_s": load_s,
            "api_wall_s": {"fit_s": round(fs, 3), "predict_s": round(ps, 3), "total_s": round(fs + ps, 3)},
            "timings": tm,
            "tokens_estimated": est,
            "tokens_actual_delta": billed,
            "monthly_used_after": ua,
            "daily_remaining_after": DAILY_CAP - (ua - window_start_used),
            "metrics": metrics,
            "hardware": hw,
        })
        print(
            f"[DONE] {run_id:<14} | MAE={metrics['mae']:.4f} RMSE={metrics['rmse']:.4f} WAPE={metrics['wape_pct']:.2f}% "
            f"CRPS={metrics['crps_approx']:.4f} | fit={fs:.1f}s pred={ps:.1f}s | billed={billed:,} (est={est:,})",
            flush=True,
        )
        del X_tr, y_tr, reg
        gc.collect()

    print("\nWindow 3 (London Energy Single-Shot Scaling) COMPLETE! Final usage:", get_api_usage(), flush=True)


if __name__ == "__main__":
    main()
