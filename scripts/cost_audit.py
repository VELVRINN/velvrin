"""Zero-data, zero-token Prior Labs estimate_cost() audit for the 2-Dataset Hero Study."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")
if not os.environ.get("TABPFN_TOKEN"):
    raise RuntimeError("TABPFN_TOKEN not found in .env or environment.")

import tabpfn_client
from tabpfn_client import estimate_cost, get_api_usage


@dataclass(frozen=True)
class PlannedRun:
    run_id: str
    dataset: str
    track: str
    model_version: str  # "v4" or "v3.5"
    operation: str  # "predict" or "cache_predict"
    n_train: int
    n_test: int
    n_cols: int
    n_estimators: int
    count: int = 1
    notes: str = ""


def _fake_shape(n_rows: int, n_cols: int) -> np.ndarray:
    """Zero-RAM 2D view carrying exact (n_rows, n_cols) shape for estimate_cost()."""
    return np.broadcast_to(np.zeros((1, 1), dtype=np.float32), (n_rows, n_cols))


def _parse_remaining(usage_str: str) -> tuple[int | None, int | None]:
    m = re.search(r"used\s+([\d,]+)\s+of\s+the\s+allowed\s+limit\s+of\s+([\d,]+)", usage_str)
    if not m:
        return None, None
    used = int(m.group(1).replace(",", ""))
    limit = int(m.group(2).replace(",", ""))
    return used, limit


def main() -> None:
    tabpfn_client.init()
    usage_str = get_api_usage()
    used, monthly_limit = _parse_remaining(usage_str)
    remaining = (monthly_limit - used) if (used is not None and monthly_limit is not None) else 19_988_000
    daily_cap = 5_000_000

    print("=== Current Prior Labs Quota ===")
    print(usage_str)
    print(f"Remaining monthly pool: {remaining:,} tokens | Daily cap: {daily_cap:,} tokens (resets 00:00 UTC / 05:30 IST)\n")

    # Exact feature dimensions:
    # - IBM AML HI-Small: 14 clean features (From Bank, from_account, To Bank, to_account,
    #   Amount Received, Receiving Currency, Amount Paid, Payment Currency, Payment Format,
    #   hour, dow, day, same_bank, currency_mismatch)
    # - London Energy Daily: 28 clean features (LCLid, stdorToU, Acorn, Acorn_grouped,
    #   5 calendar/holiday, 12 weather numeric/cat, 7 strictly >=1d lagged consumption stats)
    AML_COLS = 14
    ENG_COLS = 28

    runs: list[PlannedRun] = [
        # --- DATASET 1: IBM AML (Classification, 20k Horvitz-Thompson holdout) ---
        PlannedRun("AML-V4-100K", "IBM AML", "Scaling Ladder", "v4", "predict", 100_000, 20_000, AML_COLS, 4, 1, "Most-recent 100k"),
        PlannedRun("AML-V4-500K", "IBM AML", "Scaling Ladder", "v4", "predict", 500_000, 20_000, AML_COLS, 4, 1, "Most-recent 500k"),
        PlannedRun("AML-V4-1M-REC", "IBM AML", "Scaling Ladder", "v4", "predict", 1_000_000, 20_000, AML_COLS, 4, 1, "Most-recent 1M (shared w/ Smart-1M b)"),
        PlannedRun("AML-V4-FULL-4M", "IBM AML", "Scaling Ladder", "v4", "predict", 4_000_000, 20_000, AML_COLS, 4, 1, "Full Sep 1-8 (~4.0M)"),
        PlannedRun("AML-V35-100K", "IBM AML", "v3.5 Parity", "v3.5", "predict", 100_000, 20_000, AML_COLS, 4, 1, "TabPFN-3.5 @ 100k"),
        PlannedRun("AML-V35-500K", "IBM AML", "v3.5 Parity", "v3.5", "predict", 500_000, 20_000, AML_COLS, 4, 1, "TabPFN-3.5 @ 500k"),
        PlannedRun("AML-V35-1M", "IBM AML", "v3.5 Parity", "v3.5", "predict", 1_000_000, 20_000, AML_COLS, 4, 1, "TabPFN-3.5 @ 1M ceiling"),
        PlannedRun("AML-V4-S1M-UNIF", "IBM AML", "Smart-1M (a)", "v4", "predict", 1_000_000, 20_000, AML_COLS, 4, 3, "Uniform Random 1M x 3 seeds"),
        PlannedRun("AML-V4-S1M-FRAUD", "IBM AML", "Smart-1M (c)", "v4", "predict", 1_000_000, 20_000, AML_COLS, 4, 1, "100% frauds + negs + Dal Pozzolo"),
        PlannedRun("AML-V4-FULL-SW", "IBM AML", "TabPFN-4 Feature", "v4", "predict", 4_000_000, 20_000, AML_COLS, 4, 1, "Full 4M w/ sample_weight=Amount_Paid"),
        PlannedRun("AML-V4-FULL-KV", "IBM AML", "KV-Cache Nightly", "v4", "cache_predict", 4_000_000, 20_000, AML_COLS, 4, 2, "fit_with_cache (2 batch predicts)"),

        # --- DATASET 2: LONDON SMART METERS (Regression, 20k winter holdout + peak-day slice) ---
        PlannedRun("ENG-V4-100K", "London Energy", "Scaling Ladder", "v4", "predict", 100_000, 20_000, ENG_COLS, 4, 1, "Most-recent 100k"),
        PlannedRun("ENG-V4-500K", "London Energy", "Scaling Ladder", "v4", "predict", 500_000, 20_000, ENG_COLS, 4, 1, "Most-recent 500k"),
        PlannedRun("ENG-V4-1M-REC", "London Energy", "Scaling Ladder", "v4", "predict", 1_000_000, 20_000, ENG_COLS, 4, 1, "Most-recent 1M (shared w/ Smart-1M b)"),
        PlannedRun("ENG-V4-FULL-2.85M", "London Energy", "Scaling Ladder", "v4", "predict", 2_850_000, 20_000, ENG_COLS, 4, 1, "Full 2 prior winters (~2.85M)"),
        PlannedRun("ENG-V35-100K", "London Energy", "v3.5 Parity", "v3.5", "predict", 100_000, 20_000, ENG_COLS, 4, 1, "TabPFN-3.5 @ 100k"),
        PlannedRun("ENG-V35-500K", "London Energy", "v3.5 Parity", "v3.5", "predict", 500_000, 20_000, ENG_COLS, 4, 1, "TabPFN-3.5 @ 500k"),
        PlannedRun("ENG-V35-1M", "London Energy", "v3.5 Parity", "v3.5", "predict", 1_000_000, 20_000, ENG_COLS, 4, 1, "TabPFN-3.5 @ 1M ceiling"),
        PlannedRun("ENG-V4-S1M-UNIF", "London Energy", "Smart-1M (a)", "v4", "predict", 1_000_000, 20_000, ENG_COLS, 4, 3, "Uniform Random 1M x 3 seeds"),
        PlannedRun("ENG-V4-S1M-STRAT", "London Energy", "Smart-1M (c)", "v4", "predict", 1_000_000, 20_000, ENG_COLS, 4, 1, "Winter/HH-stratified 1M + sample_weight"),
        PlannedRun("ENG-V4-FULL-KV", "London Energy", "KV-Cache + Peak", "v4", "cache_predict", 2_850_000, 20_000, ENG_COLS, 4, 1, "fit_with_cache -> 20k winter holdout"),
        PlannedRun("ENG-V4-PEAK-KV", "London Energy", "KV-Cache + Peak", "v4", "cache_predict", 2_850_000, 15_000, ENG_COLS, 4, 1, "Reused cache -> 3 full-grid peak days (~15k)"),
    ]

    print(
        f"{'Run ID':<18} {'Dataset':<14} {'Ver':<5} {'Op':<14} {'Train':>10} {'Test':>7} {'Cols':>4} {'xN':>3} "
        f"{'Per-Run':>11} {'Subtotal':>11} {'Pricing'}"
    )
    print("-" * 120)

    quoted: list[tuple[PlannedRun, int, int, str]] = []
    grand_total = 0
    for r in runs:
        res = estimate_cost(
            _fake_shape(r.n_train, r.n_cols),
            _fake_shape(r.n_test, r.n_cols),
            model_version=r.model_version,
            operation=r.operation,
            n_estimators=r.n_estimators,
        )
        unit = int(res.estimated_cost)
        sub = unit * r.count
        grand_total += sub
        quoted.append((r, unit, sub, res.pricing_version))
        print(
            f"{r.run_id:<18} {r.dataset:<14} {r.model_version:<5} {r.operation:<14} "
            f"{r.n_train:>10,} {r.n_test:>7,} {r.n_cols:>4} {r.count:>3} "
            f"{unit:>11,} {sub:>11,} {res.pricing_version}"
        )

    print("-" * 120)
    print(f"GRAND TOTAL (all runs above at n_estimators=4): {grand_total:,} tokens")
    print(f"Remaining monthly quota:                        {remaining:,} tokens")
    print(f"Monthly headroom after grand total:             {remaining - grand_total:+,} tokens\n")

    # Also test sensitivity of cache_predict vs predict at 1M / 2.85M / 4M and n_cols sensitivity
    print("=== Diagnostic: cache_predict vs standard predict (v4, n_est=4, n_test=20k) ===")
    for label, n_tr, n_c in [("AML 1M", 1_000_000, AML_COLS), ("AML 4M", 4_000_000, AML_COLS), ("ENG 1M", 1_000_000, ENG_COLS), ("ENG 2.85M", 2_850_000, ENG_COLS)]:
        p_std = estimate_cost(_fake_shape(n_tr, n_c), _fake_shape(20_000, n_c), model_version="v4", operation="predict", n_estimators=4).estimated_cost
        p_kv = estimate_cost(_fake_shape(n_tr, n_c), _fake_shape(20_000, n_c), model_version="v4", operation="cache_predict", n_estimators=4).estimated_cost
        p_std2 = estimate_cost(_fake_shape(n_tr, n_c), _fake_shape(20_000, n_c), model_version="v4", operation="predict", n_estimators=2).estimated_cost
        print(f"  {label:<10} (cols={n_c}): predict(n=4)={p_std:>10,} | cache_predict(n=4)={p_kv:>10,} | predict(n=2)={p_std2:>10,}")


if __name__ == "__main__":
    main()
