"""Zero-token local statistical analysis (1,000-resample paired day-clustered bootstrap),
Cold-Snap apples-to-apples audit, and publication-grade figures for Smart Meters in London.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
ASSETS_DIR = PROJECT_ROOT / "assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

QUANTILES = [0.1, 0.25, 0.5, 0.75, 0.9]
N_BOOT = 1000
SEED = 42


def eval_energy_metrics(
    yt: np.ndarray, yp: np.ndarray, q_mat: np.ndarray
) -> dict[str, float]:
    """Compute MAE, RMSE, WAPE (%), Mean Pinball (5Q), and CRPS approx = 2 * Mean Pinball."""
    yp = np.clip(yp, 0.0, None)
    q_mat = np.clip(q_mat, 0.0, None)
    err = yt - yp
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    wape_pct = float(100.0 * np.sum(np.abs(err)) / np.sum(np.abs(yt)))

    pbs = []
    for i, q in enumerate(QUANTILES):
        diff = yt - q_mat[i]
        pbs.append(float(np.mean(np.maximum(q * diff, (q - 1.0) * diff))))
    mean_pinball = float(np.mean(pbs))
    return {
        "mae": mae,
        "rmse": rmse,
        "wape_pct": wape_pct,
        "mean_pinball": mean_pinball,
        "crps_approx": 2.0 * mean_pinball,
    }


def load_energy_preds() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, np.ndarray]]]:
    df20 = pd.read_parquet(RESULTS_DIR / "london_energy_baselines/london_test_20k.parquet")
    dfpk = pd.read_parquet(RESULTS_DIR / "london_energy_baselines/london_test_peak.parquet")

    base_dir = RESULTS_DIR / "london_energy_baselines/preds"
    w3_dir = RESULTS_DIR / "london_energy_window3/preds"
    w4_dir = RESULTS_DIR / "london_energy_window4/preds"

    def _load_lgbm(n_rows: int) -> dict[str, np.ndarray]:
        ens = np.load(base_dir / f"energy_lgbm_{n_rows}_ens3.npz")
        s42 = np.load(base_dir / f"energy_lgbm_{n_rows}_seed42.npz")
        q_mat = np.vstack([s42[f"q_{q}"].astype(np.float64) for q in QUANTILES])
        return {
            "mean": np.clip(ens["preds_20k"].astype(np.float64), 0.0, None),
            "q_mat": np.clip(q_mat, 0.0, None),
            "peak": np.clip(ens["preds_peak"].astype(np.float64), 0.0, None),
        }

    def _load_tabpfn(path_20k: Path, path_peak: Path | None = None) -> dict[str, np.ndarray]:
        d = np.load(path_20k)
        q_mat = np.vstack([d[f"q_{q}"].astype(np.float64) for q in QUANTILES])
        out = {
            "mean": np.clip(d["mean"].astype(np.float64), 0.0, None),
            "q_mat": np.clip(q_mat, 0.0, None),
        }
        if path_peak is not None:
            dp = np.load(path_peak)
            out["peak"] = np.clip(dp["mean"].astype(np.float64), 0.0, None)
        return out

    models = {
        "lgbm_100k": _load_lgbm(100000),
        "lgbm_500k": _load_lgbm(500000),
        "lgbm_1m": _load_lgbm(1000000),
        "lgbm_2.86m": _load_lgbm(2858279),
        "tabpfn35_100k": _load_tabpfn(w3_dir / "ENG-V35-100K_20k.npz"),
        "tabpfn35_500k": _load_tabpfn(w3_dir / "ENG-V35-500K_20k.npz"),
        "tabpfn35_1m": _load_tabpfn(w3_dir / "ENG-V35-1M_20k.npz"),
        "tabpfn4_100k": _load_tabpfn(w3_dir / "ENG-V4-100K_20k.npz"),
        "tabpfn4_500k": _load_tabpfn(w3_dir / "ENG-V4-500K_20k.npz"),
        "tabpfn4_1m": _load_tabpfn(w3_dir / "ENG-V4-1M-REC_20k.npz"),
        "tabpfn4_2.86m": _load_tabpfn(w4_dir / "ENG-V4-FULL-2.85M_20k.npz", w4_dir / "ENG-V4-FULL-2.85M_peak.npz"),
    }
    return df20, dfpk, models


def compute_cold_snap_errors(
    df20: pd.DataFrame, dfpk: pd.DataFrame, models: dict[str, dict[str, np.ndarray]]
) -> dict[str, object]:
    """Apples-to-apples daily aggregate % error across Sub-5C, Coldest-Decile, and Full-Grid Peak slices."""
    day_str = df20["day"].astype(str).to_numpy()
    yt20 = df20["energy_sum"].to_numpy(dtype=np.float64)
    day_temp = df20.groupby(day_str)["temperatureMin"].min()
    sub5_days = set(day_temp[day_temp < 5.0].index)
    decile_thresh = float(day_temp.quantile(0.10))
    cold10_days = set(day_temp[day_temp <= decile_thresh].index)

    # Full-grid 3-coldest-day peak slice
    pk_day_str = dfpk["day"].astype(str).to_numpy()
    yt_pk = dfpk["energy_sum"].to_numpy(dtype=np.float64)

    def _agg_pct_err(days_arr: np.ndarray, y_t: np.ndarray, y_p: np.ndarray, allowed: set[str] | None = None) -> tuple[float, float]:
        tmp = pd.DataFrame({"day": days_arr, "yt": y_t, "yp": y_p})
        if allowed is not None:
            tmp = tmp[tmp["day"].isin(allowed)]
        g = tmp.groupby("day", as_index=False).sum()
        ape = 100.0 * np.abs(g["yp"] - g["yt"]) / g["yt"]
        # Signed bias = 100 * (sum pred - sum actual) / sum actual
        bias = 100.0 * (g["yp"].sum() - g["yt"].sum()) / g["yt"].sum()
        return float(ape.mean()), float(bias)

    summary_20k = {}
    summary_peak = {}
    for name, d in models.items():
        all_ape, all_bias = _agg_pct_err(day_str, yt20, d["mean"])
        sub5_ape, sub5_bias = _agg_pct_err(day_str, yt20, d["mean"], sub5_days)
        c10_ape, c10_bias = _agg_pct_err(day_str, yt20, d["mean"], cold10_days)
        summary_20k[name] = {
            "all_119_days_ape_pct": round(all_ape, 3),
            "all_119_days_bias_pct": round(all_bias, 3),
            "sub_5c_66_days_ape_pct": round(sub5_ape, 3),
            "sub_5c_66_days_bias_pct": round(sub5_bias, 3),
            "coldest_decile_12_days_ape_pct": round(c10_ape, 3),
            "coldest_decile_12_days_bias_pct": round(c10_bias, 3),
        }
        if "peak" in d:
            pk_ape, pk_bias = _agg_pct_err(pk_day_str, yt_pk, d["peak"])
            tmp_pk = pd.DataFrame({"day": pk_day_str, "yt": yt_pk, "yp": d["peak"]})
            g_pk = tmp_pk.groupby("day", as_index=False).sum()
            per_day = {
                str(r["day"])[:10]: {
                    "actual_kwh": round(float(r["yt"]), 1),
                    "pred_kwh": round(float(r["yp"]), 1),
                    "abs_pct_err": round(float(100.0 * abs(r["yp"] - r["yt"]) / r["yt"]), 3),
                }
                for _, r in g_pk.iterrows()
            }
            summary_peak[name] = {
                "mean_abs_pct_err": round(pk_ape, 3),
                "bias_pct": round(pk_bias, 3),
                "per_day": per_day,
            }

    return {
        "n_days_total": int(len(day_temp)),
        "n_days_sub_5c": int(len(sub5_days)),
        "coldest_decile_temp_min_c_cutoff": round(decile_thresh, 3),
        "n_days_coldest_decile": int(len(cold10_days)),
        "winter_20k_daily_aggregate_errors": summary_20k,
        "full_grid_3_coldest_days_15310_rows": summary_peak,
    }


def run_paired_day_bootstrap(
    df20: pd.DataFrame, models: dict[str, dict[str, np.ndarray]]
) -> dict[str, object]:
    yt = df20["energy_sum"].to_numpy(dtype=np.float64)
    days = df20["day"].astype(str).to_numpy()

    point_metrics = {
        name: eval_energy_metrics(yt, d["mean"], d["q_mat"]) for name, d in models.items()
    }

    rng = np.random.default_rng(SEED)
    unique_days, inv = np.unique(days, return_inverse=True)
    day_indices = [np.where(inv == i)[0] for i in range(len(unique_days))]
    n_days = len(day_indices)

    metric_keys = ["mae", "rmse", "wape_pct", "mean_pinball", "crps_approx"]
    boot_store = {name: {k: [] for k in metric_keys} for name in models}

    for _ in range(N_BOOT):
        chosen = rng.integers(0, n_days, size=n_days)
        idx = np.concatenate([day_indices[c] for c in chosen])
        yt_b = yt[idx]
        for name, d in models.items():
            m = eval_energy_metrics(yt_b, d["mean"][idx], d["q_mat"][:, idx])
            for k in metric_keys:
                boot_store[name][k].append(m[k])

    model_summary = {}
    for name in models:
        ci95 = {}
        for k in metric_keys:
            lo, hi = np.percentile(boot_store[name][k], [2.5, 97.5])
            ci95[k] = [round(float(lo), 5), round(float(hi), 5)]
        model_summary[name] = {
            "point": {k: round(point_metrics[name][k], 5) for k in metric_keys},
            "ci95": ci95,
        }

    pairs = [
        ("tabpfn4_2.86m", "tabpfn4_1m", "TabPFN-4 (2.86M) vs TabPFN-4 (1M)"),
        ("tabpfn4_2.86m", "tabpfn35_1m", "TabPFN-4 (2.86M) vs TabPFN-3.5 (1M ceiling)"),
        ("tabpfn4_2.86m", "lgbm_2.86m", "TabPFN-4 (2.86M) vs LightGBM (2.86M)"),
        ("tabpfn4_1m", "tabpfn35_1m", "TabPFN-4 (1M) vs TabPFN-3.5 (1M ceiling)"),
        ("tabpfn4_1m", "lgbm_2.86m", "TabPFN-4 (1M) vs LightGBM (2.86M)"),
    ]
    paired_results = []
    for a, b, label in pairs:
        comp = {"pair": label, "model_a": a, "model_b": b, "deltas": {}}
        for k in metric_keys:
            va = np.asarray(boot_store[a][k])
            vb = np.asarray(boot_store[b][k])
            diff = va - vb  # lower is better for all 5 Energy metrics!
            pt_diff = point_metrics[a][k] - point_metrics[b][k]
            lo, hi = np.percentile(diff, [2.5, 97.5])
            p_neg = (np.sum(diff >= 0) + 1) / (len(diff) + 1)
            p_pos = (np.sum(diff <= 0) + 1) / (len(diff) + 1)
            p_two = min(1.0, 2.0 * min(p_neg, p_pos))
            comp["deltas"][k] = {
                "delta_point": round(float(pt_diff), 5),
                "ci95": [round(float(lo), 5), round(float(hi), 5)],
                "p_value_two_sided": round(float(p_two), 5),
                "boot_win_rate_pct": round(float(100.0 * np.mean(diff < 0)), 2),
            }
        paired_results.append(comp)

    return {
        "n_boot": N_BOOT,
        "n_day_clusters": n_days,
        "holdout": "Nov 2013 – Feb 2014 date-stratified 20k unseen winter panel (119 days)",
        "quantiles": QUANTILES,
        "models": model_summary,
        "paired_comparisons": paired_results,
    }


def _fmt_rows(x: float, _pos: int) -> str:
    if x >= 1_000_000:
        return f"{x / 1_000_000:.2f}M".rstrip("0").rstrip(".") if x % 1_000_000 else f"{int(x // 1_000_000)}M"
    return f"{int(x // 1000)}k"


def make_energy_figures(
    boot: dict[str, object], cold: dict[str, object]
) -> list[Path]:
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#CBD5E1"})
    models = boot["models"]
    created: list[Path] = []

    # Load exact wall-clock and Kaggle CPU timings from JSONL
    base_rows = [json.loads(ln) for ln in open(RESULTS_DIR / "london_energy_baselines/london_energy_baselines_results.jsonl")]
    w3 = {json.loads(ln)["run_id"]: json.loads(ln) for ln in open(RESULTS_DIR / "london_energy_window3/london_energy_window3_results.jsonl")}
    w4 = {json.loads(ln)["run_id"]: json.loads(ln) for ln in open(RESULTS_DIR / "london_energy_window4/london_energy_window4_results.jsonl")}

    lgbm_cpu_s42_plus_q = {}
    lgbm_cpu_3seed_plus_q = {}
    for n in [100000, 500000, 1000000, 2858279]:
        s_rows = [r for r in base_rows if r.get("train_rows") == n and r.get("model") == "lightgbm_tuned_stage2"]
        s42 = [r for r in s_rows if r["seed"] == 42][0]["kaggle_cpu_compute_s"]
        lgbm_cpu_s42_plus_q[n] = s42["total_s"] + s42["quantiles_s"]
        lgbm_cpu_3seed_plus_q[n] = sum(r["kaggle_cpu_compute_s"]["total_s"] + r["kaggle_cpu_compute_s"]["quantiles_s"] for r in s_rows)

    # -------------------------------------------------------------------------
    # FIGURE 1: Energy Scaling Curve (MAE w/ 95% CI + Runtime Scaling)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=200)
    fig.patch.set_facecolor("white")

    series = [
        ("TabPFN-4 (zero-tuning, 1 pass)", [100_000, 500_000, 1_000_000, 2_858_279],
         ["tabpfn4_100k", "tabpfn4_500k", "tabpfn4_1m", "tabpfn4_2.86m"], "#2563EB", "o", "-", 2.8),
        ("TabPFN-3.5 (1M ceiling)", [100_000, 500_000, 1_000_000],
         ["tabpfn35_100k", "tabpfn35_500k", "tabpfn35_1m"], "#60A5FA", "s", "--", 2.2),
        ("LightGBM 3-seed Stage-2 + 5Q", [100_000, 500_000, 1_000_000, 2_858_279],
         ["lgbm_100k", "lgbm_500k", "lgbm_1m", "lgbm_2.86m"], "#0F766E", "^", ":", 2.0),
    ]
    for lbl, xs, keys, color, mk, ls, lw in series:
        ys = [models[k]["point"]["mae"] for k in keys]
        los = [models[k]["ci95"]["mae"][0] for k in keys]
        his = [models[k]["ci95"]["mae"][1] for k in keys]
        axes[0].plot(xs, ys, color=color, marker=mk, linestyle=ls, linewidth=lw, markersize=7, label=lbl, zorder=5)
        axes[0].fill_between(xs, los, his, color=color, alpha=0.14, zorder=2)
        axes[0].annotate(
            f"{ys[-1]:.3f}",
            (xs[-1], ys[-1]),
            xytext=(7, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            fontweight="bold" if "TabPFN-4" in lbl else "normal",
            color=color,
        )

    axes[0].axvline(1_000_000, color="#DC2626", linestyle=":", linewidth=1.6, alpha=0.9)
    axes[0].text(1_060_000, 2.41, "TabPFN-3.5\n1M row ceiling", color="#DC2626", fontsize=8.8, fontweight="bold")
    axes[0].set_xscale("log")
    axes[0].set_xticks([100_000, 500_000, 1_000_000, 2_858_279])
    axes[0].xaxis.set_major_formatter(FuncFormatter(_fmt_rows))
    axes[0].set_xlim(80_000, 4_800_000)
    axes[0].set_ylim(1.88, 2.52)
    axes[0].set_xlabel("Training rows (log scale, Nov 2011 – Oct 2013 right-anchored)", fontsize=10)
    axes[0].set_ylabel("Winter Household MAE (kWh, lower is better)", fontsize=10)
    axes[0].set_title("A. Forecast Accuracy vs. Training Context (95% Day-Cluster CI)", loc="left", fontweight="bold", fontsize=11.2)
    axes[0].grid(True, alpha=0.22)
    axes[0].spines[["top", "right"]].set_visible(False)

    # Panel B: End-to-End Runtime (API wall vs Kaggle CPU reg+5Q)
    v4_x = [100_000, 500_000, 1_000_000, 2_858_279]
    v4_t = [
        w3["ENG-V4-100K"]["api_wall_s"]["total_s"],
        w3["ENG-V4-500K"]["api_wall_s"]["total_s"],
        w3["ENG-V4-1M-REC"]["api_wall_s"]["total_s"],
        w4["ENG-V4-FULL-2.85M"]["api_wall_s"]["total_s"],
    ]
    v35_x = [100_000, 500_000, 1_000_000]
    v35_t = [
        w3["ENG-V35-100K"]["api_wall_s"]["total_s"],
        w3["ENG-V35-500K"]["api_wall_s"]["total_s"],
        w3["ENG-V35-1M"]["api_wall_s"]["total_s"],
    ]
    lg_t = [lgbm_cpu_s42_plus_q[n] for n in v4_x]

    axes[1].plot(v4_x, v4_t, color="#2563EB", marker="o", lw=2.8, ms=7, label="TabPFN-4 API Wall (incl. 5Q)")
    axes[1].plot(v35_x, v35_t, color="#60A5FA", marker="s", ls="--", lw=2.2, ms=7, label="TabPFN-3.5 API Wall (incl. 5Q)")
    axes[1].plot(v4_x, lg_t, color="#0F766E", marker="^", ls=":", lw=2.0, ms=7, label="LightGBM 1-Seed+5Q Kaggle CPU")
    axes[1].annotate(f"{v4_t[-1]:.0f}s (2.86M+35k*)", (2_858_279, v4_t[-1]), xytext=(-12, 12), ha="center", textcoords="offset points", fontsize=8.4, fontweight="bold", color="#1D4ED8")
    axes[1].annotate(f"{v4_t[2]:.0f}s (9.2× faster)", (1_000_000, v4_t[2]), xytext=(-15, -18), textcoords="offset points", fontsize=8.2, fontweight="bold", color="#1D4ED8")
    axes[1].annotate(f"{v35_t[-1]:.0f}s", (1_000_000, v35_t[-1]), xytext=(-28, 8), textcoords="offset points", fontsize=8.5, color="#2563EB")
    axes[1].annotate(f"{lg_t[-1]:.0f}s (~50 min)", (2_858_279, lg_t[-1]), xytext=(-60, -16), textcoords="offset points", fontsize=8.3, color="#0F766E")
    axes[1].axvline(1_000_000, color="#DC2626", linestyle=":", linewidth=1.6, alpha=0.9)
    axes[1].set_xscale("log")
    axes[1].set_xticks([100_000, 500_000, 1_000_000, 2_858_279])
    axes[1].xaxis.set_major_formatter(FuncFormatter(_fmt_rows))
    axes[1].set_xlim(80_000, 4_800_000)
    axes[1].set_ylim(0, 3400)
    axes[1].set_xlabel("Training rows (log scale; *2.86M v4 scores 35.3k rows in 1 call)", fontsize=10)
    axes[1].set_ylabel("Total Wall / CPU Time (seconds, lower is better)", fontsize=10)
    axes[1].set_title("B. Runtime Scaling: Single-Pass 5Q vs. 5 Separate Quantile Fits", loc="left", fontweight="bold", fontsize=11.2)
    axes[1].grid(True, alpha=0.22)
    axes[1].spines[["top", "right"]].set_visible(False)

    h0, l0 = axes[0].get_legend_handles_labels()
    fig.legend(h0, l0, loc="lower center", ncol=3, frameon=False, fontsize=9.4, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Smart Meters in London (Unseen Winter Nov 2013 – Feb 2014): 2.86M Energy Grid Scaling", x=0.04, ha="left", fontsize=13.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0.08, 1, 0.94])
    p1 = ASSETS_DIR / "energy_scaling_curve.png"
    fig.savefig(p1, dpi=200, bbox_inches="tight")
    plt.close(fig)
    created.append(p1)

    # -------------------------------------------------------------------------
    # FIGURE 2: 5-Quantile CRPS & Speedup Comparison
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0), dpi=200)
    fig.patch.set_facecolor("white")

    bar_models = [
        ("lgbm_1m", "LightGBM\n(1M, 5Q)", "#5EEAD4"),
        ("lgbm_2.86m", "LightGBM\n(2.86M, 5Q)", "#0F766E"),
        ("tabpfn35_1m", "TabPFN-3.5\n(1M cap)", "#60A5FA"),
        ("tabpfn4_1m", "TabPFN-4\n(1M)", "#3B82F6"),
        ("tabpfn4_2.86m", "TabPFN-4\n(2.86M Full)", "#1D4ED8"),
    ]
    x = np.arange(len(bar_models))
    crps = [models[k]["point"]["crps_approx"] for k, _, _ in bar_models]
    elo = [crps[i] - models[k]["ci95"]["crps_approx"][0] for i, (k, _, _) in enumerate(bar_models)]
    ehi = [models[k]["ci95"]["crps_approx"][1] - crps[i] for i, (k, _, _) in enumerate(bar_models)]
    bars = axes[0].bar(x, crps, color=[c for _, _, c in bar_models], width=0.58, yerr=[elo, ehi], capsize=4, error_kw={"elinewidth": 1.4, "ecolor": "#334155"})
    for b, v in zip(bars, crps):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 0.018, f"{v:.4f}", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#0F172A")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([lbl for _, lbl, _ in bar_models], fontsize=9)
    axes[0].set_ylabel("Approximate CRPS (kWh, 5Q, lower is better)", fontsize=10)
    axes[0].set_title("A. Probabilistic Forecast Quality (CRPS = 2 × Mean Pinball)", loc="left", fontweight="bold", fontsize=11)
    axes[0].set_ylim(1.25, 1.62)
    axes[0].grid(axis="y", alpha=0.22)
    axes[0].spines[["top", "right"]].set_visible(False)

    # Panel B: End-to-End Time (Log-free horizontal bars comparing 1-seed+5Q LGBM, v3.5 1M, v4 2.86M, v4 1M)
    sp_labels = [
        "LightGBM (2.86M)\n3-Seed Reg + 5Q (Kaggle CPU)",
        "LightGBM (2.86M)\n1-Seed Reg + 5Q (Kaggle CPU)",
        "TabPFN-3.5 (1M cap)\n20k test + 5Q (API Wall)",
        "TabPFN-4 (2.86M Full)\n35.3k test + 5Q (API Wall)",
        "TabPFN-4 (1M)\n20k test + 5Q (API Wall)",
    ]
    sp_vals = [
        lgbm_cpu_3seed_plus_q[2858279],
        lgbm_cpu_s42_plus_q[2858279],
        w3["ENG-V35-1M"]["api_wall_s"]["total_s"],
        w4["ENG-V4-FULL-2.85M"]["api_wall_s"]["total_s"],
        w3["ENG-V4-1M-REC"]["api_wall_s"]["total_s"],
    ]
    sp_cols = ["#115E59", "#0F766E", "#60A5FA", "#1D4ED8", "#3B82F6"]
    yp = np.arange(len(sp_labels))
    axes[1].barh(yp, sp_vals, color=sp_cols, height=0.56)
    for i, v in enumerate(sp_vals):
        tag = "  (14.1× faster than 3-seed LGBM!)" if i == 3 else ("  (9.2× faster than v3.5 @ 1M)" if i == 4 else "")
        axes[1].text(v + 55, yp[i], f"{v:.0f}s{tag}", va="center", fontsize=8.6, fontweight="bold" if i >= 3 else "normal", color="#1D4ED8" if i >= 3 else "#334155")
    axes[1].set_yticks(yp)
    axes[1].set_yticklabels(sp_labels, fontsize=8.8)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Total Elapsed Time (seconds, lower is better)", fontsize=10)
    axes[1].set_xlim(0, 5600)
    axes[1].set_title("B. Probabilistic Forecasting Latency: Hosted TabPFN-4 vs. Baselines", loc="left", fontweight="bold", fontsize=11)
    axes[1].grid(axis="x", alpha=0.22)
    axes[1].spines[["top", "right"]].set_visible(False)

    fig.suptitle("London Energy Probabilistic Forecasts (5 Quantiles: q0.10 – q0.90): Quality & Speed", x=0.04, ha="left", fontsize=13.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0.0, 1, 0.94])
    p2 = ASSETS_DIR / "energy_crps_speedup.png"
    fig.savefig(p2, dpi=200, bbox_inches="tight")
    plt.close(fig)
    created.append(p2)

    # -------------------------------------------------------------------------
    # FIGURE 3: Cold-Snap Apples-to-Apples & Full-Grid Peak-Day Error (%)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0), dpi=200)
    fig.patch.set_facecolor("white")

    w20 = cold["winter_20k_daily_aggregate_errors"]
    c_models = [
        ("lgbm_1m", "LGBM\n1M"),
        ("lgbm_2.86m", "LGBM\n2.86M"),
        ("tabpfn35_1m", "v3.5\n1M cap"),
        ("tabpfn4_1m", "v4\n1M"),
        ("tabpfn4_2.86m", "v4\n2.86M"),
    ]
    xc = np.arange(len(c_models))
    w = 0.36
    sub5 = [w20[k]["sub_5c_66_days_ape_pct"] for k, _ in c_models]
    c10 = [w20[k]["coldest_decile_12_days_ape_pct"] for k, _ in c_models]
    b1 = axes[0].bar(xc - w / 2, sub5, w, color="#3B82F6", label="Sub-5°C Days (66/119 winter days)")
    b2 = axes[0].bar(xc + w / 2, c10, w, color="#1E3A8A", label=f"Coldest Decile (<= {cold['coldest_decile_temp_min_c_cutoff']}°C, 12 days)")
    for b, v in zip(b1, sub5):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.8, color="#1D4ED8")
    for b, v in zip(b2, c10):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0F172A")
    axes[0].set_xticks(xc)
    axes[0].set_xticklabels([lbl for _, lbl in c_models], fontsize=9)
    axes[0].set_ylabel("Mean Daily Aggregate Error (%, lower is better)", fontsize=10)
    axes[0].set_title("A. Apples-to-Apples Cold-Snap Error (20k Winter Holdout)", loc="left", fontweight="bold", fontsize=11)
    axes[0].set_ylim(0, max(c10 + sub5) * 1.25)
    axes[0].legend(frameon=False, loc="upper right", fontsize=8.8)
    axes[0].grid(axis="y", alpha=0.22)
    axes[0].spines[["top", "right"]].set_visible(False)

    pk_sum = cold["full_grid_3_coldest_days_15310_rows"]
    pk_keys = [
        ("lgbm_100k", "LGBM\n100k", "#99F6E4"),
        ("lgbm_500k", "LGBM\n500k", "#5EEAD4"),
        ("lgbm_1m", "LGBM\n1M", "#14B8A6"),
        ("lgbm_2.86m", "LGBM\n2.86M", "#0F766E"),
        ("tabpfn4_2.86m", "TabPFN-4\n2.86M Full", "#1D4ED8"),
    ]
    xp = np.arange(len(pk_keys))
    pv = [pk_sum[k]["mean_abs_pct_err"] for k, _, _ in pk_keys]
    bp = axes[1].bar(xp, pv, color=[c for _, _, c in pk_keys], width=0.58)
    for b, v in zip(bp, pv):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 0.1, f"{v:.2f}%", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#0F172A")
    axes[1].set_xticks(xp)
    axes[1].set_xticklabels([lbl for _, lbl, _ in pk_keys], fontsize=9)
    axes[1].set_ylabel("3-Day Mean Grid Peak Abs % Error (lower is better)", fontsize=10)
    axes[1].set_title("B. Full-Grid 3-Coldest-Day Peak Error (All 15,310 Meter-Days)", loc="left", fontweight="bold", fontsize=11)
    axes[1].set_ylim(0, max(pv) * 1.24)
    axes[1].grid(axis="y", alpha=0.22)
    axes[1].spines[["top", "right"]].set_visible(False)

    fig.suptitle("Grid Operator Impact: Cold-Snap & Peak-Day Demand Forecasting Accuracy", x=0.04, ha="left", fontsize=13.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0.0, 1, 0.94])
    p3 = ASSETS_DIR / "energy_cold_snap_peak.png"
    fig.savefig(p3, dpi=200, bbox_inches="tight")
    plt.close(fig)
    created.append(p3)

    return created


def main() -> None:
    df20, dfpk, models = load_energy_preds()
    boot = run_paired_day_bootstrap(df20, models)
    cold = compute_cold_snap_errors(df20, dfpk, models)
    out = {"bootstrap": boot, "cold_snap_audit": cold}
    (RESULTS_DIR / "energy_paired_bootstrap.json").write_text(json.dumps(out, indent=2))
    figs = make_energy_figures(boot, cold)

    print("=== LONDON ENERGY 1,000-RESAMPLE DAY-CLUSTERED BOOTSTRAP SUMMARY ===")
    for name in ["lgbm_100k", "lgbm_500k", "lgbm_1m", "lgbm_2.86m", "tabpfn35_100k", "tabpfn35_500k", "tabpfn35_1m", "tabpfn4_100k", "tabpfn4_500k", "tabpfn4_1m", "tabpfn4_2.86m"]:
        pt = boot["models"][name]["point"]
        ci = boot["models"][name]["ci95"]
        print(
            f"  {name:<14} | MAE={pt['mae']:.4f} {ci['mae']} | RMSE={pt['rmse']:.4f} "
            f"| WAPE={pt['wape_pct']:.2f}% | Pinball={pt['mean_pinball']:.4f} | CRPS={pt['crps_approx']:.4f}"
        )

    print("\n=== PAIRED DAY-CLUSTERED BOOTSTRAP COMPARISONS (1,000 WHOLE-DAY RESAMPLES) ===")
    for comp in boot["paired_comparisons"]:
        print(f"\n  {comp['pair']}:")
        for k, d in comp["deltas"].items():
            print(f"    {k:<14}: delta={d['delta_point']:+.5f}  CI95={d['ci95']}  p={d['p_value_two_sided']:.5f}  win={d['boot_win_rate_pct']}%")

    print("\n=== APPLES-TO-APPLES COLD-SNAP AUDIT (20k WINTER HOLDOUT) ===")
    for k, v in cold["winter_20k_daily_aggregate_errors"].items():
        print(f"  {k:<14} | All119={v['all_119_days_ape_pct']:.2f}% | Sub5C(66)={v['sub_5c_66_days_ape_pct']:.2f}% (bias {v['sub_5c_66_days_bias_pct']:+.2f}%) | ColdDec10(12)={v['coldest_decile_12_days_ape_pct']:.2f}% (bias {v['coldest_decile_12_days_bias_pct']:+.2f}%)")

    print("\n=== FULL-GRID 3-COLDEST-DAY PEAK SLICE (15,310 ROWS) ===")
    for k, v in cold["full_grid_3_coldest_days_15310_rows"].items():
        print(f"  {k:<14} | mean_APE={v['mean_abs_pct_err']:.3f}% (bias {v['bias_pct']:+.2f}%) | per_day={v['per_day']}")

    print("\nSaved figures:", [str(p) for p in figs])


if __name__ == "__main__":
    main()
