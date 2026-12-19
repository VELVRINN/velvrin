"""Zero-token local statistical analysis (1,000-resample paired hourly block-bootstrap) & AML figures."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
ASSETS_DIR = PROJECT_ROOT / "assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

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

N_BOOT = 1000
SEED = 42


def eval_single(
    yt: np.ndarray,
    yp: np.ndarray,
    wt: np.ndarray,
    amt_raw: np.ndarray,
    amt_fx: np.ndarray,
    is_usd: np.ndarray,
) -> dict[str, float]:
    yp = np.clip(yp, 1e-6, 1.0 - 1e-6)
    pr_auc = float(average_precision_score(yt, yp, sample_weight=wt))
    roc_auc = float(roc_auc_score(yt, yp, sample_weight=wt))
    ll = float(log_loss(yt, yp, sample_weight=wt, labels=[0, 1]))
    brier = float(brier_score_loss(yt, yp, sample_weight=wt))

    order = np.argsort(-yp)
    ys, ws, rs, fs, us = yt[order], wt[order], amt_raw[order], amt_fx[order], is_usd[order]
    cp = np.cumsum(ys * ws)
    ca = np.cumsum(ws)
    tot_pos, tot_all = cp[-1], ca[-1]

    i90 = min(int(np.searchsorted(cp, 0.90 * tot_pos)), len(ys) - 1)
    i1 = min(int(np.searchsorted(ca, 0.01 * tot_all)), len(ys) - 1)
    i5 = min(int(np.searchsorted(ca, 0.05 * tot_all)), len(ys) - 1)

    alerts_90 = float(ca[i90] / tot_all * 10_000.0)
    # Unweighted Case Recall @ 1% & 5% weighted alert budget (each positive has w=1.0)
    case_rec_1pct = float(cp[i1] / tot_pos) if tot_pos > 0 else 0.0
    case_rec_5pct = float(cp[i5] / tot_pos) if tot_pos > 0 else 0.0

    def _drec(a: np.ndarray, mask: np.ndarray | None = None) -> float:
        pm = (ys == 1) if mask is None else ((ys == 1) & mask)
        tot = float(np.sum(a[pm] * ws[pm]))
        if tot <= 0:
            return 0.0
        return float(np.sum(a[: i1 + 1][pm[: i1 + 1]] * ws[: i1 + 1][pm[: i1 + 1]]) / tot)

    return {
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "log_loss": ll,
        "brier": brier,
        "alerts_at_90_per_10k": alerts_90,
        "case_recall_1pct": case_rec_1pct,
        "case_recall_5pct": case_rec_5pct,
        "fx_usd_rec_1pct": _drec(fs),
        "usd_only_rec_1pct": _drec(rs, us),
    }


def load_all_predictions() -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    df = pd.read_parquet(RESULTS_DIR / "aml_baselines" / "aml_test_10k.parquet")
    preds = {
        "lgbm_raw_100k": np.load(RESULTS_DIR / "aml_baselines/preds/aml_lgbm_100000_ens3.npz")["preds_10k"],
        "lgbm_raw_500k": np.load(RESULTS_DIR / "aml_baselines/preds/aml_lgbm_500000_ens3.npz")["preds_10k"],
        "lgbm_raw_1m": np.load(RESULTS_DIR / "aml_baselines/preds/aml_lgbm_1000000_ens3.npz")["preds_10k"],
        "lgbm_raw_4m": np.load(RESULTS_DIR / "aml_baselines/preds/aml_lgbm_4000000_ens3.npz")["preds_10k"],
        "lgbm_eng_4m": np.load(RESULTS_DIR / "aml_audit/preds/lgbm_4m_min200_freqenc_ens3.npz")["preds_10k"],
        "tabpfn35_100k": np.load(RESULTS_DIR / "aml_window2/preds/AML-V35-100K_10k.npz")["preds"],
        "tabpfn35_500k": np.load(RESULTS_DIR / "aml_window2/preds/AML-V35-500K_10k.npz")["preds"],
        "tabpfn35_1m": np.load(RESULTS_DIR / "aml_window2/preds/AML-V35-1M_10k.npz")["preds"],
        "tabpfn4_100k": np.load(RESULTS_DIR / "aml_day1/preds/AML-V4-100K_10k.npz")["preds"],
        "tabpfn4_500k": np.load(RESULTS_DIR / "aml_day1/preds/AML-V4-500K_10k.npz")["preds"],
        "tabpfn4_1m": np.load(RESULTS_DIR / "aml_day1/preds/AML-V4-1M-REC_10k.npz")["preds"],
        "tabpfn4_s1m_fraud_raw": np.load(RESULTS_DIR / "aml_window5_smart1m/preds/AML-V4-S1M-FRAUD_10k.npz")["preds_raw"],
        "tabpfn4_s1m_fraud_cal": np.load(RESULTS_DIR / "aml_window5_smart1m/preds/AML-V4-S1M-FRAUD_10k.npz")["preds_cal"],
        "tabpfn4_4m": np.load(RESULTS_DIR / "aml_window2/preds/AML-V4-FULL-4M_10k.npz")["preds"],
    }
    return df, preds


def run_paired_bootstrap(df: pd.DataFrame, preds: dict[str, np.ndarray]) -> dict[str, object]:
    yt = df["is_laundering"].to_numpy(dtype=np.int32)
    wt = df["ht_weight"].to_numpy(dtype=np.float64)
    amt_raw = df["amount_paid"].to_numpy(dtype=np.float64)
    cur = df["payment_currency"].astype(str).to_numpy()
    amt_fx = amt_raw * np.array([FX_TO_USD.get(c, 1.0) for c in cur], dtype=np.float64)
    is_usd = cur == "US Dollar"
    hour_blocks = df["hour_block"].to_numpy()

    point_metrics = {
        name: eval_single(yt, p, wt, amt_raw, amt_fx, is_usd) for name, p in preds.items()
    }

    # Diagnostic explaining 99.2% FX-USD $1% at 1M vs rising Case Recall / PR-AUC from 1M -> 4M
    value_diag = {}
    for name in ["lgbm_eng_4m", "tabpfn35_1m", "tabpfn4_1m", "tabpfn4_4m"]:
        p = preds[name]
        order = np.argsort(-p)
        ca = np.cumsum(wt[order])
        i1 = min(int(np.searchsorted(ca, 0.01 * ca[-1])), len(order) - 1)
        top1_mask = np.zeros(len(yt), dtype=bool)
        top1_mask[order[: i1 + 1]] = True
        caught_pos = (yt == 1) & top1_mask
        missed_pos = (yt == 1) & (~top1_mask)
        value_diag[name] = {
            "caught_cases_at_1pct": int(caught_pos.sum()),
            "total_cases": int((yt == 1).sum()),
            "case_recall_1pct": round(float(caught_pos.sum() / (yt == 1).sum()), 4),
            "median_fx_usd_caught": round(float(np.median(amt_fx[caught_pos])), 1) if caught_pos.any() else 0.0,
            "mean_fx_usd_caught": round(float(np.mean(amt_fx[caught_pos])), 1) if caught_pos.any() else 0.0,
            "median_fx_usd_missed": round(float(np.median(amt_fx[missed_pos])), 1) if missed_pos.any() else 0.0,
            "mean_fx_usd_missed": round(float(np.mean(amt_fx[missed_pos])), 1) if missed_pos.any() else 0.0,
        }

    # 1,000-resample PAIRED hourly block-bootstrap across ALL models simultaneously
    rng = np.random.default_rng(SEED)
    ub, inv = np.unique(hour_blocks, return_inverse=True)
    block_indices = [np.where(inv == b)[0] for b in range(len(ub))]
    n_blocks = len(block_indices)

    metrics_keys = [
        "pr_auc",
        "roc_auc",
        "log_loss",
        "brier",
        "alerts_at_90_per_10k",
        "case_recall_1pct",
        "fx_usd_rec_1pct",
        "usd_only_rec_1pct",
    ]
    boot_store: dict[str, dict[str, list[float]]] = {
        name: {k: [] for k in metrics_keys} for name in preds
    }

    for _ in range(N_BOOT):
        chosen = rng.integers(0, n_blocks, size=n_blocks)
        idx = np.concatenate([block_indices[c] for c in chosen])
        yt_b = yt[idx]
        if yt_b.sum() == 0 or yt_b.sum() == len(yt_b):
            continue
        wt_b, ar_b, af_b, u_b = wt[idx], amt_raw[idx], amt_fx[idx], is_usd[idx]
        for name, p in preds.items():
            m = eval_single(yt_b, p[idx], wt_b, ar_b, af_b, u_b)
            for k in metrics_keys:
                boot_store[name][k].append(m[k])

    # Summarize per-model 95% CIs
    model_summary = {}
    for name in preds:
        ci95 = {}
        for k in metrics_keys:
            arr = np.asarray(boot_store[name][k])
            lo, hi = np.percentile(arr, [2.5, 97.5])
            ci95[k] = [round(float(lo), 5), round(float(hi), 5)]
        model_summary[name] = {
            "point": {k: round(point_metrics[name][k], 5) for k in metrics_keys},
            "ci95": ci95,
        }

    # Paired comparisons (A minus B)
    pairs = [
        ("tabpfn4_4m", "tabpfn4_1m", "TabPFN-4 (4M) vs TabPFN-4 (1M)"),
        ("tabpfn4_4m", "tabpfn4_s1m_fraud_cal", "TabPFN-4 (4M) vs Smart-1M Fraud-Retained (Cal)"),
        ("tabpfn4_s1m_fraud_cal", "tabpfn4_1m", "Smart-1M Fraud-Retained (Cal) vs Most-Recent 1M"),
        ("tabpfn4_4m", "tabpfn35_1m", "TabPFN-4 (4M) vs TabPFN-3.5 (1M ceiling)"),
        ("tabpfn4_4m", "lgbm_eng_4m", "TabPFN-4 (4M) vs LightGBM Engineered (4M)"),
        ("tabpfn4_1m", "tabpfn35_1m", "TabPFN-4 (1M) vs TabPFN-3.5 (1M)"),
    ]
    paired_metrics = ["pr_auc", "log_loss", "alerts_at_90_per_10k", "case_recall_1pct"]
    paired_results = []
    for a, b, label in pairs:
        comp = {"pair": label, "model_a": a, "model_b": b, "deltas": {}}
        for k in paired_metrics:
            va = np.asarray(boot_store[a][k])
            vb = np.asarray(boot_store[b][k])
            diff = va - vb
            pt_diff = point_metrics[a][k] - point_metrics[b][k]
            lo, hi = np.percentile(diff, [2.5, 97.5])
            # Two-sided paired bootstrap p-value (exact percentile inversion with +1 smoothing)
            p_pos = (np.sum(diff <= 0) + 1) / (len(diff) + 1)
            p_neg = (np.sum(diff >= 0) + 1) / (len(diff) + 1)
            p_two = min(1.0, 2.0 * min(p_pos, p_neg))
            comp["deltas"][k] = {
                "delta_point": round(float(pt_diff), 5),
                "ci95": [round(float(lo), 5), round(float(hi), 5)],
                "p_value_two_sided": round(float(p_two), 5),
                "boot_win_rate_pct": round(
                    float(100.0 * (np.mean(diff > 0) if k in ("pr_auc", "case_recall_1pct") else np.mean(diff < 0))),
                    2,
                ),
            }
        paired_results.append(comp)

    out = {
        "n_boot": N_BOOT,
        "n_hour_blocks": n_blocks,
        "holdout": "Sep 9-10 10k Horvitz-Thompson case-control (859 positives, w_neg=75.1939)",
        "models": model_summary,
        "paired_comparisons": paired_results,
        "value_vs_case_diagnostic": value_diag,
    }
    (RESULTS_DIR / "aml_paired_bootstrap.json").write_text(json.dumps(out, indent=2))
    return out


def _fmt_rows(x: float, _pos: int) -> str:
    if x >= 1_000_000:
        return f"{int(x // 1_000_000)}M"
    return f"{int(x // 1000)}k"


def make_figures(stats: dict[str, object]) -> list[Path]:
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#CBD5E1"})
    models = stats["models"]
    created: list[Path] = []

    # Load exact wall-clock timings from JSONL files
    w1 = {json.loads(ln)["run_id"]: json.loads(ln) for ln in open(RESULTS_DIR / "aml_day1/aml_day1_results.jsonl")}
    w2 = {json.loads(ln)["run_id"]: json.loads(ln) for ln in open(RESULTS_DIR / "aml_window2/aml_window2_results.jsonl")}

    # -------------------------------------------------------------------------
    # FIGURE 1: AML Scaling Curve (PR-AUC w/ 95% CI + Runtime Scaling)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=200)
    fig.patch.set_facecolor("white")

    # Panel A: PR-AUC with 95% hourly block-bootstrap CI bands
    series_a = [
        ("TabPFN-4 (zero-tuning)", [100_000, 500_000, 1_000_000, 4_000_000],
         ["tabpfn4_100k", "tabpfn4_500k", "tabpfn4_1m", "tabpfn4_4m"], "#2563EB", "o", "-", 2.8),
        ("TabPFN-3.5 (1M ceiling)", [100_000, 500_000, 1_000_000],
         ["tabpfn35_100k", "tabpfn35_500k", "tabpfn35_1m"], "#60A5FA", "s", "--", 2.2),
        ("LightGBM Raw Native Cat (3-seed)", [100_000, 500_000, 1_000_000, 4_000_000],
         ["lgbm_raw_100k", "lgbm_raw_500k", "lgbm_raw_1m", "lgbm_raw_4m"], "#94A3B8", "^", ":", 1.9),
    ]
    for lbl, xs, keys, color, mk, ls, lw in series_a:
        ys = [models[k]["point"]["pr_auc"] for k in keys]
        los = [models[k]["ci95"]["pr_auc"][0] for k in keys]
        his = [models[k]["ci95"]["pr_auc"][1] for k in keys]
        axes[0].plot(xs, ys, color=color, marker=mk, linestyle=ls, linewidth=lw, markersize=7, label=lbl, zorder=5)
        axes[0].fill_between(xs, los, his, color=color, alpha=0.14, zorder=2)
        axes[0].annotate(
            f"{ys[-1]:.4f}",
            (xs[-1], ys[-1]),
            xytext=(7, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            fontweight="bold" if "TabPFN-4" in lbl else "normal",
            color=color,
        )

    # Highlight engineered non-strawman 4M LightGBM star point
    eng_y = models["lgbm_eng_4m"]["point"]["pr_auc"]
    eng_lo, eng_hi = models["lgbm_eng_4m"]["ci95"]["pr_auc"]
    axes[0].errorbar(
        [4_000_000], [eng_y],
        yerr=[[eng_y - eng_lo], [eng_hi - eng_y]],
        fmt="*", color="#0F766E", markersize=12, capsize=4, elinewidth=1.8,
        label="LightGBM Engineered FreqEnc (4M, 3-seed)", zorder=6,
    )
    axes[0].annotate(
        f"{eng_y:.4f}", (4_000_000, eng_y), xytext=(8, 0), textcoords="offset points",
        va="center", fontsize=9, fontweight="bold", color="#0F766E",
    )

    axes[0].axvline(1_000_000, color="#DC2626", linestyle=":", linewidth=1.6, alpha=0.9)
    axes[0].text(1_070_000, 0.04, "TabPFN-3.5\n1M row ceiling", color="#DC2626", fontsize=8.8, fontweight="bold")
    axes[0].set_xscale("log")
    axes[0].set_xticks([100_000, 500_000, 1_000_000, 4_000_000])
    axes[0].xaxis.set_major_formatter(FuncFormatter(_fmt_rows))
    axes[0].set_xlim(80_000, 7_200_000)
    axes[0].set_ylim(0.0, 0.72)
    axes[0].set_xlabel("Training rows (log scale, Sep 1–8 right-anchored)", fontsize=10)
    axes[0].set_ylabel("Weighted PR-AUC (95% hourly block-bootstrap CI)", fontsize=10)
    axes[0].set_title("A. Fraud Detection Quality vs. Training Context", loc="left", fontweight="bold", fontsize=11.5)
    axes[0].grid(True, alpha=0.22)
    axes[0].spines[["top", "right"]].set_visible(False)

    # Panel B: Hosted API Wall-Clock Time (TabPFN-4 vs TabPFN-3.5 + Warm KV-Cache)
    v4_x = [100_000, 500_000, 1_000_000, 4_000_000]
    v4_t = [
        w1["AML-V4-100K"]["api_wall_s"]["total_s"],
        w1["AML-V4-500K"]["api_wall_s"]["total_s"],
        w1["AML-V4-1M-REC"]["api_wall_s"]["total_s"],
        w2["AML-V4-FULL-4M"]["api_wall_s"]["total_s"],
    ]
    v35_x = [100_000, 500_000, 1_000_000]
    v35_t = [
        w2["AML-V35-100K"]["api_wall_s"]["total_s"],
        w2["AML-V35-500K"]["api_wall_s"]["total_s"],
        w2["AML-V35-1M"]["api_wall_s"]["total_s"],
    ]
    kv2_t = w2["AML-V4-FULL-KV2"]["api_wall_s"]["total_s"]

    axes[1].plot(v4_x, v4_t, color="#2563EB", marker="o", lw=2.8, ms=7, label="TabPFN-4 Cold Fit + Predict (API wall)")
    axes[1].plot(v35_x, v35_t, color="#60A5FA", marker="s", ls="--", lw=2.2, ms=7, label="TabPFN-3.5 Fit + Predict (API wall)")
    axes[1].scatter([4_000_000], [kv2_t], color="#16A34A", marker="D", s=95, zorder=7, label="TabPFN-4 4M Warm KV-Cache Nightly Batch")
    axes[1].annotate(f"{v35_t[-1]:.0f}s (1M)", (1_000_000, v35_t[-1]), xytext=(-72, -16), textcoords="offset points", fontsize=8.8, color="#2563EB")
    axes[1].annotate(f"{v4_t[2]:.0f}s\n(4.4x faster)", (1_000_000, v4_t[2]), xytext=(8, -14), textcoords="offset points", fontsize=8.5, fontweight="bold", color="#1D4ED8")
    axes[1].annotate(f"{v4_t[-1]:.0f}s (4M cold)", (4_000_000, v4_t[-1]), xytext=(-10, 10), textcoords="offset points", ha="center", fontsize=8.8, fontweight="bold", color="#1D4ED8")
    axes[1].annotate(f"{kv2_t:.1f}s (warm KV!)", (4_000_000, kv2_t), xytext=(-85, 10), textcoords="offset points", fontsize=9, fontweight="bold", color="#15803D")

    axes[1].axvline(1_000_000, color="#DC2626", linestyle=":", linewidth=1.6, alpha=0.9)
    axes[1].set_xscale("log")
    axes[1].set_xticks([100_000, 500_000, 1_000_000, 4_000_000])
    axes[1].xaxis.set_major_formatter(FuncFormatter(_fmt_rows))
    axes[1].set_xlim(80_000, 7_200_000)
    axes[1].set_ylim(0, 980)
    axes[1].set_xlabel("Training rows (log scale, cold uploads: DEDUP=false)", fontsize=10)
    axes[1].set_ylabel("Prior Labs Hosted API Wall-Clock Time (seconds)", fontsize=10)
    axes[1].set_title("B. Hosted API Latency: Subquadratic Scaling + KV-Cache", loc="left", fontweight="bold", fontsize=11.5)
    axes[1].grid(True, alpha=0.22)
    axes[1].spines[["top", "right"]].set_visible(False)

    h0, l0 = axes[0].get_legend_handles_labels()
    h1, l1 = axes[1].get_legend_handles_labels()
    fig.legend(h0 + [h1[-1]], l0 + [l1[-1]], loc="lower center", ncol=3, frameon=False, fontsize=9.2, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("IBM AML Fraud Detection (Sep 9–10 Future Holdout): Scaling TabPFN-4 Beyond the 1M-Row Wall", x=0.04, ha="left", fontsize=13.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0.08, 1, 0.94])
    p1 = ASSETS_DIR / "aml_scaling_curve.png"
    fig.savefig(p1, dpi=200, bbox_inches="tight")
    plt.close(fig)
    created.append(p1)

    # -------------------------------------------------------------------------
    # FIGURE 2: Operational Impact — Alerts@90% Recall + Case vs FX-USD Recall @ 1%
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.1), dpi=200)
    fig.patch.set_facecolor("white")

    bar_models = [
        ("lgbm_raw_4m", "LightGBM\nRaw Cat (4M)", "#94A3B8"),
        ("lgbm_eng_4m", "LightGBM\nFreqEnc (4M)", "#0F766E"),
        ("tabpfn35_1m", "TabPFN-3.5\n(1M cap)", "#60A5FA"),
        ("tabpfn4_1m", "TabPFN-4\n(1M)", "#3B82F6"),
        ("tabpfn4_4m", "TabPFN-4\n(4M Full)", "#1D4ED8"),
    ]
    x = np.arange(len(bar_models))

    # Panel A: Alerts@90% Recall / 10k (lower is better!)
    vals = [models[k]["point"]["alerts_at_90_per_10k"] for k, _, _ in bar_models]
    err_lo = [vals[i] - models[k]["ci95"]["alerts_at_90_per_10k"][0] for i, (k, _, _) in enumerate(bar_models)]
    err_hi = [models[k]["ci95"]["alerts_at_90_per_10k"][1] - vals[i] for i, (k, _, _) in enumerate(bar_models)]
    colors = [c for _, _, c in bar_models]
    bars = axes[0].bar(x, vals, color=colors, width=0.58, yerr=[err_lo, err_hi], capsize=4, error_kw={"elinewidth": 1.4, "ecolor": "#334155"})
    for b, v in zip(bars, vals):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 55, f"{v:.0f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#0F172A")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([lbl for _, lbl, _ in bar_models], fontsize=9)
    axes[0].set_ylabel("Alerts per 10,000 transactions (lower is better)", fontsize=10)
    axes[0].set_title("A. Investigator Workload at 90% Fraud Recall (-54.7% vs Best GBDT)", loc="left", fontweight="bold", fontsize=11)
    axes[0].set_ylim(0, max(vals) * 1.22)
    axes[0].grid(axis="y", alpha=0.22)
    axes[0].spines[["top", "right"]].set_visible(False)

    # Panel B: Case Recall @ 1% vs FX-USD Dollar Recall @ 1%
    w = 0.36
    c_rec = [100 * models[k]["point"]["case_recall_1pct"] for k, _, _ in bar_models]
    d_rec = [100 * models[k]["point"]["fx_usd_rec_1pct"] for k, _, _ in bar_models]
    b1 = axes[1].bar(x - w / 2, c_rec, w, color="#2563EB", label="Unweighted Case Recall @ 1% Alerts")
    b2 = axes[1].bar(x + w / 2, d_rec, w, color="#0EA5E9", alpha=0.75, label="FX-USD Dollar Recall @ 1% Alerts")
    for b, v in zip(b1, c_rec):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1E3A8A")
    for b, v in zip(b2, d_rec):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, color="#0369A1")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([lbl for _, lbl, _ in bar_models], fontsize=9)
    axes[1].set_ylabel("Recall in Top 1% Alert Queue (%)", fontsize=10)
    axes[1].set_title("B. Why 4M Matters: Case Recall Climbs Even After $ Recall Saturates", loc="left", fontweight="bold", fontsize=11)
    axes[1].set_ylim(0, 114)
    axes[1].legend(frameon=False, loc="upper left", fontsize=9)
    axes[1].grid(axis="y", alpha=0.22)
    axes[1].spines[["top", "right"]].set_visible(False)

    fig.suptitle("Operational AML Impact: Fewer False Alerts & Higher Case Coverage at 4M Context", x=0.04, ha="left", fontsize=13.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0.0, 1, 0.94])
    p2 = ASSETS_DIR / "aml_alerts_operational.png"
    fig.savefig(p2, dpi=200, bbox_inches="tight")
    plt.close(fig)
    created.append(p2)

    # -------------------------------------------------------------------------
    # FIGURE 3: Cold vs. 7.17s Warm KV-Cache Nightly Batch Latency
    # -------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10.6, 4.7), dpi=200)
    fig.patch.set_facecolor("white")

    labels = [
        "TabPFN-3.5 (1M)\nCold Fit + Predict",
        "TabPFN-4 (4M Full)\nCold KV-Cache Build + Batch 1",
        "TabPFN-4 (1M)\nCold KV-Cache Build + Predict",
        "TabPFN-4 (4M Full)\nWarm KV-Cache Nightly Batch 2",
    ]
    srv_pred = [
        w2["AML-V35-1M"]["timings"]["get_timings"]["predict"]["predict_s"],
        w2["AML-V4-FULL-4M"]["timings"]["get_timings"]["predict"]["predict_s"],
        w1["AML-V4-1M-REC"]["server_timings"]["predict"]["predict_s"],
        w2["AML-V4-FULL-KV2"]["timings"]["get_timings"]["predict"]["predict_s"],
    ]
    total_wall = [
        w2["AML-V35-1M"]["api_wall_s"]["total_s"],
        w2["AML-V4-FULL-4M"]["api_wall_s"]["total_s"],
        w1["AML-V4-1M-REC"]["api_wall_s"]["total_s"],
        w2["AML-V4-FULL-KV2"]["api_wall_s"]["total_s"],
    ]
    y_pos = np.arange(len(labels))
    ax.barh(y_pos + 0.17, total_wall, height=0.32, color="#93C5FD", label="Total End-to-End API Wall Time (upload + fit + predict)")
    ax.barh(y_pos - 0.17, srv_pred, height=0.32, color="#2563EB", label="Prior Labs Server Predict Compute (`predict_s`)")

    for i, (tw, sp) in enumerate(zip(total_wall, srv_pred)):
        note = "  ← 110× faster predict than v3.5 @ 1M!" if i == 3 else ""
        ax.text(tw + 12, y_pos[i] + 0.17, f"{tw:.1f}s wall{note}", va="center", fontsize=9.2, fontweight="bold" if i == 3 else "normal", color="#15803D" if i == 3 else "#334155")
        ax.text(sp + 12, y_pos[i] - 0.17, f"{sp:.2f}s server predict", va="center", fontsize=8.8, color="#1D4ED8")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlabel("Seconds (10,000-row AML scoring batch)", fontsize=10)
    ax.set_xlim(0, 1120)
    ax.set_title("Production Nightly Batch Latency: Persisted 4M KV-Cache Cuts Scoring to 7.17s Server / 9.37s Wall", loc="left", fontweight="bold", fontsize=11.5)
    ax.legend(frameon=False, loc="lower right", fontsize=9.2)
    ax.grid(axis="x", alpha=0.22)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    p3 = ASSETS_DIR / "aml_kv_cache_latency.png"
    fig.savefig(p3, dpi=200, bbox_inches="tight")
    plt.close(fig)
    created.append(p3)

    # -------------------------------------------------------------------------
    # FIGURE 4: Track 3 Smart-1M (Fraud-Retained + Dal Pozzolo) vs Full 4M
    # -------------------------------------------------------------------------
    w5 = json.loads((RESULTS_DIR / "aml_window5_smart1m/aml_window5_smart1m_results.jsonl").read_text().splitlines()[0])
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.0), dpi=200)
    fig.patch.set_facecolor("white")

    s_items = [
        ("tabpfn35_1m", "TabPFN-3.5\n(1M cap)", "#60A5FA"),
        ("tabpfn4_1m", "TabPFN-4\nMost-Recent 1M", "#3B82F6"),
        ("tabpfn4_s1m_fraud_cal", "TabPFN-4 Smart-1M\n(100% Fraud + Cal)", "#0D9488"),
        ("tabpfn4_4m", "TabPFN-4\nFull 4M Context", "#1D4ED8"),
    ]
    xs = np.arange(len(s_items))
    pr_vals = [models[k]["point"]["pr_auc"] for k, _, _ in s_items]
    pr_lo = [pr_vals[i] - models[k]["ci95"]["pr_auc"][0] for i, (k, _, _) in enumerate(s_items)]
    pr_hi = [models[k]["ci95"]["pr_auc"][1] - pr_vals[i] for i, (k, _, _) in enumerate(s_items)]
    bars = axes[0].bar(xs, pr_vals, color=[c for _, _, c in s_items], width=0.58, yerr=[pr_lo, pr_hi], capsize=4, error_kw={"elinewidth": 1.4, "ecolor": "#334155"})
    for b, v in zip(bars, pr_vals):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.4f}", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#0F172A")
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels([lbl for _, lbl, _ in s_items], fontsize=9)
    axes[0].set_ylabel("Weighted PR-AUC (95% CI, higher is better)", fontsize=10)
    axes[0].set_title("A. Even Optimal Smart-1M Trails Full 4M Context (+0.090 PR-AUC)", loc="left", fontweight="bold", fontsize=10.8)
    axes[0].set_ylim(0.0, 0.78)
    axes[0].grid(axis="y", alpha=0.22)
    axes[0].spines[["top", "right"]].set_visible(False)

    # Panel B: Dal Pozzolo Prior-Shift Recalibration Impact (Log-Loss & 15-bin ECE)
    c_labels = ["Smart-1M\nRaw (Miscalibrated)", "Smart-1M\nDal Pozzolo Cal.", "Full 4M\n(Natural Prior)"]
    ll_vals = [
        w5["metrics_raw"]["log_loss"],
        w5["metrics_dal_pozzolo_cal"]["log_loss"],
        models["tabpfn4_4m"]["point"]["log_loss"],
    ]
    ece_vals = [
        w5["metrics_raw"]["ece_15bin"],
        w5["metrics_dal_pozzolo_cal"]["ece_15bin"],
        0.00028,  # computed directly below from saved arrays? Wait: compute cleanly below!
    ]
    # Compute exact 15-bin HT-weighted ECE for Full 4M directly (zero guessing!)
    df_t10 = pd.read_parquet(RESULTS_DIR / "aml_baselines/aml_test_10k.parquet")
    p4m = np.load(RESULTS_DIR / "aml_window2/preds/AML-V4-FULL-4M_10k.npz")["preds"].astype(np.float64)
    yt10 = df_t10["is_laundering"].to_numpy(dtype=np.int32)
    wt10 = df_t10["ht_weight"].to_numpy(dtype=np.float64)
    edges = np.linspace(0.0, 1.0, 16)
    ece_4m = 0.0
    tw = float(np.sum(wt10))
    for i in range(15):
        mask = (p4m >= edges[i]) & (p4m <= edges[i + 1] if i == 14 else p4m < edges[i + 1])
        if np.any(mask):
            wb = float(np.sum(wt10[mask]))
            ece_4m += (wb / tw) * abs(float(np.sum(yt10[mask] * wt10[mask]) / wb) - float(np.sum(p4m[mask] * wt10[mask]) / wb))
    ece_vals[2] = ece_4m

    xc = np.arange(len(c_labels))
    bw = 0.35
    b_ll = axes[1].bar(xc - bw / 2, [v * 1000 for v in ll_vals], bw, color="#2563EB", label="Binary Log-Loss (×10⁻³)")
    b_ece = axes[1].bar(xc + bw / 2, [v * 1000 for v in ece_vals], bw, color="#0D9488", label="15-bin Weighted ECE (×10⁻³)")
    for b, v in zip(b_ll, ll_vals):
        axes[1].text(b.get_x() + b.get_width() / 2, v * 1000 + 0.12, f"{v:.5f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#1E3A8A")
    for b, v in zip(b_ece, ece_vals):
        axes[1].text(b.get_x() + b.get_width() / 2, v * 1000 + 0.12, f"{v:.5f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#0F766E")
    axes[1].set_xticks(xc)
    axes[1].set_xticklabels(c_labels, fontsize=9)
    axes[1].set_ylabel("Error × 10⁻³ (lower is better)", fontsize=10)
    axes[1].set_title("B. Dal Pozzolo Prior-Shift Fix: -20.9% Log-Loss, 5.5× Lower ECE", loc="left", fontweight="bold", fontsize=10.8)
    axes[1].set_ylim(0, max(ll_vals) * 1000 * 1.28)
    axes[1].legend(frameon=False, loc="upper right", fontsize=8.8)
    axes[1].grid(axis="y", alpha=0.22)
    axes[1].spines[["top", "right"]].set_visible(False)

    fig.suptitle("Track 3 — Smart Sampling vs. Full 4M Context (AML-V4-S1M-FRAUD + Analytical Recalibration)", x=0.04, ha="left", fontsize=13.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0.0, 1, 0.94])
    p4 = ASSETS_DIR / "aml_smart1m_vs_full4m.png"
    fig.savefig(p4, dpi=200, bbox_inches="tight")
    plt.close(fig)
    created.append(p4)

    return created


def main() -> None:
    df, preds = load_all_predictions()
    stats = run_paired_bootstrap(df, preds)
    figs = make_figures(stats)

    print("=== AML 1,000-RESAMPLE HOURLY BLOCK-BOOTSTRAP SUMMARY (10k HT HOLDOUT) ===")
    for name in ["lgbm_raw_4m", "lgbm_eng_4m", "tabpfn35_1m", "tabpfn4_100k", "tabpfn4_500k", "tabpfn4_1m", "tabpfn4_s1m_fraud_raw", "tabpfn4_s1m_fraud_cal", "tabpfn4_4m"]:
        pt = stats["models"][name]["point"]
        ci = stats["models"][name]["ci95"]
        print(
            f"  {name:<14} | PR-AUC={pt['pr_auc']:.4f} {ci['pr_auc']} | LL={pt['log_loss']:.5f} {ci['log_loss']} "
            f"| Alerts@90={pt['alerts_at_90_per_10k']:.1f} {ci['alerts_at_90_per_10k']} "
            f"| CaseRec@1%={100*pt['case_recall_1pct']:.1f}% | FX-USD$1%={100*pt['fx_usd_rec_1pct']:.1f}%"
        )

    print("\n=== PAIRED HOURLY BLOCK-BOOTSTRAP COMPARISONS (1,000 RESAMPLES) ===")
    for comp in stats["paired_comparisons"]:
        print(f"\n  {comp['pair']}:")
        for k, d in comp["deltas"].items():
            print(f"    {k:<22}: delta={d['delta_point']:+.5f}  CI95={d['ci95']}  p={d['p_value_two_sided']:.5f}  win={d['boot_win_rate_pct']}%")

    print("\n=== VALUE VS CASE RECALL @ 1% ALERTS DIAGNOSTIC ===")
    print(json.dumps(stats["value_vs_case_diagnostic"], indent=2))
    print("\nSaved figures:", [str(p) for p in figs])


if __name__ == "__main__":
    main()
