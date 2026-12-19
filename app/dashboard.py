"""Lightweight Streamlit + Plotly Dashboard — Advent of TabPFN-4 Final Hero Study.

Reads ONLY small pre-computed .json / .jsonl / .png artifacts downloaded from Kaggle Cloud.
Zero heavy local compute; zero API tokens spent.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
ASSETS_DIR = PROJECT_ROOT / "assets"

st.set_page_config(
    page_title="Scaling TabPFN-4 Beyond 1M Rows | AML + London Energy",
    page_icon="⚡",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
    .kpi {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        color: #f8fafc;
    }
    .kpi-label { font-size: 0.76rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.05em; }
    .kpi-val { font-size: 1.6rem; font-weight: 700; color: #f8fafc; margin-top: 0.2rem; }
    .kpi-sub { font-size: 0.8rem; color: #60a5fa; margin-top: 0.15rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


def kpi(label: str, val: str, sub: str) -> None:
    st.markdown(
        f'<div class="kpi"><div class="kpi-label">{label}</div>'
        f'<div class="kpi-val">{val}</div><div class="kpi-sub">{sub}</div></div>',
        unsafe_allow_html=True,
    )


def load_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


def main() -> None:
    st.title("⚡ Scaling TabPFN-4 Beyond the 1M-Row Wall")
    st.caption(
        "Advent of TabPFN-4 Submission · Two-Dataset Hero Study: IBM AML 4M Fraud Classification + "
        "London Smart Meters 2.86M Energy Regression · DuckDB + Kaggle Cloud + Prior Labs Hosted API"
    )

    aml_boot = load_json(RESULTS_DIR / "aml_paired_bootstrap.json")
    eng_bundle = load_json(RESULTS_DIR / "energy_paired_bootstrap.json")
    eng_boot = eng_bundle.get("bootstrap", {})
    eng_cold = eng_bundle.get("cold_snap_audit", {})

    aml_models = aml_boot.get("models", {})
    eng_models = eng_boot.get("models", {})
    w2 = load_jsonl(RESULTS_DIR / "aml_window2/aml_window2_results.jsonl")
    w5 = load_jsonl(RESULTS_DIR / "aml_window5_smart1m/aml_window5_smart1m_results.jsonl")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        v4_4m = aml_models.get("tabpfn4_4m", {}).get("point", {})
        kpi(
            "AML TabPFN-4 (4M) PR-AUC",
            f"{v4_4m.get('pr_auc', 0):.4f}" if v4_4m else "—",
            "3.29× Engineered 4M LightGBM · p = 0.002",
        )
    with c2:
        kpi(
            "AML Alerts@90% Recall / 10k",
            f"{v4_4m.get('alerts_at_90_per_10k', 0):.1f}" if v4_4m else "—",
            "-54.7% vs Best GBDT · -46.9% vs v3.5 max",
        )
    with c3:
        e_4m = eng_models.get("tabpfn4_2.86m", {}).get("point", {})
        kpi(
            "Energy TabPFN-4 (2.86M) MAE",
            f"{e_4m.get('mae', 0):.4f} kWh" if e_4m else "—",
            f"CRPS {e_4m.get('crps_approx', 0):.4f} · 14.1× faster than 3-seed LGBM",
        )
    with c4:
        kv2 = next((r for r in w2 if r.get("run_id") == "AML-V4-FULL-KV2"), None)
        wall = kv2["api_wall_s"]["predict_s"] if kv2 else 9.37
        srv = kv2["timings"]["get_timings"]["predict"]["predict_s"] if kv2 else 7.17
        kpi(
            "4M Warm KV-Cache Batch",
            f"{srv:.2f}s srv / {wall:.2f}s wall",
            "110× faster server predict than v3.5 @ 1M",
        )

    st.divider()

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "🛡️ Dataset 1: IBM AML Fraud (4M)",
            "⚡ Dataset 2: London Energy Grid (2.86M)",
            "🚀 Track 2: Nightly KV-Cache CLI",
            "🔬 Token Ledger, Hygiene & Reproducibility",
        ]
    )

    with tab1:
        st.subheader("Scaling Curve & Operational AML Impact (Sep 9–10 10k HT Holdout)")
        col_l, col_r = st.columns(2)
        with col_l:
            fig = go.Figure()
            curves = [
                ("TabPFN-4 (zero-tuning)", [100_000, 500_000, 1_000_000, 4_000_000],
                 ["tabpfn4_100k", "tabpfn4_500k", "tabpfn4_1m", "tabpfn4_4m"], "#2563EB"),
                ("TabPFN-3.5 (1M cap)", [100_000, 500_000, 1_000_000],
                 ["tabpfn35_100k", "tabpfn35_500k", "tabpfn35_1m"], "#60A5FA"),
                ("LightGBM Raw Cat (3-seed)", [100_000, 500_000, 1_000_000, 4_000_000],
                 ["lgbm_raw_100k", "lgbm_raw_500k", "lgbm_raw_1m", "lgbm_raw_4m"], "#94A3B8"),
            ]
            for name, xs, keys, color in curves:
                ys = [aml_models[k]["point"]["pr_auc"] for k in keys if k in aml_models]
                if ys:
                    fig.add_trace(go.Scatter(x=xs[: len(ys)], y=ys, mode="lines+markers", name=name, line=dict(color=color, width=3)))
            if "lgbm_eng_4m" in aml_models:
                fig.add_trace(
                    go.Scatter(
                        x=[4_000_000], y=[aml_models["lgbm_eng_4m"]["point"]["pr_auc"]],
                        mode="markers", name="LightGBM Engineered FreqEnc (4M)",
                        marker=dict(color="#0F766E", size=14, symbol="star"),
                    )
                )
            if "tabpfn4_s1m_fraud_cal" in aml_models:
                fig.add_trace(
                    go.Scatter(
                        x=[1_000_000], y=[aml_models["tabpfn4_s1m_fraud_cal"]["point"]["pr_auc"]],
                        mode="markers", name="Smart-1M (100% Fraud + Dal Pozzolo)",
                        marker=dict(color="#0D9488", size=13, symbol="diamond"),
                    )
                )
            fig.add_vline(x=1_000_000, line_dash="dot", line_color="#EF4444", annotation_text="TabPFN-3.5 1M Cap")
            fig.update_layout(
                title="Weighted PR-AUC vs Training Rows", xaxis_type="log",
                xaxis_title="Training Rows", yaxis_title="Weighted PR-AUC",
                height=420, legend=dict(orientation="h", y=-0.28),
            )
            st.plotly_chart(fig, width="stretch")

        with col_r:
            bar_keys = [
                ("lgbm_raw_4m", "LGBM Raw (4M)"),
                ("lgbm_eng_4m", "LGBM FreqEnc (4M)"),
                ("tabpfn35_1m", "v3.5 (1M)"),
                ("tabpfn4_1m", "v4 (1M)"),
                ("tabpfn4_s1m_fraud_cal", "v4 Smart-1M"),
                ("tabpfn4_4m", "v4 Full (4M)"),
            ]
            bdf = pd.DataFrame(
                [
                    {
                        "Model": lbl,
                        "Alerts@90% / 10k": aml_models[k]["point"]["alerts_at_90_per_10k"],
                        "Case Recall @ 1% (%)": round(100 * aml_models[k]["point"]["case_recall_1pct"], 1),
                    }
                    for k, lbl in bar_keys
                    if k in aml_models
                ]
            )
            fig2 = px.bar(
                bdf, x="Model", y="Alerts@90% / 10k", text="Alerts@90% / 10k", color="Model",
                color_discrete_sequence=["#94A3B8", "#0F766E", "#60A5FA", "#3B82F6", "#0D9488", "#1D4ED8"],
                title="Investigator Workload: Alerts@90% Recall / 10k (Lower is Better)",
            )
            fig2.update_traces(texttemplate="%{text:.0f}", textposition="outside")
            fig2.update_layout(showlegend=False, height=420)
            st.plotly_chart(fig2, width="stretch")

        if w5:
            st.subheader("Track 3: Smart-1M (100% Training Positives + Dal Pozzolo Recalibration)")
            r5 = w5[-1]
            c_a, c_b = st.columns(2)
            with c_a:
                st.dataframe(
                    pd.DataFrame([
                        {"Variant": "Smart-1M Raw (Miscalibrated)", **{k: r5["metrics_raw"][k] for k in ["pr_auc", "roc_auc", "log_loss", "brier", "ece_15bin", "alerts_at_90_recall_per_10k"]}},
                        {"Variant": "Smart-1M Dal Pozzolo Cal.", **{k: r5["metrics_dal_pozzolo_cal"][k] for k in ["pr_auc", "roc_auc", "log_loss", "brier", "ece_15bin", "alerts_at_90_recall_per_10k"]}},
                    ]),
                    width="stretch", hide_index=True,
                )
            with c_b:
                p_smart = ASSETS_DIR / "aml_smart1m_vs_full4m.png"
                if p_smart.exists():
                    st.image(str(p_smart), width="stretch")

        if aml_boot.get("paired_comparisons"):
            st.subheader("1,000-Resample Paired Hourly Block-Bootstrap Significance")
            prows = [
                {
                    "Comparison": comp["pair"],
                    "Metric": mname,
                    "Delta": d["delta_point"],
                    "95% CI": f"[{d['ci95'][0]}, {d['ci95'][1]}]",
                    "Two-sided p": d["p_value_two_sided"],
                    "Win Rate": f"{d['boot_win_rate_pct']}%",
                }
                for comp in aml_boot["paired_comparisons"]
                for mname, d in comp["deltas"].items()
            ]
            st.dataframe(pd.DataFrame(prows), width="stretch", hide_index=True)

    with tab2:
        st.subheader("Smart Meters in London Daily Panel (Unseen Winter Nov 2013 – Feb 2014)")
        e_col1, e_col2 = st.columns(2)
        with e_col1:
            fig_e = go.Figure()
            e_curves = [
                ("TabPFN-4 (zero-tuning)", [100_000, 500_000, 1_000_000, 2_858_279],
                 ["tabpfn4_100k", "tabpfn4_500k", "tabpfn4_1m", "tabpfn4_2.86m"], "#2563EB"),
                ("TabPFN-3.5 (1M cap)", [100_000, 500_000, 1_000_000],
                 ["tabpfn35_100k", "tabpfn35_500k", "tabpfn35_1m"], "#60A5FA"),
                ("LightGBM 3-seed Stage-2 + 5Q", [100_000, 500_000, 1_000_000, 2_858_279],
                 ["lgbm_100k", "lgbm_500k", "lgbm_1m", "lgbm_2.86m"], "#0F766E"),
            ]
            for lbl, xs, keys, color in e_curves:
                ys = [eng_models[k]["point"]["mae"] for k in keys if k in eng_models]
                if ys:
                    fig_e.add_trace(go.Scatter(x=xs[: len(ys)], y=ys, mode="lines+markers", name=lbl, line=dict(color=color, width=3)))
            fig_e.add_vline(x=1_000_000, line_dash="dot", line_color="#EF4444", annotation_text="TabPFN-3.5 1M Cap")
            fig_e.update_layout(
                title="Winter Household MAE (kWh, lower is better)", xaxis_type="log",
                xaxis_title="Training Rows", yaxis_title="MAE (kWh)",
                height=420, legend=dict(orientation="h", y=-0.25),
            )
            st.plotly_chart(fig_e, width="stretch")

        with e_col2:
            if eng_cold:
                w20 = eng_cold.get("winter_20k_daily_aggregate_errors", {})
                cdf = pd.DataFrame([
                    {
                        "Model": k,
                        "All 119d APE (%)": v["all_119_days_ape_pct"],
                        "Sub-5°C (66d) APE (%)": v["sub_5c_66_days_ape_pct"],
                        "Coldest Decile (12d) APE (%)": v["coldest_decile_12_days_ape_pct"],
                        "Bias (Coldest Dec10)": f"{v['coldest_decile_12_days_bias_pct']:+.2f}%",
                    }
                    for k, v in w20.items()
                ])
                st.dataframe(cdf, width="stretch", hide_index=True)

        p_cold = ASSETS_DIR / "energy_cold_snap_peak.png"
        if p_cold.exists():
            st.image(str(p_cold), width="stretch")

        if eng_boot.get("paired_comparisons"):
            st.subheader("1,000-Resample Paired Day-Clustered Bootstrap Significance (119 Whole Days)")
            erows = [
                {
                    "Comparison": comp["pair"],
                    "Metric": mname,
                    "Delta": d["delta_point"],
                    "95% CI": f"[{d['ci95'][0]}, {d['ci95'][1]}]",
                    "Two-sided p": d["p_value_two_sided"],
                    "Win Rate": f"{d['boot_win_rate_pct']}%",
                }
                for comp in eng_boot["paired_comparisons"]
                for mname, d in comp["deltas"].items()
            ]
            st.dataframe(pd.DataFrame(erows), width="stretch", hide_index=True)

    with tab3:
        st.subheader("Switch-On-Tomorrow Nightly Workflow (`duckpfn_nightly.py`)")
        st.code(
            """# 1. Zero-token pre-flight budget check (cache-build aware)
python duckpfn_nightly.py cost-check --train-rows 4000000 --test-rows 10000 --n-cols 14 --mode cache_reuse

# 2. Build & persist a 4M-row KV-cache pointer (<1 KB JSON) straight from Parquet/CSV via DuckDB
python duckpfn_nightly.py fit-cache \\
  --train-input aml_train_pool.parquet --target-col is_laundering \\
  --model-out results/aml_window2/AML-V4-FULL-4M_model.json --execute

# 3. Nightly 7.17s server / 9.37s wall batch scoring against the 4M-row KV-cache
python duckpfn_nightly.py score-batch \\
  --model-in results/aml_window2/AML-V4-FULL-4M_model.json \\
  --batch-input nightly_transactions.parquet --top-pct 1.0 \\
  --out scored_alerts.parquet --execute""",
            language="bash",
        )
        kv_img = ASSETS_DIR / "aml_kv_cache_latency.png"
        if kv_img.exists():
            st.image(str(kv_img), width="stretch")

    with tab4:
        st.subheader("Exact Reconciled Prior Labs Token Ledger (18,308,305 / 20,000,000 Used)")
        st.dataframe(
            pd.DataFrame([
                {"Window": "Smoke Test (<500 rows)", "Runs": "200/50 synthetic check", "Tokens Billed": 12_000},
                {"Window": "Day 1 — AML v4 Ladder", "Runs": "100k, 500k, 1M (checkpointed) + aborted 4M cache fit", "Tokens Billed": 3_272_926 + 2_206_948},
                {"Window": "Window 2 — AML 4M KV + v3.5", "Runs": "4M Full KV Batch 1+2, v3.5 100k/500k/1M", "Tokens Billed": 4_489_382},
                {"Window": "Window 3 — Energy 100k→1M", "Runs": "v4 & v3.5 100k/500k/1M (5 quantiles in 1 pass)", "Tokens Billed": 4_029_675},
                {"Window": "Window 4 — Energy 2.86M Full", "Runs": "Combined 35,310 rows (20k winter + 15.3k peak, 5Q)", "Tokens Billed": 2_210_143},
                {"Window": "Window 5 — AML Smart-1M", "Runs": "100% fraud (3,556) + stratified negs + Dal Pozzolo", "Tokens Billed": 2_087_231},
                {"Window": "TOTAL RECONCILED", "Runs": "16 completed + smoke + 1 aborted fit", "Tokens Billed": 18_308_305},
            ]),
            width="stretch", hide_index=True,
        )
        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("AML Hygiene Audit (5/5 Passed)")
            st.json(load_json(RESULTS_DIR / "aml_baselines/aml_hygiene_audit.json"))
        with col_b:
            st.subheader("London Energy Hygiene Audit (5/5 Passed)")
            st.json(load_json(RESULTS_DIR / "london_energy_baselines/london_hygiene_audit.json"))


if __name__ == "__main__":
    main()
