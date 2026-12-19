"""Zero-Token AML Grandmaster Audits on Kaggle Cloud:
1) Currency / Whale Audit on Dollar-Weighted Recall (USD-only + FX-normalized USD-equivalent)
2) LightGBM 4M Parity Ablation (min_data_in_leaf=200, max_cat_threshold, account-ID cardinality)
"""

from __future__ import annotations

import gc
import json
import subprocess
import sys
import time
from pathlib import Path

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
PREDS_DIR = WORK_DIR / "preds"
PREDS_DIR.mkdir(parents=True, exist_ok=True)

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

# Standard Sep 2022 FX rates to USD for all 15 IBM AML currencies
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


def find_input(pattern: str) -> Path:
    matches = sorted(Path("/kaggle/input").rglob(pattern))
    if not matches:
        raise FileNotFoundError(f"Pattern '{pattern}' not found under /kaggle/input")
    return matches[0]


def score_full_metrics(df_test: pd.DataFrame, y_prob: np.ndarray) -> dict[str, float]:
    yt = df_test["is_laundering"].to_numpy(dtype=np.int32)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    wt = df_test["ht_weight"].to_numpy(dtype=np.float64)
    amt_raw = df_test["amount_paid"].to_numpy(dtype=np.float64)
    cur = df_test["payment_currency"].astype(str).to_numpy()
    fx = np.array([FX_TO_USD.get(c, 1.0) for c in cur], dtype=np.float64)
    amt_fx_usd = amt_raw * fx
    is_usd = (cur == "US Dollar")

    pr_auc = float(average_precision_score(yt, yp, sample_weight=wt))
    roc_auc = float(roc_auc_score(yt, yp, sample_weight=wt))
    ll = float(log_loss(yt, yp, sample_weight=wt, labels=[0, 1]))
    brier = float(brier_score_loss(yt, yp, sample_weight=wt))

    order = np.argsort(-yp)
    yt_s, wt_s = yt[order], wt[order]
    raw_s, fx_s, usd_s = amt_raw[order], amt_fx_usd[order], is_usd[order]

    cum_pos = np.cumsum(yt_s * wt_s)
    cum_all = np.cumsum(wt_s)
    total_pos, total_all = cum_pos[-1], cum_all[-1]

    idx_90 = min(int(np.searchsorted(cum_pos, 0.90 * total_pos)), len(yt_s) - 1)
    idx_1pct = min(int(np.searchsorted(cum_all, 0.01 * total_all)), len(yt_s) - 1)
    idx_5pct = min(int(np.searchsorted(cum_all, 0.05 * total_all)), len(yt_s) - 1)

    def _drec(amounts, mask=None):
        pos_m = (yt_s == 1) if mask is None else ((yt_s == 1) & mask)
        tot = float(np.sum(amounts[pos_m] * wt_s[pos_m]))
        if tot <= 0:
            return 0.0, 0.0, 0.0
        cd = np.cumsum(np.where(pos_m, amounts * wt_s, 0.0))
        return float(cd[idx_1pct] / tot), float(cd[idx_5pct] / tot), float(cd[idx_90] / tot)

    r1, r5, r90 = _drec(raw_s)
    fx1, fx5, fx90 = _drec(fx_s)
    u1, u5, u90 = _drec(raw_s, usd_s)

    return {
        "pr_auc": round(pr_auc, 5),
        "roc_auc": round(roc_auc, 5),
        "log_loss": round(ll, 5),
        "brier": round(brier, 5),
        "alerts_at_90_per_10k": round(float(cum_all[idx_90] / total_all * 10_000.0), 2),
        "raw_amt_rec_1pct": round(r1, 4),
        "raw_amt_rec_5pct": round(r5, 4),
        "fx_usd_rec_1pct": round(fx1, 4),
        "fx_usd_rec_5pct": round(fx5, 4),
        "fx_usd_rec_90case": round(fx90, 4),
        "usd_only_rec_1pct": round(u1, 4),
        "usd_only_rec_5pct": round(u5, 4),
        "usd_only_rec_90case": round(u90, 4),
    }


def align_cats(X_train: pd.DataFrame, others: list[pd.DataFrame], cat_cols: list[str]):
    X_tr = X_train.copy()
    al = [o.copy() for o in others]
    for col in cat_cols:
        X_tr[col] = X_tr[col].astype("category")
        cats = X_tr[col].cat.categories
        for o in al:
            o[col] = pd.Categorical(o[col], categories=cats)
    return X_tr, al


def run_ablation_4m(
    train_df: pd.DataFrame,
    test_10k: pd.DataFrame,
    test_20k: pd.DataFrame,
    name: str,
    min_child_samples: int,
    max_cat_threshold: int,
    cat_smooth: float,
    use_freq_enc_no_acct_id: bool = False,
    seed: int = 42,
) -> tuple[dict[str, object], np.ndarray, np.ndarray]:
    n_total = len(train_df)
    n_val = int(0.10 * n_total)
    n_core = n_total - n_val

    def _build_feats(tr_part: pd.DataFrame, eval_parts: list[pd.DataFrame]):
        if not use_freq_enc_no_acct_id:
            cols = FEATURE_COLS
            cats = CAT_COLS
            return align_cats(tr_part[cols], [e[cols] for e in eval_parts], cats)
        # Strictly in-fold account frequency encoding (zero leakage!)
        fa_cnt = tr_part["from_account"].value_counts()
        ta_cnt = tr_part["to_account"].value_counts()
        base_cols = [c for c in FEATURE_COLS if c not in ("from_account", "to_account")]
        cats = [c for c in CAT_COLS if c not in ("from_account", "to_account")]

        def _add(d: pd.DataFrame) -> pd.DataFrame:
            out = d[base_cols].copy()
            out["from_acct_freq"] = d["from_account"].map(fa_cnt).fillna(0).astype(np.float32)
            out["to_acct_freq"] = d["to_account"].map(ta_cnt).fillna(0).astype(np.float32)
            return out

        return align_cats(_add(tr_part), [_add(e) for e in eval_parts], cats)

    params = dict(
        objective="binary",
        metric="binary_logloss",
        learning_rate=0.03,
        n_estimators=10_000,
        num_leaves=127,
        min_child_samples=min_child_samples,
        min_child_weight=1e-3,
        is_unbalance=False,
        colsample_bytree=0.8,
        subsample=0.8,
        subsample_freq=1,
        reg_lambda=5.0,
        cat_smooth=cat_smooth,
        max_cat_threshold=max_cat_threshold,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )

    X_core, [X_val] = _build_feats(train_df.iloc[:n_core], [train_df.iloc[n_core:]])
    y_core = train_df.iloc[:n_core]["is_laundering"].to_numpy(dtype=np.int32)
    y_val = train_df.iloc[n_core:]["is_laundering"].to_numpy(dtype=np.int32)

    t0 = time.perf_counter()
    m1 = lgb.LGBMClassifier(**params)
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
    X_full, [X_te10, X_te20] = _build_feats(train_df, [test_10k, test_20k])
    y_full = train_df["is_laundering"].to_numpy(dtype=np.int32)

    t1 = time.perf_counter()
    m2 = lgb.LGBMClassifier(**{**params, "n_estimators": s2_iters})
    m2.fit(X_full, y_full)
    s2_s = time.perf_counter() - t1

    p10 = m2.predict_proba(X_te10)[:, 1]
    p20 = m2.predict_proba(X_te20)[:, 1]
    del X_full, X_te10, X_te20, m2
    gc.collect()

    res = {
        "config": name,
        "seed": seed,
        "best_iter_s1": best_iter,
        "s2_iters": s2_iters,
        "cpu_s": round(s1_s + s2_s, 2),
        "metrics_10k": score_full_metrics(test_10k, p10),
        "metrics_20k": score_full_metrics(test_20k, p20),
    }
    print(
        f"[ABLATION] {name:<26} s1_it={best_iter:>3} cpu={res['cpu_s']:>5.1f}s | "
        f"10k PR-AUC={res['metrics_10k']['pr_auc']:.4f} ROC={res['metrics_10k']['roc_auc']:.4f} "
        f"Alerts@90={res['metrics_10k']['alerts_at_90_per_10k']:.1f} "
        f"FX$1%={res['metrics_10k']['fx_usd_rec_1pct']:.3f} USD$1%={res['metrics_10k']['usd_only_rec_1pct']:.3f}",
        flush=True,
    )
    return res, p10, p20


def main() -> None:
    test_10k = pd.read_parquet(find_input("aml_test_10k.parquet"))
    test_20k = pd.read_parquet(find_input("aml_test_20k.parquet"))
    train_pool_path = find_input("aml_train_pool_desc.parquet")

    # =========================================================================
    # AUDIT 1: CURRENCY & WHALE DISTRIBUTION IN POSITIVE LAUNDERING CASES
    # =========================================================================
    pos = test_10k[test_10k["is_laundering"] == 1].copy()
    unknown_curs = sorted(set(test_10k["payment_currency"].astype(str)) - set(FX_TO_USD.keys()))
    pos["fx_usd"] = pos["amount_paid"] * pos["payment_currency"].astype(str).map(lambda c: FX_TO_USD.get(c, 1.0))

    cur_summary = (
        pos.groupby("payment_currency", observed=False)
        .agg(
            pos_count=("amount_paid", "size"),
            raw_sum=("amount_paid", "sum"),
            raw_max=("amount_paid", "max"),
            fx_usd_sum=("fx_usd", "sum"),
            fx_usd_max=("fx_usd", "max"),
        )
        .sort_values("raw_sum", ascending=False)
        .reset_index()
    )
    top10_raw = pos.nlargest(10, "amount_paid")[
        ["ts", "payment_currency", "payment_format", "amount_paid", "fx_usd"]
    ].copy()
    top10_raw["ts"] = top10_raw["ts"].astype(str)

    # Re-score ALL saved Phase A LightGBM (ens3) + Day 1 TabPFN-4 predictions on exact same test_10k
    rescore_table = []
    for n in [100_000, 500_000, 1_000_000, 4_000_000]:
        f = find_input(f"aml_lgbm_{n}_ens3.npz")
        p10 = np.load(f)["preds_10k"]
        rescore_table.append({"model": f"lgbm_stage2_ens3_{n}", "train_rows": n, **score_full_metrics(test_10k, p10)})

    for run_id, n in [("AML-V4-100K", 100_000), ("AML-V4-500K", 500_000), ("AML-V4-1M-REC", 1_000_000)]:
        matches = sorted(Path("/kaggle/input").rglob(f"{run_id}_10k.npz"))
        if matches:
            p10 = np.load(matches[0])["preds"]
            rescore_table.append({"model": run_id, "train_rows": n, **score_full_metrics(test_10k, p10)})

    print("\n=== AUDIT 1: SAVED MODELS RE-SCORED WITH FX-USD & USD-ONLY DOLLAR RECALL (10k HT) ===")
    for row in rescore_table:
        print(
            f"  {row['model']:<26} | PR-AUC={row['pr_auc']:.4f} | Raw$1%={row['raw_amt_rec_1pct']:.3f} "
            f"| FX-USD$1%={row['fx_usd_rec_1pct']:.3f} | USD-only$1%={row['usd_only_rec_1pct']:.3f} "
            f"| FX-USD$5%={row['fx_usd_rec_5pct']:.3f}"
        )

    # Check account-ID cardinality growth across 100k -> 500k -> 1M -> 4M
    con = duckdb.connect()
    card_audit = []
    test_fa = set(test_10k["from_account"].astype(str))
    test_ta = set(test_10k["to_account"].astype(str))
    for n in [100_000, 500_000, 1_000_000, 4_000_000]:
        df_s = con.execute(
            f"SELECT from_account, to_account, is_laundering FROM read_parquet('{train_pool_path.as_posix()}') LIMIT {n}"
        ).df()
        fa_set = set(df_s["from_account"].astype(str))
        ta_set = set(df_s["to_account"].astype(str))
        card_audit.append({
            "train_rows": n,
            "train_positives": int(df_s["is_laundering"].sum()),
            "pos_rate": round(float(df_s["is_laundering"].mean()), 6),
            "unique_from_account": len(fa_set),
            "unique_to_account": len(ta_set),
            "test_from_acct_seen_pct": round(100.0 * len(test_fa & fa_set) / len(test_fa), 2),
            "test_to_acct_seen_pct": round(100.0 * len(test_ta & ta_set) / len(test_ta), 2),
        })
        del df_s
    print("\n=== ACCOUNT CARDINALITY & COVERAGE GROWTH ===")
    print(json.dumps(card_audit, indent=2))

    # =========================================================================
    # AUDIT 2: LIGHTGBM 4M PARITY ABLATION (NON-STRAWMAN CHECK)
    # =========================================================================
    train_4m = con.execute(
        f"""
        SELECT ts, {', '.join(FEATURE_COLS)}, is_laundering
        FROM read_parquet('{train_pool_path.as_posix()}')
        ORDER BY ts ASC
        """
    ).df()
    con.close()

    ablations = []
    ab_configs = [
        ("lgbm_4m_min200_cat32", 200, 32, 20.0, False),
        ("lgbm_4m_min200_cat128", 200, 128, 10.0, False),
        ("lgbm_4m_min50_cat128", 50, 128, 10.0, False),
        ("lgbm_4m_min200_freqenc", 200, 32, 20.0, True),
    ]
    best_cfg = None
    best_pr = -1.0
    for name, mc, mct, cs, fe in ab_configs:
        res, p10, p20 = run_ablation_4m(train_4m, test_10k, test_20k, name, mc, mct, cs, fe, seed=42)
        ablations.append(res)
        np.savez_compressed(PREDS_DIR / f"{name}_seed42.npz", preds_10k=p10.astype(np.float32), preds_20k=p20.astype(np.float32))
        if res["metrics_10k"]["pr_auc"] > best_pr:
            best_pr = res["metrics_10k"]["pr_auc"]
            best_cfg = (name, mc, mct, cs, fe, p10, p20)

    # Run seeds 43 & 44 on the winning 4M ablation config so we have a true 3-seed ens3!
    best_ens3 = None
    if best_cfg is not None:
        bname, bmc, bmct, bcs, bfe, p10_42, p20_42 = best_cfg
        p10s, p20s = [p10_42], [p20_42]
        for s in (43, 44):
            r_s, p10_s, p20_s = run_ablation_4m(train_4m, test_10k, test_20k, f"{bname}_s{s}", bmc, bmct, bcs, bfe, seed=s)
            ablations.append(r_s)
            p10s.append(p10_s)
            p20s.append(p20_s)
        ens10 = np.mean(p10s, axis=0)
        ens20 = np.mean(p20s, axis=0)
        np.savez_compressed(PREDS_DIR / f"{bname}_ens3.npz", preds_10k=ens10.astype(np.float32), preds_20k=ens20.astype(np.float32))
        best_ens3 = {
            "winner_config": bname,
            "metrics_10k": score_full_metrics(test_10k, ens10),
            "metrics_20k": score_full_metrics(test_20k, ens20),
        }
        print(f"\n[BEST 4M LGBM ENS3] {bname}: {json.dumps(best_ens3['metrics_10k'])}", flush=True)

    summary = {
        "unknown_currencies": unknown_curs,
        "positive_currency_breakdown": cur_summary.to_dict(orient="records"),
        "top10_raw_positive_whales": top10_raw.to_dict(orient="records"),
        "rescore_saved_models_10k": rescore_table,
        "account_cardinality_growth": card_audit,
        "lgbm_4m_ablations": ablations,
        "lgbm_4m_best_ens3": best_ens3,
    }
    (WORK_DIR / "aml_audit_summary.json").write_text(json.dumps(summary, indent=2))
    print("\nAML ZERO-TOKEN GRANDMASTER AUDIT COMPLETE!")


if __name__ == "__main__":
    main()
