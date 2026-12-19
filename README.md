# Scaling TabPFN-4 Beyond the 1M-Row Wall: 4M AML Fraud & 2.86M Energy Grid Study

> **Author**: Nishant bhati · **Repo**: [github.com/VELVRINN/velvrin](https://github.com/VELVRINN/velvrin) · **Advent of TabPFN-4 Submission** · **Tracks**: *Apply It* + *Integrate It* + *Get the Most Out of It*  
> **Two industrial datasets (classification + regression), zero feature encoding, zero hyperparameter tuning, strict temporal splits with embargoes, 1,000-resample paired block-bootstrap 95% CIs, and a switch-on-tomorrow DuckDB → TabPFN-4 KV-cache nightly CLI.**

> **[▶ Watch the 3-Minute Walkthrough Video on YouTube](https://www.youtube.com/watch?v=WKPIh7AZVG4)** — Full 1080p narrated overview of the 4M AML fraud, Smart-1M vs. Full-4M, 2.86M London smart-meter, and 7.17s KV-cache results (`3:02`).

## Executive Summary

- **4M AML Fraud Detection (`+45.7%` vs TabPFN-3.5 max, `3.29×` vs Best 4M GBDT)**: On IBM AML `HI-Small_Trans.csv` (`Sep 9–10` future holdout, 859 laundering cases), zero-tuning **TabPFN-4 (4M)** reaches **`0.6364` Weighted PR-AUC** (`95% CI [0.580, 0.686]`) and **`447.2` Alerts@90% Recall / 10k** — beating **TabPFN-3.5 (1M cap)** (`0.4367`, `842.7`), **Smart-1M Fraud-Retained + Dal Pozzolo** (`0.5466`, `482.2`), and **engineered 4M LightGBM** (`0.1935`, `986.9`) with **`p = 0.002` (1,000/1,000 paired hourly block-bootstrap wins on PR-AUC & Log-Loss)**.
- **2.86M Smart-Meter Energy Grid Forecasting (`14.1×` faster than 3-seed + 5Q LightGBM, `9.2×` faster than TabPFN-3.5 @ 1M)**: On London Smart Meters (`Nov 2013 – Feb 2014` unseen winter, 119 days), **TabPFN-4 (2.86M)** beats every model on every probabilistic and cold-snap metric in a **single forward pass** (`MAE 1.9700 kWh`, `RMSE 3.3897`, `WAPE 17.15%`, `CRPS 1.3860`, `Coldest-Decile APE 2.14%`, `Full-Grid 3-Coldest-Day Peak Err 3.06%`, **`p ≤ 0.024`** vs TabPFN-4 1M, TabPFN-3.5 1M, and LightGBM 2.86M).
- **110× Faster Nightly Scoring via Persisted 4M KV-Cache**: Once persisted via `save_model()` (`894 B` pointer), scoring a fresh 10,000-transaction nightly AML batch against the full **4,000,000-row** context takes **`7.17s` server compute (`9.37s` total API wall time)** vs `788.4s` server predict for TabPFN-3.5 on just 1M rows.

![IBM AML Scaling Curve and Hosted Latency](assets/aml_scaling_curve.png)

![London Energy Scaling Curve and Latency](assets/energy_scaling_curve.png)

---

## 1. Dataset 1 (Classification): IBM AML `HI-Small_Trans.csv` (`4,000,000` Train Rows)

### Hygiene & Split Protocol (5/5 Checks Passed)
- **Source**: Kaggle `ealtman2019/ibm-transactions-for-anti-money-laundering-aml` (`HI-Small_Trans.csv`, `5,078,345` raw rows; `Patterns.txt` never joined).
- **Leakage Fixes**: Truncated `Timestamp <= '2022/09/10 23:59'` (dropped `1,108` spillover rows / `655` Sep 11–18 positives); renamed duplicate `Account` columns to `from_account` and `to_account` (`14` leak-free transaction features).
- **Chronological Split + 6h Embargo**: Train pool `Sep 1–8` (`4,000,000` rows, `3,556` positives, `0.0889%` prevalence), `6.02h` embargo (`174,586` rows dropped), future test pool `Sep 9 06:00 – Sep 10 23:59` (`688,206` rows, `859` positives).
- **Horvitz-Thompson Weighted 10k Holdout**: Retains 100% of future laundering cases (`859`, `w = 1.0`) + uniform sample of `9,141` negatives (`w = 75.1939`), auto-selected by our live `fit_with_cache` 10k-row split probe for 100% model parity.
- **Why 4M Context Matters**: Future-test account coverage jumps from **`35.3% / 23.2%`** (100k) → **`81.3% / 86.9%`** (1M) → **`98.6% / 99.0%`** (4M; `441,145` / `380,581` unique accounts).

### Verified IBM AML Scaling Table (1,000-Resample Hourly Block-Bootstrap 95% CIs)

| Train Rows | Model | Weighted PR-AUC `[95% CI]` | Binary Log-Loss `[95% CI]` | Alerts@90% / 10k `[95% CI]` | Case Rec@1% | FX-USD `$1%` | USD-Only `$1%` | Wall / Compute Time |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 100k | LightGBM Raw Cat (3-seed Stage-2) | `0.0351` | `0.00759` | `1,716.8` | `25.0%` | `6.2%` | `11.2%` | `1.39s` Kaggle CPU |
| 100k | TabPFN-3.5 (`v3.5_default`) | `0.1519` | `0.00649` | `1,379.2` | `40.4%` | `18.0%` | `29.2%` | `36.3s` wall (`27.7s` srv) |
| 100k | **TabPFN-4 (`v4_default`)** | **`0.2803`** `[0.247, 0.326]` | **`0.00585`** | **`1,101.7`** `[877, 1,227]` | `39.7%` | **`41.3%`** | **`51.5%`** | `50.7s` wall (`7.6s` srv pred) |
| 500k | LightGBM Raw Cat (3-seed Stage-2) | `0.1426` | `0.00694` | `1,403.2` | `37.1%` | `8.0%` | `13.3%` | `10.67s` Kaggle CPU |
| 500k | TabPFN-3.5 (`v3.5_default`) | `0.3197` | `0.00547` | `1,005.5` | `58.9%` | `40.0%` | `52.6%` | `271.9s` wall (`255.5s` srv) |
| 500k | **TabPFN-4 (`v4_default`)** | **`0.4716`** `[0.423, 0.523]` | **`0.00471`** | **`907.2`** `[591, 1,138]` | **`63.3%`** | **`61.3%`** | **`52.6%`** | `122.7s` wall (`31.4s` srv pred) |
| 1.0M | LightGBM Raw Cat (3-seed Stage-2) | `0.1605` | `0.00674` | `1,263.4` | `45.3%` | `12.4%` | `1.7%` | `21.04s` Kaggle CPU |
| 1.0M | TabPFN-3.5 *(1M Ceiling)* | `0.4367` `[0.379, 0.505]` | `0.00498` | `842.7` `[606, 1,070]` | `64.1%` | `56.2%` | `52.8%` | `869.9s` wall (`788.4s` srv pred) |
| 1.0M | **TabPFN-4 Most-Recent 1M** | `0.5343` `[0.482, 0.589]` | `0.00421` | `740.0` `[520, 997]` | `64.7%` | **`99.2%`** | **`99.4%`** | `198.4s` wall (`56.3s` srv pred) |
| 1.0M | **TabPFN-4 Smart-1M (Raw)** *(Track 3)* | `0.5466` `[0.462, 0.644]` | `0.00502` | `482.2` `[327, 614]` | `68.2%` | `98.2%` | `95.7%` | `153.6s` wall (`61.3s` srv pred) |
| 1.0M | **TabPFN-4 Smart-1M (Dal Pozzolo Cal.)** | `0.5466` `[0.462, 0.644]` | **`0.00397`** | `482.2` `[327, 614]` | `68.2%` | `98.2%` | `95.7%` | *(ECE `0.00216 → 0.00039`, **5.5×**)* |
| **4.0M** | LightGBM Raw Cat (3-seed Stage-2) | `0.1136` `[0.076, 0.218]` | `0.00660` | `1,232.8` `[1,107, 1,380]` | `42.3%` | `17.1%` | `28.8%` | `110.5s` Kaggle CPU |
| **4.0M** | LightGBM Engineered FreqEnc (3-seed)* | `0.1935` `[0.162, 0.262]` | `0.00611` | `986.9` `[863, 1,173]` | `47.1%` | `52.6%` | `72.3%` | `92.4s` Kaggle CPU |
| **4.0M** | **TabPFN-4 (`v4_default`, Full)** | **`0.6364`** `[0.580, 0.686]` | **`0.00338`** | **`447.2`** `[286, 604]` | **`71.2%`** | **`99.2%`** | **`99.3%`** | **`840.4s` cold wall (`213.3s` pred)** |
| **4.0M** | **TabPFN-4 Warm KV-Cache Batch 2** | *(10k nightly batch)* | — | — | — | — | — | **`9.37s` wall (`7.17s` srv pred, `0s` fit)** |

*\*Honest LightGBM Parity Audit*: At 4M rows, `from_account`/`to_account` expand 3.4× to `441k`/`381k` unique categories; native Fisher categorical splits overfit (`0.1136` PR-AUC even at `min_data_in_leaf=200`). Adding strictly in-fold account frequency encoding lifted 4M LightGBM to `0.1935` PR-AUC — still **3.29× below zero-FE TabPFN-4 (4M)**.

### Paired Hourly Block-Bootstrap Significance (1,000 Resamples)

| Paired Comparison | Δ PR-AUC `[95% CI]` | Δ Log-Loss `[95% CI]` | Δ Alerts@90% / 10k `[95% CI]` | Δ Case Recall @ 1% `[95% CI]` | Two-Sided `p` (PR / LL) |
|---|---:|---:|---:|---:|---:|
| **TabPFN-4 (4M) vs TabPFN-4 (1M)** | **`+0.1022`** `[+0.071, +0.129]` | **`-0.00083`** `[-0.0010, -0.0007]` | **`-292.8`** `[-433.9, -192.1]` | **`+6.52 pp`** `[+4.23, +9.79]` | **`p = 0.002` (100%)** |
| **TabPFN-4 (4M) vs Smart-1M (Cal.)** | **`+0.0899`** `[+0.017, +0.170]` | **`-0.00059`** `[-0.0011, -0.0003]` | `-35.0` `[-75.8, +20.6]` | **`+3.03 pp`** `[+1.24, +5.44]` | **`p = 0.002` (100%)** |
| **TabPFN-4 (4M) vs TabPFN-3.5 (1M cap)** | **`+0.1997`** `[+0.158, +0.238]` | **`-0.00160`** `[-0.0020, -0.0013]` | **`-395.5`** `[-555.7, -259.6]` | **`+7.10 pp`** `[+4.42, +10.25]` | **`p = 0.002` (100%)** |
| **TabPFN-4 (4M) vs LightGBM Eng. (4M)** | **`+0.4429`** `[+0.384, +0.482]` | **`-0.00273`** `[-0.0034, -0.0023]` | **`-539.7`** `[-726.9, -422.8]` | **`+24.10 pp`** `[+19.55, +29.75]` | **`p = 0.002` (100%)** |
| **Smart-1M (Cal.) vs Most-Recent 1M** | `+0.0123` `[-0.077, +0.097]` | `-0.00024` `[-0.0005, +0.0002]` | **`-257.9`** `[-423.9, -149.9]` | **`+3.49 pp`** `[+0.85, +6.62]` | `p = 0.725` / `0.276` *(Alerts `p=0.002`)* |

- **Value-vs-Case Diagnostic**: Raw `Amount Paid` mixes 15 currencies (two non-USD whales—`212.8M Shekel` & `195.6M Yuan`—accounted for `54.3%` of raw volume). On FX-USD, TabPFN-4 already captures nearly all high-value transfers at 1M (`99.2%`, mean caught `$651k` vs missed `$9.4k`), while scaling **1M → 4M** catches **+56 additional small/medium laundering cases** (`556 → 612` of 859; Case Recall @ 1%: `64.7% → 71.2%`, `p = 0.002`).
- **Track 3 Takeaway**: Smart positive-retention sampling (`3,556` positives + `996,444` time-stratified negatives, Dal Pozzolo `ln(β) = -1.3890`) improves Log-Loss by `-20.9%` (`0.00502 → 0.00397`) and cuts 15-bin weighted ECE **`5.5×`** (`0.00216 → 0.00039`), slashing Alerts@90% by `-257.9/10k` vs Most-Recent 1M — yet **still loses significantly to Full 4M on PR-AUC (`p = 0.002`), Log-Loss (`p = 0.002`), and Case Recall @ 1% (`p = 0.010`)**.

![Operational AML Impact](assets/aml_alerts_operational.png)

![Track 3 Smart-1M vs Full 4M](assets/aml_smart1m_vs_full4m.png)

![Cold vs Warm KV-Cache Nightly Batch Latency](assets/aml_kv_cache_latency.png)

---

## 2. Dataset 2 (Regression): Smart Meters in London Daily Panel (`2,858,279` Train Rows)

### Hygiene & Split Protocol (5/5 Checks Passed)
- **Source**: Kaggle `jeanmidev/smart-meters-in-london` (`daily_dataset.csv`, `informations_households.csv`, `weather_daily_darksky.csv`, `uk_bank_holidays.csv`; 10 GB half-hourly files never loaded).
- **Leakage Fixes**: Filtered `41,081` partial meter-days (`energy_count < 48`) **before** hard-dropping all 6 same-day leakage stats (`energy_mean`, `energy_median`, `energy_max`, `energy_min`, `energy_std`, `energy_count`) and weather timestamp strings; kept `stdorToU`, `Acorn`, `Acorn_grouped`, and strictly causal `>= 1`-day household lags (`ROWS BETWEEN k PRECEDING AND 1 PRECEDING`).
- **Chronological Split + 48h Embargo**: Train `Nov 2011 – Oct 29, 2013` (`2,858,279` rows, 2 full prior winters), 48h embargo `Oct 30–31` (`10,270` rows), unseen winter holdout `Nov 1, 2013 – Feb 28, 2014` (`20,000` date-stratified rows across all `119` days + separate `15,310`-row full-grid 3-coldest-day peak slice selected strictly via `temperatureMin`: `2013-11-19`, `2013-11-20`, `2014-01-12`).
- **5-Quantile Single-Pass Parity**: Both TabPFN-4 and TabPFN-3.5 return `mean`, `median`, `mode`, and exact LightGBM-parity quantiles `[0.1, 0.25, 0.5, 0.75, 0.9]` in **one** API call (`output_type="main"`). Combining winter `20k` + peak `15.3k` into one single `fit_preprocessors` call (`35,310` rows) also avoided `fit_with_cache`'s 10k regression split and saved **`~1.84M` tokens**!

### Verified London Energy Scaling Table (1,000-Resample Day-Clustered Bootstrap 95% CIs)

| Train Rows | Model | MAE (kWh) `[95% CI]` | RMSE (kWh) | WAPE (%) | Mean Pinball (5Q) | CRPS (approx) | Wall / CPU Time (incl. 5Q) |
|---:|---|---:|---:|---:|---:|---:|---|
| 100k | LightGBM 3-seed Stage-2 + 5Q | `2.4282` `[2.370, 2.489]` | `4.2020` | `21.13%` | `0.8026` | `1.6052` | `49.4s` s42 (`76.2s` 3-seed CPU) |
| 100k | TabPFN-3.5 (`v3.5_default`) | `2.1797` `[2.124, 2.238]` | `3.7042` | `18.97%` | `0.7461` | `1.4922` | `26.7s` wall (`15.86s` srv pred) |
| 100k | **TabPFN-4 (`v4_default`)** | `2.1825` `[2.126, 2.241]` | **`3.6225`** | `18.99%` | **`0.7399`** | **`1.4798`** | **`16.2s` wall (`7.06s` srv pred)** |
| 500k | LightGBM 3-seed Stage-2 + 5Q | `2.1431` `[2.082, 2.207]` | `3.8628` | `18.65%` | `0.7585` | `1.5170` | `873.8s` s42 (`1,205s` 3-seed CPU) |
| 500k | TabPFN-3.5 (`v3.5_default`) | `2.1161` `[2.063, 2.172]` | `3.6213` | `18.42%` | `0.7274` | `1.4549` | `253.5s` wall (`223.0s` srv pred) |
| 500k | **TabPFN-4 (`v4_default`)** | **`2.0426`** `[1.985, 2.106]` | **`3.4559`** | **`17.78%`** | **`0.7103`** | **`1.4205`** | **`44.1s` wall (`25.64s` srv pred)** |
| 1.0M | LightGBM 3-seed Stage-2 + 5Q | `2.1048` `[2.042, 2.170]` | `3.8302` | `18.32%` | `0.7609` | `1.5218` | `1,032s` s42 (`1,400s` 3-seed CPU) |
| 1.0M | TabPFN-3.5 *(1M Ceiling)* | `2.0097` `[1.950, 2.072]` | `3.4606` | `17.49%` | `0.7142` | `1.4283` | `852.2s` wall (`809.9s` srv pred) |
| 1.0M | **TabPFN-4 (`v4_default`)** | `1.9907` `[1.931, 2.054]` | `3.4247` | `17.33%` | `0.7029` | `1.4058` | **`92.7s` wall (`56.82s` srv pred)** |
| 2.86M | LightGBM 3-seed Stage-2 + 5Q | `2.0302` `[1.972, 2.091]` | `3.5998` | `17.67%` | `0.7148` | `1.4295` | `2,987s` s42 (`4,046s` 3-seed CPU) |
| **2.86M** | **TabPFN-4 (`v4_default`, Full)** | **`1.9700`** `[1.913, 2.028]` | **`3.3897`** | **`17.15%`** | **`0.6930`** | **`1.3860`** | **`287.3s` wall* (`196.0s` srv pred)** |

*\*2.86M TabPFN-4 wall time covers **all 35,310 combined winter + peak rows + 5 exact quantiles** — still **14.1× faster** than 3-seed+5Q LightGBM (`4,046s` Kaggle CPU) and **3.0× faster** than TabPFN-3.5 on just 1M rows (`852.2s`).*

### Paired Day-Clustered Bootstrap Significance (1,000 Whole-Day Resamples)

| Paired Comparison | Δ MAE `[95% CI]` | Δ RMSE `[95% CI]` | Δ WAPE `[95% CI]` | Δ CRPS `[95% CI]` | Two-Sided `p` (MAE / CRPS) |
|---|---:|---:|---:|---:|---:|
| **TabPFN-4 (2.86M) vs TabPFN-4 (1M)** | **`-0.0208`** `[-0.030, -0.012]` | **`-0.0350`** `[-0.064, -0.006]` | **`-0.18 pp`** `[-0.26, -0.10]` | **`-0.0198`** `[-0.027, -0.014]` | **`p = 0.002` (100%)** |
| **TabPFN-4 (2.86M) vs TabPFN-3.5 (1M cap)** | **`-0.0397`** `[-0.053, -0.028]` | **`-0.0709`** `[-0.112, -0.029]` | **`-0.35 pp`** `[-0.46, -0.24]` | **`-0.0423`** `[-0.052, -0.034]` | **`p = 0.002` (100%)** |
| **TabPFN-4 (2.86M) vs LightGBM (2.86M)** | **`-0.0602`** `[-0.079, -0.044]` | **`-0.2101`** `[-0.365, -0.090]` | **`-0.52 pp`** `[-0.69, -0.38]` | **`-0.0435`** `[-0.062, -0.029]` | **`p = 0.002` (100%)** |
| **TabPFN-4 (1M) vs TabPFN-3.5 (1M cap)** | **`-0.0190`** `[-0.032, -0.008]` | **`-0.0358`** `[-0.065, -0.007]` | **`-0.17 pp`** `[-0.27, -0.07]` | **`-0.0225`** `[-0.030, -0.016]` | **`p = 0.004` / `0.002`** |

### Apples-to-Apples Cold-Snap & Full-Grid Peak-Day Audit

| Model | All 119 Winter Days APE (20k) | Sub-5°C Days (66/119) APE (Bias) | Coldest Decile `≤ 2.03°C` (12d) APE (Bias) | Full-Grid 3-Coldest-Day Peak APE (15,310 rows) |
|---|---:|---:|---:|---:|
| LightGBM 100k* | `8.96%` | `9.01%` (`+8.45%`) | `6.61%` (`+6.56%`) | `3.31%` *(lucky +bias cancel)* |
| LightGBM 1M | `3.57%` | `3.61%` (`-2.26%`) | `4.49%` (`-3.40%`) | `5.49%` (`-5.63%` bias) |
| TabPFN-3.5 1M cap | `3.06%` | `3.18%` (`-1.82%`) | `3.43%` (`-3.15%`) | — |
| TabPFN-4 1M | `2.77%` | `2.95%` (`-1.11%`) | `3.08%` (`-1.67%`) | — |
| LightGBM 2.86M | `2.59%` | `2.57%` (`-0.52%`) | `2.72%` (`-0.99%`) | `3.29%` (`-2.17%` bias) |
| **TabPFN-4 2.86M Full** | **`2.56%`** | **`2.49%` (`-0.70%`)** | **`2.14%` (`-0.68%`)** | **`3.06%`** (`0.95%` / `5.10%` / `3.12%`) |

![London Energy 5-Quantile CRPS and Speedup](assets/energy_crps_speedup.png)

![London Energy Cold-Snap and Peak-Day Error](assets/energy_cold_snap_peak.png)

---

## 3. Reconciled Prior Labs Token Ledger & Hardware Transparency

- **Compute Hardware**: All heavy DuckDB ETL, LightGBM baselines, and TabPFN API orchestrations ran on **Kaggle Cloud CPU** (`Linux 6.18.55+`, 4 vCPUs, `31.3 GB` RAM, `duckdb 1.3.2`, `tabpfn-client 0.11.6`, `TABPFN_CLIENT_DEDUP_DATASETS=false` for cold-upload honesty). Local laptop (`Apple M2, 8 GB RAM`) performed strictly lightweight plotting, bootstrap CIs, and CLI dry-runs on `<1 MB` checkpoints.
- **Exact Token Accounting** (matches live `get_api_usage()` to the single credit):

| Window | Runs Executed | Billed Tokens |
|---|---|---:|
| Smoke Test | 200 train / 50 test synthetic verification | `12,000` |
| AML Day 1 | `v4` `100k`, `500k`, `1M` (checkpointed) + aborted `4M` cache fit* | `5,479,874` |
| AML Window 2 | `v4` `4M` Full KV-cache (Batch 1 + Batch 2) + `v3.5` `100k/500k/1M` | `4,489,382` |
| Energy Window 3 | `v4` & `v3.5` `100k/500k/1M` (5 quantiles in 1 pass each) | `4,029,675` |
| Energy Window 4 | `v4` `2.86M` Full combined `35,310` rows (20k winter + 15.3k peak, 5Q) | `2,210,143` |
| AML Window 5 | `v4` Smart-1M (`100%` fraud + time-stratified negs + Dal Pozzolo) | `2,087,231` |
| **Total Used** | **16 completed runs + smoke test + 1 aborted fit** | **`18,308,305 / 20,000,000`** |

*\*Transparency note*: Day 1 discovered that Prior Labs' hosted API bills `fit(fit_with_cache)` cache builds at `~1.0×` standard prediction cost (`2,206,948` on 4M), which triggered the 5M daily cap before Batch 1 predicted. Every subsequent window used `fit_preprocessors` for single-shot runs, `save_model()` immediately after `fit()`, and a cache-aware `1.15×` circuit-breaker — resulting in zero errors across Windows 2–5.

---

## 4. Track 2 Integration & One-Command Reproduction

```bash
git clone https://github.com/VELVRINN/velvrin.git && cd velvrin

# Regenerate ALL 1,000-resample paired block-bootstrap CIs & all 7 publication figures (0 API tokens)
make reproduce

# Zero-token dry-run of the DuckDB -> TabPFN-4 KV-cache nightly production CLI
make dry-run

# Launch interactive Streamlit + Plotly dashboard (reads small JSON/JSONL/PNG checkpoints only)
make dashboard

# Verify .gitignore secret patterns & confirm public_release kernels contain zero private token refs
make audit-secrets
```

**Public-Release Kaggle Kernels**: Clean copies of all 8 Kaggle Cloud runners with the temporary private dataset replaced by `kaggle_secrets.UserSecretsClient().get_secret("TABPFN_TOKEN")` live in [`kaggle_kernels/public_release/`](kaggle_kernels/public_release/README.md).

**Nightly CLI (`duckpfn_nightly.py`)**:
```bash
python duckpfn_nightly.py fit-cache --train-input train.parquet --target-col is_laundering --model-out model_ptr.json --execute
python duckpfn_nightly.py score-batch --model-in model_ptr.json --batch-input nightly.parquet --top-pct 1.0 --out alerts.parquet --execute
```

---

## 5. 90-Second Explainer Video Walkthrough Script

1. **0:00–0:15 — Hook**: *"TabPFN-4 expands single-context learning from 1M to 10M rows. We tested it across two massive real-world problems—4M anti-money-laundering transactions and 2.86M London smart-meter readings—against TabPFN-3.5 and tuned 3-seed LightGBM."*
2. **0:15–0:40 — AML Fraud (4M)**: Show `aml_scaling_curve.png` and `aml_alerts_operational.png`. Highlight the red **TabPFN-3.5 1M ceiling** (`0.4367` PR-AUC, `842.7` alerts/10k) vs **TabPFN-4 (4M)** (`0.6364` PR-AUC, `447.2` alerts/10k — **3.29×** engineered 4M LightGBM, `p = 0.002`). Mention Smart-1M + Dal Pozzolo (`aml_smart1m_vs_full4m.png`): even optimal positive-retention sampling with `5.5×` better calibration still loses to seeing all 4M rows (`+0.090` PR-AUC).
3. **0:40–1:00 — London Energy (2.86M)**: Show `energy_scaling_curve.png` and `energy_cold_snap_peak.png`. Point out **TabPFN-4 (2.86M)** beats LightGBM (2.86M) and TabPFN-3.5 (1M) on **every metric** (MAE `1.9700`, CRPS `1.3860`, coldest-decile APE `2.14%`) in **one forward pass** — **14.1× faster** than 3-seed+5Q LightGBM!
4. **1:00–1:20 — Nightly KV-Cache Production**: Show `aml_kv_cache_latency.png` and `duckpfn_nightly.py`: `7.17s` server predict (`9.37s` wall) scoring 10k fresh transactions against the full 4M-row context — **110× faster** than TabPFN-3.5 at 1M!
5. **1:20–1:30 — Close**: Show `make reproduce` and `make dashboard` — zero leakage, 1,000-resample paired block-bootstrap CIs, exact token ledger (`18,308,305 / 20,000,000`), and ready to switch on tomorrow.
