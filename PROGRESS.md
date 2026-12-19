# PROGRESS.md

## Goal
Build a winning €500 Advent of TabPFN-4 submission executing ALL heavy compute on **Kaggle Cloud** (`kaggle kernels push`) across two hero datasets:
1. **Classification (AML Fraud)**: IBM AML `HI-Small_Trans.csv` (`4,000,000` train rows) — **100% COMPLETE**.
2. **Regression (Energy Grid Demand)**: Smart Meters in London Daily Panel (`2,858,279` train rows) — **100% COMPLETE**.

## Constraints
- **PERMANENT HARD CONSTRAINT (`AGENTS.md`)**: ZERO heavy compute on local Apple M2 (8 GB RAM) laptop.
- Never print, log, or commit `TABPFN_TOKEN` or Kaggle credentials.
- Private Kaggle token dataset (`avioon/tabpfn4-private-token`) stays private and must be removed before publishing any notebook public.
- **DO NOT push anything public yet** — paused for user approval.
- **Final Quota Status**: **`18,308,305 / 20,000,000`** monthly used (**`1,691,695` remaining**; exact 1-token reconciliation). Today (`2026-12-19 UTC`) used **`4,297,374 / 5,000,000`** (`702,626` daily buffer).

## Done
- **Narrated Walkthrough Video Rendered & Downloaded (0 TabPFN tokens, Kaggle Cloud CPU)**:
  - `exports/walkthrough_1080p.mp4` (`49.67 MB`, `1920x1080`, `30 fps`, H.264 / AAC `48 kHz`), `exports/render_summary.json`, `exports/walkthrough.srt`.
  - Kokoro-82M (`am_michael`, Python 3.12 venv + `torch==2.6.0+cpu`, build wall time `1,184.7s`).
  - Honest note: Duration landed at **`260.07s` (`4:20`)** at the `1.32` speed clamp (above the `2:45–3:15` target window because the expanded phonetic script was longer than expected). Ready to tighten script to ~3:00 at natural `1.0×` speed if user wants a shorter cut.
- **Video Assets Built & Uploaded (0 TabPFN tokens)**:
  - `scripts/build_video_assets.py` -> 11 crisp 1920x1080 slides (`3.62 MB` total, visually verified) uploaded to private Kaggle dataset `avioon/tabpfn4-video-assets` (status `ready`).
- **Window 4 (`avioon/tabpfn4-london-energy-window4`) — COMPLETE (`2,210,143` tokens)**:
  - `ENG-V4-FULL-2.85M` (single 35,310-row call: 20k winter + 15.3k 3-coldest-day peak + 5Q): MAE `1.9700`, RMSE `3.3897`, WAPE `17.15%`, Pinball `0.6930`, CRPS `1.3860`, Peak-Day Err `3.06%`, `287.3s` wall (`14.1x` faster than 3-seed+5Q LightGBM!).
- **Window 5 (`avioon/tabpfn4-aml-window5-smart1m`) — COMPLETE (`2,087,231` tokens)**:
  - `AML-V4-S1M-FRAUD` (3,556 positives + 996,444 time-stratified negatives, Dal Pozzolo `ln(beta)=-1.3890`): PR-AUC `0.5466`, ROC `0.9859`, Alerts@90% `482.2/10k`, Case Rec@1% `68.2%`; Log-Loss `0.00502 -> 0.00397`, 15-bin ECE `0.00216 -> 0.00039` (**5.5x** better calibration). Full 4M still wins significantly (`+0.0899` PR-AUC `p=0.002`, `-0.00059` LL `p=0.002`, `+3.03 pp` Case Rec@1% `p=0.010`).
- **Final Zero-Token Analytics, Plots, README, Dashboard & Makefile**:
  - `scripts/aml_stats_and_plots.py` -> `results/aml_paired_bootstrap.json` + 4 PNGs (`assets/aml_*.png`).
  - `scripts/energy_stats_and_plots.py` -> `results/energy_paired_bootstrap.json` + 3 PNGs (`assets/energy_*.png`).
  - Final `README.md`, `app/dashboard.py`, `Makefile`, `requirements.txt`, `duckpfn_nightly.py`.
  - Clean public-release Kaggle runners staged under `kaggle_kernels/public_release/` (8 kernels using `kaggle_secrets.UserSecretsClient().get_secret("TABPFN_TOKEN")`, `is_private: true` until approved).
  - Verified `make reproduce`, `make dry-run`, `make audit-secrets`, headless Streamlit `AppTest` (0 exceptions, 0 deprecation warnings), and live `get_api_usage()`.

## In progress
- Paused for user review of `exports/walkthrough_1080p.mp4` and before pushing anything public (GitHub repo or public Kaggle notebooks).

## Decisions
- `git 2.54.0` installed (not yet initialized, no `user.name`/`user.email`); `gh` CLI not installed.
- Do not initialize/push public repo or delete `avioon/tabpfn4-private-token` until user approves.

## Known bugs
- None.

## Next step
- Await user approval on creating the public GitHub repo (install `gh` or provide remote URL + git author config), replacing/deleting `avioon/tabpfn4-private-token`, flipping `public_release` kernels public, and recording the 90s explainer video.
