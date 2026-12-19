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
- **Advent of TabPFN-4 (Door 1) Submission — COMPLETE**:
  - Public GitHub repo: `https://github.com/VELVRINN/velvrin` (commit `758f49d`+, HTTP 200, MIT license, 7 plots + clean `public_release/` kernels).
  - Live 3-minute walkthrough video (YouTube): `https://www.youtube.com/watch?v=WKPIh7AZVG4` (`3:02`, 1080p, linked prominently at the top of `README.md`).
- **Narrated Walkthrough Video v11 Rendered & Downloaded (0 TabPFN tokens, Kaggle Cloud CPU)**:
  - `exports/walkthrough_1080p.mp4` (`34.92 MB`, `1920x1080`, `30 fps`, H.264 / AAC `48 kHz`), `exports/render_summary.json`, `exports/walkthrough.srt`.
  - Kokoro-82M (`am_michael`, Python 3.12 venv + `torch==2.6.0+cpu`, build wall time `459.0s`, 14 cues, all 11 slides).
  - Duration: **`182.07s` (`3:02`)**, `tts_speed: 1.03`, `in_target_window_165_195s: true` (inside `2:50–3:10` target on first pass).
  - Cue 7 stats verified exact: `+0.0899 PR-AUC and -0.00059 Log-Loss (p = 0.002), +3.03 pp Case Recall@1% (p = 0.010); Alerts@90% (-35.0/10k) is p = 0.174`.
- **GitHub Repo Prepped & Switching to `VELVRINN/velvrin`**:
  - MIT `LICENSE`, updated `.gitignore` (excludes `archive/`, `exports/`, `exports/*.mp4`, `exports/*.log`, `video_assets_staging/`, secrets), `Author: Nishant bhati` + repo/clone URL `https://github.com/VELVRINN/velvrin` in `README.md`.
  - `make audit-secrets` and literal-secret scan passed (111 clean files; initial commit `864edda` on `main`).
  - Remote `origin` switched from `nishantbhati561-cpu/duckpfn-scale-tabpfn4.git` (403 on cached `VELVRINN` Keychain) to `https://github.com/VELVRINN/velvrin.git` (public, empty, HTTP 200).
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
- None for Door 1 submission (GitHub repo and YouTube walkthrough are both live).

## Decisions
- Public GitHub repo live at `https://github.com/VELVRINN/velvrin` (`git` author `Nishant bhati <VELVRINN@users.noreply.github.com>`); `gh` CLI not installed.
- Do not delete `avioon/tabpfn4-private-token` or flip Kaggle notebooks public until user approves.

## Known bugs
- None.

## Next step
- Optional: migrate Kaggle notebooks from `avioon/tabpfn4-private-token` to Kaggle Secrets, remove the private dataset, and flip `kaggle_kernels/public_release/*` public when ready.
