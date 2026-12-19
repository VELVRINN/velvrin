# AGENTS.md — Permanent Project Rules

## HARD CONSTRAINT: ZERO HEAVY COMPUTE ON LOCAL LAPTOP (Apple M2, 8 GB RAM)
- **NEVER** download multi-hundred-MB datasets locally on this laptop.
- **NEVER** run multi-million-row DuckDB ETL locally on this laptop.
- **NEVER** train multi-million-row LightGBM, XGBoost, or other heavy ML models locally on this laptop.
- **ALL** heavy data preparation, DuckDB processing, LightGBM baselines, and TabPFN-3.5 / TabPFN-4 scaling jobs MUST run on **Kaggle Cloud** via `kaggle kernels push`.
- Local execution is strictly limited to lightweight operations: CLI auth checks, zero-data/zero-token `estimate_cost()` audits, small metadata checks, editing scripts, plotting small aggregated CSV/JSON results downloaded from Kaggle, and documentation.

## SECRETS & SECURITY
- **NEVER** print, log, echo, or commit `TABPFN_TOKEN`, `~/.kaggle/kaggle.json`, or any API key.
- Keep `.env`, `*.textClipping`, and local secret staging directories in `.gitignore`.
- Any Kaggle dataset carrying `TABPFN_TOKEN` for automated `kaggle kernels push` runs MUST be created strictly **PRIVATE** (`"is_private": true`) and removed/replaced with Kaggle Secrets before making any notebook public.
