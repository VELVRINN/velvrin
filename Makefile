PYTHON := .venv/bin/python

.PHONY: setup reproduce dry-run dashboard audit-secrets

setup:
	uv venv --python 3.12 .venv
	uv pip install --python $(PYTHON) -r requirements.txt

# Regenerate all 1,000-resample paired block-bootstrap stats & all 7 publication figures from saved checkpoints (0 tokens)
reproduce:
	$(PYTHON) scripts/aml_stats_and_plots.py
	$(PYTHON) scripts/energy_stats_and_plots.py

# Zero-token dry-run of the DuckDB -> TabPFN-4 KV-cache nightly production CLI
dry-run:
	$(PYTHON) duckpfn_nightly.py cost-check --train-rows 4000000 --test-rows 10000 --n-cols 14 --mode cache_reuse
	$(PYTHON) duckpfn_nightly.py score-batch \
		--model-in results/aml_window2/AML-V4-FULL-4M_model.json \
		--batch-input results/aml_baselines/aml_test_10k.parquet \
		--drop-cols ts hour_block is_laundering ht_weight \
		--out results/dryrun_unused.parquet

# Launch lightweight Streamlit + Plotly dashboard (reads small JSONL/NPZ/Parquet artifacts only)
dashboard:
	.venv/bin/streamlit run app/dashboard.py

# Verify .gitignore covers all secrets & temporary staging files
audit-secrets:
	@echo "Checking .gitignore patterns for secrets..."
	@grep -E "^\.env|textClipping|kaggle|token|secret|api_key" .gitignore
	@echo "Checking public_release kernels contain zero private token dataset refs..."
	@! grep -rnE "tabpfn4-private-token|tabpfn\.env|load_dotenv" kaggle_kernels/public_release/*/*.py kaggle_kernels/public_release/*/kernel-metadata.json
	@echo "OK: public_release kernels are clean."
