"""Minimal <500-row smoke test to verify TabPFN-4 API access without wasting quota."""

from __future__ import annotations

import os
import time
from pathlib import Path

from dotenv import load_dotenv
from sklearn.datasets import make_classification
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

# Load TABPFN_TOKEN from project .env without ever printing it
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")
if not os.environ.get("TABPFN_TOKEN"):
    raise RuntimeError("TABPFN_TOKEN not found in .env or environment.")

import tabpfn_client
from tabpfn_client import TabPFNClassifier, TabPFNRegressor, estimate_cost, get_api_usage


def main() -> None:
    print(f"tabpfn-client version: {tabpfn_client.__version__}")
    tabpfn_client.init()

    print("\n--- Current API Usage ---")
    print(get_api_usage())

    print("\n--- Available Models ---")
    print("Classifier:", TabPFNClassifier.list_available_models())
    print("Regressor:", TabPFNRegressor.list_available_models())

    # Tiny synthetic dataset: 250 total rows (200 train, 50 test)
    X, y = make_classification(
        n_samples=250,
        n_features=10,
        n_informative=6,
        n_redundant=2,
        random_state=42,
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=50, random_state=42, stratify=y
    )

    est = estimate_cost(X_train, X_test, model_version="v4", n_estimators=4)
    print(f"\nEstimated token cost (200 train / 50 test, v4, n_est=4): {est.estimated_cost} ({est.pricing_version})")

    clf = TabPFNClassifier.create_default_for_version("v4")
    t0 = time.perf_counter()
    clf.fit(X_train, y_train)
    t_fit = time.perf_counter() - t0

    t1 = time.perf_counter()
    proba = clf.predict_proba(X_test)[:, 1]
    t_pred = time.perf_counter() - t1

    preds = (proba >= 0.5).astype(int)
    acc = accuracy_score(y_test, preds)
    auc = roc_auc_score(y_test, proba)

    print("\n--- Smoke Test Results (TabPFN-4) ---")
    print(f"Rows: {len(X_train)} train / {len(X_test)} test | Features: {X_train.shape[1]}")
    print(f"Accuracy: {acc:.4f} | ROC-AUC: {auc:.4f}")
    print(f"Wall time: fit={t_fit:.2f}s, predict_proba={t_pred:.2f}s")
    print(f"Server timings: {clf.get_timings()}")

    print("\n--- Updated API Usage ---")
    print(get_api_usage())


if __name__ == "__main__":
    main()
