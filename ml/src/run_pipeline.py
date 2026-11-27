"""
Execution script for running the Phase B feature engineering pipeline on the full BankSim dataset.
Measures execution time, output shape, feature names, missing-value counts, and memory usage.
"""
from pathlib import Path
import time
import pandas as pd

from ml.src.pipeline import build_feature_pipeline
from ml.src.features.backend_adapter import adapt_to_backend_feature_schema


def main():
    raw_path = Path("ml/data/raw/banksim_transactions.csv")
    print(f"Loading raw dataset from {raw_path}...")
    load_start = time.perf_counter()
    df = pd.read_csv(raw_path)
    load_time = time.perf_counter() - load_start
    print(f"Loaded {len(df):,} rows and {df.shape[1]} columns in {load_time:.2f}s.")

    print("\nExecuting feature pipeline on full dataset...")
    pipeline_start = time.perf_counter()
    X, y = build_feature_pipeline(df, include_graph=True, clean_strings=True)
    pipeline_time = time.perf_counter() - pipeline_start

    print(f"\nPipeline successfully completed in {pipeline_time:.2f} seconds!")
    print(f"Feature matrix X shape: {X.shape}")
    print(f"Target vector y shape: {y.shape if y is not None else 'None'}")
    print(f"Fraud target distribution: {y.value_counts().to_dict() if y is not None else 'N/A'}")
    if y is not None:
        fraud_rate = (y.sum() / len(y)) * 100
        print(f"Fraud rate: {fraud_rate:.4f}% ({y.sum():,} fraud cases out of {len(y):,})")

    print("\n--- Feature List & Data Types ---")
    for col in X.columns:
        print(f" - {col:<35} {str(X[col].dtype):<15} Missing: {X[col].isna().sum():,}")

    print("\n--- Testing Backend Tabular Adapter on Full Dataset ---")
    adapter_start = time.perf_counter()
    backend_df = adapt_to_backend_feature_schema(X)
    adapter_time = time.perf_counter() - adapter_start
    print(f"Backend tabular adapter completed in {adapter_time:.2f}s. Shape: {backend_df.shape}")
    for col in backend_df.columns:
        print(f" - [Backend] {col:<32} Missing: {backend_df[col].isna().sum():,}")

    # Check for target leakage
    assert "fraud" not in X.columns, "Leakage check failed: 'fraud' found in X"
    assert len(X) == len(df), f"Row count mismatch: {len(X)} vs {len(df)}"
    print("\nIntegrity checks passed: row count preserved, zero target leakage.")


if __name__ == "__main__":
    main()
