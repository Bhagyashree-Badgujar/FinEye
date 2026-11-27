"""
Execution runner for Phase C: Data Preparation and Preprocessing on the full BankSim dataset.
"""
from pathlib import Path
import json
import time
import numpy as np
import pandas as pd

from ml.src.pipeline import build_feature_pipeline
from ml.src.data.splits import split_by_step
from ml.src.data.preprocessor import FraudDataPreprocessor, NUMERICAL_FEATURES, CATEGORICAL_FEATURES, BINARY_FEATURES, EXCLUDED_FEATURES


def main():
    start_total = time.perf_counter()
    raw_path = Path("ml/data/raw/banksim_transactions.csv")
    processed_dir = Path("ml/data/processed")
    artifacts_dir = Path("ml/artifacts")
    processed_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    print("=================================================================")
    print("PHASE C: DATA PREPARATION & PREPROCESSING PIPELINE")
    print("=================================================================")

    # 1. Load raw data and run feature pipeline
    print("\n[1] Loading raw dataset and executing feature pipeline...")
    t0 = time.perf_counter()
    df = pd.read_csv(raw_path)
    X, y = build_feature_pipeline(df, include_graph=True, clean_strings=True)
    print(f"Feature pipeline executed in {time.perf_counter() - t0:.2f}s. Shape: {X.shape}, y: {y.shape}")

    # 2. Chronological Splitting
    print("\n[2] Executing chronological splitting...")
    t0 = time.perf_counter()
    splits = split_by_step(
        X,
        y,
        train_range=(0, 119),
        val_range=(120, 149),
        test_range=(150, 179),
    )
    split_time = time.perf_counter() - t0
    summary = splits.summary()
    print(f"Splits created in {split_time:.2f}s:")
    for k in ["train", "val", "test"]:
        s = summary[k]
        print(f" - {k.upper():<5}: {s['rows']:,} rows, steps {s['step_min']}-{s['step_max']}, "
              f"fraud cases: {s['fraud_count']:,} ({s['fraud_rate_pct']:.4f}%)")

    # 3. Fit Preprocessor STRICTLY on Training Split
    print("\n[3] Fitting preprocessor strictly on training data (X_train)...")
    t0 = time.perf_counter()
    preprocessor = FraudDataPreprocessor(scaler_type="robust")
    preprocessor.fit(splits.X_train)
    fit_time = time.perf_counter() - t0
    feature_names = preprocessor.get_feature_names_out()
    print(f"Preprocessor fitted in {fit_time:.2f}s.")
    print(f"Total output features: {len(feature_names)}")
    print(f" - Numerical features ({len(NUMERICAL_FEATURES)}): {NUMERICAL_FEATURES}")
    print(f" - Binary features    ({len(BINARY_FEATURES)}): {BINARY_FEATURES}")
    print(f" - Categorical features ({len(CATEGORICAL_FEATURES)}): {CATEGORICAL_FEATURES}")
    print(f" - Excluded columns   ({len(EXCLUDED_FEATURES)}): {EXCLUDED_FEATURES}")

    # 4. Transform Splits
    print("\n[4] Transforming train, validation, and test splits...")
    t0 = time.perf_counter()
    X_train_proc = preprocessor.transform(splits.X_train)
    X_val_proc = preprocessor.transform(splits.X_val)
    X_test_proc = preprocessor.transform(splits.X_test)
    transform_time = time.perf_counter() - t0
    print(f"Transform completed in {transform_time:.2f}s.")
    print(f" - X_train_proc shape: {X_train_proc.shape}, NaNs: {X_train_proc.isna().sum().sum()}")
    print(f" - X_val_proc shape:   {X_val_proc.shape}, NaNs: {X_val_proc.isna().sum().sum()}")
    print(f" - X_test_proc shape:  {X_test_proc.shape}, NaNs: {X_test_proc.isna().sum().sum()}")

    assert X_train_proc.isna().sum().sum() == 0, "NaNs found in X_train_proc!"
    assert X_val_proc.isna().sum().sum() == 0, "NaNs found in X_val_proc!"
    assert X_test_proc.isna().sum().sum() == 0, "NaNs found in X_test_proc!"

    # 5. Save Artifacts and Data Partitions
    print("\n[5] Saving preprocessor artifact and processed splits...")
    prep_artifact_path = artifacts_dir / "preprocessor.joblib"
    preprocessor.save(prep_artifact_path)
    print(f" - Preprocessor artifact saved to {prep_artifact_path}")

    # Save processed numpy arrays (.npz)
    np.savez_compressed(
        processed_dir / "train_processed.npz",
        X=X_train_proc.values.astype(np.float32),
        y=splits.y_train.values.astype(np.int32),
    )
    np.savez_compressed(
        processed_dir / "val_processed.npz",
        X=X_val_proc.values.astype(np.float32),
        y=splits.y_val.values.astype(np.int32),
    )
    np.savez_compressed(
        processed_dir / "test_processed.npz",
        X=X_test_proc.values.astype(np.float32),
        y=splits.y_test.values.astype(np.int32),
    )
    print(f" - Compressed processed arrays saved to {processed_dir}")

    # Save metadata JSON
    metadata = {
        "execution_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_rows": len(df),
        "split_summary": summary,
        "feature_count": len(feature_names),
        "feature_names": feature_names,
        "numerical_features": NUMERICAL_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "binary_features": BINARY_FEATURES,
        "excluded_features": EXCLUDED_FEATURES,
        "imputer_statistics": {
            col: float(stat)
            for col, stat in zip(NUMERICAL_FEATURES, preprocessor.train_imputer_statistics_)
        },
    }
    with open(processed_dir / "data_preparation_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f" - Metadata JSON saved to {processed_dir / 'data_preparation_metadata.json'}")

    total_time = time.perf_counter() - start_total
    print(f"\nPhase C pipeline completed successfully in {total_time:.2f}s.")


if __name__ == "__main__":
    main()
