"""
Comprehensive unit test suite for Phase C: Data Preparation and Preprocessing.

Tests:
1. Regression test: customer_avg_amount_30step consistency with matching count and total.
2. Chronological splits: boundaries, non-overlapping partitions, and row preservation.
3. Preprocessor fitting: verified fitted strictly on training data (medians, scalers, categories).
4. Unseen/novel categories handled safely with handle_unknown='ignore'.
5. Missingness indicator preservation and zero NaNs in processed matrices.
6. Exclusion of raw nominal identifiers (customer, row_id, step, fraud).
7. Preprocessor artifact serialization (save and load reproducibility).
"""
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from ml.src.pipeline import build_feature_pipeline
from ml.src.data.splits import split_by_step, SplitData
from ml.src.data.preprocessor import (
    FraudDataPreprocessor,
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
    BINARY_FEATURES,
    EXCLUDED_FEATURES,
)


@pytest.fixture
def synthetic_multi_step_df():
    """
    Creates a multi-step synthetic dataset spanning steps 0 to 179 to test splits and preprocessors.
    """
    np.random.seed(42)
    n_rows = 300
    steps = np.random.randint(0, 180, size=n_rows)
    customers = [f"C{np.random.randint(100, 110)}" for _ in range(n_rows)]
    merchants = [f"M{np.random.randint(1, 5)}" for _ in range(n_rows)]
    categories = np.random.choice(["es_transportation", "es_food", "es_health"], size=n_rows)
    amounts = np.random.uniform(5.0, 500.0, size=n_rows).round(2)
    frauds = np.random.choice([0, 1], size=n_rows, p=[0.95, 0.05])
    ages = np.random.choice(["2", "3", "4", "U"], size=n_rows)
    genders = np.random.choice(["M", "F", "E", "U"], size=n_rows)

    data = {
        "row_id": np.arange(n_rows),
        "step": steps,
        "customer": customers,
        "age": ages,
        "gender": genders,
        "zipcodeOri": ["'28007'"] * n_rows,
        "merchant": merchants,
        "zipMerchant": ["'28007'"] * n_rows,
        "category": categories,
        "amount": amounts,
        "fraud": frauds,
    }
    return pd.DataFrame(data)


def test_feature_definition_30step_consistency(synthetic_multi_step_df):
    """
    Regression test: Verifies that customer_avg_amount_30step strictly matches
    customer_amt_total_30step / customer_tx_count_30step whenever count > 0,
    and is NaN when count == 0.
    """
    X, _ = build_feature_pipeline(synthetic_multi_step_df, include_graph=False)

    # Where count > 0, average must match total / count exactly
    has_history = X["customer_tx_count_30step"] > 0
    expected_avg = X.loc[has_history, "customer_amt_total_30step"] / X.loc[has_history, "customer_tx_count_30step"]
    actual_avg = X.loc[has_history, "customer_avg_amount_30step"]

    np.testing.assert_allclose(actual_avg.values, expected_avg.values, rtol=1e-5)

    # Where count == 0, average must be strictly NaN
    no_history = X["customer_tx_count_30step"] == 0
    assert X.loc[no_history, "customer_avg_amount_30step"].isna().all()


def test_chronological_splits_boundaries(synthetic_multi_step_df):
    """Verifies that split_by_step enforces exact boundaries and zero partition overlap."""
    X, y = build_feature_pipeline(synthetic_multi_step_df, include_graph=True)
    splits = split_by_step(X, y, train_range=(0, 119), val_range=(120, 149), test_range=(150, 179))

    # Boundary checks
    assert splits.X_train["step"].max() <= 119
    assert splits.X_val["step"].min() >= 120
    assert splits.X_val["step"].max() <= 149
    assert splits.X_test["step"].min() >= 150
    assert splits.X_test["step"].max() <= 179

    # Row completeness and alignment
    total_split_rows = len(splits.X_train) + len(splits.X_val) + len(splits.X_test)
    assert total_split_rows == len(synthetic_multi_step_df)
    assert len(splits.y_train) == len(splits.X_train)
    assert len(splits.y_val) == len(splits.X_val)
    assert len(splits.y_test) == len(splits.X_test)


def test_preprocessor_fitted_strictly_on_train(synthetic_multi_step_df):
    """
    Verifies that preprocessor statistics are derived strictly from training split,
    preventing any distribution leakage from validation or test sets.
    """
    X, y = build_feature_pipeline(synthetic_multi_step_df, include_graph=True)
    splits = split_by_step(X, y)

    prep = FraudDataPreprocessor()
    prep.fit(splits.X_train)

    # Verify imputer median statistics match X_train medians exactly
    train_medians = splits.X_train[NUMERICAL_FEATURES].median().values
    np.testing.assert_allclose(prep.train_imputer_statistics_, train_medians, rtol=1e-5)

    # Transform splits
    X_train_proc = prep.transform(splits.X_train)
    X_val_proc = prep.transform(splits.X_val)
    X_test_proc = prep.transform(splits.X_test)

    # Verify zero missing values in all transformed outputs
    assert X_train_proc.isna().sum().sum() == 0
    assert X_val_proc.isna().sum().sum() == 0
    assert X_test_proc.isna().sum().sum() == 0


def test_unseen_categories_handling(synthetic_multi_step_df):
    """Verifies that novel/unseen categories in validation or test data are handled without crashing."""
    X, y = build_feature_pipeline(synthetic_multi_step_df, include_graph=True)
    splits = split_by_step(X, y)

    prep = FraudDataPreprocessor()
    prep.fit(splits.X_train)

    # Inject unseen category in validation copy
    val_mod = splits.X_val.copy()
    val_mod.loc[0, "category"] = "es_unseen_future_category"
    val_mod.loc[0, "merchant"] = "M_brand_new_9999"

    # Must transform cleanly without error
    X_val_proc = prep.transform(val_mod)
    assert len(X_val_proc) == len(val_mod)
    assert X_val_proc.isna().sum().sum() == 0


def test_excluded_features_and_binary_signals(synthetic_multi_step_df):
    """
    Verifies that raw identifiers ('customer', 'merchant' as numeric, 'step', 'row_id', 'fraud')
    are excluded from the processed feature space and binary indicators are preserved.
    """
    X, y = build_feature_pipeline(synthetic_multi_step_df, include_graph=True)
    splits = split_by_step(X, y)

    prep = FraudDataPreprocessor()
    X_train_proc = prep.fit_transform(splits.X_train)

    for excluded in EXCLUDED_FEATURES:
        assert excluded not in X_train_proc.columns

    # Verify binary indicators exist
    assert "bin__is_new_merchant" in X_train_proc.columns
    assert "bin__is_amount_deviation_ratio_missing" in X_train_proc.columns


def test_preprocessor_serialization(synthetic_multi_step_df):
    """Verifies that the fitted preprocessor can be safely saved, loaded, and reproduces identical outputs."""
    X, y = build_feature_pipeline(synthetic_multi_step_df, include_graph=True)
    splits = split_by_step(X, y)

    prep = FraudDataPreprocessor()
    X_train_proc = prep.fit_transform(splits.X_train)

    with tempfile.TemporaryDirectory() as tmpdir:
        save_path = Path(tmpdir) / "preprocessor.joblib"
        prep.save(save_path)

        loaded_prep = FraudDataPreprocessor.load(save_path)
        X_train_proc_reloaded = loaded_prep.transform(splits.X_train)

        pd.testing.assert_frame_equal(X_train_proc, X_train_proc_reloaded)
