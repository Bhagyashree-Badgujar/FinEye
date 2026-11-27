"""
Comprehensive unit test suite for leakage-safe feature engineering.

Tests:
1. Customer's first transaction (tenure=0, counts=0, missing average handling).
2. Multiple transactions in the same simulation step (simultaneity rule).
3. Historical windows and strict exclusion of future steps.
4. New vs. repeat customer-merchant relationships.
5. Zero/missing historical average handling in amount_deviation_ratio.
6. Target isolation: 'fraud' is never in feature matrix X.
7. Row alignment and index preservation.
8. Backend adapter preservation of missing signals (never fabricated).
9. Chronological graph features (prior-step degree only).
"""
import numpy as np
import pandas as pd
import pytest

from ml.src.pipeline import build_feature_pipeline
from ml.src.features.history_features import extract_historical_features
from ml.src.features.graph_features import extract_graph_features
from ml.src.features.backend_adapter import adapt_row_to_backend_dict, adapt_to_backend_feature_schema


@pytest.fixture
def synthetic_transactions_df():
    """
    Creates a small, manually verifiable deterministic dataset.
    Customer C1:
      - step 0: tx with M1, amount 100
      - step 2: tx with M1, amount 200 (first tx of step 2)
      - step 2: tx with M2, amount 50  (second tx of step 2 - simultaneous)
      - step 5: tx with M1, amount 300
    Customer C2:
      - step 1: tx with M1, amount 40
      - step 10: tx with M3, amount 80
    """
    data = [
        {"row_id": 0, "step": 0, "customer": "'C1'", "age": "'3'", "gender": "'M'", "zipcodeOri": "'28007'", "merchant": "'M1'", "zipMerchant": "'28007'", "category": "'es_transportation'", "amount": 100.0, "fraud": 0},
        {"row_id": 1, "step": 2, "customer": "'C1'", "age": "'3'", "gender": "'M'", "zipcodeOri": "'28007'", "merchant": "'M1'", "zipMerchant": "'28007'", "category": "'es_transportation'", "amount": 200.0, "fraud": 0},
        {"row_id": 2, "step": 2, "customer": "'C1'", "age": "'3'", "gender": "'M'", "zipcodeOri": "'28007'", "merchant": "'M2'", "zipMerchant": "'28007'", "category": "'es_food'", "amount": 50.0, "fraud": 0},
        {"row_id": 3, "step": 5, "customer": "'C1'", "age": "'3'", "gender": "'M'", "zipcodeOri": "'28007'", "merchant": "'M1'", "zipMerchant": "'28007'", "category": "'es_transportation'", "amount": 300.0, "fraud": 1},
        {"row_id": 4, "step": 1, "customer": "'C2'", "age": "'2'", "gender": "'F'", "zipcodeOri": "'28007'", "merchant": "'M1'", "zipMerchant": "'28007'", "category": "'es_health'", "amount": 40.0, "fraud": 0},
        {"row_id": 5, "step": 10, "customer": "'C2'", "age": "'2'", "gender": "'F'", "zipcodeOri": "'28007'", "merchant": "'M3'", "zipMerchant": "'28007'", "category": "'es_transportation'", "amount": 80.0, "fraud": 0},
    ]
    return pd.DataFrame(data)


def test_first_transaction_features(synthetic_transactions_df):
    """Verifies that a customer's first transaction has zero prior counts and explicit NaN average."""
    X, y = build_feature_pipeline(synthetic_transactions_df, include_graph=True)
    c1_first = X[X["row_id"] == 0].iloc[0]

    assert c1_first["customer_tenure_steps"] == 0
    assert c1_first["customer_tx_count_1step"] == 0
    assert c1_first["customer_tx_count_7step"] == 0
    assert c1_first["customer_tx_count_30step"] == 0
    assert c1_first["customer_amt_total_1step"] == 0.0
    assert pd.isna(c1_first["customer_avg_amount_30step"])
    assert pd.isna(c1_first["amount_deviation_ratio"])
    assert c1_first["is_amount_deviation_ratio_missing"] == 1
    assert c1_first["is_new_merchant"] == 1


def test_same_step_simultaneity(synthetic_transactions_df):
    """
    Verifies that multiple transactions in the same simulation step (step 2)
    are treated as simultaneous and neither sees the other.
    """
    X, y = build_feature_pipeline(synthetic_transactions_df, include_graph=True)
    tx_step2_a = X[X["row_id"] == 1].iloc[0]
    tx_step2_b = X[X["row_id"] == 2].iloc[0]

    # Both occurred at step 2, after step 0 (1 transaction of 100) and step 1 (0 transactions for C1)
    # 1-step window (step 1 only): count is 0, total is 0.0
    assert tx_step2_a["customer_tx_count_1step"] == 0
    assert tx_step2_b["customer_tx_count_1step"] == 0

    # 7-step window (steps 0 and 1): count is 1, total is 100.0 for BOTH
    assert tx_step2_a["customer_tx_count_7step"] == 1
    assert tx_step2_b["customer_tx_count_7step"] == 1
    assert tx_step2_a["customer_amt_total_7step"] == 100.0
    assert tx_step2_b["customer_amt_total_7step"] == 100.0

    # 30-step average is 100.0 for both
    assert tx_step2_a["customer_avg_amount_30step"] == 100.0
    assert tx_step2_b["customer_avg_amount_30step"] == 100.0

    # Deviation ratios: tx_a amount is 200 -> 200 / 100 = 2.0
    # tx_b amount is 50 -> 50 / 100 = 0.5
    assert tx_step2_a["amount_deviation_ratio"] == pytest.approx(2.0)
    assert tx_step2_b["amount_deviation_ratio"] == pytest.approx(0.5)

    # Merchant status:
    # tx_a with M1: seen previously at step 0 -> is_new_merchant == 0
    # tx_b with M2: never seen prior to step 2 -> is_new_merchant == 1
    assert tx_step2_a["is_new_merchant"] == 0
    assert tx_step2_b["is_new_merchant"] == 1


def test_future_leakage_exclusion(synthetic_transactions_df):
    """
    Verifies that transactions in later steps (step 5, step 10) do not affect
    features calculated for earlier transactions (step 0, step 2).
    """
    # Calculate with all rows
    X_full, _ = build_feature_pipeline(synthetic_transactions_df, include_graph=False)
    
    # Calculate without step 5 and step 10
    subset_df = synthetic_transactions_df[synthetic_transactions_df["step"] < 5].copy()
    X_sub, _ = build_feature_pipeline(subset_df, include_graph=False)

    for row_id in [0, 1, 2]:
        row_full = X_full[X_full["row_id"] == row_id].iloc[0]
        row_sub = X_sub[X_sub["row_id"] == row_id].iloc[0]
        assert row_full["customer_tx_count_7step"] == row_sub["customer_tx_count_7step"]
        assert row_full["customer_amt_total_7step"] == row_sub["customer_amt_total_7step"]
        assert row_full["is_new_merchant"] == row_sub["is_new_merchant"]


def test_zero_amount_and_missing_average():
    """Verifies that 0 amounts or missing historical averages yield NaN deviation ratios without crashing."""
    df = pd.DataFrame([
        {"row_id": 0, "step": 0, "customer": "C99", "merchant": "M99", "amount": 0.0, "category": "es_misc", "age": "1", "gender": "M"},
        {"row_id": 1, "step": 1, "customer": "C99", "merchant": "M99", "amount": 50.0, "category": "es_misc", "age": "1", "gender": "M"},
    ])
    X, _ = build_feature_pipeline(df, include_graph=False)
    # Row 0: no history -> average is NaN, deviation ratio is NaN
    assert pd.isna(X.loc[0, "customer_avg_amount_30step"])
    assert pd.isna(X.loc[0, "amount_deviation_ratio"])
    assert X.loc[0, "is_amount_deviation_ratio_missing"] == 1

    # Row 1: prior amount was 0.0 -> average is 0.0 -> division by zero is handled safely as NaN
    assert X.loc[1, "customer_avg_amount_30step"] == 0.0
    assert pd.isna(X.loc[1, "amount_deviation_ratio"])
    assert X.loc[1, "is_amount_deviation_ratio_missing"] == 1


def test_target_isolation_and_row_integrity(synthetic_transactions_df):
    """Verifies that 'fraud' is never in X, y is returned separately, and rows remain perfectly aligned."""
    X, y = build_feature_pipeline(synthetic_transactions_df)

    assert "fraud" not in X.columns
    assert y is not None
    assert len(X) == len(synthetic_transactions_df)
    assert len(y) == len(synthetic_transactions_df)
    assert list(y.values) == [0, 0, 0, 1, 0, 0]
    assert list(X["row_id"].values) == list(synthetic_transactions_df["row_id"].values)


def test_backend_adapter_preserves_missing_signals(synthetic_transactions_df):
    """
    Verifies that the backend adapter leaves missing signals as None / NaN
    and never fabricates False, 0, or mock hours.
    """
    X, _ = build_feature_pipeline(synthetic_transactions_df)
    backend_dict = adapt_row_to_backend_dict(X.iloc[0])

    # Preserved as None
    assert backend_dict["new_device"] is None
    assert backend_dict["new_location"] is None
    assert backend_dict["transaction_hour"] is None
    assert backend_dict["is_weekend"] is None

    # Mapped proxies exist
    assert backend_dict["customer_transaction_count_24h"] == 0
    assert backend_dict["account_age_days"] == 0
    assert backend_dict["new_beneficiary"] is True

    # Check tabular adapter
    tabular_backend = adapt_to_backend_feature_schema(X)
    assert tabular_backend["new_device"].isna().all()
    assert tabular_backend["new_location"].isna().all()
    assert tabular_backend["transaction_hour"].isna().all()
    assert tabular_backend["is_weekend"].isna().all()


def test_graph_features_temporal_cutoff(synthetic_transactions_df):
    """
    Verifies graph features:
    Customer C1:
      - step 0: interacts with M1. (prior degree = 0)
      - step 2: interacts with M1 and M2. (prior degree at step 2 = 1, from step 0)
      - step 5: interacts with M1. (prior degree at step 5 = 2, from M1 and M2)
    """
    X, _ = build_feature_pipeline(synthetic_transactions_df, include_graph=True)
    c1_s0 = X[X["row_id"] == 0].iloc[0]
    c1_s2_a = X[X["row_id"] == 1].iloc[0]
    c1_s2_b = X[X["row_id"] == 2].iloc[0]
    c1_s5 = X[X["row_id"] == 3].iloc[0]

    assert c1_s0["customer_prior_merchant_degree"] == 0
    assert c1_s2_a["customer_prior_merchant_degree"] == 1
    assert c1_s2_b["customer_prior_merchant_degree"] == 1
    assert c1_s5["customer_prior_merchant_degree"] == 2
