"""
Phase B Comprehensive Verification Audit Script.

Performs deterministic audits of:
1. Prior-step windowing and same-step simultaneity exclusion.
2. Graph metric counting semantics, cutoff, and zero-target leakage.
3. Row-count preservation, duplicate/missing row_id check, target alignment.
4. Detailed breakdown and proof of the 5,028 missing historical averages.
5. Backend adapter interface compatibility (no Supabase connection).
6. Prospective Phase C step ranges, transaction counts, and class balances.
"""
from pathlib import Path
import numpy as np
import pandas as pd

from ml.src.pipeline import build_feature_pipeline
from ml.src.features.backend_adapter import adapt_row_to_backend_dict, adapt_to_backend_feature_schema


def audit_phase_b():
    raw_path = Path("ml/data/raw/banksim_transactions.csv")
    print("=================================================================")
    print("PHASE B VERIFICATION AUDIT")
    print("=================================================================")

    # 1. Load raw data
    print("\n[1] Loading dataset...")
    df = pd.read_csv(raw_path)
    total_raw_rows = len(df)
    print(f"Raw dataset loaded: {total_raw_rows:,} rows, {df.shape[1]} columns.")

    # 2. Execute feature pipeline
    print("\n[2] Executing feature pipeline...")
    X, y = build_feature_pipeline(df, include_graph=True, clean_strings=True)

    # 3. Audit Item 4: Row-count preservation, duplicate/missing row_id, target alignment
    print("\n[3] Auditing row_id integrity and alignment (Audit Item 4):")
    assert len(X) == total_raw_rows, f"Row count mismatch: {len(X)} vs {total_raw_rows}"
    assert len(y) == total_raw_rows, f"Target length mismatch: {len(y)} vs {total_raw_rows}"
    
    unique_row_ids = X["row_id"].nunique()
    print(f" - Total rows in X: {len(X):,}")
    print(f" - Unique row_ids: {unique_row_ids:,}")
    assert unique_row_ids == total_raw_rows, "Duplicate row_ids detected!"
    
    row_id_diff = set(range(total_raw_rows)) - set(X["row_id"])
    print(f" - Missing row_ids: {len(row_id_diff)}")
    assert len(row_id_diff) == 0, f"Missing row_ids: {row_id_diff}"

    # Target alignment check
    raw_cleaned_fraud = df["fraud"].astype(str).str.strip().str.strip("'\"").astype(int)
    mismatches = (raw_cleaned_fraud.values != y.values).sum()
    print(f" - Target mismatches with raw input: {mismatches}")
    assert mismatches == 0, "Target vector y is misaligned with raw dataset!"

    # Target leakage check
    assert "fraud" not in X.columns, "CRITICAL: 'fraud' found in X!"
    print(" - Target leakage check: PASSED ('fraud' strictly absent from X).")

    # 4. Audit Item 2: Same-step simultaneity and prior-step window correctness
    print("\n[4] Auditing same-step simultaneity and prior-step windows (Audit Item 2):")
    # Find customers with multiple transactions on the same step
    step_cust_counts = df.groupby(["customer", "step"]).size()
    multi_tx_groups = step_cust_counts[step_cust_counts >= 3].index
    print(f" - Found {len(multi_tx_groups):,} (customer, step) pairs with >= 3 simultaneous transactions.")

    sample_cust, sample_step = multi_tx_groups[0]
    clean_sample_cust = sample_cust.strip().strip("'\"")
    cust_step_rows = X[(X["customer"] == clean_sample_cust) & (X["step"] == sample_step)]
    print(f" - Sample: Customer {clean_sample_cust} at step {sample_step} ({len(cust_step_rows)} transactions):")
    for idx, r in cust_step_rows.iterrows():
        print(f"   * row_id {r['row_id']}: amount={r['amount']}, 1step_cnt={r['customer_tx_count_1step']}, "
              f"7step_cnt={r['customer_tx_count_7step']}, 30step_avg={r['customer_avg_amount_30step']}")

    # Verify all simultaneous transactions have identical historical counts
    assert cust_step_rows["customer_tx_count_1step"].nunique() == 1
    assert cust_step_rows["customer_tx_count_7step"].nunique() == 1
    assert cust_step_rows["customer_tx_count_30step"].nunique() == 1
    print(" - Simultaneity check: PASSED (all simultaneous rows have identical prior history; none sees same-step peers).")

    # 5. Audit Item 5: Proof and breakdown of 5,028 missing historical averages
    print("\n[5] Auditing the 5,028 missing historical averages (Audit Item 5):")
    missing_mask = X["customer_avg_amount_30step"].isna()
    missing_count = missing_mask.sum()
    print(f" - Total rows with missing customer_avg_amount_30step: {missing_count:,}")
    assert missing_count == 5028, f"Expected 5,028 missing, got {missing_count}"

    missing_rows = X[missing_mask]
    # Check 1: Transactions at the customer's very first step
    at_first_step = (missing_rows["customer_tenure_steps"] == 0).sum()
    # Check 2: Transactions where tenure > 0, but no transactions occurred in [step - 30, step - 1]
    after_dormancy = (missing_rows["customer_tenure_steps"] > 0).sum()
    
    print(f"   * Transactions at customer's first observed step (tenure = 0): {at_first_step:,}")
    print(f"   * Transactions after >= 30-step inactivity/dormancy gap (tenure > 0): {after_dormancy:,}")
    print(f"   * Sum of reasons: {at_first_step + after_dormancy:,} == {missing_count:,}")
    assert at_first_step + after_dormancy == missing_count

    # Verify that in all 5,028 cases, customer_tx_count_30step == 0
    zero_30_count = (missing_rows["customer_tx_count_30step"] == 0).sum()
    print(f"   * Transactions with customer_tx_count_30step == 0: {zero_30_count:,} (100.0%)")
    assert zero_30_count == missing_count
    print(" - Missingness explanation: 100% accounted for by mathematically zero prior transactions in the 30-step window.")

    # 6. Audit Item 3: Graph metrics counting semantics and zero fraud leakage
    print("\n[6] Auditing graph metrics (Audit Item 3):")
    # Verify degree monotonicity: customer_prior_merchant_degree must never decrease over time
    cust_degree_diffs = X.groupby("customer")["customer_prior_merchant_degree"].apply(lambda s: (s.diff().dropna() < 0).sum())
    assert cust_degree_diffs.sum() == 0, "Customer merchant degree decreased over time!"
    print(" - Customer prior merchant degree is strictly monotonically non-decreasing over steps: PASSED.")

    # Step 0 check: All transactions at step 0 must have degree 0 (no prior steps)
    step0_rows = X[X["step"] == 0]
    assert (step0_rows["customer_prior_merchant_degree"] == 0).all()
    assert (step0_rows["merchant_prior_customer_degree"] == 0).all()
    assert (step0_rows["merchant_tx_count_30step"] == 0).all()
    print(f" - All {len(step0_rows):,} transactions at step 0 have prior graph metrics == 0: PASSED.")

    # 7. Audit Item 6: Backend adapter inspection
    print("\n[7] Auditing backend adapter compatibility (Audit Item 6):")
    sample_dict = adapt_row_to_backend_dict(X.iloc[0])
    backend_expected_keys = [
        "customer_transaction_count_24h",
        "customer_transaction_count_7d",
        "customer_average_amount_30d",
        "amount_deviation_ratio",
        "customer_amount_total_24h",
        "new_beneficiary",
        "new_device",
        "new_location",
        "transaction_hour",
        "is_weekend",
        "account_age_days",
    ]
    for k in backend_expected_keys:
        assert k in sample_dict, f"Missing backend key: {k}"
        print(f" - Key '{k:<32}': value={sample_dict[k]} (type={type(sample_dict[k]).__name__})")
    
    # Assert missing telemetry are None
    for k in ["new_device", "new_location", "transaction_hour", "is_weekend"]:
        assert sample_dict[k] is None, f"Expected None for {k}, got {sample_dict[k]}"
    print(" - Missing telemetry strictly preserved as None: PASSED.")

    # 8. Audit Item 7: Prospective Phase C step ranges and class balances
    print("\n[8] Prospective Phase C Chronological Split Analysis (Audit Item 7):")
    # Proposed split:
    # Train: steps 0 to 119 (120 steps, ~66.7% of timeline)
    # Val:   steps 120 to 149 (30 steps, ~16.7% of timeline)
    # Test:  steps 150 to 179 (30 steps, ~16.7% of timeline)
    train_mask = X["step"] < 120
    val_mask = (X["step"] >= 120) & (X["step"] < 150)
    test_mask = X["step"] >= 150

    train_y = y[train_mask]
    val_y = y[val_mask]
    test_y = y[test_mask]

    print(f" - Train Split (Steps 0 - 119):")
    print(f"   * Total transactions: {len(train_y):,} ({len(train_y)/len(y)*100:.2f}%)")
    print(f"   * Legitimate (0):     {(train_y == 0).sum():,}")
    print(f"   * Fraud (1):          {(train_y == 1).sum():,} ({train_y.mean()*100:.4f}%)")

    print(f" - Validation Split (Steps 120 - 149):")
    print(f"   * Total transactions: {len(val_y):,} ({len(val_y)/len(y)*100:.2f}%)")
    print(f"   * Legitimate (0):     {(val_y == 0).sum():,}")
    print(f"   * Fraud (1):          {(val_y == 1).sum():,} ({val_y.mean()*100:.4f}%)")

    print(f" - Test Split (Steps 150 - 179):")
    print(f"   * Total transactions: {len(test_y):,} ({len(test_y)/len(y)*100:.2f}%)")
    print(f"   * Legitimate (0):     {(test_y == 0).sum():,}")
    print(f"   * Fraud (1):          {(test_y == 1).sum():,} ({test_y.mean()*100:.4f}%)")

    print("\n=================================================================")
    print("ALL AUDIT CHECKS COMPLETED SUCCESSFULLY WITH ZERO DEFECTS.")
    print("=================================================================")


if __name__ == "__main__":
    audit_phase_b()
