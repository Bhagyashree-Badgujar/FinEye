"""
Transaction-level feature transformations.

Cleans BankSim transaction fields, strips formatting quotes, handles categories,
computes non-linear transformations, and drops zero-variance columns.
"""
from typing import Optional
import numpy as np
import pandas as pd


CONSTANT_COLUMNS = ["zipcodeOri", "zipMerchant"]


def clean_string_column(series: pd.Series) -> pd.Series:
    """Strips surrounding quotes and whitespace from string series."""
    return series.astype(str).str.strip().str.strip("'\"")


def extract_transaction_features(
    df: pd.DataFrame,
    drop_constants: bool = True,
    verify_constants: bool = True,
) -> pd.DataFrame:
    """
    Cleans raw transaction fields and generates transaction-level features.

    Parameters:
        df: Input DataFrame containing raw transaction records.
        drop_constants: Whether to drop verified constant columns (zipcodeOri, zipMerchant).
        verify_constants: Whether to assert constant columns have <= 1 unique value before dropping.

    Returns:
        DataFrame with cleaned and transformed transaction features, retaining 'row_id'.
    """
    if "row_id" not in df.columns:
        res = df.copy()
        res["row_id"] = np.arange(len(df))
    else:
        res = df.copy()

    # 1. Clean string fields
    str_cols = ["customer", "merchant", "category", "age", "gender"]
    for col in str_cols:
        if col in res.columns:
            res[col] = clean_string_column(res[col])

    # 2. Standardize demographic unknowns
    if "age" in res.columns:
        res["age_cleaned"] = res["age"].replace({"U": "UNKNOWN", "?": "UNKNOWN"})
    if "gender" in res.columns:
        res["gender_cleaned"] = res["gender"].replace({"U": "UNKNOWN", "?": "UNKNOWN"})

    # 3. Numeric conversions
    if "amount" in res.columns:
        res["amount"] = pd.to_numeric(res["amount"], errors="coerce").fillna(0.0)
        # Log-transformed amount with zero-safe log1p
        res["log_amount"] = np.log1p(np.maximum(0.0, res["amount"]))

    if "step" in res.columns:
        res["step"] = pd.to_numeric(res["step"], errors="coerce").astype(int)

    # 4. Handle constant columns
    if drop_constants:
        for col in CONSTANT_COLUMNS:
            if col in res.columns:
                if verify_constants:
                    cleaned_const = clean_string_column(res[col])
                    unique_vals = cleaned_const.unique()
                    if len(unique_vals) > 1:
                        raise ValueError(
                            f"Column {col} expected to be constant, but has {len(unique_vals)} unique values: {unique_vals}"
                        )
                res = res.drop(columns=[col])

    # 5. Never keep 'fraud' in the returned feature DataFrame
    if "fraud" in res.columns:
        res = res.drop(columns=["fraud"])

    return res
