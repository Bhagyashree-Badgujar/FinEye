"""
Leakage-safe historical feature extraction.

Computes customer historical transaction counts, totals, moving averages,
amount deviation ratios, tenure, and new counterparty indicators using strictly
prior simulation steps (step < current_step).

SIMULTANEOUS STEP CONVENTION:
All transactions occurring in the same simulation step are treated as simultaneous.
No transaction may use any other transaction from the same simulation step as historical
information. Windows are strictly defined over prior simulation steps:
    - 1-step window:  [step - 1, step - 1]
    - 7-step window:  [step - 7, step - 1]
    - 30-step window: [step - 30, step - 1]

EXPERIMENTAL STEP PROXY NOTICE:
Simulation steps are discrete simulation cycles, NOT clock hours or calendar days.
Step-based windows are experimental proxies for production features (e.g. 24h, 7d, 30d)
and must not be treated as actual real-world temporal features.
"""
from typing import Optional
import numpy as np
import pandas as pd


def extract_historical_features(
    df: pd.DataFrame,
    clean_strings: bool = True,
) -> pd.DataFrame:
    """
    Extracts strictly historical customer features and new merchant indicators.

    Parameters:
        df: Input DataFrame containing at least ['row_id', 'customer', 'merchant', 'step', 'amount'].
        clean_strings: Whether to strip quotes from customer and merchant names if present.

    Returns:
        DataFrame with original row identifiers and engineered historical features.
    """
    required_cols = {"row_id", "customer", "merchant", "step", "amount"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Input DataFrame is missing required columns: {missing}")

    work = df[["row_id", "customer", "merchant", "step", "amount"]].copy()
    if clean_strings:
        work["customer"] = work["customer"].astype(str).str.strip().str.strip("'\"")
        work["merchant"] = work["merchant"].astype(str).str.strip().str.strip("'\"")

    work["step"] = work["step"].astype(int)
    work["amount"] = pd.to_numeric(work["amount"], errors="coerce").fillna(0.0)

    min_step = int(work["step"].min())
    max_step = int(work["step"].max())
    all_steps = list(range(min_step, max_step + 1))

    # 1. Customer Simulation Tenure (in discrete simulation steps)
    first_step_per_customer = work.groupby("customer")["step"].min()
    work["customer_first_observed_step"] = work["customer"].map(first_step_per_customer)
    work["customer_tenure_steps"] = work["step"] - work["customer_first_observed_step"]

    # 2. New Customer-Merchant Relationship Indicator
    pair_first_step = work.groupby(["customer", "merchant"])["step"].min().reset_index()
    pair_first_step.rename(columns={"step": "pair_first_observed_step"}, inplace=True)
    work = work.merge(pair_first_step, on=["customer", "merchant"], how="left")
    work["is_new_merchant"] = (work["step"] == work["pair_first_observed_step"]).astype(int)

    # 3. Dense Matrix Rolling Aggregations over Strictly Prior Steps
    # Aggregate transaction count and total amount at (step, customer) level
    daily_stats = (
        work.groupby(["step", "customer"])
        .agg(
            tx_count=("amount", "count"),
            amt_total=("amount", "sum"),
        )
        .reset_index()
    )

    # Pivot into dense matrices: index=step (0..179), columns=customer
    count_matrix = daily_stats.pivot(index="step", columns="customer", values="tx_count")
    count_matrix = count_matrix.reindex(index=all_steps, fill_value=0.0)

    amt_matrix = daily_stats.pivot(index="step", columns="customer", values="amt_total")
    amt_matrix = amt_matrix.reindex(index=all_steps, fill_value=0.0)

    # Shift along index (step axis) by 1 so index 's' strictly contains information from steps < s
    shifted_count = count_matrix.shift(1).fillna(0.0)
    shifted_amt = amt_matrix.shift(1).fillna(0.0)

    # 1-step historical window: [step - 1, step - 1]
    count_1step = shifted_count
    amt_1step = shifted_amt

    # 7-step historical window: [step - 7, step - 1]
    count_7step = shifted_count.rolling(window=7, min_periods=1).sum()
    amt_7step = shifted_amt.rolling(window=7, min_periods=1).sum()

    # 30-step historical window: [step - 30, step - 1]
    count_30step = shifted_count.rolling(window=30, min_periods=1).sum()
    amt_30step = shifted_amt.rolling(window=30, min_periods=1).sum()

    # 30-step historical average amount: amt_30step / count_30step
    with np.errstate(divide="ignore", invalid="ignore"):
        avg_30step = amt_30step / count_30step
        avg_30step = avg_30step.where(count_30step > 0, np.nan)

    # Unstack dense matrices back into long format: index becomes (customer, step)
    hist_grid = pd.DataFrame({
        "customer_tx_count_1step": count_1step.unstack(),
        "customer_amt_total_1step": amt_1step.unstack(),
        "customer_tx_count_7step": count_7step.unstack(),
        "customer_amt_total_7step": amt_7step.unstack(),
        "customer_tx_count_30step": count_30step.unstack(),
        "customer_amt_total_30step": amt_30step.unstack(),
        "customer_avg_amount_30step": avg_30step.unstack(),
    }).reset_index()

    # 4. Join historical grid stats back to individual transaction rows
    merged = work.merge(hist_grid, on=["customer", "step"], how="left")

    # 5. Compute Amount Deviation Ratio
    # Formula: amount / customer_avg_amount_30step
    valid_avg_mask = (merged["customer_avg_amount_30step"].notna()) & (
        merged["customer_avg_amount_30step"] > 0
    )
    merged["amount_deviation_ratio"] = np.nan
    merged.loc[valid_avg_mask, "amount_deviation_ratio"] = (
        merged.loc[valid_avg_mask, "amount"]
        / merged.loc[valid_avg_mask, "customer_avg_amount_30step"]
    )
    merged["is_amount_deviation_ratio_missing"] = merged["amount_deviation_ratio"].isna().astype(int)

    # Sort back to preserve exact input row alignment
    merged = merged.sort_values("row_id").reset_index(drop=True)

    feature_cols = [
        "row_id",
        "customer_tenure_steps",
        "is_new_merchant",
        "customer_tx_count_1step",
        "customer_amt_total_1step",
        "customer_tx_count_7step",
        "customer_amt_total_7step",
        "customer_tx_count_30step",
        "customer_amt_total_30step",
        "customer_avg_amount_30step",
        "amount_deviation_ratio",
        "is_amount_deviation_ratio_missing",
    ]
    return merged[feature_cols]
