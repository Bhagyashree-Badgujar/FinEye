"""
Chronological bipartite graph and network feature extraction.

Computes bipartite degree and counterparty connectivity strictly from prior
simulation steps (step < current_step).

LIMITATION DOCUMENTATION:
The standalone raw dataset file `banksim_graph.csv` omits the temporal `step` column.
Computing graph metrics on `banksim_graph.csv` directly would cause catastrophic
future-data leakage (transacting nodes would aggregate connections from future days).
Therefore, all network and bipartite features are constructed dynamically from
the chronological `banksim_transactions.csv` dataset, using only transactions
strictly preceding the current simulation step (t < step).
No ground truth labels ('fraud') are ever used in graph feature calculation.
"""
from typing import Optional
import numpy as np
import pandas as pd


def extract_graph_features(
    df: pd.DataFrame,
    clean_strings: bool = True,
) -> pd.DataFrame:
    """
    Computes bipartite network features strictly prior to current simulation step.

    Features generated:
        - customer_prior_merchant_degree: Number of distinct merchants the customer
          transacted with in strictly prior steps (t < step).
        - merchant_prior_customer_degree: Number of distinct customers that transacted
          with this merchant in strictly prior steps (t < step).
        - merchant_tx_count_30step: Total transaction volume processed by the merchant
          across the prior 30 simulation steps [step - 30, step - 1].

    Parameters:
        df: Input DataFrame containing ['row_id', 'customer', 'merchant', 'step', 'amount'].
        clean_strings: Whether to strip quotes from identifiers.

    Returns:
        DataFrame with 'row_id' and engineered graph features.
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
    min_step = int(work["step"].min())
    max_step = int(work["step"].max())
    all_steps = list(range(min_step, max_step + 1))

    # 1. Bipartite Pair First Occurrence
    pair_first = work.groupby(["customer", "merchant"])["step"].min().reset_index()
    pair_first.rename(columns={"step": "first_step"}, inplace=True)

    # 2. Cumulative Unique Merchant Degree per Customer at each Step
    # Group by first_step as index and customer as column
    cust_first_pairs = pair_first[["customer", "first_step"]].copy()
    cust_new_merchants = (
        cust_first_pairs.groupby(["first_step", "customer"])
        .size()
        .unstack(fill_value=0)
    )
    cust_new_merchants = cust_new_merchants.reindex(index=all_steps, fill_value=0)
    cust_prior_degree_matrix = cust_new_merchants.shift(1).fillna(0).cumsum()

    cust_prior_degree_s = cust_prior_degree_matrix.unstack()
    cust_prior_degree_df = cust_prior_degree_s.reset_index()
    cust_prior_degree_df.columns = ["customer", "step", "customer_prior_merchant_degree"]

    # 3. Cumulative Unique Customer Degree per Merchant at each Step
    merch_first_pairs = pair_first[["merchant", "first_step"]].copy()
    merch_new_customers = (
        merch_first_pairs.groupby(["first_step", "merchant"])
        .size()
        .unstack(fill_value=0)
    )
    merch_new_customers = merch_new_customers.reindex(index=all_steps, fill_value=0)
    merch_prior_degree_matrix = merch_new_customers.shift(1).fillna(0).cumsum()

    merch_prior_degree_s = merch_prior_degree_matrix.unstack()
    merch_prior_degree_df = merch_prior_degree_s.reset_index()
    merch_prior_degree_df.columns = ["merchant", "step", "merchant_prior_customer_degree"]

    # 4. Merchant 30-Step Activity Volume
    merch_daily = (
        work.groupby(["step", "merchant"])
        .size()
        .unstack(fill_value=0)
    )
    merch_daily = merch_daily.reindex(index=all_steps, fill_value=0)
    shifted_merch_daily = merch_daily.shift(1).fillna(0)
    merch_30step_matrix = shifted_merch_daily.rolling(window=30, min_periods=1).sum()

    merch_30step_s = merch_30step_matrix.unstack()
    merch_30step = merch_30step_s.reset_index()
    merch_30step.columns = ["merchant", "step", "merchant_tx_count_30step"]

    # Merge graph features back onto work
    res = work.merge(cust_prior_degree_df, on=["customer", "step"], how="left")
    res = res.merge(merch_prior_degree_df, on=["merchant", "step"], how="left")
    res = res.merge(merch_30step, on=["merchant", "step"], how="left")

    # Sort back to exact row_id order
    res = res.sort_values("row_id").reset_index(drop=True)

    return res[
        [
            "row_id",
            "customer_prior_merchant_degree",
            "merchant_prior_customer_degree",
            "merchant_tx_count_30step",
        ]
    ]
