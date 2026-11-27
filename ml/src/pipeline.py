"""
End-to-end Feature Pipeline Orchestrator.

Combines transaction-level, historical, and chronological graph feature extractors
into a unified, leakage-free pipeline with strict row alignment and target isolation.
"""
from typing import Optional, Tuple
import logging
import time
import numpy as np
import pandas as pd

from ml.src.features.transaction_features import extract_transaction_features
from ml.src.features.history_features import extract_historical_features
from ml.src.features.graph_features import extract_graph_features


logger = logging.getLogger("fineye.pipeline")


def build_feature_pipeline(
    df: pd.DataFrame,
    include_graph: bool = True,
    clean_strings: bool = True,
) -> Tuple[pd.DataFrame, Optional[pd.Series]]:
    """
    Executes the full leakage-safe feature engineering pipeline.

    Guarantees:
        - Target Isolation: 'fraud' is never used as an input and is separated into y.
        - Row Alignment: Input row order and row indices are strictly preserved.
        - No Future Leakage: All rolling and graph features use only transactions with step < current_step.
        - Simultaneity: Transactions in the same step cannot see each other.

    Parameters:
        df: Input DataFrame containing BankSim transactions.
        include_graph: Whether to compute chronological bipartite graph metrics.
        clean_strings: Whether to strip quote markers from string columns.

    Returns:
        Tuple of (X, y):
            - X: DataFrame of engineered features (aligned with input rows, 'fraud' excluded).
            - y: Series of binary fraud labels, or None if 'fraud' was not present in df.
    """
    start_time = time.perf_counter()

    # 1. Assign deterministic row_id to guarantee alignment across all merges
    work = df.copy()
    if "row_id" not in work.columns:
        work["row_id"] = np.arange(len(work))

    # 2. Strict Target Isolation
    y: Optional[pd.Series] = None
    if "fraud" in work.columns:
        # BankSim labels: clean string/int to clean int (0 or 1)
        raw_target = work["fraud"].astype(str).str.strip().str.strip("'\"")
        y = pd.to_numeric(raw_target, errors="coerce").fillna(0).astype(int)
        y.index = work.index
        work = work.drop(columns=["fraud"])

    # 3. Transaction-level features
    tx_feats = extract_transaction_features(
        work,
        drop_constants=True,
        verify_constants=True,
    )

    # 4. Strictly historical window features (step < current_step)
    hist_feats = extract_historical_features(
        work,
        clean_strings=clean_strings,
    )

    # 5. Merge transaction and historical features on row_id
    X = tx_feats.merge(hist_feats, on="row_id", how="inner")

    # 6. Chronological bipartite graph features
    if include_graph:
        graph_feats = extract_graph_features(
            work,
            clean_strings=clean_strings,
        )
        X = X.merge(graph_feats, on="row_id", how="inner")

    # 7. Verification of row integrity
    if len(X) != len(df):
        raise RuntimeError(
            f"Row count mismatch after feature extraction: expected {len(df)}, got {len(X)}"
        )

    # Ensure exact row ordering
    X = X.sort_values("row_id").reset_index(drop=True)

    # Verify no fraud column leaked into X
    if "fraud" in X.columns:
        raise RuntimeError("CRITICAL ERROR: 'fraud' target column leaked into feature matrix X!")

    elapsed = time.perf_counter() - start_time
    logger.info("Feature pipeline completed in %.2f seconds for %d rows.", elapsed, len(X))

    return X, y
