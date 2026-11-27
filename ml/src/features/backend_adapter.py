"""
Backend Feature Contract Adapter.

Maps BankSim-engineered features to FinEye's backend feature interface while
preserving explicit missingness for unavailable telemetry signals.

CRITICAL ARCHITECTURAL SAFEGUARDS:
1. Simulation-step metrics are experimental proxies, NOT production equivalents.
   (e.g., 1 simulation step is NOT equivalent to 24 clock hours).
2. Missing BankSim signals (device telemetry, geolocation coordinates, timestamp hours,
   calendar weekends) are EXPLICITLY preserved as None / NaN.
   They are NEVER silently converted to False, 0, or fabricated default values.
"""
from typing import Any, Optional
import numpy as np
import pandas as pd


# Explicit metadata defining compatibility status of each backend feature
FEATURE_COMPATIBILITY_STATUS: dict[str, dict[str, str]] = {
    "customer_transaction_count_24h": {
        "status": "EXPERIMENTAL_PROXY",
        "source": "customer_tx_count_1step",
        "description": "Simulation step-1 proxy. Not equivalent to 24 clock hours.",
    },
    "customer_transaction_count_7d": {
        "status": "EXPERIMENTAL_PROXY",
        "source": "customer_tx_count_7step",
        "description": "Simulation step-7 proxy. Not equivalent to 7 calendar days.",
    },
    "customer_average_amount_30d": {
        "status": "EXPERIMENTAL_PROXY",
        "source": "customer_avg_amount_30step",
        "description": "Simulation step-30 proxy. None/NaN if no prior transactions exist.",
    },
    "amount_deviation_ratio": {
        "status": "DIRECT_MATCH",
        "source": "amount_deviation_ratio",
        "description": "amount / customer_avg_amount_30step. None/NaN if historical average unavailable.",
    },
    "customer_amount_total_24h": {
        "status": "EXPERIMENTAL_PROXY",
        "source": "customer_amt_total_1step",
        "description": "Simulation step-1 proxy. Total amount transacted in prior simulation step.",
    },
    "new_beneficiary": {
        "status": "PROXY_MAPPED",
        "source": "is_new_merchant",
        "description": "Counterparty proxy. True if customer has never transacted with merchant in any prior step.",
    },
    "account_age_days": {
        "status": "EXPERIMENTAL_PROXY",
        "source": "customer_tenure_steps",
        "description": "Simulation tenure proxy (current step - first observed step).",
    },
    "new_device": {
        "status": "UNSUPPORTED_MISSING",
        "source": None,
        "description": "BankSim provides no hardware or device telemetry. Preserved strictly as None.",
    },
    "new_location": {
        "status": "UNSUPPORTED_MISSING",
        "source": None,
        "description": "BankSim zip codes have zero variance (28007). Preserved strictly as None.",
    },
    "transaction_hour": {
        "status": "UNSUPPORTED_MISSING",
        "source": None,
        "description": "BankSim lacks clock timestamps. Preserved strictly as None.",
    },
    "is_weekend": {
        "status": "UNSUPPORTED_MISSING",
        "source": None,
        "description": "BankSim lacks calendar dates. Preserved strictly as None.",
    },
}


def adapt_row_to_backend_dict(row: pd.Series | dict[str, Any]) -> dict[str, Any]:
    """
    Maps a single engineered transaction feature record to FinEye's backend feature dictionary.

    Unavailable signals are returned strictly as None, never fabricated as False or 0.
    """
    def _val(col: str) -> Optional[float]:
        v = row.get(col)
        if v is None or pd.isna(v):
            return None
        return float(v)

    def _int_val(col: str) -> Optional[int]:
        v = row.get(col)
        if v is None or pd.isna(v):
            return None
        return int(v)

    def _bool_val(col: str) -> Optional[bool]:
        v = row.get(col)
        if v is None or pd.isna(v):
            return None
        return bool(v)

    return {
        # Supported experimental proxies
        "customer_transaction_count_24h": _int_val("customer_tx_count_1step"),
        "customer_transaction_count_7d": _int_val("customer_tx_count_7step"),
        "customer_average_amount_30d": _val("customer_avg_amount_30step"),
        "amount_deviation_ratio": _val("amount_deviation_ratio"),
        "customer_amount_total_24h": _val("customer_amt_total_1step"),
        "new_beneficiary": _bool_val("is_new_merchant"),
        "account_age_days": _int_val("customer_tenure_steps"),
        # Explicitly unsupported in BankSim (preserved strictly as None)
        "new_device": None,
        "new_location": None,
        "transaction_hour": None,
        "is_weekend": None,
    }


def adapt_to_backend_feature_schema(df: pd.DataFrame) -> pd.DataFrame:
    """
    Transforms an engineered feature DataFrame into the backend-compatible tabular schema.

    Preserves row alignment with 'row_id'.
    Unsupported features are set to None / NaN explicitly.
    """
    res = pd.DataFrame(index=df.index)
    if "row_id" in df.columns:
        res["row_id"] = df["row_id"].values

    res["customer_transaction_count_24h"] = df.get("customer_tx_count_1step", pd.Series(np.nan, index=df.index))
    res["customer_transaction_count_7d"] = df.get("customer_tx_count_7step", pd.Series(np.nan, index=df.index))
    res["customer_average_amount_30d"] = df.get("customer_avg_amount_30step", pd.Series(np.nan, index=df.index))
    res["amount_deviation_ratio"] = df.get("amount_deviation_ratio", pd.Series(np.nan, index=df.index))
    res["customer_amount_total_24h"] = df.get("customer_amt_total_1step", pd.Series(np.nan, index=df.index))
    res["new_beneficiary"] = df.get("is_new_merchant", pd.Series(np.nan, index=df.index))
    res["account_age_days"] = df.get("customer_tenure_steps", pd.Series(np.nan, index=df.index))

    # Unsupported features: preserved explicitly as NaN / None
    res["new_device"] = np.nan
    res["new_location"] = np.nan
    res["transaction_hour"] = np.nan
    res["is_weekend"] = np.nan

    return res
