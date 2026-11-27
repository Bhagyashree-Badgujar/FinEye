from typing import Any


def generate_deterministic_ai_investigation_summary(
    investigation_id: str,
    transaction_data: dict[str, Any],
    feature_data: dict[str, Any] | None,
    prediction_data: dict[str, Any] | None,
) -> dict[str, Any]:
    """
    Deterministic evidence-based investigation summary generator.
    Clearly identifies itself as a structured rule/evidence fallback,
    not misrepresented as an external LLM API output.
    """
    amount = transaction_data.get("amount", "0")
    currency = transaction_data.get("currency", "USD")
    channel = transaction_data.get("channel", "UNKNOWN")
    tx_type = transaction_data.get("transaction_type", "UNKNOWN")

    key_observations = [
        f"Transaction amount: {amount} {currency} executed via {channel} ({tx_type}).",
    ]

    recommendation = "Maintain monitoring"
    risk_level = "LOW"

    if feature_data:
        dev = feature_data.get("amount_deviation_ratio")
        if dev and float(dev) > 2.0:
            key_observations.append(
                f"Significant amount anomaly detected: value is {float(dev):.1f}x higher than baseline."
            )
        if feature_data.get("new_device"):
            key_observations.append("New/unrecognized hardware device ID identified.")
        if feature_data.get("new_beneficiary"):
            key_observations.append("Destination beneficiary account has no historical records.")
        if feature_data.get("new_location"):
            key_observations.append("Geographic location mismatch with customer account history.")

    if prediction_data:
        score = prediction_data.get("risk_score", 0.0)
        risk_level = prediction_data.get("risk_level", "LOW")
        key_observations.append(f"Model assessed risk score at {score} ({risk_level} tier).")

        if risk_level in {"HIGH", "CRITICAL"}:
            recommendation = "Recommend immediate customer identity outreach or temporary transaction hold."
        elif risk_level == "MEDIUM":
            recommendation = "Conduct standard KYC verification and verify beneficiary legitimacy."

    return {
        "summary_engine": "DETERMINISTIC_EVIDENCE_SYNTHESIS_V1",
        "is_llm_generated": False,
        "investigation_id": investigation_id,
        "risk_level": risk_level,
        "executive_summary": " ".join(key_observations),
        "key_findings": key_observations,
        "suggested_next_steps": recommendation,
    }
