"""Unit tests for Phase D8: Risk Decision Engine."""

from ml.src.engine.risk_decision_engine import RiskDecisionEngine


def test_risk_decision_engine_low_risk():
    """Verify that a benign transaction receives LOW risk tier and AUTO_APPROVE."""
    engine = RiskDecisionEngine()
    result = engine.evaluate(
        supervised_probability=0.02,
        contextual_result={"triggered_flags": []},
        transaction_amount=25.0,
        merchant_category="es_food",
    )

    assert result["risk_score"] < 30.0
    assert result["risk_tier"] == "LOW"
    assert result["decision"] == "AUTO_APPROVE"
    assert result["prediction"] == "LEGITIMATE"


def test_risk_decision_engine_medium_challenge():
    """Verify contextual flags elevate risk to MEDIUM (Step-Up Challenge)."""
    engine = RiskDecisionEngine()
    result = engine.evaluate(
        supervised_probability=0.15,
        contextual_result={
            "triggered_flags": [
                "UNRECOGNIZED_DEVICE: New device",
                "UNRECOGNIZED_LOCATION: New location",
                "OFF_HOURS_ACTIVITY: 3 AM",
            ]
        },
        transaction_amount=150.0,
        merchant_category="es_tech",
    )

    assert 30.0 <= result["risk_score"] < 70.0
    assert result["risk_tier"] == "MEDIUM"
    assert result["decision"] == "STEP_UP_CHALLENGE"
    assert len(result["risk_drivers"]) >= 3


def test_risk_decision_engine_critical_fraud():
    """Verify high supervised probability yields CRITICAL risk and AUTO_DECLINE."""
    engine = RiskDecisionEngine()
    result = engine.evaluate(
        supervised_probability=0.96,
        contextual_result={
            "triggered_flags": [
                "UNRECOGNIZED_DEVICE: New device",
                "VELOCITY_ANOMALY: High velocity",
            ]
        },
        transaction_amount=2500.0,
        merchant_category="es_travel",
    )

    assert result["risk_score"] >= 85.0
    assert result["risk_tier"] == "CRITICAL"
    assert result["decision"] == "AUTO_DECLINE"
    assert result["prediction"] == "FRAUD"
