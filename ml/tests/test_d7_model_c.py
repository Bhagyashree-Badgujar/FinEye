"""Unit tests for Phase D7: Model C Contextual and Behavioral Risk Detector."""

from pathlib import Path
import numpy as np

from ml.src.models.model_c_contextual import ContextualBehavioralRiskDetector

ARTIFACTS_DIR = Path("E:/FinEye/ml/artifacts/models")


def test_model_c_artifact_and_prediction():
    """Verify that Model C artifact exists, loads, and produces valid scores."""
    artifact_path = ARTIFACTS_DIR / "model_c_contextual.joblib"
    assert artifact_path.exists(), "Model C artifact must exist"

    detector = ContextualBehavioralRiskDetector.load(artifact_path)
    assert isinstance(detector, ContextualBehavioralRiskDetector)
    assert detector.is_fitted

    # Test benign input
    benign = detector.predict_risk(
        velocity_vector=np.zeros(4),
        new_device=False,
        new_location=False,
        transaction_hour=14,
        is_weekend=False,
    )

    assert 0.0 <= benign["contextual_risk_score"] <= 1.0
    assert len(benign["triggered_flags"]) == 0

    # Test high-risk input
    high_risk = detector.predict_risk(
        velocity_vector=np.array([10.0, 5.0, 10.0, 10.0]),
        new_device=True,
        new_location=True,
        transaction_hour=3,
        is_weekend=True,
    )

    assert high_risk["contextual_risk_score"] > benign["contextual_risk_score"]
    assert high_risk["contextual_risk_score"] >= 0.50
    assert len(high_risk["triggered_flags"]) >= 3
