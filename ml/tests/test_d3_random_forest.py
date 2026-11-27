"""Unit tests for Phase D3: Random Forest models."""

import json
from pathlib import Path
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

REPORTS_DIR = Path("E:/FinEye/ml/reports")
ARTIFACTS_DIR = Path("E:/FinEye/ml/artifacts/models")


def test_d3_artifacts_and_metrics_exist():
    """Verify that models and metrics JSON exist and are valid."""
    metrics_file = REPORTS_DIR / "phase_d3_metrics.json"
    assert metrics_file.exists(), "phase_d3_metrics.json must exist"

    with open(metrics_file, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    assert "contract_a" in metrics
    assert "contract_b" in metrics

    # PR-AUC should be reasonable
    assert metrics["contract_a"]["pr_auc"] > 0.80
    assert metrics["contract_b"]["pr_auc"] > 0.60

    model_a_path = ARTIFACTS_DIR / "phase_d3_rf_contract_a.joblib"
    model_b_path = ARTIFACTS_DIR / "phase_d3_rf_contract_b.joblib"

    assert model_a_path.exists(), "RF Contract A model artifact must exist"
    assert model_b_path.exists(), "RF Contract B model artifact must exist"


def test_d3_model_inference():
    """Verify that trained RF models load and output valid probability shapes."""
    model_b_path = ARTIFACTS_DIR / "phase_d3_rf_contract_b.joblib"
    rf_b = joblib.load(model_b_path)

    assert isinstance(rf_b, RandomForestClassifier)

    # Synthetic batch of 5 samples with 10 features
    dummy_input = np.zeros((5, 10))
    probs = rf_b.predict_proba(dummy_input)

    assert probs.shape == (5, 2)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert np.allclose(probs.sum(axis=1), 1.0)
