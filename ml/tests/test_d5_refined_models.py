"""Unit tests for Phase D5: Refined / Bridge Models (Contract B+)."""

import json
from pathlib import Path
import joblib
import numpy as np

REPORTS_DIR = Path("E:/FinEye/ml/reports")
ARTIFACTS_DIR = Path("E:/FinEye/ml/artifacts/models")


def test_d5_artifacts_and_metrics_exist():
    """Verify that Contract B+ models and metrics JSON exist and are valid."""
    metrics_file = REPORTS_DIR / "phase_d5_metrics.json"
    assert metrics_file.exists(), "phase_d5_metrics.json must exist"

    with open(metrics_file, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    assert "logreg_contract_b_plus" in metrics
    assert "rf_contract_b_plus" in metrics
    assert "xgb_contract_b_plus" in metrics

    # PR-AUC should beat baseline Contract B (0.70)
    assert metrics["logreg_contract_b_plus"]["pr_auc"] > 0.75
    assert metrics["rf_contract_b_plus"]["pr_auc"] > 0.75
    assert metrics["xgb_contract_b_plus"]["pr_auc"] > 0.75

    for model_name in [
        "phase_d5_logreg_contract_b_plus.joblib",
        "phase_d5_rf_contract_b_plus.joblib",
        "phase_d5_xgb_contract_b_plus.joblib",
    ]:
        assert (ARTIFACTS_DIR / model_name).exists(), f"{model_name} must exist"


def test_d5_model_inference():
    """Verify that Contract B+ models can infer on 25-feature input."""
    model_path = ARTIFACTS_DIR / "phase_d5_xgb_contract_b_plus.joblib"
    model = joblib.load(model_path)

    dummy_input = np.zeros((4, 25))
    probs = model.predict_proba(dummy_input)

    assert probs.shape == (4, 2)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
