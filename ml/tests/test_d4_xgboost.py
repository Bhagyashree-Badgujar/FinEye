"""Unit tests for Phase D4: XGBoost models."""

import json
from pathlib import Path
import joblib
import numpy as np
import xgboost as xgb

REPORTS_DIR = Path("E:/FinEye/ml/reports")
ARTIFACTS_DIR = Path("E:/FinEye/ml/artifacts/models")


def test_d4_artifacts_and_metrics_exist():
    """Verify that XGBoost models and metrics JSON exist and are valid."""
    metrics_file = REPORTS_DIR / "phase_d4_metrics.json"
    assert metrics_file.exists(), "phase_d4_metrics.json must exist"

    with open(metrics_file, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    assert "contract_a" in metrics
    assert "contract_b" in metrics

    assert metrics["contract_a"]["pr_auc"] > 0.80
    assert metrics["contract_b"]["pr_auc"] > 0.60

    model_a_path = ARTIFACTS_DIR / "phase_d4_xgb_contract_a.joblib"
    model_b_path = ARTIFACTS_DIR / "phase_d4_xgb_contract_b.joblib"

    assert model_a_path.exists(), "XGB Contract A model artifact must exist"
    assert model_b_path.exists(), "XGB Contract B model artifact must exist"


def test_d4_model_inference():
    """Verify that trained XGB models load and output valid probability shapes."""
    model_b_path = ARTIFACTS_DIR / "phase_d4_xgb_contract_b.joblib"
    xgb_b = joblib.load(model_b_path)

    assert isinstance(xgb_b, xgb.XGBClassifier)

    dummy_input = np.zeros((5, 10))
    probs = xgb_b.predict_proba(dummy_input)

    assert probs.shape == (5, 2)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert np.allclose(probs.sum(axis=1), 1.0)
