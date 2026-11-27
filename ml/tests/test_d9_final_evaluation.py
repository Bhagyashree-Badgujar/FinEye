"""Unit tests for Phase D9: Final Sealed Test Evaluation."""

import json
from pathlib import Path

REPORTS_DIR = Path("E:/FinEye/ml/reports")


def test_d9_evaluation_results_exist():
    """Verify that test evaluation metrics exist and show solid hold-out generalization."""
    metrics_file = REPORTS_DIR / "phase_d9_test_evaluation.json"
    assert metrics_file.exists(), "phase_d9_test_evaluation.json must exist"

    with open(metrics_file, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    # All contracts evaluated
    assert "contract_a_xgb" in metrics
    assert "contract_b_xgb" in metrics
    assert "contract_b_plus_xgb" in metrics

    # Hold-out test set size matches exactly 111,306 transactions
    assert metrics["contract_a_xgb"]["test_samples"] == 111306
    assert metrics["contract_a_xgb"]["test_fraud_count"] == 1200

    # Test PR-AUC performance holds up
    assert metrics["contract_a_xgb"]["pr_auc"] > 0.90
    assert metrics["contract_b_plus_xgb"]["pr_auc"] > 0.80
    assert metrics["contract_b_xgb"]["pr_auc"] > 0.70
