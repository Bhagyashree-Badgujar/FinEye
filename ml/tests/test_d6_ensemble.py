"""Unit tests for Phase D6: Ensemble Experiments."""

import json
from pathlib import Path

REPORTS_DIR = Path("E:/FinEye/ml/reports")


def test_d6_metrics_exist():
    """Verify that ensemble metrics JSON exists and contains required comparisons."""
    metrics_file = REPORTS_DIR / "phase_d6_metrics.json"
    assert metrics_file.exists(), "phase_d6_metrics.json must exist"

    with open(metrics_file, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    assert "contract_a" in metrics
    assert "contract_b_plus" in metrics

    assert "standalone_xgb_pr_auc" in metrics["contract_a"]
    assert "ensemble_weighted_optimal" in metrics["contract_a"]

    assert "standalone_xgb_pr_auc" in metrics["contract_b_plus"]
    assert "ensemble_weighted_optimal" in metrics["contract_b_plus"]
