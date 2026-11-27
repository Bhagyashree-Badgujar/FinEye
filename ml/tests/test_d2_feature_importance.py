"""
Unit tests for Phase D2: Feature Importance and Ablation.

Verifies:
1. D2 results artifact exists and is valid JSON.
2. Coefficients for both Model A and Model B are recorded.
3. Permutation importance values are populated and non-empty.
4. Ablation results verify that key feature families were evaluated.
"""
from pathlib import Path
import json
import pytest


@pytest.fixture
def d2_results():
    results_path = Path("ml/reports/phase_d2_feature_importance.json")
    assert results_path.exists(), f"Missing D2 results at {results_path}"
    with open(results_path, "r", encoding="utf-8") as f:
        return json.load(f)


def test_d2_coefficients_structure(d2_results):
    assert "coefficients_contract_a" in d2_results
    assert "coefficients_contract_b" in d2_results

    coefs_a = d2_results["coefficients_contract_a"]
    coefs_b = d2_results["coefficients_contract_b"]

    assert len(coefs_a["features"]) == 93
    assert len(coefs_b["features"]) == 10

    # Verify top risk drivers exist
    assert len(coefs_a["top_positive_risk_drivers"]) > 0
    assert len(coefs_a["top_negative_risk_drivers"]) > 0


def test_d2_permutation_importance(d2_results):
    assert "permutation_importance_contract_a" in d2_results
    assert "permutation_importance_contract_b" in d2_results

    perm_b = d2_results["permutation_importance_contract_b"]
    assert len(perm_b["features"]) == 10

    # Verify amount is the top importance driver in Contract B
    top_feature = perm_b["top_important_features"][0]["feature"]
    assert top_feature == "amount"


def test_d2_ablation_experiments(d2_results):
    assert "ablation_experiments" in d2_results
    ablations = d2_results["ablation_experiments"]

    expected_keys = [
        "full_contract_a",
        "ablate_merchant_identities",
        "ablate_demographics",
        "ablate_graph_features",
        "ablate_merchant_category",
        "bridge_contract_b_plus_category",
    ]
    for k in expected_keys:
        assert k in ablations, f"Missing ablation key: {k}"
        assert ablations[k]["pr_auc"] > 0.60
        assert ablations[k]["roc_auc"] > 0.90
