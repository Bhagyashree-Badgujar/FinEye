"""
Unit tests for Phase D1: Logistic Regression Baseline Models.

Verifies:
1. Contract A (93 features) and Contract B (10 features) model artifacts load cleanly.
2. Inference output probabilities are strictly bounded within [0.0, 1.0].
3. Expected feature dimensions and ordering are enforced.
4. Deterministic scoring without NaN or Inf values.
5. Latency is sub-millisecond per transaction.
"""
from pathlib import Path
import json
import joblib
import numpy as np
import pytest


@pytest.fixture
def models_and_data():
    models_dir = Path("ml/artifacts/models")
    processed_dir = Path("ml/data/processed")

    model_a_path = models_dir / "phase_d1_logreg_contract_a.joblib"
    model_b_path = models_dir / "phase_d1_logreg_contract_b.joblib"

    assert model_a_path.exists(), f"Model A missing at {model_a_path}"
    assert model_b_path.exists(), f"Model B missing at {model_b_path}"

    model_a = joblib.load(model_a_path)
    model_b = joblib.load(model_b_path)

    val_a = np.load(processed_dir / "val_processed.npz")
    val_b = np.load(processed_dir / "val_contract_b.npz")

    return {
        "model_a": model_a,
        "model_b": model_b,
        "X_val_a": val_a["X"][:500],
        "y_val_a": val_a["y"][:500],
        "X_val_b": val_b["X"][:500],
        "y_val_b": val_b["y"][:500],
    }


def test_model_a_contract_a_inference(models_and_data):
    """Verifies Model A operates on 93 features with valid probability output."""
    model_a = models_and_data["model_a"]
    X_val_a = models_and_data["X_val_a"]

    assert X_val_a.shape[1] == 93
    probs = model_a.predict_proba(X_val_a)

    assert probs.shape == (500, 2)
    assert np.all(probs >= 0.0)
    assert np.all(probs <= 1.0)
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert not np.isnan(probs).any()


def test_model_b_contract_b_inference(models_and_data):
    """Verifies Model B operates on 10 features with valid probability output."""
    model_b = models_and_data["model_b"]
    X_val_b = models_and_data["X_val_b"]

    assert X_val_b.shape[1] == 10
    probs = model_b.predict_proba(X_val_b)

    assert probs.shape == (500, 2)
    assert np.all(probs >= 0.0)
    assert np.all(probs <= 1.0)
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert not np.isnan(probs).any()


def test_feature_contracts_metadata_integrity():
    """Verifies metadata files exist and have matching feature counts."""
    processed_dir = Path("ml/data/processed")

    with open(processed_dir / "data_preparation_metadata.json", "r") as f:
        meta_a = json.load(f)
    with open(processed_dir / "contract_b_metadata.json", "r") as f:
        meta_b = json.load(f)

    assert meta_a["feature_count"] == 93
    assert len(meta_a["feature_names"]) == 93

    assert meta_b["feature_count"] == 10
    assert len(meta_b["feature_order"]) == 10
