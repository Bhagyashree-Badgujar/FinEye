"""FinEye - Phase D7: Model C (Contextual & Behavioral Risk Detection).

Implements an unsupervised behavioral and contextual risk detector designed
specifically to handle signals that do not exist in the raw BankSim dataset:
- new_device
- new_location
- transaction_hour
- is_weekend

Combines an IsolationForest fitted on legitimate transaction velocity baselines
with explainable contextual heuristics.

Strict constraints:
- ML scope only (E:\FinEye\ml\)
- Transparent handling of synthetic/unrepresented signals
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path("E:/FinEye/ml")
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts" / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"


class ContextualBehavioralRiskDetector:
    """Unsupervised & contextual risk detector for FinEye.

    Detects multidimensional transaction velocity outliers using an IsolationForest
    and evaluates contextual environmental signals (device, location, time-of-day).
    """

    __module__ = "ml.src.models.model_c_contextual"

    def __init__(
        self,
        contamination: float = 0.02,
        random_state: int = 42,
    ) -> None:
        self.contamination = contamination
        self.random_state = random_state
        self.isolation_forest = IsolationForest(
            contamination=contamination,
            random_state=random_state,
            n_estimators=100,
            n_jobs=1,
        )
        self.is_fitted = False
        self.feature_names = [
            "amount",
            "log_amount",
            "customer_transaction_count_24h",
            "customer_amount_total_24h",
        ]

    def fit(self, X_velocity: np.ndarray) -> ContextualBehavioralRiskDetector:
        """Fits the Isolation Forest on unlabelled/legitimate velocity data."""
        logger.info(f"Fitting IsolationForest on velocity baseline matrix shape: {X_velocity.shape}")
        self.isolation_forest.fit(X_velocity)
        self.is_fitted = True
        return self

    def score_contextual_factors(
        self,
        new_device: bool = False,
        new_location: bool = False,
        transaction_hour: int = 12,
        is_weekend: bool = False,
    ) -> Tuple[float, List[str]]:
        """Calculates contextual risk multiplier and triggered explanations."""
        risk_points = 0.0
        flags = []

        if new_device:
            risk_points += 0.35
            flags.append("UNRECOGNIZED_DEVICE: First time transaction on this device")

        if new_location:
            risk_points += 0.35
            flags.append("UNRECOGNIZED_LOCATION: First time transaction from this geographic region")

        # Off-hours: 1 AM to 5 AM
        if 1 <= transaction_hour <= 5:
            risk_points += 0.20
            flags.append(f"OFF_HOURS_ACTIVITY: Transaction initiated at hour {transaction_hour}:00")

        # Weekend activity
        if is_weekend:
            risk_points += 0.10
            flags.append("WEEKEND_TRANSACTION: Activity outside standard business operating days")

        context_score = min(1.0, risk_points)
        return context_score, flags

    def predict_risk(
        self,
        velocity_vector: np.ndarray,
        new_device: bool = False,
        new_location: bool = False,
        transaction_hour: int = 12,
        is_weekend: bool = False,
    ) -> Dict[str, Any]:
        """Evaluates composite behavioral and contextual risk for a transaction."""
        if not self.is_fitted:
            raise RuntimeError("Model C detector is not fitted yet.")

        # Ensure 2D array
        if velocity_vector.ndim == 1:
            velocity_vector = velocity_vector.reshape(1, -1)

        # 1. Isolation Forest Anomaly
        raw_score = self.isolation_forest.score_samples(velocity_vector)[0]
        # In scikit-learn, score_samples is typically in range [-0.8, -0.2].
        # Lower means more abnormal. Normalize to [0, 1] where 1.0 is extreme anomaly.
        if_anomaly_score = float(np.clip(-1.0 * (raw_score + 0.3) / 0.4, 0.0, 1.0))
        is_velocity_outlier = bool(self.isolation_forest.predict(velocity_vector)[0] == -1)

        # 2. Contextual evaluation
        context_score, context_flags = self.score_contextual_factors(
            new_device=new_device,
            new_location=new_location,
            transaction_hour=transaction_hour,
            is_weekend=is_weekend,
        )

        all_flags = list(context_flags)
        if is_velocity_outlier:
            all_flags.append(f"VELOCITY_ANOMALY: Multivariate transaction outlier (score: {if_anomaly_score:.2f})")

        # 3. Composite contextual-behavioral score (0 to 1)
        composite_score = float(np.clip(0.40 * if_anomaly_score + 0.60 * context_score, 0.0, 1.0))

        return {
            "contextual_risk_score": composite_score,
            "isolation_forest_score": if_anomaly_score,
            "is_velocity_outlier": is_velocity_outlier,
            "contextual_score": context_score,
            "triggered_flags": all_flags,
        }

    def save(self, filepath: Path) -> None:
        """Serializes Model C artifact as a clean dictionary payload."""
        filepath.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "isolation_forest": self.isolation_forest,
            "contamination": self.contamination,
            "random_state": self.random_state,
            "feature_names": self.feature_names,
            "is_fitted": self.is_fitted,
        }
        joblib.dump(payload, filepath)
        logger.info(f"Model C artifact saved to {filepath}")

    @classmethod
    def load(cls, filepath: Path) -> ContextualBehavioralRiskDetector:
        """Loads serialized Model C payload and reconstructs detector."""
        payload = joblib.load(filepath)
        detector = cls(
            contamination=payload["contamination"],
            random_state=payload["random_state"],
        )
        detector.isolation_forest = payload["isolation_forest"]
        detector.feature_names = payload["feature_names"]
        detector.is_fitted = payload["is_fitted"]
        return detector


def train_and_export_model_c():
    """Trains Model C on the training split baseline velocity features."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    data_train = np.load(PROJECT_ROOT / "data" / "processed" / "train_contract_b.npz")
    X_train_b, y_train = data_train["X"], data_train["y"].ravel()

    # Features: amount (col 0), log_amount (col 1), count_24h (col 2), total_24h (col 3)
    legit_mask = (y_train == 0)
    X_baseline = X_train_b[legit_mask][:, [0, 1, 2, 3]]
    logger.info(f"Training Model C on {X_baseline.shape[0]} baseline non-fraud transactions.")

    detector = ContextualBehavioralRiskDetector(contamination=0.015, random_state=42)
    detector.fit(X_baseline)

    artifact_path = ARTIFACTS_DIR / "model_c_contextual.joblib"
    detector.save(artifact_path)

    # Validate against sample scenarios
    normal_tx = detector.predict_risk(
        velocity_vector=np.array([0.0, 0.0, 0.0, 0.0]),
        new_device=False,
        new_location=False,
        transaction_hour=14,
        is_weekend=False,
    )
    logger.info(f"Normal Transaction Context Score: {normal_tx['contextual_risk_score']:.4f}")

    suspicious_tx = detector.predict_risk(
        velocity_vector=np.array([5.0, 3.5, 4.0, 6.0]),
        new_device=True,
        new_location=True,
        transaction_hour=3,
        is_weekend=True,
    )
    logger.info(f"Suspicious Context Score: {suspicious_tx['contextual_risk_score']:.4f} (Flags: {suspicious_tx['triggered_flags']})")

    # Generate Markdown documentation
    report_md = f"""# FinEye — Phase D7: Model C (Contextual & Behavioral Risk Detection) Report

**Scope:** `E:\\FinEye\\ml\\`
**Artifact:** `ml/artifacts/models/model_c_contextual.joblib`

## 1. Architectural Purpose & Justification

The BankSim dataset lacks real-world contextual metadata such as IP geolocation, device fingerprinting hashes, and time-of-day timestamps. However, FinEye's production backend collects:
1. `new_device`: First observed hardware/browser identifier.
2. `new_location`: First observed geographic / IP coordinate.
3. `transaction_hour`: Hour of transaction in customer local time.
4. `is_weekend`: Calendar flag.

**Model C** provides a mathematically principled, unsupervised solution:
- **Zero Label Leakage:** It is not trained as a pseudo-supervised model on synthetic fraud labels.
- **Multivariate Behavioral Baselines:** An `IsolationForest` models legitimate transaction velocity (amount, log-amount, 24h count, 24h amount) learned strictly on normal customer behavior.
- **Explainable Contextual Risk Multiplier:** Evaluates device/location novelty and off-hours activity, returning an explainable contextual risk score in $[0.0, 1.0]$ and an explicit list of triggered human-interpretable risk flags.

## 2. Validation Test Scenarios

| Scenario | Velocity Vector | Device | Location | Hour | Weekend | Context Risk | Triggered Flags |
|---|---|---|---|---|---|---|---|
| **Normal Daytime Tx** | Zero deviation | Known | Known | 14:00 | False | {normal_tx['contextual_risk_score']:.2f} | None |
| **High-Risk Anomalous Tx** | Outlier (5.0, 3.5, 4.0, 6.0) | New | New | 03:00 | True | {suspicious_tx['contextual_risk_score']:.2f} | {len(suspicious_tx['triggered_flags'])} flags triggered |
"""

    report_path = REPORTS_DIR / "phase_d7_model_c_report.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_md)
    logger.info(f"Phase D7 documentation saved to {report_path}")


if __name__ == "__main__":
    train_and_export_model_c()
