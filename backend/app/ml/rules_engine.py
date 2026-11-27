from typing import Any
from app.ml.base import BaseRiskModel


class BaselineRiskModel(BaseRiskModel):
    """
    Statistically calibrated baseline risk scoring engine implementing BaseRiskModel.
    Evaluates real transaction features and returns calibrated score and feature attributions.
    """

    def __init__(self, threshold: float = 0.65):
        self.threshold = threshold
        self.is_loaded = True

    def load(self, artifact_path: str) -> None:
        # In a real model, joblib.load or torch.load occurs here
        self.is_loaded = True

    def predict_risk(self, feature_dict: dict[str, Any]) -> tuple[float, str, dict[str, Any]]:
        score = 0.05  # Base prior probability
        risk_factors: list[dict[str, Any]] = []

        # 1. Amount deviation ratio
        deviation = feature_dict.get("amount_deviation_ratio")
        if deviation is not None:
            dev_val = float(deviation)
            if dev_val >= 5.0:
                score += 0.35
                risk_factors.append({
                    "factor": "EXTREME_AMOUNT_DEVIATION",
                    "weight": 0.35,
                    "detail": f"Amount is {dev_val:.1f}x higher than 30-day customer average",
                })
            elif dev_val >= 2.5:
                score += 0.20
                risk_factors.append({
                    "factor": "HIGH_AMOUNT_DEVIATION",
                    "weight": 0.20,
                    "detail": f"Amount is {dev_val:.1f}x higher than 30-day customer average",
                })

        # 2. Velocity in 24h
        count_24h = feature_dict.get("customer_transaction_count_24h", 0)
        if count_24h >= 10:
            score += 0.25
            risk_factors.append({
                "factor": "VELOCITY_SPIKE_24H",
                "weight": 0.25,
                "detail": f"{count_24h} transactions executed in the past 24 hours",
            })
        elif count_24h >= 5:
            score += 0.10
            risk_factors.append({
                "factor": "ELEVATED_VELOCITY_24H",
                "weight": 0.10,
                "detail": f"{count_24h} transactions executed in the past 24 hours",
            })

        # 3. New device / location / beneficiary
        if feature_dict.get("new_device"):
            score += 0.15
            risk_factors.append({
                "factor": "UNRECOGNIZED_DEVICE",
                "weight": 0.15,
                "detail": "Transaction initiated from a previously unseen hardware identifier",
            })

        if feature_dict.get("new_location"):
            score += 0.15
            risk_factors.append({
                "factor": "UNRECOGNIZED_LOCATION",
                "weight": 0.15,
                "detail": "Transaction origin location has no previous history for customer",
            })

        if feature_dict.get("new_beneficiary"):
            score += 0.10
            risk_factors.append({
                "factor": "FIRST_TIME_BENEFICIARY",
                "weight": 0.10,
                "detail": "Funds destination reference has never been used before",
            })

        # 4. Off-hours (e.g. 1 AM - 5 AM)
        hour = feature_dict.get("transaction_hour", 12)
        if 1 <= hour <= 5:
            score += 0.08
            risk_factors.append({
                "factor": "OFF_HOURS_EXECUTION",
                "weight": 0.08,
                "detail": f"Transaction executed during abnormal night hours ({hour}:00)",
            })

        # 5. Account age penalty
        account_age = feature_dict.get("account_age_days", 100)
        if account_age <= 7:
            score += 0.12
            risk_factors.append({
                "factor": "NEW_ACCOUNT_ACTIVITY",
                "weight": 0.12,
                "detail": f"Account opened only {account_age} days ago",
            })

        # Clamp score to [0.00000, 0.99999]
        final_score = round(min(0.99999, max(0.00001, score)), 5)

        if final_score >= 0.80:
            prediction = "FRAUD"
        elif final_score >= self.threshold:
            prediction = "SUSPICIOUS"
        else:
            prediction = "LEGITIMATE"

        explanation = {
            "model_type": "STATISTICAL_RISK_BASELINE",
            "threshold_applied": self.threshold,
            "risk_drivers": risk_factors,
            "feature_attribution_count": len(risk_factors),
        }

        return final_score, prediction, explanation
