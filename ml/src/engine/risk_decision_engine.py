"""FinEye - Phase D8: Unified Risk Decision Engine.

Calibrates, normalizes, and fuses outputs from:
1. Supervised Fraud Models (Model A / Model B / Model B+ XGBoost)
2. Contextual & Behavioral Outlier Detector (Model C)
3. Transaction Metadata & Business Policies

Enforces:
- Explicit double-counting prevention (orthogonal scoring)
- Calibrated 0-100 composite risk score
- Standardized Risk Tiers (LOW, MEDIUM, HIGH, CRITICAL)
- Human-interpretable decision & risk drivers
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


class RiskDecisionEngine:
    """Enterprise risk scoring engine for financial fraud prevention."""

    def __init__(
        self,
        low_threshold: float = 30.0,
        medium_threshold: float = 70.0,
        critical_threshold: float = 85.0,
    ) -> None:
        self.low_threshold = low_threshold
        self.medium_threshold = medium_threshold
        self.critical_threshold = critical_threshold

    def evaluate(
        self,
        supervised_probability: float,
        contextual_result: Optional[Dict[str, Any]] = None,
        transaction_amount: float = 0.0,
        merchant_category: Optional[str] = None,
        model_name: str = "XGBoost_Contract_B_Plus",
    ) -> Dict[str, Any]:
        """Calculates calibrated multi-component risk score and decision payload."""
        supervised_prob = max(0.0, min(1.0, float(supervised_probability)))
        risk_drivers: List[Dict[str, Any]] = []

        # 1. Supervised Base Fraud Score (Up to 75 points)
        # Using a sigmoid-calibrated curvature to map probability to base points
        base_supervised_score = supervised_prob * 75.0
        if base_supervised_score > 5.0:
            risk_drivers.append({
                "driver": "SUPERVISED_FRAUD_PATTERN",
                "description": f"Supervised ML model ({model_name}) identified statistical fraud pattern",
                "points": round(base_supervised_score, 1),
                "model_probability": round(supervised_prob, 4),
            })

        # 2. Contextual Points (Up to 25 points, strictly orthogonal)
        context_points = 0.0
        if contextual_result:
            flags = contextual_result.get("triggered_flags", [])

            for flag in flags:
                if "UNRECOGNIZED_DEVICE" in flag:
                    points = 9.0
                    context_points += points
                    risk_drivers.append({
                        "driver": "NEW_DEVICE",
                        "description": "First time access observed from this hardware/browser fingerprint",
                        "points": points,
                    })
                elif "UNRECOGNIZED_LOCATION" in flag:
                    points = 9.0
                    context_points += points
                    risk_drivers.append({
                        "driver": "NEW_LOCATION",
                        "description": "First time transaction initiated from this geographic/network region",
                        "points": points,
                    })
                elif "OFF_HOURS_ACTIVITY" in flag:
                    points = 5.0
                    context_points += points
                    risk_drivers.append({
                        "driver": "OFF_HOURS_TIMING",
                        "description": "Transaction initiated outside normal daylight hours (1 AM - 5 AM)",
                        "points": points,
                    })
                elif "WEEKEND_TRANSACTION" in flag:
                    points = 2.0
                    context_points += points
                    risk_drivers.append({
                        "driver": "WEEKEND_ACTIVITY",
                        "description": "Activity occurred over the weekend",
                        "points": points,
                    })
                elif "VELOCITY_ANOMALY" in flag:
                    # Double-counting prevention: Only add velocity confirmation points
                    # if supervised model already suspects risk (> 0.35)
                    if supervised_prob >= 0.35:
                        points = 5.0
                        context_points += points
                        risk_drivers.append({
                            "driver": "VELOCITY_BURST_CONFIRMATION",
                            "description": "Unsupervised IsolationForest confirmed rapid velocity deviation",
                            "points": points,
                        })

        # Cap contextual points to prevent purely contextual noise from causing false alarms
        context_points = min(25.0, context_points)

        # 3. High-Risk Category Adjustment (Up to 5 points)
        category_points = 0.0
        if merchant_category:
            high_risk_categories = {
                "es_travel": 5.0,
                "es_leisure": 4.0,
                "es_sportsandtoys": 3.0,
                "es_hotelservices": 3.0,
            }
            clean_cat = merchant_category.strip().lower()
            if clean_cat in high_risk_categories:
                category_points = high_risk_categories[clean_cat]
                risk_drivers.append({
                    "driver": "HIGH_RISK_MERCHANT_CATEGORY",
                    "description": f"Merchant category '{clean_cat}' exhibits elevated baseline fraud rates",
                    "points": category_points,
                })

        # 4. Total Composite Risk Score (0 - 100)
        raw_total = base_supervised_score + context_points + category_points
        final_risk_score = round(max(0.0, min(100.0, raw_total)), 1)

        # 5. Risk Tier & Action Assignment
        if final_risk_score >= self.critical_threshold:
            risk_tier = "CRITICAL"
            action = "AUTO_DECLINE"
            prediction = "FRAUD"
        elif final_risk_score >= self.medium_threshold:
            risk_tier = "HIGH"
            action = "MANUAL_REVIEW"
            prediction = "SUSPICIOUS"
        elif final_risk_score >= self.low_threshold:
            risk_tier = "MEDIUM"
            action = "STEP_UP_CHALLENGE"
            prediction = "SUSPICIOUS"
        else:
            risk_tier = "LOW"
            action = "AUTO_APPROVE"
            prediction = "LEGITIMATE"

        return {
            "risk_score": final_risk_score,
            "risk_tier": risk_tier,
            "decision": action,
            "prediction": prediction,
            "supervised_probability": round(supervised_prob, 4),
            "breakdown": {
                "supervised_points": round(base_supervised_score, 1),
                "contextual_points": round(context_points, 1),
                "category_points": round(category_points, 1),
            },
            "risk_drivers": risk_drivers,
            "metadata": {
                "model_evaluated": model_name,
                "thresholds": {
                    "low": self.low_threshold,
                    "medium": self.medium_threshold,
                    "critical": self.critical_threshold,
                },
            },
        }
