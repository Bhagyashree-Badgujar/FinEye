import asyncio
import os
import sys
import unittest
import uuid
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.ml.base import ModelRegistry
from app.ml.rules_engine import BaselineRiskModel
from app.ml.ai_summary import generate_deterministic_ai_investigation_summary
from app.models.model_version import ModelVersion
from app.models.risk_prediction import RiskPrediction
from app.models.transaction import Transaction
from app.models.transaction_feature import TransactionFeature
from app.models.user import User
from app.services.ml_service import map_score_to_risk_level, score_transaction


class TestPhase4MLModule(unittest.TestCase):

    def setUp(self):
        ModelRegistry.clear()

    def test_model_registry_caching(self):
        model = BaselineRiskModel()
        ver_id = str(uuid.uuid4())
        self.assertIsNone(ModelRegistry.get_model(ver_id))

        ModelRegistry.register_model(ver_id, model)
        self.assertEqual(ModelRegistry.get_model(ver_id), model)

        ModelRegistry.unload_model(ver_id)
        self.assertIsNone(ModelRegistry.get_model(ver_id))

    def test_risk_score_and_explanation_generation(self):
        model = BaselineRiskModel(threshold=0.65)
        # Features with extreme deviation, new device, velocity spike
        features = {
            "amount_deviation_ratio": 6.5,
            "customer_transaction_count_24h": 12,
            "new_device": True,
            "new_location": True,
            "new_beneficiary": True,
            "transaction_hour": 3,
            "account_age_days": 3,
        }
        score, pred, explanation = model.predict_risk(features)

        self.assertGreater(score, 0.80)
        self.assertEqual(pred, "FRAUD")
        self.assertIn("risk_drivers", explanation)
        self.assertGreaterEqual(len(explanation["risk_drivers"]), 4)

    def test_map_score_to_risk_level(self):
        self.assertEqual(map_score_to_risk_level(0.15), "LOW")
        self.assertEqual(map_score_to_risk_level(0.45), "MEDIUM")
        self.assertEqual(map_score_to_risk_level(0.75), "HIGH")
        self.assertEqual(map_score_to_risk_level(0.92), "CRITICAL")

    def test_ai_summary_structured_evidence(self):
        tx_data = {
            "amount": "15000.00",
            "currency": "USD",
            "channel": "MOBILE_APP",
            "transaction_type": "WIRE",
        }
        feature_data = {
            "amount_deviation_ratio": 5.2,
            "new_device": True,
            "new_beneficiary": True,
        }
        pred_data = {
            "risk_score": 0.88,
            "risk_level": "CRITICAL",
            "prediction": "FRAUD",
        }
        summary = generate_deterministic_ai_investigation_summary(
            investigation_id="INV-001",
            transaction_data=tx_data,
            feature_data=feature_data,
            prediction_data=pred_data,
        )

        self.assertFalse(summary["is_llm_generated"])
        self.assertEqual(summary["summary_engine"], "DETERMINISTIC_EVIDENCE_SYNTHESIS_V1")
        self.assertEqual(summary["risk_level"], "CRITICAL")
        self.assertIn("15000.00", summary["executive_summary"])
        self.assertIn("hold", summary["suggested_next_steps"].lower())

    def test_prediction_idempotency_returns_cached_prediction(self):
        tx_id = uuid.uuid4()
        mv_id = uuid.uuid4()
        user = User(id=uuid.uuid4(), company_id="ANL001")

        mock_tx = Transaction(id=tx_id, transaction_reference="TX-1")
        mock_tx.features = TransactionFeature(
            transaction_id=tx_id,
            customer_transaction_count_24h=1,
            customer_transaction_count_7d=3,
            customer_amount_total_24h=Decimal("50.00"),
            new_beneficiary=False,
            new_device=False,
            new_location=False,
            transaction_hour=14,
            is_weekend=False,
            account_age_days=180,
        )

        mock_mv = ModelVersion(id=mv_id, version="v1.0.0", is_active=True, artifact_path="local")

        existing_pred = RiskPrediction(
            id=uuid.uuid4(),
            transaction_id=tx_id,
            model_version_id=mv_id,
            risk_score=Decimal("0.12000"),
            risk_level="LOW",
            prediction="LEGITIMATE",
            threshold_used=Decimal("0.65000"),
        )

        mock_db = AsyncMock()
        # Side effects: 1. tx lookup, 2. active model version lookup, 3. existing prediction lookup
        res1 = MagicMock()
        res1.scalar_one_or_none.return_value = mock_tx
        res2 = MagicMock()
        res2.scalar_one_or_none.return_value = mock_mv
        res3 = MagicMock()
        res3.scalar_one_or_none.return_value = existing_pred

        mock_db.execute.side_effect = [res1, res2, res3]

        # Call without force_rescore
        result = asyncio.run(
            score_transaction(
                db=mock_db,
                transaction_id=tx_id,
                user=user,
                force_rescore=False,
            )
        )
        self.assertEqual(result.id, existing_pred.id)
        self.assertEqual(result.risk_level, "LOW")


if __name__ == "__main__":
    unittest.main()
