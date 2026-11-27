import asyncio
import os
import sys
import unittest
import uuid
from datetime import datetime, timedelta
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fastapi import HTTPException
from pydantic import ValidationError

from app.schemas.transaction import TransactionCreate, TransactionRead
from app.schemas.alert import AlertAssign, AlertStatusUpdate
from app.models.customer import Customer
from app.models.transaction import Transaction
from app.models.role import Role
from app.models.user import User
from app.models.alert import Alert
from app.services import transaction_service, alert_service, feature_service


class TestPhase3BusinessLogic(unittest.TestCase):

    def test_transaction_schema_validation(self):
        # Valid transaction
        tx = TransactionCreate(
            transaction_reference="REF-100",
            customer_id=uuid.uuid4(),
            transaction_type="WIRE",
            amount=Decimal("150.50"),
            channel="WEB",
        )
        self.assertEqual(tx.amount, Decimal("150.50"))

        # Negative amount raises ValidationError
        with self.assertRaises(ValidationError):
            TransactionCreate(
                transaction_reference="REF-101",
                customer_id=uuid.uuid4(),
                transaction_type="WIRE",
                amount=Decimal("-10.00"),
                channel="WEB",
            )

        # Zero amount raises ValidationError
        with self.assertRaises(ValidationError):
            TransactionCreate(
                transaction_reference="REF-102",
                customer_id=uuid.uuid4(),
                transaction_type="WIRE",
                amount=Decimal("0.00"),
                channel="WEB",
            )

    def test_duplicate_transaction_ingestion_blocked(self):
        cust_id = uuid.uuid4()
        user = User(id=uuid.uuid4(), company_id="ANL001")
        customer = Customer(id=cust_id, customer_reference="C-1", account_opened_at=datetime.utcnow())

        mock_db = AsyncMock()
        # Mock customer lookup found
        mock_cust_res = MagicMock()
        mock_cust_res.scalar_one_or_none.return_value = customer
        # Mock duplicate check found existing ID
        mock_dup_res = MagicMock()
        mock_dup_res.scalar_one_or_none.return_value = uuid.uuid4()

        mock_db.execute.side_effect = [mock_cust_res, mock_dup_res]

        payload = TransactionCreate(
            transaction_reference="DUPLICATE_REF",
            customer_id=cust_id,
            transaction_type="WIRE",
            amount=Decimal("500.00"),
            channel="MOBILE",
        )

        with self.assertRaises(HTTPException) as ctx:
            asyncio.run(transaction_service.ingest_transaction(mock_db, payload, user))
        self.assertEqual(ctx.exception.status_code, 409)
        self.assertIn("already exists", ctx.exception.detail.lower())

    def test_nonexistent_customer_ingestion_blocked(self):
        user = User(id=uuid.uuid4(), company_id="ANL001")
        mock_db = AsyncMock()
        mock_cust_res = MagicMock()
        mock_cust_res.scalar_one_or_none.return_value = None  # Customer not found
        mock_db.execute.return_value = mock_cust_res

        payload = TransactionCreate(
            transaction_reference="TX-NEW",
            customer_id=uuid.uuid4(),
            transaction_type="CARD",
            amount=Decimal("100.00"),
            channel="POS",
        )

        with self.assertRaises(HTTPException) as ctx:
            asyncio.run(transaction_service.ingest_transaction(mock_db, payload, user))
        self.assertEqual(ctx.exception.status_code, 404)

    def test_alert_assign_analyst_cannot_assign_to_other_analyst(self):
        analyst_role = Role(id=1, name="ANALYST")
        user1 = User(id=uuid.uuid4(), company_id="ANL001", role=analyst_role)
        other_user_id = uuid.uuid4()

        mock_db = AsyncMock()
        payload = AlertAssign(assigned_to=other_user_id)

        with self.assertRaises(HTTPException) as ctx:
            asyncio.run(
                alert_service.assign_alert(
                    db=mock_db,
                    alert_id=uuid.uuid4(),
                    payload=payload,
                    user=user1,
                )
            )
        self.assertEqual(ctx.exception.status_code, 403)
    def test_feature_lookback_strict_cutoff_and_empty_history(self):
        # Test empty history
        cust_id = uuid.uuid4()
        now = datetime(2026, 10, 14, 12, 0, 0)
        customer = Customer(
            id=cust_id,
            customer_reference="C-EMPTY",
            account_opened_at=now - timedelta(days=10),
        )
        current_tx = Transaction(
            id=uuid.uuid4(),
            customer_id=cust_id,
            amount=Decimal("200.00"),
            transaction_timestamp=now,
            beneficiary_reference="BEN-1",
            device_id="DEV-1",
            country="US",
        )

        mock_db = AsyncMock()
        # Mock responses: 1) 24h count & sum, 2) 7d count, 3) 30d avg (None), 4) past ben (None), 5) past dev (None), 6) past loc (None)
        res_24h = MagicMock()
        res_24h.one.return_value = (0, 0)

        res_7d = MagicMock()
        res_7d.scalar.return_value = 0

        res_30d = MagicMock()
        res_30d.scalar.return_value = None

        res_ben = MagicMock()
        res_ben.scalar_one_or_none.return_value = None

        res_dev = MagicMock()
        res_dev.scalar_one_or_none.return_value = None

        res_loc = MagicMock()
        res_loc.scalar_one_or_none.return_value = None

        mock_db.execute.side_effect = [res_24h, res_7d, res_30d, res_ben, res_dev, res_loc]

        feature = asyncio.run(feature_service.compute_transaction_features(mock_db, current_tx, customer))

        self.assertEqual(feature.customer_transaction_count_24h, 0)
        self.assertEqual(feature.customer_transaction_count_7d, 0)
        self.assertIsNone(feature.customer_average_amount_30d)
        self.assertIsNone(feature.amount_deviation_ratio)
        self.assertTrue(feature.new_beneficiary)
        self.assertTrue(feature.new_device)
        self.assertTrue(feature.new_location)
        self.assertEqual(feature.account_age_days, 10)

    def test_feature_zero_average_safe_handling(self):
        cust_id = uuid.uuid4()
        now = datetime(2026, 10, 14, 12, 0, 0)
        customer = Customer(
            id=cust_id,
            customer_reference="C-ZERO",
            account_opened_at=now - timedelta(days=30),
        )
        current_tx = Transaction(
            id=uuid.uuid4(),
            customer_id=cust_id,
            amount=Decimal("150.00"),
            transaction_timestamp=now,
            beneficiary_reference=None,
            device_id=None,
            country=None,
        )

        mock_db = AsyncMock()
        res_24h = MagicMock()
        res_24h.one.return_value = (1, 0)

        res_7d = MagicMock()
        res_7d.scalar.return_value = 1

        res_30d = MagicMock()
        res_30d.scalar.return_value = 0.0  # Average is 0.0

        mock_db.execute.side_effect = [res_24h, res_7d, res_30d]

        feature = asyncio.run(feature_service.compute_transaction_features(mock_db, current_tx, customer))

        # Deviation ratio must be safely None when average is zero
        self.assertIsNone(feature.amount_deviation_ratio)
        self.assertEqual(feature.customer_average_amount_30d, Decimal("0.00"))


if __name__ == "__main__":
    unittest.main()

