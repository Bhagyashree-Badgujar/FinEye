import asyncio
import os
import sys
import unittest
import uuid
from unittest.mock import AsyncMock, MagicMock

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fastapi import HTTPException
from pydantic import ValidationError

from app.models.customer_notification import CustomerNotification
from app.models.role import Role
from app.models.user import User
from app.schemas.notification import CustomerNotificationStatusUpdate
from app.services.notification_service import update_notification_status


class TestPhase5BNotifications(unittest.TestCase):

    def test_notification_status_schema(self):
        # Valid statuses
        for valid_status in ["PENDING_DELIVERY", "LOGGED", "DISPATCHED", "FAILED", "CANCELLED"]:
            schema = CustomerNotificationStatusUpdate(status=valid_status)
            self.assertEqual(schema.status, valid_status)

        # Invalid status
        with self.assertRaises(ValidationError):
            CustomerNotificationStatusUpdate(status="INVALID_STATUS")

    def test_analyst_cannot_update_notification_status(self):
        analyst_role = Role(id=1, name="ANALYST")
        analyst_user = User(id=uuid.uuid4(), company_id="ANL001", role=analyst_role)

        mock_db = AsyncMock()
        payload = CustomerNotificationStatusUpdate(status="LOGGED")

        with self.assertRaises(HTTPException) as ctx:
            asyncio.run(
                update_notification_status(
                    db=mock_db,
                    notification_id=uuid.uuid4(),
                    payload=payload,
                    user=analyst_user,
                )
            )
        self.assertEqual(ctx.exception.status_code, 403)
        self.assertIn("only senior analysts and admins", ctx.exception.detail.lower())

    def test_senior_analyst_updates_notification_status(self):
        senior_role = Role(id=2, name="SENIOR_ANALYST")
        senior_user = User(id=uuid.uuid4(), company_id="SAN001", role=senior_role)

        notif = CustomerNotification(
            id=uuid.uuid4(),
            customer_id=uuid.uuid4(),
            account_action_id=uuid.uuid4(),
            notification_type="ACCOUNT_STATUS_UPDATE",
            channel="SYSTEM",
            status="PENDING_DELIVERY",
            message="Notice of account restriction",
        )

        mock_db = AsyncMock()
        mock_res = MagicMock()
        mock_res.scalar_one_or_none.return_value = notif
        mock_db.execute.return_value = mock_res

        payload = CustomerNotificationStatusUpdate(status="LOGGED")
        updated = asyncio.run(
            update_notification_status(
                db=mock_db,
                notification_id=notif.id,
                payload=payload,
                user=senior_user,
            )
        )

        self.assertEqual(updated.status, "LOGGED")
        self.assertIsNotNone(updated.sent_at)


if __name__ == "__main__":
    unittest.main()
