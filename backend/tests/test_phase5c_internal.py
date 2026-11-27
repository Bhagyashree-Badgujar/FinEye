import asyncio
import os
import sys
import unittest
import uuid
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fastapi import HTTPException

from app.models.role import Role
from app.models.user import User
from app.schemas.admin import UserRoleUpdate, UserStatusUpdate
from app.services import admin_service, analytics_service


class TestPhase5CAdminAndAnalytics(unittest.TestCase):

    def test_last_active_admin_deactivation_blocked(self):
        admin_role = Role(id=3, name="ADMIN_MANAGER")
        admin_user = User(
            id=uuid.uuid4(),
            company_id="ADM001",
            full_name="Sole Admin",
            role=admin_role,
            role_id=3,
            is_active=True,
        )

        mock_db = AsyncMock()
        # Mock 1: get_user_admin returns admin_user
        res_user = MagicMock()
        res_user.scalar_one_or_none.return_value = admin_user

        # Mock 2: count_active_admins query 1 (admin role lookup)
        res_role = MagicMock()
        res_role.scalar_one_or_none.return_value = 3

        # Mock 3: count_active_admins query 2 (count active admins returns 1)
        res_count = MagicMock()
        res_count.scalar.return_value = 1

        mock_db.execute.side_effect = [res_user, res_role, res_count]

        payload = UserStatusUpdate(is_active=False)

        with self.assertRaises(HTTPException) as ctx:
            asyncio.run(
                admin_service.update_user_status(
                    db=mock_db,
                    user_id=admin_user.id,
                    payload=payload,
                    actor=admin_user,
                )
            )
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertIn("cannot deactivate the last active administrator", ctx.exception.detail.lower())

    def test_last_active_admin_demotion_blocked(self):
        admin_role = Role(id=3, name="ADMIN_MANAGER")
        target_role = Role(id=1, name="ANALYST")
        admin_user = User(
            id=uuid.uuid4(),
            company_id="ADM001",
            full_name="Sole Admin",
            role=admin_role,
            role_id=3,
            is_active=True,
        )

        mock_db = AsyncMock()
        # Mock 1: get_user_admin returns admin_user
        res_user = MagicMock()
        res_user.scalar_one_or_none.return_value = admin_user

        # Mock 2: target role lookup returns target_role (ANALYST)
        res_target_role = MagicMock()
        res_target_role.scalar_one_or_none.return_value = target_role

        # Mock 3 & 4: count_active_admins queries
        res_role = MagicMock()
        res_role.scalar_one_or_none.return_value = 3
        res_count = MagicMock()
        res_count.scalar.return_value = 1

        mock_db.execute.side_effect = [res_user, res_target_role, res_role, res_count]

        payload = UserRoleUpdate(role_id=1)

        with self.assertRaises(HTTPException) as ctx:
            asyncio.run(
                admin_service.update_user_role(
                    db=mock_db,
                    user_id=admin_user.id,
                    payload=payload,
                    actor=admin_user,
                )
            )
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertIn("cannot demote the last active administrator", ctx.exception.detail.lower())

    def test_analytics_aggregates_without_pii(self):
        mock_db = AsyncMock()

        # Mock 1: tx query (count, sum, avg)
        res_tx = MagicMock()
        res_tx.one.return_value = (5, Decimal("12500.50"), Decimal("2500.10"))

        # Mock 2: predictions breakdown
        res_pred = MagicMock()
        res_pred.all.return_value = [("LOW", 3), ("HIGH", 2)]

        # Mock 3: alerts breakdown
        res_alert = MagicMock()
        res_alert.all.return_value = [("OPEN", "HIGH", 2)]

        # Mock 4: investigations breakdown
        res_inv = MagicMock()
        res_inv.all.return_value = [("IN_PROGRESS", None, 1), ("RESOLVED", "TRUE_POSITIVE", 1)]

        mock_db.execute.side_effect = [res_tx, res_pred, res_alert, res_inv]

        overview = asyncio.run(analytics_service.get_analytics_overview(mock_db))

        self.assertEqual(overview.transactions.total_count, 5)
        self.assertEqual(overview.transactions.total_volume, Decimal("12500.50"))
        self.assertEqual(overview.risk_predictions.high, 2)
        self.assertEqual(overview.risk_predictions.low, 3)
        self.assertEqual(overview.alerts.open_alerts, 2)
        self.assertEqual(overview.investigations.total_investigations, 2)
        self.assertEqual(overview.investigations.disposition_breakdown.get("TRUE_POSITIVE"), 1)


if __name__ == "__main__":
    unittest.main()
