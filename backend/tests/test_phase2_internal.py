import asyncio
import sys
import os
import unittest
import uuid
from datetime import datetime

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi import HTTPException
from pydantic import ValidationError

from app.schemas.investigation import (
    InvestigationUpdate,
    InvestigationEscalate,
    InvestigationResolve,
    InvestigationNoteCreate,
)
from app.schemas.account_action import AccountActionCreate, AccountActionReview
from app.services.audit_service import sanitize_details
from app.services import investigation_service, account_action_service
from app.models.investigation import Investigation
from app.models.account_action import AccountAction
from app.models.user import User
from app.models.role import Role


class TestPhase2BusinessLogic(unittest.TestCase):

    def test_audit_sanitization_removes_secrets(self):
        dirty = {
            "user_id": "123",
            "password": "SuperSecretPassword!",
            "nested": {
                "jwt_token": "eyJhbGciOi...",
                "safe_field": "visible",
            },
        }
        clean = sanitize_details(dirty)
        self.assertEqual(clean["user_id"], "123")
        self.assertEqual(clean["password"], "[REDACTED]")
        self.assertEqual(clean["nested"]["jwt_token"], "[REDACTED]")
        self.assertEqual(clean["nested"]["safe_field"], "visible")

    def test_schema_validations(self):
        # Valid investigation update
        up = InvestigationUpdate(priority="HIGH", summary="Valid summary")
        self.assertEqual(up.priority, "HIGH")

        # Invalid priority value raises ValidationError
        with self.assertRaises(ValidationError):
            InvestigationUpdate(priority="INVALID_PRIORITY")

        # Valid disposition
        res = InvestigationResolve(disposition="TRUE_POSITIVE", summary="Fraud confirmed")
        self.assertEqual(res.disposition, "TRUE_POSITIVE")

        # Invalid disposition
        with self.assertRaises(ValidationError):
            InvestigationResolve(disposition="NOT_A_DISPOSITION", summary="Short")

        # Valid account action create
        act = AccountActionCreate(
            investigation_id=uuid.uuid4(),
            action_type="FREEZE_ACCOUNT",
            reason="Confirmed account takeover",
        )
        self.assertEqual(act.action_type, "FREEZE_ACCOUNT")

        # Invalid action type
        with self.assertRaises(ValidationError):
            AccountActionCreate(
                investigation_id=uuid.uuid4(),
                action_type="UNAUTHORIZED_TYPE",
                reason="Reason",
            )

    def test_cross_analyst_idor_blocked(self):
        analyst_role = Role(id=1, name="ANALYST")
        user1 = User(id=uuid.uuid4(), company_id="ANL001", role=analyst_role)
        user2 = User(id=uuid.uuid4(), company_id="ANL002", role=analyst_role)

        inv = Investigation(
            id=uuid.uuid4(),
            alert_id=uuid.uuid4(),
            assigned_to=user1.id,
            status="UNDER_REVIEW",
            priority="HIGH",
        )

        mock_db = AsyncMock()
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = inv
        mock_db.execute.return_value = mock_result

        # Analyst2 attempting to access Analyst1's investigation raises HTTPException 403
        with self.assertRaises(HTTPException) as ctx:
            asyncio.run(
                investigation_service.get_investigation_with_auth(
                    db=mock_db,
                    investigation_id=inv.id,
                    user=user2,
                )
            )
        self.assertEqual(ctx.exception.status_code, 403)

    def test_account_action_self_review_prevention(self):
        senior_role = Role(id=2, name="SENIOR_ANALYST")
        senior_user = User(id=uuid.uuid4(), company_id="SAN001", role=senior_role)

        # Action requested by senior_user
        action = AccountAction(
            id=uuid.uuid4(),
            investigation_id=uuid.uuid4(),
            customer_id=uuid.uuid4(),
            requested_by=senior_user.id,
            action_type="FREEZE_ACCOUNT",
            status="PENDING",
            reason="Suspicious transactions",
        )

        mock_db = AsyncMock()
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = action
        mock_db.execute.return_value = mock_result

        # When senior_user tries to review/approve their own request:
        payload = AccountActionReview(decision="APPROVED", review_comment="Self review")
        with self.assertRaises(HTTPException) as ctx:
            asyncio.run(
                account_action_service.review_account_action(
                    db=mock_db,
                    action_id=action.id,
                    payload=payload,
                    user=senior_user,
                )
            )
        self.assertEqual(ctx.exception.status_code, 403)
        self.assertIn("cannot review or approve your own", ctx.exception.detail.lower())


if __name__ == "__main__":
    unittest.main()
