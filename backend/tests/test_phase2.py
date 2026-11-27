import uuid
import pytest
from httpx import AsyncClient
from sqlalchemy import select
from app.models.audit_log import AuditLog
from app.models.account_action import AccountAction
from app.models.investigation import Investigation


@pytest.mark.anyio
async def test_auth_login_and_inactive_user(client: AsyncClient, seed_data):
    # Test valid login
    res = await client.post("/auth/login", json={"company_id": "ANL001", "password": "Password123"})
    assert res.status_code == 200
    data = res.json()
    assert "access_token" in data
    assert data["user"]["role"] == "ANALYST"

    # Test invalid password
    res = await client.post("/auth/login", json={"company_id": "ANL001", "password": "WrongPassword"})
    assert res.status_code == 401

    # Test inactive user login
    res = await client.post("/auth/login", json={"company_id": "INA001", "password": "Password123"})
    assert res.status_code == 403
    assert "inactive" in res.json()["detail"].lower()

    # Test inactive user accessing authenticated endpoint with existing token
    res = await client.get("/auth/me", headers={"Authorization": f"Bearer {seed_data['tokens']['inactive']}"})
    assert res.status_code == 403


@pytest.mark.anyio
async def test_rbac_endpoint_protection(client: AsyncClient, seed_data):
    analyst_token = seed_data["tokens"]["analyst1"]
    senior_token = seed_data["tokens"]["senior1"]

    # Analyst accessing senior-analyst endpoint should fail
    res = await client.get("/rbac-test/senior-analyst", headers={"Authorization": f"Bearer {analyst_token}"})
    assert res.status_code == 403

    # Analyst accessing admin endpoint should fail
    res = await client.get("/rbac-test/admin", headers={"Authorization": f"Bearer {analyst_token}"})
    assert res.status_code == 403

    # Senior analyst accessing senior endpoint succeeds
    res = await client.get("/rbac-test/senior-analyst", headers={"Authorization": f"Bearer {senior_token}"})
    assert res.status_code == 200


@pytest.mark.anyio
async def test_investigation_cross_analyst_idor_protection(client: AsyncClient, seed_data):
    inv_id = str(seed_data["investigation"].id)
    analyst1_token = seed_data["tokens"]["analyst1"]
    analyst2_token = seed_data["tokens"]["analyst2"]

    # Analyst1 (assigned) can access
    res = await client.get(f"/investigations/{inv_id}", headers={"Authorization": f"Bearer {analyst1_token}"})
    assert res.status_code == 200
    assert res.json()["id"] == inv_id

    # Analyst2 (not assigned) gets 403 Forbidden
    res = await client.get(f"/investigations/{inv_id}", headers={"Authorization": f"Bearer {analyst2_token}"})
    assert res.status_code == 403
    assert "access" in res.json()["detail"].lower()


@pytest.mark.anyio
async def test_investigation_notes_and_updates(client: AsyncClient, seed_data, db_session):
    inv_id = str(seed_data["investigation"].id)
    analyst1_token = seed_data["tokens"]["analyst1"]

    # Add note
    res = await client.post(
        f"/investigations/{inv_id}/notes",
        headers={"Authorization": f"Bearer {analyst1_token}"},
        json={"note_type": "INITIAL_ASSESSMENT", "content": "Transaction flagged due to unusual volume."},
    )
    assert res.status_code == 201
    assert res.json()["note_type"] == "INITIAL_ASSESSMENT"

    # Update allowed fields
    res = await client.patch(
        f"/investigations/{inv_id}",
        headers={"Authorization": f"Bearer {analyst1_token}"},
        json={"priority": "CRITICAL", "summary": "Upgraded to critical after customer outreach"},
    )
    assert res.status_code == 200
    assert res.json()["priority"] == "CRITICAL"


@pytest.mark.anyio
async def test_investigation_escalation_and_resolution(client: AsyncClient, seed_data, db_session):
    inv_id = str(seed_data["investigation"].id)
    analyst1_token = seed_data["tokens"]["analyst1"]
    senior_token = seed_data["tokens"]["senior1"]

    # 1. Analyst escalates
    res = await client.post(
        f"/investigations/{inv_id}/escalate",
        headers={"Authorization": f"Bearer {analyst1_token}"},
        json={"reason": "Customer unreachable, suspicious offshore transfer pattern."},
    )
    assert res.status_code == 200
    assert res.json()["status"] == "ESCALATED"

    # 2. Cannot escalate twice
    res = await client.post(
        f"/investigations/{inv_id}/escalate",
        headers={"Authorization": f"Bearer {analyst1_token}"},
        json={"reason": "Trying to escalate again."},
    )
    assert res.status_code == 400

    # 3. Senior analyst requests further work -> transitions back to IN_PROGRESS
    res = await client.post(
        f"/investigations/{inv_id}/request-work?instructions=Please+obtain+KYC+documents",
        headers={"Authorization": f"Bearer {senior_token}"},
    )
    assert res.status_code == 200
    assert res.json()["status"] == "IN_PROGRESS"

    # 4. Analyst re-escalates
    res = await client.post(
        f"/investigations/{inv_id}/escalate",
        headers={"Authorization": f"Bearer {analyst1_token}"},
        json={"reason": "KYC requested, documents verified fraudulent."},
    )
    assert res.status_code == 200
    assert res.json()["status"] == "ESCALATED"

    # 5. Senior analyst resolves with disposition
    res = await client.post(
        f"/investigations/{inv_id}/resolve",
        headers={"Authorization": f"Bearer {senior_token}"},
        json={"disposition": "TRUE_POSITIVE", "summary": "Confirmed account takeover fraud."},
    )
    assert res.status_code == 200
    assert res.json()["status"] == "RESOLVED"
    assert res.json()["disposition"] == "TRUE_POSITIVE"


@pytest.mark.anyio
async def test_account_action_self_review_prevention(client: AsyncClient, seed_data):
    inv_id = str(seed_data["investigation"].id)
    analyst1_token = seed_data["tokens"]["analyst1"]
    senior_token = seed_data["tokens"]["senior1"]

    # 1. Analyst1 requests account action
    res = await client.post(
        "/account-actions",
        headers={"Authorization": f"Bearer {analyst1_token}"},
        json={
            "investigation_id": inv_id,
            "action_type": "FREEZE_ACCOUNT",
            "reason": "Prevent further fraudulent outgoing wires",
        },
    )
    assert res.status_code == 201
    action_id = res.json()["id"]

    # 2. Analyst cannot review/approve their own or any action (Senior only)
    res = await client.post(
        f"/account-actions/{action_id}/review",
        headers={"Authorization": f"Bearer {analyst1_token}"},
        json={"decision": "APPROVED", "review_comment": "Trying to self-approve"},
    )
    assert res.status_code == 403

    # 3. Senior analyst reviews and approves Analyst1's action
    res = await client.post(
        f"/account-actions/{action_id}/review",
        headers={"Authorization": f"Bearer {senior_token}"},
        json={"decision": "APPROVED", "review_comment": "Approved following fraud confirmation."},
    )
    assert res.status_code == 200
    assert res.json()["status"] == "APPROVED"
    assert res.json()["reviewed_by"] == str(seed_data["senior1"].id)

    # 4. Cannot review already reviewed action
    res = await client.post(
        f"/account-actions/{action_id}/review",
        headers={"Authorization": f"Bearer {senior_token}"},
        json={"decision": "REJECTED", "review_comment": "Trying to review again"},
    )
    assert res.status_code == 400

    # 5. Test Senior Analyst self-approval prevention:
    # If a Senior Analyst requests an action themselves, they CANNOT approve it themselves
    res = await client.post(
        "/account-actions",
        headers={"Authorization": f"Bearer {senior_token}"},
        json={
            "investigation_id": inv_id,
            "action_type": "RESTRICT_LIMIT",
            "reason": "Senior initiated restriction",
        },
    )
    assert res.status_code == 201
    senior_action_id = res.json()["id"]

    # Senior tries to self-approve -> BLOCKED with 403 Forbidden
    res = await client.post(
        f"/account-actions/{senior_action_id}/review",
        headers={"Authorization": f"Bearer {senior_token}"},
        json={"decision": "APPROVED", "review_comment": "Self approving my own request"},
    )
    assert res.status_code == 403
    assert "cannot review your own" in res.json()["detail"].lower()


@pytest.mark.anyio
async def test_audit_logs_recorded(client: AsyncClient, seed_data, db_session):
    # Verify audit logs were persisted in database
    result = await db_session.execute(select(AuditLog))
    logs = result.scalars().all()
    actions = [l.action for l in logs]
    assert len(logs) > 0
    # Check that critical actions generated audit events
    assert any("INVESTIGATION" in a or "ACCOUNT_ACTION" in a for a in actions)
