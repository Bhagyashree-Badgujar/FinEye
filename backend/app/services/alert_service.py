import uuid
from datetime import datetime
from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.alert import Alert
from app.models.user import User
from app.schemas.alert import AlertAssign, AlertStatusUpdate
from app.services.audit_service import log_audit_event


async def list_alerts(
    db: AsyncSession,
    user: User,
    severity: str | None = None,
    status_filter: str | None = None,
    assigned_to: uuid.UUID | None = None,
    limit: int = 50,
    offset: int = 0,
) -> list[Alert]:
    query = select(Alert)

    if user.role.name == "ANALYST":
        # Analysts can see unassigned alerts or alerts assigned to them
        query = query.where(
            (Alert.assigned_to == user.id) | (Alert.assigned_to == None)
        )
    elif assigned_to:
        query = query.where(Alert.assigned_to == assigned_to)

    if severity:
        query = query.where(Alert.severity == severity)
    if status_filter:
        query = query.where(Alert.status == status_filter)

    query = query.order_by(Alert.created_at.desc()).limit(limit).offset(offset)
    result = await db.execute(query)
    return list(result.scalars().all())


async def get_alert_by_id(
    db: AsyncSession,
    alert_id: uuid.UUID,
    user: User,
) -> Alert:
    result = await db.execute(
        select(Alert).where(Alert.id == alert_id)
    )
    alert = result.scalar_one_or_none()
    if alert is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Alert not found",
        )

    if user.role.name == "ANALYST" and alert.assigned_to and alert.assigned_to != user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to view an alert assigned to another analyst",
        )

    return alert


async def assign_alert(
    db: AsyncSession,
    alert_id: uuid.UUID,
    payload: AlertAssign,
    user: User,
) -> Alert:
    # Senior analyst or admin can assign to anyone; Analyst can assign to themselves if unassigned
    if user.role.name == "ANALYST" and payload.assigned_to != user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Analysts can only assign alerts to themselves",
        )

    # Check target assignee user exists and is active
    assignee_res = await db.execute(
        select(User).where(User.id == payload.assigned_to, User.is_active == True)
    )
    if assignee_res.scalar_one_or_none() is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Target assignee user not found or inactive",
        )

    result = await db.execute(
        select(Alert).where(Alert.id == alert_id)
    )
    alert = result.scalar_one_or_none()
    if alert is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Alert not found",
        )

    old_assignee = alert.assigned_to
    alert.assigned_to = payload.assigned_to
    if alert.status == "OPEN":
        alert.status = "ASSIGNED"
    alert.updated_at = datetime.utcnow()

    await log_audit_event(
        db=db,
        user_id=user.id,
        action="ASSIGN_ALERT",
        resource_type="alert",
        resource_id=alert.id,
        details={
            "old_assigned_to": str(old_assignee) if old_assignee else None,
            "new_assigned_to": str(payload.assigned_to),
        },
    )

    await db.commit()
    await db.refresh(alert)
    return alert


async def update_alert_status(
    db: AsyncSession,
    alert_id: uuid.UUID,
    payload: AlertStatusUpdate,
    user: User,
) -> Alert:
    alert = await get_alert_by_id(db, alert_id, user)

    old_status = alert.status
    alert.status = payload.status
    alert.updated_at = datetime.utcnow()
    if payload.status == "RESOLVED":
        alert.resolved_at = datetime.utcnow()

    await log_audit_event(
        db=db,
        user_id=user.id,
        action="UPDATE_ALERT_STATUS",
        resource_type="alert",
        resource_id=alert.id,
        details={"from_status": old_status, "to_status": payload.status},
    )

    await db.commit()
    await db.refresh(alert)
    return alert
