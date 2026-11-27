import uuid
from datetime import datetime
from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.customer_notification import CustomerNotification
from app.models.user import User
from app.schemas.notification import CustomerNotificationStatusUpdate
from app.services.audit_service import log_audit_event


async def list_customer_notifications(
    db: AsyncSession,
    customer_id: uuid.UUID | None = None,
    account_action_id: uuid.UUID | None = None,
    status_filter: str | None = None,
    notification_type: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> list[CustomerNotification]:
    query = select(CustomerNotification)

    if customer_id:
        query = query.where(CustomerNotification.customer_id == customer_id)
    if account_action_id:
        query = query.where(CustomerNotification.account_action_id == account_action_id)
    if status_filter:
        query = query.where(CustomerNotification.status == status_filter)
    if notification_type:
        query = query.where(CustomerNotification.notification_type == notification_type)

    query = query.order_by(CustomerNotification.created_at.desc()).limit(limit).offset(offset)
    result = await db.execute(query)
    return list(result.scalars().all())


async def get_customer_notification_by_id(
    db: AsyncSession,
    notification_id: uuid.UUID,
) -> CustomerNotification:
    res = await db.execute(
        select(CustomerNotification).where(CustomerNotification.id == notification_id)
    )
    notif = res.scalar_one_or_none()
    if notif is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Customer notification record not found",
        )
    return notif


async def update_notification_status(
    db: AsyncSession,
    notification_id: uuid.UUID,
    payload: CustomerNotificationStatusUpdate,
    user: User,
) -> CustomerNotification:
    if user.role.name not in {"SENIOR_ANALYST", "ADMIN_MANAGER"}:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only Senior Analysts and Admins can update customer notification status",
        )

    notif = await get_customer_notification_by_id(db, notification_id)

    old_status = notif.status
    notif.status = payload.status
    if payload.status in {"DISPATCHED", "LOGGED"} and not notif.sent_at:
        notif.sent_at = datetime.utcnow()

    await log_audit_event(
        db=db,
        user_id=user.id,
        action="UPDATE_CUSTOMER_NOTIFICATION_STATUS",
        resource_type="customer_notification",
        resource_id=notif.id,
        details={
            "customer_id": str(notif.customer_id),
            "from_status": old_status,
            "to_status": payload.status,
        },
    )

    await db.commit()
    await db.refresh(notif)
    return notif
