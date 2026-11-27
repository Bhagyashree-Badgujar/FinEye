import uuid
from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.dependencies import get_current_user, get_db
from app.models.user import User
from app.schemas.notification import CustomerNotificationRead, CustomerNotificationStatusUpdate
from app.services import notification_service


router = APIRouter(
    prefix="/notifications",
    tags=["Customer Notifications"],
)


@router.get("", response_model=list[CustomerNotificationRead])
async def list_notifications(
    customer_id: uuid.UUID | None = Query(None),
    account_action_id: uuid.UUID | None = Query(None),
    status_filter: str | None = Query(None, alias="status"),
    notification_type: str | None = Query(None),
    limit: int = Query(50, ge=1, le=100),
    offset: int = Query(0, ge=0),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    return await notification_service.list_customer_notifications(
        db=db,
        customer_id=customer_id,
        account_action_id=account_action_id,
        status_filter=status_filter,
        notification_type=notification_type,
        limit=limit,
        offset=offset,
    )


@router.get("/{notification_id}", response_model=CustomerNotificationRead)
async def get_notification(
    notification_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    return await notification_service.get_customer_notification_by_id(
        db=db,
        notification_id=notification_id,
    )


@router.patch("/{notification_id}/status", response_model=CustomerNotificationRead)
async def update_notification_status(
    notification_id: uuid.UUID,
    payload: CustomerNotificationStatusUpdate,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    return await notification_service.update_notification_status(
        db=db,
        notification_id=notification_id,
        payload=payload,
        user=current_user,
    )
