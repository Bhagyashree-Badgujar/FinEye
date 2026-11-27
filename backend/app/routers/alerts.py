import uuid
from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.dependencies import get_current_user, get_db
from app.models.user import User
from app.schemas.alert import AlertAssign, AlertRead, AlertStatusUpdate
from app.services import alert_service


router = APIRouter(
    prefix="/alerts",
    tags=["Alerts"],
)


@router.get("", response_model=list[AlertRead])
async def list_alerts(
    severity: str | None = Query(None),
    status_filter: str | None = Query(None, alias="status"),
    assigned_to: uuid.UUID | None = Query(None),
    limit: int = Query(50, ge=1, le=100),
    offset: int = Query(0, ge=0),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    return await alert_service.list_alerts(
        db=db,
        user=current_user,
        severity=severity,
        status_filter=status_filter,
        assigned_to=assigned_to,
        limit=limit,
        offset=offset,
    )


@router.get("/{alert_id}", response_model=AlertRead)
async def get_alert(
    alert_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    return await alert_service.get_alert_by_id(
        db=db,
        alert_id=alert_id,
        user=current_user,
    )


@router.post("/{alert_id}/assign", response_model=AlertRead)
async def assign_alert(
    alert_id: uuid.UUID,
    payload: AlertAssign,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    return await alert_service.assign_alert(
        db=db,
        alert_id=alert_id,
        payload=payload,
        user=current_user,
    )


@router.patch("/{alert_id}/status", response_model=AlertRead)
async def update_alert_status(
    alert_id: uuid.UUID,
    payload: AlertStatusUpdate,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    return await alert_service.update_alert_status(
        db=db,
        alert_id=alert_id,
        payload=payload,
        user=current_user,
    )
