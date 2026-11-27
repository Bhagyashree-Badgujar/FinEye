import uuid
from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.dependencies import get_db, require_admin
from app.models.user import User
from app.schemas.admin import UserAdminRead, UserRoleUpdate, UserStatusUpdate
from app.schemas.audit_log import AuditLogRead
from app.services import admin_service


router = APIRouter(
    prefix="/admin",
    tags=["Administration"],
    dependencies=[Depends(require_admin)],
)


@router.get("/users", response_model=list[UserAdminRead])
async def list_users(
    role_id: int | None = Query(None),
    is_active: bool | None = Query(None),
    limit: int = Query(50, ge=1, le=100),
    offset: int = Query(0, ge=0),
    db: AsyncSession = Depends(get_db),
):
    return await admin_service.list_users_admin(
        db=db,
        role_id=role_id,
        is_active=is_active,
        limit=limit,
        offset=offset,
    )


@router.get("/users/{user_id}", response_model=UserAdminRead)
async def get_user(
    user_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
):
    return await admin_service.get_user_admin(db=db, user_id=user_id)


@router.patch("/users/{user_id}/status", response_model=UserAdminRead)
async def update_user_status(
    user_id: uuid.UUID,
    payload: UserStatusUpdate,
    current_admin: User = Depends(require_admin),
    db: AsyncSession = Depends(get_db),
):
    return await admin_service.update_user_status(
        db=db,
        user_id=user_id,
        payload=payload,
        actor=current_admin,
    )


@router.patch("/users/{user_id}/role", response_model=UserAdminRead)
async def update_user_role(
    user_id: uuid.UUID,
    payload: UserRoleUpdate,
    current_admin: User = Depends(require_admin),
    db: AsyncSession = Depends(get_db),
):
    return await admin_service.update_user_role(
        db=db,
        user_id=user_id,
        payload=payload,
        actor=current_admin,
    )


@router.get("/audit-logs", response_model=list[AuditLogRead])
async def list_audit_logs(
    action: str | None = Query(None),
    resource_type: str | None = Query(None),
    user_id: uuid.UUID | None = Query(None),
    limit: int = Query(50, ge=1, le=100),
    offset: int = Query(0, ge=0),
    db: AsyncSession = Depends(get_db),
):
    return await admin_service.list_audit_logs_admin(
        db=db,
        action=action,
        resource_type=resource_type,
        user_id=user_id,
        limit=limit,
        offset=offset,
    )
