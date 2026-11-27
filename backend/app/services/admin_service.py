import uuid
from datetime import datetime
from fastapi import HTTPException, status
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.models.audit_log import AuditLog
from app.models.role import Role
from app.models.user import User
from app.schemas.admin import UserRoleUpdate, UserStatusUpdate
from app.services.audit_service import log_audit_event


async def count_active_admins(db: AsyncSession) -> int:
    admin_role_res = await db.execute(
        select(Role.id).where(Role.name == "ADMIN_MANAGER")
    )
    admin_role_id = admin_role_res.scalar_one_or_none()
    if admin_role_id is None:
        return 0

    count_res = await db.execute(
        select(func.count(User.id)).where(
            User.role_id == admin_role_id,
            User.is_active == True,
        )
    )
    return count_res.scalar() or 0


async def list_users_admin(
    db: AsyncSession,
    role_id: int | None = None,
    is_active: bool | None = None,
    limit: int = 50,
    offset: int = 0,
) -> list[User]:
    query = select(User).options(selectinload(User.role))

    if role_id is not None:
        query = query.where(User.role_id == role_id)
    if is_active is not None:
        query = query.where(User.is_active == is_active)

    query = query.order_by(User.created_at.desc()).limit(limit).offset(offset)
    res = await db.execute(query)
    return list(res.scalars().all())


async def get_user_admin(
    db: AsyncSession,
    user_id: uuid.UUID,
) -> User:
    res = await db.execute(
        select(User).options(selectinload(User.role)).where(User.id == user_id)
    )
    user = res.scalar_one_or_none()
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found",
        )
    return user


async def update_user_status(
    db: AsyncSession,
    user_id: uuid.UUID,
    payload: UserStatusUpdate,
    actor: User,
) -> User:
    user = await get_user_admin(db, user_id)

    # Last active admin protection
    if not payload.is_active and user.is_active and user.role.name == "ADMIN_MANAGER":
        active_admins = await count_active_admins(db)
        if active_admins <= 1:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Cannot deactivate the last active administrator",
            )

    old_status = user.is_active
    user.is_active = payload.is_active
    user.updated_at = datetime.utcnow()

    await log_audit_event(
        db=db,
        user_id=actor.id,
        action="UPDATE_USER_STATUS",
        resource_type="user",
        resource_id=user.id,
        details={
            "target_company_id": user.company_id,
            "from_is_active": old_status,
            "to_is_active": payload.is_active,
        },
    )

    await db.commit()
    await db.refresh(user)
    return user


async def update_user_role(
    db: AsyncSession,
    user_id: uuid.UUID,
    payload: UserRoleUpdate,
    actor: User,
) -> User:
    user = await get_user_admin(db, user_id)

    # Validate target role exists
    role_res = await db.execute(select(Role).where(Role.id == payload.role_id))
    target_role = role_res.scalar_one_or_none()
    if target_role is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Role with ID {payload.role_id} not found",
        )

    # Last active admin demotion protection
    if user.role.name == "ADMIN_MANAGER" and target_role.name != "ADMIN_MANAGER" and user.is_active:
        active_admins = await count_active_admins(db)
        if active_admins <= 1:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Cannot demote the last active administrator",
            )

    old_role_name = user.role.name
    user.role_id = target_role.id
    user.role = target_role
    user.updated_at = datetime.utcnow()

    await log_audit_event(
        db=db,
        user_id=actor.id,
        action="UPDATE_USER_ROLE",
        resource_type="user",
        resource_id=user.id,
        details={
            "target_company_id": user.company_id,
            "from_role": old_role_name,
            "to_role": target_role.name,
        },
    )

    await db.commit()
    await db.refresh(user)
    return user


async def list_audit_logs_admin(
    db: AsyncSession,
    action: str | None = None,
    resource_type: str | None = None,
    user_id: uuid.UUID | None = None,
    limit: int = 50,
    offset: int = 0,
) -> list[AuditLog]:
    query = select(AuditLog)

    if action:
        query = query.where(AuditLog.action == action)
    if resource_type:
        query = query.where(AuditLog.resource_type == resource_type)
    if user_id:
        query = query.where(AuditLog.user_id == user_id)

    query = query.order_by(AuditLog.created_at.desc()).limit(limit).offset(offset)
    res = await db.execute(query)
    return list(res.scalars().all())
