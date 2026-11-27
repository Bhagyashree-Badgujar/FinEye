from uuid import UUID

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from jose import JWTError, jwt
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.db.database import AsyncSessionLocal
from app.models.user import User
from sqlalchemy.orm import selectinload
from app.models.account_action import AccountAction
from app.models.investigation import Investigation


bearer_scheme = HTTPBearer()

JWT_ALGORITHM = "HS256"


async def get_db():
    async with AsyncSessionLocal() as session:
        yield session


async def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(bearer_scheme),
    db: AsyncSession = Depends(get_db),
) -> User:
    token = credentials.credentials

    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )

    try:
        payload = jwt.decode(
            token,
            settings.JWT_SECRET_KEY,
            algorithms=[JWT_ALGORITHM],
        )

        user_id = payload.get("sub")

        if user_id is None:
            raise credentials_exception

        user_uuid = UUID(user_id)

    except (JWTError, ValueError):
        raise credentials_exception

    result = await db.execute(
    select(User)
    .options(selectinload(User.role))
    .where(User.id == user_uuid)
    )

    user = result.scalar_one_or_none()

    if user is None:
        raise credentials_exception

    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User account is inactive",
        )

    return user

from typing import Callable


def require_role(*allowed_roles: str) -> Callable:
    async def role_checker(
        current_user: User = Depends(get_current_user),
    ) -> User:

        if current_user.role.name not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You do not have permission to perform this action",
            )

        return current_user

    return role_checker

require_analyst = require_role("ANALYST")

require_senior_analyst = require_role("SENIOR_ANALYST")

require_admin = require_role("ADMIN_MANAGER")

async def get_assigned_investigation(
    investigation_id: UUID,
    current_user: User = Depends(require_analyst),
    db: AsyncSession = Depends(get_db),
) -> Investigation:

    result = await db.execute(
        select(Investigation).where(
            Investigation.id == investigation_id
        )
    )

    investigation = result.scalar_one_or_none()

    if investigation is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Investigation not found",
        )

    if investigation.assigned_to != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have access to this investigation",
        )

    return investigation

async def get_escalated_investigation(
    investigation_id: UUID,
    current_user: User = Depends(require_senior_analyst),
    db: AsyncSession = Depends(get_db),
) -> Investigation:

    result = await db.execute(
        select(Investigation).where(
            Investigation.id == investigation_id
        )
    )

    investigation = result.scalar_one_or_none()

    if investigation is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Investigation not found",
        )

    if investigation.status != "ESCALATED":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="This investigation is not available for senior review",
        )

    return investigation

async def get_reviewable_account_action(
    account_action_id: UUID,
    current_user: User = Depends(require_senior_analyst),
    db: AsyncSession = Depends(get_db),
) -> AccountAction:

    result = await db.execute(
        select(AccountAction).where(
            AccountAction.id == account_action_id
        )
    )

    account_action = result.scalar_one_or_none()

    if account_action is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Account action not found",
        )

    if account_action.status != "PENDING":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="This account action has already been reviewed",
        )

    if account_action.requested_by == current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You cannot review your own account action",
        )

    return account_action