import uuid
from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.dependencies import get_current_user, get_db
from app.models.user import User
from app.schemas.account_action import (
    AccountActionCreate,
    AccountActionRead,
    AccountActionReview,
)
from app.services import account_action_service


router = APIRouter(
    prefix="/account-actions",
    tags=["Account Actions"],
)


@router.post("", response_model=AccountActionRead, status_code=status.HTTP_201_CREATED)
async def create_account_action(
    payload: AccountActionCreate,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    return await account_action_service.request_account_action(
        db=db,
        payload=payload,
        user=current_user,
    )


@router.get("", response_model=list[AccountActionRead])
async def list_account_actions(
    status_filter: str | None = Query(None, alias="status"),
    limit: int = Query(50, ge=1, le=100),
    offset: int = Query(0, ge=0),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    return await account_action_service.list_account_actions(
        db=db,
        user=current_user,
        status_filter=status_filter,
        limit=limit,
        offset=offset,
    )


@router.get("/{action_id}", response_model=AccountActionRead)
async def get_account_action(
    action_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    return await account_action_service.get_account_action_by_id(
        db=db,
        action_id=action_id,
        user=current_user,
    )


@router.post("/{action_id}/review", response_model=AccountActionRead)
async def review_account_action(
    action_id: uuid.UUID,
    payload: AccountActionReview,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    return await account_action_service.review_account_action(
        db=db,
        action_id=action_id,
        payload=payload,
        user=current_user,
    )
