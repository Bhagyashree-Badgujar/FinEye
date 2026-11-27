import uuid
from datetime import datetime
from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.models.account_action import AccountAction
from app.models.investigation import Investigation
from app.models.alert import Alert
from app.models.transaction import Transaction
from app.models.customer import Customer
from app.models.customer_notification import CustomerNotification
from app.models.user import User
from app.schemas.account_action import AccountActionCreate, AccountActionReview
from app.services.audit_service import log_audit_event


async def request_account_action(
    db: AsyncSession,
    payload: AccountActionCreate,
    user: User,
) -> AccountAction:
    # 1. Fetch investigation with alert -> transaction -> customer
    stmt = (
        select(Investigation)
        .options(
            selectinload(Investigation.alert)
            .selectinload(Alert.transaction)
            .selectinload(Transaction.customer)
        )
        .where(Investigation.id == payload.investigation_id)
    )
    res = await db.execute(stmt)
    inv = res.scalar_one_or_none()

    if inv is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Investigation not found",
        )

    # Authorization: analyst must be assigned, or senior/admin
    if user.role.name == "ANALYST" and inv.assigned_to != user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have access to this investigation",
        )

    if inv.status in {"RESOLVED", "CLOSED"}:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Cannot request account action for an investigation that is {inv.status}",
        )

    customer_id = inv.alert.transaction.customer_id

    # Check for existing pending action of same type for this customer
    pending_check = await db.execute(
        select(AccountAction).where(
            AccountAction.customer_id == customer_id,
            AccountAction.action_type == payload.action_type,
            AccountAction.status == "PENDING",
        )
    )
    if pending_check.scalar_one_or_none() is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"A pending action of type {payload.action_type} already exists for this customer",
        )

    action = AccountAction(
        investigation_id=inv.id,
        customer_id=customer_id,
        requested_by=user.id,
        action_type=payload.action_type,
        status="PENDING",
        reason=payload.reason,
    )
    db.add(action)
    await db.flush()

    await log_audit_event(
        db=db,
        user_id=user.id,
        action="REQUEST_ACCOUNT_ACTION",
        resource_type="account_action",
        resource_id=action.id,
        details={
            "investigation_id": str(inv.id),
            "customer_id": str(customer_id),
            "action_type": payload.action_type,
            "reason": payload.reason,
        },
    )

    await db.commit()
    await db.refresh(action)
    return action


async def list_account_actions(
    db: AsyncSession,
    user: User,
    status_filter: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> list[AccountAction]:
    query = select(AccountAction)

    if user.role.name == "ANALYST":
        query = query.where(AccountAction.requested_by == user.id)
    elif user.role.name in {"SENIOR_ANALYST", "ADMIN_MANAGER"}:
        if status_filter:
            query = query.where(AccountAction.status == status_filter)

    query = query.order_by(AccountAction.requested_at.desc()).limit(limit).offset(offset)
    result = await db.execute(query)
    return list(result.scalars().all())


async def get_account_action_by_id(
    db: AsyncSession,
    action_id: uuid.UUID,
    user: User,
) -> AccountAction:
    result = await db.execute(
        select(AccountAction).where(AccountAction.id == action_id)
    )
    action = result.scalar_one_or_none()
    if action is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Account action not found",
        )

    if user.role.name == "ANALYST" and action.requested_by != user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have access to view this action",
        )

    return action


async def review_account_action(
    db: AsyncSession,
    action_id: uuid.UUID,
    payload: AccountActionReview,
    user: User,
) -> AccountAction:
    if user.role.name not in {"SENIOR_ANALYST", "ADMIN_MANAGER"}:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only Senior Analysts and Admin Managers can review account actions",
        )

    result = await db.execute(
        select(AccountAction).where(AccountAction.id == action_id)
    )
    action = result.scalar_one_or_none()

    if action is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Account action not found",
        )

    if action.status != "PENDING":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Account action has already been reviewed (status: {action.status})",
        )

    # CRITICAL: Prevent self-review
    if action.requested_by == user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You cannot review or approve your own account action request",
        )

    action.status = payload.decision
    action.reviewed_by = user.id
    action.review_comment = payload.review_comment
    action.reviewed_at = datetime.utcnow()

    # If action is approved, create customer notification record in DB (persisted record, not sending external email/SMS)
    if payload.decision == "APPROVED":
        notification = CustomerNotification(
            customer_id=action.customer_id,
            account_action_id=action.id,
            notification_type="ACCOUNT_STATUS_UPDATE",
            channel="SYSTEM",
            status="PENDING_DELIVERY",
            subject=f"Notice Regarding Your Account Action: {action.action_type}",
            message=f"An account action ({action.action_type}) was approved following compliance review.",
        )
        db.add(notification)

    await log_audit_event(
        db=db,
        user_id=user.id,
        action="REVIEW_ACCOUNT_ACTION",
        resource_type="account_action",
        resource_id=action.id,
        details={
            "decision": payload.decision,
            "review_comment": payload.review_comment,
            "requested_by": str(action.requested_by),
        },
    )

    await db.commit()
    await db.refresh(action)
    return action
