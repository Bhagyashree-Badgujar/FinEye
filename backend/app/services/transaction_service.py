import uuid
from datetime import datetime
from decimal import Decimal
from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.models.customer import Customer
from app.models.transaction import Transaction
from app.models.user import User
from app.schemas.transaction import TransactionCreate
from app.services.audit_service import log_audit_event
from app.services.feature_service import compute_transaction_features


async def ingest_transaction(
    db: AsyncSession,
    payload: TransactionCreate,
    user: User,
) -> Transaction:
    # 1. Verify customer exists
    customer_result = await db.execute(
        select(Customer).where(Customer.id == payload.customer_id)
    )
    customer = customer_result.scalar_one_or_none()
    if customer is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Customer with ID {payload.customer_id} does not exist",
        )

    # 2. Check duplicate transaction_reference
    dup_check = await db.execute(
        select(Transaction.id).where(
            Transaction.transaction_reference == payload.transaction_reference
        )
    )
    if dup_check.scalar_one_or_none() is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Transaction with reference {payload.transaction_reference} already exists",
        )

    # 3. Create transaction
    tx = Transaction(
        transaction_reference=payload.transaction_reference,
        customer_id=payload.customer_id,
        transaction_type=payload.transaction_type,
        amount=payload.amount,
        currency=payload.currency,
        transaction_timestamp=payload.transaction_timestamp,
        merchant_name=payload.merchant_name,
        merchant_category=payload.merchant_category,
        beneficiary_reference=payload.beneficiary_reference,
        country=payload.country,
        city=payload.city,
        device_id=payload.device_id,
        channel=payload.channel,
        status=payload.status,
    )
    db.add(tx)
    await db.flush()

    # 4. Generate features from genuine customer history
    await compute_transaction_features(db, tx, customer)

    # 5. Log audit event
    await log_audit_event(
        db=db,
        user_id=user.id,
        action="INGEST_TRANSACTION",
        resource_type="transaction",
        resource_id=tx.id,
        details={
            "transaction_reference": tx.transaction_reference,
            "amount": str(tx.amount),
            "customer_id": str(customer.id),
        },
    )

    await db.commit()
    await db.refresh(tx)
    return tx


async def list_transactions(
    db: AsyncSession,
    customer_id: uuid.UUID | None = None,
    transaction_type: str | None = None,
    min_amount: Decimal | None = None,
    max_amount: Decimal | None = None,
    start_date: datetime | None = None,
    end_date: datetime | None = None,
    status_filter: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> list[Transaction]:
    query = select(Transaction)

    if customer_id:
        query = query.where(Transaction.customer_id == customer_id)
    if transaction_type:
        query = query.where(Transaction.transaction_type == transaction_type)
    if min_amount is not None:
        query = query.where(Transaction.amount >= min_amount)
    if max_amount is not None:
        query = query.where(Transaction.amount <= max_amount)
    if start_date:
        query = query.where(Transaction.transaction_timestamp >= start_date)
    if end_date:
        query = query.where(Transaction.transaction_timestamp <= end_date)
    if status_filter:
        query = query.where(Transaction.status == status_filter)

    query = query.order_by(Transaction.transaction_timestamp.desc()).limit(limit).offset(offset)
    result = await db.execute(query)
    return list(result.scalars().all())


async def get_transaction_by_id(
    db: AsyncSession,
    transaction_id: uuid.UUID,
) -> Transaction:
    query = (
        select(Transaction)
        .options(selectinload(Transaction.features))
        .where(Transaction.id == transaction_id)
    )
    result = await db.execute(query)
    tx = result.scalar_one_or_none()
    if tx is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Transaction not found",
        )
    return tx
