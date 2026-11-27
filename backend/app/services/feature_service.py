import uuid
from datetime import datetime, timedelta
from decimal import Decimal
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.customer import Customer
from app.models.transaction import Transaction
from app.models.transaction_feature import TransactionFeature


async def compute_transaction_features(
    db: AsyncSession,
    transaction: Transaction,
    customer: Customer,
) -> TransactionFeature:
    ts = transaction.transaction_timestamp
    h24 = ts - timedelta(hours=24)
    d7 = ts - timedelta(days=7)
    d30 = ts - timedelta(days=30)

    # 1. 24h metrics (strictly prior: transaction_timestamp >= h24 and transaction_timestamp < ts)
    res_24h = await db.execute(
        select(
            func.count(Transaction.id),
            func.coalesce(func.sum(Transaction.amount), 0),
        ).where(
            Transaction.customer_id == customer.id,
            Transaction.id != transaction.id,
            Transaction.transaction_timestamp >= h24,
            Transaction.transaction_timestamp < ts,
        )
    )
    count_24h, total_24h = res_24h.one()

    # 2. 7d metrics (strictly prior: transaction_timestamp >= d7 and transaction_timestamp < ts)
    res_7d = await db.execute(
        select(func.count(Transaction.id)).where(
            Transaction.customer_id == customer.id,
            Transaction.id != transaction.id,
            Transaction.transaction_timestamp >= d7,
            Transaction.transaction_timestamp < ts,
        )
    )
    count_7d = res_7d.scalar() or 0

    # 3. 30d metrics (strictly prior: transaction_timestamp >= d30 and transaction_timestamp < ts)
    res_30d = await db.execute(
        select(func.avg(Transaction.amount)).where(
            Transaction.customer_id == customer.id,
            Transaction.id != transaction.id,
            Transaction.transaction_timestamp >= d30,
            Transaction.transaction_timestamp < ts,
        )
    )
    avg_30d = res_30d.scalar()

    avg_30d_dec = Decimal(str(round(avg_30d, 2))) if avg_30d is not None else None

    # 4. Amount deviation ratio (safe zero/null handling)
    deviation_ratio = None
    if avg_30d_dec and avg_30d_dec > 0:
        deviation_ratio = Decimal(str(round(transaction.amount / avg_30d_dec, 4)))

    # 5. New beneficiary check (strictly prior to current transaction)
    new_beneficiary = False
    if transaction.beneficiary_reference:
        past_ben = await db.execute(
            select(Transaction.id).where(
                Transaction.customer_id == customer.id,
                Transaction.id != transaction.id,
                Transaction.transaction_timestamp < ts,
                Transaction.beneficiary_reference == transaction.beneficiary_reference,
            ).limit(1)
        )
        new_beneficiary = past_ben.scalar_one_or_none() is None

    # 6. New device check (strictly prior to current transaction)
    new_device = False
    if transaction.device_id:
        past_dev = await db.execute(
            select(Transaction.id).where(
                Transaction.customer_id == customer.id,
                Transaction.id != transaction.id,
                Transaction.transaction_timestamp < ts,
                Transaction.device_id == transaction.device_id,
            ).limit(1)
        )
        new_device = past_dev.scalar_one_or_none() is None

    # 7. New location check (strictly prior to current transaction)
    new_location = False
    if transaction.country:
        past_loc = await db.execute(
            select(Transaction.id).where(
                Transaction.customer_id == customer.id,
                Transaction.id != transaction.id,
                Transaction.transaction_timestamp < ts,
                Transaction.country == transaction.country,
            ).limit(1)
        )
        new_location = past_loc.scalar_one_or_none() is None

    # 8. Temporal & account age
    hour = ts.hour
    is_weekend = ts.weekday() >= 5
    account_age = max(0, (ts.date() - customer.account_opened_at.date()).days)

    feature = TransactionFeature(
        transaction_id=transaction.id,
        customer_transaction_count_24h=count_24h,
        customer_transaction_count_7d=count_7d,
        customer_average_amount_30d=avg_30d_dec,
        amount_deviation_ratio=deviation_ratio,
        customer_amount_total_24h=Decimal(str(round(total_24h, 2))),
        new_beneficiary=new_beneficiary,
        new_device=new_device,
        new_location=new_location,
        transaction_hour=hour,
        is_weekend=is_weekend,
        account_age_days=account_age,
        feature_generated_at=datetime.utcnow(),
    )
    db.add(feature)
    return feature
