import uuid
from datetime import datetime
from decimal import Decimal
from typing import TYPE_CHECKING

from sqlalchemy import Boolean, DateTime, ForeignKey, Integer, Numeric, SmallInteger
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base

if TYPE_CHECKING:
    from app.models.transaction import Transaction


class TransactionFeature(Base):
    __tablename__ = "transaction_features"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )

    transaction_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("transactions.id"),
        unique=True,
        nullable=False,
        index=True,
    )

    customer_transaction_count_24h: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    customer_transaction_count_7d: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    customer_average_amount_30d: Mapped[Decimal | None] = mapped_column(
        Numeric(18, 2),
        nullable=True,
    )

    amount_deviation_ratio: Mapped[Decimal | None] = mapped_column(
        Numeric(10, 4),
        nullable=True,
    )

    customer_amount_total_24h: Mapped[Decimal] = mapped_column(
        Numeric(18, 2),
        nullable=False,
    )

    new_beneficiary: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
    )

    new_device: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
    )

    new_location: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
    )

    transaction_hour: Mapped[int] = mapped_column(
        SmallInteger,
        nullable=False,
    )

    is_weekend: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
    )

    account_age_days: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    feature_generated_at: Mapped[datetime] = mapped_column(
        DateTime,
        nullable=False,
        default=datetime.utcnow,
    )

    transaction: Mapped["Transaction"] = relationship(
        back_populates="features"
    )