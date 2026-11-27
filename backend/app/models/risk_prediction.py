import uuid
from datetime import datetime
from decimal import Decimal
from typing import Any, TYPE_CHECKING

from sqlalchemy import DateTime, ForeignKey, JSON, Numeric, String, UniqueConstraint
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base

if TYPE_CHECKING:
    from app.models.transaction import Transaction
    from app.models.model_version import ModelVersion
    from app.models.alert import Alert


class RiskPrediction(Base):
    __tablename__ = "risk_predictions"

    __table_args__ = (
        UniqueConstraint(
            "transaction_id",
            "model_version_id",
            name="uq_transaction_model_prediction",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )

    transaction_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("transactions.id"),
        nullable=False,
        index=True,
    )

    model_version_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("model_versions.id"),
        nullable=False,
        index=True,
    )

    risk_score: Mapped[Decimal] = mapped_column(
        Numeric(6, 5),
        nullable=False,
    )

    risk_level: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
    )

    prediction: Mapped[str] = mapped_column(
        String(30),
        nullable=False,
    )

    threshold_used: Mapped[Decimal] = mapped_column(
        Numeric(6, 5),
        nullable=False,
    )

    prediction_timestamp: Mapped[datetime] = mapped_column(
        DateTime,
        nullable=False,
        index=True,
    )

    explanation: Mapped[dict[str, Any] | None] = mapped_column(
        JSON,
        nullable=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime,
        nullable=False,
        default=datetime.utcnow,
    )

    transaction: Mapped["Transaction"] = relationship(
        back_populates="risk_predictions"
    )

    model_version: Mapped["ModelVersion"] = relationship(
        back_populates="risk_predictions"
    )

    alert: Mapped["Alert | None"] = relationship(
    back_populates="risk_prediction"
    )