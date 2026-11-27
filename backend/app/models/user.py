import uuid
from datetime import datetime

from sqlalchemy import Boolean, DateTime, ForeignKey, String
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship
from typing import Any, TYPE_CHECKING

from app.db.base import Base

if TYPE_CHECKING:
    from app.models.alert import Alert
    from app.models.investigation import Investigation
    from app.models.investigation_note import InvestigationNote
    from app.models.document import Document
    from app.models.account_action import AccountAction
    from app.models.audit_log import AuditLog


class User(Base):
    __tablename__ = "users"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )

    company_id: Mapped[str] = mapped_column(
        String(50),
        unique=True,
        nullable=False,
        index=True,
    )

    full_name: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
    )

    password_hash: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )

    role_id: Mapped[int] = mapped_column(
        ForeignKey("roles.id"),
        nullable=False,
    )

    is_active: Mapped[bool] = mapped_column(
        Boolean,
        default=True,
        nullable=False,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime,
        default=datetime.utcnow,
        nullable=False,
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime,
        default=datetime.utcnow,
        onupdate=datetime.utcnow,
        nullable=False,
    )

    last_login_at: Mapped[datetime | None] = mapped_column(
        DateTime,
        nullable=True,
    )

    role: Mapped["Role"] = relationship(
        back_populates="users"
    )

    assigned_alerts: Mapped[list["Alert"]] = relationship(
    back_populates="assigned_user"
    )

    assigned_investigations: Mapped[list["Investigation"]] = relationship(
    back_populates="assigned_user"
    ) 

    investigation_notes: Mapped[list["InvestigationNote"]] = relationship(
    back_populates="created_by_user"
    )

    uploaded_documents: Mapped[list["Document"]] = relationship(
    back_populates="uploaded_by_user"
    )

    requested_account_actions: Mapped[list["AccountAction"]] = relationship(
        foreign_keys="AccountAction.requested_by",
        back_populates="requester",
    )

    reviewed_account_actions: Mapped[list["AccountAction"]] = relationship(
        foreign_keys="AccountAction.reviewed_by",
        back_populates="reviewer",
    )

    audit_logs: Mapped[list["AuditLog"]] = relationship(
    back_populates="user"
    )

