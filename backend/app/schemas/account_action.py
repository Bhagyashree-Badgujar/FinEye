import uuid
from datetime import datetime
from pydantic import BaseModel, ConfigDict, Field


class AccountActionCreate(BaseModel):
    investigation_id: uuid.UUID
    action_type: str = Field(..., pattern="^(FREEZE_ACCOUNT|HOLD_TRANSACTIONS|FLAG_SUSPICIOUS|CLOSE_ACCOUNT|RESTRICT_LIMIT)$")
    reason: str = Field(..., min_length=5)


class AccountActionReview(BaseModel):
    decision: str = Field(..., pattern="^(APPROVED|REJECTED)$")
    review_comment: str = Field(..., min_length=3)


class AccountActionRead(BaseModel):
    id: uuid.UUID
    investigation_id: uuid.UUID
    customer_id: uuid.UUID
    requested_by: uuid.UUID
    reviewed_by: uuid.UUID | None
    action_type: str
    status: str
    reason: str
    review_comment: str | None
    requested_at: datetime
    reviewed_at: datetime | None
    executed_at: datetime | None

    model_config = ConfigDict(from_attributes=True)
