import uuid
from datetime import datetime
from pydantic import BaseModel, ConfigDict, Field


class AlertAssign(BaseModel):
    assigned_to: uuid.UUID


class AlertStatusUpdate(BaseModel):
    status: str = Field(..., pattern="^(OPEN|ASSIGNED|UNDER_INVESTIGATION|RESOLVED|DISMISSED)$")


class AlertRead(BaseModel):
    id: uuid.UUID
    transaction_id: uuid.UUID
    risk_prediction_id: uuid.UUID
    severity: str
    status: str
    title: str
    description: str | None
    assigned_to: uuid.UUID | None
    created_at: datetime
    updated_at: datetime
    resolved_at: datetime | None

    model_config = ConfigDict(from_attributes=True)
