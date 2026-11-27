import uuid
from datetime import datetime
from pydantic import BaseModel, ConfigDict, Field


class CustomerNotificationStatusUpdate(BaseModel):
    status: str = Field(..., pattern="^(PENDING_DELIVERY|LOGGED|DISPATCHED|FAILED|CANCELLED)$")


class CustomerNotificationRead(BaseModel):
    id: uuid.UUID
    customer_id: uuid.UUID
    account_action_id: uuid.UUID | None
    notification_type: str
    channel: str
    status: str
    subject: str | None
    message: str
    sent_at: datetime | None
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)
