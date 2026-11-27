import uuid
from datetime import datetime
from pydantic import BaseModel, ConfigDict, Field


class InvestigationNoteCreate(BaseModel):
    note_type: str = Field(..., max_length=30)
    content: str = Field(..., min_length=1)


class InvestigationNoteRead(BaseModel):
    id: uuid.UUID
    investigation_id: uuid.UUID
    created_by: uuid.UUID
    note_type: str
    content: str
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


class InvestigationUpdate(BaseModel):
    priority: str | None = Field(None, pattern="^(LOW|MEDIUM|HIGH|CRITICAL)$")
    summary: str | None = None


class InvestigationEscalate(BaseModel):
    reason: str = Field(..., min_length=5, description="Reason for escalation to Senior Analyst")


class InvestigationResolve(BaseModel):
    disposition: str = Field(..., pattern="^(TRUE_POSITIVE|FALSE_POSITIVE|SUSPICIOUS|CLEARED)$")
    summary: str = Field(..., min_length=5, description="Resolution rationale")


class InvestigationRead(BaseModel):
    id: uuid.UUID
    alert_id: uuid.UUID
    assigned_to: uuid.UUID
    status: str
    priority: str
    disposition: str | None
    summary: str | None
    created_at: datetime
    updated_at: datetime
    resolved_at: datetime | None

    model_config = ConfigDict(from_attributes=True)


class InvestigationDetailRead(InvestigationRead):
    notes: list[InvestigationNoteRead] = []
