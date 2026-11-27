import uuid
from datetime import datetime
from pydantic import BaseModel, ConfigDict, Field


class DocumentUploadRequest(BaseModel):
    file_name: str = Field(..., max_length=255)
    file_content_base64: str = Field(..., description="Base64-encoded file bytes")
    document_type: str = Field(..., max_length=30)
    description: str | None = Field(None, max_length=1000)


class DocumentRead(BaseModel):
    id: uuid.UUID
    investigation_id: uuid.UUID
    uploaded_by: uuid.UUID
    document_type: str
    file_name: str
    mime_type: str
    file_size: int
    description: str | None
    version: int
    is_current: bool
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)
