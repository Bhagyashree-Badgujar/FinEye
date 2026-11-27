import uuid
from datetime import datetime
from pydantic import BaseModel, ConfigDict, Field


class RoleSimpleRead(BaseModel):
    id: int
    name: str
    description: str | None = None

    model_config = ConfigDict(from_attributes=True)


class UserAdminRead(BaseModel):
    id: uuid.UUID
    company_id: str
    full_name: str
    role_id: int
    role: RoleSimpleRead
    is_active: bool
    created_at: datetime
    updated_at: datetime
    last_login_at: datetime | None

    model_config = ConfigDict(from_attributes=True)


class UserStatusUpdate(BaseModel):
    is_active: bool


class UserRoleUpdate(BaseModel):
    role_id: int = Field(..., ge=1, le=10)
