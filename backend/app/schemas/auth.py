import uuid
from datetime import datetime
from pydantic import BaseModel, ConfigDict, Field, model_validator


class LoginRequest(BaseModel):
    company_id: str = Field(..., max_length=50)
    password: str = Field(..., min_length=1)


class RegisterRequest(BaseModel):
    company_id: str = Field(..., min_length=6, max_length=10)
    password: str = Field(..., min_length=8, description="Password must be at least 8 characters")
    confirm_password: str = Field(..., min_length=8)

    @model_validator(mode="after")
    def check_passwords_match(self):
        if self.password != self.confirm_password:
            raise ValueError("Password and confirmation password do not match")
        return self


class RegisterResponse(BaseModel):
    id: uuid.UUID
    company_id: str
    full_name: str
    role: str
    is_active: bool
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)
