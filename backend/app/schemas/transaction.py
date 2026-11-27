import uuid
from datetime import datetime
from decimal import Decimal
from pydantic import BaseModel, ConfigDict, Field


class TransactionCreate(BaseModel):
    transaction_reference: str = Field(..., max_length=50)
    customer_id: uuid.UUID
    transaction_type: str = Field(..., max_length=30)
    amount: Decimal = Field(..., gt=0)
    currency: str = Field("USD", max_length=10)
    transaction_timestamp: datetime = Field(default_factory=datetime.utcnow)
    merchant_name: str | None = Field(None, max_length=150)
    merchant_category: str | None = Field(None, max_length=100)
    beneficiary_reference: str | None = Field(None, max_length=100)
    country: str | None = Field(None, max_length=100)
    city: str | None = Field(None, max_length=100)
    device_id: str | None = Field(None, max_length=100)
    channel: str = Field(..., max_length=30)
    status: str = Field("COMPLETED", max_length=30)


class TransactionFeatureRead(BaseModel):
    id: uuid.UUID
    transaction_id: uuid.UUID
    customer_transaction_count_24h: int
    customer_transaction_count_7d: int
    customer_average_amount_30d: Decimal | None
    amount_deviation_ratio: Decimal | None
    customer_amount_total_24h: Decimal
    new_beneficiary: bool
    new_device: bool
    new_location: bool
    transaction_hour: int
    is_weekend: bool
    account_age_days: int
    feature_generated_at: datetime

    model_config = ConfigDict(from_attributes=True)


class TransactionRead(BaseModel):
    id: uuid.UUID
    transaction_reference: str
    customer_id: uuid.UUID
    transaction_type: str
    amount: Decimal
    currency: str
    transaction_timestamp: datetime
    merchant_name: str | None
    merchant_category: str | None
    beneficiary_reference: str | None
    country: str | None
    city: str | None
    device_id: str | None
    channel: str
    status: str
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class TransactionDetailRead(TransactionRead):
    features: TransactionFeatureRead | None = None
