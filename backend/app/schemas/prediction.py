import uuid
from datetime import datetime
from decimal import Decimal
from typing import Any
from pydantic import BaseModel, ConfigDict, Field


class ModelRead(BaseModel):
    id: uuid.UUID
    name: str
    description: str | None
    model_type: str
    target: str
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


class ModelVersionRead(BaseModel):
    id: uuid.UUID
    model_id: uuid.UUID
    version: str
    algorithm: str
    dataset_name: str
    dataset_version: str | None
    feature_schema_version: str
    precision: Decimal | None
    recall: Decimal | None
    f1_score: Decimal | None
    roc_auc: Decimal | None
    pr_auc: Decimal | None
    artifact_path: str
    is_active: bool
    trained_at: datetime
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class RiskPredictionRead(BaseModel):
    id: uuid.UUID
    transaction_id: uuid.UUID
    model_version_id: uuid.UUID
    risk_score: Decimal
    risk_level: str
    prediction: str
    threshold_used: Decimal
    prediction_timestamp: datetime
    explanation: dict[str, Any] | None
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class ScoreTransactionRequest(BaseModel):
    model_version_id: uuid.UUID | None = None
    force_rescore: bool = False


class AISummaryRead(BaseModel):
    summary_engine: str
    is_llm_generated: bool
    investigation_id: str
    risk_level: str
    executive_summary: str
    key_findings: list[str]
    suggested_next_steps: str
