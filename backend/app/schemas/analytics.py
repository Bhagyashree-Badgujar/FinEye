from decimal import Decimal
from typing import Any
from pydantic import BaseModel, ConfigDict


class TransactionAnalytics(BaseModel):
    total_count: int
    total_volume: Decimal
    average_amount: Decimal | None


class RiskTierBreakdown(BaseModel):
    low: int
    medium: int
    high: int
    critical: int


class AlertAnalytics(BaseModel):
    total_alerts: int
    open_alerts: int
    assigned_alerts: int
    resolved_alerts: int
    severity_breakdown: dict[str, int]


class InvestigationAnalytics(BaseModel):
    total_investigations: int
    status_breakdown: dict[str, int]
    disposition_breakdown: dict[str, int]


class AnalyticsOverviewRead(BaseModel):
    transactions: TransactionAnalytics
    risk_predictions: RiskTierBreakdown
    alerts: AlertAnalytics
    investigations: InvestigationAnalytics

    model_config = ConfigDict(from_attributes=True)
