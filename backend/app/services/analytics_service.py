from datetime import datetime
from decimal import Decimal
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.alert import Alert
from app.models.investigation import Investigation
from app.models.risk_prediction import RiskPrediction
from app.models.transaction import Transaction
from app.schemas.analytics import (
    AlertAnalytics,
    AnalyticsOverviewRead,
    InvestigationAnalytics,
    RiskTierBreakdown,
    TransactionAnalytics,
)


async def get_analytics_overview(
    db: AsyncSession,
    start_date: datetime | None = None,
    end_date: datetime | None = None,
) -> AnalyticsOverviewRead:
    # 1. Transaction aggregations
    tx_query = select(
        func.count(Transaction.id),
        func.coalesce(func.sum(Transaction.amount), 0),
        func.avg(Transaction.amount),
    )
    if start_date:
        tx_query = tx_query.where(Transaction.transaction_timestamp >= start_date)
    if end_date:
        tx_query = tx_query.where(Transaction.transaction_timestamp <= end_date)

    tx_res = await db.execute(tx_query)
    tx_count, tx_vol, tx_avg = tx_res.one()

    tx_analytics = TransactionAnalytics(
        total_count=tx_count or 0,
        total_volume=Decimal(str(round(tx_vol, 2))),
        average_amount=Decimal(str(round(tx_avg, 2))) if tx_avg is not None else None,
    )

    # 2. Risk Predictions tier breakdown
    pred_query = select(
        RiskPrediction.risk_level,
        func.count(RiskPrediction.id),
    ).group_by(RiskPrediction.risk_level)
    if start_date:
        pred_query = pred_query.where(RiskPrediction.prediction_timestamp >= start_date)
    if end_date:
        pred_query = pred_query.where(RiskPrediction.prediction_timestamp <= end_date)

    pred_res = await db.execute(pred_query)
    risk_counts = {row[0]: row[1] for row in pred_res.all()}

    risk_breakdown = RiskTierBreakdown(
        low=risk_counts.get("LOW", 0),
        medium=risk_counts.get("MEDIUM", 0),
        high=risk_counts.get("HIGH", 0),
        critical=risk_counts.get("CRITICAL", 0),
    )

    # 3. Alert aggregations
    alert_query = select(
        Alert.status,
        Alert.severity,
        func.count(Alert.id),
    ).group_by(Alert.status, Alert.severity)
    if start_date:
        alert_query = alert_query.where(Alert.created_at >= start_date)
    if end_date:
        alert_query = alert_query.where(Alert.created_at <= end_date)

    alert_res = await db.execute(alert_query)
    total_alerts = 0
    open_alerts = 0
    assigned_alerts = 0
    resolved_alerts = 0
    severity_breakdown = {"LOW": 0, "MEDIUM": 0, "HIGH": 0, "CRITICAL": 0}

    for status_val, severity_val, count_val in alert_res.all():
        total_alerts += count_val
        if status_val == "OPEN":
            open_alerts += count_val
        elif status_val == "ASSIGNED":
            assigned_alerts += count_val
        elif status_val == "RESOLVED":
            resolved_alerts += count_val

        if severity_val in severity_breakdown:
            severity_breakdown[severity_val] += count_val

    alert_analytics = AlertAnalytics(
        total_alerts=total_alerts,
        open_alerts=open_alerts,
        assigned_alerts=assigned_alerts,
        resolved_alerts=resolved_alerts,
        severity_breakdown=severity_breakdown,
    )

    # 4. Investigation aggregations
    inv_query = select(
        Investigation.status,
        Investigation.disposition,
        func.count(Investigation.id),
    ).group_by(Investigation.status, Investigation.disposition)
    if start_date:
        inv_query = inv_query.where(Investigation.created_at >= start_date)
    if end_date:
        inv_query = inv_query.where(Investigation.created_at <= end_date)

    inv_res = await db.execute(inv_query)
    total_invs = 0
    status_breakdown: dict[str, int] = {}
    disposition_breakdown: dict[str, int] = {}

    for s_val, d_val, c_val in inv_res.all():
        total_invs += c_val
        status_breakdown[s_val] = status_breakdown.get(s_val, 0) + c_val
        if d_val:
            disposition_breakdown[d_val] = disposition_breakdown.get(d_val, 0) + c_val

    inv_analytics = InvestigationAnalytics(
        total_investigations=total_invs,
        status_breakdown=status_breakdown,
        disposition_breakdown=disposition_breakdown,
    )

    return AnalyticsOverviewRead(
        transactions=tx_analytics,
        risk_predictions=risk_breakdown,
        alerts=alert_analytics,
        investigations=inv_analytics,
    )
