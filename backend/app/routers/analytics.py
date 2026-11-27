from datetime import datetime
from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.dependencies import get_db, require_role
from app.models.user import User
from app.schemas.analytics import AnalyticsOverviewRead
from app.services import analytics_service


router = APIRouter(
    prefix="/analytics",
    tags=["Analytics"],
    dependencies=[Depends(require_role("SENIOR_ANALYST", "ADMIN_MANAGER"))],
)


@router.get("/overview", response_model=AnalyticsOverviewRead)
async def get_analytics_overview(
    start_date: datetime | None = Query(None),
    end_date: datetime | None = Query(None),
    db: AsyncSession = Depends(get_db),
):
    return await analytics_service.get_analytics_overview(
        db=db,
        start_date=start_date,
        end_date=end_date,
    )
