from fastapi import Depends, FastAPI
from sqlalchemy import text

from app.core.dependencies import require_role
from app.db.database import AsyncSessionLocal
from app.models.user import User
from app.routers.auth import router as auth_router
from app.routers.rbac_test import router as rbac_test_router
from app.routers.investigations import router as investigations_router
from app.routers.account_actions import router as account_actions_router
from app.routers.transactions import router as transactions_router
from app.routers.alerts import router as alerts_router
from app.routers.predictions import router as predictions_router
from app.routers.documents import router as documents_router
from app.routers.notifications import router as notifications_router
from app.routers.admin import router as admin_router
from app.routers.analytics import router as analytics_router


app = FastAPI(
    title="FinEye API",
    version="0.1.0",
)

app.include_router(auth_router)
app.include_router(rbac_test_router)
app.include_router(investigations_router)
app.include_router(account_actions_router)
app.include_router(transactions_router)
app.include_router(alerts_router)
app.include_router(predictions_router)
app.include_router(documents_router)
app.include_router(notifications_router)
app.include_router(admin_router)
app.include_router(analytics_router)


@app.get("/health")
async def health_check():
    return {
        "status": "ok",
        "service": "FinEye API",
    }


@app.get("/health/db")
async def database_health_check():
    async with AsyncSessionLocal() as session:
        result = await session.execute(text("SELECT 1"))

    return {
        "status": "ok",
        "database": result.scalar(),
    }