from fastapi import APIRouter, Depends

from app.core.dependencies import (
    require_analyst,
    require_senior_analyst,
    require_admin,
)
from app.models.user import User


router = APIRouter(
    prefix="/rbac-test",
    tags=["RBAC Test"],
)


@router.get("/analyst")
async def analyst_test(
    current_user: User = Depends(require_analyst),
):
    return {
        "message": "Analyst access granted",
        "company_id": current_user.company_id,
        "role": current_user.role.name,
    }


@router.get("/senior-analyst")
async def senior_analyst_test(
    current_user: User = Depends(require_senior_analyst),
):
    return {
        "message": "Senior Analyst access granted",
        "company_id": current_user.company_id,
        "role": current_user.role.name,
    }


@router.get("/admin")
async def admin_test(
    current_user: User = Depends(require_admin),
):
    return {
        "message": "Admin access granted",
        "company_id": current_user.company_id,
        "role": current_user.role.name,
    }