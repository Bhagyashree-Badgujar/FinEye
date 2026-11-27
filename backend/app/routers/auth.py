import uuid
from datetime import datetime
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.core.dependencies import get_current_user, get_db
from app.core.security import create_access_token, hash_password, verify_password
from app.models.role import Role
from app.models.user import User
from app.schemas.auth import LoginRequest, RegisterRequest, RegisterResponse
from app.services.audit_service import log_audit_event
from app.services.employee_verification import (
    is_employee_eligible_for_login,
    normalize_company_id,
    verify_employee_for_registration,
)


router = APIRouter(
    prefix="/auth",
    tags=["Authentication"],
)


@router.post("/register", response_model=RegisterResponse, status_code=status.HTTP_201_CREATED)
async def register(
    data: RegisterRequest,
    db: AsyncSession = Depends(get_db),
):
    # 1. Verify company ID and determine authorized role from authoritative employee registry
    employee_info = verify_employee_for_registration(data.company_id)
    norm_company_id = employee_info["company_id"]
    authorized_role_name = employee_info["authorized_role"]
    authoritative_name = employee_info["full_name"]

    # 2. Check for duplicate registration in database
    existing_user_res = await db.execute(
        select(User.id).where(User.company_id == norm_company_id)
    )
    if existing_user_res.scalar_one_or_none() is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this company ID is already registered",
        )

    # 3. Retrieve role from database
    role_res = await db.execute(
        select(Role).where(Role.name == authorized_role_name)
    )
    role = role_res.scalar_one_or_none()
    if role is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Configured role {authorized_role_name} not found in database",
        )

    # 4. Hash password with Argon2
    hashed_pw = hash_password(data.password)

    # 5. Persist new user
    new_user = User(
        id=uuid.uuid4(),
        company_id=norm_company_id,
        full_name=authoritative_name,
        password_hash=hashed_pw,
        role_id=role.id,
        is_active=True,
        created_at=datetime.utcnow(),
    )
    db.add(new_user)
    await db.flush()

    # 6. Audit log entry (safe, zero secrets)
    await log_audit_event(
        db=db,
        user_id=new_user.id,
        action="REGISTER_USER",
        resource_type="user",
        resource_id=new_user.id,
        details={
            "company_id": norm_company_id,
            "assigned_role": role.name,
            "verification_source": "TRUSTED_EMPLOYEE_DIRECTORY",
        },
    )

    await db.commit()
    await db.refresh(new_user)

    return RegisterResponse(
        id=new_user.id,
        company_id=new_user.company_id,
        full_name=new_user.full_name,
        role=role.name,
        is_active=new_user.is_active,
        created_at=new_user.created_at,
    )


@router.post("/login")
async def login(
    data: LoginRequest,
    db: AsyncSession = Depends(get_db),
):
    norm_company_id = normalize_company_id(data.company_id)

    result = await db.execute(
        select(User)
        .options(selectinload(User.role))
        .where(User.company_id == norm_company_id)
    )

    user = result.scalar_one_or_none()

    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid company ID or password",
        )

    if not verify_password(data.password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid company ID or password",
        )

    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User account is inactive",
        )

    # Login-time revalidation: recheck company employee eligibility
    if not is_employee_eligible_for_login(user.company_id):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Employee identity is no longer eligible for platform access",
        )

    token = create_access_token(
        user_id=str(user.id),
        company_id=user.company_id,
        role=user.role.name,
    )

    return {
        "access_token": token,
        "token_type": "bearer",
        "user": {
            "id": str(user.id),
            "company_id": user.company_id,
            "full_name": user.full_name,
            "role": user.role.name,
        },
    }


@router.get("/me")
async def get_me(
    current_user: User = Depends(get_current_user),
):
    return {
        "id": str(current_user.id),
        "company_id": current_user.company_id,
        "full_name": current_user.full_name,
        "role": current_user.role.name,
        "is_active": current_user.is_active,
    }