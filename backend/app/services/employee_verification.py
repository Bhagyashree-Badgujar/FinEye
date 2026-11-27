import re
from typing import Any
from fastapi import HTTPException, status

# Authoritative company employee directory (HR / corporate directory)
# Maps verified corporate company IDs to permitted roles and eligibility status.
# Supported roles: ANALYST, SENIOR_ANALYST, ADMIN_MANAGER
TRUSTED_EMPLOYEE_DIRECTORY: dict[str, dict[str, Any]] = {
    # Analysts
    "ANL001": {"full_name": "Demo Analyst", "authorized_role": "ANALYST", "status": "ACTIVE"},
    "ANL002": {"full_name": "Analyst Two", "authorized_role": "ANALYST", "status": "ACTIVE"},
    "ANL003": {"full_name": "Jane Compliance", "authorized_role": "ANALYST", "status": "ACTIVE"},
    "ANL004": {"full_name": "Alex Risk", "authorized_role": "ANALYST", "status": "ACTIVE"},
    "ANL099": {"full_name": "Revoked Analyst", "authorized_role": "ANALYST", "status": "REVOKED"},

    # Senior Analysts
    "SAN001": {"full_name": "Demo Senior Analyst", "authorized_role": "SENIOR_ANALYST", "status": "ACTIVE"},
    "SAN002": {"full_name": "Senior Reviewer Two", "authorized_role": "SENIOR_ANALYST", "status": "ACTIVE"},
    "SAN003": {"full_name": "Marcus Vance", "authorized_role": "SENIOR_ANALYST", "status": "ACTIVE"},
    "SAN099": {"full_name": "Revoked Senior", "authorized_role": "SENIOR_ANALYST", "status": "REVOKED"},

    # Admin Managers
    "ADM001": {"full_name": "Demo Admin", "authorized_role": "ADMIN_MANAGER", "status": "ACTIVE"},
    "ADM002": {"full_name": "System Administrator Two", "authorized_role": "ADMIN_MANAGER", "status": "ACTIVE"},
    "ADM003": {"full_name": "Diana Ross", "authorized_role": "ADMIN_MANAGER", "status": "ACTIVE"},
}

COMPANY_ID_PATTERN = re.compile(r"^(ANL|SAN|ADM)\d{3}$")


def normalize_company_id(company_id: str) -> str:
    return company_id.strip().upper()


def verify_employee_for_registration(company_id: str) -> dict[str, Any]:
    norm_id = normalize_company_id(company_id)

    # 1. Format validation
    if not COMPANY_ID_PATTERN.match(norm_id):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Company ID format is invalid. Must match prefix (ANL, SAN, ADM) followed by 3 digits.",
        )

    # 2. Registry lookup
    employee = TRUSTED_EMPLOYEE_DIRECTORY.get(norm_id)
    if employee is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Company ID not found in authorized employee registry",
        )

    # 3. Eligibility check
    if employee.get("status") != "ACTIVE":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Employee identity is not currently eligible for platform access",
        )

    return {
        "company_id": norm_id,
        "full_name": employee["full_name"],
        "authorized_role": employee["authorized_role"],
    }


def is_employee_eligible_for_login(company_id: str) -> bool:
    norm_id = normalize_company_id(company_id)
    employee = TRUSTED_EMPLOYEE_DIRECTORY.get(norm_id)
    if employee is None:
        return False
    return employee.get("status") == "ACTIVE"
