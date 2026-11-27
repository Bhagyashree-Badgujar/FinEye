import uuid
from typing import Any
from sqlalchemy.ext.asyncio import AsyncSession
from app.models.audit_log import AuditLog


SENSITIVE_KEYS = {"password", "password_hash", "token", "access_token", "jwt", "secret", "authorization"}


def sanitize_details(details: dict[str, Any] | None) -> dict[str, Any] | None:
    if not details:
        return details

    sanitized = {}
    for k, v in details.items():
        if any(sensitive in k.lower() for sensitive in SENSITIVE_KEYS):
            sanitized[k] = "[REDACTED]"
        elif isinstance(v, dict):
            sanitized[k] = sanitize_details(v)
        else:
            sanitized[k] = v
    return sanitized


async def log_audit_event(
    db: AsyncSession,
    user_id: uuid.UUID | None,
    action: str,
    resource_type: str,
    resource_id: uuid.UUID | None = None,
    details: dict[str, Any] | None = None,
) -> AuditLog:
    """
    Persists an audit log entry within the active database transaction.
    """
    clean_details = sanitize_details(details)
    audit_entry = AuditLog(
        user_id=user_id,
        action=action,
        resource_type=resource_type,
        resource_id=resource_id,
        details=clean_details,
    )
    db.add(audit_entry)
    return audit_entry
