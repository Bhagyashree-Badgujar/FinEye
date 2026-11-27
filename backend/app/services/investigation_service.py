import uuid
from datetime import datetime
from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.models.investigation import Investigation
from app.models.investigation_note import InvestigationNote
from app.models.user import User
from app.schemas.investigation import (
    InvestigationNoteCreate,
    InvestigationUpdate,
    InvestigationEscalate,
    InvestigationResolve,
)
from app.services.audit_service import log_audit_event


VALID_INITIAL_STATUSES = {"NEW", "OPEN", "IN_PROGRESS", "UNDER_REVIEW"}


async def list_investigations_for_user(
    db: AsyncSession,
    user: User,
    status_filter: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> list[Investigation]:
    query = select(Investigation)

    if user.role.name == "ANALYST":
        query = query.where(Investigation.assigned_to == user.id)
    elif user.role.name == "SENIOR_ANALYST":
        # Senior analysts can see escalated or all investigations
        if status_filter:
            query = query.where(Investigation.status == status_filter)
    elif user.role.name == "ADMIN_MANAGER":
        if status_filter:
            query = query.where(Investigation.status == status_filter)

    query = query.order_by(Investigation.created_at.desc()).limit(limit).offset(offset)
    result = await db.execute(query)
    return list(result.scalars().all())


async def get_investigation_with_auth(
    db: AsyncSession,
    investigation_id: uuid.UUID,
    user: User,
) -> Investigation:
    query = (
        select(Investigation)
        .options(selectinload(Investigation.notes))
        .where(Investigation.id == investigation_id)
    )
    result = await db.execute(query)
    inv = result.scalar_one_or_none()

    if inv is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Investigation not found",
        )

    # Authorization enforcement:
    # ANALYST can only access if assigned to them
    if user.role.name == "ANALYST" and inv.assigned_to != user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have access to this investigation",
        )

    # SENIOR_ANALYST can review if escalated or assigned to them or viewing case history
    # ADMIN_MANAGER can review
    return inv


async def update_investigation(
    db: AsyncSession,
    investigation_id: uuid.UUID,
    payload: InvestigationUpdate,
    user: User,
) -> Investigation:
    inv = await get_investigation_with_auth(db, investigation_id, user)

    if inv.status in {"RESOLVED", "CLOSED"}:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Cannot modify an investigation that is {inv.status}",
        )

    changed = {}
    if payload.priority is not None:
        changed["priority"] = {"old": inv.priority, "new": payload.priority}
        inv.priority = payload.priority
    if payload.summary is not None:
        changed["summary"] = {"old": inv.summary, "new": payload.summary}
        inv.summary = payload.summary

    if changed:
        inv.updated_at = datetime.utcnow()
        await log_audit_event(
            db=db,
            user_id=user.id,
            action="UPDATE_INVESTIGATION",
            resource_type="investigation",
            resource_id=inv.id,
            details=changed,
        )
        await db.commit()
        await db.refresh(inv)

    return inv


async def add_investigation_note(
    db: AsyncSession,
    investigation_id: uuid.UUID,
    payload: InvestigationNoteCreate,
    user: User,
) -> InvestigationNote:
    inv = await get_investigation_with_auth(db, investigation_id, user)

    if inv.status in {"RESOLVED", "CLOSED"}:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Cannot add notes to an investigation that is {inv.status}",
        )

    note = InvestigationNote(
        investigation_id=inv.id,
        created_by=user.id,
        note_type=payload.note_type,
        content=payload.content,
    )
    db.add(note)

    await log_audit_event(
        db=db,
        user_id=user.id,
        action="ADD_INVESTIGATION_NOTE",
        resource_type="investigation_note",
        resource_id=note.id,
        details={"investigation_id": str(inv.id), "note_type": payload.note_type},
    )

    await db.commit()
    await db.refresh(note)
    return note


async def escalate_investigation(
    db: AsyncSession,
    investigation_id: uuid.UUID,
    payload: InvestigationEscalate,
    user: User,
) -> Investigation:
    if user.role.name != "ANALYST":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only assigned analysts can escalate investigations",
        )

    inv = await get_investigation_with_auth(db, investigation_id, user)

    if inv.status == "ESCALATED":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Investigation is already escalated",
        )

    if inv.status in {"RESOLVED", "CLOSED"}:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Cannot escalate an investigation that is {inv.status}",
        )

    old_status = inv.status
    inv.status = "ESCALATED"
    inv.updated_at = datetime.utcnow()

    # Add system note for escalation
    escalation_note = InvestigationNote(
        investigation_id=inv.id,
        created_by=user.id,
        note_type="ESCALATION_REASON",
        content=payload.reason,
    )
    db.add(escalation_note)

    await log_audit_event(
        db=db,
        user_id=user.id,
        action="ESCALATE_INVESTIGATION",
        resource_type="investigation",
        resource_id=inv.id,
        details={"from_status": old_status, "to_status": "ESCALATED", "reason": payload.reason},
    )

    await db.commit()
    await db.refresh(inv)
    return inv


async def resolve_investigation(
    db: AsyncSession,
    investigation_id: uuid.UUID,
    payload: InvestigationResolve,
    user: User,
) -> Investigation:
    # Senior analyst or admin manager can resolve
    if user.role.name not in {"SENIOR_ANALYST", "ADMIN_MANAGER"}:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only Senior Analysts and Admins can resolve investigations",
        )

    inv = await get_investigation_with_auth(db, investigation_id, user)

    if inv.status in {"RESOLVED", "CLOSED"}:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Investigation is already resolved",
        )

    inv.status = "RESOLVED"
    inv.disposition = payload.disposition
    inv.summary = payload.summary
    inv.resolved_at = datetime.utcnow()
    inv.updated_at = datetime.utcnow()

    # Resolution note
    resolution_note = InvestigationNote(
        investigation_id=inv.id,
        created_by=user.id,
        note_type="RESOLUTION_SUMMARY",
        content=f"Disposition: {payload.disposition}. Rationale: {payload.summary}",
    )
    db.add(resolution_note)

    await log_audit_event(
        db=db,
        user_id=user.id,
        action="RESOLVE_INVESTIGATION",
        resource_type="investigation",
        resource_id=inv.id,
        details={"disposition": payload.disposition, "summary": payload.summary},
    )

    await db.commit()
    await db.refresh(inv)
    return inv


async def request_further_work(
    db: AsyncSession,
    investigation_id: uuid.UUID,
    instructions: str,
    user: User,
) -> Investigation:
    if user.role.name != "SENIOR_ANALYST":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only Senior Analysts can request further work",
        )

    inv = await get_investigation_with_auth(db, investigation_id, user)

    if inv.status != "ESCALATED":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Can only request further work on ESCALATED investigations",
        )

    inv.status = "IN_PROGRESS"
    inv.updated_at = datetime.utcnow()

    work_note = InvestigationNote(
        investigation_id=inv.id,
        created_by=user.id,
        note_type="SENIOR_FEEDBACK",
        content=instructions,
    )
    db.add(work_note)

    await log_audit_event(
        db=db,
        user_id=user.id,
        action="REQUEST_FURTHER_WORK",
        resource_type="investigation",
        resource_id=inv.id,
        details={"instructions": instructions},
    )

    await db.commit()
    await db.refresh(inv)
    return inv
