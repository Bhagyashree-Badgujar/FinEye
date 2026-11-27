import uuid
from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.dependencies import get_current_user, get_db
from app.models.user import User
from app.schemas.investigation import (
    InvestigationRead,
    InvestigationDetailRead,
    InvestigationUpdate,
    InvestigationNoteCreate,
    InvestigationNoteRead,
    InvestigationEscalate,
    InvestigationResolve,
)
from app.services import investigation_service


router = APIRouter(
    prefix="/investigations",
    tags=["Investigations"],
)


@router.get("", response_model=list[InvestigationRead])
async def list_investigations(
    status_filter: str | None = Query(None, alias="status"),
    limit: int = Query(50, ge=1, le=100),
    offset: int = Query(0, ge=0),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    return await investigation_service.list_investigations_for_user(
        db=db,
        user=current_user,
        status_filter=status_filter,
        limit=limit,
        offset=offset,
    )


@router.get("/{investigation_id}", response_model=InvestigationDetailRead)
async def get_investigation(
    investigation_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    return await investigation_service.get_investigation_with_auth(
        db=db,
        investigation_id=investigation_id,
        user=current_user,
    )


@router.patch("/{investigation_id}", response_model=InvestigationRead)
async def update_investigation(
    investigation_id: uuid.UUID,
    payload: InvestigationUpdate,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    return await investigation_service.update_investigation(
        db=db,
        investigation_id=investigation_id,
        payload=payload,
        user=current_user,
    )


@router.post("/{investigation_id}/notes", response_model=InvestigationNoteRead, status_code=status.HTTP_201_CREATED)
async def add_note(
    investigation_id: uuid.UUID,
    payload: InvestigationNoteCreate,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    return await investigation_service.add_investigation_note(
        db=db,
        investigation_id=investigation_id,
        payload=payload,
        user=current_user,
    )


@router.post("/{investigation_id}/escalate", response_model=InvestigationRead)
async def escalate_investigation(
    investigation_id: uuid.UUID,
    payload: InvestigationEscalate,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    return await investigation_service.escalate_investigation(
        db=db,
        investigation_id=investigation_id,
        payload=payload,
        user=current_user,
    )


@router.post("/{investigation_id}/resolve", response_model=InvestigationRead)
async def resolve_investigation(
    investigation_id: uuid.UUID,
    payload: InvestigationResolve,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    return await investigation_service.resolve_investigation(
        db=db,
        investigation_id=investigation_id,
        payload=payload,
        user=current_user,
    )


@router.post("/{investigation_id}/request-work", response_model=InvestigationRead)
async def request_further_work(
    investigation_id: uuid.UUID,
    instructions: str = Query(..., min_length=5),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    return await investigation_service.request_further_work(
        db=db,
        investigation_id=investigation_id,
        instructions=instructions,
        user=current_user,
    )
