import base64
import binascii
import uuid
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import FileResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.dependencies import get_current_user, get_db
from app.models.user import User
from app.schemas.document import DocumentRead, DocumentUploadRequest
from app.services import document_service


router = APIRouter(
    tags=["Documents & Evidence"],
)


@router.post(
    "/investigations/{investigation_id}/documents",
    response_model=DocumentRead,
    status_code=status.HTTP_201_CREATED,
)
async def upload_document(
    investigation_id: uuid.UUID,
    payload: DocumentUploadRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    try:
        content_bytes = base64.b64decode(payload.file_content_base64)
    except (binascii.Error, ValueError):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid base64 encoding for file_content_base64",
        )

    return await document_service.upload_investigation_document(
        db=db,
        investigation_id=investigation_id,
        raw_filename=payload.file_name,
        content_bytes=content_bytes,
        document_type=payload.document_type,
        description=payload.description,
        user=current_user,
    )


@router.get(
    "/investigations/{investigation_id}/documents",
    response_model=list[DocumentRead],
)
async def list_documents(
    investigation_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    return await document_service.list_investigation_documents(
        db=db,
        investigation_id=investigation_id,
        user=current_user,
    )


@router.get(
    "/documents/{document_id}",
    response_model=DocumentRead,
)
async def get_document_metadata(
    document_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    doc, _ = await document_service.get_document_with_auth(
        db=db,
        document_id=document_id,
        user=current_user,
    )
    return doc


@router.get(
    "/documents/{document_id}/download",
)
async def download_document(
    document_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    doc, file_path = await document_service.get_document_with_auth(
        db=db,
        document_id=document_id,
        user=current_user,
    )
    await document_service.record_download_audit(
        db=db,
        document=doc,
        user=current_user,
    )
    return FileResponse(
        path=file_path,
        media_type=doc.mime_type,
        filename=doc.file_name,
    )
