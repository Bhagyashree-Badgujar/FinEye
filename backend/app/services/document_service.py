import os
import re
import uuid
from datetime import datetime
from fastapi import HTTPException, UploadFile, status
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.document import Document
from app.models.investigation import Investigation
from app.models.user import User
from app.services.audit_service import log_audit_event
from app.services.investigation_service import get_investigation_with_auth

# Dedicated private storage directory outside frontend/public root
BASE_STORAGE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "storage", "documents"))
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_MIME_TYPES = {
    "application/pdf": [".pdf"],
    "image/png": [".png"],
    "image/jpeg": [".jpg", ".jpeg"],
}
PDF_MAGIC_BYTES = b"%PDF-"


def sanitize_filename(filename: str) -> str:
    # Strip any directory components
    clean_name = os.path.basename(filename)
    # Remove potentially dangerous characters, allow only letters, digits, dots, hyphens, underscores
    clean_name = re.sub(r"[^\w.\-]", "_", clean_name)
    if not clean_name or clean_name.startswith("."):
        clean_name = f"document_{uuid.uuid4().hex[:8]}.pdf"
    return clean_name[:200]


def get_safe_storage_path(storage_key: str) -> str:
    target_path = os.path.abspath(os.path.join(BASE_STORAGE_DIR, storage_key))
    # Path traversal check
    if os.path.commonpath([BASE_STORAGE_DIR, target_path]) != BASE_STORAGE_DIR:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid storage key detected",
        )
    return target_path


async def upload_investigation_document(
    db: AsyncSession,
    investigation_id: uuid.UUID,
    raw_filename: str,
    content_bytes: bytes,
    document_type: str,
    description: str | None,
    user: User,
) -> Document:
    # 1. Authorize investigation access
    inv = await get_investigation_with_auth(db, investigation_id, user)

    if inv.status in {"RESOLVED", "CLOSED"}:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Cannot upload evidence to an investigation that is {inv.status}",
        )

    # 2. Validate filename and extension
    safe_name = sanitize_filename(raw_filename)
    _, ext = os.path.splitext(safe_name.lower())

    # Map extension to content_type
    ext_to_mime = {
        ".pdf": "application/pdf",
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
    }
    content_type = ext_to_mime.get(ext)
    if not content_type:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported file extension ({ext}). Allowed formats: .pdf, .png, .jpg, .jpeg",
        )

    # 3. Check size and magic bytes
    file_size = len(content_bytes)

    if file_size == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty",
        )
    if file_size > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds maximum allowed size of {MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB",
        )

    # Validate PDF signature
    if content_type == "application/pdf" and not content_bytes.startswith(PDF_MAGIC_BYTES):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Corrupted or invalid PDF header signature",
        )

    # 4. Generate unique safe storage key
    storage_key = f"{uuid.uuid4().hex}_{safe_name}"
    os.makedirs(BASE_STORAGE_DIR, exist_ok=True)
    target_path = get_safe_storage_path(storage_key)

    # 5. Check versioning for same document_type and file_name in this investigation
    existing_versions_res = await db.execute(
        select(Document)
        .where(
            Document.investigation_id == inv.id,
            Document.file_name == safe_name,
            Document.document_type == document_type,
        )
        .order_by(Document.version.desc())
    )
    existing_docs = existing_versions_res.scalars().all()
    next_version = 1
    if existing_docs:
        next_version = existing_docs[0].version + 1
        # Mark previous versions as not current
        for prev in existing_docs:
            prev.is_current = False

    # 6. Write file to disk with rollback safety
    try:
        with open(target_path, "wb") as f:
            f.write(content)
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to store file on disk: {str(e)}",
        )

    # 7. Persist document metadata in DB
    doc_record = Document(
        investigation_id=inv.id,
        uploaded_by=user.id,
        document_type=document_type,
        file_name=safe_name,
        storage_key=storage_key,
        mime_type=content_type,
        file_size=file_size,
        description=description,
        version=next_version,
        is_current=True,
    )
    db.add(doc_record)

    try:
        await log_audit_event(
            db=db,
            user_id=user.id,
            action="UPLOAD_DOCUMENT",
            resource_type="document",
            resource_id=doc_record.id,
            details={
                "investigation_id": str(inv.id),
                "file_name": safe_name,
                "file_size": file_size,
                "version": next_version,
                "document_type": document_type,
            },
        )
        await db.commit()
        await db.refresh(doc_record)
    except Exception as e:
        # Atomic cleanup: remove written file if DB commit fails to prevent orphaned files
        if os.path.exists(target_path):
            os.remove(target_path)
        await db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to record document metadata in database",
        )

    return doc_record


async def list_investigation_documents(
    db: AsyncSession,
    investigation_id: uuid.UUID,
    user: User,
) -> list[Document]:
    # Ensure user has permission to inspect this investigation
    await get_investigation_with_auth(db, investigation_id, user)

    res = await db.execute(
        select(Document)
        .where(Document.investigation_id == investigation_id)
        .order_by(Document.created_at.desc())
    )
    return list(res.scalars().all())


async def get_document_with_auth(
    db: AsyncSession,
    document_id: uuid.UUID,
    user: User,
) -> tuple[Document, str]:
    res = await db.execute(
        select(Document).where(Document.id == document_id)
    )
    doc = res.scalar_one_or_none()
    if doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found",
        )

    # Authorize through the associated investigation
    await get_investigation_with_auth(db, doc.investigation_id, user)

    file_path = get_safe_storage_path(doc.storage_key)
    if not os.path.exists(file_path):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Underlying document file is missing from storage",
        )

    return doc, file_path


async def record_download_audit(
    db: AsyncSession,
    document: Document,
    user: User,
) -> None:
    await log_audit_event(
        db=db,
        user_id=user.id,
        action="DOWNLOAD_DOCUMENT",
        resource_type="document",
        resource_id=document.id,
        details={
            "investigation_id": str(document.investigation_id),
            "file_name": document.file_name,
            "version": document.version,
        },
    )
    await db.commit()
