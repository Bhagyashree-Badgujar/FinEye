import asyncio
import os
import sys
import unittest
import uuid
from unittest.mock import AsyncMock, MagicMock

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fastapi import HTTPException
from app.models.document import Document
from app.models.investigation import Investigation
from app.models.role import Role
from app.models.user import User
from app.services.document_service import (
    sanitize_filename,
    get_safe_storage_path,
    BASE_STORAGE_DIR,
    get_document_with_auth,
)


class TestPhase5ADocumentSecurity(unittest.TestCase):

    def test_sanitize_filename_and_path_traversal(self):
        # Path traversal attempts
        dangerous_names = [
            "../../etc/passwd",
            "..\\..\\windows\\system32\\cmd.exe",
            "folder/subfolder/file.pdf",
            "/absolute/root/file.pdf",
        ]
        for name in dangerous_names:
            clean = sanitize_filename(name)
            self.assertNotIn("/", clean)
            self.assertNotIn("\\", clean)
            self.assertNotIn("..", clean)

        # Path traversal detection in storage key
        with self.assertRaises(HTTPException) as ctx:
            get_safe_storage_path("../../escaped_file.pdf")
        self.assertEqual(ctx.exception.status_code, 400)

        # Valid key stays inside storage directory
        safe_key = f"{uuid.uuid4().hex}_evidence.pdf"
        safe_path = get_safe_storage_path(safe_key)
        self.assertTrue(safe_path.startswith(BASE_STORAGE_DIR))

    def test_cross_analyst_document_access_blocked(self):
        analyst_role = Role(id=1, name="ANALYST")
        user1 = User(id=uuid.uuid4(), company_id="ANL001", role=analyst_role)
        user2 = User(id=uuid.uuid4(), company_id="ANL002", role=analyst_role)

        inv = Investigation(
            id=uuid.uuid4(),
            alert_id=uuid.uuid4(),
            assigned_to=user1.id,  # Assigned to User 1
            status="UNDER_REVIEW",
            priority="HIGH",
        )

        doc = Document(
            id=uuid.uuid4(),
            investigation_id=inv.id,
            uploaded_by=user1.id,
            document_type="KYC_DOCUMENT",
            file_name="passport.pdf",
            storage_key=f"{uuid.uuid4().hex}_passport.pdf",
            mime_type="application/pdf",
            file_size=1024,
            version=1,
            is_current=True,
        )

        mock_db = AsyncMock()
        # Mock 1: document lookup returns doc
        res_doc = MagicMock()
        res_doc.scalar_one_or_none.return_value = doc
        # Mock 2: investigation lookup in get_investigation_with_auth returns inv
        res_inv = MagicMock()
        res_inv.scalar_one_or_none.return_value = inv

        mock_db.execute.side_effect = [res_doc, res_inv]

        # User 2 (unassigned analyst) attempting to access doc must be blocked with 403 Forbidden
        with self.assertRaises(HTTPException) as ctx:
            asyncio.run(
                get_document_with_auth(
                    db=mock_db,
                    document_id=doc.id,
                    user=user2,
                )
            )
        self.assertEqual(ctx.exception.status_code, 403)
        self.assertIn("access", ctx.exception.detail.lower())


if __name__ == "__main__":
    unittest.main()
