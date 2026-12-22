"""
Module Purpose:
    Public exports for the database persistence and encryption-at-rest layer.

Invoked By:
    `app/services/access_service.py` and `tests/test_security_and_api.py`.

Dependencies & Data Flow:
    Re-exports `DatabaseManager`, `EmbeddingCipher`, and SQLAlchemy ORM models.

Configurable Parameters:
    `DATABASE_URL` and `EMBEDDING_ENCRYPTION_KEY` via `app.config.Settings`.
"""

from app.db.crypto import EmbeddingCipher
from app.db.database import DatabaseManager
from app.db.models import AccessLog, Base, DeviceNode, FaceEmbedding, User

__all__ = [
    "AccessLog",
    "Base",
    "DatabaseManager",
    "DeviceNode",
    "EmbeddingCipher",
    "FaceEmbedding",
    "User",
]
