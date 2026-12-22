"""
Module Purpose:
    Symmetric authenticated encryption at rest for 512-D facial embedding
    vectors persisted in SQLAlchemy (`FaceEmbedding.embedding_json`). Uses
    Fernet (AES-128-CBC + HMAC-SHA256) from `cryptography` when an
    `EMBEDDING_ENCRYPTION_KEY` is configured.

Invoked By:
    `app/services/access_service.py` when serializing embeddings into the
    database and hydrating the in-memory `FaceRecognizer` gallery on startup.

Dependencies & Data Flow:
    Receives unit-normalized `np.ndarray` float32 embeddings -> serializes to
    compact JSON -> optionally encrypts with Fernet (`fernet:<token>`) ->
    persists to SQLite/PostgreSQL. Reverses transparently on load.

Configurable Parameters:
    `EMBEDDING_ENCRYPTION_KEY` (URL-safe base64 32-byte Fernet key from `.env`).
"""

from __future__ import annotations

import json

import numpy as np
from cryptography.fernet import Fernet, InvalidToken

ENCRYPTED_PREFIX = "fernet:"


class EmbeddingCipher:
    """Encrypts and decrypts serialized 512-D biometric vectors at rest."""

    def __init__(self, fernet_key: str | None = None) -> None:
        self._fernet: Fernet | None = None
        if fernet_key:
            try:
                self._fernet = Fernet(fernet_key.encode("utf-8"))
            except (ValueError, TypeError) as exc:
                raise ValueError(
                    "Invalid EMBEDDING_ENCRYPTION_KEY. Generate a valid Fernet key via: "
                    'python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"'
                ) from exc

    @property
    def enabled(self) -> bool:
        """Return True when Fernet encryption at rest is active."""
        return self._fernet is not None

    def serialize(self, embedding: np.ndarray) -> str:
        """Encode a 512-D embedding vector to JSON and encrypt if configured."""
        payload = json.dumps([round(float(x), 6) for x in embedding.tolist()])
        if self._fernet is None:
            return payload
        token = self._fernet.encrypt(payload.encode("utf-8")).decode("ascii")
        return f"{ENCRYPTED_PREFIX}{token}"

    def deserialize(self, stored_value: str) -> np.ndarray:
        """
        Decode a stored embedding payload back into a unit-ready float32 vector.
        Supports both Fernet-encrypted payloads (`fernet:...`) and legacy
        plaintext JSON payloads so encryption can be enabled without data loss.
        """
        raw = stored_value.strip()
        if raw.startswith(ENCRYPTED_PREFIX):
            if self._fernet is None:
                raise RuntimeError(
                    "Encountered encrypted FaceEmbedding row but EMBEDDING_ENCRYPTION_KEY is not configured."
                )
            token = raw[len(ENCRYPTED_PREFIX) :].encode("ascii")
            try:
                raw = self._fernet.decrypt(token).decode("utf-8")
            except InvalidToken as exc:
                raise RuntimeError(
                    "Failed to decrypt FaceEmbedding payload: verify EMBEDDING_ENCRYPTION_KEY."
                ) from exc
        values = json.loads(raw)
        return np.asarray(values, dtype=np.float32)
