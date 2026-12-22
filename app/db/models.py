"""
Module Purpose:
    SQLAlchemy 2.x ORM schema defining `User`, `FaceEmbedding`, `DeviceNode`,
    and `AccessLog` tables for zero-photo biometric storage and multi-door
    PostgreSQL / SQLite scalability.

Invoked By:
    `app/db/database.py` (DDL table initialization),
    `app/services/access_service.py` (parameterized CRUD), and `tests/`.

Dependencies & Data Flow:
    Maps in-memory biometric entities (user identity, encrypted 512-D ArcFace
    vectors, edge camera nodes, and immutable access audit records) to
    relational tables with explicit foreign keys and cascading deletes.

Configurable Parameters:
    Schema is engine-agnostic and driven by `DATABASE_URL` via `DatabaseManager`.
"""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utc_now() -> datetime:
    """Return timezone-aware UTC timestamp for consistent multi-region audit logs."""
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """Declarative base shared by all relational ORM models."""


class User(Base):
    """Registered individual authorized for biometric facility entry."""

    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    folder_name: Mapped[str] = mapped_column(
        String(64), unique=True, nullable=False, index=True
    )
    display_name: Mapped[str] = mapped_column(String(120), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False
    )

    embeddings: Mapped[list["FaceEmbedding"]] = relationship(
        back_populates="user",
        cascade="all, delete-orphan",
    )
    access_logs: Mapped[list["AccessLog"]] = relationship(back_populates="user")


class FaceEmbedding(Base):
    """
    Zero-photo biometric template storing only a 512-D CLAHE-normalized ArcFace
    vector (plaintext JSON or Fernet-encrypted token) with no raw image on disk.
    """

    __tablename__ = "face_embeddings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    angle: Mapped[str] = mapped_column(String(32), nullable=False)
    # Logical template identifier (e.g., "Jane_Doe/front"); no filesystem image is persisted.
    image_rel_path: Mapped[str] = mapped_column(
        String(255), unique=True, nullable=False
    )
    embedding_json: Mapped[str] = mapped_column(Text, nullable=False)
    mean_luminance: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    is_adaptive: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    model_name: Mapped[str] = mapped_column(
        String(32), default="ArcFace", nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )

    user: Mapped["User"] = relationship(back_populates="embeddings")


class DeviceNode(Base):
    """Registered IoT / edge camera terminal supporting multi-entrance deployments."""

    __tablename__ = "device_nodes"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    node_id: Mapped[str] = mapped_column(
        String(64), unique=True, nullable=False, index=True
    )
    location: Mapped[str] = mapped_column(
        String(120), default="Main Office Entrance", nullable=False
    )
    camera_source: Mapped[str] = mapped_column(
        String(64), default="host:1", nullable=False
    )
    status: Mapped[str] = mapped_column(String(32), default="offline", nullable=False)
    last_heartbeat_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )

    access_logs: Mapped[list["AccessLog"]] = relationship(back_populates="device_node")


class AccessLog(Base):
    """Immutable relational audit trail of verified access grant events."""

    __tablename__ = "access_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True
    )
    device_node_id: Mapped[int | None] = mapped_column(
        Integer,
        ForeignKey("device_nodes.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    person_name: Mapped[str] = mapped_column(String(120), nullable=False, index=True)
    distance_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    liveness_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    status: Mapped[str] = mapped_column(
        String(64), default="ACCESS GRANTED", nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False, index=True
    )

    user: Mapped["User | None"] = relationship(back_populates="access_logs")
    device_node: Mapped["DeviceNode | None"] = relationship(
        back_populates="access_logs"
    )
