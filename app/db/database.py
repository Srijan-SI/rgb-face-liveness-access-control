"""
Module Purpose:
    SQLAlchemy 2.x connection pool and transactional session manager supporting
    local SQLite (default) and production PostgreSQL (`DATABASE_URL`).

Invoked By:
    `app/services/access_service.py` during startup initialization, user
    enrollment/deletion, adaptive template storage, audit logging, and `/api/health`.

Dependencies & Data Flow:
    Accepts normalized `DATABASE_URL` from `app/config.py`, creates an engine
    with dialect-appropriate pooling (`StaticPool` for in-memory SQLite;
    `pool_pre_ping=True` for PostgreSQL), and provides `session_scope()` for
    atomic commit/rollback semantics.

Configurable Parameters:
    `DATABASE_URL` (loaded from `.env`).
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.config import normalize_database_url
from app.db.models import Base


class DatabaseManager:
    """Thread-safe SQLAlchemy 2.x engine and session factory wrapper."""

    def __init__(self, database_url: str) -> None:
        self.database_url = normalize_database_url(database_url)
        self.engine: Engine = self._create_engine(self.database_url)
        self._session_factory = sessionmaker(
            bind=self.engine,
            autoflush=False,
            autocommit=False,
            expire_on_commit=False,
        )

    @staticmethod
    def _create_engine(url: str) -> Engine:
        """Instantiate an engine tuned for SQLite concurrency or PostgreSQL pooling."""
        if url.startswith("sqlite:"):
            kwargs: dict = {
                "connect_args": {"check_same_thread": False},
                "future": True,
            }
            if ":memory:" in url:
                kwargs["poolclass"] = StaticPool
            return create_engine(url, **kwargs)

        # PostgreSQL / production pooled connection with pre-ping resilience
        return create_engine(
            url,
            pool_pre_ping=True,
            pool_size=5,
            max_overflow=10,
            future=True,
        )

    @property
    def dialect_name(self) -> str:
        """Return active SQLAlchemy dialect name (`sqlite` or `postgresql`)."""
        return self.engine.dialect.name

    def init_db(self) -> None:
        """Create all relational ORM tables idempotently if absent."""
        Base.metadata.create_all(self.engine)

    @contextmanager
    def session_scope(self) -> Iterator[Session]:
        """Yield a transactional session that commits on success and rolls back on error."""
        session = self._session_factory()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def health_check(self) -> bool:
        """Execute a lightweight `SELECT 1` probe to confirm database availability."""
        try:
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return True
        except Exception:
            return False

    def dispose(self) -> None:
        """Close all pooled database connections during graceful shutdown."""
        self.engine.dispose()
