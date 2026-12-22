"""
SQLAlchemy engine & session manager supporting PostgreSQL via `DATABASE_URL`
and defaulting cleanly to local SQLite for zero-config development.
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
    """Thread-safe SQLAlchemy 2.x database manager for SQLite and PostgreSQL."""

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
        if url.startswith("sqlite:"):
            kwargs: dict = {
                "connect_args": {"check_same_thread": False},
                "future": True,
            }
            if ":memory:" in url:
                kwargs["poolclass"] = StaticPool
            return create_engine(url, **kwargs)

        # PostgreSQL / production pooled engine
        return create_engine(
            url,
            pool_pre_ping=True,
            pool_size=5,
            max_overflow=10,
            future=True,
        )

    @property
    def dialect_name(self) -> str:
        return self.engine.dialect.name

    def init_db(self) -> None:
        """Create all ORM tables idempotently."""
        Base.metadata.create_all(self.engine)

    @contextmanager
    def session_scope(self) -> Iterator[Session]:
        """Provide a transactional SQLAlchemy session scope."""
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
        """Verify live database connectivity using a parameterized ping query."""
        try:
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return True
        except Exception:
            return False

    def dispose(self) -> None:
        self.engine.dispose()
