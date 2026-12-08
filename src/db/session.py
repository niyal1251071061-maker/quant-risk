"""SQLAlchemy engine and session management with automatic SQLite fallback."""
from __future__ import annotations

import logging
from collections.abc import Generator

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from src.config import DATA_DIR, DATABASE_URL
from src.db.models import Base

logger = logging.getLogger(__name__)


def _build_engine(url: str) -> Engine:
    if url.startswith("sqlite"):
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        return create_engine(
            url, connect_args={"check_same_thread": False, "timeout": 15}, future=True
        )
    return create_engine(url, pool_pre_ping=True, future=True)


_engine: Engine = _build_engine(DATABASE_URL)
_backend_name: str = "sqlite" if DATABASE_URL.startswith("sqlite") else "postgresql"
SessionLocal = sessionmaker(bind=_engine, autoflush=False, autocommit=False, expire_on_commit=False)


def init_db() -> str:
    """Initialize database tables, falling back to local SQLite if primary DB is unreachable."""
    global _engine, _backend_name, SessionLocal
    try:
        with _engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        Base.metadata.create_all(bind=_engine)
        return _backend_name
    except Exception as exc:
        logger.warning("Primary DB unavailable; falling back to local SQLite: %s", exc)
        fallback_url = f"sqlite:///{(DATA_DIR / 'quant_risk.db').as_posix()}"
        _engine = _build_engine(fallback_url)
        _backend_name = "sqlite-fallback"
        SessionLocal = sessionmaker(
            bind=_engine, autoflush=False, autocommit=False, expire_on_commit=False
        )
        Base.metadata.create_all(bind=_engine)
        return _backend_name


def get_db_backend_name() -> str:
    """Return active database backend identifier."""
    return _backend_name


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a SQLAlchemy session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
