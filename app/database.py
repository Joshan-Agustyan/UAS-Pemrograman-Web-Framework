"""Koneksi PostgreSQL (SQLAlchemy 2.x). URL diambil dari DATABASE_URL, bukan ditulis di kode."""
from __future__ import annotations

from collections.abc import Iterator

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker


class Base(DeclarativeBase):
    pass


class DatabaseNotConfiguredError(RuntimeError):
    """DATABASE_URL belum diisi atau engine belum diinisialisasi."""


_engine: Engine | None = None
_session_factory: sessionmaker[Session] | None = None


def init_engine(database_url: str) -> Engine:
    global _engine, _session_factory
    if not database_url:
        raise DatabaseNotConfiguredError(
            "DATABASE_URL is empty. Copy .env.example to .env and set your PostgreSQL connection string.")
    _engine = create_engine(database_url, pool_pre_ping=True)
    _session_factory = sessionmaker(bind=_engine, autoflush=False, expire_on_commit=False)
    return _engine


def check_connection() -> None:
    """Melempar exception bila database tidak dapat dihubungi."""
    if _engine is None:
        raise DatabaseNotConfiguredError("Database engine has not been initialised.")
    with _engine.connect() as conn:
        conn.execute(text("SELECT 1"))


def dispose_engine() -> None:
    global _engine, _session_factory
    if _engine is not None:
        _engine.dispose()
    _engine, _session_factory = None, None


def get_db() -> Iterator[Session]:
    """Dependency FastAPI: satu session per request."""
    if _session_factory is None:
        raise DatabaseNotConfiguredError(
            "The database is not connected. Check DATABASE_URL in your .env file and that PostgreSQL is running.")
    db = _session_factory()
    try:
        yield db
    finally:
        db.close()


def get_db_optional() -> Iterator[Session | None]:
    """Seperti get_db, tetapi menghasilkan None bila database belum dikonfigurasi (halaman Home/Dashboard)."""
    if _session_factory is None:
        yield None
        return
    db = _session_factory()
    try:
        yield db
    finally:
        db.close()
