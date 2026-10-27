"""
Database connection and session management.

Creates a SQLAlchemy engine and session factory from the ``DATABASE_URL``
environment variable with automatic dialect normalization (e.g. converting
``postgres://`` to ``postgresql+psycopg2://`` for Neon and cloud PostgreSQL).

Features:
- Protocol normalization: ensures compatibility with SQLAlchemy 2.0+
- Connection resilience: enables ``pool_pre_ping=True`` for Neon serverless auto-suspend
- Session safety: uses ``expire_on_commit=False`` and ``autoflush=False``
- Robust transaction context manager: ``get_session()`` with commit/rollback/close guarantees
- Health diagnostic helper: ``test_connection()``
"""

import logging
import os
from contextlib import contextmanager
from typing import Generator, Optional

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import NullPool

from config.settings import settings

logger = logging.getLogger("quant_risk.database")


# ---------------------------------------------------------------------------
# Database URL Normalization
# ---------------------------------------------------------------------------

def get_database_url() -> str:
    """
    Retrieve and normalize the database URL.

    Converts legacy ``postgres://`` prefixes (commonly emitted by Neon,
    Heroku, Supabase, and Render) to standard ``postgresql+psycopg2://``
    or ``postgresql://`` to comply with SQLAlchemy 2.0 dialect requirements.

    Returns:
        Normalized connection string, or empty string if not configured.
    """
    raw_url = getattr(settings, "DATABASE_URL", None) or os.environ.get("DATABASE_URL", "")
    if not raw_url:
        return ""

    url = raw_url.strip()

    # Handle postgres:// -> postgresql+psycopg2://
    if url.startswith("postgres://"):
        url = "postgresql+psycopg2://" + url[len("postgres://"):]
    elif url.startswith("postgresql://") and not url.startswith("postgresql+"):
        url = "postgresql+psycopg2://" + url[len("postgresql://"):]

    return url


# ---------------------------------------------------------------------------
# Engine Initialization
# ---------------------------------------------------------------------------

def _create_engine() -> Engine:
    """
    Create a SQLAlchemy engine with serverless Neon PostgreSQL optimizations.

    Includes:
    - ``pool_pre_ping=True``: Validates connection health before checkout,
      preventing disconnect errors when Neon compute endpoints wake from sleep.
    - ``connect_timeout=10``: Avoids hanging on unreachable network routes.
    - Fallback in-memory SQLite if DATABASE_URL is not yet configured, allowing
      safe imports during testing or local development setup.
    """
    url = get_database_url()

    if not url:
        logger.warning(
            "DATABASE_URL is not configured. Initializing fallback in-memory SQLite engine. "
            "Please set DATABASE_URL in your .env file for Neon PostgreSQL persistence."
        )
        return create_engine(
            "sqlite:///:memory:",
            echo=False,
            future=True,
        )

    # Arguments for PostgreSQL connections
    connect_args = {}
    if "postgresql" in url:
        connect_args["connect_timeout"] = 10

    try:
        return create_engine(
            url,
            poolclass=NullPool,
            pool_pre_ping=True,  # Crucial for Neon auto-suspend resilience
            connect_args=connect_args,
            future=True,
        )
    except Exception as exc:
        logger.error(f"Failed to create SQLAlchemy engine with URL: {exc}")
        raise


engine: Engine = _create_engine()

# ---------------------------------------------------------------------------
# Session Factory
# ---------------------------------------------------------------------------

SessionLocal = sessionmaker(
    bind=engine,
    autocommit=False,
    autoflush=False,
    expire_on_commit=False,  # Prevents DetachedInstanceError after session commit
)


# ---------------------------------------------------------------------------
# Session Context Manager
# ---------------------------------------------------------------------------

@contextmanager
def get_session() -> Generator[Session, None, None]:
    """
    Provide a transactional database session with robust lifecycle management.

    Behavior:
    - Commits transaction automatically on successful block exit.
    - Rolls back on any exception without masking the original traceback.
    - Always closes the session to return connection to the pool.

    Usage::

        with get_session() as session:
            session.execute(...)
    """
    if not get_database_url():
        logger.warning("Operating session without persistent DATABASE_URL configured.")

    session: Session = SessionLocal()
    try:
        yield session
        if session.is_active:
            session.commit()
    except Exception as exc:
        try:
            if session.is_active:
                session.rollback()
        except Exception as rb_exc:
            logger.warning(f"Error during session rollback: {rb_exc}")
        logger.error(f"Transaction failed and was rolled back: {exc}")
        raise
    finally:
        session.close()


# ---------------------------------------------------------------------------
# Health Diagnostic Helper
# ---------------------------------------------------------------------------

def test_connection() -> bool:
    """
    Verify that the database is reachable and can execute queries.

    Returns:
        True if 'SELECT 1' executes successfully, False otherwise.
    """
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception as exc:
        logger.warning(f"Database connection check failed: {exc}")
        return False
