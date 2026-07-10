"""
Database initialisation module.

Reads ``schema.sql`` and executes it against the configured Neon PostgreSQL
database.  All statements use ``IF NOT EXISTS`` so the function is idempotent
and safe to call on every pipeline run.
"""

import logging
import os

from sqlalchemy import text

from config.database import engine

logger = logging.getLogger("quant_risk.init_db")

_SCHEMA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "schema.sql")


def initialize_database() -> None:
    """
    Initialise the database by executing ``schema.sql``.

    Creates all required tables and indexes if they do not already exist.
    This function is called automatically at the start of every pipeline run.
    """
    logger.info("Initialising database schema …")

    if not os.path.exists(_SCHEMA_PATH):
        raise FileNotFoundError(f"Schema file not found: {_SCHEMA_PATH}")

    with open(_SCHEMA_PATH, "r", encoding="utf-8") as fh:
        schema_sql = fh.read()

    # Execute each statement individually (some drivers don't support
    # multi-statement execution via a single text() call).
    statements = [
        stmt.strip() for stmt in schema_sql.split(";") if stmt.strip()
    ]

    with engine.connect() as conn:
        for stmt in statements:
            conn.execute(text(stmt))
        conn.commit()

    logger.info("Database schema initialised successfully.")
