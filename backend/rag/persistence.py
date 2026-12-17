"""
Persistence stage - stores verified answers for audit using SQLite (`USE_SQLITE=true`)
without overwriting Phase 4B tables, or PostgreSQL when configured.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..config import get_settings
from .contracts import PersistenceRecord

logger = logging.getLogger(__name__)

_SQLITE_RAG_ANSWERS_SCHEMA = """
CREATE TABLE IF NOT EXISTS rag_answers (
    id TEXT PRIMARY KEY,
    query TEXT NOT NULL,
    answer TEXT NOT NULL,
    citations_json TEXT,
    phone TEXT,
    session_id TEXT,
    strategy TEXT,
    verification_status TEXT,
    verification_confidence REAL,
    created_at TEXT NOT NULL,
    metadata_json TEXT
);
"""


def _sqlite_persist(record: PersistenceRecord) -> bool:
    cfg = get_settings()
    if not cfg.use_sqlite:
        return False
    db_path = Path(cfg.sqlite_db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    try:
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.executescript(_SQLITE_RAG_ANSWERS_SCHEMA)
        created = (
            record.created_at.isoformat()
            if hasattr(record.created_at, "isoformat")
            else datetime.now(timezone.utc).replace(microsecond=0).isoformat()
        )
        with conn:
            conn.execute(
                """
                INSERT INTO rag_answers (
                    id, query, answer, citations_json, phone, session_id,
                    strategy, verification_status, verification_confidence,
                    created_at, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    answer = excluded.answer,
                    verification_status = excluded.verification_status,
                    verification_confidence = excluded.verification_confidence
                """,
                (
                    str(record.id),
                    record.query,
                    record.answer,
                    json.dumps(record.citations, ensure_ascii=False),
                    record.phone,
                    record.session_id,
                    record.strategy.value,
                    record.verification_status.value,
                    float(record.verification_confidence),
                    created,
                    json.dumps(record.metadata, ensure_ascii=False, default=str),
                ),
            )
        return True
    finally:
        conn.close()


async def persist(record: PersistenceRecord) -> bool:
    """Persist verified answer record to SQLite (when USE_SQLITE=true) or PostgreSQL."""
    cfg = get_settings()
    if cfg.use_sqlite:
        try:
            return await asyncio.to_thread(_sqlite_persist, record)
        except Exception as e:
            logger.error("[Persistence] SQLite store failed: %s", e)
            return False

    from ..db import pg_execute

    try:
        await _ensure_table()
        query = """
        INSERT INTO rag_answers (
            id, query, answer, citations, phone, session_id,
            strategy, verification_status, verification_confidence,
            created_at, metadata
        ) VALUES (
            %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
        )
        ON CONFLICT (id) DO UPDATE SET
            answer = EXCLUDED.answer,
            verification_status = EXCLUDED.verification_status,
            verification_confidence = EXCLUDED.verification_confidence
        """
        pg_execute(
            query,
            (
                record.id,
                record.query,
                record.answer,
                json.dumps(record.citations),
                record.phone,
                record.session_id,
                record.strategy.value,
                record.verification_status.value,
                record.verification_confidence,
                record.created_at,
                json.dumps(record.metadata),
            ),
        )
        return True
    except Exception as e:
        logger.error("[Persistence] Failed to persist record: %s", e)
        return False


async def _ensure_table() -> None:
    from ..db import pg_execute

    query = """
    CREATE TABLE IF NOT EXISTS rag_answers (
        id UUID PRIMARY KEY,
        query TEXT NOT NULL,
        answer TEXT NOT NULL,
        citations JSONB,
        phone VARCHAR(20),
        session_id VARCHAR(100),
        strategy VARCHAR(50),
        verification_status VARCHAR(50),
        verification_confidence FLOAT,
        created_at TIMESTAMP DEFAULT NOW(),
        metadata JSONB
    )
    """
    pg_execute(query)
