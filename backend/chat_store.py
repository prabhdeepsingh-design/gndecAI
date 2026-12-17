# backend/chat_store.py
"""
Chat session & history store supporting PostgreSQL (when configured) and
non-destructive SQLite tables inside `SQLITE_DB_PATH` when `USE_SQLITE=true`.
Preserves all existing `documents`, `chunks`, and `chunk_embeddings` tables.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List, Optional

from .config import get_settings
from .db import pg_execute

logger = logging.getLogger(__name__)

_SQLITE_CHAT_SCHEMA = """
CREATE TABLE IF NOT EXISTS chat_sessions (
    phone TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    closed_at TEXT
);

CREATE TABLE IF NOT EXISTS chat_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    phone TEXT NOT NULL,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL,
    message TEXT NOT NULL,
    created_at TEXT NOT NULL,
    sources_json TEXT
);

CREATE INDEX IF NOT EXISTS idx_chat_history_lookup
    ON chat_history(phone, session_id, id DESC);
"""


def _ensure_sqlite_migrations(conn: sqlite3.Connection) -> None:
    """Safely add non-destructive columns to existing SQLite tables if missing."""
    cols = {row[1] for row in conn.execute("PRAGMA table_info(chat_history)").fetchall()}
    if "sources_json" not in cols:
        conn.execute("ALTER TABLE chat_history ADD COLUMN sources_json TEXT;")


def _serialize_compact_sources(sources: Optional[list[dict[str, Any]]]) -> Optional[str]:
    """Serialize compact real source metadata (never leaking private data or large chunks)."""
    if not sources:
        return None
    compact: list[dict[str, Any]] = []
    for item in sources:
        if not isinstance(item, dict):
            continue
        compact.append(
            {
                "index": item.get("index"),
                "parent_doc_id": item.get("parent_doc_id") or "",
                "original_record_id": item.get("original_record_id") or "",
                "group_key": item.get("group_key") or "",
                "source_file": item.get("source_file") or "",
                "file_name": item.get("file_name") or "",
                "category": item.get("category") or "",
                "question": item.get("question") or "",
                "section": item.get("section") or "",
                "page_ref": item.get("page_ref") or "",
                "last_updated": item.get("last_updated") or "",
                "doc_url": item.get("doc_url") or "",
                "source_classification": item.get("source_classification") or "",
                "source_reliability": item.get("source_reliability") or "",
                "source_badge": item.get("source_badge") or "",
                "is_confirmed_policy": bool(item.get("is_confirmed_policy", False)),
                "is_archived": bool(item.get("is_archived", False)),
                "is_future": bool(item.get("is_future", False)),
                "recency_status": item.get("recency_status") or "",
                "has_fee_conflict": bool(item.get("has_fee_conflict", False)),
                "fee_conflict_note": item.get("fee_conflict_note") or "",
                "chunk_count": int(item.get("chunk_count") or 1),
                "record_count": int(item.get("record_count") or 1),
                "record_ids": list(item.get("record_ids") or [])[:12],
                "record_titles": list(item.get("record_titles") or [])[:6],
            }
        )
    return json.dumps(compact, ensure_ascii=False) if compact else None


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _sqlite_enabled() -> bool:
    cfg = get_settings()
    return bool(cfg.use_sqlite)


def _get_sqlite_conn() -> Optional[sqlite3.Connection]:
    cfg = get_settings()
    if not cfg.use_sqlite:
        return None
    db_path = Path(cfg.sqlite_db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout = 30000;")
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA synchronous = NORMAL;")
    conn.executescript(_SQLITE_CHAT_SCHEMA)
    _ensure_sqlite_migrations(conn)
    return conn


def _sqlite_register_session(phone: str, session_id: str) -> None:
    conn = _get_sqlite_conn()
    if conn is None:
        return
    try:
        with conn:
            conn.execute(
                """
                INSERT INTO chat_sessions (phone, session_id, is_active, created_at, closed_at)
                VALUES (?, ?, 1, ?, NULL)
                ON CONFLICT(phone) DO UPDATE SET
                    session_id = excluded.session_id,
                    is_active = 1,
                    closed_at = NULL
                """,
                (phone, session_id, _utc_now()),
            )
    finally:
        conn.close()


def _sqlite_save_message(
    phone: str,
    session_id: str,
    role: str,
    message: str,
    sources: Optional[list[dict[str, Any]]] = None,
) -> None:
    conn = _get_sqlite_conn()
    if conn is None:
        return
    try:
        now = _utc_now()
        sources_json = _serialize_compact_sources(sources) if role == "assistant" else None
        with conn:
            conn.execute(
                """
                INSERT INTO chat_sessions (phone, session_id, is_active, created_at, closed_at)
                VALUES (?, ?, 1, ?, NULL)
                ON CONFLICT(phone) DO UPDATE SET
                    session_id = excluded.session_id,
                    is_active = 1,
                    closed_at = NULL
                """,
                (phone, session_id, now),
            )
            conn.execute(
                """
                INSERT INTO chat_history (phone, session_id, role, message, created_at, sources_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (phone, session_id, role, message, now, sources_json),
            )
    finally:
        conn.close()


def _sqlite_get_history(phone: str, session_id: str, limit: int = 50) -> list[dict[str, Any]]:
    conn = _get_sqlite_conn()
    if conn is None:
        return []
    try:
        rows = conn.execute(
            """
            SELECT role, message, created_at, sources_json
            FROM chat_history
            WHERE phone = ? AND session_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (phone, session_id, limit),
        ).fetchall()
        out: list[dict[str, Any]] = []
        for r in reversed(rows):
            item = dict(r)
            raw_sources = item.pop("sources_json", None)
            if raw_sources:
                try:
                    parsed = json.loads(raw_sources)
                    item["sources"] = parsed if isinstance(parsed, list) else []
                except Exception:
                    item["sources"] = []
            else:
                item["sources"] = []
            out.append(item)
        return out
    finally:
        conn.close()


def _sqlite_list_sessions(phone: str) -> list[dict[str, Any]]:
    conn = _get_sqlite_conn()
    if conn is None:
        return []
    try:
        rows = conn.execute(
            """
            SELECT session_id, MAX(created_at) AS last_activity
            FROM (
                SELECT session_id, created_at FROM chat_history WHERE phone = ?
                UNION ALL
                SELECT session_id, created_at FROM chat_sessions WHERE phone = ?
            )
            GROUP BY session_id
            ORDER BY last_activity DESC
            """,
            (phone, phone),
        ).fetchall()
        result: list[dict[str, Any]] = []
        for row in rows:
            sid = row["session_id"]
            msg_row = conn.execute(
                """
                SELECT message FROM chat_history
                WHERE phone = ? AND session_id = ? AND role = 'user'
                ORDER BY id DESC LIMIT 1
                """,
                (phone, sid),
            ).fetchone()
            q = msg_row["message"] if msg_row else ""
            title = q[:30] + "..." if q and len(q) > 30 else (q or "New Chat")
            result.append({"id": sid, "title": title})
        return result
    finally:
        conn.close()


def _sqlite_get_or_create_session_id(phone: str) -> str:
    conn = _get_sqlite_conn()
    if conn is None:
        return f"session_{uuid.uuid4().hex}"
    try:
        row = conn.execute(
            "SELECT session_id FROM chat_sessions WHERE phone = ? AND is_active = 1 LIMIT 1",
            (phone,),
        ).fetchone()
        if row:
            return str(row["session_id"])
        new_sid = f"session_{uuid.uuid4().hex}"
        with conn:
            conn.execute(
                """
                INSERT INTO chat_sessions (phone, session_id, is_active, created_at, closed_at)
                VALUES (?, ?, 1, ?, NULL)
                ON CONFLICT(phone) DO UPDATE SET
                    session_id = excluded.session_id,
                    is_active = 1,
                    closed_at = NULL
                """,
                (phone, new_sid, _utc_now()),
            )
        return new_sid
    finally:
        conn.close()


def _sqlite_close_sessions(phone: str) -> List[str]:
    conn = _get_sqlite_conn()
    if conn is None:
        return []
    try:
        hist_rows = conn.execute(
            "SELECT DISTINCT session_id FROM chat_history WHERE phone = ?", (phone,)
        ).fetchall()
        sess_rows = conn.execute(
            "SELECT session_id FROM chat_sessions WHERE phone = ?", (phone,)
        ).fetchall()
        sids = list({r["session_id"] for r in hist_rows} | {r["session_id"] for r in sess_rows})
        with conn:
            conn.execute(
                "UPDATE chat_sessions SET is_active = 0, closed_at = ? WHERE phone = ?",
                (_utc_now(), phone),
            )
        return sids
    finally:
        conn.close()


async def register_session(phone: str, session_id: str) -> None:
    if _sqlite_enabled():
        await asyncio.to_thread(_sqlite_register_session, phone, session_id)
        return

    query = """
    INSERT INTO chat_sessions (phone, session_id, is_active, closed_at)
    VALUES (%s, %s, TRUE, NULL)
    ON CONFLICT (phone)
    DO UPDATE SET session_id = EXCLUDED.session_id, is_active = TRUE, closed_at = NULL
    """
    try:
        await asyncio.to_thread(pg_execute, query, (phone, session_id))
    except Exception as e:
        logger.warning("Could not register session in Postgres: %s", e)


async def save_message(
    phone: str,
    session_id: str,
    role: str,
    message: str,
    sources: Optional[list[dict[str, Any]]] = None,
) -> None:
    if _sqlite_enabled():
        try:
            await asyncio.to_thread(_sqlite_save_message, phone, session_id, role, message, sources)
        except Exception as e:
            logger.warning("Could not save message in SQLite: %s", e)
        return

    try:
        await register_session(phone, session_id)
        query = """
        INSERT INTO chat_history (phone, session_id, role, message)
        VALUES (%s, %s, %s, %s)
        """
        await asyncio.to_thread(pg_execute, query, (phone, session_id, role, message))
    except Exception as e:
        logger.warning("Could not save message in Postgres: %s", e)


async def get_session_history(phone: str, session_id: str, limit: int = 50):
    if _sqlite_enabled():
        try:
            return await asyncio.to_thread(_sqlite_get_history, phone, session_id, limit)
        except Exception as e:
            logger.warning("Could not fetch SQLite history: %s", e)
            return []

    query = """
    SELECT role, message, created_at
    FROM chat_history
    WHERE phone = %s AND session_id = %s
    ORDER BY created_at DESC
    LIMIT %s
    """
    try:
        rows = await asyncio.to_thread(pg_execute, query, (phone, session_id, limit), True)
        return list(reversed(rows or []))
    except Exception as e:
        logger.warning("Could not fetch session history from Postgres: %s", e)
        return []


async def list_sessions(phone: str):
    if _sqlite_enabled():
        try:
            return await asyncio.to_thread(_sqlite_list_sessions, phone)
        except Exception as e:
            logger.warning("Could not list SQLite sessions: %s", e)
            return []

    query = """
    WITH saved_sessions AS (
        SELECT session_id, MAX(created_at) AS last_activity
        FROM chat_history
        WHERE phone = %s
        GROUP BY session_id
    ),
    active_session AS (
        SELECT session_id, created_at AS last_activity
        FROM chat_sessions
        WHERE phone = %s
    ),
    combined_sessions AS (
        SELECT * FROM saved_sessions
        UNION ALL
        SELECT * FROM active_session
    ),
    unique_sessions AS (
        SELECT session_id, MAX(last_activity) as last_activity
        FROM combined_sessions
        GROUP BY session_id
    )
    SELECT u.session_id,
           (SELECT message FROM chat_history h WHERE h.session_id = u.session_id AND h.role = 'user' ORDER BY created_at DESC LIMIT 1) as last_question
    FROM unique_sessions u
    ORDER BY u.last_activity DESC NULLS LAST
    """
    try:
        rows = await asyncio.to_thread(pg_execute, query, (phone, phone), True)
        res = []
        if rows:
            for r in rows:
                q = r["last_question"]
                title = q[:30] + "..." if q and len(q) > 30 else (q or "New Chat")
                res.append({"id": r["session_id"], "title": title})
        return res
    except Exception as e:
        logger.warning("Could not list sessions from Postgres: %s", e)
        return []


async def get_or_create_session_id(phone: str) -> str | None:
    if not phone:
        return None
    if _sqlite_enabled():
        try:
            return await asyncio.to_thread(_sqlite_get_or_create_session_id, phone)
        except Exception as e:
            logger.warning("Failed to get_or_create SQLite session: %s", e)
            return None

    try:
        rows = await asyncio.to_thread(
            pg_execute,
            "SELECT session_id FROM chat_sessions WHERE phone = %s AND is_active = TRUE LIMIT 1",
            (phone,),
            True,
        )
        if rows:
            return rows[0]["session_id"]

        new_session_id = f"session_{uuid.uuid4().hex}"
        rows = await asyncio.to_thread(
            pg_execute,
            """
            INSERT INTO chat_sessions (phone, session_id, is_active)
            VALUES (%s, %s, TRUE)
            ON CONFLICT (phone) DO UPDATE SET session_id = EXCLUDED.session_id, is_active = TRUE
            RETURNING session_id
            """,
            (phone, new_session_id),
            True,
        )
        return rows[0]["session_id"] if rows else new_session_id
    except Exception as e:
        logger.error("Failed to get_or_create session_id: %s", e)
        return None


async def close_session_for_phone(phone: str) -> List[str]:
    if not phone:
        return []
    if _sqlite_enabled():
        try:
            return await asyncio.to_thread(_sqlite_close_sessions, phone)
        except Exception as e:
            logger.error("Failed to close SQLite sessions: %s", e)
            return []

    try:
        rows_hist = await asyncio.to_thread(
            pg_execute, "SELECT DISTINCT session_id FROM chat_history WHERE phone = %s", (phone,), True
        ) or []
        rows_sess = await asyncio.to_thread(
            pg_execute, "SELECT session_id FROM chat_sessions WHERE phone = %s", (phone,), True
        ) or []
        session_ids = list({r["session_id"] for r in rows_hist} | {r["session_id"] for r in rows_sess})
        await asyncio.to_thread(
            pg_execute,
            "UPDATE chat_sessions SET is_active = FALSE, closed_at = NOW() WHERE phone = %s",
            (phone,),
        )
        return session_ids
    except Exception as e:
        logger.error("Failed to close session: %s", e)
        return []
