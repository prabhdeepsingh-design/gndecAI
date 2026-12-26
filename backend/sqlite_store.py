"""
backend/sqlite_store.py — Lightweight SQLite Document, Chunk & Embedding Store
==============================================================================
Uses `USE_SQLITE=true` and `SQLITE_DB_PATH=data/gndec_assistant.db` for local
development without requiring PostgreSQL or Redis.

Stores separated tables:
- `documents`: parent document metadata, source classification, reliability,
  policy status, recency/future/archived flags
- `chunks`: chunk text, structural/provenance metadata, academic metadata JSON,
  and indexing status
- `chunk_embeddings`: float32 vector BLOBs stored separately from chunk metadata
- `indexing_runs`: batch indexing progress, errors, and interruption/resume state

Includes safe non-destructive schema migration (`ALTER TABLE`) and `refresh_metadata()`
so metadata improvements can be applied to already-indexed DB rows without
re-calling Gemini embeddings when chunk text hashes are unchanged.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence

import numpy as np

from .chunking import (
    SOURCE_TO_CLASSIFICATION,
    THIRD_PARTY_DOMAIN_HINTS,
    classify_source_trust_and_recency,
    detect_fee_conflict_metadata,
    extract_academic_metadata,
)
from .config import Settings, get_settings


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _doc_content_hash(doc: dict[str, Any]) -> str:
    payload = (
        f"{doc.get('id', '')}|{doc.get('question', '')}|{doc.get('answer', '')}|"
        f"{doc.get('source_file', '')}|{doc.get('section', '')}|{doc.get('page_ref', '')}|"
        f"{doc.get('last_updated', '')}"
    )
    return hashlib.sha256(payload.encode("utf-8", errors="ignore")).hexdigest()


_LIST_ACADEMIC_KEYS = ("programs", "departments", "semesters", "scheme_years", "subject_codes")
_FEE_CONFLICT_KEYS = (
    "fee_conflict",
    "fee_conflict_scope",
    "conflict_year",
    "conflict_origin",
    "conflict_note",
)


def _prefer_nonempty(incoming: Any, existing: Any) -> Any:
    """Return `incoming` only when it contains a valid non-empty value; otherwise keep `existing`."""
    if incoming is None:
        return existing
    if isinstance(incoming, str):
        return incoming if incoming.strip() != "" else existing
    return incoming


def _parse_academic_metadata(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return dict(raw)
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        return dict(parsed) if isinstance(parsed, dict) else {}
    except (TypeError, json.JSONDecodeError):
        return {}


def _merge_academic_metadata(
    existing_raw: Any,
    incoming: Any,
    *,
    union_lists: bool = False,
) -> dict[str, Any]:
    """
    Merge `incoming` academic metadata into `existing_raw` without silently wiping
    populated fields with NULL, empty strings, empty lists, or empty dicts.
    Preserves keys absent from `incoming` (e.g. `record_title`, `origin_source_ref`,
    `fee_conflict*`, `conflict_*`).
    """
    merged = _parse_academic_metadata(existing_raw)
    inc = incoming if isinstance(incoming, dict) else {}
    for key, val in inc.items():
        if val is None:
            continue
        if isinstance(val, str):
            if val.strip() == "":
                continue
            merged[key] = val
            continue
        if isinstance(val, list):
            if not val:
                continue
            if union_lists and key in _LIST_ACADEMIC_KEYS and isinstance(merged.get(key), list):
                combined = list(merged[key]) + list(val)
                try:
                    merged[key] = sorted(set(combined))
                except TypeError:
                    deduped = []
                    for item in combined:
                        if item not in deduped:
                            deduped.append(item)
                    merged[key] = deduped
            else:
                merged[key] = list(val)
            continue
        if isinstance(val, dict):
            if not val and isinstance(merged.get(key), dict) and merged[key]:
                continue
            merged[key] = dict(val)
            continue
        merged[key] = val
    return merged


def _extract_title_from_chunk_text(text: str) -> str:
    """Fallback title extraction from chunk text when `record_title` is unavailable."""
    raw = (text or "").strip()
    if not raw:
        return ""
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    if lines and lines[0].startswith("[") and lines[0].endswith("]"):
        lines = lines[1:]
    for ln in lines:
        if ln.startswith("|") or set(ln) <= {"|", "-", " "}:
            continue
        cleaned = ln.lstrip("#* ").strip()
        if len(cleaned) >= 4:
            return cleaned[:220]
    return ""


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    original_record_id TEXT NOT NULL,
    source_file TEXT NOT NULL,
    category TEXT NOT NULL,
    section TEXT,
    page_ref TEXT,
    doc_url TEXT,
    last_updated TEXT,
    source_trust_level TEXT NOT NULL,
    source_classification TEXT NOT NULL DEFAULT 'official_portal_crawl',
    source_reliability TEXT NOT NULL DEFAULT 'official_portal_crawl',
    trust_weight REAL NOT NULL,
    is_confirmed_policy INTEGER NOT NULL,
    is_archived INTEGER NOT NULL,
    is_future INTEGER NOT NULL DEFAULT 0,
    recency_status TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    parent_doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    original_record_id TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    total_chunks INTEGER NOT NULL,
    text TEXT NOT NULL,
    char_count INTEGER NOT NULL,
    content_hash TEXT NOT NULL,
    source_file TEXT NOT NULL,
    category TEXT NOT NULL,
    section TEXT,
    page_ref TEXT,
    doc_url TEXT,
    last_updated TEXT,
    source_trust_level TEXT NOT NULL,
    source_classification TEXT NOT NULL DEFAULT 'official_portal_crawl',
    source_reliability TEXT NOT NULL DEFAULT 'official_portal_crawl',
    trust_weight REAL NOT NULL,
    is_confirmed_policy INTEGER NOT NULL,
    is_archived INTEGER NOT NULL,
    is_future INTEGER NOT NULL DEFAULT 0,
    recency_status TEXT NOT NULL,
    academic_metadata_json TEXT NOT NULL DEFAULT '{}',
    index_status TEXT NOT NULL DEFAULT 'pending',
    embedding_model TEXT,
    embedding_dim INTEGER,
    error_message TEXT,
    retry_count INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_chunks_status ON chunks(index_status, chunk_id);
CREATE INDEX IF NOT EXISTS idx_chunks_parent ON chunks(parent_doc_id, chunk_index);
CREATE INDEX IF NOT EXISTS idx_chunks_trust_arch ON chunks(source_trust_level, is_archived);

CREATE TABLE IF NOT EXISTS chunk_embeddings (
    chunk_id TEXT PRIMARY KEY REFERENCES chunks(chunk_id) ON DELETE CASCADE,
    embedding_model TEXT NOT NULL,
    embedding_dim INTEGER NOT NULL,
    content_hash TEXT NOT NULL,
    vector_blob BLOB NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS indexing_runs (
    run_id TEXT PRIMARY KEY,
    scope TEXT NOT NULL,
    status TEXT NOT NULL,
    embedding_model TEXT NOT NULL,
    embedding_dim INTEGER NOT NULL,
    total_chunks INTEGER NOT NULL,
    embedded_chunks INTEGER NOT NULL DEFAULT 0,
    skipped_unchanged INTEGER NOT NULL DEFAULT 0,
    failed_chunks INTEGER NOT NULL DEFAULT 0,
    api_calls INTEGER NOT NULL DEFAULT 0,
    last_error TEXT,
    started_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""

_DOCUMENT_MIGRATION_COLS = (
    ("source_classification", "TEXT NOT NULL DEFAULT 'official_portal_crawl'"),
    ("source_reliability", "TEXT NOT NULL DEFAULT 'official_portal_crawl'"),
    ("is_future", "INTEGER NOT NULL DEFAULT 0"),
)
_CHUNK_MIGRATION_COLS = (
    ("source_classification", "TEXT NOT NULL DEFAULT 'official_portal_crawl'"),
    ("source_reliability", "TEXT NOT NULL DEFAULT 'official_portal_crawl'"),
    ("is_future", "INTEGER NOT NULL DEFAULT 0"),
    ("academic_metadata_json", "TEXT NOT NULL DEFAULT '{}'"),
)


class SQLiteDocumentStore:
    """Transactional SQLite store for cleaned documents, chunks, and embeddings."""

    def __init__(
        self,
        db_path: Optional[Path] = None,
        *,
        settings: Optional[Settings] = None,
    ) -> None:
        cfg = settings or get_settings()
        if db_path is None and not cfg.use_sqlite:
            raise RuntimeError("SQLiteDocumentStore requires USE_SQLITE=true or an explicit db_path.")
        self.db_path = Path(db_path) if db_path is not None else Path(cfg.sqlite_db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 30000;")
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        return conn

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._transaction() as conn:
            conn.executescript(SCHEMA_SQL)
            self._ensure_columns(conn, "documents", _DOCUMENT_MIGRATION_COLS)
            self._ensure_columns(conn, "chunks", _CHUNK_MIGRATION_COLS)

    @staticmethod
    def _ensure_columns(
        conn: sqlite3.Connection,
        table: str,
        columns: Sequence[tuple[str, str]],
    ) -> None:
        existing = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
        for col_name, col_def in columns:
            if col_name not in existing:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {col_name} {col_def}")

    @staticmethod
    def _row_to_chunk_dict(row: sqlite3.Row) -> dict[str, Any]:
        keys = set(row.keys())
        acad_raw = row["academic_metadata_json"] if "academic_metadata_json" in keys else "{}"
        try:
            acad = json.loads(acad_raw or "{}")
        except json.JSONDecodeError:
            acad = {}
        return {
            "chunk_id": row["chunk_id"],
            "parent_doc_id": row["parent_doc_id"],
            "original_record_id": row["original_record_id"],
            "chunk_index": row["chunk_index"],
            "total_chunks": row["total_chunks"],
            "text": row["text"],
            "char_count": row["char_count"],
            "content_hash": row["content_hash"],
            "source_file": row["source_file"],
            "category": row["category"],
            "section": row["section"],
            "page_ref": row["page_ref"],
            "doc_url": row["doc_url"],
            "last_updated": row["last_updated"],
            "source_trust_level": row["source_trust_level"],
            "source_classification": (
                row["source_classification"] if "source_classification" in keys else row["source_trust_level"]
            ),
            "source_reliability": (
                row["source_reliability"] if "source_reliability" in keys else "official_portal_crawl"
            ),
            "trust_weight": row["trust_weight"],
            "is_confirmed_policy": bool(row["is_confirmed_policy"]),
            "is_archived": bool(row["is_archived"]),
            "is_future": bool(row["is_future"]) if "is_future" in keys else False,
            "recency_status": row["recency_status"],
            "academic_metadata": acad,
            "index_status": row["index_status"],
            "embedding_model": row["embedding_model"],
            "embedding_dim": row["embedding_dim"],
            "error_message": row["error_message"],
            "retry_count": row["retry_count"],
            "updated_at": row["updated_at"],
        }

    def upsert_documents(
        self,
        records: Sequence[dict[str, Any]],
        *,
        reference_date: Optional[date] = None,
        tx_batch_size: int = 500,
    ) -> dict[str, int]:
        """Insert or update parent document metadata records in bounded transactions."""
        if tx_batch_size <= 0:
            raise ValueError(f"tx_batch_size must be > 0, got {tx_batch_size}")
        now = _utc_now()
        inserted = 0
        updated = 0
        unchanged = 0
        for start in range(0, len(records), tx_batch_size):
            batch_recs = records[start : start + tx_batch_size]
            with self._transaction() as conn:
                for rec in batch_recs:
                    doc_id = str(rec["id"]).strip()
                    existing = conn.execute(
                        "SELECT * FROM documents WHERE doc_id = ?",
                        (doc_id,),
                    ).fetchone()

                    orig_id = str(
                        _prefer_nonempty(
                            rec.get("original_record_id"),
                            existing["original_record_id"] if existing is not None else doc_id,
                        )
                        or doc_id
                    ).strip()
                    source_file_val = str(
                        _prefer_nonempty(rec.get("source_file"), existing["source_file"] if existing is not None else "")
                        or ""
                    )
                    category_val = str(
                        _prefer_nonempty(rec.get("category"), existing["category"] if existing is not None else "")
                        or ""
                    )
                    section_val = _prefer_nonempty(rec.get("section"), existing["section"] if existing is not None else None)
                    page_ref_val = _prefer_nonempty(rec.get("page_ref"), existing["page_ref"] if existing is not None else None)
                    doc_url_val = _prefer_nonempty(rec.get("doc_url"), existing["doc_url"] if existing is not None else None)
                    last_updated_val = _prefer_nonempty(
                        rec.get("last_updated"),
                        existing["last_updated"] if existing is not None else None,
                    )

                    rec_for_classify = dict(rec)
                    rec_for_classify.update(
                        {
                            "id": doc_id,
                            "original_record_id": orig_id,
                            "source_file": source_file_val,
                            "category": category_val,
                            "section": section_val,
                            "page_ref": page_ref_val,
                            "doc_url": doc_url_val,
                            "last_updated": last_updated_val,
                        }
                    )
                    trust = classify_source_trust_and_recency(rec_for_classify, reference_date=reference_date)
                    c_hash = _doc_content_hash(rec_for_classify)
                    if (
                        existing is not None
                        and existing["content_hash"] == c_hash
                        and existing["source_file"] == source_file_val
                        and existing["category"] == category_val
                        and existing["section"] == section_val
                        and existing["page_ref"] == page_ref_val
                        and existing["doc_url"] == doc_url_val
                        and existing["last_updated"] == last_updated_val
                        and existing["source_trust_level"] == trust["source_trust_level"]
                        and existing["source_classification"] == trust["source_classification"]
                        and existing["source_reliability"] == trust["source_reliability"]
                        and float(existing["trust_weight"]) == float(trust["trust_weight"])
                        and bool(existing["is_confirmed_policy"]) == trust["is_confirmed_policy"]
                        and bool(existing["is_archived"]) == bool(trust["is_archived"])
                        and bool(existing["is_future"]) == bool(trust["is_future"])
                        and existing["recency_status"] == trust["recency_status"]
                    ):
                        unchanged += 1
                        continue

                    conn.execute(
                        """
                        INSERT INTO documents (
                            doc_id, original_record_id, source_file, category, section,
                            page_ref, doc_url, last_updated, source_trust_level,
                            source_classification, source_reliability, trust_weight,
                            is_confirmed_policy, is_archived, is_future, recency_status,
                            content_hash, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(doc_id) DO UPDATE SET
                            original_record_id = COALESCE(NULLIF(TRIM(excluded.original_record_id), ''), documents.original_record_id),
                            source_file = COALESCE(NULLIF(TRIM(excluded.source_file), ''), documents.source_file),
                            category = COALESCE(NULLIF(TRIM(excluded.category), ''), documents.category),
                            section = COALESCE(NULLIF(TRIM(excluded.section), ''), documents.section),
                            page_ref = COALESCE(NULLIF(TRIM(excluded.page_ref), ''), documents.page_ref),
                            doc_url = COALESCE(NULLIF(TRIM(excluded.doc_url), ''), documents.doc_url),
                            last_updated = COALESCE(NULLIF(TRIM(excluded.last_updated), ''), documents.last_updated),
                            source_trust_level = excluded.source_trust_level,
                            source_classification = excluded.source_classification,
                            source_reliability = excluded.source_reliability,
                            trust_weight = excluded.trust_weight,
                            is_confirmed_policy = excluded.is_confirmed_policy,
                            is_archived = excluded.is_archived,
                            is_future = excluded.is_future,
                            recency_status = excluded.recency_status,
                            content_hash = excluded.content_hash,
                            updated_at = excluded.updated_at
                        """,
                        (
                            doc_id,
                            orig_id,
                            source_file_val,
                            category_val,
                            section_val,
                            page_ref_val,
                            doc_url_val,
                            last_updated_val,
                            trust["source_trust_level"],
                            trust["source_classification"],
                            trust["source_reliability"],
                            float(trust["trust_weight"]),
                            int(bool(trust["is_confirmed_policy"])),
                            int(bool(trust["is_archived"])),
                            int(bool(trust["is_future"])),
                            trust["recency_status"],
                            c_hash,
                            now,
                        ),
                    )
                    if existing is None:
                        inserted += 1
                    else:
                        updated += 1
        return {"inserted": inserted, "updated": updated, "unchanged": unchanged}

    def upsert_chunks(
        self,
        chunks: Sequence[dict[str, Any]],
        *,
        target_embedding_model: Optional[str] = None,
        target_embedding_dim: Optional[int] = None,
        tx_batch_size: int = 500,
    ) -> dict[str, int]:
        """
        Insert or update chunks inside bounded transaction slices so long upserts
        do not lock concurrent chat-history writes.

        Preserves `index_status='indexed'` AND existing vectors in `chunk_embeddings`
        when `content_hash`, `embedding_model`, and `embedding_dim` match.
        """
        if tx_batch_size <= 0:
            raise ValueError(f"tx_batch_size must be > 0, got {tx_batch_size}")
        now = _utc_now()
        inserted = 0
        updated = 0
        metadata_refreshed = 0
        unchanged_indexed = 0
        unchanged_pending = 0
        parent_totals: dict[str, int] = {}

        for start in range(0, len(chunks), tx_batch_size):
            batch_chunks = chunks[start : start + tx_batch_size]
            with self._transaction() as conn:
                for ch in batch_chunks:
                    cid = str(ch["chunk_id"])
                    pid = str(ch["parent_doc_id"])
                    parent_totals[pid] = int(ch["total_chunks"])
                    c_hash = str(ch["content_hash"])
                    acad_json = json.dumps(ch.get("academic_metadata") or {}, ensure_ascii=False, sort_keys=True)
                    cls_val = str(ch.get("source_classification") or ch["source_trust_level"])
                    rel_val = str(ch.get("source_reliability") or "official_portal_crawl")
                    is_fut = int(bool(ch.get("is_future", False)))
                    is_conf = int(bool(ch.get("is_confirmed_policy", False)))
                    is_arch = int(bool(ch.get("is_archived", False)))
                    rec_st = str(ch.get("recency_status", "undated"))

                    existing = conn.execute(
                        """
                        SELECT c.content_hash, c.index_status, c.embedding_model, c.embedding_dim,
                               c.source_file, c.category, c.section, c.page_ref, c.doc_url, c.last_updated,
                               c.source_trust_level, c.source_classification, c.source_reliability,
                               c.trust_weight, c.is_confirmed_policy, c.is_archived, c.is_future,
                               c.recency_status, c.academic_metadata_json,
                               e.chunk_id AS has_vec
                        FROM chunks c
                        LEFT JOIN chunk_embeddings e ON e.chunk_id = c.chunk_id
                        WHERE c.chunk_id = ?
                        """,
                        (cid,),
                    ).fetchone()

                    incoming_acad = ch.get("academic_metadata") if isinstance(ch.get("academic_metadata"), dict) else {}
                    merged_acad = (
                        _merge_academic_metadata(existing["academic_metadata_json"], incoming_acad)
                        if existing is not None
                        else _merge_academic_metadata({}, incoming_acad)
                    )
                    acad_json = json.dumps(merged_acad, ensure_ascii=False, sort_keys=True)
                    source_file_val = str(
                        _prefer_nonempty(ch.get("source_file"), existing["source_file"] if existing is not None else "")
                        or ""
                    )
                    category_val = str(
                        _prefer_nonempty(ch.get("category"), existing["category"] if existing is not None else "")
                        or ""
                    )
                    section_val = _prefer_nonempty(ch.get("section"), existing["section"] if existing is not None else None)
                    page_ref_val = _prefer_nonempty(ch.get("page_ref"), existing["page_ref"] if existing is not None else None)
                    doc_url_val = _prefer_nonempty(ch.get("doc_url"), existing["doc_url"] if existing is not None else None)
                    last_updated_val = _prefer_nonempty(
                        ch.get("last_updated"),
                        existing["last_updated"] if existing is not None else None,
                    )
                    trust_weight_val = float(ch.get("trust_weight", 1.0))
                    if merged_acad.get("fee_conflict"):
                        trust_weight_val = min(trust_weight_val, 0.65)
                        is_conf = 0

                    if existing is not None and existing["content_hash"] == c_hash:
                        model_ok = (
                            target_embedding_model is None
                            or existing["embedding_model"] == target_embedding_model
                        )
                        dim_ok = (
                            target_embedding_dim is None
                            or existing["embedding_dim"] == target_embedding_dim
                        )
                        existing_acad_norm = json.dumps(
                            _parse_academic_metadata(existing["academic_metadata_json"]),
                            ensure_ascii=False,
                            sort_keys=True,
                        )
                        meta_same = (
                            existing["source_file"] == source_file_val
                            and existing["category"] == category_val
                            and existing["section"] == section_val
                            and existing["page_ref"] == page_ref_val
                            and existing["doc_url"] == doc_url_val
                            and existing["last_updated"] == last_updated_val
                            and existing["source_trust_level"] == str(ch["source_trust_level"])
                            and existing["source_classification"] == cls_val
                            and existing["source_reliability"] == rel_val
                            and float(existing["trust_weight"]) == trust_weight_val
                            and int(existing["is_confirmed_policy"]) == is_conf
                            and int(existing["is_archived"]) == is_arch
                            and int(existing["is_future"]) == is_fut
                            and existing["recency_status"] == rec_st
                            and existing_acad_norm == acad_json
                        )
                        if existing["index_status"] == "indexed" and existing["has_vec"] and model_ok and dim_ok:
                            if not meta_same:
                                conn.execute(
                                    """
                                    UPDATE chunks
                                    SET source_file = ?,
                                        category = ?,
                                        section = ?,
                                        page_ref = ?,
                                        doc_url = ?,
                                        last_updated = ?,
                                        source_trust_level = ?,
                                        source_classification = ?,
                                        source_reliability = ?,
                                        trust_weight = ?,
                                        is_confirmed_policy = ?,
                                        is_archived = ?,
                                        is_future = ?,
                                        recency_status = ?,
                                        academic_metadata_json = ?,
                                        updated_at = ?
                                    WHERE chunk_id = ?
                                    """,
                                    (
                                        source_file_val,
                                        category_val,
                                        section_val,
                                        page_ref_val,
                                        doc_url_val,
                                        last_updated_val,
                                        str(ch["source_trust_level"]),
                                        cls_val,
                                        rel_val,
                                        trust_weight_val,
                                        is_conf,
                                        is_arch,
                                        is_fut,
                                        rec_st,
                                        acad_json,
                                        now,
                                        cid,
                                    ),
                                )
                                metadata_refreshed += 1
                            unchanged_indexed += 1
                            continue
                        if existing["index_status"] == "pending" and meta_same:
                            unchanged_pending += 1
                            continue

                    if existing is not None:
                        conn.execute("DELETE FROM chunk_embeddings WHERE chunk_id = ?", (cid,))

                    conn.execute(
                        """
                        INSERT INTO chunks (
                            chunk_id, parent_doc_id, original_record_id, chunk_index, total_chunks,
                            text, char_count, content_hash, source_file, category, section,
                            page_ref, doc_url, last_updated, source_trust_level,
                            source_classification, source_reliability, trust_weight,
                            is_confirmed_policy, is_archived, is_future, recency_status,
                            academic_metadata_json,
                            index_status, embedding_model, embedding_dim, error_message, retry_count, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', NULL, NULL, NULL, 0, ?)
                        ON CONFLICT(chunk_id) DO UPDATE SET
                            parent_doc_id = excluded.parent_doc_id,
                            original_record_id = COALESCE(NULLIF(TRIM(excluded.original_record_id), ''), chunks.original_record_id),
                            chunk_index = excluded.chunk_index,
                            total_chunks = excluded.total_chunks,
                            text = excluded.text,
                            char_count = excluded.char_count,
                            content_hash = excluded.content_hash,
                            source_file = COALESCE(NULLIF(TRIM(excluded.source_file), ''), chunks.source_file),
                            category = COALESCE(NULLIF(TRIM(excluded.category), ''), chunks.category),
                            section = COALESCE(NULLIF(TRIM(excluded.section), ''), chunks.section),
                            page_ref = COALESCE(NULLIF(TRIM(excluded.page_ref), ''), chunks.page_ref),
                            doc_url = COALESCE(NULLIF(TRIM(excluded.doc_url), ''), chunks.doc_url),
                            last_updated = COALESCE(NULLIF(TRIM(excluded.last_updated), ''), chunks.last_updated),
                            source_trust_level = excluded.source_trust_level,
                            source_classification = excluded.source_classification,
                            source_reliability = excluded.source_reliability,
                            trust_weight = excluded.trust_weight,
                            is_confirmed_policy = excluded.is_confirmed_policy,
                            is_archived = excluded.is_archived,
                            is_future = excluded.is_future,
                            recency_status = excluded.recency_status,
                            academic_metadata_json = excluded.academic_metadata_json,
                            index_status = 'pending',
                            embedding_model = NULL,
                            embedding_dim = NULL,
                            error_message = NULL,
                            updated_at = excluded.updated_at
                        """,
                        (
                            cid,
                            pid,
                            str(ch["original_record_id"]),
                            int(ch["chunk_index"]),
                            int(ch["total_chunks"]),
                            str(ch["text"]),
                            int(ch["char_count"]),
                            c_hash,
                            source_file_val,
                            category_val,
                            section_val,
                            page_ref_val,
                            doc_url_val,
                            last_updated_val,
                            str(ch["source_trust_level"]),
                            cls_val,
                            rel_val,
                            trust_weight_val,
                            is_conf,
                            is_arch,
                            is_fut,
                            rec_st,
                            acad_json,
                            now,
                        ),
                    )
                    if existing is None:
                        inserted += 1
                    else:
                        updated += 1

        if parent_totals:
            parent_items = list(parent_totals.items())
            for start in range(0, len(parent_items), tx_batch_size):
                with self._transaction() as conn:
                    for pid, total_cnt in parent_items[start : start + tx_batch_size]:
                        conn.execute(
                            "DELETE FROM chunks WHERE parent_doc_id = ? AND chunk_index >= ?",
                            (pid, total_cnt),
                        )

        return {
            "inserted": inserted,
            "updated": updated,
            "metadata_refreshed": metadata_refreshed,
            "unchanged_indexed": unchanged_indexed,
            "unchanged_pending": unchanged_pending,
        }

    def refresh_metadata(self, *, reference_date: Optional[date] = None) -> dict[str, int]:
        """
        Recompute trust classification, policy status, recency/future flags, and
        academic metadata across existing SQLite rows without disturbing vectors
        or wiping existing provenance/title/fee-conflict metadata.
        """
        now = _utc_now()
        docs_updated = 0
        chunks_updated = 0
        with self._transaction() as conn:
            doc_rows = conn.execute("SELECT * FROM documents").fetchall()
            chunk_rows = conn.execute("SELECT * FROM chunks ORDER BY parent_doc_id, chunk_index").fetchall()
            chunks_by_doc: dict[str, list[sqlite3.Row]] = {}
            for cr in chunk_rows:
                chunks_by_doc.setdefault(cr["parent_doc_id"], []).append(cr)

            doc_meta_map: dict[str, dict[str, Any]] = {}
            doc_conflict_map: dict[str, dict[str, Any]] = {}

            for row in doc_rows:
                doc_id = row["doc_id"]
                doc_chunks = chunks_by_doc.get(doc_id, [])
                doc_acads = [_parse_academic_metadata(cr["academic_metadata_json"]) for cr in doc_chunks]

                existing_title = next(
                    (str(a["record_title"]).strip() for a in doc_acads if str(a.get("record_title") or "").strip()),
                    "",
                )
                fallback_title = _extract_title_from_chunk_text(str(doc_chunks[0]["text"] or "")) if doc_chunks else ""
                reconstructed_question = existing_title or fallback_title
                reconstructed_answer = "\n".join(str(cr["text"] or "") for cr in doc_chunks if str(cr["text"] or "").strip())

                existing_origin_ref = next(
                    (
                        str(a.get("origin_source_ref") or a.get("conflict_origin") or "").strip()
                        for a in doc_acads
                        if str(a.get("origin_source_ref") or a.get("conflict_origin") or "").strip()
                    ),
                    "",
                )
                origin_ref = str(_prefer_nonempty(existing_origin_ref, row["doc_url"]) or row["source_file"] or "")

                existing_conflict: dict[str, Any] = {}
                for acad in doc_acads:
                    if acad.get("fee_conflict"):
                        existing_conflict["fee_conflict"] = True
                        for ck in _FEE_CONFLICT_KEYS[1:]:
                            val = acad.get(ck)
                            if val is not None and not (isinstance(val, str) and val.strip() == "") and ck not in existing_conflict:
                                existing_conflict[ck] = val

                synthetic_rec = {
                    "id": doc_id,
                    "source_file": row["source_file"],
                    "category": row["category"],
                    "section": row["section"],
                    "page_ref": row["page_ref"],
                    "doc_url": row["doc_url"],
                    "origin_source_ref": origin_ref,
                    "last_updated": row["last_updated"],
                    "question": reconstructed_question,
                    "answer": reconstructed_answer,
                    "metadata": {"is_archived_scheme": bool(row["is_archived"])}
                    if row["source_file"] == "syllabi.json"
                    else {},
                }
                trust = dict(classify_source_trust_and_recency(synthetic_rec, reference_date=reference_date))

                # Avoid silently downgrading existing non-third-party classifications when
                # source_file is unmapped and origin_ref carries no explicit third-party hint.
                origin_low = origin_ref.lower()
                is_explicit_third_party = any(bad in origin_low for bad in THIRD_PARTY_DOMAIN_HINTS)
                if (
                    trust["source_classification"] == "third_party"
                    and not is_explicit_third_party
                    and row["source_file"] not in SOURCE_TO_CLASSIFICATION
                    and row["source_classification"]
                    and row["source_classification"] != "third_party"
                ):
                    trust["source_trust_level"] = row["source_trust_level"]
                    trust["source_classification"] = row["source_classification"]
                    trust["source_reliability"] = row["source_reliability"]
                    trust["trust_weight"] = float(row["trust_weight"])
                    trust["is_confirmed_policy"] = bool(row["is_confirmed_policy"])

                # If no chunk text exists to inspect question/answer guardrails, do not promote
                # an existing non-policy document to confirmed policy blindly.
                if not doc_chunks and not bool(row["is_confirmed_policy"]):
                    trust["is_confirmed_policy"] = False

                detected_conflict = detect_fee_conflict_metadata(
                    source_file=str(row["source_file"] or ""),
                    origin_ref=origin_ref,
                    question=reconstructed_question,
                    answer=reconstructed_answer,
                    section=str(row["section"] or ""),
                )
                merged_conflict: dict[str, Any] = dict(existing_conflict)
                if detected_conflict is not None:
                    merged_conflict["fee_conflict"] = True
                    for ck, cv in detected_conflict.items():
                        if cv is not None and not (isinstance(cv, str) and cv.strip() == ""):
                            merged_conflict.setdefault(ck, cv)
                if merged_conflict.get("fee_conflict"):
                    trust["trust_weight"] = min(float(trust["trust_weight"]), 0.65)
                    trust["is_confirmed_policy"] = False
                    doc_conflict_map[doc_id] = merged_conflict

                doc_meta_map[doc_id] = trust
                conn.execute(
                    """
                    UPDATE documents
                    SET source_trust_level = ?,
                        source_classification = ?,
                        source_reliability = ?,
                        trust_weight = ?,
                        is_confirmed_policy = ?,
                        is_archived = ?,
                        is_future = ?,
                        recency_status = ?,
                        updated_at = ?
                    WHERE doc_id = ?
                    """,
                    (
                        trust["source_trust_level"],
                        trust["source_classification"],
                        trust["source_reliability"],
                        float(trust["trust_weight"]),
                        int(bool(trust["is_confirmed_policy"])),
                        int(bool(trust["is_archived"])),
                        int(bool(trust["is_future"])),
                        trust["recency_status"],
                        now,
                        doc_id,
                    ),
                )
                docs_updated += 1

            # Aggregate parent program/department hints across chunks per parent doc
            parent_acad: dict[str, dict[str, set[Any]]] = {}
            for cr in chunk_rows:
                pid = cr["parent_doc_id"]
                info = parent_acad.setdefault(
                    pid,
                    {"programs": set(), "departments": set(), "scheme_years": set()},
                )
                ca = extract_academic_metadata(
                    title_or_section=str(cr["section"] or ""),
                    text=str(cr["text"] or "") if cr["chunk_index"] == 0 else "",
                    url=str(cr["doc_url"] or cr["page_ref"] or ""),
                )
                info["programs"].update(ca["programs"])
                info["departments"].update(ca["departments"])
                info["scheme_years"].update(ca["scheme_years"])

            for cr in chunk_rows:
                pid = cr["parent_doc_id"]
                trust = doc_meta_map.get(pid)
                if trust is None:
                    continue
                pa = parent_acad.get(pid, {})
                ca = extract_academic_metadata(
                    title_or_section=str(cr["section"] or ""),
                    text=str(cr["text"] or ""),
                    url=str(cr["doc_url"] or cr["page_ref"] or ""),
                )
                extracted_update: dict[str, Any] = {
                    "programs": sorted(set(pa.get("programs", set())) | set(ca["programs"])),
                    "departments": sorted(set(pa.get("departments", set())) | set(ca["departments"])),
                    "semesters": ca["semesters"],
                    "scheme_years": sorted(set(pa.get("scheme_years", set())) | set(ca["scheme_years"])),
                    "subject_codes": ca["subject_codes"],
                }
                existing_acad = _parse_academic_metadata(cr["academic_metadata_json"])
                if not str(existing_acad.get("record_title") or "").strip():
                    fallback_t = _extract_title_from_chunk_text(str(cr["text"] or ""))
                    if fallback_t:
                        extracted_update["record_title"] = fallback_t
                if pid in doc_conflict_map:
                    for ck, cv in doc_conflict_map[pid].items():
                        extracted_update.setdefault(ck, cv)
                merged = _merge_academic_metadata(existing_acad, extracted_update, union_lists=True)
                conn.execute(
                    """
                    UPDATE chunks
                    SET source_trust_level = ?,
                        source_classification = ?,
                        source_reliability = ?,
                        trust_weight = ?,
                        is_confirmed_policy = ?,
                        is_archived = ?,
                        is_future = ?,
                        recency_status = ?,
                        academic_metadata_json = ?,
                        updated_at = ?
                    WHERE chunk_id = ?
                    """,
                    (
                        trust["source_trust_level"],
                        trust["source_classification"],
                        trust["source_reliability"],
                        float(trust["trust_weight"]),
                        int(bool(trust["is_confirmed_policy"])),
                        int(bool(trust["is_archived"])),
                        int(bool(trust["is_future"])),
                        trust["recency_status"],
                        json.dumps(merged, ensure_ascii=False, sort_keys=True),
                        now,
                        cr["chunk_id"],
                    ),
                )
                chunks_updated += 1
        return {"documents_updated": docs_updated, "chunks_updated": chunks_updated}

    def get_document(self, doc_id: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
            return dict(row) if row is not None else None

    def get_chunk(self, chunk_id: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM chunks WHERE chunk_id = ?", (chunk_id,)).fetchone()
            return self._row_to_chunk_dict(row) if row is not None else None

    def get_chunks_by_ids(self, chunk_ids: Sequence[str]) -> list[dict[str, Any]]:
        if not chunk_ids:
            return []
        placeholders = ",".join("?" for _ in chunk_ids)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM chunks WHERE chunk_id IN ({placeholders})",
                tuple(chunk_ids),
            ).fetchall()
        by_id = {r["chunk_id"]: self._row_to_chunk_dict(r) for r in rows}
        return [by_id[cid] for cid in chunk_ids if cid in by_id]

    def get_chunks_needing_indexing(
        self,
        *,
        embedding_model: str,
        embedding_dim: int,
        chunk_ids: Optional[Sequence[str]] = None,
        limit: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        params: list[Any] = [embedding_model, embedding_dim]
        where_extra = ""
        if chunk_ids is not None:
            if not chunk_ids:
                return []
            placeholders = ",".join("?" for _ in chunk_ids)
            where_extra = f" AND c.chunk_id IN ({placeholders})"
            params.extend(chunk_ids)

        limit_sql = f" LIMIT {int(limit)}" if limit is not None else ""
        sql = f"""
            SELECT c.*
            FROM chunks c
            LEFT JOIN chunk_embeddings e ON e.chunk_id = c.chunk_id
            WHERE (
                c.index_status IN ('pending', 'error')
                OR e.chunk_id IS NULL
                OR c.embedding_model != ?
                OR c.embedding_dim != ?
                OR e.content_hash != c.content_hash
            )
            {where_extra}
            ORDER BY c.chunk_id ASC
            {limit_sql}
        """
        with self._connect() as conn:
            rows = conn.execute(sql, tuple(params)).fetchall()
        return [self._row_to_chunk_dict(r) for r in rows]

    def save_chunk_embeddings(
        self,
        items: Sequence[tuple[str, str, Sequence[float]]],
        *,
        embedding_model: str,
        embedding_dim: int,
    ) -> int:
        if not items:
            return 0
        now = _utc_now()
        with self._transaction() as conn:
            for cid, c_hash, vec in items:
                arr = np.asarray(vec, dtype=np.float32)
                if arr.ndim != 1 or arr.shape[0] != embedding_dim:
                    raise ValueError(
                        f"Chunk {cid} vector shape {arr.shape} does not match expected ({embedding_dim},)."
                    )
                blob = arr.tobytes()
                conn.execute(
                    """
                    INSERT INTO chunk_embeddings (
                        chunk_id, embedding_model, embedding_dim, content_hash, vector_blob, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(chunk_id) DO UPDATE SET
                        embedding_model = excluded.embedding_model,
                        embedding_dim = excluded.embedding_dim,
                        content_hash = excluded.content_hash,
                        vector_blob = excluded.vector_blob,
                        created_at = excluded.created_at
                    """,
                    (cid, embedding_model, embedding_dim, c_hash, blob, now),
                )
                conn.execute(
                    """
                    UPDATE chunks
                    SET index_status = 'indexed',
                        embedding_model = ?,
                        embedding_dim = ?,
                        error_message = NULL,
                        updated_at = ?
                    WHERE chunk_id = ?
                    """,
                    (embedding_model, embedding_dim, now, cid),
                )
        return len(items)

    def mark_chunks_error(self, chunk_ids: Sequence[str], error_message: str) -> None:
        if not chunk_ids:
            return
        now = _utc_now()
        safe_msg = str(error_message)[:500]
        with self._transaction() as conn:
            for cid in chunk_ids:
                conn.execute(
                    """
                    UPDATE chunks
                    SET index_status = 'error',
                        error_message = ?,
                        retry_count = retry_count + 1,
                        updated_at = ?
                    WHERE chunk_id = ?
                    """,
                    (safe_msg, now, cid),
                )

    def start_run(
        self,
        *,
        run_id: str,
        scope: str,
        embedding_model: str,
        embedding_dim: int,
        total_chunks: int,
    ) -> None:
        now = _utc_now()
        with self._transaction() as conn:
            conn.execute(
                """
                INSERT INTO indexing_runs (
                    run_id, scope, status, embedding_model, embedding_dim,
                    total_chunks, embedded_chunks, skipped_unchanged, failed_chunks,
                    api_calls, last_error, started_at, updated_at
                ) VALUES (?, ?, 'running', ?, ?, ?, 0, 0, 0, 0, NULL, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    status = 'running',
                    total_chunks = excluded.total_chunks,
                    updated_at = excluded.updated_at
                """,
                (run_id, scope, embedding_model, embedding_dim, total_chunks, now, now),
            )

    def update_run(
        self,
        run_id: str,
        *,
        status: Optional[str] = None,
        embedded_chunks: Optional[int] = None,
        skipped_unchanged: Optional[int] = None,
        failed_chunks: Optional[int] = None,
        api_calls: Optional[int] = None,
        last_error: Optional[str] = None,
    ) -> None:
        fields: list[str] = ["updated_at = ?"]
        params: list[Any] = [_utc_now()]
        mapping = {
            "status": status,
            "embedded_chunks": embedded_chunks,
            "skipped_unchanged": skipped_unchanged,
            "failed_chunks": failed_chunks,
            "api_calls": api_calls,
            "last_error": last_error[:500] if last_error else last_error,
        }
        for col, val in mapping.items():
            if val is not None:
                fields.append(f"{col} = ?")
                params.append(val)
        params.append(run_id)
        with self._transaction() as conn:
            conn.execute(
                f"UPDATE indexing_runs SET {', '.join(fields)} WHERE run_id = ?",
                tuple(params),
            )

    def get_run(self, run_id: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM indexing_runs WHERE run_id = ?", (run_id,)).fetchone()
            return dict(row) if row is not None else None

    def iter_indexed_chunks_with_vectors(
        self,
        *,
        embedding_model: Optional[str] = None,
        embedding_dim: Optional[int] = None,
        chunk_ids: Optional[Sequence[str]] = None,
        batch_size: int = 256,
    ) -> Iterator[tuple[dict[str, Any], np.ndarray]]:
        where_clauses = ["c.index_status = 'indexed'"]
        base_params: list[Any] = []
        if embedding_model is not None:
            where_clauses.append("e.embedding_model = ?")
            base_params.append(embedding_model)
        if embedding_dim is not None:
            where_clauses.append("e.embedding_dim = ?")
            base_params.append(embedding_dim)
        if chunk_ids is not None:
            if not chunk_ids:
                return
            placeholders = ",".join("?" for _ in chunk_ids)
            where_clauses.append(f"c.chunk_id IN ({placeholders})")
            base_params.extend(chunk_ids)

        where_sql = " AND ".join(where_clauses)
        offset = 0
        while True:
            with self._connect() as conn:
                rows = conn.execute(
                    f"""
                    SELECT c.*, e.vector_blob
                    FROM chunks c
                    INNER JOIN chunk_embeddings e ON e.chunk_id = c.chunk_id
                    WHERE {where_sql}
                    ORDER BY c.chunk_id ASC
                    LIMIT ? OFFSET ?
                    """,
                    (*base_params, batch_size, offset),
                ).fetchall()
            if not rows:
                break
            for row in rows:
                vec = np.frombuffer(row["vector_blob"], dtype=np.float32).copy()
                yield self._row_to_chunk_dict(row), vec
            offset += len(rows)

    def status_summary(self) -> dict[str, Any]:
        with self._connect() as conn:
            doc_count = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
            chunk_count = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            emb_count = conn.execute("SELECT COUNT(*) FROM chunk_embeddings").fetchone()[0]
            status_rows = conn.execute(
                "SELECT index_status, COUNT(*) AS cnt FROM chunks GROUP BY index_status"
            ).fetchall()
            model_rows = conn.execute(
                "SELECT embedding_model, embedding_dim, COUNT(*) AS cnt FROM chunk_embeddings GROUP BY embedding_model, embedding_dim"
            ).fetchall()
        return {
            "db_path": str(self.db_path),
            "documents": int(doc_count),
            "chunks": int(chunk_count),
            "embeddings": int(emb_count),
            "by_status": {r["index_status"]: int(r["cnt"]) for r in status_rows},
            "by_model_dim": [
                {"model": r["embedding_model"], "dim": int(r["embedding_dim"]), "count": int(r["cnt"])}
                for r in model_rows
            ],
        }

    def backup_database(
        self,
        *,
        backup_dir: Optional[Path] = None,
        label: str = "backup",
        checkpoint_mode: str = "TRUNCATE",
        verify: bool = True,
    ) -> dict[str, Any]:
        """Create a verified WAL-checkpointed backup of this SQLite database."""
        target_dir = Path(backup_dir) if backup_dir is not None else Path(get_settings().backup_dir)
        return backup_sqlite_database(
            self.db_path,
            backup_dir=target_dir,
            label=label,
            checkpoint_mode=checkpoint_mode,
            verify=verify,
        )


def _inspect_sqlite_conn_counts(conn: sqlite3.Connection) -> dict[str, int]:
    tables = {
        r[0]
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
    }
    counts: dict[str, int] = {}
    for tbl in sorted(tables):
        counts[tbl] = int(conn.execute(f'SELECT COUNT(*) FROM "{tbl}"').fetchone()[0])
    return counts


def verify_sqlite_database(
    db_path: Path,
    *,
    required_tables: Sequence[str] = ("documents", "chunks", "chunk_embeddings", "indexing_runs"),
    expected_counts: Optional[dict[str, int]] = None,
) -> dict[str, Any]:
    """Open a SQLite file, verify `PRAGMA integrity_check`, required tables, and row counts."""
    path = Path(db_path)
    if not path.exists():
        raise FileNotFoundError(f"SQLite file not found: {path}")

    conn = sqlite3.connect(str(path), timeout=30.0)
    try:
        conn.execute("PRAGMA busy_timeout = 30000;")
        integrity_rows = [r[0] for r in conn.execute("PRAGMA integrity_check").fetchall()]
        if integrity_rows != ["ok"]:
            raise ValueError(f"SQLite integrity check failed for {path}: {integrity_rows[:5]}")
        counts = _inspect_sqlite_conn_counts(conn)
        missing_tables = [t for t in required_tables if t not in counts]
        if missing_tables:
            raise ValueError(f"SQLite backup {path} missing required tables: {missing_tables}")
        if expected_counts is not None:
            for tbl, exp in expected_counts.items():
                actual = counts.get(tbl)
                if actual != exp:
                    raise ValueError(
                        f"Row count mismatch on {path} table {tbl!r}: expected {exp}, got {actual}"
                    )
        return {
            "ok": True,
            "db_path": str(path),
            "size_bytes": int(path.stat().st_size),
            "integrity": integrity_rows[0],
            "table_counts": counts,
        }
    finally:
        conn.close()


def backup_sqlite_database(
    source_db_path: Path,
    *,
    backup_dir: Optional[Path] = None,
    label: str = "backup",
    checkpoint_mode: str = "TRUNCATE",
    verify: bool = True,
) -> dict[str, Any]:
    """
    Safely checkpoint WAL and create an atomic verified backup of `source_db_path`.
    Uses Python `sqlite3.Connection.backup()` so online writes do not corrupt copies.
    """
    src_path = Path(source_db_path)
    if not src_path.exists():
        raise FileNotFoundError(f"Source SQLite DB not found: {src_path}")

    allowed_modes = {"PASSIVE", "FULL", "RESTART", "TRUNCATE"}
    mode_upper = checkpoint_mode.strip().upper()
    if mode_upper not in allowed_modes:
        raise ValueError(f"Invalid checkpoint_mode={checkpoint_mode!r}; expected one of {sorted(allowed_modes)}")

    out_dir = Path(backup_dir) if backup_dir is not None else Path(get_settings().backup_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    safe_label = "".join(c if c.isalnum() or c in "-_" else "_" for c in label).strip("_") or "backup"
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    nonce = uuid.uuid4().hex[:6]
    tmp_path = out_dir / f".{src_path.stem}_{safe_label}_{ts}_{nonce}.db.tmp"
    final_path = out_dir / f"{src_path.stem}_{safe_label}_{ts}_{nonce}.db"

    src_conn = sqlite3.connect(str(src_path), timeout=30.0)
    try:
        src_conn.execute("PRAGMA busy_timeout = 30000;")
        wal_info: dict[str, Any] = {"requested_mode": mode_upper, "actual_mode": mode_upper}
        try:
            chk = src_conn.execute(f"PRAGMA wal_checkpoint({mode_upper});").fetchone()
            wal_info.update(
                {"busy": int(chk[0]), "log_frames": int(chk[1]), "checkpointed_frames": int(chk[2])}
                if chk
                else {}
            )
        except sqlite3.OperationalError:
            chk = src_conn.execute("PRAGMA wal_checkpoint(PASSIVE);").fetchone()
            wal_info["actual_mode"] = "PASSIVE"
            wal_info.update(
                {"busy": int(chk[0]), "log_frames": int(chk[1]), "checkpointed_frames": int(chk[2])}
                if chk
                else {}
            )

        src_counts = _inspect_sqlite_conn_counts(src_conn)

        dst_conn = sqlite3.connect(str(tmp_path), timeout=30.0)
        try:
            src_conn.backup(dst_conn)
            dst_conn.commit()
        finally:
            dst_conn.close()
    finally:
        src_conn.close()

    try:
        verified_info: Optional[dict[str, Any]] = None
        if verify:
            verified_info = verify_sqlite_database(
                tmp_path,
                required_tables=(),
                expected_counts=src_counts,
            )
        os.replace(tmp_path, final_path)
        return {
            "backup_path": str(final_path),
            "source_db_path": str(src_path),
            "size_bytes": int(final_path.stat().st_size),
            "wal_checkpoint": wal_info,
            "verified": bool(verify),
            "table_counts": verified_info["table_counts"] if verified_info else src_counts,
        }
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def restore_sqlite_database(
    backup_db_path: Path,
    target_db_path: Path,
    *,
    verify: bool = True,
) -> dict[str, Any]:
    """
    Verify a backup SQLite database and atomically restore it to `target_db_path`,
    clearing any stale `-wal`/`-shm` sidecars safely.
    """
    b_path = Path(backup_db_path)
    t_path = Path(target_db_path)
    backup_check = verify_sqlite_database(b_path, required_tables=())
    expected_counts = backup_check["table_counts"]

    t_path.parent.mkdir(parents=True, exist_ok=True)
    nonce = uuid.uuid4().hex[:8]
    tmp_restore = t_path.parent / f".{t_path.name}.restore_{nonce}.db.tmp"

    try:
        src_conn = sqlite3.connect(str(b_path), timeout=30.0)
        try:
            dst_conn = sqlite3.connect(str(tmp_restore), timeout=30.0)
            try:
                src_conn.backup(dst_conn)
                dst_conn.commit()
            finally:
                dst_conn.close()
        finally:
            src_conn.close()

        if verify:
            verify_sqlite_database(tmp_restore, required_tables=(), expected_counts=expected_counts)

        # Clear stale WAL/SHM sidecars before swapping restored rollback-journal DB into place
        import gc
        import time

        gc.collect()
        for suffix in ("-wal", "-shm"):
            sidecar = Path(str(t_path) + suffix)
            if not sidecar.exists():
                continue
            for attempt in range(5):
                try:
                    sidecar.unlink()
                    break
                except PermissionError:
                    if attempt == 4:
                        raise
                    gc.collect()
                    time.sleep(0.05)

        os.replace(tmp_restore, t_path)
        post_check = verify_sqlite_database(t_path, required_tables=(), expected_counts=expected_counts)
        return {
            "restored": True,
            "backup_path": str(b_path),
            "target_db_path": str(t_path),
            "size_bytes": post_check["size_bytes"],
            "table_counts": post_check["table_counts"],
        }
    finally:
        if tmp_restore.exists():
            try:
                tmp_restore.unlink()
            except OSError:
                pass
