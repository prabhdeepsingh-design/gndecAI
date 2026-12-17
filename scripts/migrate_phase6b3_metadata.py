"""
scripts/migrate_phase6b3_metadata.py
===================================
Phase 6B.3 non-destructive SQLite metadata migration.

- Leaves `data/gndec_full.db` and `data/full_index/*` 100% unmodified (identical SHA-256).
- Leaves `data/cleaned/*` and `data/*.json` 100% unmodified.
- Takes a verified WAL-checkpointed backup of `data/gndec_full.db` inside `data/backups/`.
- Writes corrected trust/policy/fee-conflict metadata into a separate database
  `data/gndec_full_6b3.db` using `sqlite3.Connection.backup()`, keeping all 523
  documents, 637 chunks, exact `chunk_id`s, text, and 637 768-dim embeddings intact.
- Updates `.env` (after saving `.env.bak_phase6b3`) to point `FULL_SQLITE_DB_PATH`
  to `data/gndec_full_6b3.db` while keeping `ACTIVE_INDEX_MODE=full` and
  `FULL_INDEX_DIR=data/full_index`.
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import shutil
import sqlite3
import sys
from collections import Counter
from datetime import datetime, timezone
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.chunking import (
    classify_source_trust_and_recency,
    detect_fee_conflict_metadata,
)
from backend.config import get_settings
from backend.hybrid_retriever import HybridRetriever
from backend.sqlite_store import SQLiteDocumentStore, backup_sqlite_database, verify_sqlite_database


def _sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _load_source_records_index() -> dict[str, dict[str, Any]]:
    """Read cleaned datasets strictly read-only to reconstruct exact parent records by ID."""
    by_id: dict[str, dict[str, Any]] = {}
    for fname in ("college_knowledge.json", "faculty_directory.json"):
        p = ROOT / "data" / "cleaned" / fname
        if not p.exists():
            continue
        rows = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(rows, list):
            for rec in rows:
                rid = str(rec.get("id") or "").strip()
                if rid:
                    by_id[rid] = rec
    return by_id


def _extract_title_from_text(text: str) -> str:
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


def _count_groups(conn: sqlite3.Connection) -> dict[str, dict[Any, int]]:
    pol = conn.execute(
        """
        SELECT source_classification, source_reliability, is_confirmed_policy, recency_status, COUNT(*)
        FROM chunks
        GROUP BY 1, 2, 3, 4
        ORDER BY 1, 3 DESC, 4
        """
    ).fetchall()
    by_cls_rel = Counter()
    by_policy = Counter()
    detailed = {}
    for cls, rel, is_pol, recency, cnt in pol:
        by_cls_rel[(cls, rel, bool(is_pol))] += cnt
        by_policy[bool(is_pol)] += cnt
        detailed[(cls, rel, bool(is_pol), recency)] = cnt
    return {
        "by_policy": dict(by_policy),
        "by_cls_rel_pol": {str(k): v for k, v in sorted(by_cls_rel.items())},
        "detailed": {str(k): v for k, v in sorted(detailed.items())},
    }


def run_migration(*, update_env: bool = True) -> dict[str, Any]:
    src_db = ROOT / "data" / "gndec_full.db"
    dst_db = ROOT / "data" / "gndec_full_6b3.db"
    faiss_file = ROOT / "data" / "full_index" / "full_corpus.faiss"
    manifest_file = ROOT / "data" / "full_index" / "full_corpus_manifest.json"

    pre_hashes = {
        "data/gndec_full.db": _sha256(src_db),
        "data/full_index/full_corpus.faiss": _sha256(faiss_file),
        "data/full_index/full_corpus_manifest.json": _sha256(manifest_file),
    }

    # 1. Verified backup of data/gndec_full.db
    bak_info = backup_sqlite_database(
        src_db,
        backup_dir=ROOT / "data" / "backups",
        label="pre_phase6b3",
        checkpoint_mode="TRUNCATE",
        verify=True,
    )

    # 2. Copy cleanly to temp target via sqlite3.Connection.backup
    tmp_dst = ROOT / "data" / f".gndec_full_6b3_{datetime.now(timezone.utc).strftime('%H%M%S')}.db.tmp"
    if tmp_dst.exists():
        tmp_dst.unlink()

    src_conn = sqlite3.connect(f"file:{src_db}?mode=ro", uri=True)
    src_conn.row_factory = sqlite3.Row
    before_counts = _count_groups(src_conn)

    raw_src = sqlite3.connect(str(src_db), timeout=30.0)
    tmp_conn = sqlite3.connect(str(tmp_dst), timeout=30.0)
    try:
        raw_src.backup(tmp_conn)
        tmp_conn.commit()
    finally:
        tmp_conn.close()
        raw_src.close()

    cleaned_by_id = _load_source_records_index()

    # Read-only reference date matching Phase 6B.1 Stage 1 baseline (2026-12-01)
    ref_date = datetime(2026, 12, 1, tzinfo=timezone.utc).date()
    now_iso = _utc_now()

    mig_conn = sqlite3.connect(str(tmp_dst), timeout=30.0)
    mig_conn.row_factory = sqlite3.Row
    changed_docs: list[dict[str, Any]] = []
    fee_conflict_docs: list[dict[str, Any]] = []

    try:
        mig_conn.execute("PRAGMA journal_mode = WAL;")
        doc_rows = mig_conn.execute("SELECT * FROM documents ORDER BY doc_id").fetchall()
        chunk_rows = mig_conn.execute(
            "SELECT * FROM chunks ORDER BY parent_doc_id, chunk_index"
        ).fetchall()
        chunks_by_doc: dict[str, list[sqlite3.Row]] = {}
        for cr in chunk_rows:
            chunks_by_doc.setdefault(cr["parent_doc_id"], []).append(cr)

        with mig_conn:
            for dr in doc_rows:
                doc_id = dr["doc_id"]
                orig_id = dr["original_record_id"]
                doc_chunks = chunks_by_doc.get(doc_id, [])
                c0_text = doc_chunks[0]["text"] if doc_chunks else ""
                fallback_title = _extract_title_from_text(c0_text)

                rec = cleaned_by_id.get(doc_id) or cleaned_by_id.get(orig_id)
                if rec is None:
                    rec = {
                        "id": doc_id,
                        "original_record_id": orig_id,
                        "source_file": dr["source_file"],
                        "category": dr["category"],
                        "section": dr["section"],
                        "page_ref": dr["page_ref"],
                        "doc_url": dr["doc_url"],
                        "last_updated": dr["last_updated"],
                        "question": fallback_title,
                        "answer": "\n".join(c["text"] for c in doc_chunks),
                    }
                question_title = str(rec.get("question") or fallback_title or "").strip()[:220]
                trust = classify_source_trust_and_recency(rec, reference_date=ref_date)
                conflict = detect_fee_conflict_metadata(
                    source_file=str(rec.get("source_file") or dr["source_file"]),
                    origin_ref=str(rec.get("origin_source_ref") or dr["doc_url"] or dr["source_file"]),
                    question=question_title,
                    answer=str(rec.get("answer") or c0_text),
                    section=str(dr["section"] or ""),
                )

                old_pol = bool(dr["is_confirmed_policy"])
                old_cls = str(dr["source_classification"])
                new_pol = bool(trust["is_confirmed_policy"])
                new_cls = str(trust["source_classification"])

                if old_pol != new_pol or old_cls != new_cls:
                    changed_docs.append(
                        {
                            "doc_id": doc_id,
                            "source_file": dr["source_file"],
                            "section": dr["section"],
                            "question": question_title,
                            "old_cls": old_cls,
                            "new_cls": new_cls,
                            "old_pol": old_pol,
                            "new_pol": new_pol,
                            "chunks": len(doc_chunks),
                        }
                    )

                if conflict is not None:
                    fee_conflict_docs.append(
                        {
                            "doc_id": doc_id,
                            "source_file": dr["source_file"],
                            "section": dr["section"],
                            "question": question_title,
                            "scope": conflict["fee_conflict_scope"],
                        }
                    )

                mig_conn.execute(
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
                        now_iso,
                        doc_id,
                    ),
                )

                for cr in doc_chunks:
                    try:
                        acad = json.loads(cr["academic_metadata_json"] or "{}")
                    except json.JSONDecodeError:
                        acad = {}
                    if question_title:
                        acad["record_title"] = question_title
                    if conflict is not None:
                        acad["fee_conflict"] = True
                        acad["fee_conflict_scope"] = conflict["fee_conflict_scope"]
                        acad["conflict_note"] = conflict["conflict_note"]
                    mig_conn.execute(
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
                            json.dumps(acad, ensure_ascii=False),
                            now_iso,
                            cr["chunk_id"],
                        ),
                    )
        mig_conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
    finally:
        mig_conn.close()
        src_conn.close()

    if dst_db.exists():
        backup_sqlite_database(dst_db, backup_dir=ROOT / "data" / "backups", label="prev_6b3_target")
    os.replace(tmp_dst, dst_db)
    # Remove leftover WAL/SHM sidecars from temp rename if any
    for side in (ROOT / "data" / f"{tmp_dst.name}-wal", ROOT / "data" / f"{tmp_dst.name}-shm"):
        if side.exists():
            side.unlink()

    verify_info = verify_sqlite_database(
        dst_db,
        expected_counts={"documents": 523, "chunks": 637, "chunk_embeddings": 637},
    )

    dst_conn = sqlite3.connect(f"file:{dst_db}?mode=ro", uri=True)
    after_counts = _count_groups(dst_conn)
    dst_conn.close()

    # Verify FAISS + manifest load cleanly with gndec_full_6b3.db and zero vector changes
    store = SQLiteDocumentStore(db_path=dst_db)
    ret = HybridRetriever.load_index_bundle(
        ROOT / "data" / "full_index",
        store,
        prefix="full_corpus",
        expected_dimension=768,
    )
    assert ret.chunk_count == 637
    assert ret.faiss_index.ntotal == 637
    assert ret.dimension == 768

    # Optionally update .env safely with backup
    env_backup_name = None
    if update_env:
        env_path = ROOT / ".env"
        env_bak = ROOT / ".env.bak_phase6b3"
        if not env_bak.exists():
            shutil.copy2(env_path, env_bak)
        env_backup_name = env_bak.name
        lines = env_path.read_text(encoding="utf-8").splitlines()
        new_lines = []
        found_full_db = False
        for ln in lines:
            st = ln.strip()
            if st.startswith("FULL_SQLITE_DB_PATH=") or st.startswith("# FULL_SQLITE_DB_PATH="):
                new_lines.append("FULL_SQLITE_DB_PATH=data/gndec_full_6b3.db")
                found_full_db = True
            else:
                new_lines.append(ln)
        if not found_full_db:
            new_lines.append("FULL_SQLITE_DB_PATH=data/gndec_full_6b3.db")
        env_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
        get_settings(reload=True)

    post_hashes = {
        "data/gndec_full.db": _sha256(src_db),
        "data/full_index/full_corpus.faiss": _sha256(faiss_file),
        "data/full_index/full_corpus_manifest.json": _sha256(manifest_file),
    }
    assert pre_hashes == post_hashes, f"Unexpected hash mutation: {pre_hashes} != {post_hashes}"

    return {
        "backup_path": bak_info["backup_path"],
        "migrated_db_path": str(dst_db),
        "migrated_db_sha256": _sha256(dst_db),
        "env_backup": env_backup_name,
        "verify_info": verify_info,
        "before_counts": before_counts,
        "after_counts": after_counts,
        "changed_docs_count": len(changed_docs),
        "changed_chunks_count": sum(d["chunks"] for d in changed_docs),
        "changed_docs": changed_docs,
        "fee_conflict_docs": fee_conflict_docs,
        "unchanged_hashes": post_hashes,
    }


if __name__ == "__main__":
    report = run_migration(update_env=True)
    print(json.dumps(report, indent=2, ensure_ascii=False))
