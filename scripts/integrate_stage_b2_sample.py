"""Stage B2 Safe Staging Integrator for Active Sample Knowledge Base."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.chunking import chunk_records, validate_chunks
from backend.embeddings import get_embedding_provider
from backend.hybrid_retriever import HybridRetriever
from backend.indexer import index_pending_chunks
from backend.retriever_runtime import reset_runtime_retriever
from backend.sqlite_store import (
    SQLiteDocumentStore,
    restore_sqlite_database,
    verify_sqlite_database,
)

MASTER_PATH = Path("data/gndec_leadership_and_applied_sciences_master.json")
ACTIVE_DB = Path("data/gndec_assistant.db")
ACTIVE_INDEX_DIR = Path("data/sample_index")
INDEX_PREFIX = "phase4b_sample"


def _load_and_chunk() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    payload = json.loads(MASTER_PATH.read_text(encoding="utf-8"))
    docs = payload["documents"]
    for d in docs:
        if "id" not in d and "doc_id" in d:
            d["id"] = d["doc_id"]
        if "question" not in d:
            d["question"] = d.get("page_ref") or d["doc_id"]
        if "answer" not in d and "text" in d:
            d["answer"] = d["text"]
    chunks = chunk_records(docs)
    val = validate_chunks(chunks)
    if not val.get("ok", True):
        raise RuntimeError(f"Chunk validation failed: {val}")
    return docs, chunks


def run_dry_run() -> None:
    docs, chunks = _load_and_chunk()
    conn = sqlite3.connect(f"file:{ACTIVE_DB}?mode=ro", uri=True)
    try:
        existing_ids = {r[0] for r in conn.execute("SELECT doc_id FROM documents").fetchall()}
        existing_chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    finally:
        conn.close()

    doc_ids = [d["doc_id"] for d in docs]
    assert len(doc_ids) == len(set(doc_ids)), "Duplicate doc_ids in master JSON!"
    updated_in_place = [d["doc_id"] for d in docs if d["doc_id"] in existing_ids]
    added_docs = [d["doc_id"] for d in docs if d["doc_id"] not in existing_ids]
    est_tokens = sum(max(1, len(c["text"]) // 4) for c in chunks)

    print("DRY_RUN_SUMMARY:")
    print(f"  existing_docs_in_db: {len(existing_ids)}")
    print(f"  master_records_total: {len(docs)}")
    print(f"  updated_in_place: {len(updated_in_place)} -> {updated_in_place}")
    print(f"  net_new_docs: {len(added_docs)}")
    print(f"  expected_final_docs: {len(existing_ids) + len(added_docs)}")
    print(f"  existing_chunks_in_db: {existing_chunks}")
    print(f"  stage_b2_chunks_to_upsert: {len(chunks)}")
    print(f"  estimated_tokens: {est_tokens}")
    print(f"  estimated_batches_at_16: {(len(chunks) + 15) // 16}")


def run_apply(backup_dir: Path) -> None:
    docs, chunks = _load_and_chunk()
    checksums = json.loads((backup_dir / "PRE_STAGE_B2_CHECKSUMS.json").read_text(encoding="utf-8"))
    sqlite_backup = Path(checksums["sqlite_backup"])
    if not sqlite_backup.exists():
        raise FileNotFoundError(f"SQLite backup not found: {sqlite_backup}")

    staging_dir = backup_dir / "staging"
    staging_idx_dir = staging_dir / "sample_index"
    staging_dir.mkdir(parents=True, exist_ok=True)
    staging_idx_dir.mkdir(parents=True, exist_ok=True)
    staging_db = staging_dir / "gndec_assistant_stage_b2.db"
    shutil.copy2(sqlite_backup, staging_db)

    store = SQLiteDocumentStore(staging_db)
    store.upsert_documents(docs)
    store.upsert_chunks(chunks)

    provider = get_embedding_provider()
    idx_res = index_pending_chunks(
        store,
        provider=provider,
        scope="sample",
        batch_size=16,
        inter_batch_delay_sec=0.5,
        max_texts_per_min=80,
        max_tokens_per_min=24000,
    )
    print("STAGING_INDEX_RESULT:", idx_res)

    idem_res = index_pending_chunks(store, provider=provider, scope="sample", batch_size=16)
    assert idem_res.get("embedded_now", 0) == 0, f"Idempotency failed: {idem_res}"

    retriever = HybridRetriever.from_sqlite_store(store, embedding_provider=provider)
    retriever.save_index_bundle(staging_idx_dir, prefix=INDEX_PREFIX)

    reloaded = HybridRetriever.load_index_bundle(
        staging_idx_dir,
        store,
        prefix=INDEX_PREFIX,
        embedding_provider=provider,
        expected_dimension=768,
    )
    v_staging = verify_sqlite_database(staging_db)
    assert v_staging["ok"], v_staging
    assert reloaded.chunk_count == v_staging["table_counts"]["chunks"] == v_staging["table_counts"]["chunk_embeddings"]
    print("STAGING_VERIFIED:", v_staging["table_counts"], "faiss_ntotal=", reloaded.faiss_index.ntotal)

    # Atomic promotion
    restore_res = restore_sqlite_database(staging_db, ACTIVE_DB, verify=True)
    assert restore_res.get("ok", True)
    for fname in (f"{INDEX_PREFIX}.faiss", f"{INDEX_PREFIX}_manifest.json"):
        tmp_dst = ACTIVE_INDEX_DIR / f"{fname}.tmp"
        shutil.copy2(staging_idx_dir / fname, tmp_dst)
        os.replace(tmp_dst, ACTIVE_INDEX_DIR / fname)

    reset_runtime_retriever()
    v_live = verify_sqlite_database(ACTIVE_DB)
    assert v_live["ok"], v_live
    print("LIVE_PROMOTION_VERIFIED:", v_live["table_counts"])


def run_rollback(backup_dir: Path) -> None:
    checksums = json.loads((backup_dir / "PRE_STAGE_B2_CHECKSUMS.json").read_text(encoding="utf-8"))
    sqlite_backup = Path(checksums["sqlite_backup"])
    restore_sqlite_database(sqlite_backup, ACTIVE_DB, verify=True)
    for rel, info in checksums["files"].items():
        shutil.copy2(Path(info["backup"]), Path(rel))
    reset_runtime_retriever()
    print("ROLLBACK_COMPLETE from", backup_dir)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--rollback", type=Path)
    parser.add_argument("--backup-dir", type=Path)
    args = parser.parse_args()

    if args.dry_run:
        run_dry_run()
    elif args.apply:
        if not args.backup_dir:
            raise SystemExit("--backup-dir is required with --apply")
        run_apply(args.backup_dir)
    elif args.rollback:
        run_rollback(args.rollback)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
