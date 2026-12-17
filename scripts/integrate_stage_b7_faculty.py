"""Stage B7 Safe Staging Integrator: Complete Deduplicated GNDEC Faculty Directory (275 records)."""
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

FAC_PATH = Path("data/cleaned/faculty_directory.json")
ACTIVE_DB = Path("data/gndec_assistant.db")
ACTIVE_INDEX_DIR = Path("data/sample_index")
INDEX_PREFIX = "phase4b_sample"


def _load_new_faculty_records() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    conn = sqlite3.connect(f"file:{ACTIVE_DB}?mode=ro", uri=True)
    existing_ids = {r[0] for r in conn.execute("SELECT doc_id FROM documents").fetchall()}
    conn.close()

    fac = json.loads(FAC_PATH.read_text(encoding="utf-8"))
    new_docs = []
    for r in fac:
        rid = str(r.get("id") or r.get("doc_id") or "").strip()
        u = str(r.get("doc_url", ""))
        is_hist_upd = ("id=354" in u or "id=485" in u) and "HISTORICAL / UNVERIFIED" in str(r.get("answer", ""))
        if not rid or (rid in existing_ids and not is_hist_upd):
            continue
        doc = dict(r)
        doc["id"] = rid
        doc["doc_id"] = rid
        doc["original_record_id"] = rid
        doc["question"] = doc.get("question") or f"{doc.get('section', 'Faculty')} — {rid}"
        doc["answer"] = doc.get("answer") or doc.get("text", "")
        doc["source_file"] = doc.get("source_file") or "faculty.json"
        doc["category"] = doc.get("category") or "Faculty"
        new_docs.append(doc)

    chunks = chunk_records(new_docs)
    val = validate_chunks(chunks)
    if not val.get("ok", True):
        raise RuntimeError(f"Chunk validation failed: {val}")
    return new_docs, chunks


def run_dry_run() -> None:
    new_docs, chunks = _load_new_faculty_records()
    conn = sqlite3.connect(f"file:{ACTIVE_DB}?mode=ro", uri=True)
    existing_docs = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
    existing_chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    conn.close()
    est_tokens = sum(max(1, len(c["text"]) // 4) for c in chunks)
    print("STAGE_B7_DRY_RUN:")
    print(f"  existing_docs: {existing_docs}")
    print(f"  new_faculty_docs_to_add: {len(new_docs)}")
    print(f"  expected_final_docs: {existing_docs + len(new_docs)}")
    print(f"  existing_chunks: {existing_chunks}")
    print(f"  new_faculty_chunks: {len(chunks)}")
    print(f"  expected_final_chunks: {existing_chunks + len(chunks)}")
    print(f"  est_tokens: {est_tokens}, est_batches_16: {(len(chunks) + 15) // 16}")


def _load_checksums(backup_dir: Path) -> dict[str, Any]:
    for name in ("PRE_STAGE_B7_2_CHECKSUMS.json", "PRE_STAGE_B7_CHECKSUMS.json"):
        p = backup_dir / name
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"No checksums manifest found in {backup_dir}")


def run_apply(backup_dir: Path) -> None:
    new_docs, chunks = _load_new_faculty_records()
    ck = _load_checksums(backup_dir)
    sqlite_backup = Path(ck["sqlite_backup"])
    staging_dir = backup_dir / "staging"
    staging_idx = staging_dir / "sample_index"
    staging_dir.mkdir(parents=True, exist_ok=True)
    staging_idx.mkdir(parents=True, exist_ok=True)
    staging_db = staging_dir / "gndec_assistant_stage_b7.db"
    shutil.copy2(sqlite_backup, staging_db)

    store = SQLiteDocumentStore(staging_db)
    store.upsert_documents(new_docs)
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
    idem = index_pending_chunks(store, provider=provider, scope="sample", batch_size=16)
    assert idem.get("embedded_now", 0) == 0, f"Idempotency failed: {idem}"

    retriever = HybridRetriever.from_sqlite_store(store, embedding_provider=provider)
    retriever.save_index_bundle(staging_idx, prefix=INDEX_PREFIX)
    reloaded = HybridRetriever.load_index_bundle(
        staging_idx, store, prefix=INDEX_PREFIX, embedding_provider=provider, expected_dimension=768
    )
    vs = verify_sqlite_database(staging_db)
    assert vs["ok"], vs
    assert reloaded.chunk_count == vs["table_counts"]["chunks"] == vs["table_counts"]["chunk_embeddings"]
    print("STAGING_VERIFIED:", vs["table_counts"], "faiss_ntotal=", reloaded.faiss_index.ntotal)

    restore_res = restore_sqlite_database(staging_db, ACTIVE_DB, verify=True)
    assert restore_res.get("ok", True)
    for fname in (f"{INDEX_PREFIX}.faiss", f"{INDEX_PREFIX}_manifest.json"):
        tmp_dst = ACTIVE_INDEX_DIR / f"{fname}.tmp"
        shutil.copy2(staging_idx / fname, tmp_dst)
        os.replace(tmp_dst, ACTIVE_INDEX_DIR / fname)

    reset_runtime_retriever()
    vl = verify_sqlite_database(ACTIVE_DB)
    assert vl["ok"], vl
    print("LIVE_PROMOTION_VERIFIED:", vl["table_counts"])


def run_rollback(backup_dir: Path) -> None:
    ck = _load_checksums(backup_dir)
    restore_sqlite_database(Path(ck["sqlite_backup"]), ACTIVE_DB, verify=True)
    for fname in ("phase4b_sample.faiss", "phase4b_sample_manifest.json"):
        shutil.copy2(backup_dir / fname, ACTIVE_INDEX_DIR / fname)
    shutil.copy2(backup_dir / "faculty_directory.json", FAC_PATH)
    reset_runtime_retriever()
    print("STAGE_B7_ROLLBACK_COMPLETE from", backup_dir)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--apply", action="store_true")
    p.add_argument("--rollback", type=Path)
    p.add_argument("--backup-dir", type=Path)
    args = p.parse_args()
    if args.dry_run:
        run_dry_run()
    elif args.apply:
        if not args.backup_dir:
            raise SystemExit("--backup-dir is required with --apply")
        run_apply(args.backup_dir)
    elif args.rollback:
        run_rollback(args.rollback)
    else:
        p.print_help()


if __name__ == "__main__":
    main()
