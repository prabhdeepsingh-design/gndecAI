"""
scripts/run_stage1_indexing.py — Phase 6B.1 Controlled Stage 1 Priority Indexing
================================================================================
Safely indexes ONLY the curated Stage 1 priority records (~523 docs, ~637 chunks)
into the isolated `FULL_SQLITE_DB_PATH` (`data/gndec_full.db`) and writes the atomic
FAISS bundle into `FULL_INDEX_DIR` (`data/full_index/`).

Strict Guardrails:
- NEVER touches `data/gndec_assistant.db` (opened read-only only to seed overlapping
  unchanged sample vectors) or `data/sample_index/`.
- NEVER changes `ACTIVE_INDEX_MODE` (remains `sample`).
- NEVER loads Stage 2/3 records (`syllabi_clean.json`, `gndec_data.json`,
  `gndec_facts.json`, `learned_facts.json`).
- Enforces `80` texts/min and `24,000` estimated tokens/min rolling quota caps,
  demonstrates pause & resume cleanly via `max_chunks`, builds atomic FAISS bundle,
  verifies SQLite integrity & SHA-256 checksums, and runs Stage 1 retrieval queries.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import pathlib
import sqlite3
import sys
import time
from collections import Counter
from ctypes import wintypes
from datetime import date
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.config import get_settings  # noqa: E402
from backend.embeddings import (  # noqa: E402
    SlidingWindowQuotaLimiter,
    estimate_token_count,
    get_embedding_provider,
)
from backend.hybrid_retriever import HybridRetriever  # noqa: E402
from backend.indexer import index_pending_chunks, prepare_documents_for_indexing  # noqa: E402
from backend.sqlite_store import (  # noqa: E402
    SQLiteDocumentStore,
    verify_sqlite_database,
)

STAGE1_CURATED_SOURCES = frozenset(
    {
        "admission_process.json",
        "fee_structures.json",
        "courses_offered.json",
        "notices.json",
        "datesheets.json",
        "tnp_data.json",
        "documents/Placement_Brochure_2026.pdf",
        "verified_facts.json",
        "external_facts.json",
    }
)


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            blk = f.read(1024 * 1024)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def _mem_mb() -> tuple[float, float]:
    class _PMC(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    kernel32 = ctypes.windll.kernel32
    psapi = ctypes.windll.psapi
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PMC), wintypes.DWORD]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    pmc = _PMC()
    pmc.cb = ctypes.sizeof(_PMC)
    psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
    return round(pmc.WorkingSetSize / (1024 * 1024), 2), round(pmc.PagefileUsage / (1024 * 1024), 2)


def load_stage1_documents(data_dir: pathlib.Path) -> list[dict[str, Any]]:
    cleaned_dir = data_dir / "cleaned"
    faculty = json.loads((cleaned_dir / "faculty_directory.json").read_text(encoding="utf-8"))
    college = json.loads((cleaned_dir / "college_knowledge.json").read_text(encoding="utf-8"))
    curated = [r for r in college if r.get("source_file") in STAGE1_CURATED_SOURCES]
    return faculty + curated


def seed_overlapping_sample_vectors(
    sample_db_path: pathlib.Path,
    full_store: SQLiteDocumentStore,
    *,
    embedding_model: str,
    embedding_dim: int,
) -> int:
    """Copy matching unchanged Stage 1 vectors read-only from `sample_db_path` without re-calling Gemini."""
    pending = full_store.get_chunks_needing_indexing(
        embedding_model=embedding_model,
        embedding_dim=embedding_dim,
    )
    if not pending or not sample_db_path.exists():
        return 0

    pending_by_id = {ch["chunk_id"]: ch for ch in pending}
    ro_conn = sqlite3.connect(f"file:{sample_db_path.resolve()}?mode=ro", uri=True)
    try:
        rows = ro_conn.execute(
            """
            SELECT chunk_id, content_hash, vector_blob
            FROM chunk_embeddings
            WHERE embedding_model = ? AND embedding_dim = ?
            """,
            (embedding_model, embedding_dim),
        ).fetchall()
    finally:
        ro_conn.close()

    import numpy as np

    matched_items: list[tuple[str, str, list[float]]] = []
    for cid, c_hash, blob in rows:
        ch = pending_by_id.get(cid)
        if ch is not None and ch["content_hash"] == c_hash:
            vec = np.frombuffer(blob, dtype=np.float32)
            if vec.shape == (embedding_dim,):
                matched_items.append((cid, c_hash, vec.tolist()))

    if not matched_items:
        return 0
    return full_store.save_chunk_embeddings(
        matched_items,
        embedding_model=embedding_model,
        embedding_dim=embedding_dim,
    )


def main() -> int:
    import logging

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Controlled Phase 6B.1 Stage 1 indexing runner")
    parser.add_argument("--dry-run", action="store_true", help="Prepare DB & seed sample overlap with 0 Gemini calls")
    parser.add_argument("--pause-after", type=int, default=80, help="First phase max_chunks to prove pause/resume (0 skips initial pause)")
    parser.add_argument("--max-new-chunks", type=int, default=575, help="Hard ceiling on new chunks embedded across Stage 1")
    parser.add_argument("--max-api-calls", type=int, default=45, help="Hard ceiling on Gemini document embed API calls")
    parser.add_argument("--skip-retrieval-tests", action="store_true", help="Skip live query retrieval checks")
    args = parser.parse_args()

    cfg = get_settings(reload=True)
    if cfg.active_index_mode != "sample":
        raise RuntimeError(f"Expected ACTIVE_INDEX_MODE='sample' during Stage 1 build, got {cfg.active_index_mode!r}")
    if cfg.gemini_embedding_model != "gemini-embedding-001" or cfg.gemini_embedding_dimension != 768:
        raise RuntimeError("Gemini embedding config must remain gemini-embedding-001 @ 768 dims")

    sample_db = pathlib.Path(cfg.sqlite_db_path)
    full_db = pathlib.Path(cfg.full_sqlite_db_path)
    sample_faiss = pathlib.Path(cfg.sample_index_dir) / f"{cfg.sample_index_prefix}.faiss"
    sample_manifest = pathlib.Path(cfg.sample_index_dir) / f"{cfg.sample_index_prefix}_manifest.json"
    full_index_dir = pathlib.Path(cfg.full_index_dir)
    full_prefix = cfg.full_index_prefix

    if sample_db.resolve() == full_db.resolve():
        raise RuntimeError("FULL_SQLITE_DB_PATH must be distinct from sample SQLITE_DB_PATH")
    if pathlib.Path(cfg.sample_index_dir).resolve() == full_index_dir.resolve():
        raise RuntimeError("FULL_INDEX_DIR must be distinct from SAMPLE_INDEX_DIR")

    pre_hashes = {
        "sample_db": _sha256_file(sample_db),
        "sample_faiss": _sha256_file(sample_faiss),
        "sample_manifest": _sha256_file(sample_manifest),
    }
    print("PRE_SAMPLE_HASHES:", json.dumps(pre_hashes))
    print("MEM_START_MB:", _mem_mb())

    docs = load_stage1_documents(pathlib.Path(cfg.data_dir))
    print(f"STAGE1_DOCS: {len(docs)} | sources={dict(Counter(d['source_file'] for d in docs))}")
    if len(docs) > 550:
        raise RuntimeError(f"Safety stop: Stage 1 loaded {len(docs)} docs (>550 ceiling)")

    full_store = SQLiteDocumentStore(db_path=full_db, settings=cfg)
    prep = prepare_documents_for_indexing(
        full_store,
        docs,
        target_size=1000,
        overlap=150,
        embedding_model=cfg.gemini_embedding_model,
        embedding_dim=cfg.gemini_embedding_dimension,
        reference_date=date(2026, 12, 1),
    )
    print(
        f"PREPARED_STAGE1: docs={prep['document_count']} chunks={prep['chunk_count']} "
        f"est_tokens={sum(estimate_token_count(c['text']) for c in prep['chunks'])}"
    )

    seeded_now = seed_overlapping_sample_vectors(
        sample_db,
        full_store,
        embedding_model=cfg.gemini_embedding_model,
        embedding_dim=cfg.gemini_embedding_dimension,
    )
    pre_status = full_store.status_summary()
    print(f"SEEDED_FROM_SAMPLE: {seeded_now} | PRE_INDEX_STATUS: {json.dumps(pre_status)}")

    if args.dry_run:
        print("DRY_RUN complete — zero Gemini API calls executed.")
        return 0

    provider = get_embedding_provider(reload_settings=True)
    limiter = SlidingWindowQuotaLimiter(
        max_texts_per_min=min(80, cfg.gemini_embedding_max_texts_per_min),
        max_tokens_per_min=min(24000, cfg.gemini_embedding_max_tokens_per_min),
    )

    t0 = time.perf_counter()
    pause_result = None
    calls_used = 0
    embedded_total = 0

    if args.pause_after > 0:
        pending_before = full_store.get_chunks_needing_indexing(
            embedding_model=provider.model, embedding_dim=provider.dimension
        )
        if len(pending_before) > args.pause_after:
            print(f"\n=== Phase A: Controlled Pause Run (max_chunks={args.pause_after}) ===")
            pause_result = index_pending_chunks(
                full_store,
                provider=provider,
                scope="phase6b_stage1_part1",
                batch_size=16,
                inter_batch_delay_sec=0.5,
                max_chunks=args.pause_after,
                max_api_calls=max(1, (args.pause_after + 15) // 16),
                pause_on_rate_limit=True,
                quota_limiter=limiter,
                on_batch_saved=lambda done, tot: print(f"  [part1] embedded {done}/{tot} pending", flush=True),
            )
            calls_used += int(pause_result["api_calls"])
            embedded_total += int(pause_result["embedded_now"])
            print("PART1_RESULT:", json.dumps(pause_result))

    remaining_budget_chunks = max(0, args.max_new_chunks - embedded_total)
    remaining_budget_calls = max(0, args.max_api_calls - calls_used)
    print(
        f"\n=== Phase B: Resumed Stage 1 Completion (max_chunks={remaining_budget_chunks}, max_api_calls={remaining_budget_calls}) ==="
    )
    resume_result = index_pending_chunks(
        full_store,
        provider=provider,
        scope="phase6b_stage1_complete",
        batch_size=16,
        inter_batch_delay_sec=0.5,
        max_chunks=remaining_budget_chunks,
        max_api_calls=remaining_budget_calls,
        pause_on_rate_limit=True,
        quota_limiter=limiter,
        on_batch_saved=lambda done, tot: print(f"  [resume] embedded {done}/{tot} remaining", flush=True),
    )
    calls_used += int(resume_result["api_calls"])
    embedded_total += int(resume_result["embedded_now"])
    print("RESUME_RESULT:", json.dumps(resume_result))

    # Idempotency check (must perform 0 API calls)
    noop_result = index_pending_chunks(
        full_store,
        provider=provider,
        scope="phase6b_stage1_idempotent",
        batch_size=16,
        quota_limiter=limiter,
    )
    print("IDEMPOTENT_RECHECK:", json.dumps(noop_result))

    emb_elapsed = round(time.perf_counter() - t0, 2)
    post_status = full_store.status_summary()
    db_verify = verify_sqlite_database(full_db)
    print(f"FULL_DB_STATUS ({emb_elapsed}s): {json.dumps(post_status)}")
    print("FULL_DB_INTEGRITY:", json.dumps(db_verify))

    if post_status["by_status"].get("indexed", 0) != post_status["chunks"]:
        raise RuntimeError(
            f"Stage 1 paused/incomplete: {post_status['by_status']} (elapsed={emb_elapsed}s)"
        )

    print("\n=== Building Atomic Full Stage 1 FAISS Bundle ===")
    retriever = HybridRetriever.from_sqlite_store(
        full_store,
        embedding_model=provider.model,
        embedding_dim=provider.dimension,
        embedding_provider=provider,
    )
    bundle = retriever.save_index_bundle(full_index_dir, prefix=full_prefix)
    print("SAVED_FULL_BUNDLE:", json.dumps(bundle))
    print("MEM_AFTER_SAVE_MB:", _mem_mb())

    reloaded = HybridRetriever.load_index_bundle(
        full_index_dir,
        full_store,
        prefix=full_prefix,
        embedding_provider=provider,
        expected_dimension=provider.dimension,
    )
    print(
        f"RELOADED_FULL_BUNDLE: chunks={reloaded.chunk_count} ntotal={reloaded.faiss_index.ntotal} "
        f"dim={reloaded.dimension}"
    )
    print("MEM_AFTER_RELOAD_MB:", _mem_mb())

    retrieval_results = []
    if not args.skip_retrieval_tests:
        print("\n=== Stage 1 Retrieval Verification Across Required Categories ===")
        test_queries = [
            ("faculty_new_non_sample", "Who is Dr. Amit Jain in Computer Science department at GNDEC and what is his official email?", "faculty.json"),
            ("faculty_sample_cse", "What is Amanpreet Singh Brar designation and email in CSE?", "faculty.json"),
            ("fees", "What is the B.Tech and M.Tech semester fee structure at GNDEC?", "fee_structures.json"),
            ("admission", "What is the 70% Rural Quota eligibility for GNDEC B.Tech admission?", "admission_process.json"),
            ("courses", "Which B.Tech and M.Tech courses and branches are offered at GNDEC?", "courses_offered.json"),
            ("notices", "What official notices and helpline numbers are published by GNDEC?", "notices.json"),
            ("datesheets", "Where can I check GNDEC end semester examination datesheets and schedules?", "datesheets.json"),
            ("placements", "What is GNDEC Training and Placement Cell record, packages and Placement Brochure 2026 details?", "tnp_data.json|documents/Placement_Brochure_2026.pdf"),
        ]
        for label, q_text, exp_sources in test_queries:
            res = reloaded.hybrid_search_with_assessment(q_text, k=5)
            hits = res["results"]
            top_files = [h["source_file"] for h in hits[:3]]
            matched = any(sf in exp_sources.split("|") for sf in top_files)
            row = {
                "label": label,
                "status": res["coverage_assessment"]["status"],
                "top1_id": hits[0]["parent_doc_id"] if hits else None,
                "top1_source": hits[0]["source_file"] if hits else None,
                "top1_section": str(hits[0].get("section"))[:60] if hits else None,
                "top1_score": hits[0]["score"] if hits else None,
                "top1_confirmed_policy": hits[0]["is_confirmed_policy"] if hits else None,
                "top1_snippet": (hits[0]["text"][:140].replace("\n", " ")) if hits else None,
                "top3_sources": top_files,
                "matched_expected": matched,
            }
            retrieval_results.append(row)
            print("  QUERY:", json.dumps(row, ensure_ascii=False))

    post_hashes = {
        "sample_db": _sha256_file(sample_db),
        "sample_faiss": _sha256_file(sample_faiss),
        "sample_manifest": _sha256_file(sample_manifest),
    }
    if post_hashes != pre_hashes:
        raise RuntimeError(f"CRITICAL: Sample files changed! pre={pre_hashes} post={post_hashes}")
    print("POST_SAMPLE_HASHES_UNCHANGED: True")
    print("PROVIDER_USAGE:", json.dumps(provider.usage_stats()))
    print("LIMITER_STATS:", json.dumps(limiter.stats()))
    print("MEM_END_MB:", _mem_mb())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
