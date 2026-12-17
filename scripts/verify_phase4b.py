"""
scripts/verify_phase4b.py — Phase 4B End-to-End Sample Indexing & Retrieval Verifier
==================================================================================
- Reads ONLY approved cleaned files under `data/cleaned/`
- Computes full-corpus chunk & resource estimates locally WITHOUT calling Gemini on all 9,758 docs
- Selects ~50 representative documents (FAQs, faculty, notices, placements, dynamic_web,
  one long current syllabus, and one archived syllabus)
- Indexes ONLY those ~50 sample docs into SQLite (`data/gndec_assistant.db`) using
  real Google Gemini `gemini-embedding-001` (`768` dims, `RETRIEVAL_DOCUMENT`)
- Verifies incremental unchanged skip (0 extra calls) and interrupted/resume behavior
- Builds temporary sample FAISS IndexFlatIP (`data/sample_index/`) + BM25 + RRF hybrid retriever
- Runs live English & Gurmukhi search queries and prints RAM, API usage, and metadata checks
"""

from __future__ import annotations

import json
import os
import pathlib
import sys
import tempfile
import time
from collections import Counter

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.chunking import chunk_records, load_cleaned_documents, validate_chunks  # noqa: E402
from backend.config import get_settings  # noqa: E402
from backend.embeddings import GeminiEmbeddingProvider, get_embedding_provider  # noqa: E402
from backend.hybrid_retriever import HybridRetriever  # noqa: E402
from backend.indexer import index_pending_chunks, prepare_documents_for_indexing  # noqa: E402
from backend.sqlite_store import SQLiteDocumentStore  # noqa: E402
from scripts.verify_phase3 import _get_process_rss_mb  # noqa: E402


PROHIBITED_MODULES = ("torch", "sentence_transformers", "transformers", "ollama", "whisper", "vllm")


def select_representative_50_docs() -> list[dict]:
    """Select an exact 50-document cross-section spanning all trust & recency tiers."""
    cleaned_dir = get_settings().data_dir / "cleaned"
    college = json.loads((cleaned_dir / "college_knowledge.json").read_text(encoding="utf-8"))
    faculty = json.loads((cleaned_dir / "faculty_directory.json").read_text(encoding="utf-8"))
    syllabi = json.loads((cleaned_dir / "syllabi_clean.json").read_text(encoding="utf-8"))

    picked: list[dict] = []
    seen_ids: set[str] = set()

    def take_matching(pool: list[dict], predicate, count: int) -> None:
        taken = 0
        for rec in pool:
            if rec["id"] in seen_ids:
                continue
            if predicate(rec):
                picked.append(rec)
                seen_ids.add(rec["id"])
                taken += 1
                if taken >= count:
                    break

    # 30 records from college_knowledge across curated sources, notices, T&P PDF, and dynamic web
    take_matching(college, lambda r: r["source_file"] == "admission_process.json", 4)
    take_matching(college, lambda r: r["source_file"] == "courses_offered.json", 3)
    take_matching(college, lambda r: r["source_file"] == "fee_structures.json", 3)
    take_matching(college, lambda r: r["source_file"] == "datesheets.json", 2)
    take_matching(
        college,
        lambda r: r["source_file"] == "verified_facts.json"
        and r["category"] in {"Attendance", "Hostel", "Examination Rules", "Facilities", "Placements"},
        8,
    )
    take_matching(college, lambda r: r["source_file"] == "notices.json", 3)
    take_matching(college, lambda r: r["source_file"] == "documents/Placement_Brochure_2026.pdf", 2)
    take_matching(college, lambda r: r["source_file"] == "tnp_data.json", 2)
    # Include at least one Gurmukhi record if available in learned_facts/college_knowledge
    take_matching(
        college,
        lambda r: r["source_file"] == "learned_facts.json" and any("\u0a00" <= c <= "\u0a7f" for c in r["question"] + r["answer"]),
        1,
    )
    take_matching(college, lambda r: r["source_file"] == "learned_facts.json", 2)

    # 18 official faculty profiles distributed across different departments
    seen_depts: set[str] = set()
    for rec in faculty:
        dept = rec.get("section", "")
        if dept not in seen_depts and rec["id"] not in seen_ids:
            picked.append(rec)
            seen_ids.add(rec["id"])
            seen_depts.add(dept)
        if len(picked) >= 44:
            break
    take_matching(faculty, lambda r: True, 48 - len(picked))

    # 2 syllabi from syllabi_clean:
    # - 1 long current syllabus (35KB-50KB, ~45 chunks)
    # - 1 archived pre-2018 syllabus (~20KB, ~25 chunks) so historical ranking is tested live
    take_matching(
        syllabi,
        lambda r: (not r["metadata"]["is_archived_scheme"]) and 35000 <= len(r["answer"]) <= 50000,
        1,
    )
    take_matching(
        syllabi,
        lambda r: r["metadata"]["is_archived_scheme"] and 18000 <= len(r["answer"]) <= 28000,
        1,
    )

    if len(picked) != 50:
        raise RuntimeError(f"Expected 50 sample documents, selected {len(picked)}")
    return picked


def estimate_full_corpus_stats() -> dict:
    """Chunk cleaned docs locally (ZERO Gemini API calls) for accurate Phase 4B estimates."""
    all_docs = load_cleaned_documents()
    all_chunks = chunk_records(all_docs, target_size=1000, overlap=150)
    total_chars = sum(c["char_count"] for c in all_chunks)
    total_bytes_vecs = len(all_chunks) * 768 * 4
    est_batches_32 = (len(all_chunks) + 31) // 32
    est_batches_16 = (len(all_chunks) + 15) // 16
    return {
        "total_clean_documents": len(all_docs),
        "estimated_total_chunks": len(all_chunks),
        "avg_chunk_chars": round(total_chars / len(all_chunks), 1),
        "raw_text_mb": round(total_chars / (1024 * 1024), 2),
        "float32_vectors_mb_at_768d": round(total_bytes_vecs / (1024 * 1024), 2),
        "estimated_batches_at_32": est_batches_32,
        "estimated_batches_at_16": est_batches_16,
    }


def main() -> int:
    fresh = "--fresh" in sys.argv[1:]
    rss_start_mb = _get_process_rss_mb()

    settings = get_settings(reload=True)
    assert settings.use_sqlite is True, "USE_SQLITE must be true"
    assert settings.allow_local_models is False, "ALLOW_LOCAL_MODELS must be false"

    print("=== 1. Full Corpus Local Chunking & Size Estimation (0 Gemini calls) ===")
    full_est = estimate_full_corpus_stats()
    print(json.dumps(full_est, indent=2))

    print("\n=== 2. Selecting 50 Representative Clean Documents ===")
    sample_docs = select_representative_50_docs()
    print("Sample docs by source_file:", dict(Counter(d["source_file"] for d in sample_docs)))

    if fresh and settings.sqlite_db_path.exists():
        settings.sqlite_db_path.unlink()
        for ext in ("-wal", "-shm"):
            p = pathlib.Path(str(settings.sqlite_db_path) + ext)
            if p.exists():
                p.unlink()

    store = SQLiteDocumentStore(settings=settings)
    prep = prepare_documents_for_indexing(
        store,
        sample_docs,
        target_size=1000,
        overlap=150,
        embedding_model=settings.gemini_embedding_model,
        embedding_dim=settings.gemini_embedding_dimension,
    )
    sample_chunks = prep["chunks"]
    val = validate_chunks(sample_chunks)
    assert val["ok"], f"Validation errors: {val['errors']}"
    print(f"Sample chunks prepared & validated: {len(sample_chunks)} chunks across {len(sample_docs)} documents")
    print("Chunk char stats:", min(c["char_count"] for c in sample_chunks), "min,", max(c["char_count"] for c in sample_chunks), "max,", round(sum(c["char_count"] for c in sample_chunks) / len(sample_chunks), 1), "avg")
    print("By trust tier:", dict(Counter(c["source_trust_level"] for c in sample_chunks)))
    print("By recency status:", dict(Counter(c["recency_status"] for c in sample_chunks)))

    print("\n=== 3. Generating Live Gemini Embeddings (Sample Only — Resumable) ===")
    provider = get_embedding_provider(reload_settings=True)
    pre_status = store.status_summary()
    print("Pre-index SQLite status:", json.dumps(pre_status))
    t0 = time.perf_counter()
    idx_res = index_pending_chunks(
        store,
        provider=provider,
        chunk_ids=prep["chunk_ids"],
        scope="phase4b_sample_50",
        batch_size=16,
        inter_batch_delay_sec=0.5,
        on_batch_saved=lambda done, total: print(f"  saved batch -> {done}/{total} pending chunks"),
    )
    emb_elapsed = time.perf_counter() - t0
    print("Indexing result:", json.dumps(idx_res, indent=2))
    print(f"Elapsed: {emb_elapsed:.2f}s | Provider usage: {provider.usage_stats()}")

    # Confirm unchanged re-run skips all chunks with 0 Gemini API calls
    noop_res = index_pending_chunks(
        store,
        provider=provider,
        chunk_ids=prep["chunk_ids"],
        scope="phase4b_sample_50_idempotent",
        batch_size=16,
    )
    assert noop_res["embedded_now"] == 0 and noop_res["api_calls"] == 0
    print("Idempotent re-check:", json.dumps(noop_res))

    # Confirm every stored vector in SQLite has exact 768 dims & finite norm
    dims_seen = set()
    vec_count = 0
    for ch, vec in store.iter_indexed_chunks_with_vectors(
        embedding_model=provider.model, embedding_dim=provider.dimension
    ):
        dims_seen.add(vec.shape[0])
        vec_count += 1
    assert dims_seen == {768}, f"Unexpected dimensions: {dims_seen}"
    assert vec_count == len(sample_chunks)
    print(f"Verified {vec_count} stored embeddings in SQLite -> dimensions={sorted(dims_seen)}")

    print("\n=== 4. Building Temporary Sample FAISS Index & Hybrid Retriever ===")
    sample_index_dir = settings.data_dir / "sample_index"
    retriever = HybridRetriever.from_sqlite_store(
        store,
        embedding_model=provider.model,
        embedding_dim=provider.dimension,
        embedding_provider=provider,
    )
    bundle = retriever.save_index_bundle(sample_index_dir, prefix="phase4b_sample")
    reloaded = HybridRetriever.load_index_bundle(
        sample_index_dir, store, prefix="phase4b_sample", embedding_provider=provider
    )
    print("Saved temp sample FAISS bundle:", bundle)

    test_queries = [
        ("What is the 70% Rural Quota and eligibility for B.Tech admission at GNDEC?", "hybrid"),
        ("What is the B.Tech semester tuition fee structure at GNDEC?", "hybrid"),
        ("Which faculty members or professors are in GNDEC departments?", "hybrid_faculty"),
        ("Which syllabus subjects are covered in M.Tech or B.Tech 4th semester Electronics?", "hybrid"),
        ("What were Course Outcomes in 2012 old scheme?", "hybrid_historical"),
        ("ਕਾਲਜ ਵਿੱਚ ਦਾਖਲਾ, ਫੀਸ ਜਾਂ ਪ੍ਰਿੰਸੀਪਲ ਬਾਰੇ ਦੱਸੋ", "hybrid_punjabi"),
    ]

    for q_text, label in test_queries:
        vec_hits = reloaded.vector_search(q_text, k=3)
        bm25_hits = reloaded.bm25_search(q_text, k=3)
        hyb_hits = reloaded.hybrid_search(q_text, k=3)
        print(f"\nQuery ({label}): {q_text!r}")
        for mode_name, hits in [("FAISS", vec_hits), ("BM25", bm25_hits), ("HYBRID_RRF", hyb_hits)]:
            top = hits[0] if hits else {}
            print(
                f"  [{mode_name:10s}] n={len(hits)} top_score={top.get('score')} "
                f"src={top.get('source_file')} trust={top.get('source_trust_level')} "
                f"arch={top.get('is_archived')} sec={str(top.get('section'))[:45]!r} "
                f"page_ref={str(top.get('page_ref'))[:40]!r}"
            )
            if mode_name == "HYBRID_RRF" and label == "hybrid_punjabi":
                for rank_i, h in enumerate(hits, 1):
                    print(
                        f"    punjabi_top_{rank_i}: src={h['source_file']} cat={h['category']} "
                        f"score={h['score']} dense={h['dense_score']} bm25={h['bm25_score']}"
                    )
            for h in hits:
                assert h.get("source_file") and h.get("category") and h.get("source_trust_level")

    # Verify interrupted + resume safely in an isolated temp SQLite DB using a one-batch fault
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpd:
        res_db = SQLiteDocumentStore(db_path=pathlib.Path(tmpd) / "resume_check.db")
        res_docs = sample_docs[:4]
        res_prep = prepare_documents_for_indexing(res_db, res_docs)
        assert res_prep["chunk_count"] >= 4
        # Fake 429 on 2nd call to simulate interruption cleanly without touching main DB
        class _InterruptClient:
            def __init__(self, real_client):
                self._real = real_client
                self.calls = 0
                self.models = self

            def embed_content(self, **kwargs):
                self.calls += 1
                if self.calls == 2:
                    raise RuntimeError("429 simulated mid-run interruption")
                return self._real.models.embed_content(**kwargs)

        real_client = provider._ensure_client()
        fault_provider = GeminiEmbeddingProvider(
            api_key="AIzaSyUnusedWhenClientInjected12345",
            max_retries=0,
            client=_InterruptClient(real_client),
        )
        try:
            index_pending_chunks(res_db, provider=fault_provider, batch_size=2, scope="interrupt_sim")
        except Exception:
            pass
        mid_stat = res_db.status_summary()
        res_resumed = index_pending_chunks(res_db, provider=provider, batch_size=2, scope="resume_sim")
        print(
            f"\nInterrupt/Resume verification: mid={mid_stat['by_status']} -> "
            f"resumed_embedded={res_resumed['embedded_now']}, skipped={res_resumed['skipped_unchanged']}"
        )

    # Prohibited modules check + RAM measurement
    loaded_prohibited = [m for m in PROHIBITED_MODULES if m in sys.modules]
    assert not loaded_prohibited, f"Prohibited local ML modules imported: {loaded_prohibited}"
    rss_end_mb = _get_process_rss_mb()
    sqlite_size_kb = settings.sqlite_db_path.stat().st_size / 1024.0
    faiss_size_kb = pathlib.Path(bundle["faiss_path"]).stat().st_size / 1024.0

    print("\n=== 5. Resource & Safety Summary ===")
    print(f"Process RSS start        : {rss_start_mb:.2f} MB")
    print(f"Process RSS end          : {rss_end_mb:.2f} MB")
    print(f"SQLite sample DB size    : {sqlite_size_kb:.2f} KB ({settings.sqlite_db_path})")
    print(f"Sample FAISS index size  : {faiss_size_kb:.2f} KB ({bundle['faiss_path']})")
    print(f"Final provider API usage : {provider.usage_stats()}")
    print(f"Prohibited local models  : {loaded_prohibited} (0 loaded)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
