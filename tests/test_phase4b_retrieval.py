"""Phase 4B unit & integration tests for chunking, SQLite store, indexing/resume, and hybrid retrieval."""

from __future__ import annotations

import json
import pathlib
import sys
from typing import Any

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.chunking import (  # noqa: E402
    chunk_record,
    chunk_records,
    classify_source_trust_and_recency,
    split_text_with_overlap,
    validate_chunks,
)
from backend.embeddings import EmbeddingAPIError, GeminiEmbeddingProvider  # noqa: E402
from backend.hybrid_retriever import HybridRetriever, tokenize_multilingual  # noqa: E402
from backend.indexer import index_pending_chunks, prepare_documents_for_indexing  # noqa: E402
from backend.sqlite_store import SQLiteDocumentStore  # noqa: E402


def _make_fake_provider(dim: int = 768, *, fail_on_call: int | None = None):
    """Deterministic unit-vector embedding mock for offline/fast tests (no local ML)."""

    class _FakeEmb:
        def __init__(self, values):
            self.values = values

    class _FakeResp:
        def __init__(self, embs):
            self.embeddings = embs

    class _FakeModels:
        def __init__(self):
            self.calls = 0

        def embed_content(self, *, model, contents, config):
            self.calls += 1
            if fail_on_call is not None and self.calls == fail_on_call:
                raise RuntimeError("429 simulated transient failure")
            items = contents if isinstance(contents, list) else [contents]
            embs = []
            for text in items:
                vec = np.zeros(dim, dtype=np.float32)
                low = text.lower()
                # Map simple semantic topics into orthogonal axes for deterministic retrieval tests
                if any(k in low for k in ("fee", "tuition", "semester", "rupee")):
                    vec[0] += 1.0
                if any(k in low for k in ("rural", "quota", "admission", "jee")):
                    vec[1] += 1.0
                if any(k in low for k in ("syllabus", "microprocessor", "unit", "scheme")):
                    vec[2] += 1.0
                if any(k in low for k in ("hostel", "warden", "ਫੀਸ", "ਹੋਸਟਲ")):
                    vec[3] += 1.0
                if np.linalg.norm(vec) == 0.0:
                    vec[4] = 1.0
                vec = vec / np.linalg.norm(vec)
                embs.append(_FakeEmb(vec.tolist()))
            return _FakeResp(embs)

    class _FakeClient:
        def __init__(self):
            self.models = _FakeModels()

    fake_client = _FakeClient()
    provider = GeminiEmbeddingProvider(
        api_key="AIzaSyFakeTestKeyForUnitTestsOnly12345",
        dimension=dim,
        max_retries=0,
        client=fake_client,
    )
    return provider, fake_client


def test_source_trust_and_recency_classification():
    curated = classify_source_trust_and_recency(
        {"id": "1", "source_file": "admission_process.json", "last_updated": None}
    )
    assert curated["source_trust_level"] == "curated_official"
    assert curated["is_confirmed_policy"] is True
    assert curated["recency_status"] == "undated"

    fac = classify_source_trust_and_recency(
        {"id": "2", "source_file": "faculty.json", "last_updated": None}
    )
    assert fac["source_trust_level"] == "official_faculty"
    assert fac["source_reliability"] == "verified_official"
    assert fac["is_confirmed_policy"] is False

    dyn = classify_source_trust_and_recency(
        {"id": "3", "source_file": "learned_facts.json", "origin_source_ref": "https://gndec.ac.in", "last_updated": "2025"}
    )
    assert dyn["source_trust_level"] == "dynamic_web"
    assert dyn["is_confirmed_policy"] is False
    assert dyn["recency_status"] == "current"

    third = classify_source_trust_and_recency(
        {"id": "4", "source_file": "external.json", "origin_source_ref": "https://kollegeapply.com/x"}
    )
    assert third["source_trust_level"] == "third_party"
    assert third["is_confirmed_policy"] is False

    arch = classify_source_trust_and_recency(
        {
            "id": "5",
            "source_file": "syllabi.json",
            "last_updated": "2014",
            "metadata": {"scheme_year_hint": 2014, "is_archived_scheme": True},
        }
    )
    assert arch["source_trust_level"] == "official_document"
    assert arch["is_archived"] is True
    assert arch["recency_status"] == "archived"


def test_short_faq_kept_intact_and_long_doc_chunked_with_overlap():
    short_faq = {
        "id": "doc_short_1",
        "question": "What is the minimum attendance requirement at GNDEC?",
        "answer": "Students must maintain at least 75% attendance in each subject as per academic rules.",
        "source_file": "verified_facts.json",
        "category": "Attendance",
        "section": "Examination Rules",
        "page_ref": "Examination Rules",
        "doc_url": None,
        "last_updated": None,
    }
    short_chunks = chunk_record(short_faq, target_size=1000, overlap=150)
    assert len(short_chunks) == 1
    assert short_chunks[0]["chunk_id"] == "doc_short_1_c0000"
    assert short_chunks[0]["source_trust_level"] == "curated_official"

    # Build a multi-paragraph prose text (~2,500 chars) to verify overlap and sentence preservation
    para = (
        "GNDEC offers undergraduate B.Tech degrees with strong laboratory training and industrial projects. "
        "Students complete core engineering courses in the first two years before choosing specialization electives. "
    )
    long_text = "\n\n".join(f"Section {i}:\n" + (para * 2).strip() for i in range(1, 7))
    parts = split_text_with_overlap(long_text, target_size=1000, overlap=150)
    assert len(parts) >= 3
    # Last sentence/tail of part 0 appears cleanly at start of part 1
    tail_snippet = parts[0][-70:].strip()
    assert tail_snippet in parts[1]


def test_long_real_cleaned_syllabus_chunking_and_validation():
    syl_path = ROOT / "data" / "cleaned" / "syllabi_clean.json"
    syllabi = json.loads(syl_path.read_text(encoding="utf-8"))
    # Pick a mid-to-long cleaned syllabus (e.g. > 20,000 chars)
    long_rec = next(r for r in syllabi if len(r["answer"]) >= 20000 and not r["metadata"]["is_archived_scheme"])
    chunks = chunk_record(long_rec, target_size=1000, overlap=150)
    assert len(chunks) >= 15
    assert all(ch["char_count"] <= 1400 for ch in chunks)
    assert all(ch["parent_doc_id"] == long_rec["id"] for ch in chunks)
    assert all(ch["source_file"] == "syllabi.json" for ch in chunks)
    assert all(ch["category"] == "Syllabi and Study Schemes" for ch in chunks)
    assert all(ch["is_archived"] is False for ch in chunks)
    val = validate_chunks(chunks)
    assert val["ok"] is True, val["errors"]


def test_validate_chunks_blocks_student_pii_and_duplicates():
    bad_pii_chunk = {
        "chunk_id": "bad_1",
        "parent_doc_id": "p_1",
        "original_record_id": "p_1",
        "source_file": "gndec_data.json",
        "category": "Notices and Circulars",
        "source_trust_level": "official_document",
        "recency_status": "current",
        "content_hash": "abc",
        "text": "Student list: 2304101 Student A, 2304102 Student B, 2304103 Student C.",
    }
    res = validate_chunks([bad_pii_chunk])
    assert res["ok"] is False
    assert res["pii_flags"] == 1


def test_sqlite_store_crud_duplicate_skip_and_interrupt_resume(tmp_path: pathlib.Path):
    db_path = tmp_path / "test_assistant.db"
    store = SQLiteDocumentStore(db_path=db_path)

    docs = [
        {
            "id": f"doc_t_{i}",
            "question": f"What is GNDEC rule {i}?",
            "answer": ("Hostel rule detail sentence for testing. " * 25) + f"Item {i}.",
            "source_file": "verified_facts.json",
            "category": "Hostel",
            "section": "Hostel Rules",
            "page_ref": "Hostel Rules",
            "doc_url": None,
            "last_updated": "2025",
        }
        for i in range(6)
    ]
    prep = prepare_documents_for_indexing(store, docs, target_size=1000, overlap=150)
    assert prep["chunk_count"] >= 6

    # Read back single chunk
    first_cid = prep["chunk_ids"][0]
    fetched = store.get_chunk(first_cid)
    assert fetched is not None
    assert fetched["index_status"] == "pending"
    assert fetched["source_file"] == "verified_facts.json"

    # Simulate failure on Gemini batch #2 after batch #1 (size=3) succeeds
    provider_fail, client_fail = _make_fake_provider(768, fail_on_call=2)
    with pytest.raises(EmbeddingAPIError):
        index_pending_chunks(
            store,
            provider=provider_fail,
            scope="test_interrupt",
            batch_size=3,
            inter_batch_delay_sec=0.0,
        )

    summary_mid = store.status_summary()
    assert summary_mid["by_status"]["indexed"] == 3
    assert summary_mid["by_status"]["error"] == 3

    # Resume with healthy provider: must embed ONLY remaining 3 chunks (1 API call), NOT all 6
    provider_ok, client_ok = _make_fake_provider(768)
    resume_res = index_pending_chunks(
        store,
        provider=provider_ok,
        scope="test_resume",
        batch_size=3,
        inter_batch_delay_sec=0.0,
    )
    assert resume_res["embedded_now"] == 3
    assert resume_res["skipped_unchanged"] == 3
    assert client_ok.models.calls == 1

    # Re-upserting identical unchanged documents preserves indexed status & skips all Gemini calls
    prep_again = prepare_documents_for_indexing(store, docs, target_size=1000, overlap=150)
    assert prep_again["chunk_upsert"]["unchanged_indexed"] == 6
    provider_noop, client_noop = _make_fake_provider(768)
    noop_res = index_pending_chunks(store, provider=provider_noop, scope="test_noop", batch_size=3)
    assert noop_res["embedded_now"] == 0
    assert client_noop.models.calls == 0

    # Updating one document resets only that document's chunk to pending
    updated_docs = [dict(d) for d in docs]
    updated_docs[0]["answer"] = "Updated hostel rules 2026: Hostel gate timing and mess policy."
    prep_upd = prepare_documents_for_indexing(store, updated_docs, target_size=1000, overlap=150)
    assert prep_upd["chunk_upsert"]["updated"] == 1
    assert prep_upd["chunk_upsert"]["unchanged_indexed"] == 5


def test_dimension_validation_rejects_wrong_dimension():
    provider, _ = _make_fake_provider(512)
    with pytest.raises(ValueError):
        HybridRetriever(
            chunks=[
                {
                    "chunk_id": "c1",
                    "parent_doc_id": "d1",
                    "original_record_id": "d1",
                    "text": "sample",
                    "source_file": "verified_facts.json",
                    "category": "Fees",
                    "source_trust_level": "curated_official",
                    "trust_weight": 1.0,
                    "is_confirmed_policy": True,
                    "is_archived": False,
                    "recency_status": "current",
                }
            ],
            vectors=np.ones((1, 512), dtype=np.float32),
            dimension=768,
            embedding_provider=provider,
        )


def test_hybrid_retrieval_faiss_bm25_rrf_trust_recency_and_punjabi(tmp_path: pathlib.Path):
    db_path = tmp_path / "hybrid.db"
    store = SQLiteDocumentStore(db_path=db_path)

    docs = [
        {
            "id": "doc_fee_curated",
            "question": "What is B.Tech tuition fee at GNDEC?",
            "answer": "Official B.Tech tuition fee per semester is Rs. 39,400 as per GNDEC Fee Structure.",
            "source_file": "fee_structures.json",
            "category": "Fees",
            "section": "B.Tech Fee Table",
            "page_ref": "fee.pdf p.1",
            "doc_url": "https://gndec.ac.in/fee.pdf",
            "last_updated": "2026",
        },
        {
            "id": "doc_fee_web",
            "question": "B.Tech tuition fee rough blog snippet",
            "answer": "Tuition fee around college campus may vary across semester web results.",
            "source_file": "learned_facts.json",
            "origin_source_ref": "https://gndec.ac.in",
            "category": "Fees",
            "section": "Web Cache",
            "page_ref": "https://gndec.ac.in/web",
            "doc_url": "https://gndec.ac.in/web",
            "last_updated": "2025",
        },
        {
            "id": "doc_syl_arch",
            "question": "What is the syllabus for Batch 2014 Microprocessor?",
            "answer": "Archived 2014 Scheme Microprocessor CS-14201 unit 1 architecture 8085 and 8086.",
            "source_file": "syllabi.json",
            "category": "Syllabi and Study Schemes",
            "section": "B.Tech CSE 2014 Scheme",
            "page_ref": "https://cse.gndec.ac.in/2014.pdf",
            "doc_url": "https://cse.gndec.ac.in/2014.pdf",
            "last_updated": "2014",
            "metadata": {"scheme_year_hint": 2014, "is_archived_scheme": True},
        },
        {
            "id": "doc_syl_curr",
            "question": "What is the syllabus for Batch 2024 Microprocessor?",
            "answer": "Current 2024 Scheme Microprocessor PCC-CS-204 unit 1 architecture RISC-V and ARM.",
            "source_file": "syllabi.json",
            "category": "Syllabi and Study Schemes",
            "section": "B.Tech CSE 2024 Scheme",
            "page_ref": "https://cse.gndec.ac.in/2024.pdf",
            "doc_url": "https://cse.gndec.ac.in/2024.pdf",
            "last_updated": "2024",
            "metadata": {"scheme_year_hint": 2024, "is_archived_scheme": False},
        },
        {
            "id": "doc_punjabi_hostel",
            "question": "ਕਾਲਜ ਹੋਸਟਲ ਅਤੇ ਫੀਸ ਬਾਰੇ ਜਾਣਕਾਰੀ ਕੀ ਹੈ?",
            "answer": "GNDEC ਲੁਧਿਆਣਾ ਵਿੱਚ ਮੁੰਡਿਆਂ ਅਤੇ ਕੁੜੀਆਂ ਲਈ ਵੱਖਰੇ ਹੋਸਟਲ ਅਤੇ ਹੋਸਟਲ ਫੀਸ ਨਿਯਮ ਹਨ।",
            "source_file": "verified_facts.json",
            "category": "Hostel",
            "section": "Hostel Overview",
            "page_ref": "Hostel Rules",
            "doc_url": None,
            "last_updated": None,
        },
    ]

    prepare_documents_for_indexing(store, docs)
    provider, _ = _make_fake_provider(768)
    index_pending_chunks(store, provider=provider, scope="hybrid_test", batch_size=8, inter_batch_delay_sec=0.0)

    retriever = HybridRetriever.from_sqlite_store(
        store, embedding_model=provider.model, embedding_dim=768, embedding_provider=provider
    )
    bundle = retriever.save_index_bundle(tmp_path / "sample_idx", prefix="test_sample")
    reloaded = HybridRetriever.load_index_bundle(
        tmp_path / "sample_idx", store, prefix="test_sample", embedding_provider=provider
    )
    assert reloaded.chunk_count == 5
    assert pathlib.Path(bundle["faiss_path"]).exists()

    # 1. Vector search (excludes non-positive zero similarity vectors)
    vec_hits = reloaded.vector_search("B.Tech tuition fee", k=3)
    assert len(vec_hits) == 2
    assert vec_hits[0]["retrieval_mode"] == "faiss_dense"
    assert vec_hits[0]["source_file"] in {"fee_structures.json", "learned_facts.json"}

    # 2. BM25 Gurmukhi Punjabi keyword tokenization & search
    assert "ਹੋਸਟਲ" in tokenize_multilingual("ਕਾਲਜ ਹੋਸਟਲ ਫੀਸ")
    bm25_hits = reloaded.bm25_search("ਹੋਸਟਲ ਫੀਸ", k=2)
    assert len(bm25_hits) >= 1
    assert bm25_hits[0]["parent_doc_id"] == "doc_punjabi_hostel"

    # 3. Hybrid RRF ranks curated official ahead of dynamic web on fee query
    hyb_fee = reloaded.hybrid_search("What is B.Tech tuition fee?", k=3)
    assert hyb_fee[0]["parent_doc_id"] == "doc_fee_curated"
    assert hyb_fee[0]["source_trust_level"] == "curated_official"
    assert hyb_fee[0]["is_confirmed_policy"] is True
    assert hyb_fee[0]["page_ref"] == "fee.pdf p.1"

    # Confirmed-only filter excludes dynamic_web records
    confirmed_only_hits = reloaded.hybrid_search("tuition fee", k=5, confirmed_only=True)
    assert all(h["is_confirmed_policy"] is True for h in confirmed_only_hits)
    assert "doc_fee_web" not in [h["parent_doc_id"] for h in confirmed_only_hits]

    # 4. Current vs archived syllabus ranking
    curr_syl = reloaded.hybrid_search("Microprocessor unit 1 architecture syllabus", k=2)
    assert curr_syl[0]["parent_doc_id"] == "doc_syl_curr"
    hist_syl = reloaded.hybrid_search("Microprocessor 2014 old scheme syllabus", k=2)
    assert hist_syl[0]["parent_doc_id"] == "doc_syl_arch"
