"""Stage B2 Acceptance Tests: Principal, 13 HODs, 39 Applied Sciences, Conflicts & Multilingual."""
from __future__ import annotations

import sqlite3
from pathlib import Path

from backend.config import load_settings
from backend.hybrid_retriever import HybridRetriever
from backend.sqlite_store import SQLiteDocumentStore, verify_sqlite_database

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DB = ROOT / "data" / "gndec_assistant.db"
SAMPLE_INDEX_DIR = ROOT / "data" / "sample_index"
FULL_DB = ROOT / "data" / "gndec_full_6b3.db"


def test_stage_b2_db_and_faiss_consistency() -> None:
    v = verify_sqlite_database(SAMPLE_DB)
    assert v["ok"], v
    counts = v["table_counts"]
    assert counts["documents"] >= 109
    assert counts["chunks"] == counts["chunk_embeddings"] >= 164
    assert counts["chat_sessions"] >= 10
    assert counts["chat_history"] >= 270

    conn = sqlite3.connect(f"file:{SAMPLE_DB}?mode=ro", uri=True)
    try:
        doc_ids = [r[0] for r in conn.execute("SELECT doc_id FROM documents").fetchall()]
        assert len(doc_ids) == len(set(doc_ids)), "Duplicate doc_ids found"
        dims = {r[0] for r in conn.execute("SELECT DISTINCT embedding_dim FROM chunks").fetchall()}
        assert dims == {1024}, f"Unexpected embedding dims: {dims}"
    finally:
        conn.close()

    store = SQLiteDocumentStore(SAMPLE_DB)
    ret = HybridRetriever.load_index_bundle(SAMPLE_INDEX_DIR, store, prefix="phase4b_sample", expected_dimension=1024)
    assert ret.faiss_index.ntotal == counts["chunks"] == counts["chunk_embeddings"]

    if FULL_DB.exists():
        vf = verify_sqlite_database(FULL_DB)
        assert vf["ok"]
        assert vf["table_counts"]["documents"] == 523
        assert vf["table_counts"]["chunks"] == 637


def test_stage_b2_master_records_and_conflicts_present() -> None:
    conn = sqlite3.connect(f"file:{SAMPLE_DB}?mode=ro", uri=True)
    try:
        texts = "\n".join(r[0] for r in conn.execute("SELECT text FROM chunks").fetchall())
    finally:
        conn.close()

    # Confirmed Principal & HODs
    assert "Dr. Sehijpal Singh" in texts
    assert "Dr. Munish Rattan" in texts
    assert "Dr. Kiran Jyoti" in texts
    assert "Dr. Amanjot Kaur Gill" in texts
    assert "Dr. Harpreet Kaur Grewal" in texts

    # Unresolved conflicts & incomplete evidence preserved
    assert "CONFLICT_UNRESOLVED" in texts
    assert "Dr. Harvinder Singh" in texts and "Dr. Jagbir Singh" in texts
    assert "Dr. Satjot Singh Dhillon" in texts and "Dr. Jasmaninder Singh Grewal" in texts
    assert "Dr. Puran Singh" in texts
    assert "Dr. Paramjit Singh" in texts
    assert "Dr. Sandeep Kaur Gill" in texts and "INCOMPLETE_EVIDENCE" in texts
    assert "APPSC_PATHANIA_SUBJECT_TYPO" in texts
    assert "HISTORICAL" in texts
    assert "PROBABLE_CURRENT" in texts


def test_stage_b2_multilingual_bm25_retrieval() -> None:
    store = SQLiteDocumentStore(SAMPLE_DB)
    ret = HybridRetriever.load_index_bundle(SAMPLE_INDEX_DIR, store, prefix="phase4b_sample", expected_dimension=1024)

    queries = [
        ("Who is the current Principal of GNDEC?", "Sehijpal"),
        ("Who is the HOD of ECE?", "Munish Rattan"),
        ("Who teaches Physics in Applied Sciences?", "Physics"),
        ("GNDEC de Principal kaun han?", "Sehijpal"),
    ]
    for q, expected in queries:
        hits = ret.bm25_search(q)[:5]
        assert hits, f"No BM25 hits for: {q}"
        combined = " ".join(h["text"] for h in hits)
        assert expected.lower() in combined.lower(), f"Expected '{expected}' for query '{q}'"
