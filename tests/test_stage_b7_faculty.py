"""Stage B7 Acceptance Tests: Complete Deduplicated GNDEC Faculty Directory across all departments."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from backend.hybrid_retriever import HybridRetriever
from backend.sqlite_store import SQLiteDocumentStore, verify_sqlite_database

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DB = ROOT / "data" / "gndec_assistant.db"
SAMPLE_INDEX_DIR = ROOT / "data" / "sample_index"
FULL_DB = ROOT / "data" / "gndec_full_6b3.db"


def test_stage_b7_db_and_faiss_consistency() -> None:
    v = verify_sqlite_database(SAMPLE_DB)
    assert v["ok"], v
    c = v["table_counts"]
    assert c["documents"] == 360
    assert c["chunks"] == c["chunk_embeddings"] == 510
    assert c["chat_sessions"] >= 10
    assert c["chat_history"] >= 286

    store = SQLiteDocumentStore(SAMPLE_DB)
    ret = HybridRetriever.load_index_bundle(SAMPLE_INDEX_DIR, store, prefix="phase4b_sample", expected_dimension=1024)
    manifest = json.loads((SAMPLE_INDEX_DIR / "phase4b_sample_manifest.json").read_text(encoding="utf-8"))

    assert ret.dimension == 1024
    assert ret.faiss_index.d == 1024
    assert ret.faiss_index.ntotal == c["chunks"] == c["chunk_embeddings"] == 510
    assert ret.chunk_count == ret._bm25.corpus_size == manifest["chunk_count"] == 510

    if FULL_DB.exists():
        vf = verify_sqlite_database(FULL_DB)
        assert vf["ok"]
        assert vf["table_counts"]["documents"] == 523
        assert vf["table_counts"]["chunks"] == 637


def test_stage_b7_all_departments_present() -> None:
    conn = sqlite3.connect(f"file:{SAMPLE_DB}?mode=ro", uri=True)
    sections = {r[0] for r in conn.execute("SELECT DISTINCT section FROM documents").fetchall()}
    conn.close()
    for dept in (
        "Applied Science",
        "Business Administration",
        "Civil Engineering",
        "Computer Applications",
        "Computer Center",
        "Computer Science & Engg.",
        "Electrical Engineering",
        "Electronics & Communication Engineering",
        "Information Technology",
        "Mechanical Engineering",
        "Production Engineering",
        "School of Architecture",
        "Sports",
        "Workshops",
    ):
        assert dept in sections, f"Missing department section: {dept}"


def test_stage_b7_2_reconciled_profiles_and_historical_labels() -> None:
    conn = sqlite3.connect(f"file:{SAMPLE_DB}?mode=ro", uri=True)
    rows = conn.execute("SELECT doc_id, section, doc_url FROM documents").fetchall()
    texts = "\n".join(r[0] for r in conn.execute("SELECT text FROM chunks").fetchall())
    conn.close()

    urls = {r[2]: r[1] for r in rows if r[2]}
    assert urls.get("https://gndec.ac.in/faculty/?id=505") == "Computer Science & Engg."
    assert urls.get("https://gndec.ac.in/faculty/?id=507") == "Computer Science & Engg."
    assert urls.get("https://gndec.ac.in/faculty/?id=512") == "Computer Science & Engg."
    assert urls.get("https://gndec.ac.in/faculty/?id=116") == "Electronics & Communication Engineering"
    assert urls.get("https://gndec.ac.in/faculty/?id=506") == "School of Architecture"
    assert "Jasjit Kaur" in texts and "Er. Kajal Chugh" in texts and "Ar. Dharini Middha" in texts
    assert "it_harminder10383@gndec.ac.in" in texts and "harminderkaur@gndec.ac.in" in texts
    assert "HISTORICAL / UNVERIFIED" in texts
