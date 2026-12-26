"""Task 3F-3D-2 focused tests for official ECE department & programme knowledge integration."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import faiss

DB_PATH = Path("data/gndec_assistant.db")
FAISS_PATH = Path("data/sample_index/phase4b_sample.faiss")
MANIFEST_PATH = Path("data/sample_index/phase4b_sample_manifest.json")
COURSES_PATH = Path("data/courses_offered.json")


def _ro_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{DB_PATH.resolve().as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def test_ece_overview_provenance_and_cautious_phd_wording() -> None:
    conn = _ro_conn()
    try:
        row = conn.execute(
            "SELECT * FROM chunks WHERE chunk_id = ?",
            ("ece_department_overview_c0000",),
        ).fetchone()
    finally:
        conn.close()
    assert row is not None
    assert row["doc_url"] == "https://ece.gndec.ac.in/"
    assert row["last_updated"] is None  # no invented publication date
    txt = row["text"]
    assert "1981" in txt
    assert "Antenna Design" in txt and "VLSI" in txt and "Optical Communication" in txt
    assert "does not establish a formally listed ECE Ph.D. programme" in txt


def test_ece_programmes_explicit_list_and_attributed_intake() -> None:
    conn = _ro_conn()
    try:
        row = conn.execute(
            "SELECT * FROM chunks WHERE chunk_id = ?",
            ("ece_programmes_offered_c0000",),
        ).fetchone()
    finally:
        conn.close()
    assert row is not None
    assert row["doc_url"] == "https://ece.gndec.ac.in/?q=node%2F9"
    assert row["last_updated"] is None  # no invented publication date
    txt = row["text"]
    assert "B.Tech. Electronics and Communication Engineering" in txt
    assert "PG Diploma in VLSI Design" in txt
    assert "M.Tech. Electronics and Communication Engineering — Regular" in txt
    assert "https://gndec.ac.in/?q=courses" in txt
    assert "Institute-level intake figures" in txt
    assert "intake 90" in txt
    assert "intake 12" in txt
    assert "should not be treated as guaranteed current admission availability" in txt


def test_ece_records_have_1024_dim_embeddings_and_no_duplicates() -> None:
    conn = _ro_conn()
    try:
        for cid in ("ece_department_overview_c0000", "ece_programmes_offered_c0000"):
            cnt = conn.execute("SELECT COUNT(*) FROM chunks WHERE chunk_id = ?", (cid,)).fetchone()[0]
            assert cnt == 1
            emb = conn.execute(
                "SELECT embedding_model, embedding_dim, length(vector_blob) FROM chunk_embeddings WHERE chunk_id = ?",
                (cid,),
            ).fetchone()
            assert emb is not None
            assert emb[0] == "@cf/qwen/qwen3-embedding-0.6b"
            assert emb[1] == 1024
            assert emb[2] == 4096
    finally:
        conn.close()


def test_courses_offered_json_contains_both_ece_records_without_duplicates() -> None:
    data = json.loads(COURSES_PATH.read_text(encoding="utf-8"))
    qs = [r.get("question", "") for r in data]
    assert len(qs) == len(set(qs))
    assert any("ECE Department Overview" == r.get("section") for r in data)
    assert any("ECE Programmes" == r.get("section") for r in data)


def test_faiss_manifest_and_sqlite_embedding_counts_match() -> None:
    conn = _ro_conn()
    try:
        emb_count = conn.execute("SELECT COUNT(*) FROM chunk_embeddings").fetchone()[0]
    finally:
        conn.close()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    idx = faiss.read_index(str(FAISS_PATH))
    assert manifest["dimension"] == 1024
    assert idx.d == 1024
    assert idx.ntotal == emb_count == manifest["chunk_count"] == len(manifest["chunk_ids"])
    assert "ece_department_overview_c0000" in manifest["chunk_ids"]
    assert "ece_programmes_offered_c0000" in manifest["chunk_ids"]
