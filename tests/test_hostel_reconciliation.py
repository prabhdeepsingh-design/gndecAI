"""Task 3F-3E-3B regression tests for GNDEC hostel count reconciliation."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import faiss

DB_PATH = Path("data/gndec_assistant.db")
FAISS_PATH = Path("data/sample_index/phase4b_sample.faiss")
MANIFEST_PATH = Path("data/sample_index/phase4b_sample_manifest.json")
VF_PATH = Path("data/verified_facts.json")
CK_PATH = Path("data/cleaned/college_knowledge.json")


def _ro_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{DB_PATH.resolve().as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def test_doc_13b2a7399b67_states_four_hostels_and_towers() -> None:
    conn = _ro_conn()
    try:
        row = conn.execute("SELECT * FROM chunks WHERE chunk_id = ?", ("doc_13b2a7399b67_c0000",)).fetchone()
    finally:
        conn.close()
    assert row is not None
    assert row["doc_url"] == "https://gndec.ac.in/hostel_rules.html"
    assert row["is_archived"] == 0
    txt = row["text"]
    assert "four hostels" in txt
    assert "Hostel No. 1 (Boys)" in txt
    assert "Hostel No. 2 (Boys)" in txt
    assert "Hostel No. 4 (Girls)" in txt
    assert "Hostel No. 5 (Boys)" in txt
    assert "Tower 1 and Tower 2" in txt
    assert "5 hostels" not in txt.lower()


def test_kb2a_hostels_overview_states_four_hostels_and_tower_clarification() -> None:
    conn = _ro_conn()
    try:
        row = conn.execute("SELECT * FROM chunks WHERE chunk_id = ?", ("kb2a_hostels_overview_amenities_c0000",)).fetchone()
    finally:
        conn.close()
    assert row is not None
    assert row["is_archived"] == 0
    txt = row["text"]
    assert "4 on-campus hostels" in txt
    assert "not separate hostels" in txt
    assert "5 on-campus hostels" not in txt.lower()
    acad = json.loads(row["academic_metadata_json"])
    assert acad.get("origin_source_ref") == "https://gndec.ac.in/hostel_rules.html"


def test_conflicting_five_boys_hostels_record_archived_with_provenance() -> None:
    conn = _ro_conn()
    try:
        row = conn.execute("SELECT * FROM chunks WHERE chunk_id = ?", ("doc_d02aa4d235af_c0000",)).fetchone()
        doc = conn.execute("SELECT * FROM documents WHERE doc_id = ?", ("doc_d02aa4d235af",)).fetchone()
    finally:
        conn.close()
    assert row is not None and doc is not None
    assert row["is_archived"] == 1 and doc["is_archived"] == 1
    assert row["is_confirmed_policy"] == 0 and doc["is_confirmed_policy"] == 0
    assert row["recency_status"] == "archived" and doc["recency_status"] == "archived"
    assert row["trust_weight"] == 0.65 and doc["trust_weight"] == 0.65
    # Original URL preserved as historical provenance
    assert row["doc_url"] == "https://gndec.ac.in/?q=node/10"
    assert "5 boys hostels" in row["text"].lower()
    acad = json.loads(row["academic_metadata_json"])
    assert "archival_reason" in acad
    assert acad.get("superseded_by") == "https://gndec.ac.in/hostel_rules.html"


def test_no_active_current_hostel_chunk_claims_five_hostels() -> None:
    conn = _ro_conn()
    try:
        hits = conn.execute(
            """
            SELECT chunk_id FROM chunks
            WHERE is_archived = 0
              AND (LOWER(text) LIKE '%5 hostels%'
                   OR LOWER(text) LIKE '%5 on-campus hostels%'
                   OR LOWER(text) LIKE '%5 boys hostels%')
            """
        ).fetchall()
    finally:
        conn.close()
    assert hits == []


def test_json_sources_match_four_hostel_correction_without_duplicates() -> None:
    vf = json.loads(VF_PATH.read_text(encoding="utf-8"))
    ck = json.loads(CK_PATH.read_text(encoding="utf-8"))
    assert "four hostels" in vf[47]["answer"]
    assert "Tower 1 and Tower 2" in vf[47]["answer"]
    assert "four hostels" in ck[73]["answer"]
    assert "Tower 1 and Tower 2" in ck[73]["answer"]
    assert sum(1 for r in vf if r.get("question") == "How many hostels does GNDEC have?") == 1
    assert sum(1 for r in ck if r.get("id") == "doc_13b2a7399b67") == 1


def test_sqlite_faiss_manifest_alignment_preserved() -> None:
    conn = _ro_conn()
    try:
        emb_cnt = conn.execute("SELECT COUNT(*) FROM chunk_embeddings").fetchone()[0]
    finally:
        conn.close()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    idx = faiss.read_index(str(FAISS_PATH))
    assert idx.d == 1024 and manifest["dimension"] == 1024
    assert idx.ntotal == emb_cnt == manifest["chunk_count"] == len(manifest["chunk_ids"])
