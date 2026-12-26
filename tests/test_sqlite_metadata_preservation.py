"""Regression tests for non-destructive SQLite metadata preservation.

All tests run strictly against temporary databases inside `tmp_path` and never
touch the active database or FAISS indexes.
"""

from __future__ import annotations

import hashlib
import json
from datetime import date

import numpy as np

from backend.sqlite_store import SQLiteDocumentStore


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _seed_doc_and_chunk(
    store: SQLiteDocumentStore,
    *,
    doc_id: str,
    source_file: str,
    category: str,
    section: str | None,
    doc_url: str | None,
    page_ref: str | None,
    last_updated: str | None,
    text: str,
    academic_metadata: dict,
    question: str = "",
    answer: str = "",
    origin_source_ref: str | None = None,
    source_trust_level: str | None = None,
    source_classification: str | None = None,
    source_reliability: str | None = None,
    trust_weight: float | None = None,
    is_confirmed_policy: bool | None = None,
    is_archived: bool | None = None,
    reference_date: date = date(2026, 12, 1),
    embed: bool = True,
) -> tuple[str, np.ndarray | None]:
    rec = {
        "id": doc_id,
        "original_record_id": doc_id,
        "source_file": source_file,
        "category": category,
        "section": section,
        "page_ref": page_ref,
        "doc_url": doc_url,
        "last_updated": last_updated,
        "question": question,
        "answer": answer or text,
    }
    if origin_source_ref is not None:
        rec["origin_source_ref"] = origin_source_ref
    store.upsert_documents([rec], reference_date=reference_date)

    doc = store.get_document(doc_id)
    assert doc is not None

    chunk_id = f"{doc_id}_c0000"
    c_hash = _sha(text)
    chunk = {
        "chunk_id": chunk_id,
        "parent_doc_id": doc_id,
        "original_record_id": doc_id,
        "chunk_index": 0,
        "total_chunks": 1,
        "text": text,
        "char_count": len(text),
        "content_hash": c_hash,
        "source_file": source_file,
        "category": category,
        "section": section,
        "page_ref": page_ref,
        "doc_url": doc_url,
        "last_updated": last_updated,
        "source_trust_level": source_trust_level or doc["source_trust_level"],
        "source_classification": source_classification or doc["source_classification"],
        "source_reliability": source_reliability or doc["source_reliability"],
        "trust_weight": trust_weight if trust_weight is not None else doc["trust_weight"],
        "is_confirmed_policy": is_confirmed_policy if is_confirmed_policy is not None else bool(doc["is_confirmed_policy"]),
        "is_archived": is_archived if is_archived is not None else bool(doc["is_archived"]),
        "is_future": bool(doc["is_future"]),
        "recency_status": doc["recency_status"],
        "academic_metadata": academic_metadata,
    }
    store.upsert_chunks([chunk])

    if any(
        v is not None
        for v in (
            source_trust_level,
            source_classification,
            source_reliability,
            trust_weight,
            is_confirmed_policy,
            is_archived,
        )
    ):
        with store._transaction() as conn:
            conn.execute(
                """
                UPDATE documents
                SET source_trust_level = ?,
                    source_classification = ?,
                    source_reliability = ?,
                    trust_weight = ?,
                    is_confirmed_policy = ?,
                    is_archived = ?
                WHERE doc_id = ?
                """,
                (
                    chunk["source_trust_level"],
                    chunk["source_classification"],
                    chunk["source_reliability"],
                    float(chunk["trust_weight"]),
                    int(bool(chunk["is_confirmed_policy"])),
                    int(bool(chunk["is_archived"])),
                    doc_id,
                ),
            )

    vec = None
    if embed:
        vec = np.linspace(0.1, 0.4, 4, dtype=np.float32)
        store.save_chunk_embeddings([(chunk_id, c_hash, vec)], embedding_model="test-model", embedding_dim=4)
    return chunk_id, vec


def test_existing_metadata_and_vectors_survive_refresh(tmp_path):
    store = SQLiteDocumentStore(db_path=tmp_path / "meta.db")
    cid, vec = _seed_doc_and_chunk(
        store,
        doc_id="doc_helpline",
        source_file="verified_facts.json",
        category="Admissions",
        section="Admissions",
        doc_url="https://gndec.ac.in/admissions",
        page_ref="gndec.ac.in",
        last_updated="2026-06-01",
        question="How to contact GNDEC admission helpline?",
        text="How to contact GNDEC admission helpline?\n\nCall 0161-5064501 for B.Tech queries.",
        academic_metadata={
            "programs": ["B.Tech"],
            "departments": ["CSE"],
            "record_title": "How to contact GNDEC admission helpline?",
            "origin_source_ref": "https://gndec.ac.in/admissions",
            "custom_provenance": "manual_audit_2026",
        },
    )

    stats = store.refresh_metadata(reference_date=date(2026, 12, 1))
    assert stats == {"documents_updated": 1, "chunks_updated": 1}

    doc = store.get_document("doc_helpline")
    ch = store.get_chunk(cid)
    assert doc is not None and ch is not None
    # Helpline question guardrail must remain non-policy after refresh
    assert bool(doc["is_confirmed_policy"]) is False
    assert ch["is_confirmed_policy"] is False
    assert ch["doc_url"] == "https://gndec.ac.in/admissions"
    assert ch["page_ref"] == "gndec.ac.in"
    assert ch["last_updated"] == "2026-06-01"
    assert ch["index_status"] == "indexed"
    acad = ch["academic_metadata"]
    assert acad["record_title"] == "How to contact GNDEC admission helpline?"
    assert acad["origin_source_ref"] == "https://gndec.ac.in/admissions"
    assert acad["custom_provenance"] == "manual_audit_2026"
    assert "B.Tech" in acad["programs"]

    # Embeddings remain untouched
    rows = list(store.iter_indexed_chunks_with_vectors(embedding_model="test-model", embedding_dim=4))
    assert len(rows) == 1
    assert np.allclose(rows[0][1], vec)


def test_missing_incoming_values_do_not_erase_existing_values(tmp_path):
    store = SQLiteDocumentStore(db_path=tmp_path / "missing.db")
    cid, vec = _seed_doc_and_chunk(
        store,
        doc_id="doc_keep",
        source_file="admission_process.json",
        category="Admissions",
        section="B.Tech Rules",
        doc_url="https://admission.gndec.ac.in/rules",
        page_ref="admission.gndec.ac.in",
        last_updated="2026-05-10",
        question="B.Tech eligibility rules",
        text="B.Tech eligibility rules require 10+2 with PCM.",
        academic_metadata={
            "programs": ["B.Tech"],
            "departments": ["CSE"],
            "record_title": "B.Tech eligibility rules",
            "origin_source_ref": "https://admission.gndec.ac.in/rules",
            "fee_conflict": True,
            "conflict_note": "Legacy conflict preserved",
        },
    )

    # Upsert document with missing/blank metadata fields
    store.upsert_documents(
        [
            {
                "id": "doc_keep",
                "original_record_id": "",
                "source_file": "",
                "category": "   ",
                "section": None,
                "page_ref": "",
                "doc_url": None,
                "last_updated": " ",
                "question": "B.Tech eligibility rules",
                "answer": "B.Tech eligibility rules require 10+2 with PCM.",
            }
        ],
        reference_date=date(2026, 12, 1),
    )
    doc = store.get_document("doc_keep")
    assert doc is not None
    assert doc["original_record_id"] == "doc_keep"
    assert doc["source_file"] == "admission_process.json"
    assert doc["category"] == "Admissions"
    assert doc["section"] == "B.Tech Rules"
    assert doc["page_ref"] == "admission.gndec.ac.in"
    assert doc["doc_url"] == "https://admission.gndec.ac.in/rules"
    assert doc["last_updated"] == "2026-05-10"

    # Upsert chunk with same content hash and missing/empty metadata values
    text = "B.Tech eligibility rules require 10+2 with PCM."
    store.upsert_chunks(
        [
            {
                "chunk_id": cid,
                "parent_doc_id": "doc_keep",
                "original_record_id": "doc_keep",
                "chunk_index": 0,
                "total_chunks": 1,
                "text": text,
                "char_count": len(text),
                "content_hash": _sha(text),
                "source_file": "",
                "category": "",
                "section": None,
                "page_ref": "",
                "doc_url": None,
                "last_updated": "",
                "source_trust_level": "curated_official",
                "source_classification": "official_admission_rule",
                "source_reliability": "verified_official",
                "trust_weight": 1.0,
                "is_confirmed_policy": True,
                "is_archived": False,
                "is_future": False,
                "recency_status": "current",
                "academic_metadata": {
                    "programs": [],
                    "record_title": "",
                    "origin_source_ref": None,
                },
            }
        ]
    )
    ch = store.get_chunk(cid)
    assert ch is not None
    assert ch["source_file"] == "admission_process.json"
    assert ch["category"] == "Admissions"
    assert ch["section"] == "B.Tech Rules"
    assert ch["page_ref"] == "admission.gndec.ac.in"
    assert ch["doc_url"] == "https://admission.gndec.ac.in/rules"
    assert ch["last_updated"] == "2026-05-10"
    assert ch["academic_metadata"]["programs"] == ["B.Tech"]
    assert ch["academic_metadata"]["record_title"] == "B.Tech eligibility rules"
    assert ch["academic_metadata"]["origin_source_ref"] == "https://admission.gndec.ac.in/rules"
    assert ch["academic_metadata"]["fee_conflict"] is True
    assert ch["academic_metadata"]["conflict_note"] == "Legacy conflict preserved"
    assert ch["is_confirmed_policy"] is False
    assert ch["trust_weight"] <= 0.65

    rows = list(store.iter_indexed_chunks_with_vectors(embedding_model="test-model", embedding_dim=4))
    assert len(rows) == 1
    assert np.allclose(rows[0][1], vec)


def test_valid_incoming_updates_are_applied_correctly(tmp_path):
    store = SQLiteDocumentStore(db_path=tmp_path / "update.db")
    cid, _ = _seed_doc_and_chunk(
        store,
        doc_id="doc_upd",
        source_file="notices.json",
        category="Notices",
        section="General",
        doc_url="https://gndec.ac.in/old-notice.pdf",
        page_ref="old-notice.pdf",
        last_updated="2025-01-15",
        question="Old notice title",
        text="Updated notice for B.Tech students.",
        academic_metadata={"programs": ["B.Tech"], "record_title": "Old notice title"},
    )

    store.upsert_documents(
        [
            {
                "id": "doc_upd",
                "source_file": "notices.json",
                "category": "Notices",
                "section": "Examinations",
                "doc_url": "https://gndec.ac.in/new-notice.pdf",
                "page_ref": "new-notice.pdf",
                "last_updated": "2026-11-20",
                "question": "New notice title",
                "answer": "Updated notice for B.Tech students.",
            }
        ],
        reference_date=date(2026, 12, 1),
    )
    doc = store.get_document("doc_upd")
    assert doc is not None
    assert doc["section"] == "Examinations"
    assert doc["doc_url"] == "https://gndec.ac.in/new-notice.pdf"
    assert doc["page_ref"] == "new-notice.pdf"
    assert doc["last_updated"] == "2026-11-20"

    # Explicit third-party URL update during refresh_metadata must still reclassify
    store.upsert_documents(
        [
            {
                "id": "doc_upd",
                "source_file": "unknown_source.json",
                "doc_url": "https://kollegeapply.com/gndec-summary",
            }
        ],
        reference_date=date(2026, 12, 1),
    )
    store.refresh_metadata(reference_date=date(2026, 12, 1))
    doc_after = store.get_document("doc_upd")
    assert doc_after is not None
    assert doc_after["source_classification"] == "third_party"
    assert doc_after["is_confirmed_policy"] == 0

    # Valid incoming academic metadata update on chunk applies cleanly
    text = "Updated notice for B.Tech students."
    store.upsert_chunks(
        [
            {
                "chunk_id": cid,
                "parent_doc_id": "doc_upd",
                "original_record_id": "doc_upd",
                "chunk_index": 0,
                "total_chunks": 1,
                "text": text,
                "char_count": len(text),
                "content_hash": _sha(text),
                "source_file": "notices.json",
                "category": "Notices",
                "section": "Examinations",
                "doc_url": "https://gndec.ac.in/new-notice.pdf",
                "source_trust_level": "official_document",
                "source_classification": "official_notice",
                "source_reliability": "verified_official",
                "trust_weight": 0.92,
                "is_confirmed_policy": True,
                "is_archived": False,
                "is_future": False,
                "recency_status": "current",
                "academic_metadata": {
                    "programs": ["M.Tech"],
                    "record_title": "New notice title",
                },
            }
        ]
    )
    ch = store.get_chunk(cid)
    assert ch is not None
    assert ch["academic_metadata"]["record_title"] == "New notice title"
    assert ch["academic_metadata"]["programs"] == ["M.Tech"]


def test_source_attribution_and_unmapped_source_preserved(tmp_path):
    store = SQLiteDocumentStore(db_path=tmp_path / "src.db")
    cid, _ = _seed_doc_and_chunk(
        store,
        doc_id="doc_unmapped",
        source_file="faculty_teaching_subjects.json",
        category="Faculty",
        section="CSE",
        doc_url=None,
        page_ref="cse_subjects",
        last_updated="2026-08-01",
        question="Dr. Example teaching subjects",
        text="Dr. Example teaches Operating Systems in B.Tech CSE.",
        academic_metadata={
            "record_title": "Dr. Example teaching subjects",
            "origin_source_ref": "faculty_teaching_subjects.json",
            "programs": ["B.Tech"],
            "departments": ["CSE"],
        },
        source_trust_level="official_faculty",
        source_classification="official_faculty_profile",
        source_reliability="verified_official",
        trust_weight=0.95,
        is_confirmed_policy=False,
    )

    store.refresh_metadata(reference_date=date(2026, 12, 1))
    doc = store.get_document("doc_unmapped")
    ch = store.get_chunk(cid)
    assert doc is not None and ch is not None
    # Unmapped active source must NOT silently downgrade to third_party (0.25)
    assert doc["source_classification"] == "official_faculty_profile"
    assert doc["source_reliability"] == "verified_official"
    assert float(doc["trust_weight"]) == 0.95
    assert bool(doc["is_confirmed_policy"]) is False
    assert ch["academic_metadata"]["record_title"] == "Dr. Example teaching subjects"
    assert ch["academic_metadata"]["origin_source_ref"] == "faculty_teaching_subjects.json"


def test_fee_conflict_metadata_and_guardrails_survive_refresh(tmp_path):
    store = SQLiteDocumentStore(db_path=tmp_path / "fee.db")
    cid, _ = _seed_doc_and_chunk(
        store,
        doc_id="doc_fee_legacy",
        source_file="verified_facts.json",
        category="Fees",
        section="Admissions",
        doc_url=None,
        page_ref="legacy_summary",
        last_updated="2024-07-01",
        question="What is TFW (Tuition Fee Waiver) at GNDEC?",
        origin_source_ref="gndec.ac.in/?q=node/572",
        text="What is TFW (Tuition Fee Waiver) at GNDEC?\n\nBoys TFW Rs. 84,829, Girls TFW Rs. 30,429 per semester.",
        academic_metadata={
            "record_title": "What is TFW (Tuition Fee Waiver) at GNDEC?",
            "origin_source_ref": "gndec.ac.in/?q=node/572",
            "fee_conflict": True,
            "fee_conflict_scope": "legacy_2024_25_btech_tfw_conflict",
            "conflict_year": "2024-25",
            "conflict_origin": "gndec.ac.in/?q=node/572",
            "conflict_note": "Legacy 2024-25 summary; do not blend with current tables.",
        },
        trust_weight=0.65,
        is_confirmed_policy=False,
    )

    # Also test chunk without doc_url where detection alone would rely on chunk text + origin_source_ref
    cid_bare, _ = _seed_doc_and_chunk(
        store,
        doc_id="doc_fee_flag_only",
        source_file="verified_facts.json",
        category="Fees",
        section="Fee Structure",
        doc_url=None,
        page_ref=None,
        last_updated="2024-07-01",
        question="Hostel fee summary",
        text="Hostel fee details summarized from earlier circular.",
        academic_metadata={
            "record_title": "Hostel fee summary",
            "fee_conflict": True,
            "fee_conflict_scope": "legacy_2024_25_hostel_fee_notice",
            "conflict_origin": "gndec.ac.in/?q=node/572",
            "conflict_note": "Flagged legacy fee conflict.",
        },
        trust_weight=0.65,
        is_confirmed_policy=False,
    )

    store.refresh_metadata(reference_date=date(2026, 12, 1))

    for doc_id, chunk_id, expected_scope in (
        ("doc_fee_legacy", cid, "legacy_2024_25_btech_tfw_conflict"),
        ("doc_fee_flag_only", cid_bare, "legacy_2024_25_hostel_fee_notice"),
    ):
        doc = store.get_document(doc_id)
        ch = store.get_chunk(chunk_id)
        assert doc is not None and ch is not None
        assert bool(doc["is_confirmed_policy"]) is False
        assert float(doc["trust_weight"]) <= 0.65
        assert ch["is_confirmed_policy"] is False
        assert float(ch["trust_weight"]) <= 0.65
        acad = ch["academic_metadata"]
        assert acad["fee_conflict"] is True
        assert acad["fee_conflict_scope"] == expected_scope
        assert acad["conflict_origin"] == "gndec.ac.in/?q=node/572"
        assert acad["conflict_note"]


def test_repeated_refreshes_are_idempotent_with_no_progressive_loss(tmp_path):
    store = SQLiteDocumentStore(db_path=tmp_path / "repeat.db")
    cid, _ = _seed_doc_and_chunk(
        store,
        doc_id="doc_batch",
        source_file="verified_facts.json",
        category="Fees",
        section="Admissions",
        doc_url=None,
        page_ref="gndec.ac.in/?q=node/572",
        last_updated="2027",
        question="B.Tech 2023-2027 batch fee notice",
        text="B.Tech 2023-2027 batch summary: Boys TFW Rs. 84,829 per semester.",
        academic_metadata={
            "record_title": "B.Tech 2023-2027 batch fee notice",
            "origin_source_ref": "gndec.ac.in/?q=node/572",
            "programs": ["B.Tech"],
            "fee_conflict": True,
            "fee_conflict_scope": "legacy_2024_25_btech_tfw_conflict",
            "conflict_origin": "gndec.ac.in/?q=node/572",
            "conflict_note": "Do not blend with current fee tables.",
        },
        trust_weight=0.65,
        is_confirmed_policy=False,
    )

    store.refresh_metadata(reference_date=date(2026, 12, 1))
    doc_1 = {k: v for k, v in store.get_document("doc_batch").items() if k != "updated_at"}
    ch_1 = {k: v for k, v in store.get_chunk(cid).items() if k != "updated_at"}

    # Repeat refreshes must produce identical metadata with zero progressive loss
    store.refresh_metadata(reference_date=date(2026, 12, 1))
    store.refresh_metadata(reference_date=date(2026, 12, 1))
    doc_3 = {k: v for k, v in store.get_document("doc_batch").items() if k != "updated_at"}
    ch_3 = {k: v for k, v in store.get_chunk(cid).items() if k != "updated_at"}

    assert doc_3 == doc_1
    assert ch_3 == ch_1
    # Batch span 2023-2027 must not be misclassified as future_scheduled
    assert doc_3["recency_status"] != "future_scheduled"
    assert bool(doc_3["is_future"]) is False
    assert ch_3["academic_metadata"]["fee_conflict"] is True
    assert ch_3["academic_metadata"]["record_title"] == "B.Tech 2023-2027 batch fee notice"


def test_chunkless_non_policy_doc_not_promoted_on_refresh(tmp_path):
    store = SQLiteDocumentStore(db_path=tmp_path / "empty_doc.db")
    store.upsert_documents(
        [
            {
                "id": "doc_no_chunks",
                "source_file": "verified_facts.json",
                "category": "Admissions",
                "section": "Admissions",
                "question": "How to contact GNDEC admission helpline?",
                "answer": "Call 0161-5064501.",
            }
        ],
        reference_date=date(2026, 12, 1),
    )
    before = store.get_document("doc_no_chunks")
    assert before is not None and bool(before["is_confirmed_policy"]) is False

    store.refresh_metadata(reference_date=date(2026, 12, 1))
    after = store.get_document("doc_no_chunks")
    assert after is not None
    assert bool(after["is_confirmed_policy"]) is False
