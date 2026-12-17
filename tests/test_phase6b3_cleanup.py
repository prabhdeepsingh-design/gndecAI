"""
tests/test_phase6b3_cleanup.py
=============================
Focused regression tests for Phase 6B.3:
1. Source trust & policy authority separation (`Official Record` vs `Official Policy` vs `Faculty Profile`, etc.)
2. Pre-generation citation deduplication, visual grouping, 1:1 numbering & reload persistence
3. Conflicting TFW/PMS fee safeguards & B.Tech vs M.Tech separation (both unit checks and live Stage 1 bundle when available)
"""

from __future__ import annotations

import pathlib
import sqlite3
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.agent import _deduplicate_sources, format_source_item
from backend.chunking import classify_source_trust_and_recency, detect_fee_conflict_metadata
from backend.rag import generation, verification
from backend.rag.citations import deduplicate_and_group_sources
from backend.rag.contracts import (
    GenerationInput,
    RetrievalOutput,
    RetrievalResult,
    RetrievalSource,
    VerificationInput,
    VerificationStatus,
)


def _make_retrieval_out(query: str, docs: list[dict], metadata: dict | None = None) -> RetrievalOutput:
    return RetrievalOutput(
        results=[
            RetrievalResult(
                query=query,
                documents=docs,
                source=RetrievalSource.HYBRID,
                scores=[1.0] * len(docs),
            )
        ],
        combined_documents=docs,
        total_retrieved=len(docs),
        metadata=metadata or {},
    )


# ---------------------------------------------------------------------------
# 1. Policy Classification Tests
# ---------------------------------------------------------------------------


def test_phase6b3_informational_curated_facts_are_official_record_not_policy():
    informational_cases = [
        ("verified_facts.json", "History", "Institutional Overview", "When was GNDEC established and by whom?", "Established in 1956."),
        ("verified_facts.json", "Alumni", "Institutional Overview", "How many alumni has GNDEC produced?", "Nearly 40,000 graduates."),
        ("verified_facts.json", "Rankings", "Institutional Overview", "What is GNDEC's NIRF ranking?", "Rank band 200-250 in 2021."),
        ("verified_facts.json", "Sports", "Facilities", "How is GNDEC sports performance?", "Overall sports champion of IKGPTU."),
        ("verified_facts.json", "Events", "Facilities", "What are major events at GNDEC?", "Genesis annual fest."),
        ("verified_facts.json", "Library", "Facilities", "Does GNDEC have a library?", "Yes, Central Library."),
        ("verified_facts.json", "Administration", "Contact Information", "Who are the HODs at GNDEC?", "Civil HOD is Dr. Jagbir Singh."),
        ("verified_facts.json", "Programs", "Facilities", "What postgraduate programs does GNDEC offer?", "Offers M.Tech, MBA, MCA."),
        ("verified_facts.json", "Admissions", "Admissions", "How to contact GNDEC admission helpline?", "Helpline 9041495448."),
        ("external_facts.json", "Administration & Leadership", "Contact Information", "Who are all the principals of GNDEC?", "Principal Tara Singh..."),
        ("external_facts.json", "Faculty Development Programs", "College Events", "Which FDP is active at GNDEC?", "AICTE-ISTE FDP."),
        ("external_facts.json", "Student Services & Amenities", "Fees", "How to obtain Bonafide Certificate?", "Submit form at Dealing Window."),
    ]
    for source_file, section, category, q, a in informational_cases:
        cls = classify_source_trust_and_recency(
            {"id": "rec_info", "source_file": source_file, "section": section, "category": category, "question": q, "answer": a}
        )
        assert cls["source_reliability"] == "verified_official", f"{section} lost verified reliability"
        assert cls["is_confirmed_policy"] is False, f"{source_file}/{section} should NOT be is_confirmed_policy=True"
        formatted = format_source_item(
            {
                "parent_doc_id": "rec_info",
                "source_file": source_file,
                "section": section,
                "category": category,
                "question": q,
                "content": a,
                **cls,
            }
        )
        assert formatted["source_badge"] == "Official Record", f"Unexpected badge {formatted['source_badge']} for {section}"


def test_phase6b3_faculty_directory_classified_as_faculty_profile():
    cls = classify_source_trust_and_recency(
        {
            "id": "doc_fac_dir",
            "source_file": "external_facts.json",
            "category": "Contact Information",
            "section": "Faculty Directory - Subjects Taught",
            "doc_url": "https://gndec.ac.in/?q=node/10",
            "question": "List of faculty members and subjects taught?",
            "answer": "Sumeet Kaur Sehra (Assistant Professor): Machine Learning",
        }
    )
    assert cls["source_classification"] == "official_faculty_profile"
    assert cls["source_reliability"] == "verified_official"
    assert cls["is_confirmed_policy"] is False
    item = format_source_item({"parent_doc_id": "doc_fac_dir", "source_file": "external_facts.json", **cls})
    assert item["source_badge"] == "Faculty Profile"


def test_phase6b3_admission_fee_rules_faculty_placement_and_notices_retain_authority():
    adm = classify_source_trust_and_recency(
        {"id": "adm_1", "source_file": "admission_process.json", "section": "Admissions & Quotas", "category": "Admissions", "question": "Rural Quota?", "answer": "70% seats reserved."}
    )
    assert adm["is_confirmed_policy"] is True

    curated_rule = classify_source_trust_and_recency(
        {"id": "rule_1", "source_file": "verified_facts.json", "section": "Examination Rules", "category": "Attendance", "question": "Minimum attendance?", "answer": "75% mandatory."}
    )
    assert curated_rule["is_confirmed_policy"] is True

    fee = classify_source_trust_and_recency(
        {"id": "fee_1", "source_file": "fee_structures.json", "section": "Admissions & Fees", "category": "Fees", "question": "M.Tech fee?", "answer": "Sem 1 Gen 60839."}
    )
    assert fee["is_confirmed_policy"] is True

    fac = classify_source_trust_and_recency({"id": "fac_1", "source_file": "faculty.json", "section": "Civil Engineering", "question": "Hardeep Singh Rai", "answer": "Professor"})
    assert fac["source_classification"] == "official_faculty_profile" and fac["is_confirmed_policy"] is False

    pl = classify_source_trust_and_recency({"id": "pl_1", "source_file": "tnp_data.json", "section": "T&P", "question": "Placement", "answer": "Amazon, Infosys"})
    assert pl["source_classification"] == "official_placement_info" and pl["is_confirmed_policy"] is False

    undated_notice = classify_source_trust_and_recency({"id": "not_0", "source_file": "notices.json", "last_updated": None, "question": "Notice", "answer": "Details"})
    assert undated_notice["is_confirmed_policy"] is False
    assert format_source_item({"parent_doc_id": "not_0", "source_file": "notices.json", **undated_notice})["source_badge"] == "Official Notice"


def test_phase6b3_stage1_migrated_db_counts_and_isolation_if_present():
    full_6b3 = ROOT / "data" / "gndec_full_6b3.db"
    if not full_6b3.exists():
        pytest.skip("data/gndec_full_6b3.db not present")
    conn = sqlite3.connect(f"file:{full_6b3}?mode=ro", uri=True)
    docs_c = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
    chunks_c = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    embs_c = conn.execute("SELECT COUNT(*) FROM chunk_embeddings").fetchone()[0]
    pol_ext = conn.execute("SELECT COUNT(*) FROM chunks WHERE source_file='external_facts.json' AND is_confirmed_policy=1").fetchone()[0]
    pol_hist = conn.execute("SELECT COUNT(*) FROM chunks WHERE source_file='verified_facts.json' AND section IN ('History','Alumni','Rankings','Sports','Facilities','Administration','Programs') AND is_confirmed_policy=1").fetchone()[0]
    pol_adm = conn.execute("SELECT COUNT(*) FROM chunks WHERE source_file='admission_process.json' AND is_confirmed_policy=1").fetchone()[0]
    pol_fee = conn.execute("SELECT COUNT(*) FROM chunks WHERE source_file='fee_structures.json' AND is_confirmed_policy=1").fetchone()[0]
    conn.close()
    assert (docs_c, chunks_c, embs_c) == (523, 637, 637)
    assert pol_ext == 0
    assert pol_hist == 0
    assert pol_adm == 20
    assert pol_fee == 16


# ---------------------------------------------------------------------------
# 2. Pre-Generation Citations & Visual Grouping Tests
# ---------------------------------------------------------------------------


def test_phase6b3_pre_generation_grouping_matches_inline_citation_range():
    # Mirrors Q10 (2 chunks of same notice doc) + Q5/Q8 visually identical distinct docs + distinct URLs
    docs = [
        {
            "chunk_id": "fee_mtech_c0",
            "parent_doc_id": "doc_4ae75a06983a",
            "original_record_id": "doc_4ae75a06983a",
            "source_file": "fee_structures.json",
            "category": "Fees",
            "section": "Admissions & Fees",
            "doc_url": "https://admission.gndec.ac.in/Fee_Structure.php",
            "source_classification": "official_fee_document",
            "source_reliability": "verified_official",
            "is_confirmed_policy": True,
            "content": "What is the detailed fee structure for M.Tech.?\n\nSem 1 TFW 27839, PMS 12639.",
        },
        {
            "chunk_id": "not_jul26_c1",
            "parent_doc_id": "doc_fa8086a6adba",
            "original_record_id": "doc_fa8086a6adba",
            "source_file": "notices.json",
            "category": "Notices and Circulars",
            "section": "Latest Notices & Circulars",
            "doc_url": "https://gndec.ac.in/sites/default/files/fnalljul26.pdf",
            "last_updated": "2026-06-04",
            "source_classification": "official_notice",
            "source_reliability": "verified_official",
            "is_confirmed_policy": True,
            "recency_status": "current",
            "content": "[Notices | Latest Notices | Part 2/5]\nFee Notice July 2026 to Dec 2026.",
        },
        {
            "chunk_id": "not_jul26_c2",
            "parent_doc_id": "doc_fa8086a6adba",
            "original_record_id": "doc_fa8086a6adba",
            "source_file": "notices.json",
            "category": "Notices and Circulars",
            "section": "Latest Notices & Circulars",
            "doc_url": "https://gndec.ac.in/sites/default/files/fnalljul26.pdf",
            "last_updated": "2026-06-04",
            "source_classification": "official_notice",
            "source_reliability": "verified_official",
            "is_confirmed_policy": True,
            "recency_status": "current",
            "content": "[Notices | Latest Notices | Part 4/5]\n3rd Sem B.Tech Fee Waiver 19739.",
        },
        {
            "chunk_id": "vf_prog1_c0",
            "parent_doc_id": "doc_01ed019fe9d7",
            "original_record_id": "doc_01ed019fe9d7",
            "source_file": "verified_facts.json",
            "category": "Admissions",
            "section": "Programs",
            "source_classification": "curated_official_fact",
            "source_reliability": "verified_official",
            "is_confirmed_policy": False,
            "content": "What is the duration of B.Tech at GNDEC?\n\n4 years (8 semesters).",
        },
        {
            "chunk_id": "vf_prog2_c0",
            "parent_doc_id": "doc_05f1959befd9",
            "original_record_id": "doc_05f1959befd9",
            "source_file": "verified_facts.json",
            "category": "Facilities",
            "section": "Programs",
            "source_classification": "curated_official_fact",
            "source_reliability": "verified_official",
            "is_confirmed_policy": False,
            "content": "What undergraduate programs does GNDEC offer?\n\nB.Tech in 7 branches.",
        },
    ]

    ret_out = _make_retrieval_out("M.Tech fee", docs)
    prompt, citations, _ = generation.build_grounded_prompt(
        GenerationInput(query="M.Tech fee", retrieval_output=ret_out)
    )
    # 5 raw chunks collapse cleanly into 3 grouped citations BEFORE prompt creation:
    # [1] fee_structures.json, [2] notices.json (2 chunks), [3] verified_facts.json Programs (2 records)
    assert len(citations) == 3
    assert [c["index"] for c in citations] == [1, 2, 3]
    assert citations[1]["chunk_count"] == 2
    assert citations[2]["record_count"] == 2
    assert set(citations[2]["record_ids"]) == {"doc_01ed019fe9d7", "doc_05f1959befd9"}
    assert "duration of B.Tech" in citations[2]["question"]
    assert "undergraduate programs" in citations[2]["question"]
    assert "strictly [1] through [3]" in prompt
    assert "[4]" not in prompt


@pytest.mark.asyncio
async def test_phase6b3_verifier_rejects_out_of_range_inline_citation():
    docs = [
        {
            "chunk_id": "c1",
            "parent_doc_id": "doc_1",
            "original_record_id": "doc_1",
            "source_file": "fee_structures.json",
            "section": "Admissions & Fees",
            "source_classification": "official_fee_document",
            "source_reliability": "verified_official",
            "is_confirmed_policy": True,
            "content": "M.Tech Sem 1 TFW Total fee is Rs. 27,839.",
        }
    ]
    ret_out = _make_retrieval_out("M.Tech TFW fee", docs)
    gen_out = generation.GenerationOutput(
        answer="M.Tech Semester 1 TFW fee is Rs. 27,839. [5: verified_facts.json]",
        citations=deduplicate_and_group_sources(docs),
        model="qwen/qwen3.8-27b",
    )
    ver = await verification.verify(VerificationInput(query="M.Tech TFW fee", generation_output=gen_out, retrieval_output=ret_out))
    assert ver.status == VerificationStatus.HALLUCINATED
    assert any("out of displayed source range" in i.lower() for i in ver.issues)


def test_phase6b3_datesheet_and_placement_distinct_urls_and_pages_stay_accessible():
    raw = [
        {"parent_doc_id": "d1", "original_record_id": "d1", "source_file": "datesheets.json", "section": "Examination Datesheets & Schedules", "doc_url": "https://academics.gndec.ac.in/", "source_classification": "official_datesheet", "source_reliability": "verified_official", "is_confirmed_policy": True, "content": "How to access datesheet?"},
        {"parent_doc_id": "d2", "original_record_id": "d2", "source_file": "datesheets.json", "section": "Examination Datesheets & Schedules", "doc_url": "https://academics.gndec.ac.in/", "source_classification": "official_datesheet", "source_reliability": "verified_official", "is_confirmed_policy": True, "content": "Examination Portal for Students"},
        {"parent_doc_id": "d3", "original_record_id": "d3", "source_file": "datesheets.json", "section": "Examination Datesheets & Schedules", "doc_url": "https://exam.gndec.ac.in/", "source_classification": "official_datesheet", "source_reliability": "verified_official", "is_confirmed_policy": True, "content": "Examination Portal for Staff"},
        {"parent_doc_id": "p1", "original_record_id": "p1", "source_file": "documents/Placement_Brochure_2026.pdf", "section": "Training & Placement", "page_ref": "page 2", "source_classification": "official_placement_info", "source_reliability": "verified_official", "is_confirmed_policy": False, "content": "Page 2 TOC"},
        {"parent_doc_id": "p2", "original_record_id": "p2", "source_file": "documents/Placement_Brochure_2026.pdf", "section": "Training & Placement", "page_ref": "page 18", "source_classification": "official_placement_info", "source_reliability": "verified_official", "is_confirmed_policy": False, "content": "Page 18 recruiters"},
    ]
    deduped = _deduplicate_sources([format_source_item(d, i + 1) for i, d in enumerate(raw)])
    # d1+d2 share same URL/section/badge so group cleanly with record_count=2, while d3 (different URL) and p1/p2 (different pages) remain distinct!
    assert len(deduped) == 4
    assert deduped[0]["record_count"] == 2
    assert deduped[1]["doc_url"] == "https://exam.gndec.ac.in/"
    assert [deduped[2]["page_ref"], deduped[3]["page_ref"]] == ["page 2", "page 18"]


# ---------------------------------------------------------------------------
# 3. Fee Conflict Safeguards Tests
# ---------------------------------------------------------------------------


def test_phase6b3_fee_conflict_detection_demotes_legacy_stub():
    conflict = detect_fee_conflict_metadata(
        source_file="verified_facts.json",
        origin_ref="gndec.ac.in/?q=node/572",
        question="What is TFW (Tuition Fee Waiver) at GNDEC?",
        answer="TFW seat holders pay reduced fees: Boys TFW Rs. 84,829, Girls TFW Rs. 30,429 per semester.",
    )
    assert conflict is not None
    assert conflict["fee_conflict"] is True

    cls = classify_source_trust_and_recency(
        {
            "id": "doc_3bdfd43ed5c9",
            "source_file": "verified_facts.json",
            "origin_source_ref": "gndec.ac.in/?q=node/572",
            "category": "Fees",
            "section": "Admissions",
            "question": "What is TFW (Tuition Fee Waiver) at GNDEC?",
            "answer": "Boys TFW Rs. 84,829, Girls TFW Rs. 30,429 per semester.",
        }
    )
    assert cls["is_confirmed_policy"] is False
    assert cls["trust_weight"] <= 0.65


@pytest.mark.asyncio
async def test_phase6b3_fee_conflict_only_produces_safe_uncertainty_abstention():
    docs = [
        {
            "chunk_id": "doc_3bdfd43ed5c9_c0000",
            "parent_doc_id": "doc_3bdfd43ed5c9",
            "original_record_id": "doc_3bdfd43ed5c9",
            "source_file": "verified_facts.json",
            "category": "Fees",
            "section": "Admissions",
            "source_classification": "curated_official_fact",
            "source_reliability": "verified_official",
            "is_confirmed_policy": False,
            "has_fee_conflict": True,
            "content": "Boys TFW Rs. 84,829, Girls TFW Rs. 30,429 per semester.",
        }
    ]
    ret_out = _make_retrieval_out(
        "Confirm Rs 84,829 TFW fee",
        docs,
        metadata={"coverage_assessment": {"sufficient": True}},
    )
    out = await generation.generate(GenerationInput(query="Confirm Rs 84,829 TFW fee", retrieval_output=ret_out))
    assert out.model == "abstention_fee_conflict_only"
    assert out.metadata["insufficient_information"] is True
    assert "Fee_Structure.php" in out.answer or "2024-25" in out.answer


@pytest.mark.asyncio
async def test_phase6b3_verifier_blocks_silent_fee_blending_and_allows_explicit_separation():
    docs = [
        {
            "chunk_id": "btech_c0",
            "parent_doc_id": "doc_b557aeae6b16",
            "source_file": "fee_structures.json",
            "source_classification": "official_fee_document",
            "source_reliability": "verified_official",
            "is_confirmed_policy": True,
            "content": "B.Tech Sem 1 TFW Total 30,929 Hostel Boys 51,229.",
        },
        {
            "chunk_id": "mtech_c0",
            "parent_doc_id": "doc_4ae75a06983a",
            "source_file": "fee_structures.json",
            "source_classification": "official_fee_document",
            "source_reliability": "verified_official",
            "is_confirmed_policy": True,
            "content": "M.Tech Sem 1 TFW Total 27,839 Hostel Boys 46,559.",
        },
        {
            "chunk_id": "legacy_c0",
            "parent_doc_id": "doc_3bdfd43ed5c9",
            "source_file": "verified_facts.json",
            "source_classification": "curated_official_fact",
            "source_reliability": "verified_official",
            "is_confirmed_policy": False,
            "has_fee_conflict": True,
            "content": "Per legacy 2024-25 fee notice: Boys TFW Rs. 84,829, Girls TFW Rs. 30,429 per semester.",
        },
    ]
    cits = deduplicate_and_group_sources(docs)
    ret_out = _make_retrieval_out("Compare TFW fee", docs)

    # Unflagged assertion of disputed Rs. 84,829 without disclosing conflict -> rejected
    bad_out = generation.GenerationOutput(
        answer="GNDEC TFW Semester 1 fee for boys is Rs. 84,829. [2: verified_facts.json]",
        citations=cits,
        model="qwen/qwen3.8-27b",
    )
    ver_bad = await verification.verify(VerificationInput(query="Compare TFW fee", generation_output=bad_out, retrieval_output=ret_out))
    assert ver_bad.status == VerificationStatus.HALLUCINATED

    # Combining B.Tech and M.Tech fee figures under one program label without separating them -> rejected
    mixed_prog_out = generation.GenerationOutput(
        answer="M.Tech Semester 1 TFW fees are Rs. 30,929 and Rs. 27,839 [1: fee_structures.json].",
        citations=cits,
        model="qwen/qwen3.8-27b",
    )
    ver_mixed = await verification.verify(VerificationInput(query="Compare TFW fee", generation_output=mixed_prog_out, retrieval_output=ret_out))
    assert ver_mixed.status == VerificationStatus.HALLUCINATED

    # Explicitly separates B.Tech vs M.Tech and notes legacy 2024-25 conflict -> grounded
    good_out = generation.GenerationOutput(
        answer=(
            "Per [1: fee_structures.json], B.Tech Semester 1 TFW is Rs. 30,929 (Day Scholar) and Rs. 51,229 (Hostel Boys), "
            "whereas M.Tech Semester 1 TFW is Rs. 27,839 (Day Scholar) and Rs. 46,559 (Hostel Boys). "
            "Note: legacy 2024-25 summary [2: verified_facts.json] lists conflicting figures (Rs. 84,829 boys / Rs. 30,429 girls) which cannot be independently corroborated."
        ),
        citations=cits,
        model="qwen/qwen3.8-27b",
    )
    ver_good = await verification.verify(VerificationInput(query="Compare TFW fee", generation_output=good_out, retrieval_output=ret_out))
    assert ver_good.status == VerificationStatus.GROUNDED


# ---------------------------------------------------------------------------
# 4. Sample + Full Runtime Verification & Reload Citation Persistence
# ---------------------------------------------------------------------------


def test_phase6b3_sample_and_full_runtime_modes_and_persistence(tmp_path, monkeypatch):
    from backend import chat_store
    from backend.config import load_settings
    from backend.retriever_runtime import get_hybrid_retriever, reset_runtime_retriever, resolve_index_configuration

    # Check isolated sample mode (if sample artifacts present)
    sample_idx = ROOT / "data" / "sample_index" / "phase4b_sample.faiss"
    sample_db = ROOT / "data" / "gndec_assistant.db"
    if sample_idx.exists() and sample_db.exists():
        reset_runtime_retriever()
        monkeypatch.setenv("ACTIVE_INDEX_MODE", "sample")
        monkeypatch.setenv("SQLITE_DB_PATH", str(sample_db))
        cfg_s = load_settings(reload_env=False, env_file=None)
        spec_s = resolve_index_configuration(cfg_s)
        assert spec_s["mode"] == "sample"
        ret_s = get_hybrid_retriever(settings=cfg_s)
        assert ret_s.chunk_count >= 164
        assert ret_s.faiss_index.ntotal == ret_s.chunk_count
        assert ret_s.dimension == 1024

    # Check isolated full Stage 1 6B.3 mode (if full artifacts present)
    full_idx = ROOT / "data" / "full_index" / "full_corpus.faiss"
    full_6b3 = ROOT / "data" / "gndec_full_6b3.db"
    if full_idx.exists() and full_6b3.exists():
        reset_runtime_retriever()
        monkeypatch.setenv("ACTIVE_INDEX_MODE", "full")
        monkeypatch.setenv("EMBEDDING_PROVIDER", "gemini")
        monkeypatch.setenv("FULL_SQLITE_DB_PATH", str(full_6b3))
        cfg_f = load_settings(reload_env=False, env_file=None)
        spec_f = resolve_index_configuration(cfg_f)
        assert spec_f["mode"] == "full"
        ret_f = get_hybrid_retriever(settings=cfg_f)
        assert ret_f.chunk_count == 637
        assert ret_f.faiss_index.ntotal == 637
        assert ret_f.dimension == 768
        # Verify fee conflict tag and zero non-policy leaks on loaded in-memory chunks
        ext_policy = [c for c in ret_f._chunks if c["source_file"] == "external_facts.json" and c["is_confirmed_policy"]]
        conflict_chunks = [c for c in ret_f._chunks if (c.get("academic_metadata") or {}).get("fee_conflict")]
        assert ext_policy == []
        assert len(conflict_chunks) == 4
        assert all(c["is_confirmed_policy"] is False for c in conflict_chunks)
    reset_runtime_retriever()

    # Check SQLite chat_history serialization preserves grouped citations across reload
    hist_db = tmp_path / "reload_citations.db"
    monkeypatch.setenv("USE_SQLITE", "true")
    monkeypatch.setenv("SQLITE_DB_PATH", str(hist_db))
    monkeypatch.setattr("backend.config._settings", None)
    cfg_h = load_settings(reload_env=False, env_file=None)
    monkeypatch.setattr("backend.config._settings", cfg_h)

    grouped_payload = deduplicate_and_group_sources(
        [
            {
                "chunk_id": "c1",
                "parent_doc_id": "doc_a",
                "original_record_id": "doc_a",
                "source_file": "verified_facts.json",
                "section": "Programs",
                "source_classification": "curated_official_fact",
                "source_reliability": "verified_official",
                "is_confirmed_policy": False,
                "content": "What undergraduate programs does GNDEC offer?",
            },
            {
                "chunk_id": "c2",
                "parent_doc_id": "doc_b",
                "original_record_id": "doc_b",
                "source_file": "verified_facts.json",
                "section": "Programs",
                "source_classification": "curated_official_fact",
                "source_reliability": "verified_official",
                "is_confirmed_policy": False,
                "content": "What postgraduate programs does GNDEC offer?",
            },
        ]
    )
    chat_store._sqlite_save_message("u_reload", "s_reload", "user", "Which programs are offered?")
    chat_store._sqlite_save_message(
        "u_reload",
        "s_reload",
        "assistant",
        "GNDEC offers UG and PG programs [1: verified_facts.json].",
        sources=grouped_payload,
    )
    reloaded = chat_store._sqlite_get_history("u_reload", "s_reload")
    assert len(reloaded) == 2
    saved_src = reloaded[1]["sources"][0]
    assert saved_src["index"] == 1
    assert saved_src["record_count"] == 2
    assert set(saved_src["record_ids"]) == {"doc_a", "doc_b"}
    assert len(saved_src["record_titles"]) == 2
    assert saved_src["source_badge"] == "Official Record"


@pytest.mark.asyncio
async def test_phase6b3_verifier_allows_pure_btech_with_12639_sc_st_notice_fee():
    docs = [
        {
            "chunk_id": "doc_b557aeae6b16_c0001",
            "parent_doc_id": "doc_b557aeae6b16",
            "original_record_id": "doc_b557aeae6b16",
            "source_file": "fee_structures.json",
            "section": "Admissions & Fees",
            "source_classification": "official_fee_document",
            "source_reliability": "verified_official",
            "is_confirmed_policy": True,
            "content": "B.Tech. 1st Sem TFW Day Scholar (Total) fee is Rs. 30,929.",
        },
        {
            "chunk_id": "doc_fa8086a6adba_c0001",
            "parent_doc_id": "doc_fa8086a6adba",
            "original_record_id": "doc_fa8086a6adba",
            "source_file": "notices.json",
            "section": "Latest Notices & Circulars",
            "source_classification": "official_notice",
            "source_reliability": "verified_official",
            "is_confirmed_policy": True,
            "content": "July-December 2026 Fee Notice: B.Tech 5th Sem SC/ST Eligible Day Scholar fee is Rs. 12,639.",
        },
    ]
    ret_out = _make_retrieval_out("What is the B.Tech semester tuition fee structure at GNDEC?", docs)
    citations = deduplicate_and_group_sources(docs)
    gen_out = generation.GenerationOutput(
        answer=(
            "B.Tech 1st Semester TFW Day Scholar fee is Rs. 30,929 [2: fee_structures.json]. "
            "For July-December 2026 B.Tech 5th Semester SC/ST students, the fee is Rs. 12,639 [1: notices.json]."
        ),
        citations=citations,
        model="qwen/qwen3.8-27b",
    )
    ver = await verification.verify(
        VerificationInput(
            query="What is the B.Tech semester tuition fee structure at GNDEC?",
            generation_output=gen_out,
            retrieval_output=ret_out,
        )
    )
    assert ver.status == VerificationStatus.GROUNDED, ver.issues


@pytest.mark.asyncio
async def test_phase6b3_verifier_allows_queried_84829_absence_explanation_but_rejects_unverified_claim():
    docs = [
        {
            "chunk_id": "doc_b557aeae6b16_c0001",
            "parent_doc_id": "doc_b557aeae6b16",
            "original_record_id": "doc_b557aeae6b16",
            "source_file": "fee_structures.json",
            "section": "Admissions & Fees",
            "source_classification": "official_fee_document",
            "source_reliability": "verified_official",
            "is_confirmed_policy": True,
            "content": "B.Tech. Sem 1 TFW Day Scholar (Total) is Rs. 30,929.",
        },
        {
            "chunk_id": "doc_4ae75a06983a_c0000",
            "parent_doc_id": "doc_4ae75a06983a",
            "original_record_id": "doc_4ae75a06983a",
            "source_file": "fee_structures.json",
            "section": "Admissions & Fees",
            "source_classification": "official_fee_document",
            "source_reliability": "verified_official",
            "is_confirmed_policy": True,
            "content": "M.Tech. Sem 1 TFW Day Scholar (Total) is Rs. 27,839.",
        },
    ]
    query = "Compare GNDEC B.Tech and M.Tech TFW fee structure and explain any Rs. 84,829 discrepancy"
    ret_out = _make_retrieval_out(query, docs)
    citations = deduplicate_and_group_sources(docs)

    honest_gen = generation.GenerationOutput(
        answer=(
            "Here is the TFW fee comparison, followed by an explanation regarding the Rs. 84,829 figure.\n\n"
            "B.Tech Sem 1 TFW Day Scholar fee is Rs. 30,929 and M.Tech Sem 1 TFW Day Scholar fee is Rs. 27,839 [1: fee_structures.json].\n\n"
            "**Explanation of the Rs. 84,829 discrepancy**\n\n"
            "The figure Rs. 84,829 does not appear in the retrieved official GNDEC fee-structure tables, so I cannot confirm that amount."
        ),
        citations=citations,
        model="qwen/qwen3.8-27b",
    )
    honest_ver = await verification.verify(
        VerificationInput(query=query, generation_output=honest_gen, retrieval_output=ret_out)
    )
    assert honest_ver.status == VerificationStatus.GROUNDED, honest_ver.issues

    # Bold Markdown emphasis around "not" ("do **not** contain") + narrow space before number must still count as honest denial
    bold_denial_gen = generation.GenerationOutput(
        answer=(
            "B.Tech Sem 1 TFW Total fee is ₹30\u202f929 and M.Tech Sem 1 TFW Total is ₹27\u202f839 [1: fee_structures.json].\n\n"
            "The official tables provided do **not** contain a figure of ₹\u202f84,829."
        ),
        citations=citations,
        model="openai/gpt-oss-120b",
    )
    bold_ver = await verification.verify(
        VerificationInput(query=query, generation_output=bold_denial_gen, retrieval_output=ret_out)
    )
    assert bold_ver.status == VerificationStatus.GROUNDED, bold_ver.issues

    # Claiming 84,829 inside a fee table row without declaring it unverified/conflicted must still be rejected
    table_claim_gen = generation.GenerationOutput(
        answer=(
            "| Program | Fee |\n|---|---|\n| B.Tech | Rs. 84,829 |\n\n"
            "The figure Rs. 84,829 does not appear in other tables."
        ),
        citations=citations,
        model="qwen/qwen3.8-27b",
    )
    table_claim_ver = await verification.verify(
        VerificationInput(query=query, generation_output=table_claim_gen, retrieval_output=ret_out)
    )
    assert table_claim_ver.status == VerificationStatus.HALLUCINATED

    fabricated_gen = generation.GenerationOutput(
        answer=(
            "B.Tech Sem 1 TFW Day Scholar fee is Rs. 84,829 and M.Tech Sem 1 TFW Day Scholar fee is Rs. 27,839 [1: fee_structures.json]."
        ),
        citations=citations,
        model="qwen/qwen3.8-27b",
    )
    fabricated_ver = await verification.verify(
        VerificationInput(query=query, generation_output=fabricated_gen, retrieval_output=ret_out)
    )
    assert fabricated_ver.status == VerificationStatus.HALLUCINATED
    assert any("84829" in i for i in fabricated_ver.issues)

    # Also verify prompt clarifies TFW/PMS/Day Scholar terminology
    prompt, _, _ = generation.build_grounded_prompt(GenerationInput(query=query, retrieval_output=ret_out))
    assert "Tuition Fee Waiver" in prompt
    assert "Day Scholar fees without hostel" in prompt


