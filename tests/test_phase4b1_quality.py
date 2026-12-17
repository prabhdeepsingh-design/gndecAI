"""Phase 4B.1 tests for source trust vs policy, date/future/archive handling, Punjabi query normalization, syllabus relevance, and 28-question evaluation."""

from __future__ import annotations

import json
import pathlib
import sys
from datetime import date

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.chunking import (  # noqa: E402
    chunk_record,
    classify_source_trust_and_recency,
    extract_academic_metadata,
)
from backend.embeddings import GeminiEmbeddingProvider  # noqa: E402
from backend.hybrid_retriever import HybridRetriever  # noqa: E402
from backend.indexer import index_pending_chunks, prepare_documents_for_indexing  # noqa: E402
from backend.query_normalizer import normalize_query_for_retrieval  # noqa: E402
from backend.sqlite_store import SQLiteDocumentStore  # noqa: E402


def _make_topic_provider(dim: int = 768):
    class _FakeEmb:
        def __init__(self, values):
            self.values = values

    class _FakeResp:
        def __init__(self, embs):
            self.embeddings = embs

    class _FakeModels:
        def embed_content(self, *, model, contents, config):
            items = contents if isinstance(contents, list) else [contents]
            embs = []
            for text in items:
                vec = np.zeros(dim, dtype=np.float32)
                low = text.lower()
                if any(k in low for k in ("fee", "tuition", "ਫੀਸ", "fees")):
                    vec[0] += 1.0
                if any(k in low for k in ("rural", "quota", "admission", "dakhla", "ਦਾਖਲਾ", "ਪੇਂਡੂ")):
                    vec[1] += 1.0
                if any(k in low for k in ("syllabus", "subjects", "semester", "scheme", "electronic", "ece", "cs & it", "cs and it")):
                    vec[2] += 1.0
                if any(k in low for k in ("notice", "circular", "schedule", "upcoming")):
                    vec[3] += 1.0
                if any(k in low for k in ("faculty", "professor", "assistant professor", "associate professor")):
                    vec[4] += 1.0
                if np.linalg.norm(vec) == 0.0:
                    vec[5] = 1.0
                vec = vec / np.linalg.norm(vec)
                embs.append(_FakeEmb(vec.tolist()))
            return _FakeResp(embs)

    class _FakeClient:
        def __init__(self):
            self.models = _FakeModels()

    return GeminiEmbeddingProvider(
        api_key="AIzaSyFakeTestKeyForPhase4B1UnitTests1234",
        dimension=dim,
        max_retries=0,
        client=_FakeClient(),
    )


def test_source_reliability_separated_from_policy_confirmation():
    ref = date(2026, 12, 1)

    fac = classify_source_trust_and_recency(
        {"id": "f1", "source_file": "faculty.json", "category": "Faculty Information", "last_updated": None},
        reference_date=ref,
    )
    assert fac["source_classification"] == "official_faculty_profile"
    assert fac["source_reliability"] == "verified_official"
    assert fac["is_confirmed_policy"] is False

    fee = classify_source_trust_and_recency(
        {"id": "fee1", "source_file": "fee_structures.json", "category": "Fees", "last_updated": "2026"},
        reference_date=ref,
    )
    assert fee["source_classification"] == "official_fee_document"
    assert fee["source_reliability"] == "verified_official"
    assert fee["is_confirmed_policy"] is True

    adm = classify_source_trust_and_recency(
        {"id": "adm1", "source_file": "admission_process.json", "category": "Admissions", "last_updated": None},
        reference_date=ref,
    )
    assert adm["source_classification"] == "official_admission_rule"
    assert adm["is_confirmed_policy"] is True

    brochure = classify_source_trust_and_recency(
        {"id": "tnp1", "source_file": "documents/Placement_Brochure_2026.pdf", "category": "Placements", "last_updated": "2026"},
        reference_date=ref,
    )
    assert brochure["source_classification"] == "official_placement_info"
    assert brochure["source_reliability"] == "verified_official"
    assert brochure["is_confirmed_policy"] is False

    dyn = classify_source_trust_and_recency(
        {"id": "web1", "source_file": "learned_facts.json", "origin_source_ref": "https://gndec.ac.in", "last_updated": "2026"},
        reference_date=ref,
    )
    assert dyn["source_reliability"] == "dynamic_unverified"
    assert dyn["is_confirmed_policy"] is False

    third = classify_source_trust_and_recency(
        {"id": "t1", "source_file": "external.json", "origin_source_ref": "https://kollegeapply.com/gndec"},
        reference_date=ref,
    )
    assert third["source_reliability"] == "third_party_unverified"
    assert third["is_confirmed_policy"] is False


def test_date_recency_future_and_old_notice_classification():
    ref = date(2026, 12, 1)

    future_doc = classify_source_trust_and_recency(
        {"id": "n_fut", "source_file": "notices.json", "category": "Notices and Circulars", "last_updated": "2027-02-15"},
        reference_date=ref,
    )
    assert future_doc["is_future"] is True
    assert future_doc["recency_status"] == "future_scheduled"
    assert future_doc["is_archived"] is False
    assert future_doc["is_confirmed_policy"] is False

    future_next_week = classify_source_trust_and_recency(
        {"id": "n_fut2", "source_file": "notices.json", "category": "Notices and Circulars", "last_updated": "2026-12-20"},
        reference_date=ref,
    )
    assert future_next_week["is_future"] is True
    assert future_next_week["recency_status"] == "future_scheduled"

    old_notice = classify_source_trust_and_recency(
        {"id": "n_old", "source_file": "notices.json", "category": "Notices and Circulars", "last_updated": "2020-05-10"},
        reference_date=ref,
    )
    assert old_notice["is_archived"] is True
    assert old_notice["recency_status"] == "archived"
    assert old_notice["is_confirmed_policy"] is False

    curr_notice = classify_source_trust_and_recency(
        {"id": "n_curr", "source_file": "notices.json", "category": "Notices and Circulars", "last_updated": "2026-07-23"},
        reference_date=ref,
    )
    assert curr_notice["is_archived"] is False
    assert curr_notice["is_future"] is False
    assert curr_notice["recency_status"] == "current"
    assert curr_notice["is_confirmed_policy"] is True


def test_punjabi_query_normalizer_preserves_original_and_expands_bm25():
    g_query = "ਕਾਲਜ ਵਿੱਚ ਪੇਂਡੂ ਕੋਟਾ ਅਤੇ ਫੀਸ ਬਾਰੇ ਦੱਸੋ"
    g_info = normalize_query_for_retrieval(g_query)
    assert g_info["original_query"] == g_query
    assert g_info["language_profile"] == "punjabi_gurmukhi"
    assert "rural" in g_info["bm25_tokens"]
    assert "admission" in g_info["bm25_tokens"] or "quota" in g_info["bm25_tokens"]
    assert "fee" in g_info["bm25_tokens"]

    pure_roman = "pind kotta dakhla ate haazri kinni chahidi hundi hai?"
    pr_info = normalize_query_for_retrieval(pure_roman)
    assert pr_info["original_query"] == pure_roman
    assert pr_info["language_profile"] == "roman_punjabi"
    assert "rural" in pr_info["bm25_tokens"]
    assert "attendance" in pr_info["bm25_tokens"]

    r_query = "GNDEC vich pind rural quota dakhla ate semester di fees kinni hundi aa?"
    r_info = normalize_query_for_retrieval(r_query)
    assert r_info["original_query"] == r_query
    assert r_info["language_profile"] in {"roman_punjabi", "mixed_roman_punjabi_english"}
    assert "admission" in r_info["bm25_tokens"]
    assert "rural" in r_info["bm25_tokens"]
    assert "fee" in r_info["bm25_tokens"]

    m_query = "B.Tech ECE 4th semester syllabus te attendance hazri rules ki ne?"
    m_info = normalize_query_for_retrieval(m_query)
    assert m_info["original_query"] == m_query
    assert "ECE" in m_info["academic_intent"]["departments"]
    assert 4 in m_info["academic_intent"]["semesters"]
    assert "attendance" in m_info["bm25_tokens"]


def test_syllabus_relevance_ece_vs_cse_and_insufficient_info_guard(tmp_path: pathlib.Path):
    syl_file = ROOT / "data" / "cleaned" / "syllabi_clean.json"
    syllabi = json.loads(syl_file.read_text(encoding="utf-8"))
    ece_4th = next(r for r in syllabi if "4th semester" in (r.get("section") or "").lower() and "ece.gndec.ac.in" in (r.get("doc_url") or ""))
    csit_2nd = next(r for r in syllabi if "cs and it" in (r.get("section") or "").lower() and "second sem" in (r.get("section") or "").lower())
    arch_2012 = next(r for r in syllabi if "2012" in (r.get("last_updated") or ""))

    # 1. Verify academic metadata extracted accurately on real cleaned syllabi
    ece_meta = extract_academic_metadata(title_or_section=ece_4th["section"], text=ece_4th["answer"][:1200], url=ece_4th["doc_url"] or "")
    assert "ECE" in ece_meta["departments"]
    assert 4 in ece_meta["semesters"]

    csit_meta = extract_academic_metadata(title_or_section=csit_2nd["section"], text=csit_2nd["answer"][:1200], url=csit_2nd["doc_url"] or "")
    assert "IT" in csit_meta["departments"]
    assert 2 in csit_meta["semesters"]
    assert 4 not in csit_meta["semesters"]

    provider = _make_topic_provider(768)

    # 2. When ONLY CS&IT 2nd Sem + 2012 COs exist -> ECE 4th Sem query MUST flag insufficient_information
    store_missing = SQLiteDocumentStore(db_path=tmp_path / "missing_ece.db")
    prepare_documents_for_indexing(store_missing, [csit_2nd, arch_2012])
    index_pending_chunks(
        store_missing,
        provider=provider,
        scope="missing_ece",
        batch_size=32,
        inter_batch_delay_sec=0.0,
        max_texts_per_min=10000,
        max_tokens_per_min=1000000,
    )
    ret_missing = HybridRetriever.from_sqlite_store(store_missing, embedding_provider=provider)

    res_missing = ret_missing.hybrid_search_with_assessment(
        "Which syllabus subjects are covered in M.Tech or B.Tech 4th semester Electronics?",
        k=3,
    )
    assert res_missing["coverage_assessment"]["status"] == "insufficient_information"
    assert res_missing["coverage_assessment"]["sufficient"] is False

    # 3. When ECE 4th Sem IS in index alongside CS&IT 2nd Sem + 2012 COs -> ECE 4th Sem MUST rank #1 & sufficient!
    store_with_ece = SQLiteDocumentStore(db_path=tmp_path / "with_ece.db")
    prepare_documents_for_indexing(store_with_ece, [csit_2nd, arch_2012, ece_4th])
    index_pending_chunks(
        store_with_ece,
        provider=provider,
        scope="with_ece",
        batch_size=32,
        inter_batch_delay_sec=0.0,
        max_texts_per_min=10000,
        max_tokens_per_min=1000000,
    )
    ret_with_ece = HybridRetriever.from_sqlite_store(store_with_ece, embedding_provider=provider)

    res_ece = ret_with_ece.hybrid_search_with_assessment(
        "Which syllabus subjects are covered in M.Tech or B.Tech 4th semester Electronics?",
        k=3,
    )
    assert res_ece["coverage_assessment"]["status"] == "sufficient"
    assert res_ece["results"][0]["parent_doc_id"] == ece_4th["id"]
    assert res_ece["results"][0]["metadata_alignment"]["status"] == "exact"


def test_old_notice_vs_future_notice_and_unverified_suppression(tmp_path: pathlib.Path):
    store = SQLiteDocumentStore(db_path=tmp_path / "notices_trust.db")
    docs = [
        {
            "id": "fee_official",
            "question": "What is B.Tech tuition fee at GNDEC?",
            "answer": "Official B.Tech tuition fee is Rs. 39,400 per semester at GNDEC.",
            "source_file": "fee_structures.json",
            "category": "Fees",
            "section": "Admissions & Fees",
            "page_ref": "fee.pdf",
            "doc_url": "https://admission.gndec.ac.in/fee.pdf",
            "last_updated": "2026",
        },
        {
            "id": "fee_dynamic_web",
            "question": "What is B.Tech tuition fee at GNDEC?",
            "answer": "Official B.Tech tuition fee web snippet Rs. 39,400 tuition fee GNDEC.",
            "source_file": "learned_facts.json",
            "origin_source_ref": "https://gndec.ac.in/snippet",
            "category": "Fees",
            "section": "Web Search (GNDEC)",
            "page_ref": "https://gndec.ac.in/snippet",
            "doc_url": "https://gndec.ac.in/snippet",
            "last_updated": "2026",
        },
        {
            "id": "notice_old_2019",
            "question": "Fee payment schedule notice 2019",
            "answer": "Old fee payment circular dated 2019 for semester deadline.",
            "source_file": "notices.json",
            "category": "Notices and Circulars",
            "section": "Old Notices",
            "page_ref": "notice_2019.pdf",
            "doc_url": "https://gndec.ac.in/notice_2019.pdf",
            "last_updated": "2019-07-10",
        },
        {
            "id": "notice_future_2027",
            "question": "Upcoming 2027 fee payment schedule circular",
            "answer": "Scheduled circular effective January 2027 for upcoming semester.",
            "source_file": "notices.json",
            "category": "Notices and Circulars",
            "section": "Upcoming Notices",
            "page_ref": "notice_2027.pdf",
            "doc_url": "https://gndec.ac.in/notice_2027.pdf",
            "last_updated": "2027-01-15",
        },
    ]
    prepare_documents_for_indexing(store, docs, reference_date=date(2026, 12, 1))
    provider = _make_topic_provider(768)
    index_pending_chunks(store, provider=provider, scope="trust_recency", batch_size=8, inter_batch_delay_sec=0.0)
    ret = HybridRetriever.from_sqlite_store(store, embedding_provider=provider)

    # Official curated fee doc strictly outranks dynamic_web
    fee_res = ret.hybrid_search("What is B.Tech tuition fee at GNDEC?", k=3)
    assert fee_res[0]["parent_doc_id"] == "fee_official"
    assert fee_res[0]["is_confirmed_policy"] is True
    assert fee_res[1]["is_confirmed_policy"] is False

    # Normal query prefers current over archived 2019 or future 2027
    norm_notice = ret.hybrid_search("fee payment schedule circular", k=4)
    assert norm_notice[0]["parent_doc_id"] == "fee_official"

    # Historical query brings archived 2019 notice forward
    hist_notice = ret.hybrid_search("old notice 2019 fee payment schedule", k=4)
    assert any(h["parent_doc_id"] == "notice_old_2019" and h["is_archived"] for h in hist_notice[:2])

    # Future query allows future_scheduled notice without suppressing it
    fut_notice = ret.hybrid_search("upcoming 2027 fee schedule circular", k=4)
    assert fut_notice[0]["parent_doc_id"] == "notice_future_2027"
    assert fut_notice[0]["recency_status"] == "future_scheduled"
    assert fut_notice[0]["is_confirmed_policy"] is False


def test_eval_fixture_dataset_has_required_coverage():
    eval_path = ROOT / "tests" / "fixtures" / "phase4b1_eval_dataset.json"
    cases = json.loads(eval_path.read_text(encoding="utf-8"))
    assert len(cases) >= 25
    categories = {c["category"] for c in cases}
    for req_cat in (
        "Admissions",
        "Fees",
        "Courses and Branches",
        "Faculty Information",
        "Departments",
        "Syllabi and Study Schemes",
        "Placements",
        "Notices and Circulars",
        "Historical Information",
    ):
        assert req_cat in categories, f"Missing eval category: {req_cat}"
    langs = {c["language"] for c in cases}
    assert {"english", "punjabi_gurmukhi", "roman_punjabi"} <= langs
    assert any(c["expected_outcome"] == "insufficient_information" for c in cases)
