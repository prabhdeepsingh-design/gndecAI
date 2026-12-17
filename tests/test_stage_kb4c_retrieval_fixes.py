"""Regression tests for KB-4C minimal retrieval fixes (zero external API calls)."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from backend.hybrid_retriever import HybridRetriever
from backend.query_normalizer import normalize_query_for_retrieval
from backend.sqlite_store import SQLiteDocumentStore

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DB = ROOT / "data" / "gndec_assistant.db"
SAMPLE_INDEX_DIR = ROOT / "data" / "sample_index"


@pytest.fixture(scope="module")
def _local_retriever() -> HybridRetriever:
    if not SAMPLE_DB.exists() or not (SAMPLE_INDEX_DIR / "phase4b_sample.faiss").exists():
        pytest.skip("Active 510-chunk Qwen index not present.")
    store = SQLiteDocumentStore(SAMPLE_DB)
    return HybridRetriever.load_index_bundle(
        SAMPLE_INDEX_DIR,
        store,
        prefix="phase4b_sample",
        expected_dimension=1024,
    )


def _search_with_local_vector(
    retriever: HybridRetriever,
    query: str,
    *,
    anchor_chunk_id: str | None = None,
    anchor_chunk_ids: list[str] | None = None,
    k: int = 5,
) -> dict:
    """Run full HybridRetriever (Dense + BM25 + RRF + Academic Alignment) without Cloudflare API calls."""
    ids = anchor_chunk_ids or ([anchor_chunk_id] if anchor_chunk_id is not None else None)
    if ids:
        chunk_ids = [c["chunk_id"] for c in retriever._chunks]
        vecs = [np.asarray(retriever.faiss_index.reconstruct(chunk_ids.index(cid)), dtype=np.float32) for cid in ids]
        q_vec = np.mean(vecs, axis=0)
        q_vec = q_vec / np.linalg.norm(q_vec)
    else:
        # Orthogonal/neutral unit vector for unrelated OOD or pure-BM25+RRF verification
        q_vec = np.zeros(retriever.dimension, dtype=np.float32)
        q_vec[0] = 1.0
    return retriever.hybrid_search_with_assessment(query, k=k, query_vector=q_vec)


def test_fix_a_pehle_pehla_no_false_semester_in_admission_queries():
    for q in (
        "GNDEC vich B.Tech admission layi pehle ki process hai?",
        "B.Tech vich pehla saal admission kiven milda hai?",
        "GNDEC vich pehle admission layi kehde documents chahide ne?",
    ):
        norm = normalize_query_for_retrieval(q)
        assert norm["academic_intent"]["semesters"] == [], (q, norm["academic_intent"])
        assert "first" in norm["bm25_tokens"]
        assert "semester" not in norm["bm25_tokens"]


@pytest.mark.parametrize(
    ("query", "expected_sem"),
    [
        ("B.Tech first semester di fee kinni hai?", 1),
        ("B.Tech pehle sem di fee kinni hai?", 1),
        ("B.Tech pehle semester da syllabus ki hai?", 1),
        ("B.Tech duja semester syllabus", 2),
        ("B.Tech teeja sem fees", 3),
        ("B.Tech chautha semester exam", 4),
    ],
)
def test_fix_a_preserves_genuine_semester_detection(query: str, expected_sem: int):
    norm = normalize_query_for_retrieval(query)
    assert norm["academic_intent"]["semesters"] == [expected_sem], (query, norm["academic_intent"])


def test_fix_a_second_third_ordinals_without_semester_context():
    for q, word in (
        ("duja round counselling kadon hai?", "second"),
        ("doosra option kehda hai?", "second"),
        ("teeja step admission process", "third"),
        ("chautha rule hostel da", "fourth"),
        ("panjva point", "fifth"),
        ("chheva point", "sixth"),
    ):
        norm = normalize_query_for_retrieval(q)
        assert norm["academic_intent"]["semesters"] == [], (q, norm["academic_intent"])
        assert word in norm["bm25_tokens"]
        assert "semester" not in norm["bm25_tokens"]


def test_fix_b_targeted_admission_open_status_expansion():
    norm = normalize_query_for_retrieval("Are GNDEC 2027-28 admissions open?")
    assert norm["future_intent"] is True
    assert "counselling" in norm["bm25_tokens"]
    assert "dates" in norm["bm25_tokens"]
    assert "session" not in norm["added_expansions"]
    assert "schedule" not in norm["added_expansions"]

    # PMS scholarship deadline query is NOT altered by admission-open expansion
    pms_norm = normalize_query_for_retrieval("GNDEC PMS scholarship application deadline.")
    assert "counselling" not in pms_norm["added_expansions"]


def test_local_hybrid_retrieval_issue_a_and_b_rankings(_local_retriever: HybridRetriever):
    # 1. Roman Punjabi 'pehle' admission -> B.Tech 1st year doc in Top-3
    r_a1 = _search_with_local_vector(
        _local_retriever,
        "GNDEC vich B.Tech admission layi pehle ki process hai?",
        anchor_chunk_id="kb2c_btech_first_year_and_counselling_c0000",
    )
    top3_a1 = [h["chunk_id"] for h in r_a1["results"][:3]]
    assert any(c.startswith("kb2c_btech_first_year_and_counselling") for c in top3_a1), top3_a1

    # 2. 'pehla saal admission' -> #1
    r_a3 = _search_with_local_vector(
        _local_retriever,
        "B.Tech vich pehla saal admission kiven milda hai?",
        anchor_chunk_id="kb2c_btech_first_year_and_counselling_c0000",
    )
    assert r_a3["results"][0]["chunk_id"].startswith("kb2c_btech_first_year_and_counselling")

    # 3. 'pehle admission layi documents' -> #1
    r_a5 = _search_with_local_vector(
        _local_retriever,
        "GNDEC vich pehle admission layi kehde documents chahide ne?",
        anchor_chunk_id="kb2c_btech_documents_checklist_c0000",
    )
    assert r_a5["results"][0]["chunk_id"].startswith("kb2c_btech_documents_checklist")

    # 4. LEET ranking unaffected
    r_leet = _search_with_local_vector(
        _local_retriever,
        "B.Tech LEET admission da process ki hai?",
        anchor_chunk_id="kb2c_btech_lateral_entry_leet_c0000",
    )
    assert r_leet["results"][0]["chunk_id"].startswith("kb2c_btech_lateral_entry_leet")

    # 5. Future/open-status 2027-28 admission query -> B.Tech admission doc in Top-3
    r_open = _search_with_local_vector(
        _local_retriever,
        "Are GNDEC 2027-28 admissions open?",
        anchor_chunk_id="kb2c_btech_first_year_and_counselling_c0001",
    )
    top3_open = [h["chunk_id"] for h in r_open["results"][:3]]
    assert any(c.startswith("kb2c_btech_first_year_and_counselling") for c in top3_open), top3_open

    # 6. PMS-only deadline -> kb2b_pms_* #1
    r_pms = _search_with_local_vector(
        _local_retriever,
        "GNDEC PMS scholarship application deadline.",
        anchor_chunk_id="kb2b_pms_sc_punjab_gndec_c0001",
    )
    assert r_pms["results"][0]["chunk_id"].startswith("kb2b_pms_")

    # 7. Combined admission and scholarship deadlines -> both in Top-5
    r_comb = _search_with_local_vector(
        _local_retriever,
        "GNDEC admission and scholarship deadlines.",
        anchor_chunk_ids=[
            "kb2c_btech_first_year_and_counselling_c0001",
            "kb2b_pms_sc_punjab_gndec_c0001",
        ],
    )
    top5_comb = [h["chunk_id"] for h in r_comb["results"][:5]]
    assert any(c.startswith("kb2c_btech_first_year_and_counselling") for c in top5_comb), top5_comb
    assert any(c.startswith("kb2b_pms_") for c in top5_comb), top5_comb

    # 8. Out-of-domain rejection
    r_ood = _search_with_local_vector(_local_retriever, "Who won the FIFA World Cup in 2022?")
    assert r_ood["coverage_assessment"]["sufficient"] is False
