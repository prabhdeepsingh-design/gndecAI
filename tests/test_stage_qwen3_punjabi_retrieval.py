"""Regression tests for Stage Qwen-3 Punjabi, Roman Punjabi, and cross-lingual retrieval fixes."""

from __future__ import annotations

import pytest

from backend.config import get_settings
from backend.embeddings import get_embedding_provider
from backend.hybrid_retriever import BM25_STOPWORDS, HybridRetriever, tokenize_multilingual
from backend.query_normalizer import normalize_query_for_retrieval, transliterate_gurmukhi_word
from backend.sqlite_store import SQLiteDocumentStore


def test_gurmukhi_and_hindi_academic_normalization_preserves_original_query():
    q1 = "GNDEC ਵਿੱਚ ਫਿਜ਼ਿਕਸ ਕੌਣ ਪੜ੍ਹਾਉਂਦਾ ਹੈ?"
    n1 = normalize_query_for_retrieval(q1)
    assert n1["original_query"] == q1
    assert "physics" in n1["bm25_tokens"]
    assert "teaches" in n1["bm25_tokens"]

    q2 = "ਭੌਤਿਕ ਵਿਗਿਆਨ ਵਿਭਾਗ ਦੇ ਅਧਿਆਪਕ ਅਤੇ ਪ੍ਰਿੰਸੀਪਲ ਐਚਓਡੀ"
    n2 = normalize_query_for_retrieval(q2)
    assert n2["original_query"] == q2
    for expected in ("physics", "department", "teacher", "principal", "hod"):
        assert expected in n2["bm25_tokens"]

    q3 = "डॉक्टर शर्मा भौतिक विज्ञान विभाग के अध्यापक और एचओडी"
    n3 = normalize_query_for_retrieval(q3)
    assert n3["original_query"] == q3
    for expected in ("dr", "physics", "department", "teacher", "hod"):
        assert expected in n3["bm25_tokens"]


def test_roman_punjabi_variants_and_safe_proper_name_transliteration():
    q = "GNDEC vich Physics kaun padhaunda hai?"
    n = normalize_query_for_retrieval(q)
    assert n["language_profile"] == "roman_punjabi"
    assert "teaches" in n["bm25_tokens"]

    for variant_q in ("kehra department hai?", "kithon milega syllabus?"):
        nv = normalize_query_for_retrieval(variant_q)
        assert nv["language_profile"] == "roman_punjabi"

    n_name = normalize_query_for_retrieval("ਡਾਕਟਰ ਹਰਪ੍ਰੀਤ ਕੌਰ ਕੌਣ ਹੈ?")
    assert "dr" in n_name["bm25_tokens"]
    assert "harpreet" in n_name["bm25_tokens"]
    assert "kaur" in n_name["bm25_tokens"]
    assert transliterate_gurmukhi_word("ਸ਼ਰਮਾ").startswith("sh")


def test_punjabi_and_roman_punjabi_stopwords_excluded_from_overlap_tokens():
    for sw in ("ਵਿੱਚ", "ਕੌਣ", "ਹੈ", "ਹਨ", "ਦੇ", "ਦਾ", "vich", "kaun", "hai", "ne"):
        assert sw in BM25_STOPWORDS
        assert sw not in tokenize_multilingual(sw)


def test_qwen_vs_gemini_coverage_threshold_calibration():
    sample_hit = [
        {
            "chunk_id": "c1",
            "text": "Dr. Harpreet Kaur Assistant Professor Physics Applied Sciences GNDEC",
            "dense_score": 0.48,
            "bm25_score": 5.0,
            "is_confirmed_policy": True,
            "source_reliability": "verified_official",
            "metadata_alignment": {"status": "not_applicable"},
        }
    ]
    # Qwen allows 0.48 >= 0.45; Gemini legacy rejects 0.48 < 0.54 when overlap < 0.35
    qwen_ok = HybridRetriever._assess_coverage(
        top_hits=sample_hit,
        academic_intent={},
        meaningful_q_tokens={"harpreet", "kaur", "physics", "gndec", "assistant", "professor", "extra1", "extra2", "extra3", "extra4", "extra5", "extra6", "extra7"},
        min_dense_confidence=0.45,
        is_qwen=True,
    )
    assert qwen_ok["sufficient"] is True

    gemini_strict = HybridRetriever._assess_coverage(
        top_hits=sample_hit,
        academic_intent={},
        meaningful_q_tokens={"harpreet", "kaur", "physics", "gndec", "extra1", "extra2", "extra3", "extra4", "extra5", "extra6", "extra7", "extra8", "extra9"},
        min_dense_confidence=0.54,
        is_qwen=False,
    )
    assert gemini_strict["sufficient"] is False

    # Strong BM25 (>= 7.0) passes on Qwen when dense is slightly below 0.45 (>= 0.35)
    strong_bm25_hit = [
        {
            **sample_hit[0],
            "dense_score": 0.38,
            "bm25_score": 9.5,
        }
    ]
    qwen_bm25_ok = HybridRetriever._assess_coverage(
        top_hits=strong_bm25_hit,
        academic_intent={},
        meaningful_q_tokens={"harpreet", "kaur", "gndec", "unknown1"},
        min_dense_confidence=0.45,
        is_qwen=True,
    )
    assert qwen_bm25_ok["sufficient"] is True

    # Unrelated low-dense noise is still rejected even if BM25 spikes
    noise_hit = [
        {
            **sample_hit[0],
            "dense_score": 0.22,
            "bm25_score": 12.0,
        }
    ]
    qwen_noise_rejected = HybridRetriever._assess_coverage(
        top_hits=noise_hit,
        academic_intent={},
        meaningful_q_tokens={"harpreet", "kaur"},
        min_dense_confidence=0.45,
        is_qwen=True,
    )
    assert qwen_noise_rejected["sufficient"] is False


@pytest.fixture(scope="module")
def _live_qwen_retriever():
    settings = get_settings()
    if settings.embedding_provider != "cloudflare" or not settings.cloudflare_api_token:
        pytest.skip("Cloudflare Qwen provider not configured in environment.")
    faiss_path = settings.sample_index_dir / "phase4b_sample.faiss"
    if not faiss_path.exists():
        pytest.skip("Active Qwen FAISS index not found.")

    provider = get_embedding_provider()
    store = SQLiteDocumentStore(settings.sqlite_db_path)
    return HybridRetriever.load_index_bundle(
        settings.sample_index_dir,
        store,
        prefix="phase4b_sample",
        embedding_provider=provider,
        expected_dimension=provider.dimension,
    )


@pytest.mark.parametrize(
    ("query", "expected_prefix"),
    [
        ("Who teaches Physics in GNDEC?", "stageb2_appsc_subj_1_physics"),
        ("Applied Sciences ਵਿੱਚ Physics ਕੌਣ ਪੜ੍ਹਾਉਂਦਾ ਹੈ?", "stageb2_appsc_subj_1_physics"),
        ("GNDEC ਵਿੱਚ ਫਿਜ਼ਿਕਸ ਕੌਣ ਪੜ੍ਹਾਉਂਦਾ ਹੈ?", "stageb2_appsc_subj_1_physics"),
        ("GNDEC vich Physics kaun padhaunda hai?", "stageb2_appsc_subj_1_physics"),
        ("Who is Dr. Harpreet Kaur?", "fac_"),
        ("ਡਾਕਟਰ ਹਰਪ੍ਰੀਤ ਕੌਰ ਕੌਣ ਹੈ?", "fac_"),
        ("Harpreet Kaur kaun hai?", "fac_"),
        ("ECE ਦਾ HOD ਕੌਣ ਹੈ?", "stageb2_hod_unit_04_electronics"),
    ],
)
def test_stage_qwen3_live_multilingual_queries(_live_qwen_retriever: HybridRetriever, query: str, expected_prefix: str):
    res = _live_qwen_retriever.hybrid_search_with_assessment(query, k=5)
    assert res["coverage_assessment"]["sufficient"] is True, res["coverage_assessment"]
    top5_ids = [h["chunk_id"] for h in res["results"][:5]]
    assert any(cid.startswith(expected_prefix) for cid in top5_ids), top5_ids


@pytest.mark.parametrize(
    "ood_query",
    [
        "Who won the FIFA World Cup in 2022?",
        "What is the recipe for butter chicken?",
    ],
)
def test_stage_qwen3_live_unrelated_queries_rejected(_live_qwen_retriever: HybridRetriever, ood_query: str):
    res = _live_qwen_retriever.hybrid_search_with_assessment(ood_query, k=5)
    assert res["coverage_assessment"]["sufficient"] is False
    assert res["coverage_assessment"]["status"] == "insufficient_information"
