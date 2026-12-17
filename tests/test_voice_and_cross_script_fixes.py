"""
Regression tests for voice STT domain prompting, cross-script (Gurmukhi + Hindi + Roman Punjabi)
phonetic query normalization, dense fallback recovery, undated prompt grounding (`Q24`),
and syllabus list repetition/truncation guards (`Q41`-`Q43`).
"""

from __future__ import annotations

import pytest

from backend.hybrid_retriever import BM25_STOPWORDS, HybridRetriever
from backend.query_normalizer import (
    DEVANAGARI_STOPWORDS,
    GURMUKHI_STOPWORDS,
    normalize_query_for_retrieval,
)
from backend.rag.contracts import GenerationInput, RetrievalOutput, RetrievalResult
from backend.rag.generation import _collapse_repetition_loops, build_grounded_prompt
from backend.retriever_runtime import get_hybrid_retriever
from backend.voice import _GNDEC_ASCII_WHISPER_PROMPT, _build_gemini_stt_instruction


def test_voice_stt_prompts_cover_leet_and_academic_acronyms():
    for term in ("LEET", "Lateral Entry", "B.Tech", "IKGPTU", "JEE Main", "CMAT", "TFW", "PMS", "Causmic"):
        assert term in _GNDEC_ASCII_WHISPER_PROMPT

    auto_instr = _build_gemini_stt_instruction("auto")
    pa_instr = _build_gemini_stt_instruction("pa-IN")
    hi_instr = _build_gemini_stt_instruction("hi-IN")
    for instr in (auto_instr, pa_instr, hi_instr):
        assert "LEET" in instr
        assert "B.Tech" in instr
        assert "English Latin script" in instr
    assert "do not mix Devanagari" in auto_instr


@pytest.mark.parametrize(
    "query,expected_tokens,expected_dense_terms",
    [
        (
            "LEET ਦੇ थ्रू एडमिशन ਲੈਣ ਦਾ ਪ੍ਰੋਸੈਸ ਕੀ ਹੈਗਾ?",
            {"leet", "admission", "process"},
            ("LEET", "admission", "process"),
        ),
        (
            "ਲੀਟ ਤੋਂ ਬਾਅਦ ਐਡਮਿਸ਼ਨ ਕਿਵੇਂ ਲਈ ਜਾਵੇ?",
            {"leet", "admission"},
            ("LEET", "admission"),
        ),
        (
            "leet ਰਾਹੀਂ ਬੀਟੈਕ ਵਿੱਚ ਸਿੱਧਾ ਦਾਖਲਾ ਕਿਵੇਂ ਲਿਆ ਸਕੀਏ?",
            {"leet", "btech", "direct", "admission"},
            ("LEET", "B.Tech", "direct", "admission"),
        ),
        (
            "ਲਾਇਬ੍ਰੇਰੀ ਟਾਈਮਿੰਗਜ਼ ਕੀ ਹਨ?",
            {"library", "timings"},
            ("library", "timings"),
        ),
        (
            "ਲਾਈਬ੍ਰੇਰੀ ਟਾਈਮਿੰਗਜ਼ ਕੀ ਹਨ?",
            {"library", "timings"},
            ("library", "timings"),
        ),
        (
            "ਬੱਸ ਪਾਸ ਕਿਵੇਂ ਬਣਦਾ ਹੈ?",
            {"bus", "pass"},
            ("bus", "pass"),
        ),
        (
            "ਕੌਸਮਿਕ ਕਲੱਬ ਕੀ ਹੈਗਾ?",
            {"causmic", "club"},
            ("causmic", "club"),
        ),
        (
            "लीट के थ्रू बीटेक एडमिशन का प्रोसेस क्या है?",
            {"leet", "btech", "admission", "process"},
            ("LEET", "B.Tech", "admission", "process"),
        ),
        (
            "बीटेक फर्स्ट सेमेस्टर की फीस कितनी है?",
            {"btech", "1st", "semester", "fee"},
            ("B.Tech", "1st", "semester", "fee"),
        ),
        (
            "B.Tech admission da prosess ki hai?",
            {"b", "tech", "admission", "process"},
            ("admission", "process"),
        ),
    ],
)
def test_cross_script_and_phonetic_normalization(query, expected_tokens, expected_dense_terms):
    info = normalize_query_for_retrieval(query)
    toks = set(info["bm25_tokens"])
    assert expected_tokens.issubset(toks), f"{query} -> {toks}"
    fb = info["dense_fallback_query"].lower()
    for term in expected_dense_terms:
        assert term.lower() in fb, f"{query} -> dense_fallback_query={info['dense_fallback_query']!r}"


def test_spoken_stopwords_and_gurmukhi_ordinal_scope_extraction():
    for sw in ("ਰਾਹੀਂ", "ਹੈਗਾ", "ਲੈਣ", "ਸਕੀਏ", "ਬਾਅਦ", "ਬਣਦਾ"):
        assert sw in GURMUKHI_STOPWORDS
        assert sw in BM25_STOPWORDS
    for sw in ("थ्रू", "बाद", "बताओ"):
        assert sw in DEVANAGARI_STOPWORDS
        assert sw in BM25_STOPWORDS

    info = normalize_query_for_retrieval("ਸਿਵਲ 7ਵੇਂ ਸੈਮ 2024 ਸਕੀਮ ਦਾ ਸਿਲੇਬਸ ਕੀ ਹੈ?")
    assert "CE" in info["academic_intent"]["departments"]
    assert 7 in info["academic_intent"]["semesters"]


@pytest.mark.integration
@pytest.mark.parametrize(
    "query,expected_prefix",
    [
        ("LEET ਦੇ थ्रू एडमिशन ਲੈਣ ਦਾ ਪ੍ਰੋਸੈਸ ਕੀ ਹੈਗਾ?", "kb2c_btech_lateral_entry_leet"),
        ("ਲੀਟ ਤੋਂ ਬਾਅਦ ਐਡਮਿਸ਼ਨ ਕਿਵੇਂ ਲਈ ਜਾਵੇ?", "kb2c_btech_lateral_entry_leet"),
        ("leet ਰਾਹੀਂ ਬੀਟੈਕ ਵਿੱਚ ਸਿੱਧਾ ਦਾਖਲਾ ਕਿਵੇਂ ਲਿਆ ਸਕੀਏ?", "kb2c_btech_lateral_entry_leet"),
        ("ਲਾਇਬ੍ਰੇਰੀ ਟਾਈਮਿੰਗਜ਼ ਕੀ ਹਨ?", "kb2a_library_timings"),
        ("ਬੱਸ ਪਾਸ ਕਿਵੇਂ ਬਣਦਾ ਹੈ?", "doc_6173ca4fceb1"),
        ("ਕੌਸਮਿਕ ਕਲੱਬ ਕੀ ਹੈਗਾ?", "up_appsc_12ae8e57b837"),
        ("लीट के थ्रू बीटेक एडमिशन का प्रोसेस क्या है?", "kb2c_btech_lateral_entry_leet"),
        ("सीएसई डिपार्टमेंट के एचओडी कौन हैं?", "stageb2_hod_unit_02_computer_science"),
    ],
)
def test_live_hybrid_retrieval_voice_queries_pass(query, expected_prefix):
    retriever = get_hybrid_retriever()
    res = retriever.hybrid_search_with_assessment(query)
    assert res["coverage_assessment"]["sufficient"] is True, res["coverage_assessment"]
    top_ids = [hit.get("chunk_id") or "" for hit in res["results"][:3]]
    assert any(cid.startswith(expected_prefix) for cid in top_ids), top_ids


@pytest.mark.integration
@pytest.mark.parametrize(
    "query",
    [
        "2025 ਦਾ IPL ਕਿਸਨੇ ਜਿੱਤਿਆ?",
        "GNDEC ਕੰਟੀਨ ਵਿੱਚ ਸਮੋਸੇ ਦਾ ਰੇਟ ਕੀ ਹੈ?",
        "Who won the IPL cricket trophy in 2025?",
    ],
)
def test_ood_and_unindexed_gurmukhi_queries_remain_rejected(query):
    retriever = get_hybrid_retriever()
    res = retriever.hybrid_search_with_assessment(query)
    assert res["coverage_assessment"]["sufficient"] is False, res["coverage_assessment"]


def test_generation_prompt_no_undated_year_injection_and_loop_collapse():
    docs = [
        {
            "chunk_id": "doc_1de5358f1a61_c0000",
            "parent_doc_id": "doc_1de5358f1a61",
            "source_file": "verified_facts.json",
            "source_classification": "curated_official_fact",
            "source_reliability": "verified_official",
            "is_confirmed_policy": True,
            "has_fee_conflict": True,
            "content": "PMS-adjusted fee at GNDEC: Boys Rs. 49,729, Girls Rs. 47,329 per semester.",
        }
    ]
    ret = RetrievalOutput(
        results=[RetrievalResult(query="What is PMS eligibility?", documents=docs, source="hybrid")],
        total_retrieved=1,
        metadata={"coverage_assessment": {"sufficient": True}, "query_analysis": normalize_query_for_retrieval("What is PMS eligibility?")},
    )
    prompt, _, _ = build_grounded_prompt(GenerationInput(query="What is PMS eligibility?", retrieval_output=ret))
    assert "2024-25" not in prompt
    assert "SYLLABI & LIST FORMATTING" in prompt

    looped = "1. MCIT-109\n2. Object Oriented Analysis and Analysis and Analysis and Analysis and Analysis and Analysis"
    cleaned = _collapse_repetition_loops(looped)
    assert cleaned.count("and Analysis") == 1
