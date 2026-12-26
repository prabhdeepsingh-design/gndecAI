"""Stage KB-4F regression tests for multilingual normalization, prompt grounding, and verification fallback."""

from __future__ import annotations

import asyncio
import json
import re
import sqlite3
from pathlib import Path

from rank_bm25 import BM25Okapi

from backend.chunking import detect_fee_conflict_metadata

from backend.hybrid_retriever import tokenize_multilingual
from backend.query_normalizer import (
    GURMUKHI_LEXICON,
    GURMUKHI_STOPWORDS,
    OPEN_STATUS_CUES,
    ROMAN_PUNJABI_MARKERS,
    normalize_query_for_retrieval,
)
from backend.rag.contracts import (
    GenerationInput,
    GenerationOutput,
    RetrievalOutput,
    VerificationInput,
    VerificationStatus,
)
from backend.rag.generation import build_grounded_prompt
from backend.rag.verification import verify


def _sample_retrieval_output(text: str = "GNDEC B.Tech annual tuition fee is Rs. 93,400 as per fee_structures.json.") -> RetrievalOutput:
    return RetrievalOutput(
        results=[],
        combined_documents=[
            {
                "chunk_id": "chunk_1",
                "doc_id": "doc_1",
                "text": text,
                "score": 0.9,
                "metadata": {
                    "source_file": "fee_structures.json",
                    "source_classification": "official_verified",
                    "source_reliability": "high",
                    "section": "Tuition Fee",
                },
            }
        ],
        metadata={},
    )


def test_gurmukhi_scholarship_and_admission_normalization() -> None:
    assert GURMUKHI_LEXICON["ਸਕਾਲਰਸ਼ਿਪ"] == ("scholarship", "pms")
    for tok in ("ਪੰਜਾਬ", "ਪੋਸਟ", "ਮੈਟ੍ਰਿਕ", "ਯੋਗ", "ਸ਼ੁਰੂ", "ਆਮਦਨ"):
        assert tok in GURMUKHI_LEXICON
    assert "ਸ਼ੁਰੂ" in OPEN_STATUS_CUES

    q14 = normalize_query_for_retrieval("ਪੰਜਾਬ ਪੋਸਟ ਮੈਟ੍ਰਿਕ ਸਕਾਲਰਸ਼ਿਪ ਲਈ ਕੌਣ ਯੋਗ ਹੈ?")
    q14_tokens = set(q14["bm25_tokens"])
    assert {"punjab", "post", "matric", "pms", "scholarship", "eligible", "eligibility"}.issubset(q14_tokens)
    assert "tfw" not in q14_tokens
    assert "waiver" not in q14_tokens

    q_income = normalize_query_for_retrieval("ਪੋਸਟ ਮੈਟ੍ਰਿਕ ਸਕਾਲਰਸ਼ਿਪ ਲਈ ਪਰਿਵਾਰ ਦੀ ਆਮਦਨ ਸੀਮਾ ਕਿੰਨੀ ਹੈ?")
    assert {"post", "matric", "pms", "scholarship", "income"}.issubset(set(q_income["bm25_tokens"]))

    q19 = normalize_query_for_retrieval("GNDEC ਵਿੱਚ ਦਾਖਲੇ ਕਦੋਂ ਸ਼ੁਰੂ ਹੋਣਗੇ?")
    q19_tokens = set(q19["bm25_tokens"])
    assert {"admission", "admissions", "open", "start"}.issubset(q19_tokens)
    assert "honage" not in q19_tokens
    assert "ਹੋਣਗੇ" not in tokenize_multilingual("GNDEC ਵਿੱਚ ਦਾਖਲੇ ਕਦੋਂ ਸ਼ੁਰੂ ਹੋਣਗੇ?")


def test_gurmukhi_auxiliary_stopwords_filtered_consistently() -> None:
    aux_words = ("ਹੋ", "ਗਏ", "ਗਈ", "ਰਹੇ", "ਸੀ", "ਹੋਣਗੇ", "ਹੋਵੇਗਾ")
    for w in aux_words:
        assert w in GURMUKHI_STOPWORDS

    tokenized = tokenize_multilingual("ਦਾਖਲੇ ਕਦੋਂ ਸ਼ੁਰੂ ਹੋ ਗਏ ਸੀ ਅਤੇ ਕਦੋਂ ਹੋਣਗੇ ਜਾਂ ਹੋਵੇਗਾ?")
    for w in aux_words:
        assert w not in tokenized
    assert "ਸ਼ੁਰੂ" in tokenized


def test_bm25_retrieval_over_active_corpus_for_q14_and_q19() -> None:
    db_path = Path("data/gndec_assistant.db")
    if not db_path.exists():
        return

    conn = sqlite3.connect(f"file:{db_path.resolve().as_posix()}?mode=ro", uri=True)
    try:
        rows = conn.execute(
            """
            SELECT c.chunk_id, c.parent_doc_id, c.text, c.source_file,
                   c.source_reliability, c.is_archived, c.recency_status,
                   c.doc_url, c.academic_metadata_json, c.section
            FROM chunks c
            """
        ).fetchall()
    finally:
        conn.close()

    bm25 = BM25Okapi([tokenize_multilingual(r[2]) for r in rows])

    def _is_valid_pms_eligibility_chunk(row: tuple) -> bool:
        _, _, text, sf, rel, is_arch, recency, doc_url, acad_raw, section = row
        if rel != "verified_official" or bool(is_arch) or recency != "current":
            return False
        acad = json.loads(acad_raw or "{}")
        if acad.get("fee_conflict"):
            return False
        if (
            detect_fee_conflict_metadata(
                source_file=sf,
                origin_ref=str(doc_url or sf),
                question="",
                answer=text,
                section=str(section or ""),
            )
            is not None
        ):
            return False
        low = text.lower()
        mentions_pms = "post matric" in low or "post-matric" in low or "pms" in low
        mentions_sc = bool(re.search(r"\bsc\b|scheduled\s+caste", low))
        mentions_income_limit = "income" in low and bool(re.search(r"\b2\.50?\s*lakh", low))
        return mentions_pms and mentions_sc and mentions_income_limit

    q14 = normalize_query_for_retrieval("ਪੰਜਾਬ ਪੋਸਟ ਮੈਟ੍ਰਿਕ ਸਕਾਲਰਸ਼ਿਪ ਲਈ ਕੌਣ ਯੋਗ ਹੈ?")
    q14_scores = bm25.get_scores(q14["bm25_tokens"])
    q14_top = sorted(range(len(rows)), key=lambda i: q14_scores[i], reverse=True)[:5]
    assert any(_is_valid_pms_eligibility_chunk(rows[i]) for i in q14_top[:3])

    q19 = normalize_query_for_retrieval("GNDEC ਵਿੱਚ ਦਾਖਲੇ ਕਦੋਂ ਸ਼ੁਰੂ ਹੋਣਗੇ?")
    q19_scores = bm25.get_scores(q19["bm25_tokens"])
    q19_top = sorted(range(len(rows)), key=lambda i: q19_scores[i], reverse=True)[:5]
    assert any(
        "kb2c_btech_first_year_and_counselling" in rows[i][1].lower()
        and rows[i][3].lower() == "admission_process.json"
        for i in q19_top[:3]
    )


def test_roman_punjabi_detection_and_english_protection() -> None:
    for marker in ("kadon", "kado", "honge", "hoga", "kehriyan", "ne", "shuru"):
        assert marker in ROMAN_PUNJABI_MARKERS

    roman_queries = [
        "GNDEC vich 2027-28 admissions kadon shuru honge?",
        "M.Tech admission layi GATE zaroori hai ya non-GATE vi chalda hai?",
        "B.Tech admission layi kehriyan documents chahide ne?",
        "2027 admissions kado start honge?",
        "Scholarship kab shuru hoga aur kado miluga?",
    ]
    for q in roman_queries:
        info = normalize_query_for_retrieval(q)
        assert info["language_profile"] in {"roman_punjabi", "mixed_roman_punjabi_english"}, q

    english_queries = [
        "When do GNDEC B.Tech admissions open for 2027-28?",
        "What is the fee structure for B.Tech first year?",
        "Who is eligible for the Post Matric Scholarship?",
        "Tell me about hostel facilities in GNDEC.",
        "When does the next semester start?",
    ]
    for q in english_queries:
        info = normalize_query_for_retrieval(q)
        assert info["language_profile"] == "english", q


def test_generation_prompt_gurmukhi_conciseness_and_numerical_grounding() -> None:
    ret = _sample_retrieval_output()

    pa_prompt, _, pa_meta = build_grounded_prompt(
        GenerationInput(
            query="ਪੰਜਾਬ ਪੋਸਟ ਮੈਟ੍ਰਿਕ ਸਕਾਲਰਸ਼ਿਪ ਲਈ ਕੌਣ ਯੋਗ ਹੈ?",
            retrieval_output=ret,
            language="pa-IN",
        )
    )
    assert "6-8 short bullet points" in pa_prompt
    assert "finish with a complete sentence" in pa_prompt
    assert "NUMERICAL & COMPARISON GROUNDING" in pa_prompt
    assert "NEVER compute differences mentally" in pa_prompt
    assert pa_meta["requested_language"] == "pa-IN"

    roman_prompt, _, roman_meta = build_grounded_prompt(
        GenerationInput(
            query="GNDEC vich B.Tech fee kinni hai?",
            retrieval_output=ret,
            language="pa-Latn",
        )
    )
    assert "NUMERICAL & COMPARISON GROUNDING" in roman_prompt
    assert roman_meta["requested_language"] == "pa-Latn"


def test_verification_fallback_respects_requested_language_and_rejects_hallucinations() -> None:
    ret = _sample_retrieval_output()

    # 1. Explicit Roman Punjabi requested_language overrides English language_profile on fallback
    res_roman = asyncio.run(
        verify(
            VerificationInput(
                query="GNDEC vich fee kinni hai?",
                generation_output=GenerationOutput(
                    answer="The fabricated fee is Rs. 555,000 at fake@example.com.",
                    metadata={"language_profile": "english", "requested_language": "pa-Latn"},
                ),
                retrieval_output=ret,
            )
        )
    )
    assert res_roman.status in {VerificationStatus.HALLUCINATED, VerificationStatus.UNGROUNDED}
    assert "Is sawal baare maujooda GNDEC records vich pakki jankari uplabdh nahi hai" in res_roman.metadata["verified_answer"]

    # 2. Explicit Gurmukhi requested_language overrides English language_profile on empty output
    res_pa = asyncio.run(
        verify(
            VerificationInput(
                query="ਫੀਸ ਕਿੰਨੀ ਹੈ?",
                generation_output=GenerationOutput(
                    answer="",
                    metadata={"language_profile": "english", "requested_language": "pa-IN"},
                ),
                retrieval_output=ret,
            )
        )
    )
    assert res_pa.status == VerificationStatus.UNGROUNDED
    assert "ਮੌਜੂਦਾ GNDEC ਗਿਆਨ ਭੰਡਾਰ ਵਿੱਚ" in res_pa.metadata["verified_answer"]

    # 3. Explicit English requested_language produces English fallback
    res_en = asyncio.run(
        verify(
            VerificationInput(
                query="What is the fee?",
                generation_output=GenerationOutput(
                    answer="",
                    metadata={"language_profile": "roman_punjabi", "requested_language": "en-IN"},
                ),
                retrieval_output=ret,
            )
        )
    )
    assert res_en.status == VerificationStatus.UNGROUNDED
    assert "I do not have confirmed information" in res_en.metadata["verified_answer"]

    # 4. Backward compatibility when requested_language is omitted
    res_legacy = asyncio.run(
        verify(
            VerificationInput(
                query="ਫੀਸ ਕਿੰਨੀ ਹੈ?",
                generation_output=GenerationOutput(
                    answer="",
                    metadata={"language_profile": "punjabi_gurmukhi"},
                ),
                retrieval_output=ret,
            )
        )
    )
    assert res_legacy.status == VerificationStatus.UNGROUNDED
    assert "ਮੌਜੂਦਾ GNDEC ਗਿਆਨ ਭੰਡਾਰ ਵਿੱਚ" in res_legacy.metadata["verified_answer"]
