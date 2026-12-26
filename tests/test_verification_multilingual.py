"""Task 3F-3B regression tests: academic-year range normalization & Hindi abstention phrases."""

from __future__ import annotations

import asyncio

import pytest

from backend.rag.contracts import (
    GenerationOutput,
    RetrievalOutput,
    VerificationInput,
    VerificationStatus,
)
from backend.rag.verification import _extract_groundable_numbers, verify


def _make_retrieval(docs: list[dict]) -> RetrievalOutput:
    return RetrievalOutput(results=[], combined_documents=docs, metadata={})


def _make_input(
    query: str,
    answer: str,
    docs: list[dict],
    *,
    lang_profile: str = "english",
    requested_lang: str = "en-IN",
    citations: list[dict] | None = None,
) -> VerificationInput:
    return VerificationInput(
        query=query,
        generation_output=GenerationOutput(
            answer=answer,
            citations=citations or [],
            model="test-model",
            tokens_used=0,
            latency_ms=1.0,
            metadata={
                "language_profile": lang_profile,
                "requested_language": requested_lang,
            },
        ),
        retrieval_output=_make_retrieval(docs),
    )


def _admission_fixture_docs() -> list[dict]:
    """Faithful fixture based on active DB admission chunks cited in Task 3F-2 A5."""
    return [
        {
            "chunk_id": "kb2c_btech_first_year_and_counselling_c0000",
            "source_file": "admission_process.json",
            "section": "B.Tech First-Year Admissions",
            "doc_url": "https://admission.gndec.ac.in/",
            "is_confirmed_policy": True,
            "content": (
                "B.Tech (1st Year) admission at GNDEC Ludhiana (branches: CSE, IT, ECE, ME, CE, EE, PE) "
                "follows IKGPTU centralized counselling plus college-level Spot/Direct Counselling. "
                "JEE Main (NTA) is mandatory. 85% Punjab State Quota (70% Rural, 30% Urban, 50% Sikh Minority) "
                "and 15% Other States Quota, plus 5% supernumerary TFW seats."
            ),
        },
        {
            "chunk_id": "kb2c_btech_lateral_entry_leet_c0000",
            "source_file": "admission_process.json",
            "section": "Lateral Entry",
            "doc_url": "https://admission.gndec.ac.in/",
            "is_confirmed_policy": True,
            "content": (
                "Admission to B.Tech 2nd Year Lateral Entry (LEET) 2026: diploma holders with 45% "
                "(40% reserved). Helplines: 9041495448, 8968553073."
            ),
        },
    ]


@pytest.mark.parametrize(
    "span",
    ["2026-27", "2026–27", "2026—27", "2026/27"],
)
def test_academic_year_range_extracts_start_year_without_suffix(span: str) -> None:
    nums = _extract_groundable_numbers(f"Admission session {span} rules")
    assert "2026" in nums
    assert "27" not in nums


def test_non_consecutive_year_hyphen_not_collapsed() -> None:
    nums = _extract_groundable_numbers("Batch 2026-99 example")
    assert "2026" in nums
    assert "99" in nums


@pytest.mark.parametrize("span", ["2026-27", "2026–27", "2026—27", "2026/27"])
def test_grounded_academic_year_range_passes_when_start_year_in_source(span: str) -> None:
    docs = _admission_fixture_docs()
    res = asyncio.run(
        verify(
            _make_input(
                "What is the B.Tech admission process?",
                f"For session {span}, B.Tech 1st year admission requires JEE Main and IKGPTU counselling (85% Punjab, 15% Other States).",
                docs,
                lang_profile="english",
            )
        )
    )
    assert res.status == VerificationStatus.GROUNDED, res.issues
    assert not res.metadata.get("fallback_applied")


def test_unsupported_standalone_2027_still_fails() -> None:
    docs = _admission_fixture_docs()
    res = asyncio.run(
        verify(
            _make_input(
                "When do B.Tech admissions start?",
                "B.Tech admissions start in June 2027 based on JEE Main.",
                docs,
                lang_profile="english",
            )
        )
    )
    assert res.status == VerificationStatus.HALLUCINATED
    assert res.metadata.get("fallback_applied") is True
    assert any("2027" in iss for iss in res.issues)


def test_unsupported_fabricated_fee_still_fails() -> None:
    docs = _admission_fixture_docs()
    res = asyncio.run(
        verify(
            _make_input(
                "What is the B.Tech fee?",
                "The B.Tech first-year fee is ₹99,999 for session 2026-27.",
                docs,
                lang_profile="english",
            )
        )
    )
    assert res.status == VerificationStatus.HALLUCINATED
    assert any("99999" in iss for iss in res.issues)


def test_unsupported_phone_number_still_fails() -> None:
    docs = _admission_fixture_docs()
    res = asyncio.run(
        verify(
            _make_input(
                "What is the admission helpline?",
                "Call the GNDEC admission helpline at 9876543210 for 2026-27.",
                docs,
                lang_profile="english",
            )
        )
    )
    assert res.status == VerificationStatus.HALLUCINATED
    assert any("9876543210" in iss for iss in res.issues)


def test_unsupported_percentage_still_fails() -> None:
    docs = _admission_fixture_docs()
    res = asyncio.run(
        verify(
            _make_input(
                "What is the Punjab quota?",
                "For session 2026-27, 92% of B.Tech seats are reserved for Punjab.",
                docs,
                lang_profile="english",
            )
        )
    )
    assert res.status == VerificationStatus.HALLUCINATED
    assert any("92%" in iss for iss in res.issues)


@pytest.mark.parametrize(
    "text",
    [
        "वर्तमान रिकॉर्ड में पुष्ट जानकारी उपलब्ध नहीं है।",
        "जानकारी उपलब्ध नहीं है।",
        "इस प्रश्न के लिए रिकॉर्ड में पुष्टि नहीं है।",
        "इस बारे में पुष्टि नहीं है।",
    ],
)
def test_hindi_abstention_phrases_recognized(text: str) -> None:
    res = asyncio.run(
        verify(
            _make_input(
                "GNDEC में 2027-28 B.Tech प्रवेश कब शुरू होंगे?",
                text,
                _admission_fixture_docs(),
                lang_profile="hindi",
                requested_lang="hi-IN",
            )
        )
    )
    assert res.status == VerificationStatus.GROUNDED
    assert res.metadata.get("is_abstention") is True


def test_a5_style_hindi_admission_draft_passes_and_is_not_abstention() -> None:
    """Clearly labelled regression fixture (original Task 3F-2 A5 pre-verification draft was not logged)."""
    docs = _admission_fixture_docs()
    answer = (
        "GNDEC में सत्र 2026-27 के लिए B.Tech प्रथम वर्ष में प्रवेश के लिए JEE Main अनिवार्य है। "
        "प्रवेश IKGPTU केंद्रीय काउंसलिंग और Spot काउंसलिंग के माध्यम से होता है। "
        "इसमें 85% पंजाब कोटा (70% ग्रामीण, 30% शहरी, 50% सिख अल्पसंख्यक) और 15% अन्य राज्य कोटा है।"
    )
    res = asyncio.run(
        verify(
            _make_input(
                "B.Tech प्रथम वर्ष में प्रवेश की प्रक्रिया क्या है?",
                answer,
                docs,
                lang_profile="mixed_hindi_english",
                requested_lang="hi-IN",
            )
        )
    )
    assert res.status == VerificationStatus.GROUNDED, res.issues
    assert res.metadata.get("is_abstention") is False
    assert res.metadata.get("fallback_applied") is False


def test_multilingual_punjabi_and_roman_punjabi_year_ranges_and_negatives() -> None:
    docs = _admission_fixture_docs()

    pa_ok = asyncio.run(
        verify(
            _make_input(
                "GNDEC ਵਿੱਚ B.Tech ਦਾਖਲਾ ਪ੍ਰਕਿਰਿਆ ਕੀ ਹੈ?",
                "ਸੈਸ਼ਨ 2026–27 ਲਈ B.Tech ਦਾਖਲਾ JEE Main ਅਤੇ IKGPTU ਕੌਂਸਲਿੰਗ ਰਾਹੀਂ ਹੁੰਦਾ ਹੈ (85% ਪੰਜਾਬ ਕੋਟਾ, 15% ਹੋਰ ਰਾਜ)।",
                docs,
                lang_profile="mixed_gurmukhi_english",
                requested_lang="pa-IN",
            )
        )
    )
    assert pa_ok.status == VerificationStatus.GROUNDED, pa_ok.issues

    pa_bad = asyncio.run(
        verify(
            _make_input(
                "GNDEC ਵਿੱਚ B.Tech ਫੀਸ ਕਿੰਨੀ ਹੈ?",
                "ਸੈਸ਼ਨ 2026–27 ਲਈ ਫੀਸ 99999 ਰੁਪਏ ਹੈ।",
                docs,
                lang_profile="mixed_gurmukhi_english",
                requested_lang="pa-IN",
            )
        )
    )
    assert pa_bad.status == VerificationStatus.HALLUCINATED

    rp_ok = asyncio.run(
        verify(
            _make_input(
                "B.Tech admission process ki hai?",
                "2026-27 session layi B.Tech admission JEE Main te IKGPTU counselling naal hunda hai (85% Punjab quota, 15% other states).",
                docs,
                lang_profile="roman_punjabi",
                requested_lang="pa-Latn",
            )
        )
    )
    assert rp_ok.status == VerificationStatus.GROUNDED, rp_ok.issues

    rp_abst = asyncio.run(
        verify(
            _make_input(
                "2027 admission date ki hai?",
                "Is baare pakki jaankari uplabdh nahi hai.",
                docs,
                lang_profile="roman_punjabi",
                requested_lang="pa-Latn",
            )
        )
    )
    assert rp_abst.status == VerificationStatus.GROUNDED
    assert rp_abst.metadata.get("is_abstention") is True
