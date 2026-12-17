"""Regression tests for Stage Qwen-5 Punjabi language quality and faculty answer hygiene."""

from __future__ import annotations

import pytest

from backend.rag.generation import _language_instruction, build_grounded_prompt
from backend.rag.contracts import GenerationInput, RetrievalOutput


def _sample_faculty_retrieval(query: str, language_profile: str) -> RetrievalOutput:
    doc = {
        "chunk_id": "fac_097b46d1ad4e_c0000",
        "parent_doc_id": "fac_097b46d1ad4e",
        "original_record_id": "fac_097b46d1ad4e",
        "source_file": "faculty.json",
        "question": "Who is Dr. Harpreet Kaur Grewal in the Applied Sciences department at GNDEC?",
        "section": "Applied Sciences",
        "source_classification": "official_faculty_profile",
        "source_reliability": "verified_official",
        "text": (
            "Dr. Harpreet Kaur Grewal — Professor and Head (HOD), Department of Applied Sciences, "
            "Subject: Physics. Employee ID: 10191, Appointment Date: 02-08-2004 (MD26 p.14), "
            "Status: PROBABLE_CURRENT. Official Email: hkgrewal@gndec.ac.in, Phone: 0161-5064529."
        ),
    }
    return RetrievalOutput(
        results=[],
        combined_documents=[doc],
        total_retrieved=1,
        metadata={
            "language_profile": language_profile,
            "query_analysis": {
                "original_query": query,
                "language_profile": language_profile,
            },
            "coverage_assessment": {"sufficient": True, "status": "sufficient"},
        },
    )


def test_language_instructions_punjabi_roman_mixed_and_english():
    gurmukhi = _language_instruction("auto", "punjabi_gurmukhi")
    assert "ਹਨ" in gurmukhi
    assert "ਪੜ੍ਹਾਉਂਦੇ ਹਨ" in gurmukhi
    assert "Gurmukhi" in gurmukhi

    mixed_g = _language_instruction("auto", "mixed_gurmukhi_english")
    assert "ਹਨ" in mixed_g
    assert "natural mixing" in mixed_g

    roman = _language_instruction("auto", "roman_punjabi")
    assert "'Eh'" in roman
    assert "'Ye'" in roman
    assert "'padhaunde han'" in roman

    roman_explicit = _language_instruction("pa-Latn", "english")
    assert "'Eh'" in roman_explicit
    assert "'han'" in roman_explicit

    eng = _language_instruction("auto", "english")
    assert eng == "Respond clearly and directly in simple English."


@pytest.mark.parametrize(
    ("query", "lang_profile"),
    [
        ("Who teaches Physics in GNDEC?", "english"),
        ("Applied Sciences ਵਿੱਚ Physics ਕੌਣ ਪੜ੍ਹਾਉਂਦਾ ਹੈ?", "mixed_gurmukhi_english"),
        ("GNDEC vich Physics kaun padhaunda hai?", "roman_punjabi"),
        ("ਡਾਕਟਰ ਹਰਪ੍ਰੀਤ ਕੌਰ ਕੌਣ ਹੈ?", "punjabi_gurmukhi"),
        ("Harpreet Kaur kaun hai?", "roman_punjabi"),
        ("ECE ਦਾ HOD ਕੌਣ ਹੈ?", "mixed_gurmukhi_english"),
        ("GNDEC ਵਿੱਚ Physics ਕੌਣ teach ਕਰਦਾ ਹੈ?", "mixed_gurmukhi_english"),
    ],
)
def test_faculty_prompt_applies_hygiene_and_language_rules(query: str, lang_profile: str):
    inp = GenerationInput(
        query=query,
        language="auto",
        retrieval_output=_sample_faculty_retrieval(query, lang_profile),
    )
    prompt, citations, meta = build_grounded_prompt(inp)
    assert citations
    assert meta["language_profile"] == lang_profile
    assert "FACULTY PRESENTATION HYGIENE:" in prompt
    assert "Do NOT unnecessarily display internal employee IDs" in prompt
    assert "PROBABLE_CURRENT" in prompt


def test_faculty_prompt_allows_explicit_employee_id_or_appointment_date_request():
    q = "What is Dr. Harpreet Kaur Grewal's employee ID and appointment date?"
    inp = GenerationInput(
        query=q,
        language="auto",
        retrieval_output=_sample_faculty_retrieval(q, "english"),
    )
    prompt, _, _ = build_grounded_prompt(inp)
    assert "FACULTY PRESENTATION HYGIENE:" in prompt
    assert "Include the specifically requested employee ID or appointment date" in prompt
    assert "Do NOT unnecessarily display internal employee IDs" not in prompt
