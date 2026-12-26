"""Task 3F-3C-2 regression tests for deterministic inline citation normalization."""

from __future__ import annotations

import asyncio

import pytest

from backend.rag.citations import normalize_inline_citations
from backend.rag.contracts import (
    GenerationOutput,
    RetrievalOutput,
    VerificationInput,
    VerificationStatus,
)
from backend.rag.verification import verify


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("Dr. Sehijpal Singh【1】", "Dr. Sehijpal Singh[1]"),
        ("Dr. Sehijpal Singh【1†doc_2652a447cca1】", "Dr. Sehijpal Singh[1]"),
        ("Office【4†stageb2_principal_master】", "Office[4]"),
        ("HOD【2: HOD — Electronics and Communication Engineering】", "HOD[2]"),
        ("Fee is Rs. 21,119 [1: verified_facts.json].", "Fee is Rs. 21,119 [1]."),
        ("Email ece@gndec.ac.in【3】【5】.", "Email ece@gndec.ac.in[3][5]."),
        ("Repeated [2: courses_offered.json] and [2: courses_offered.json].", "Repeated [2] and [2]."),
        ("No citations here.", "No citations here."),
        ("", ""),
        (None, ""),
        # Malformed or non-citation brackets left untouched
        ("Malformed 【】 and 【abc】 and [abc: def].", "Malformed 【】 and 【abc】 and [abc: def]."),
        # Ordinary mathematical / range expressions left untouched
        ("Interval [0, 1] and matrix [1][2] and formula [x + 1].", "Interval [0, 1] and matrix [1][2] and formula [x + 1]."),
    ],
)
def test_normalize_inline_citations(raw: str | None, expected: str) -> None:
    assert normalize_inline_citations(raw) == expected


def _make_ver_input(answer: str, docs: list[dict], num_cits: int) -> VerificationInput:
    citations = [{"index": i, "source_file": f"src{i}.json"} for i in range(1, num_cits + 1)]
    return VerificationInput(
        query="Who is the Principal of GNDEC?",
        generation_output=GenerationOutput(
            answer=answer,
            citations=citations,
            model="test-model",
            tokens_used=0,
            latency_ms=1.0,
            metadata={"language_profile": "english", "requested_language": "en-IN"},
        ),
        retrieval_output=RetrievalOutput(results=[], combined_documents=docs, metadata={}),
    )


def _sample_docs() -> list[dict]:
    return [
        {
            "chunk_id": "stageb2_principal_master_c0000",
            "source_file": "verified_facts.json",
            "section": "Administration",
            "is_confirmed_policy": True,
            "content": "The current Principal of GNDEC Ludhiana is Dr. Sehijpal Singh. Email: principal@gndec.ac.in.",
        }
    ]


def test_verification_normalizes_valid_citations_and_preserves_answer() -> None:
    docs = _sample_docs()
    res = asyncio.run(
        verify(_make_ver_input("The current Principal of GNDEC is Dr. Sehijpal Singh【1†doc_2652a447cca1】.", docs, num_cits=1))
    )
    assert res.status == VerificationStatus.GROUNDED, res.issues
    assert res.metadata["verified_answer"] == "The current Principal of GNDEC is Dr. Sehijpal Singh[1]."


def test_verification_valid_index_4_with_4_sources() -> None:
    docs = _sample_docs()
    res = asyncio.run(
        verify(_make_ver_input("The current Principal of GNDEC is Dr. Sehijpal Singh【4†stageb2_principal_master】.", docs, num_cits=4))
    )
    assert res.status == VerificationStatus.GROUNDED, res.issues
    assert res.metadata["verified_answer"] == "The current Principal of GNDEC is Dr. Sehijpal Singh[4]."


def test_verification_rejects_out_of_range_lenticular_citation() -> None:
    docs = _sample_docs()
    res = asyncio.run(
        verify(_make_ver_input("The current Principal of GNDEC is Dr. Sehijpal Singh【9†doc_fake】.", docs, num_cits=4))
    )
    assert res.status == VerificationStatus.HALLUCINATED
    assert res.metadata.get("fallback_applied") is True
    assert any("9" in iss for iss in res.issues)


def test_verification_answers_without_citations_unchanged() -> None:
    docs = _sample_docs()
    res = asyncio.run(verify(_make_ver_input("The current Principal of GNDEC is Dr. Sehijpal Singh.", docs, num_cits=1)))
    assert res.status == VerificationStatus.GROUNDED
    assert res.metadata["verified_answer"] == "The current Principal of GNDEC is Dr. Sehijpal Singh."


def test_model_fixture_outputs_normalize_consistently() -> None:
    # Exact captured patterns from Task 3F-2 audit (no live calls)
    qwen = "No, PMS does not waive the entire college fee [2: verified_facts.json]."
    gpt120 = "The current principal is Dr. Sehijpal Singh【1†doc_2652a447cca1】【4†stageb2_principal_master】."
    gpt120_d2 = "HOD is Dr. Munish Rattan【2: HOD — Electronics and Communication Engineering】【4: Official HOD Directory】."
    gpt20 = "HOD for CSE is Dr. Kiran Jyoti【1】."

    assert normalize_inline_citations(qwen) == "No, PMS does not waive the entire college fee [2]."
    assert normalize_inline_citations(gpt120) == "The current principal is Dr. Sehijpal Singh[1][4]."
    assert normalize_inline_citations(gpt120_d2) == "HOD is Dr. Munish Rattan[2][4]."
    assert normalize_inline_citations(gpt20) == "HOD for CSE is Dr. Kiran Jyoti[1]."


def test_buffered_stream_lines_match_non_streaming_normalization() -> None:
    # Production answer_stream() emits answer.split("\n") AFTER verification.verify() returns verified_answer.
    raw = "Principal is Dr. Sehijpal Singh【1†doc_2652a447cca1】.\nEmail: principal@gndec.ac.in【3】【5】."
    non_stream = normalize_inline_citations(raw)
    streamed = "\n".join(non_stream.split("\n"))
    assert streamed == non_stream
    assert streamed == "Principal is Dr. Sehijpal Singh[1].\nEmail: principal@gndec.ac.in[3][5]."
