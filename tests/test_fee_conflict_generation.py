"""Regression tests for safe, multilingual fee-conflict answer generation."""

from __future__ import annotations

import re

import pytest

from backend.rag import generation, verification
from backend.rag.contracts import (
    GenerationInput,
    RetrievalOutput,
    RetrievalResult,
    RetrievalSource,
    VerificationInput,
    VerificationStatus,
)


def _make_ret_out(query: str, docs: list[dict], *, sufficient: bool = True, reason: str = "") -> RetrievalOutput:
    return RetrievalOutput(
        results=[
            RetrievalResult(
                query=query,
                documents=docs,
                source=RetrievalSource.HYBRID,
                scores=[float(d.get("score", 0.8)) for d in docs],
            )
        ],
        combined_documents=docs,
        total_retrieved=len(docs),
        metadata={
            "coverage_assessment": {"sufficient": sufficient, "reason": reason},
        },
    )


def _legacy_conflict_doc(*, doc_url: str = "", include_note: bool = True) -> dict:
    doc = {
        "chunk_id": "doc_legacy_fee_c0",
        "parent_doc_id": "doc_legacy_fee",
        "original_record_id": "doc_legacy_fee",
        "source_file": "verified_facts.json",
        "category": "Fees",
        "section": "Admissions",
        "source_classification": "curated_official_fact",
        "source_reliability": "verified_official",
        "is_confirmed_policy": False,
        "has_fee_conflict": True,
        "content": "Boys TFW Rs. 84,829, Girls TFW Rs. 30,429 per semester.",
    }
    if doc_url:
        doc["doc_url"] = doc_url
    if include_note:
        doc["fee_conflict_note"] = (
            "Legacy 2024-25 summary (unverified relative to official admission.gndec.ac.in/Fee_Structure.php)."
        )
    return doc


def _no_fee_amount(text: str) -> bool:
    return not re.search(r"\b(?:84[,.]?829|30[,.]?429|67[,.]?929|87[,.]?229|49[,.]?729|47[,.]?329|68[,.]?429|30[,.]?929)\b", text)


@pytest.mark.asyncio
async def test_fee_conflict_english_safe_uncertainty_and_no_debug_leak():
    docs = [_legacy_conflict_doc(doc_url="https://gndec.ac.in/?q=node/572")]
    ret = _make_ret_out("Confirm B.Tech TFW fee", docs, reason="best_dense=0.12, best_bm25=1.4")
    out = await generation.generate(GenerationInput(query="Confirm B.Tech TFW fee", retrieval_output=ret))

    assert out.model == "abstention_fee_conflict_only"
    assert out.metadata["insufficient_information"] is True
    assert "conflict" in out.answer.lower() or "disputed" in out.answer.lower()
    assert "2024-25" in out.answer
    assert "verified_facts.json" in out.answer
    assert "https://admission.gndec.ac.in/Fee_Structure.php" in out.answer
    assert "best_dense" not in out.answer and "best_bm25" not in out.answer
    assert _no_fee_amount(out.answer)
    assert len(out.citations) == 1
    assert out.citations[0]["file_name"] == "verified_facts.json"
    assert out.citations[0]["has_fee_conflict"] is True

    ver = await verification.verify(
        VerificationInput(query="Confirm B.Tech TFW fee", generation_output=out, retrieval_output=ret)
    )
    assert ver.status == VerificationStatus.GROUNDED
    assert ver.metadata["is_abstention"] is True


@pytest.mark.asyncio
async def test_fee_conflict_without_year_in_evidence_does_not_fabricate_year():
    doc = {
        "chunk_id": "doc_unknown_yr_c0",
        "parent_doc_id": "doc_unknown_yr",
        "original_record_id": "doc_unknown_yr",
        "source_file": "external_facts.json",
        "category": "Fees",
        "section": "Fee Summary",
        "source_classification": "curated_official_fact",
        "source_reliability": "verified_official",
        "is_confirmed_policy": False,
        "has_fee_conflict": True,
        "fee_conflict_note": "Disputed fee summary requiring manual verification.",
        "content": "Semester fee summary differs across records.",
    }
    ret = _make_ret_out("What is the semester fee?", [doc])
    out = await generation.generate(GenerationInput(query="What is the semester fee?", retrieval_output=ret))

    assert out.model == "abstention_fee_conflict_only"
    assert "2024-25" not in out.answer
    assert "external_facts.json" in out.answer
    assert "https://admission.gndec.ac.in/Fee_Structure.php" in out.answer
    assert _no_fee_amount(out.answer)


@pytest.mark.asyncio
async def test_fee_conflict_punjabi_and_roman_punjabi_safe_uncertainty():
    docs = [_legacy_conflict_doc()]

    # Punjabi (Gurmukhi)
    q_pa = "ਬੀ.ਟੈਕ TFW ਫੀਸ ਕਿੰਨੀ ਹੈ?"
    ret_pa = _make_ret_out(q_pa, docs)
    out_pa = await generation.generate(GenerationInput(query=q_pa, language="pa-IN", retrieval_output=ret_pa))
    assert out_pa.model == "abstention_fee_conflict_only"
    assert "ਵਿਵਾਦਿਤ" in out_pa.answer
    assert "ਪੁਸ਼ਟ ਜਾਣਕਾਰੀ ਉਪਲਬਧ ਨਹੀਂ" in out_pa.answer
    assert "verified_facts.json" in out_pa.answer
    assert "2024-25" in out_pa.answer
    assert "https://admission.gndec.ac.in/Fee_Structure.php" in out_pa.answer
    assert _no_fee_amount(out_pa.answer)
    assert out_pa.citations[0]["has_fee_conflict"] is True

    # Roman Punjabi
    q_rp = "B.Tech TFW fee kinni hai?"
    ret_rp = _make_ret_out(q_rp, docs)
    out_rp = await generation.generate(GenerationInput(query=q_rp, language="pa-Latn", retrieval_output=ret_rp))
    assert out_rp.model == "abstention_fee_conflict_only"
    assert "conflicting/disputed" in out_rp.answer.lower()
    assert "uplabdh nahi" in out_rp.answer.lower()
    assert "verified_facts.json" in out_rp.answer
    assert "2024-25" in out_rp.answer
    assert "https://admission.gndec.ac.in/Fee_Structure.php" in out_rp.answer
    assert _no_fee_amount(out_rp.answer)
    assert out_rp.citations[0]["has_fee_conflict"] is True

    # Auto language detection for Punjabi (Gurmukhi) & Roman Punjabi
    out_pa_auto = await generation.generate(GenerationInput(query=q_pa, language="auto", retrieval_output=ret_pa))
    assert "ਪੁਸ਼ਟ ਜਾਣਕਾਰੀ ਉਪਲਬਧ ਨਹੀਂ" in out_pa_auto.answer
    out_rp_auto = await generation.generate(GenerationInput(query=q_rp, language="auto", retrieval_output=ret_rp))
    assert "uplabdh nahi" in out_rp_auto.answer.lower()


@pytest.mark.asyncio
async def test_non_conflicting_fee_question_still_calls_llm(monkeypatch):
    captured = {}

    async def fake_llm(prompt, temperature=0.1, settings=None, **kwargs):
        captured["prompt"] = prompt
        return "Per [1: fee_structures.json], B.Tech Semester 1 Day Scholar Total fee is Rs. 68,429."

    monkeypatch.setattr(generation, "call_model_async", fake_llm)
    doc = {
        "chunk_id": "fee_official_c0",
        "parent_doc_id": "fee_official",
        "original_record_id": "fee_official",
        "source_file": "fee_structures.json",
        "category": "Fees",
        "section": "B.Tech Fee Structure",
        "source_classification": "official_fee_document",
        "source_reliability": "verified_official",
        "is_confirmed_policy": True,
        "has_fee_conflict": False,
        "content": "B.Tech Semester 1 Gen (Total): Rs. 68,429.",
    }
    ret = _make_ret_out("What is B.Tech semester 1 fee?", [doc])
    out = await generation.generate(GenerationInput(query="What is B.Tech semester 1 fee?", retrieval_output=ret))

    assert "prompt" in captured
    assert out.metadata["insufficient_information"] is False
    assert "68,429" in out.answer
    assert out.citations[0]["file_name"] == "fee_structures.json"


@pytest.mark.asyncio
async def test_missing_fee_information_produces_clean_abstention():
    ret = _make_ret_out(
        "What is the Aerospace Engineering fee at GNDEC?",
        [],
        sufficient=False,
        reason="best_dense=0.11, best_bm25=0.0",
    )
    out = await generation.generate(
        GenerationInput(query="What is the Aerospace Engineering fee at GNDEC?", retrieval_output=ret)
    )
    assert out.model == "abstention_no_llm"
    assert out.metadata["insufficient_information"] is True
    assert "best_dense" not in out.answer and "best_bm25" not in out.answer
    assert "gndec.ac.in" in out.answer
    assert _no_fee_amount(out.answer)
