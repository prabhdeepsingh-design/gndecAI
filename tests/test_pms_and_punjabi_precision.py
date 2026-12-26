"""Task 3F-3E-4 focused deterministic tests for PMS maintenance allowance wording & Punjabi terminology."""

from __future__ import annotations

import asyncio
from unittest.mock import patch

import pytest

from backend.rag import generation
from backend.rag.contracts import GenerationInput, RetrievalOutput


def _pms_retrieval_output() -> RetrievalOutput:
    docs = [
        {
            "chunk_id": "kb2b_pms_sc_punjab_gndec_c0000",
            "source_file": "verified_facts.json",
            "doc_url": "https://gndec.ac.in/sites/default/files/Rev%20PMS%202026-27.pdf",
            "last_updated": "2026-09-03",
            "source_reliability": "verified_official",
            "recency_status": "current",
            "is_confirmed_policy": True,
            "content": (
                "For the 2026–27 session, the revised GNDEC notice identifies eligible Scheduled Caste (SC) students "
                "who are Punjab residents and whose annual parental income from all sources does not exceed ₹2.50 lakh. "
                "As per Government norms, the scheme covers tuition fee and maintenance allowance. "
                "GNDEC's published fee schedule lists a positive PMS payable total; hostel charges remain separate."
            ),
        }
    ]
    return RetrievalOutput(results=[], combined_documents=docs, metadata={})


@pytest.mark.parametrize(
    "query,lang",
    [
        ("Does PMS waive the maintenance allowance?", "en-IN"),
        ("Does PMS cover tuition fee and maintenance allowance?", "en-IN"),
        ("ਕੀ PMS ਵਿੱਚ ਟਿਊਸ਼ਨ ਫੀਸ ਅਤੇ ਮੈਂਟੇਨੈਂਸ ਅਲਾਊਂਸ ਕਵਰ ਹੁੰਦੇ ਹਨ?", "pa-IN"),
        ("Ki PMS naal maintenance allowance cover hunda hai?", "pa-Latn"),
    ],
)
def test_pms_prompt_includes_maintenance_allowance_and_tfw_distinction(query: str, lang: str) -> None:
    prompt, _, _ = generation.build_grounded_prompt(
        GenerationInput(query=query, retrieval_output=_pms_retrieval_output(), language=lang)
    )
    assert "Keep PMS strictly distinct from TFW" in prompt
    assert "NEVER say the maintenance allowance itself is 'waived'" in prompt
    assert "NEVER claim PMS waives all college fees" in prompt


def test_pms_mocked_generation_preserves_distinction() -> None:
    async def _fake_call(prompt, temperature=None, settings=None, telemetry_out=None, max_tokens=None):
        assert "NEVER say the maintenance allowance itself is 'waived'" in prompt
        telemetry_out.update({"model_used": "qwen/qwen3.8-27b", "total_tokens": 50})
        return (
            "No, PMS does not waive the maintenance allowance. As per Government norms, PMS covers tuition fee "
            "and provides maintenance allowance for eligible SC Punjab-resident students (distinct from TFW) [1]."
        )

    inp = GenerationInput(
        query="Does PMS waive the maintenance allowance?",
        retrieval_output=_pms_retrieval_output(),
        language="en-IN",
    )
    with patch.object(generation, "call_model_async", side_effect=_fake_call):
        out = asyncio.run(generation.generate(inp, use_stream_buffer=False))
    assert "does not waive the maintenance allowance" in out.answer.lower()
    assert "distinct from tfw" in out.answer.lower()
    assert out.tokens_used == 50


@pytest.mark.parametrize(
    "lang,profile",
    [
        ("pa-IN", "punjabi_gurmukhi"),
        ("auto", "punjabi_gurmukhi"),
        ("auto", "mixed_gurmukhi_english"),
    ],
)
def test_gurmukhi_language_instruction_specifies_parent_terminology(lang: str, profile: str) -> None:
    instr = generation._language_instruction(lang, profile)
    assert "ਮਾਪੇ" in instr
    assert "ਮਾਤਾ-ਪਿਤਾ" in instr
    assert "ਮਾਤਾ ਜਾਂ ਪਿਤਾ" in instr
    assert "ਕਿਸੇ ਵੱਡੇ" in instr
    assert "never" in instr.lower()


def test_roman_punjabi_instruction_unchanged_and_natural() -> None:
    instr = generation._language_instruction("pa-Latn", "roman_punjabi")
    assert "Roman Punjabi" in instr
    assert "ਕਿਸੇ ਵੱਡੇ" not in instr
