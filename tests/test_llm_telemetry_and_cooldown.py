"""Task 3F-3E-2 mocked tests for Groq token telemetry, per-key cooldown isolation, and thread safety."""

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from backend.config import get_settings
from backend.llm import llm
from backend.rag.contracts import GenerationInput, RetrievalOutput
from backend.rag import generation


def _setup_settings():
    return get_settings(reload=False)


def _mock_completion(text: str, *, prompt_tokens=None, completion_tokens=None, total_tokens=None, usage_missing=False):
    msg = SimpleNamespace(content=text)
    choice = SimpleNamespace(message=msg)
    if usage_missing:
        return SimpleNamespace(choices=[choice])
    usage = SimpleNamespace(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
    )
    return SimpleNamespace(choices=[choice], usage=usage)


def _mock_stream(chunks):
    async def _gen():
        for c in chunks:
            yield c
    return _gen()


def test_sync_primary_token_usage_propagated() -> None:
    llm.clear_llm_runtime_state()
    client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=AsyncMock(
                    return_value=_mock_completion("Hello GNDEC", prompt_tokens=100, completion_tokens=23, total_tokens=123)
                )
            )
        )
    )
    telemetry: dict = {}
    out = asyncio.run(
        llm.call_model_async("test prompt", settings=_setup_settings(), client_override=client, telemetry_out=telemetry)
    )
    assert out == "Hello GNDEC"
    assert telemetry["total_tokens"] == 123
    assert telemetry["prompt_tokens"] == 100
    assert telemetry["completion_tokens"] == 23
    assert telemetry["failover_used"] is False


def test_sync_missing_and_null_usage_default_to_zero() -> None:
    llm.clear_llm_runtime_state()
    for comp in (
        _mock_completion("No usage", usage_missing=True),
        _mock_completion("Null usage", prompt_tokens=None, completion_tokens=None, total_tokens=None),
    ):
        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock(return_value=comp)))
        )
        telemetry: dict = {}
        asyncio.run(
            llm.call_model_async("test prompt", settings=_setup_settings(), client_override=client, telemetry_out=telemetry)
        )
        assert telemetry["total_tokens"] == 0
        assert telemetry["prompt_tokens"] == 0
        assert telemetry["completion_tokens"] == 0


def test_sync_fallback_preserves_usage_and_clears_stale_usage() -> None:
    llm.clear_llm_runtime_state()
    cfg = _setup_settings()

    class _RateLimit429(Exception):
        status_code = 429

    create_mock = AsyncMock(
        side_effect=[
            _RateLimit429("rate limit reached"),
            _mock_completion("Fallback ok", prompt_tokens=40, completion_tokens=15, total_tokens=55),
        ]
    )
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create_mock)))
    telemetry: dict = {"total_tokens": 999, "prompt_tokens": 999, "completion_tokens": 999}
    out = asyncio.run(
        llm.call_model_async("test prompt", settings=cfg, client_override=client, telemetry_out=telemetry)
    )
    assert out == "Fallback ok"
    assert telemetry["failover_used"] is True
    assert len(telemetry["attempted_models"]) == 2
    assert telemetry["total_tokens"] == 55
    assert telemetry["prompt_tokens"] == 40
    assert telemetry["completion_tokens"] == 15


def test_stream_captures_usage_only_final_chunk() -> None:
    llm.clear_llm_runtime_state()
    chunks = [
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Hello "))], usage=None),
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="GNDEC"))], usage=None),
        SimpleNamespace(
            choices=[],
            usage=SimpleNamespace(prompt_tokens=60, completion_tokens=12, total_tokens=72),
        ),
    ]
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock(return_value=_mock_stream(chunks))))
    )
    telemetry: dict = {}

    async def _run():
        parts = []
        async for d in llm.call_model_async_stream(
            "test prompt", settings=_setup_settings(), client_override=client, telemetry_out=telemetry
        ):
            parts.append(d)
        return "".join(parts)

    assert asyncio.run(_run()) == "Hello GNDEC"
    assert telemetry["total_tokens"] == 72
    assert telemetry["prompt_tokens"] == 60
    assert telemetry["completion_tokens"] == 12


def test_stream_without_usage_completes_cleanly() -> None:
    llm.clear_llm_runtime_state()
    chunks = [
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Ok"))]),
    ]
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock(return_value=_mock_stream(chunks))))
    )
    telemetry: dict = {}

    async def _run():
        return "".join([d async for d in llm.call_model_async_stream("p", settings=_setup_settings(), client_override=client, telemetry_out=telemetry)])

    assert asyncio.run(_run()) == "Ok"
    assert telemetry["total_tokens"] == 0


def test_generation_output_uses_telemetry_total_tokens() -> None:
    async def _fake_call(prompt, temperature=None, settings=None, telemetry_out=None, max_tokens=None):
        telemetry_out.update({
            "configured_model": "qwen/qwen3.8-27b",
            "provider_used": "GROQ",
            "model_used": "openai/gpt-oss-120b",
            "failover_used": True,
            "attempted_models": ["qwen/qwen3.8-27b", "openai/gpt-oss-120b"],
            "prompt_tokens": 80,
            "completion_tokens": 43,
            "total_tokens": 123,
        })
        return "Dr. Sehijpal Singh is the Principal [1]."

    docs = [{
        "chunk_id": "stageb2_principal_master_c0000",
        "source_file": "verified_facts.json",
        "content": "Current Principal of GNDEC: Dr. Sehijpal Singh.",
        "is_confirmed_policy": True,
        "source_reliability": "verified_official",
        "recency_status": "current",
    }]
    inp = GenerationInput(
        query="Who is the Principal?",
        retrieval_output=RetrievalOutput(results=[], combined_documents=docs, metadata={}),
        language="en-IN",
    )
    with patch.object(generation, "call_model_async", side_effect=_fake_call):
        out = asyncio.run(generation.generate(inp, use_stream_buffer=False))
    assert out.tokens_used == 123
    assert out.metadata["prompt_tokens"] == 80
    assert out.metadata["completion_tokens"] == 43
    assert out.metadata["total_tokens"] == 123
    assert out.metadata["failover_used"] is True


def test_per_key_cooldown_isolation_and_failure_counts() -> None:
    llm.clear_llm_runtime_state()
    llm._mark_model_cooldown("qwen/qwen3.8-27b", 60.0, provider="GROQ", key_slot=0)

    # Model A / key 0 is on cooldown
    assert llm._is_model_on_cooldown("qwen/qwen3.8-27b", provider="GROQ", key_slot=0) is True
    # Model A / key 1 remains eligible
    assert llm._is_model_on_cooldown("qwen/qwen3.8-27b", provider="GROQ", key_slot=1) is False
    # Model B / key 0 remains eligible
    assert llm._is_model_on_cooldown("openai/gpt-oss-120b", provider="GROQ", key_slot=0) is False

    # Failure counts are isolated per (provider, key_slot, model_name)
    llm._record_model_failure("openai/gpt-oss-120b", 60.0, provider="GROQ", key_slot=0)
    llm._record_model_failure("openai/gpt-oss-120b", 60.0, provider="GROQ", key_slot=0)
    assert llm._is_model_on_cooldown("openai/gpt-oss-120b", provider="GROQ", key_slot=0) is False
    assert llm._is_model_on_cooldown("openai/gpt-oss-120b", provider="GROQ", key_slot=1) is False
    llm._record_model_failure("openai/gpt-oss-120b", 60.0, provider="GROQ", key_slot=0)
    assert llm._is_model_on_cooldown("openai/gpt-oss-120b", provider="GROQ", key_slot=0) is True
    assert llm._is_model_on_cooldown("openai/gpt-oss-120b", provider="GROQ", key_slot=1) is False


def test_concurrent_cooldown_updates_are_thread_safe() -> None:
    llm.clear_llm_runtime_state()
    errors: list[Exception] = []

    def _worker(slot: int):
        try:
            for _ in range(50):
                llm._record_model_failure("openai/gpt-oss-20b", 30.0, provider="GROQ", key_slot=slot)
                _ = llm._is_model_on_cooldown("openai/gpt-oss-20b", provider="GROQ", key_slot=slot)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i % 4,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    for slot in range(4):
        assert llm._is_model_on_cooldown("openai/gpt-oss-20b", provider="GROQ", key_slot=slot) is True
