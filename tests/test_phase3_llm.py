"""
tests/test_phase3_llm.py — Unit & Contract Tests for Groq Cloud LLM Provider
=============================================================================
Tests configuration, model filtering, local-model blocking, streaming empty-choice
safety, and error classification (missing key, invalid key, rate limit, timeout)
without calling external APIs or loading any local AI models.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from openai import APITimeoutError, AuthenticationError, RateLimitError

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.config import load_settings
from backend.llm.llm import (
    LLMAuthError,
    LLMConfigError,
    LLMProviderError,
    LLMRateLimitError,
    LLMTimeoutError,
    _get_model_tiers,
    call_model_async,
    call_model_async_stream,
    clear_llm_runtime_state,
    fetch_groq_chat_models,
)


def _dummy_response(status_code: int) -> httpx.Response:
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    return httpx.Response(status_code=status_code, request=req)


@pytest.fixture(autouse=True)
def reset_llm_state():
    clear_llm_runtime_state()
    yield
    clear_llm_runtime_state()


@pytest.mark.asyncio
async def test_missing_groq_key_raises_config_error(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("MODEL_PROVIDER", "GROQ")
    settings = load_settings(reload_env=False, env_file=None)

    with pytest.raises(LLMConfigError, match="GROQ_API_KEY"):
        await call_model_async("Hello", settings=settings)


@pytest.mark.asyncio
async def test_local_providers_blocked_when_allow_local_models_false(monkeypatch):
    monkeypatch.setenv("ALLOW_LOCAL_MODELS", "false")
    monkeypatch.setenv("MODEL_PROVIDER", "OLLAMA")
    settings = load_settings(reload_env=False, env_file=None)

    with pytest.raises(LLMConfigError, match="ALLOW_LOCAL_MODELS=false"):
        _get_model_tiers(settings)

    monkeypatch.setenv("MODEL_PROVIDER", "MULTI")
    monkeypatch.setenv("PROVIDER_PRIORITY", "OLLAMA,OMNIROUTE")
    settings_multi = load_settings(reload_env=False, env_file=None)
    with pytest.raises(LLMConfigError, match="No cloud LLM provider"):
        _get_model_tiers(settings_multi)


@pytest.mark.asyncio
async def test_nvidia_disabled_in_phase3(monkeypatch):
    monkeypatch.setenv("MODEL_PROVIDER", "MULTI")
    monkeypatch.setenv("PROVIDER_PRIORITY", "GROQ,NVIDIA")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_dummy_test")
    monkeypatch.setenv("NVIDIA_NIM_API_KEY", "nvapi-dummy-test")
    settings = load_settings(reload_env=False, env_file=None)

    tiers = _get_model_tiers(settings)
    assert tiers
    assert all(prov == "GROQ" for prov, _, _ in tiers)


@pytest.mark.asyncio
async def test_fetch_groq_chat_models_filters_audio_and_guard_models():
    class FakeModels:
        async def list(self):
            return SimpleNamespace(
                data=[
                    SimpleNamespace(id="qwen/qwen3.8-27b", active=True),
                    SimpleNamespace(id="openai/gpt-oss-120b", active=True),
                    SimpleNamespace(id="whisper-large-v3", active=True),
                    SimpleNamespace(id="whisper-large-v3-turbo", active=True),
                    SimpleNamespace(id="canopylabs/orpheus-v1-english", active=True),
                    SimpleNamespace(id="meta-llama/llama-prompt-guard-2-86m", active=True),
                    SimpleNamespace(id="openai/gpt-oss-safeguard-20b", active=True),
                ]
            )

    models = await fetch_groq_chat_models(SimpleNamespace(models=FakeModels()))
    assert models == ["qwen/qwen3.8-27b", "openai/gpt-oss-120b"]


@pytest.mark.asyncio
async def test_invalid_key_fails_fast_without_leaking_secret(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_super_secret_must_never_leak")
    monkeypatch.setenv("MODEL_PROVIDER", "GROQ")
    settings = load_settings(reload_env=False, env_file=None)

    calls = 0

    class AuthFailCompletions:
        async def create(self, **kwargs):
            nonlocal calls
            calls += 1
            raise AuthenticationError(
                "Invalid API Key: gsk_super_secret_must_never_leak",
                response=_dummy_response(401),
                body=None,
            )

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=AuthFailCompletions()))
    with pytest.raises(LLMAuthError) as exc_info:
        await call_model_async("Hi", settings=settings, client_override=fake_client)

    assert calls == 1
    assert "gsk_super_secret_must_never_leak" not in str(exc_info.value)


@pytest.mark.asyncio
async def test_rate_limit_and_timeout_classification(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_dummy_test")
    monkeypatch.setenv("GROQ_MODEL", "qwen/qwen3.8-27b")
    monkeypatch.setenv("GROQ_MODEL_PRIORITY", "qwen/qwen3.8-27b")
    settings = load_settings(reload_env=False, env_file=None)

    class RateLimitCompletions:
        async def create(self, **kwargs):
            raise RateLimitError("Rate limit exceeded", response=_dummy_response(429), body=None)

    fake_rl = SimpleNamespace(chat=SimpleNamespace(completions=RateLimitCompletions()))
    with pytest.raises(LLMRateLimitError, match="rate limit"):
        await call_model_async("Hi", settings=settings, client_override=fake_rl)

    clear_llm_runtime_state()

    class TimeoutCompletions:
        async def create(self, **kwargs):
            req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
            raise APITimeoutError(request=req)

    fake_to = SimpleNamespace(chat=SimpleNamespace(completions=TimeoutCompletions()))
    with pytest.raises(LLMTimeoutError, match="timed out"):
        await call_model_async("Hi", settings=settings, client_override=fake_to)


@pytest.mark.asyncio
async def test_streaming_handles_empty_choices_and_no_midstream_mixing(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_dummy_test")
    monkeypatch.setenv("GROQ_MODEL", "qwen/qwen3.8-27b")
    settings = load_settings(reload_env=False, env_file=None)

    async def fake_stream_chunks():
        yield SimpleNamespace(choices=[])  # heartbeat / usage metadata chunk
        yield SimpleNamespace(choices=[SimpleNamespace(delta=None)])
        yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=None))])
        yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Sat Sri "))])
        yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Akal!"))])
        yield SimpleNamespace(choices=[])  # trailing empty choices chunk

    class StreamCompletions:
        async def create(self, **kwargs):
            return fake_stream_chunks()

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=StreamCompletions()))
    collected = []
    async for delta in call_model_async_stream("Greet", settings=settings, client_override=fake_client):
        collected.append(delta)

    assert "".join(collected) == "Sat Sri Akal!"

    # Verify mid-stream crash does NOT concatenate a second model's output
    model_calls = []

    async def broken_midstream():
        yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="partial "))])
        raise APITimeoutError(request=httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions"))

    class BrokenMidstreamCompletions:
        async def create(self, **kwargs):
            model_calls.append(kwargs["model"])
            return broken_midstream()

    fake_broken = SimpleNamespace(chat=SimpleNamespace(completions=BrokenMidstreamCompletions()))
    with pytest.raises(LLMTimeoutError):
        async for _ in call_model_async_stream("Hi", settings=settings, client_override=fake_broken):
            pass
    assert len(model_calls) == 1

    # Verify empty-only stream raises LLMProviderError cleanly
    async def empty_only_stream():
        yield SimpleNamespace(choices=[])

    class EmptyStreamCompletions:
        async def create(self, **kwargs):
            return empty_only_stream()

    fake_empty = SimpleNamespace(chat=SimpleNamespace(completions=EmptyStreamCompletions()))
    with pytest.raises(LLMProviderError):
        async for _ in call_model_async_stream("Hi", settings=settings, client_override=fake_empty):
            pass


def test_no_local_models_imported():
    for prohibited in ("torch", "sentence_transformers", "transformers", "ollama", "whisper"):
        assert prohibited not in sys.modules
