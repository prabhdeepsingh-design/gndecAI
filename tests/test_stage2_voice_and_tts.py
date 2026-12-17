"""
tests/test_stage2_voice_and_tts.py — Stage 2 Multilingual Voice (Gemini STT + TTS & Key Isolation)
==================================================================================================
Verifies:
  - Isolated GEMINI_API_KEY_SECONDARY priority and automatic 429 fallback to primary GEMINI_API_KEY
  - /api/transcribe provider="gemini" and provider="auto" routing + automatic fallback to Groq Whisper
  - /api/tts auth enforcement, input sanitization, Gurmukhi/Hindi/English language routing,
    PCM-to-WAV wrapping, LRU audio caching, and secondary-to-primary failover on 429
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import backend.config as cfg_mod
import backend.voice as voice_mod
from backend.app import app


@pytest.fixture
def voice_env(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-api-key-stage2-123456")
    monkeypatch.setenv("SESSION_SECRET", "test-session-secret-stage2-654321")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_dummy_stage2_key")
    monkeypatch.setenv("GEMINI_API_KEY", "AIza_dummy_primary_key_123456")
    monkeypatch.setenv("GEMINI_API_KEY_SECONDARY", "AIza_dummy_secondary_key_654321")
    monkeypatch.setenv("GEMINI_TTS_BACKUP_API_KEY", "")
    monkeypatch.setenv("FRONTEND_URLS", "http://localhost:5173,http://127.0.0.1:5173")
    monkeypatch.setattr(cfg_mod, "_settings", cfg_mod.load_settings(reload_env=False, env_file=None))
    voice_mod.clear_tts_cache()
    yield
    voice_mod.clear_tts_cache()
    monkeypatch.setattr(cfg_mod, "_settings", None)


def _get_browser_bearer(client: TestClient, phone: str = "guest_stage2") -> str:
    res = client.post(
        "/api/auth/session",
        headers={"Origin": "http://localhost:5173"},
        json={"phone": phone},
    )
    assert res.status_code == 200
    return res.json()["token"]


def _install_fake_genai(monkeypatch, handler):
    calls: list[dict[str, object]] = []

    class FakeModels:
        def __init__(self, api_key: str):
            self._api_key = api_key

        def generate_content(self, **kwargs):
            calls.append({"api_key": self._api_key, **kwargs})
            return handler(self._api_key, kwargs)

    class FakeClient:
        def __init__(self, api_key: str, http_options=None):
            self.api_key = api_key
            self.http_options = http_options
            self.models = FakeModels(api_key)

    fake_google = types.ModuleType("google")
    fake_genai = types.ModuleType("google.genai")
    from google.genai import types as real_types

    fake_genai.Client = FakeClient
    fake_genai.types = real_types
    fake_google.genai = fake_genai

    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)
    return calls


def test_secondary_gemini_key_priority_and_deduplication(voice_env, monkeypatch):
    cfg = cfg_mod.load_settings(reload_env=False, env_file=None)
    assert cfg.gemini_voice_api_keys() == [
        "AIza_dummy_secondary_key_654321",
        "AIza_dummy_primary_key_123456",
    ]

    monkeypatch.setenv("GEMINI_API_KEY_SECONDARY", "")
    cfg_primary_only = cfg_mod.load_settings(reload_env=False, env_file=None)
    assert cfg_primary_only.gemini_voice_api_keys() == ["AIza_dummy_primary_key_123456"]


def test_transcribe_auto_uses_gemini_for_punjabi_and_falls_back_to_groq_on_429(voice_env, monkeypatch):
    def fake_gemini_handler(api_key, kwargs):
        raise RuntimeError("429 RESOURCE_EXHAUSTED")

    genai_calls = _install_fake_genai(monkeypatch, fake_gemini_handler)

    groq_calls: list[dict[str, object]] = []

    class FakeTranscriptions:
        def create(self, **kwargs):
            groq_calls.append(kwargs)
            return types.SimpleNamespace(text="GNDEC ਵਿੱਚ ਫੀਸ ਕਿੰਨੀ ਹੈ?")

    class FakeGroq:
        def __init__(self, api_key: str, timeout: float | None = None, base_url: str | None = None):
            self.audio = types.SimpleNamespace(transcriptions=FakeTranscriptions())

    import groq as real_groq

    fake_groq = types.ModuleType("groq")
    fake_groq.Groq = FakeGroq
    fake_groq.RateLimitError = real_groq.RateLimitError
    fake_groq.APITimeoutError = real_groq.APITimeoutError
    fake_groq.AuthenticationError = real_groq.AuthenticationError
    fake_groq.PermissionDeniedError = real_groq.PermissionDeniedError
    fake_groq.BadRequestError = real_groq.BadRequestError
    fake_groq.APIConnectionError = real_groq.APIConnectionError
    monkeypatch.setitem(sys.modules, "groq", fake_groq)

    client = TestClient(app)
    token = _get_browser_bearer(client, "guest_stt_fb")

    res = client.post(
        "/api/transcribe?phone=guest_stt_fb",
        headers={"Origin": "http://localhost:5173", "Authorization": f"Bearer {token}"},
        data={"language": "pa-IN", "provider": "auto"},
        files={"file": ("voice.webm", b"\x1aE\xdf\xa3audio", "audio/webm;codecs=opus")},
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["text"] == "GNDEC ਵਿੱਚ ਫੀਸ ਕਿੰਨੀ ਹੈ?"
    assert body["provider"] == "groq"
    assert body["model"] == "whisper-large-v3"
    # Secondary key tried first, fell back to primary Gemini key, then fell back to Groq Whisper
    assert [c["api_key"] for c in genai_calls] == [
        "AIza_dummy_secondary_key_654321",
        "AIza_dummy_primary_key_123456",
    ]
    assert len(groq_calls) == 1


def test_tts_auth_sanitization_pcm_to_wav_cache_and_key_failover(voice_env, monkeypatch):
    client = TestClient(app)

    # Unauthenticated request fails closed -> 401
    unauth = client.post("/api/tts", json={"text": "ਸਤਿ ਸ੍ਰੀ ਅਕਾਲ"})
    assert unauth.status_code == 401

    token = _get_browser_bearer(client, "guest_tts_1")

    # Empty text rejected cleanly -> 400
    empty_res = client.post(
        "/api/tts?phone=guest_tts_1",
        headers={"Origin": "http://localhost:5173", "Authorization": f"Bearer {token}"},
        json={"text": "   ", "language": "pa-IN"},
    )
    assert empty_res.status_code == 400

    # Sanitization strips thinking tags, inline citations, and markdown noise
    sanitized = voice_mod.sanitize_text_for_tts(
        "<think>internal note</think> **GNDEC** M.Tech fee is Rs. 50600 [1: fee_structures.json]. https://gndec.ac.in"
    )
    assert "internal note" not in sanitized
    assert "fee_structures.json" not in sanitized
    assert "https://" not in sanitized
    assert "GNDEC" in sanitized and "50600" in sanitized

    # Primary key returns 429 -> automatically fails over to the secondary key which returns raw L16 PCM
    def fake_tts_handler(api_key, kwargs):
        if api_key == "AIza_dummy_primary_key_123456":
            raise RuntimeError("429 quota exhausted")
        speech_cfg = kwargs["config"].speech_config
        assert speech_cfg.language_code == "pa-IN"
        assert speech_cfg.voice_config.prebuilt_voice_config.voice_name == "Kore"
        raw_pcm = b"\x00\x00" * 400
        inline = types.SimpleNamespace(mime_type="audio/L16;rate=24000", data=raw_pcm)
        return types.SimpleNamespace(
            candidates=[types.SimpleNamespace(content=types.SimpleNamespace(parts=[types.SimpleNamespace(inline_data=inline)]))]
        )

    calls = _install_fake_genai(monkeypatch, fake_tts_handler)

    # First synthesis -> cache miss, key failover, wrapped into valid RIFF WAV
    res1 = client.post(
        "/api/tts?phone=guest_tts_1",
        headers={"Origin": "http://localhost:5173", "Authorization": f"Bearer {token}"},
        json={"text": "GNDEC ਵਿੱਚ B.Tech ਦੀ ਫੀਸ [1: fee_structures.json]", "language": "auto"},
    )
    assert res1.status_code == 200, res1.text
    assert res1.headers["content-type"].startswith("audio/wav")
    assert res1.headers["X-TTS-Language"] == "pa-IN"
    assert res1.headers["X-TTS-Cache"] == "miss"
    assert res1.content[:4] == b"RIFF"
    assert [c["api_key"] for c in calls] == [
        "AIza_dummy_primary_key_123456",
        "AIza_dummy_secondary_key_654321",
    ]

    # Replay same text -> served from LRU cache (0 extra Gemini API calls!)
    res2 = client.post(
        "/api/tts?phone=guest_tts_1",
        headers={"Origin": "http://localhost:5173", "Authorization": f"Bearer {token}"},
        json={"text": "GNDEC ਵਿੱਚ B.Tech ਦੀ ਫੀਸ [1: fee_structures.json]", "language": "auto"},
    )
    assert res2.status_code == 200
    assert res2.headers["X-TTS-Cache"] == "hit"
    assert res2.content == res1.content
    assert len(calls) == 2
