"""
tests/test_tts_backup_key_fallback.py

Stage 2.6.1 — Gemini TTS backup-key fallback (mocked, no live API calls).

Verifies:
  1. Primary key succeeds -> backup is never called.
  2. Primary returns 429 -> backup key succeeds on the second attempt.
  3. Primary returns 503 -> backup key succeeds (transient provider error).
  4. Both keys fail -> safe error returned, no infinite retry loop.
  5. Backup key missing -> primary works normally.
  6. Invalid primary credentials (401) -> NO fallback to backup.
  7. Returned audio remains 24 kHz / 16-bit / mono WAV regardless of which key succeeded.
  8. No credentials appear in captured log output.
"""

from __future__ import annotations

import logging
import sys
import types
import wave
import io
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import backend.config as cfg_mod
import backend.voice as voice_mod


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

PRIMARY_KEY = "AIza_dummy_primary_key_123456"
BACKUP_KEY = "AIza_dummy_backup_key_654321"
SECONDARY_KEY = "AIza_dummy_secondary_key_abcdef"


def _make_pcm_wav(text: str = "hello") -> bytes:
    """Generate a minimal valid 24 kHz / 16-bit / mono PCM WAV for tests."""
    pcm = (b"\x00\x01" * (24000 // 10))  # 0.1 s silence
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(pcm)
    return buf.getvalue()


def _fake_genai_client_factory(call_log: list[dict], handlers: dict):
    """Return a callable that mimics google.genai.Client(...) for mocked tests."""

    def _factory(api_key: str, timeout_sec: float = 60.0, http_options=None):
        call_log.append({"api_key": api_key})
        handler = handlers[api_key]

        class _Models:
            def generate_content(self, model=None, contents=None, config=None):
                return handler(model=model, contents=contents, config=config)

        return types.SimpleNamespace(models=_Models())

    return _factory


def _install_fake_genai(monkeypatch, handlers: dict) -> list[dict]:
    """Patch backend.voice._build_gemini_v1beta_client with a recording fake."""
    call_log: list[dict] = []
    monkeypatch.setattr(
        voice_mod,
        "_build_gemini_v1beta_client",
        _fake_genai_client_factory(call_log, handlers),
    )
    return call_log


def _raise(status_code: int):
    """Build a fake provider exception carrying an HTTP status code.

    `_extract_gemini_status_code` reads `.code` or `.status_code`, so both are set.
    """
    class _Err(Exception):
        def __init__(self):
            self.code = status_code
            self.status_code = status_code
            super().__init__(f"fake http {status_code}")
    return _Err


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def tts_env(monkeypatch):
    """Provide deterministic test credentials without touching the real .env."""
    monkeypatch.setenv("API_KEY", "test-api-key-stage26-123456")
    monkeypatch.setenv("SESSION_SECRET", "test-session-secret-stage26-654321")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_dummy_stage26_key")
    monkeypatch.setenv("GEMINI_API_KEY", PRIMARY_KEY)
    monkeypatch.setenv("GEMINI_TTS_BACKUP_API_KEY", BACKUP_KEY)
    monkeypatch.setenv("GEMINI_API_KEY_SECONDARY", SECONDARY_KEY)
    monkeypatch.setenv("FRONTEND_URLS", "http://localhost:5173")
    monkeypatch.setattr(
        cfg_mod,
        "_settings",
        cfg_mod.load_settings(reload_env=False, env_file=None),
    )
    voice_mod.clear_tts_cache()
    yield
    voice_mod.clear_tts_cache()
    monkeypatch.setattr(cfg_mod, "_settings", None)


def _cfg():
    return cfg_mod.get_settings()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_key_order_includes_backup_after_primary(tts_env):
    keys = _cfg().gemini_tts_api_keys()
    assert keys[0] == PRIMARY_KEY, "primary must be first for TTS"
    assert keys[1] == BACKUP_KEY, "backup must be second"
    assert keys[2] == SECONDARY_KEY, "secondary kept as last-resort fallback"


def test_stt_key_order_unchanged(tts_env):
    """STT must keep the original secondary-first voice-isolation ordering."""
    keys = _cfg().gemini_voice_api_keys()
    assert keys[0] == SECONDARY_KEY, "STT secondary must remain first"
    assert keys[1] == PRIMARY_KEY, "STT primary stays as fallback"
    assert BACKUP_KEY not in keys, "backup key is TTS-only, not added to STT chain"


def test_primary_succeeds_backup_not_called(monkeypatch, tts_env):
    wav = _make_pcm_wav()
    handlers = {
        PRIMARY_KEY: lambda **kw: types.SimpleNamespace(candidates=[]),  # placeholder
    }

    # Build a real response object
    def primary_handler(model=None, contents=None, config=None):
        return types.SimpleNamespace(
            candidates=[
                types.SimpleNamespace(
                    content=types.SimpleNamespace(
                        parts=[
                            types.SimpleNamespace(
                                inline_data=types.SimpleNamespace(
                                    data=wav, mime_type="audio/wav"
                                )
                            )
                        ]
                    )
                )
            ]
        )

    handlers[PRIMARY_KEY] = primary_handler
    calls = _install_fake_genai(monkeypatch, handlers)

    result = voice_mod.synthesize_speech_sync(cfg=_cfg(), text="hello", language="en")
    assert result["audio_bytes"].startswith(b"RIFF")
    assert len(calls) == 1
    assert calls[0]["api_key"] == PRIMARY_KEY


def test_primary_429_triggers_backup(monkeypatch, tts_env):
    wav = _make_pcm_wav()
    rate_err = _raise(429)

    def primary_handler(**kw):
        raise rate_err()

    def backup_handler(**kw):
        return types.SimpleNamespace(
            candidates=[
                types.SimpleNamespace(
                    content=types.SimpleNamespace(
                        parts=[
                            types.SimpleNamespace(
                                inline_data=types.SimpleNamespace(
                                    data=wav, mime_type="audio/wav"
                                )
                            )
                        ]
                    )
                )
            ]
        )

    calls = _install_fake_genai(
        monkeypatch,
        {PRIMARY_KEY: primary_handler, BACKUP_KEY: backup_handler},
    )

    result = voice_mod.synthesize_speech_sync(cfg=_cfg(), text="hello", language="en")
    assert result["audio_bytes"].startswith(b"RIFF")
    assert [c["api_key"] for c in calls] == [PRIMARY_KEY, BACKUP_KEY]


def test_primary_503_triggers_backup(monkeypatch, tts_env):
    wav = _make_pcm_wav()
    svc_err = _raise(503)

    def primary_handler(**kw):
        raise svc_err()

    def backup_handler(**kw):
        return types.SimpleNamespace(
            candidates=[
                types.SimpleNamespace(
                    content=types.SimpleNamespace(
                        parts=[
                            types.SimpleNamespace(
                                inline_data=types.SimpleNamespace(
                                    data=wav, mime_type="audio/wav"
                                )
                            )
                        ]
                    )
                )
            ]
        )

    calls = _install_fake_genai(
        monkeypatch,
        {PRIMARY_KEY: primary_handler, BACKUP_KEY: backup_handler},
    )

    result = voice_mod.synthesize_speech_sync(cfg=_cfg(), text="hello", language="en")
    assert result["audio_bytes"].startswith(b"RIFF")
    assert [c["api_key"] for c in calls] == [PRIMARY_KEY, BACKUP_KEY]


def test_both_keys_fail_returns_safe_error(monkeypatch, tts_env):
    rate_err = _raise(429)

    def always_fail(**kw):
        raise rate_err()

    calls = _install_fake_genai(
        monkeypatch,
        {PRIMARY_KEY: always_fail, BACKUP_KEY: always_fail, SECONDARY_KEY: always_fail},
    )

    with pytest.raises(voice_mod.VoiceRateLimitError):
        voice_mod.synthesize_speech_sync(cfg=_cfg(), text="hello", language="en")

    # bounded: one attempt per configured key
    assert len(calls) == 3


def test_backup_missing_primary_still_works(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-api-key-stage26-123456")
    monkeypatch.setenv("SESSION_SECRET", "test-session-secret-stage26-654321")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_dummy_stage26_key")
    monkeypatch.setenv("GEMINI_API_KEY", PRIMARY_KEY)
    monkeypatch.delenv("GEMINI_TTS_BACKUP_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY_SECONDARY", raising=False)
    monkeypatch.setenv("FRONTEND_URLS", "http://localhost:5173")
    monkeypatch.setattr(
        cfg_mod,
        "_settings",
        cfg_mod.load_settings(reload_env=False, env_file=None),
    )
    voice_mod.clear_tts_cache()
    try:
        wav = _make_pcm_wav()

        def primary_handler(**kw):
            return types.SimpleNamespace(
                candidates=[
                    types.SimpleNamespace(
                        content=types.SimpleNamespace(
                            parts=[
                                types.SimpleNamespace(
                                    inline_data=types.SimpleNamespace(
                                        data=wav, mime_type="audio/wav"
                                    )
                                )
                            ]
                        )
                    )
                ]
            )

        calls = _install_fake_genai(monkeypatch, {PRIMARY_KEY: primary_handler})
        result = voice_mod.synthesize_speech_sync(cfg=_cfg(), text="hello", language="en")
        assert result["audio_bytes"].startswith(b"RIFF")
        assert len(calls) == 1
    finally:
        voice_mod.clear_tts_cache()
        monkeypatch.setattr(cfg_mod, "_settings", None)


def test_invalid_primary_credentials_do_not_fallback(monkeypatch, tts_env):
    auth_err = _raise(401)

    def primary_handler(**kw):
        raise auth_err()

    backup_called = []

    def backup_handler(**kw):
        backup_called.append(True)
        raise AssertionError("backup must NOT be called on 401")

    _install_fake_genai(
        monkeypatch,
        {PRIMARY_KEY: primary_handler, BACKUP_KEY: backup_handler},
    )

    with pytest.raises(voice_mod.VoiceAuthError):
        voice_mod.synthesize_speech_sync(cfg=_cfg(), text="hello", language="en")

    assert not backup_called, "backup must not be invoked on permanent auth failure"


def test_wav_format_preserved_regardless_of_key(monkeypatch, tts_env):
    wav = _make_pcm_wav()
    rate_err = _raise(429)

    def primary_handler(**kw):
        raise rate_err()

    def backup_handler(**kw):
        return types.SimpleNamespace(
            candidates=[
                types.SimpleNamespace(
                    content=types.SimpleNamespace(
                        parts=[
                            types.SimpleNamespace(
                                inline_data=types.SimpleNamespace(
                                    data=wav, mime_type="audio/wav"
                                )
                            )
                        ]
                    )
                )
            ]
        )

    _install_fake_genai(
        monkeypatch,
        {PRIMARY_KEY: primary_handler, BACKUP_KEY: backup_handler},
    )

    result = voice_mod.synthesize_speech_sync(cfg=_cfg(), text="hello", language="en")
    audio = result["audio_bytes"]
    with wave.open(io.BytesIO(audio), "rb") as wf:
        assert wf.getframerate() == 24000
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2


def test_no_credentials_in_logs(monkeypatch, tts_env, caplog):
    wav = _make_pcm_wav()
    rate_err = _raise(429)

    def primary_handler(**kw):
        raise rate_err()

    def backup_handler(**kw):
        return types.SimpleNamespace(
            candidates=[
                types.SimpleNamespace(
                    content=types.SimpleNamespace(
                        parts=[
                            types.SimpleNamespace(
                                inline_data=types.SimpleNamespace(
                                    data=wav, mime_type="audio/wav"
                                )
                            )
                        ]
                    )
                )
            ]
        )

    _install_fake_genai(
        monkeypatch,
        {PRIMARY_KEY: primary_handler, BACKUP_KEY: backup_handler},
    )

    with caplog.at_level(logging.WARNING):
        voice_mod.synthesize_speech_sync(cfg=_cfg(), text="hello", language="en")

    log_text = "\n".join(rec.getMessage() for rec in caplog.records)
    assert PRIMARY_KEY not in log_text
    assert BACKUP_KEY not in log_text
    assert SECONDARY_KEY not in log_text
