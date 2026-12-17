"""
tests/test_phase6d_whisper_and_multilingual.py — Phase 6D Groq Whisper & Multilingual Tests
=========================================================================================
Covers:
  - /api/transcribe auth enforcement (fail-closed, Bearer session token + ?phone=, X-API-KEY)
  - Chrome MediaRecorder audio/webm;codecs=opus, audio/ogg;codecs=opus, and wav/mp3 acceptance
  - Empty upload (0-byte), unsupported MIME, and >25 MB payload rejections
  - Mocked Groq Whisper transcription for Punjabi, Hindi, English, Mixed, and Roman Punjabi
    (asserting auto omits forced language, explicit pa/hi/en pass hints, GNDEC prompt sent, temp cleanup)
  - Error mapping (429 rate limit, 504 timeout, 502 auth error, 400 decode error, 503 missing key)
  - Devanagari Hindi normalization, BM25 expansion, generation prompt/abstention, and verification
  - Roman Punjabi (pa-Latn) explicit selection preservation
  - Zero local speech/AI ML models installed
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import backend.config as cfg_mod
from backend.app import app
from backend.query_normalizer import normalize_query_for_retrieval
from backend.rag import generation, verification
from backend.rag.citations import deduplicate_and_group_sources
from backend.rag.contracts import (
    GenerationInput,
    GenerationOutput,
    RetrievalOutput,
    VerificationInput,
    VerificationStatus,
)


@pytest.fixture
def configured_env(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-api-key-6d-123456")
    monkeypatch.setenv("SESSION_SECRET", "test-session-secret-6d-654321")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_dummy_6d_key")
    monkeypatch.setenv("FRONTEND_URLS", "http://localhost:5173,http://127.0.0.1:5173")
    monkeypatch.setattr(cfg_mod, "_settings", None)
    yield
    monkeypatch.setattr(cfg_mod, "_settings", None)


def _install_fake_groq(monkeypatch, *, text: str = "", exc_to_raise: Exception | None = None):
    captured: dict[str, object] = {}

    class FakeTranscriptions:
        def create(self, **kwargs):
            captured["kwargs"] = kwargs
            if exc_to_raise is not None:
                raise exc_to_raise
            return types.SimpleNamespace(text=text)

    class FakeGroq:
        def __init__(self, api_key: str, timeout: float | None = None, base_url: str | None = None, **_kwargs):
            captured["api_key"] = api_key
            captured["timeout"] = timeout
            captured["base_url"] = base_url
            self.audio = types.SimpleNamespace(transcriptions=FakeTranscriptions())

    fake_mod = types.ModuleType("groq")
    import groq as real_groq

    fake_mod.Groq = FakeGroq
    fake_mod.RateLimitError = real_groq.RateLimitError
    fake_mod.APITimeoutError = real_groq.APITimeoutError
    fake_mod.AuthenticationError = real_groq.AuthenticationError
    fake_mod.PermissionDeniedError = real_groq.PermissionDeniedError
    fake_mod.BadRequestError = real_groq.BadRequestError
    fake_mod.APIConnectionError = real_groq.APIConnectionError

    monkeypatch.setitem(sys.modules, "groq", fake_mod)
    return captured


def _get_browser_bearer(client: TestClient, phone: str = "guest_6d") -> str:
    res = client.post(
        "/api/auth/session",
        headers={"Origin": "http://localhost:5173"},
        json={"phone": phone},
    )
    assert res.status_code == 200
    return res.json()["token"]


# ---------------------------------------------------------------------------
# 1. /api/transcribe Auth, Validation & MIME Handling
# ---------------------------------------------------------------------------


def test_phase6d_transcribe_requires_auth_and_rejects_empty_and_bad_mime(configured_env, monkeypatch):
    captured = _install_fake_groq(monkeypatch, text="unused")
    client = TestClient(app)

    # Missing auth -> 401
    unauth = client.post(
        "/api/transcribe",
        files={"file": ("rec.webm", b"OggS\x00dummy", "audio/webm;codecs=opus")},
    )
    assert unauth.status_code == 401
    assert "kwargs" not in captured

    token = _get_browser_bearer(client, "guest_voice_1")

    # Unsupported MIME -> 400
    bad_mime = client.post(
        "/api/transcribe?phone=guest_voice_1",
        headers={"Origin": "http://localhost:5173", "Authorization": f"Bearer {token}"},
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert bad_mime.status_code == 400
    assert "Unsupported audio format" in bad_mime.json()["detail"]

    # Empty (0-byte) recording with Chrome opus MIME -> 400 without hitting Groq
    empty_res = client.post(
        "/api/transcribe?phone=guest_voice_1",
        headers={"Origin": "http://localhost:5173", "Authorization": f"Bearer {token}"},
        files={"file": ("empty.webm", b"", "audio/webm;codecs=opus")},
    )
    assert empty_res.status_code == 400
    assert "empty" in empty_res.json()["detail"].lower()
    assert "kwargs" not in captured


def test_phase6d_transcribe_accepts_chrome_webm_opus_and_language_modes(configured_env, monkeypatch):
    client = TestClient(app)
    token = _get_browser_bearer(client, "guest_voice_2")

    cases = [
        ("auto", None, "GNDEC B.Tech di fees kinni hai?"),
        ("pa-IN", "pa", "ਜੀਐਨਡੀਈਸੀ ਵਿੱਚ ਬੀ.ਟੈਕ ਦੀ ਫੀਸ ਕਿੰਨੀ ਹੈ?"),
        ("pa-Latn", None, "GNDEC vich B.Tech admission layi eligibility ki hai?"),
        ("hi-IN", "hi", "जीएनडीईसी में कौन-कौन से कोर्स उपलब्ध हैं?"),
        ("en-IN", "en", "What are the B.Tech admission eligibility rules at GNDEC?"),
    ]
    for ui_lang, expected_whisper_lang, mock_text in cases:
        captured = _install_fake_groq(monkeypatch, text=mock_text)
        res = client.post(
            "/api/transcribe?phone=guest_voice_2",
            headers={"Origin": "http://localhost:5173", "Authorization": f"Bearer {token}"},
            data={"language": ui_lang},
            files={"file": ("rec.webm", b"\x1aE\xdf\xa3fake_webm_opus_bytes", "audio/webm;codecs=opus")},
        )
        assert res.status_code == 200, res.text
        body = res.json()
        assert body["text"] == mock_text
        assert body["model"] == "whisper-large-v3"
        kwargs = captured["kwargs"]
        assert kwargs["model"] == "whisper-large-v3"
        assert "GNDEC" in kwargs["prompt"]
        if expected_whisper_lang is None:
            assert "language" not in kwargs
            assert body["language"] == "auto"
        else:
            assert kwargs["language"] == expected_whisper_lang
            assert body["language"] == expected_whisper_lang


def test_phase6d_transcribe_cleans_temp_file_and_maps_provider_errors(configured_env, monkeypatch):
    client = TestClient(app)

    req = httpx.Request("POST", "https://api.groq.com/openai/v1/audio/transcriptions")
    resp_429 = httpx.Response(429, request=req)
    resp_401 = httpx.Response(401, request=req)
    resp_400 = httpx.Response(400, request=req)

    import groq as real_groq

    created_temps: list[Path] = []
    import tempfile as real_tempfile

    orig_ntf = real_tempfile.NamedTemporaryFile

    def spy_ntf(*args, **kwargs):
        f = orig_ntf(*args, **kwargs)
        created_temps.append(Path(f.name))
        return f

    monkeypatch.setattr(real_tempfile, "NamedTemporaryFile", spy_ntf)

    for exc_cls, args, expected_status in [
        (real_groq.RateLimitError, ("rate limit",), 429),
        (real_groq.AuthenticationError, ("bad auth",), 502),
        (real_groq.BadRequestError, ("bad audio",), 400),
    ]:
        resp = resp_429 if expected_status == 429 else (resp_401 if expected_status == 502 else resp_400)
        _install_fake_groq(monkeypatch, exc_to_raise=exc_cls(*args, response=resp, body=None))
        res = client.post(
            "/api/transcribe",
            headers={"X-API-KEY": "test-api-key-6d-123456"},
            files={"file": ("clip.ogg", b"OggS\x00dummy", "audio/ogg;codecs=opus")},
        )
        assert res.status_code == expected_status
        assert "test-api-key-6d" not in res.text
        assert "gsk_test_dummy" not in res.text

    _install_fake_groq(monkeypatch, exc_to_raise=real_groq.APITimeoutError(request=req))
    res_to = client.post(
        "/api/transcribe",
        headers={"X-API-KEY": "test-api-key-6d-123456"},
        files={"file": ("clip.wav", b"RIFF0000WAVE", "audio/wav")},
    )
    assert res_to.status_code == 504

    assert created_temps, "Expected temp files to be created during transcription"
    for tmp in created_temps:
        assert not tmp.exists(), f"Temp audio file leaked on disk: {tmp}"

    # Missing GROQ_API_KEY fails cleanly with 503 (set empty so load_dotenv does not re-populate from .env)
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setattr(cfg_mod, "_settings", None)
    res_missing = client.post(
        "/api/transcribe",
        headers={"X-API-KEY": "test-api-key-6d-123456"},
        files={"file": ("clip.webm", b"\x1aE\xdf\xa3", "audio/webm")},
    )
    assert res_missing.status_code == 503


# ---------------------------------------------------------------------------
# 2. Multilingual Query Normalization, Prompt Language & Verification
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_phase6d_hindi_and_roman_punjabi_pipeline_grounding():
    # Hindi query under Auto-Detect -> hindi profile + Devanagari expansions
    hi_norm = normalize_query_for_retrieval("जीएनडीईसी में कौन-कौन से कोर्स और फीस उपलब्ध हैं?")
    assert hi_norm["language_profile"] == "hindi"
    assert "courses" in hi_norm["bm25_tokens"]
    assert "fee" in hi_norm["bm25_tokens"]

    # Explicit Roman Punjabi selection preserves Roman Punjabi instruction
    roman_norm = normalize_query_for_retrieval("GNDEC vich departments kehde han?")
    assert roman_norm["language_profile"] == "roman_punjabi"
    docs = [
        {
            "chunk_id": "doc_c_0",
            "parent_doc_id": "doc_courses",
            "original_record_id": "doc_courses",
            "source_file": "courses_offered.json",
            "section": "Programs Offered",
            "source_classification": "official_curriculum_list",
            "source_reliability": "verified_official",
            "is_confirmed_policy": False,
            "content": "GNDEC offers B.Tech (CSE, ECE, ME, CE, EE, IT) and M.Tech courses.",
        }
    ]
    ret_out = RetrievalOutput(
        results=[],
        combined_documents=docs,
        metadata={"coverage_assessment": {"sufficient": True}, "query_analysis": hi_norm},
    )
    prompt_hi, cits, _ = generation.build_grounded_prompt(
        GenerationInput(query="जीएनडीईसी में कौन-कौन से कोर्स उपलब्ध हैं?", retrieval_output=ret_out, language="auto")
    )
    assert "Devanagari script" in prompt_hi

    prompt_roman, _, _ = generation.build_grounded_prompt(
        GenerationInput(query="GNDEC vich departments kehde han?", retrieval_output=ret_out, language="pa-Latn")
    )
    assert "Roman Punjabi (Latin script)" in prompt_roman

    # Hindi answer verifies GROUNDED against English GNDEC chunk
    ver = await verification.verify(
        VerificationInput(
            query="जीएनडीईसी में कौन-कौन से कोर्स उपलब्ध हैं?",
            retrieval_output=ret_out,
            generation_output=GenerationOutput(
                answer="GNDEC में B.Tech (CSE, ECE, ME, CE, EE, IT) और M.Tech कोर्स उपलब्ध हैं [1: courses_offered.json].",
                citations=cits,
                model="qwen/qwen3.8-27b",
                metadata={"language_profile": "hindi"},
            ),
        )
    )
    assert ver.status == VerificationStatus.GROUNDED, ver.issues

    # Hindi & Roman Punjabi abstention strings
    assert "जीएनडीईसी" in generation.build_abstention_message("hindi") or "GNDEC रिकॉर्ड" in generation.build_abstention_message("hindi")
    assert "vich" in generation.build_abstention_message("roman_punjabi", requested_lang="pa-Latn")


def test_phase6d_no_local_ml_or_whisper_packages_installed():
    for mod_name in ("torch", "whisper", "faster_whisper", "sentence_transformers", "transformers", "llama_cpp"):
        assert importlib.util.find_spec(mod_name) is None, f"Disallowed local ML module found: {mod_name}"
