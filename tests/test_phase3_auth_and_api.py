"""
tests/test_phase3_auth_and_api.py — Fail-Closed Auth, Session Token & FastAPI Tests
===================================================================================
Verifies:
  - Fail-closed middleware when API_KEY or SESSION_SECRET is missing/placeholder
  - Separate SESSION_SECRET signing vs API_KEY (X-API-KEY for ESP32-S3)
  - Token signature, expiry, session identity (`phone`), and browser Origin validation
  - FastAPI /health, /api/auth/session, /api/ask, and /api/ask_stream behavior
  - Zero secrets exposed and zero local AI modules imported
"""

from __future__ import annotations

import base64
import json
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import backend.config as cfg_mod
from backend.auth import AuthError, issue_session_token, verify_session_token
from backend.llm.llm import LLMAuthError, LLMRateLimitError, LLMTimeoutError


@pytest.fixture
def isolated_settings(monkeypatch):
    def _configure(
        *,
        api_key: str | None = "test-api-key-1234567890",
        session_secret: str | None = "test-session-secret-0987654321",
        groq_key: str | None = "gsk_test_dummy_123",
    ):
        if api_key is None:
            monkeypatch.delenv("API_KEY", raising=False)
        else:
            monkeypatch.setenv("API_KEY", api_key)

        if session_secret is None:
            monkeypatch.delenv("SESSION_SECRET", raising=False)
        else:
            monkeypatch.setenv("SESSION_SECRET", session_secret)

        if groq_key is None:
            monkeypatch.delenv("GROQ_API_KEY", raising=False)
        else:
            monkeypatch.setenv("GROQ_API_KEY", groq_key)

        monkeypatch.setenv("MODEL_PROVIDER", "GROQ")
        monkeypatch.setenv("PROVIDER_PRIORITY", "GROQ")
        monkeypatch.setenv("ALLOW_LOCAL_MODELS", "false")
        monkeypatch.setenv("FRONTEND_URLS", "http://localhost:5173,http://127.0.0.1:5173")

        settings = cfg_mod.load_settings(reload_env=False, env_file=None)
        monkeypatch.setattr(cfg_mod, "_settings", settings)
        monkeypatch.setattr("backend.app.get_settings", lambda reload=False: settings)
        return settings

    return _configure


def test_health_and_fail_closed_when_secrets_missing(isolated_settings):
    isolated_settings(api_key=None, session_secret=None)
    from backend.app import app

    client = TestClient(app)

    # /health stays accessible with non-secret diagnostics
    h = client.get("/health")
    assert h.status_code == 200
    body = h.json()
    assert body["status"] == "ok"
    assert body["allow_local_models"] is False

    # Missing secrets must fail closed (never None == None!)
    r_no_hdr = client.get("/api/sessions?phone=guest_1")
    assert r_no_hdr.status_code == 503

    r_mint = client.post(
        "/api/auth/session",
        json={"phone": "guest_1"},
        headers={"Origin": "http://localhost:5173"},
    )
    assert r_mint.status_code == 503

    # Placeholder secrets must also fail closed
    isolated_settings(
        api_key="change-this-to-a-strong-local-secret",
        session_secret="change-this-to-a-separate-session-signing-secret",
    )
    r_placeholder = client.get(
        "/api/sessions?phone=guest_1",
        headers={"X-API-KEY": "change-this-to-a-strong-local-secret"},
    )
    assert r_placeholder.status_code == 503


def test_direct_x_api_key_auth_for_esp32_and_clients(isolated_settings, monkeypatch):
    isolated_settings()
    from backend.app import app

    async def fake_list_sessions(phone: str):
        return [{"id": "s1", "title": "Fee query"}]

    monkeypatch.setattr("backend.app.list_sessions", fake_list_sessions)
    client = TestClient(app)

    assert client.get("/api/sessions?phone=esp32_kiosk_1").status_code == 401
    assert client.get("/api/sessions?phone=esp32_kiosk_1", headers={"X-API-KEY": "wrong"}).status_code == 401

    ok = client.get(
        "/api/sessions?phone=esp32_kiosk_1",
        headers={"X-API-KEY": "test-api-key-1234567890"},
    )
    assert ok.status_code == 200
    assert ok.json() == {"sessions": [{"id": "s1", "title": "Fee query"}]}


def test_browser_session_token_origin_signature_expiry_and_identity(isolated_settings, monkeypatch):
    settings = isolated_settings()
    from backend.app import app

    async def fake_list_sessions(phone: str):
        return [{"id": "s_browser", "title": "Hostel"}]

    monkeypatch.setattr("backend.app.list_sessions", fake_list_sessions)
    client = TestClient(app)

    # 1. Untrusted or missing origin rejected on token minting
    assert client.post("/api/auth/session", json={"phone": "guest_alice"}).status_code == 403
    assert (
        client.post(
            "/api/auth/session",
            json={"phone": "guest_alice"},
            headers={"Origin": "https://evil.example.com"},
        ).status_code
        == 403
    )

    # 2. Allowed origin mints short-lived token signed with SESSION_SECRET
    res = client.post(
        "/api/auth/session",
        json={"phone": "guest_alice"},
        headers={"Origin": "http://localhost:5173"},
    )
    assert res.status_code == 200
    token_data = res.json()
    token = token_data["token"]
    assert token_data["token_type"] == "Bearer"
    assert token_data["expires_in"] == 3600

    # Ensure no server secrets appear in token payload or response
    payload_b64 = token.split(".")[0]
    padded = payload_b64 + "=" * (-len(payload_b64) % 4)
    decoded_payload = json.loads(base64.urlsafe_b64decode(padded).decode("utf-8"))
    assert decoded_payload["sub"] == "guest_alice"
    assert "test-api-key" not in json.dumps(token_data)
    assert "test-session-secret" not in json.dumps(token_data)
    assert "gsk_" not in json.dumps(token_data)

    # 3. Valid Bearer token works for matching phone & origin
    ok = client.get(
        "/api/sessions?phone=guest_alice",
        headers={"Authorization": f"Bearer {token}", "Origin": "http://localhost:5173"},
    )
    assert ok.status_code == 200

    # 4. Cross-session phone mismatch blocked with 403
    cross = client.get(
        "/api/sessions?phone=guest_bob",
        headers={"Authorization": f"Bearer {token}", "Origin": "http://localhost:5173"},
    )
    assert cross.status_code == 403

    # 5. Tampered signature blocked with 401
    tampered = token[:-4] + ("AAAA" if not token.endswith("AAAA") else "BBBB")
    assert (
        client.get(
            "/api/sessions?phone=guest_alice",
            headers={"Authorization": f"Bearer {tampered}", "Origin": "http://localhost:5173"},
        ).status_code
        == 401
    )

    # 6. Token signed with API_KEY (wrong secret) rejected
    wrong_secret_settings = cfg_mod.load_settings(reload_env=False, env_file=None)
    monkeypatch.setenv("SESSION_SECRET", settings.api_key)
    api_key_signed_cfg = cfg_mod.load_settings(reload_env=False, env_file=None)
    forged_token, _ = issue_session_token(
        "guest_alice", origin="http://localhost:5173", settings=api_key_signed_cfg
    )
    with pytest.raises(AuthError) as exc_sig:
        verify_session_token(forged_token, settings=wrong_secret_settings)
    assert exc_sig.value.status_code == 401

    # 7. Expired token rejected
    expired_token, _ = issue_session_token(
        "guest_alice",
        origin="http://localhost:5173",
        settings=settings,
        ttl_sec=10,
        now=time.time() - 60,
    )
    with pytest.raises(AuthError) as exc_exp:
        verify_session_token(expired_token, settings=settings)
    assert exc_exp.value.status_code == 401


def test_ask_and_ask_stream_error_handling_and_streaming(isolated_settings, monkeypatch):
    isolated_settings()
    from backend.app import app

    client = TestClient(app)
    headers = {"X-API-KEY": "test-api-key-1234567890"}

    # Normal response
    async def fake_answer_sync_ok(q, phone, session_id, lang="auto"):
        return {"answer": "GNDEC Ludhiana was founded in 1956.", "sources": [], "cached": False}

    monkeypatch.setattr("backend.app.answer_sync", fake_answer_sync_ok)
    ok = client.get("/api/ask?phone=u1&session_id=s1&q=When+was+GNDEC+founded", headers=headers)
    assert ok.status_code == 200
    assert "1956" in ok.json()["answer"]

    # Error mappings: auth / rate-limit / timeout must not crash FastAPI
    async def raise_auth(q, phone, session_id, lang="auto"):
        raise LLMAuthError("GROQ authentication failed. Verify the configured API key in `.env`.")

    monkeypatch.setattr("backend.app.answer_sync", raise_auth)
    assert client.get("/api/ask?phone=u1&session_id=s1&q=hi", headers=headers).status_code == 502

    async def raise_rl(q, phone, session_id, lang="auto"):
        raise LLMRateLimitError("GROQ rate limit reached.")

    monkeypatch.setattr("backend.app.answer_sync", raise_rl)
    assert client.get("/api/ask?phone=u1&session_id=s1&q=hi", headers=headers).status_code == 429

    async def raise_to(q, phone, session_id, lang="auto"):
        raise LLMTimeoutError("GROQ request timed out.")

    monkeypatch.setattr("backend.app.answer_sync", raise_to)
    assert client.get("/api/ask?phone=u1&session_id=s1&q=hi", headers=headers).status_code == 504

    # Streaming response
    async def fake_answer_stream(q, phone, session_id, lang="auto"):
        yield json.dumps({"type": "sources", "sources": []}) + "\n"
        yield json.dumps({"type": "content", "delta": "Sat Sri Akal!\n"}) + "\n"
        yield json.dumps({"type": "meta", "verification_status": "grounded"}) + "\n"

    monkeypatch.setattr("backend.app.answer_stream", fake_answer_stream)
    stream_res = client.get("/api/ask_stream?phone=u1&session_id=s1&q=hi", headers=headers)
    assert stream_res.status_code == 200
    lines = [json.loads(line) for line in stream_res.text.strip().splitlines() if line.strip()]
    assert [l["type"] for l in lines] == ["sources", "content", "meta"]


def test_fastapi_startup_loads_no_local_models():
    for prohibited in ("torch", "sentence_transformers", "transformers", "ollama", "whisper"):
        assert prohibited not in sys.modules
