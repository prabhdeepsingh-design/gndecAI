"""
scripts/verify_phase3.py — Live Phase 3 Verification Runner
==========================================================
Verifies:
  1. Groq API key, API_KEY, and SESSION_SECRET detection without exposing values
  2. Live Groq model catalog filtering & selected model availability
  3. Live normal text-generation request via Groq (`call_model_async`)
  4. Live streaming response via Groq (`call_model_async_stream`)
  5. Live invalid-key handling against Groq API
  6. Live FastAPI startup on localhost:8000 + /health + auth (Bearer & X-API-KEY)
  7. Preserved Gemini embeddings (`gemini-embedding-001`, 768 dims)
  8. Zero local AI models loaded & process memory usage
"""

from __future__ import annotations

import asyncio
import ctypes
import ctypes.wintypes
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.config import get_settings, load_settings
from backend.embeddings import get_embedding_provider
from backend.llm.llm import (
    LLMAuthError,
    _build_groq_client,
    call_model_async,
    call_model_async_stream,
    clear_llm_runtime_state,
    fetch_groq_chat_models,
)


def _get_process_rss_mb() -> float:
    try:
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
        handle = k32.GetCurrentProcess()
        fn = getattr(k32, "K32GetProcessMemoryInfo", None) or ctypes.windll.psapi.GetProcessMemoryInfo
        fn.argtypes = [ctypes.wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), ctypes.wintypes.DWORD]
        fn.restype = ctypes.wintypes.BOOL
        if fn(handle, ctypes.byref(counters), counters.cb):
            return round(counters.WorkingSetSize / (1024 * 1024), 2)
    except Exception:
        pass
    return -1.0


async def _run_live_llm_checks() -> int:
    settings = get_settings(reload=True)
    summary = settings.redacted_summary()
    print("[1] Config summary:", summary)
    if not (settings.groq_configured and settings.api_key_configured and settings.session_secret_configured):
        print("FAIL [1]: GROQ_API_KEY, API_KEY, and SESSION_SECRET must all be configured in `.env`.")
        return 1

    # 2. Live Groq model catalog
    client = _build_groq_client(settings)
    try:
        chat_models = await fetch_groq_chat_models(client)
        print(f"[2] Live Groq chat models ({len(chat_models)}): {chat_models}")
        if settings.groq_model not in chat_models:
            print(f"FAIL [2]: Selected GROQ_MODEL={settings.groq_model!r} not in active chat models.")
            return 1
    finally:
        await client.close()

    # 3. Live normal text generation (short prompt)
    clear_llm_runtime_state()
    ans = await call_model_async(
        "Reply in one short sentence: What does GNDEC stand for?",
        max_tokens=80,
        settings=settings,
    )
    print(f"[3] Normal Groq chat reply ({len(ans)} chars): {ans}")
    if not ans:
        print("FAIL [3]: Empty reply from Groq.")
        return 1

    # 4. Live streaming text generation (short Punjabi + English prompt)
    clear_llm_runtime_state()
    chunks = []
    async for delta in call_model_async_stream(
        "Reply in 1 short Punjabi (Gurmukhi) sentence: Welcome to GNDEC Ludhiana.",
        max_tokens=100,
        settings=settings,
    ):
        chunks.append(delta)
    streamed = "".join(chunks).strip()
    print(f"[4] Streaming Groq reply ({len(chunks)} chunks, {len(streamed)} chars): {streamed}")
    if not streamed or len(chunks) == 0:
        print("FAIL [4]: Streaming produced no chunks.")
        return 1

    # 5. Live invalid API key rejection test
    clear_llm_runtime_state()
    os.environ["GROQ_API_KEY"] = "gsk_invalid_phase3_test_key"
    try:
        bad_settings = load_settings(reload_env=False, env_file=None)
        try:
            await call_model_async("Hi", max_tokens=16, settings=bad_settings)
            print("FAIL [5]: Invalid API key unexpectedly succeeded.")
            return 1
        except LLMAuthError as auth_err:
            if "gsk_invalid_phase3_test_key" in str(auth_err):
                print("FAIL [5]: Invalid key leaked into exception message.")
                return 1
            print(f"[5] Invalid API key handled safely: {auth_err}")
    finally:
        # Restore env from .env
        load_settings(reload_env=True)
        clear_llm_runtime_state()

    # 6. Live FastAPI startup on localhost:8000 + /health + auth check
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "backend.app:app", "--host", "127.0.0.1", "--port", "8000"],
        cwd=str(ROOT_DIR),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        ready = False
        with httpx.Client(base_url="http://127.0.0.1:8000", timeout=5.0) as http:
            for _ in range(30):
                try:
                    r = http.get("/health")
                    if r.status_code == 200:
                        ready = True
                        print(f"[6a] Live /health 200 OK: {r.json()}")
                        break
                except Exception:
                    pass
                time.sleep(0.4)

            if not ready:
                print("FAIL [6]: Uvicorn did not become healthy in time.")
                return 1

            # Unauthenticated request fails with 401
            unauth = http.get("/api/sessions?phone=guest_verify")
            if unauth.status_code != 401:
                print(f"FAIL [6b]: Expected 401 for missing auth, got {unauth.status_code}")
                return 1

            # Untrusted origin cannot mint session token
            bad_origin = http.post(
                "/api/auth/session",
                json={"phone": "guest_verify"},
                headers={"Origin": "https://untrusted.example.com"},
            )
            if bad_origin.status_code != 403:
                print(f"FAIL [6c]: Expected 403 for untrusted origin, got {bad_origin.status_code}")
                return 1

            # Allowed localhost origin mints token & accesses /api/sessions
            mint = http.post(
                "/api/auth/session",
                json={"phone": "guest_verify"},
                headers={"Origin": "http://localhost:5173"},
            )
            if mint.status_code != 200 or "token" not in mint.json():
                print(f"FAIL [6d]: Failed to mint session token: {mint.status_code}")
                return 1
            token = mint.json()["token"]

            sess_ok = http.get(
                "/api/sessions?phone=guest_verify",
                headers={"Authorization": f"Bearer {token}", "Origin": "http://localhost:5173"},
            )
            if sess_ok.status_code != 200:
                print(f"FAIL [6e]: Session token access failed: {sess_ok.status_code}")
                return 1

            # Direct X-API-KEY still works (for ESP32-S3 / scripts)
            key_ok = http.get(
                "/api/sessions?phone=esp32_test",
                headers={"X-API-KEY": settings.api_key},
            )
            if key_ok.status_code != 200:
                print(f"FAIL [6f]: Direct X-API-KEY access failed: {key_ok.status_code}")
                return 1
            print("[6b-f] Live FastAPI auth checks passed (401 unauth, 403 origin, Bearer token, X-API-KEY).")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        if proc.stdout:
            server_log = proc.stdout.read()
            for secret in (settings.groq_api_key, settings.gemini_api_key, settings.api_key, settings.session_secret):
                if secret and secret in server_log:
                    print("FAIL [SEC]: Secret found in uvicorn server log!")
                    return 1
            print("[6g] Verified zero secrets in live uvicorn server logs.")

    # 7. Preserve Gemini embeddings check
    emb = get_embedding_provider(reload_settings=True)
    vec = emb.embed_query("GNDEC Ludhiana fees")
    if len(vec) != 768:
        print(f"FAIL [7]: Expected 768 dims, got {len(vec)}")
        return 1
    print("[7] Gemini embeddings preserved (`gemini-embedding-001`, len=768).")

    # 8. Zero local AI models & RSS memory
    loaded_prohibited = [
        m for m in ("torch", "sentence_transformers", "transformers", "ollama", "whisper", "onnxruntime")
        if m in sys.modules
    ]
    if loaded_prohibited:
        print(f"FAIL [8]: Prohibited local module loaded: {loaded_prohibited}")
        return 1

    rss_mb = _get_process_rss_mb()
    print(f"[8] Process RAM working set: {rss_mb} MB | Local AI models loaded: None")
    print("ALL PHASE 3 CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(_run_live_llm_checks()))
