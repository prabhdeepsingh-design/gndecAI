# backend/app.py
"""
GNDEC College AI Assistant — FastAPI Backend
=============================================
Provides REST endpoints for the GNDEC RAG chatbot with fail-closed
authentication (HMAC-signed short-lived browser session tokens + `X-API-KEY`
for direct/ESP32-S3 clients) and non-sensitive error handling.
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import List, Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .agent import answer_stream, answer_sync, clear_redis_session
from .auth import AuthError, authenticate_request, issue_session_token, validate_browser_origin
from .chat_store import (
    close_session_for_phone,
    get_or_create_session_id,
    get_session_history,
    list_sessions,
    register_session,
)
from .config import get_settings
from .llm.llm import LLMAuthError, LLMConfigError, LLMError, LLMRateLimitError, LLMTimeoutError
from .voice import (
    ALLOWED_AUDIO_MIMES,
    MAX_AUDIO_FILE_SIZE,
    MAX_TTS_INPUT_CHARS,
    VoiceError,
    normalize_mime_type,
    pcm_to_wav_bytes,
    resolve_audio_extension,
    resolve_tts_language,
    sanitize_text_for_tts,
    split_text_for_tts_chunks,
    synthesize_speech_sync,
    transcribe_audio_sync,
    wav_to_pcm_bytes,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load settings once at startup (also dynamically reloaded per-request where needed)
settings = get_settings()

app = FastAPI(
    title="GNDEC College AI Assistant",
    description="Cloud-first RAG chatbot for Guru Nanak Dev Engineering College, Ludhiana",
    version="1.0.0",
)


class SessionTokenRequest(BaseModel):
    phone: str


class TTSRequest(BaseModel):
    text: str
    language: str = "auto"
    voice: Optional[str] = None


def _extract_subject_param(request: Request) -> Optional[str]:
    return request.query_params.get("phone")


# ============================== AUTH MIDDLEWARE ==============================
@app.middleware("http")
async def verify_api_key(request: Request, call_next):
    path = request.url.path
    # Public routes: health check, session-token minting (origin+secret checked in route),
    # CORS preflight, and static frontend assets.
    if (
        request.method == "OPTIONS"
        or path == "/health"
        or path == "/api/auth/session"
        or not path.startswith("/api")
    ):
        return await call_next(request)

    cfg = get_settings()
    try:
        auth_ctx = authenticate_request(
            api_key_header=request.headers.get("X-API-KEY"),
            authorization_header=request.headers.get("Authorization"),
            origin_header=request.headers.get("Origin"),
            referer_header=request.headers.get("Referer"),
            expected_subject=_extract_subject_param(request),
            settings=cfg,
        )
        request.state.auth = auth_ctx
    except AuthError as exc:
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})

    return await call_next(request)


# ============================================================================
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.frontend_urls),
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-API-KEY", "ngrok-skip-browser-warning"],
    expose_headers=["X-TTS-Model", "X-TTS-Language", "X-TTS-Cache"],
)


@app.get("/health")
async def health():
    """Health check endpoint (non-sensitive status only)."""
    cfg = get_settings()
    return {
        "status": "ok",
        "service": "GNDEC AI Assistant",
        "llm_provider": cfg.model_provider,
        "groq_configured": cfg.groq_configured,
        "groq_model": cfg.groq_model,
        "gemini_voice_configured": bool(cfg.gemini_voice_api_keys()),
        "gemini_stt_model": cfg.gemini_stt_model,
        "gemini_tts_model": cfg.gemini_tts_model,
        "allow_local_models": cfg.allow_local_models,
    }


@app.post("/api/auth/session")
async def create_browser_session_token(request: Request, body: SessionTokenRequest):
    """
    Issue a short-lived HMAC-signed bearer token for an allowed browser origin.
    Never exposes `SESSION_SECRET`, `API_KEY`, `GROQ_API_KEY`, or `GEMINI_API_KEY`.
    """
    cfg = get_settings()
    try:
        origin = validate_browser_origin(
            request.headers.get("Origin"),
            request.headers.get("Referer"),
            settings=cfg,
        )
        token, expires_at = issue_session_token(
            body.phone,
            origin=origin,
            settings=cfg,
        )
        return {
            "token": token,
            "token_type": "Bearer",
            "expires_at": expires_at,
            "expires_in": cfg.session_token_ttl_sec,
        }
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


@app.get("/api/start_session")
async def start_session(phone: str = Query(...), session_id: str = Query(...)):
    """Initialise a phone/guest-linked chat session."""
    if not phone or not session_id:
        raise HTTPException(status_code=400, detail="phone and session_id required")

    await register_session(phone.strip(), session_id.strip())
    logger.info("Session started (session_id=%s)", session_id.strip())
    return {"ok": True}


@app.get("/api/ask")
async def ask(
    phone: str = Query(...),
    session_id: str = Query(...),
    q: str = Query(...),
    lang: str = Query("auto"),
):
    """Synchronous (non-streaming) answer endpoint."""
    if not phone or not session_id:
        raise HTTPException(status_code=400, detail="phone and session_id required")
    if not q or not q.strip():
        raise HTTPException(status_code=400, detail="Query q must not be empty")

    logger.info("SYNC request received (lang=%s, chars=%d)", lang, len(q))
    try:
        res = await answer_sync(q, phone, session_id, lang)
        return JSONResponse(res)
    except LLMAuthError as exc:
        return JSONResponse(status_code=502, content={"detail": str(exc)})
    except LLMRateLimitError as exc:
        return JSONResponse(status_code=429, content={"detail": str(exc)})
    except LLMTimeoutError as exc:
        return JSONResponse(status_code=504, content={"detail": str(exc)})
    except (LLMConfigError, LLMError) as exc:
        return JSONResponse(status_code=503, content={"detail": str(exc)})
    except Exception:
        logger.exception("Unhandled error in /api/ask")
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal error while processing query. Please try again."},
        )


@app.get("/api/ask_stream")
async def ask_stream_route(
    phone: str = Query(...),
    session_id: str = Query(...),
    q: str = Query(...),
    lang: str = Query("auto"),
):
    """Streaming answer endpoint — returns JSON chunks via SSE."""
    if not phone or not session_id:
        raise HTTPException(status_code=400, detail="phone and session_id required")

    logger.info("STREAM request received (lang=%s, chars=%d)", lang, len(q))
    gen = answer_stream(q, phone, session_id, lang)
    return StreamingResponse(gen, media_type="text/event-stream")


@app.get("/api/search")
async def search_rag(q: str = Query(...)):
    """Fast hybrid search endpoint (BM25 + FAISS + metadata) without LLM generation."""
    if not q or not q.strip():
        raise HTTPException(status_code=400, detail="Query q must not be empty")
    logger.info("SEARCH request received (chars=%d)", len(q))
    try:
        from .agent import format_source_item
        from .retriever_runtime import get_hybrid_retriever
        retriever = get_hybrid_retriever()
    except Exception as exc:
        logger.warning("Retriever unavailable for /api/search: %s", type(exc).__name__)
        raise HTTPException(
            status_code=503,
            detail="Knowledge base index is not ready yet.",
        ) from exc

    search_out = await asyncio.to_thread(retriever.hybrid_search_with_assessment, q, k=5)
    raw_results = search_out.get("results", []) if isinstance(search_out, dict) else []
    formatted = [format_source_item(doc, i + 1) for i, doc in enumerate(raw_results)]
    docs_text = "\n\n".join(
        f"[{item['index']}] ({item['source_file'] or 'GNDEC record'}"
        + (f" - {item['section']}" if item.get("section") else "")
        + f"): {item.get('content', '')}"
        for item in formatted
    )
    return {
        "context": docs_text,
        "results": formatted,
        "coverage_assessment": search_out.get("coverage_assessment", {}) if isinstance(search_out, dict) else {},
    }


@app.post("/api/transcribe")
async def transcribe_audio(
    file: UploadFile = File(...),
    language: str = Form(default="auto"),
    provider: str = Form(default="groq"),
):
    """Transcribe uploaded audio using Groq Whisper and/or Gemini STT without blocking the event loop."""
    mime_type = normalize_mime_type(file.content_type)
    if mime_type not in ALLOWED_AUDIO_MIMES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported audio format ({file.content_type or 'unknown'}). Expected WebM, OGG, WAV, MP3, M4A, or FLAC.",
        )

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Audio recording is empty. Please record before submitting.")
    if len(content) > MAX_AUDIO_FILE_SIZE:
        raise HTTPException(status_code=400, detail="Audio file exceeds the 25 MB limit.")

    cfg = get_settings()
    ext = resolve_audio_extension(mime_type, file.filename)
    upload_name = file.filename if (file.filename and "." in file.filename) else f"recording{ext}"

    try:
        result = await asyncio.to_thread(
            transcribe_audio_sync,
            cfg=cfg,
            audio_bytes=content,
            mime_type=mime_type,
            ext=ext,
            upload_name=upload_name,
            language=language,
            provider=provider,
        )
        logger.info(
            "TRANSCRIBE completed (provider=%s, model=%s, bytes=%d, hint=%s, chars=%d)",
            result["provider"],
            result["model"],
            len(content),
            result["language"],
            len(result["text"]),
        )
        return result
    except VoiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail)
    except Exception:
        logger.exception("Transcription failed unexpectedly")
        raise HTTPException(status_code=502, detail="Speech transcription service failed.")


@app.post("/api/tts")
async def text_to_speech(body: TTSRequest):
    """Synthesize spoken WAV audio using Gemini Cloud TTS (`gemini-3.8-flash-tts`)."""
    raw_text = (body.text or "").strip()
    if not raw_text:
        raise HTTPException(status_code=400, detail="Text is required for speech synthesis.")
    if len(raw_text) > MAX_TTS_INPUT_CHARS:
        raise HTTPException(
            status_code=400,
            detail=f"Text exceeds maximum {MAX_TTS_INPUT_CHARS} character limit for speech synthesis.",
        )

    cfg = get_settings()
    try:
        result = await asyncio.to_thread(
            synthesize_speech_sync,
            cfg=cfg,
            text=raw_text,
            language=body.language,
            voice=body.voice,
        )
        logger.info(
            "TTS completed (model=%s, lang=%s, cache=%s, bytes=%d)",
            result["model"],
            result["language"],
            result["cache_hit"],
            len(result["audio_bytes"]),
        )
        return Response(
            content=result["audio_bytes"],
            media_type=str(result["media_type"]),
            headers={
                "X-TTS-Model": str(result["model"]),
                "X-TTS-Language": str(result["language"]),
                "X-TTS-Cache": "hit" if result["cache_hit"] else "miss",
                "Cache-Control": "private, max-age=3600",
            },
        )
    except VoiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail)
    except Exception:
        logger.exception("TTS failed unexpectedly")
        raise HTTPException(status_code=502, detail="Cloud text-to-speech service failed.")


@app.post("/api/voice_ask")
async def voice_ask(
    request: Request,
    phone: str = Query("esp32"),
    session_id: str = Query("voice"),
    lang: str = Query("auto"),
    provider: str = Query("auto"),
):
    """
    Single-request ESP32 endpoint: raw audio/wav -> STT -> RAG -> parallel sentence TTS -> single clean WAV.
    Eliminates 2 extra Wi-Fi/TCP round-trips while keeping standard playWav() playback (zero I2S hum).
    """
    audio_bytes = await request.body()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Audio recording is empty.")
    if len(audio_bytes) > MAX_AUDIO_FILE_SIZE:
        raise HTTPException(status_code=400, detail="Audio file exceeds the 25 MB limit.")

    cfg = get_settings()
    try:
        stt = await asyncio.to_thread(
            transcribe_audio_sync,
            cfg=cfg,
            audio_bytes=audio_bytes,
            mime_type="audio/wav",
            ext=".wav",
            upload_name="esp32_rec.wav",
            language=lang,
            provider=provider,
        )
    except VoiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail)

    transcript = (stt.get("text") or "").strip()
    if not transcript:
        raise HTTPException(status_code=422, detail="No clear speech recognized.")

    logger.info("Voice ask transcript (%s/%s): %s", stt.get("provider"), stt.get("language"), transcript)

    rag_res = await answer_sync(transcript, phone.strip() or "esp32", session_id.strip() or "voice", lang=lang)
    answer = (rag_res.get("answer") or "").strip()
    if not answer:
        raise HTTPException(status_code=502, detail="Empty response from assistant.")

    clean_text = sanitize_text_for_tts(answer)
    if not clean_text:
        raise HTTPException(status_code=400, detail="No speakable text found.")

    tts_lang, _ = resolve_tts_language(clean_text, lang)
    chunk_limit = 700 if tts_lang == "pa-IN" else 420
    chunks = split_text_for_tts_chunks(clean_text, max_chunk_chars=chunk_limit)

    try:
        results = await asyncio.gather(
            *[
                asyncio.to_thread(
                    synthesize_speech_sync,
                    cfg=cfg,
                    text=c,
                    language=tts_lang,
                )
                for c in chunks
            ]
        )
    except VoiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail)

    from urllib.parse import quote

    pcm_parts = [wav_to_pcm_bytes(r["audio_bytes"]) for r in results]
    final_wav = pcm_to_wav_bytes(b"".join(pcm_parts), sample_rate=24000)

    return Response(
        content=final_wav,
        media_type="audio/wav",
        headers={
            "X-TTS-Language": tts_lang,
            "X-TTS-Chunks": str(len(chunks)),
            "X-Transcript": quote(transcript[:400], safe=""),
            "X-Answer": quote(answer[:1800], safe=""),
        },
    )


@app.get("/api/history")
async def history(
    phone: str = Query(...),
    session_id: str = Query(...),
    limit: int = Query(200),
):
    """Return saved chat messages for a session."""
    rows = await get_session_history(phone, session_id, limit)

    safe_rows = []
    for r in rows:
        r = dict(r)
        created_at = r.get("created_at")
        if created_at is not None and hasattr(created_at, "isoformat"):
            r["created_at"] = created_at.isoformat()
        safe_rows.append(r)

    return JSONResponse(safe_rows)


@app.get("/api/sessions")
async def sessions(phone: str = Query(...)):
    """Return list of session IDs for a user."""
    sess = await list_sessions(phone)
    return {"sessions": sess}


@app.get("/api/get_or_create_session")
async def get_or_create_session(phone: str = Query(...)):
    """
    Returns the active session for a phone/guest ID,
    or creates a new one if none exists.
    """
    if not phone:
        raise HTTPException(status_code=400, detail="phone is required")

    try:
        sess = await get_or_create_session_id(phone)
        logger.info("Session resolved (has_session=%s)", bool(sess))
        return {"session": sess}
    except Exception:
        logger.exception("Failed to get_or_create_session")
        raise HTTPException(status_code=500, detail="Session service unavailable")


@app.post("/api/close_session")
async def close_session_api(phone: str | None = Query(default=None)):
    """Close all active sessions for a phone/guest ID."""
    if not phone:
        raise HTTPException(status_code=400, detail="Phone is required")

    try:
        session_ids: List[str] = await close_session_for_phone(phone)

        if not session_ids:
            logger.warning("[API] No active sessions found to close")
            return {"closed": False, "mode": "phone", "session_ids": []}

        closed = await clear_redis_session(phone, session_ids)
        logger.info("[API] Closed %d session(s), Redis cleared=%s", len(session_ids), closed)

        return {"closed": closed, "mode": "phone", "session_ids": session_ids}

    except Exception:
        logger.exception("Failed to close session")
        raise HTTPException(status_code=500, detail="Failed to close session")


# ── Serve React frontend (built files) ──────────────────────
if os.path.isdir("support_ui/dist"):
    app.mount("/", StaticFiles(directory="support_ui/dist", html=True), name="static")


@app.exception_handler(404)
async def not_found_handler(request: Request, exc: HTTPException):
    if request.url.path.startswith("/api"):
        return JSONResponse(status_code=404, content={"detail": "Not found"})
    if os.path.exists("support_ui/dist/index.html"):
        return FileResponse("support_ui/dist/index.html")
    return JSONResponse(status_code=404, content={"detail": "Not found"})
