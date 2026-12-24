"""
backend/voice.py — Cloud-Only Multilingual STT & TTS Service (Groq + Gemini)
==========================================================================
Zero local ML or audio libraries. Supports:
  - Speech-to-Text: Groq Whisper (`whisper-large-v3`) & Google Gemini (`gemini-3.5-transcribe`)
    with automatic fallback and isolated optional `GEMINI_API_KEY_SECONDARY` support.
  - Text-to-Speech: Google Gemini (`gemini-3.8-flash-tts`) producing 24 kHz WAV audio for
    Punjabi (Gurmukhi), Hindi (Devanagari), Roman Punjabi, and Indian English, plus bounded
    in-memory LRU caching so audio replays cost zero extra API quota.
"""

from __future__ import annotations

import hashlib
import io
import logging
import os
import re
import tempfile
import threading
import wave
from collections import OrderedDict
from typing import Optional

from .config import Settings, is_secret_configured

logger = logging.getLogger(__name__)

MAX_AUDIO_FILE_SIZE = 25 * 1024 * 1024  # 25 MB
MAX_TTS_INPUT_CHARS = 3000
MAX_TTS_SPOKEN_CHARS = 2000
_TTS_CACHE_MAX_ITEMS = 64

ALLOWED_AUDIO_MIMES: dict[str, str] = {
    "audio/webm": ".webm",
    "audio/mpeg": ".mp3",
    "audio/mp3": ".mp3",
    "audio/mp4": ".m4a",
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/wave": ".wav",
    "audio/x-m4a": ".m4a",
    "audio/m4a": ".m4a",
    "audio/ogg": ".ogg",
    "audio/flac": ".flac",
    "application/octet-stream": ".webm",
}

_WHISPER_LANG_MAP = {
    "en": "en",
    "en-in": "en",
    "en-us": "en",
    "hi": "hi",
    "hi-in": "hi",
    "pa": "pa",
    "pa-in": "pa",
}

_GNDEC_ASCII_WHISPER_PROMPT = (
    "GNDEC, Guru Nanak Dev Engineering College Ludhiana, B.Tech, M.Tech, LEET, Lateral Entry, "
    "MBA, MCA, BCA, BBA, B.Com, B.Voc, B.Arch, JEE Main, CMAT, IKGPTU, TFW, PMS, EWS, NSP, "
    "CSE, ECE, ME, CE, EE, IT, PE, HOD, Applied Sciences, Causmic, admission process, "
    "eligibility, counselling, scholarship, semester fee, syllabus, datesheet, hostel, "
    "library timings, dispensary, attendance, placement, daakhla, vich, kinni, kehde, layi."
)

_GURMUKHI_RE = re.compile(r"[\u0A00-\u0A7F]")
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?(?:</think>|$)", re.IGNORECASE)
_INLINE_CITATION_RE = re.compile(r"\[\s*\d+(?:\s*:\s*[^\]\n]+|\s*,\s*\d+)*\s*\]")
_URL_RE = re.compile(r"https?://\S+")

_tts_cache_lock = threading.Lock()
_tts_audio_cache: OrderedDict[tuple[str, str, str, str], bytes] = OrderedDict()


class VoiceError(RuntimeError):
    """Structured non-sensitive voice service error mapped cleanly to HTTP responses."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = int(status_code)
        self.detail = detail


class VoiceConfigError(VoiceError):
    def __init__(self, detail: str) -> None:
        super().__init__(503, detail)


class VoiceBadInputError(VoiceError):
    def __init__(self, detail: str) -> None:
        super().__init__(400, detail)


class VoiceRateLimitError(VoiceError):
    def __init__(self, detail: str) -> None:
        super().__init__(429, detail)


class VoiceTimeoutError(VoiceError):
    def __init__(self, detail: str) -> None:
        super().__init__(504, detail)


class VoiceAuthError(VoiceError):
    def __init__(self, detail: str) -> None:
        super().__init__(502, detail)


class VoiceProviderError(VoiceError):
    def __init__(self, detail: str, *, status_code: int = 502) -> None:
        super().__init__(status_code, detail)


def normalize_mime_type(raw_content_type: Optional[str]) -> str:
    return (raw_content_type or "").split(";", 1)[0].strip().lower()


def resolve_audio_extension(mime_type: str, filename: Optional[str]) -> str:
    if mime_type != "application/octet-stream" and mime_type in ALLOWED_AUDIO_MIMES:
        return ALLOWED_AUDIO_MIMES[mime_type]
    if filename and "." in filename:
        ext = "." + filename.rsplit(".", 1)[1].strip().lower()
        if ext in {".webm", ".mp3", ".m4a", ".mp4", ".wav", ".ogg", ".flac"}:
            return ext
    return ALLOWED_AUDIO_MIMES.get(mime_type, ".webm")


def _extract_gemini_status_code(exc: Exception) -> Optional[int]:
    for attr in ("code", "status_code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
    msg = str(exc).lower()
    if "429" in msg or "resource_exhausted" in msg or "quota" in msg or "rate limit" in msg:
        return 429
    if "401" in msg or "403" in msg or "api_key_invalid" in msg or "permission_denied" in msg:
        return 401
    if "400" in msg or "invalid_argument" in msg:
        return 400
    if "timeout" in msg or "timed out" in msg or "deadline_exceeded" in msg:
        return 504
    return None


def _map_gemini_error(exc: Exception, *, operation: str) -> VoiceError:
    status = _extract_gemini_status_code(exc)
    if status == 429:
        return VoiceRateLimitError(f"Gemini {operation} free-tier quota limit reached. Please try again shortly.")
    if status in (401, 403):
        return VoiceAuthError(f"Gemini {operation} API key authentication failed.")
    if status == 504:
        return VoiceTimeoutError(f"Gemini {operation} request timed out.")
    if status == 400:
        return VoiceBadInputError(f"Gemini {operation} rejected the input parameters or format.")
    if status in (500, 502, 503):
        return VoiceProviderError(f"Gemini {operation} service temporarily unavailable.", status_code=503)
    return VoiceProviderError(f"Gemini {operation} service failed ({type(exc).__name__}).", status_code=502)


def _build_gemini_v1beta_client(api_key: str, *, timeout_sec: float):
    from google import genai
    from google.genai import types

    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            api_version="v1beta",
            timeout=max(5000, int(timeout_sec * 1000)),
        ),
    )


def transcribe_with_groq_sync(
    *,
    api_key: str,
    timeout_sec: float,
    audio_bytes: bytes,
    ext: str,
    upload_name: str,
    language: str,
) -> dict[str, str]:
    """Transcribe audio bytes synchronously via Groq Whisper (`whisper-large-v3`)."""
    from groq import (
        APIConnectionError,
        APITimeoutError,
        AuthenticationError,
        BadRequestError,
        Groq,
        PermissionDeniedError,
        RateLimitError,
    )

    whisper_lang = _WHISPER_LANG_MAP.get((language or "auto").strip().lower())
    temp_path: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as temp_audio:
            temp_audio.write(audio_bytes)
            temp_path = temp_audio.name

        client = Groq(api_key=api_key, timeout=timeout_sec, base_url="https://api.groq.com")
        kwargs: dict[str, object] = {
            "model": "whisper-large-v3",
            "response_format": "json",
            "prompt": _GNDEC_ASCII_WHISPER_PROMPT,
        }
        if whisper_lang:
            kwargs["language"] = whisper_lang

        with open(temp_path, "rb") as audio_file:
            transcription = client.audio.transcriptions.create(
                file=(upload_name, audio_file.read()),
                **kwargs,
            )
        text = (getattr(transcription, "text", None) or "").strip()
        return {
            "text": text,
            "language": whisper_lang or "auto",
            "model": "whisper-large-v3",
            "provider": "groq",
        }
    except RateLimitError as exc:
        raise VoiceRateLimitError("Speech recognition rate limit reached. Please wait a moment and try again.") from exc
    except (APITimeoutError, TimeoutError) as exc:
        raise VoiceTimeoutError("Speech recognition timed out. Please try a shorter recording.") from exc
    except (AuthenticationError, PermissionDeniedError) as exc:
        raise VoiceAuthError("Speech recognition provider authentication failed.") from exc
    except BadRequestError as exc:
        raise VoiceBadInputError("Could not decode the recorded audio. Please record again clearly.") from exc
    except APIConnectionError as exc:
        raise VoiceProviderError(
            "Could not reach Groq speech service. Check network connection.", status_code=503
        ) from exc
    except Exception as exc:
        logger.exception("Groq transcription failed unexpectedly")
        raise VoiceProviderError("Speech transcription service failed.", status_code=502) from exc
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass


def _build_gemini_stt_instruction(language: str) -> str:
    norm = (language or "auto").strip().lower()
    vocab = (
        "Domain terms (preserve in English Latin script exactly): GNDEC, Guru Nanak Dev Engineering College Ludhiana, "
        "LEET, Lateral Entry, B.Tech, M.Tech, MBA, MCA, BCA, BBA, B.Com, B.Voc, B.Arch, "
        "JEE Main, CMAT, IKGPTU, NSP, CSE, ECE, ME, CE, EE, IT, PE, TFW, PMS, EWS, HOD, "
        "Causmic, APEX, datesheet, hostel, library, dispensary, scholarship, counselling, eligibility, syllabus, placement."
    )
    if norm in ("pa", "pa-in"):
        return (
            "Transcribe the spoken Punjabi audio accurately in Gurmukhi script. "
            "Preserve English technical acronyms and degree/exam names (such as LEET, B.Tech, M.Tech, MBA, MCA, "
            "BCA, BBA, GNDEC, ECE, CSE, IT, TFW, PMS, EWS, JEE, CMAT, IKGPTU, HOD) in English Latin script "
            "instead of writing them phonetically in Gurmukhi. Do not switch to Devanagari Hindi script. "
            f"{vocab} Return ONLY the spoken transcription text with no commentary or timestamps."
        )
    if norm == "pa-latn":
        return (
            "Transcribe the spoken Punjabi audio accurately in Roman Punjabi (Latin script) "
            "exactly as spoken, preserving English academic terms. "
            f"{vocab} Return ONLY the spoken transcription text with no commentary."
        )
    if norm in ("hi", "hi-in"):
        return (
            "Transcribe the spoken Hindi audio accurately in Devanagari script, "
            "preserving English academic acronyms (LEET, B.Tech, M.Tech, GNDEC, CSE, ECE, TFW, PMS, HOD) in English Latin script. "
            f"{vocab} Return ONLY the spoken transcription text with no commentary."
        )
    if norm in ("en", "en-in", "en-us"):
        return (
            "Transcribe the spoken English audio accurately. "
            f"{vocab} Return ONLY the spoken transcription text with no commentary."
        )
    return (
        "Transcribe the spoken audio accurately in the natural script of what was spoken "
        "(Punjabi in Gurmukhi script, Hindi in Devanagari, English in Latin script, or mixed "
        "Punjabi-English). Use ONE consistent Indic script when speaking Punjabi (do not mix Devanagari "
        "Hindi words into a Gurmukhi Punjabi sentence), and preserve English acronyms and degree/exam names "
        "(LEET, B.Tech, M.Tech, MBA, MCA, BCA, BBA, CSE, ECE, IT, TFW, PMS, JEE, CMAT, IKGPTU, GNDEC) "
        "in English Latin script rather than phonetic Gurmukhi/Hindi spelling. "
        f"{vocab} Return ONLY the verbatim spoken transcription text with no commentary or timestamps. "
        "If no clear speech is present, return an empty string."
    )


def transcribe_with_gemini_sync(
    *,
    api_keys: list[str],
    model: str,
    timeout_sec: float,
    audio_bytes: bytes,
    mime_type: str,
    language: str,
) -> dict[str, str]:
    """Transcribe audio bytes via Google Gemini STT (`gemini-3.5-transcribe`), iterating configured keys on 429."""
    from google.genai import types

    if not api_keys:
        raise VoiceConfigError("GEMINI_API_KEY not configured for Gemini speech recognition.")

    part_mime = mime_type if mime_type and mime_type != "application/octet-stream" else "audio/webm"
    instruction = _build_gemini_stt_instruction(language)
    last_error: Optional[VoiceError] = None

    for idx, api_key in enumerate(api_keys):
        try:
            client = _build_gemini_v1beta_client(api_key, timeout_sec=timeout_sec)
            response = client.models.generate_content(
                model=model,
                contents=[
                    instruction,
                    types.Part.from_bytes(data=audio_bytes, mime_type=part_mime),
                ],
            )
            text = (getattr(response, "text", None) or "").strip()
            return {
                "text": text,
                "language": (language or "auto").strip() or "auto",
                "model": model,
                "provider": "gemini",
            }
        except Exception as exc:
            mapped = _map_gemini_error(exc, operation="speech-to-text")
            last_error = mapped
            if idx + 1 < len(api_keys) and isinstance(mapped, (VoiceRateLimitError, VoiceTimeoutError, VoiceProviderError)):
                logger.warning("Gemini STT failed on key #%d (%s); falling back to next key", idx + 1, type(mapped).__name__)
                continue
            raise mapped from exc

    raise last_error or VoiceProviderError("Gemini transcription failed.", status_code=502)


def transcribe_audio_sync(
    *,
    cfg: Settings,
    audio_bytes: bytes,
    mime_type: str,
    ext: str,
    upload_name: str,
    language: str = "auto",
    provider: str = "groq",
) -> dict[str, str]:
    """
    Transcribe audio bytes using `groq`, `gemini`, or `auto` (language-aware primary + fallback).
    Defaults to `groq` when `provider` is omitted so existing direct API callers remain deterministic.
    """
    chosen = (provider or "groq").strip().lower()
    if chosen not in {"groq", "gemini", "auto"}:
        raise VoiceBadInputError(f"Unsupported transcription provider: {chosen}")

    groq_keys = cfg.groq_voice_api_keys()
    groq_ready = bool(groq_keys)
    gemini_keys = cfg.gemini_voice_api_keys()
    gemini_ready = bool(gemini_keys)

    lang_norm = (language or "auto").strip().lower()
    if chosen == "groq":
        if not groq_ready:
            raise VoiceConfigError("GROQ_API_KEY not configured")
        plan = ["groq"]
    elif chosen == "gemini":
        if not gemini_ready:
            raise VoiceConfigError("GEMINI_API_KEY not configured")
        plan = ["gemini"]
    else:
        # Auto mode: prefer Gemini STT for Punjabi / Hindi / automatic mixed speech,
        # and Groq Whisper for English — always falling back if the other provider is available.
        if lang_norm in {"en", "en-in", "en-us"}:
            candidates = ["groq", "gemini"]
        else:
            candidates = ["gemini", "groq"]
        plan = [
            p for p in candidates
            if (p == "groq" and groq_ready) or (p == "gemini" and gemini_ready)
        ]
        if not plan:
            raise VoiceConfigError("Neither GEMINI_API_KEY nor GROQ_API_KEY is configured for transcription.")

    last_error: Optional[VoiceError] = None
    for idx, prov in enumerate(plan):
        try:
            if prov == "groq":
                last_groq_error: Optional[VoiceError] = None
                for key_idx, groq_key in enumerate(groq_keys):
                    try:
                        return transcribe_with_groq_sync(
                            api_key=groq_key,
                            timeout_sec=cfg.groq_timeout_sec,
                            audio_bytes=audio_bytes,
                            ext=ext,
                            upload_name=upload_name,
                            language=language,
                        )
                    except VoiceBadInputError:
                        raise
                    except VoiceError as exc:
                        last_groq_error = exc
                        if key_idx + 1 < len(groq_keys) and isinstance(
                            exc, (VoiceRateLimitError, VoiceTimeoutError, VoiceProviderError)
                        ):
                            logger.warning(
                                "Groq STT failed on key #%d (%s); falling back to next key",
                                key_idx + 1,
                                type(exc).__name__,
                            )
                            continue
                        raise
                raise last_groq_error or VoiceProviderError("Groq transcription failed.", status_code=502)
            return transcribe_with_gemini_sync(
                api_keys=gemini_keys,
                model=cfg.gemini_stt_model,
                timeout_sec=cfg.stt_timeout_sec,
                audio_bytes=audio_bytes,
                mime_type=mime_type,
                language=language,
            )
        except VoiceBadInputError:
            raise
        except VoiceError as exc:
            last_error = exc
            if idx + 1 < len(plan):
                logger.warning("STT provider %s failed (%s); falling back to %s", prov, type(exc).__name__, plan[idx + 1])
                continue
            raise

    raise last_error or VoiceProviderError("Speech transcription service failed.", status_code=502)


def sanitize_text_for_tts(raw_text: str, *, max_chars: int = MAX_TTS_SPOKEN_CHARS) -> str:
    """Strip thinking blocks, citation brackets, URLs, and Markdown noise before speech synthesis."""
    text = _THINK_BLOCK_RE.sub("", raw_text or "")
    text = _INLINE_CITATION_RE.sub("", text)
    text = _URL_RE.sub("", text)
    # Remove fenced code blocks completely and unwrap inline code/markdown decorations
    text = re.sub(r"```[\s\S]*?```", "", text)
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"!\[([^\]]*)\]\([^)]*\)", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"(?m)^#{1,6}\s+", "", text)
    text = re.sub(r"(\*\*|__|\*|_|~~)", "", text)
    # Clean Markdown table borders while keeping cell phrases separated smoothly
    text = re.sub(r"(?m)^\|?[\s:-]+\|[\s|:-]*$", "", text)
    text = text.replace("|", ", ")
    text = re.sub(r"\s+", " ", text).strip()

    if len(text) > max_chars:
        clipped = text[:max_chars]
        last_stop = max(clipped.rfind("।"), clipped.rfind("."), clipped.rfind("?"), clipped.rfind("!"))
        text = clipped[: last_stop + 1].strip() if last_stop >= max_chars // 2 else clipped.rsplit(" ", 1)[0].strip()
    return text


def resolve_tts_language(clean_text: str, requested_language: str = "auto") -> tuple[str, str]:
    """Return `(bcp47_language_code, prompt_prefix)` for Gemini TTS."""
    req = (requested_language or "auto").strip().lower()
    if _GURMUKHI_RE.search(clean_text) or req in {"pa", "pa-in"}:
        return "pa-IN", "Read aloud clearly and naturally in Punjabi:"
    if _DEVANAGARI_RE.search(clean_text) or req in {"hi", "hi-in"}:
        return "hi-IN", "Read aloud clearly and naturally in Hindi:"
    if req == "pa-latn":
        return "pa-IN", "Read aloud clearly in natural Punjabi pronunciation:"
    return "en-IN", "Read aloud clearly in natural Indian English:"


def _pcm_to_wav_bytes(
    pcm_bytes: bytes,
    *,
    sample_rate: int = 24000,
    channels: int = 1,
    sample_width: int = 2,
) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sample_width)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def _extract_sample_rate(mime_type: str, default: int = 24000) -> int:
    match = re.search(r"rate=(\d+)", mime_type or "")
    if match:
        try:
            rate = int(match.group(1))
            if 8000 <= rate <= 48000:
                return rate
        except ValueError:
            pass
    return default


_EDGE_TTS_VOICE_MAP: dict[str, str] = {
    "pa-IN": "pa-IN-GurpreetNeural",
    "hi-IN": "hi-IN-SwaraNeural",
    "en-IN": "en-IN-NeerjaNeural",
}


def synthesize_with_edge_tts_sync(clean_text: str, tts_lang: str) -> tuple[bytes, str]:
    """Fallback free cloud TTS via `edge-tts` + `miniaudio`, returning 24 kHz 16-bit mono WAV."""
    import asyncio
    import edge_tts
    import miniaudio

    edge_voice = _EDGE_TTS_VOICE_MAP.get(tts_lang, "en-IN-NeerjaNeural")

    async def _fetch_mp3() -> bytes:
        comm = edge_tts.Communicate(clean_text, edge_voice)
        chunks: list[bytes] = []
        async for msg in comm.stream():
            if msg.get("type") == "audio" and msg.get("data"):
                chunks.append(msg["data"])
        return b"".join(chunks)

    mp3_bytes = asyncio.run(_fetch_mp3())
    if not mp3_bytes:
        raise VoiceProviderError("Edge TTS returned an empty audio payload.", status_code=502)

    decoded = miniaudio.decode(
        mp3_bytes,
        output_format=miniaudio.SampleFormat.SIGNED16,
        nchannels=1,
        sample_rate=24000,
    )
    wav_bytes = _pcm_to_wav_bytes(decoded.samples.tobytes(), sample_rate=24000, channels=1, sample_width=2)
    return wav_bytes, edge_voice


def synthesize_with_gtts_sync(clean_text: str, lang: str = "pa") -> tuple[bytes, str]:
    """Free unlimited fallback TTS via `gTTS` + `miniaudio`, returning 24 kHz 16-bit mono WAV."""
    import miniaudio
    from gtts import gTTS

    buf = io.BytesIO()
    gTTS(clean_text, lang=lang).write_to_fp(buf)
    mp3_bytes = buf.getvalue()
    if not mp3_bytes:
        raise VoiceProviderError("gTTS returned an empty audio payload.", status_code=502)

    decoded = miniaudio.decode(
        mp3_bytes,
        output_format=miniaudio.SampleFormat.SIGNED16,
        nchannels=1,
        sample_rate=24000,
    )
    wav_bytes = _pcm_to_wav_bytes(decoded.samples.tobytes(), sample_rate=24000, channels=1, sample_width=2)
    return wav_bytes, f"gtts-{lang}"


def split_text_for_tts_chunks(clean_text: str, *, max_chunk_chars: int = 420) -> list[str]:
    """Split cleaned text into sentence-aligned chunks for fast parallel TTS synthesis."""
    text = (clean_text or "").strip()
    if not text:
        return []
    sentences = [s.strip() for s in re.split(r"(?<=[.!?।])\s+", text) if s.strip()]
    if not sentences:
        return [text]

    chunks: list[str] = []
    current = ""
    for sent in sentences:
        if not current:
            current = sent
        elif len(current) + 1 + len(sent) <= max_chunk_chars:
            current = f"{current} {sent}"
        else:
            chunks.append(current)
            current = sent
    if current:
        chunks.append(current)
    return chunks


def wav_to_pcm_bytes(wav_bytes: bytes) -> bytes:
    """Extract raw 16-bit PCM frames from a WAV payload."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        return wf.readframes(wf.getnframes())


def pcm_to_wav_bytes(pcm_bytes: bytes, *, sample_rate: int = 24000) -> bytes:
    """Wrap raw 16-bit mono PCM bytes into a standard WAV container."""
    return _pcm_to_wav_bytes(pcm_bytes, sample_rate=sample_rate, channels=1, sample_width=2)


def clear_tts_cache() -> None:
    """Clear in-memory TTS audio cache (used by tests or reset paths)."""
    with _tts_cache_lock:
        _tts_audio_cache.clear()


def synthesize_speech_sync(
    *,
    cfg: Settings,
    text: str,
    language: str = "auto",
    voice: Optional[str] = None,
) -> dict[str, object]:
    """
    Synthesize spoken audio using Google Gemini TTS (`gemini-3.8-flash-tts`),
    returning WAV bytes (`audio/wav`) and cache/model metadata.
    """
    from google.genai import types

    clean_text = sanitize_text_for_tts(text)
    if not clean_text:
        raise VoiceBadInputError("No speakable text found after cleaning response.")

    api_keys = cfg.gemini_tts_api_keys()
    if not api_keys:
        try:
            wav_bytes, edge_voice = synthesize_with_edge_tts_sync(clean_text, tts_lang)
            return {
                "audio_bytes": wav_bytes,
                "media_type": "audio/wav",
                "model": f"edge-tts/{edge_voice}",
                "language": tts_lang,
                "voice": edge_voice,
                "cache_hit": False,
            }
        except Exception:
            raise VoiceConfigError("GEMINI_API_KEY not configured for cloud text-to-speech.")

    model_name = cfg.gemini_tts_model
    voice_name = (voice or cfg.gemini_tts_voice or "Kore").strip()
    tts_lang, instruction = resolve_tts_language(clean_text, language)

    digest = hashlib.sha256(clean_text.encode("utf-8")).hexdigest()
    cache_key = (model_name, voice_name, tts_lang, digest)
    with _tts_cache_lock:
        cached_wav = _tts_audio_cache.get(cache_key)
        if cached_wav is not None:
            _tts_audio_cache.move_to_end(cache_key)
            return {
                "audio_bytes": cached_wav,
                "media_type": "audio/wav",
                "model": model_name,
                "language": tts_lang,
                "voice": voice_name,
                "cache_hit": True,
            }

    # Use Edge TTS for English/Hindi (free, unlimited); route Punjabi (pa-IN) directly to Gemini TTS key chain
    if tts_lang in ("en-IN", "hi-IN"):
        try:
            wav_bytes, edge_voice = synthesize_with_edge_tts_sync(clean_text, tts_lang)
            with _tts_cache_lock:
                _tts_audio_cache[cache_key] = wav_bytes
                _tts_audio_cache.move_to_end(cache_key)
                while len(_tts_audio_cache) > _TTS_CACHE_MAX_ITEMS:
                    _tts_audio_cache.popitem(last=False)
            return {
                "audio_bytes": wav_bytes,
                "media_type": "audio/wav",
                "model": f"edge-tts/{edge_voice}",
                "language": tts_lang,
                "voice": edge_voice,
                "cache_hit": False,
            }
        except Exception as edge_exc:
            logger.warning("Edge TTS failed (%s); falling back to Gemini TTS", type(edge_exc).__name__)

    candidate_models = [model_name]
    if "gemini-2.5-flash-tts" not in candidate_models:
        candidate_models.append("gemini-2.5-flash-tts")

    last_error: Optional[VoiceError] = None
    for idx, api_key in enumerate(api_keys):
        for current_model in candidate_models:
            try:
                client = _build_gemini_v1beta_client(api_key, timeout_sec=cfg.tts_timeout_sec)
                resp = client.models.generate_content(
                    model=current_model,
                    contents=f"{instruction}\n{clean_text}",
                    config=types.GenerateContentConfig(
                        response_modalities=["AUDIO"],
                        speech_config=types.SpeechConfig(
                            language_code=tts_lang,
                            voice_config=types.VoiceConfig(
                                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice_name)
                            ),
                        ),
                    ),
                )
                candidates = getattr(resp, "candidates", None) or []
                parts = getattr(getattr(candidates[0], "content", None), "parts", None) if candidates else None
                inline_data = getattr(parts[0], "inline_data", None) if parts else None
                raw_audio = getattr(inline_data, "data", None)
                raw_mime = (getattr(inline_data, "mime_type", None) or "").lower()
                if not raw_audio:
                    raise VoiceProviderError("Gemini TTS returned an empty audio payload.", status_code=502)

                if isinstance(raw_audio, str):
                    import base64

                    raw_audio = base64.b64decode(raw_audio)

                if raw_audio.startswith(b"RIFF") or "wav" in raw_mime:
                    wav_bytes = raw_audio
                else:
                    wav_bytes = _pcm_to_wav_bytes(
                        raw_audio,
                        sample_rate=_extract_sample_rate(raw_mime, default=24000),
                    )

                with _tts_cache_lock:
                    _tts_audio_cache[cache_key] = wav_bytes
                    _tts_audio_cache.move_to_end(cache_key)
                    while len(_tts_audio_cache) > _TTS_CACHE_MAX_ITEMS:
                        _tts_audio_cache.popitem(last=False)

                return {
                    "audio_bytes": wav_bytes,
                    "media_type": "audio/wav",
                    "model": current_model,
                    "language": tts_lang,
                    "voice": voice_name,
                    "cache_hit": False,
                }
            except VoiceError as exc:
                last_error = exc
                if isinstance(exc, (VoiceRateLimitError, VoiceTimeoutError, VoiceProviderError)):
                    logger.warning(
                        "Gemini TTS (%s) failed on key #%d (%s); trying next model/key",
                        current_model,
                        idx + 1,
                        type(exc).__name__,
                    )
                    continue
                raise
            except Exception as exc:
                mapped = _map_gemini_error(exc, operation="text-to-speech")
                last_error = mapped
                if isinstance(mapped, (VoiceRateLimitError, VoiceTimeoutError, VoiceProviderError)):
                    logger.warning(
                        "Gemini TTS (%s) failed on key #%d (%s); trying next model/key",
                        current_model,
                        idx + 1,
                        type(mapped).__name__,
                    )
                    continue
                raise mapped from exc

    if isinstance(last_error, (VoiceRateLimitError, VoiceTimeoutError, VoiceProviderError)):
        if tts_lang == "pa-IN":
            try:
                logger.warning("All Gemini TTS keys exhausted (%s); falling back to gTTS (pa)", type(last_error).__name__)
                wav_bytes, gtts_voice = synthesize_with_gtts_sync(clean_text, lang="pa")
                with _tts_cache_lock:
                    _tts_audio_cache[cache_key] = wav_bytes
                    _tts_audio_cache.move_to_end(cache_key)
                    while len(_tts_audio_cache) > _TTS_CACHE_MAX_ITEMS:
                        _tts_audio_cache.popitem(last=False)
                return {
                    "audio_bytes": wav_bytes,
                    "media_type": "audio/wav",
                    "model": "gtts/pa",
                    "language": tts_lang,
                    "voice": gtts_voice,
                    "cache_hit": False,
                }
            except Exception as gtts_exc:
                logger.warning("gTTS Punjabi fallback failed: %s", type(gtts_exc).__name__)
        else:
            try:
                logger.warning("All Gemini TTS keys exhausted (%s); falling back to Edge TTS", type(last_error).__name__)
                wav_bytes, edge_voice = synthesize_with_edge_tts_sync(clean_text, tts_lang)
                with _tts_cache_lock:
                    _tts_audio_cache[cache_key] = wav_bytes
                    _tts_audio_cache.move_to_end(cache_key)
                    while len(_tts_audio_cache) > _TTS_CACHE_MAX_ITEMS:
                        _tts_audio_cache.popitem(last=False)
                return {
                    "audio_bytes": wav_bytes,
                    "media_type": "audio/wav",
                    "model": f"edge-tts/{edge_voice}",
                    "language": tts_lang,
                    "voice": edge_voice,
                    "cache_hit": False,
                }
            except Exception as edge_exc:
                logger.warning("Edge TTS fallback failed: %s", type(edge_exc).__name__)

    raise last_error or VoiceProviderError("Gemini TTS failed.", status_code=502)
