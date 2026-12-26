# backend/llm/llm.py
"""
Cloud-First LLM Interface (Groq Primary)
========================================
Routes text generation and streaming through Groq's OpenAI-compatible cloud API.
Respects `ALLOW_LOCAL_MODELS=false`: never initializes or calls local Ollama or
localhost OmniRoute runtimes, and keeps NVIDIA disabled unless explicitly enabled.
"""

from __future__ import annotations

import asyncio
from contextvars import ContextVar
import inspect
import logging
import threading
import time
from typing import Any, AsyncGenerator, Dict, List, Optional, Tuple, Union

from openai import (
    APIConnectionError,
    APITimeoutError,
    AsyncOpenAI,
    AuthenticationError,
    BadRequestError,
    PermissionDeniedError,
    RateLimitError,
)

from ..config import Settings, get_settings, is_secret_configured

logger = logging.getLogger(__name__)

# Temporary cooldown tracker keyed by (provider, key_slot, model_name)
# Never store or log actual API key strings here.
CooldownKey = Tuple[str, int, str]
_COOLDOWN_LOCK = threading.Lock()
_MODEL_COOLDOWNS: Dict[Union[CooldownKey, str], float] = {}
_model_failure_counts: Dict[Union[CooldownKey, str], int] = {}
_FAILURE_THRESHOLD = 3

# Groq live-discovered chat model cache
_GROQ_MODELS_CACHE: List[str] = []
_GROQ_MODELS_CACHE_TIMESTAMP: float = 0.0

# Non-chat model ID fragments returned by Groq /v1/models that must never be
# sent to /v1/chat/completions
_NON_CHAT_MODEL_MARKERS = (
    "whisper",
    "orpheus",
    "tts",
    "prompt-guard",
    "safeguard",
    "guard",
    "embed",
)

# Verified fallback Groq text-generation models (used if /v1/models discovery fails)
GROQ_MODEL_FALLBACK = [
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
]


class LLMError(RuntimeError):
    """Base non-sensitive exception for cloud LLM failures."""


class LLMConfigError(LLMError):
    """Raised when provider configuration or API key is missing or disallowed."""


class LLMAuthError(LLMError):
    """Raised when the provider rejects the API key (401/403)."""


class LLMRateLimitError(LLMError):
    """Raised when the provider throttles requests (429 / TPD / TPM)."""


class LLMTimeoutError(LLMError):
    """Raised when the provider call times out."""


class LLMProviderError(LLMError):
    """Raised for other temporary or upstream provider errors."""


def _is_chat_model_id(model_id: str) -> bool:
    mid = (model_id or "").strip().lower()
    if not mid:
        return False
    return not any(marker in mid for marker in _NON_CHAT_MODEL_MARKERS)


def _normalize_cooldown_key(
    model_or_key: Union[CooldownKey, str],
    *,
    provider: str = "GROQ",
    key_slot: int = 0,
) -> CooldownKey:
    if isinstance(model_or_key, tuple) and len(model_or_key) == 3:
        return (str(model_or_key[0]), int(model_or_key[1]), str(model_or_key[2]))
    return (str(provider), int(key_slot), str(model_or_key))


def _mark_model_cooldown(
    model_name: Union[CooldownKey, str],
    cooldown_sec: float,
    *,
    provider: str = "GROQ",
    key_slot: int = 0,
) -> None:
    ckey = _normalize_cooldown_key(model_name, provider=provider, key_slot=key_slot)
    with _COOLDOWN_LOCK:
        _MODEL_COOLDOWNS[ckey] = time.time() + cooldown_sec
    logger.warning(
        "Model %s (provider=%s, key_slot=%d) placed on cooldown for %.0fs",
        ckey[2],
        ckey[0],
        ckey[1],
        cooldown_sec,
    )


def _is_model_on_cooldown(
    model_name: Union[CooldownKey, str],
    *,
    provider: str = "GROQ",
    key_slot: int = 0,
) -> bool:
    ckey = _normalize_cooldown_key(model_name, provider=provider, key_slot=key_slot)
    with _COOLDOWN_LOCK:
        return time.time() < _MODEL_COOLDOWNS.get(ckey, 0.0)


def _record_model_failure(
    model_name: Union[CooldownKey, str],
    cooldown_sec: float,
    *,
    provider: str = "GROQ",
    key_slot: int = 0,
) -> None:
    ckey = _normalize_cooldown_key(model_name, provider=provider, key_slot=key_slot)
    should_cooldown = False
    with _COOLDOWN_LOCK:
        cnt = _model_failure_counts.get(ckey, 0) + 1
        _model_failure_counts[ckey] = cnt
        if cnt >= _FAILURE_THRESHOLD:
            _MODEL_COOLDOWNS[ckey] = time.time() + cooldown_sec
            should_cooldown = True
    if should_cooldown:
        logger.warning(
            "Model %s (provider=%s, key_slot=%d) placed on cooldown for %.0fs",
            ckey[2],
            ckey[0],
            ckey[1],
            cooldown_sec,
        )


def _reset_model_failure_count(
    model_name: Union[CooldownKey, str],
    *,
    provider: str = "GROQ",
    key_slot: int = 0,
) -> None:
    ckey = _normalize_cooldown_key(model_name, provider=provider, key_slot=key_slot)
    with _COOLDOWN_LOCK:
        _model_failure_counts.pop(ckey, None)


def clear_llm_runtime_state() -> None:
    """Reset cooldowns and cached model lists (useful in tests)."""
    with _COOLDOWN_LOCK:
        _MODEL_COOLDOWNS.clear()
        _model_failure_counts.clear()
    _GROQ_MODELS_CACHE.clear()
    global _GROQ_MODELS_CACHE_TIMESTAMP
    _GROQ_MODELS_CACHE_TIMESTAMP = 0.0
    _LAST_LLM_TELEMETRY.set(None)


_LAST_LLM_TELEMETRY: ContextVar[Optional[dict[str, Any]]] = ContextVar(
    "_LAST_LLM_TELEMETRY", default=None
)


def get_last_llm_telemetry() -> dict[str, Any]:
    """Return telemetry from the latest cloud LLM call in the current async context."""
    return dict(_LAST_LLM_TELEMETRY.get() or {})


async def _close_owned_clients(
    tiers: List[Tuple[str, Any, str]],
    *,
    owned: bool,
) -> None:
    """Close internally constructed AsyncOpenAI/httpx clients while their event loop is open."""
    if not owned:
        return
    seen_ids: set[int] = set()
    for _, client, _ in tiers:
        if client is None or id(client) in seen_ids:
            continue
        seen_ids.add(id(client))
        close_fn = getattr(client, "close", None)
        if not callable(close_fn):
            continue
        try:
            res = close_fn()
            if inspect.isawaitable(res):
                await res
        except Exception as exc:
            logger.debug("Ignoring async client close error (%s): %s", type(exc).__name__, exc)


def _safe_token_int(value: Any) -> int:
    if value is None or isinstance(value, bool):
        return 0
    try:
        iv = int(value)
        return iv if iv >= 0 else 0
    except (TypeError, ValueError):
        return 0


def _extract_usage_dict(usage_obj: Any) -> dict[str, int]:
    """Safely extract token usage fields without estimating or fabricating counts."""
    if usage_obj is None:
        return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    if isinstance(usage_obj, dict):
        p = _safe_token_int(usage_obj.get("prompt_tokens"))
        c = _safe_token_int(usage_obj.get("completion_tokens"))
        t = _safe_token_int(usage_obj.get("total_tokens"))
    else:
        p = _safe_token_int(getattr(usage_obj, "prompt_tokens", None))
        c = _safe_token_int(getattr(usage_obj, "completion_tokens", None))
        t = _safe_token_int(getattr(usage_obj, "total_tokens", None))
    return {"prompt_tokens": p, "completion_tokens": c, "total_tokens": t}


def _record_llm_telemetry(
    telemetry_out: Optional[dict[str, Any]],
    *,
    configured_model: str,
    provider_used: str,
    model_used: str,
    attempted_models: List[str],
    mode: str,
    usage: Optional[dict[str, int]] = None,
) -> dict[str, Any]:
    failover_used = (model_used != configured_model) or (len(attempted_models) > 1)
    u = usage if isinstance(usage, dict) else {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    payload: dict[str, Any] = {
        "configured_model": configured_model,
        "provider_used": provider_used,
        "model_used": model_used,
        "failover_used": failover_used,
        "attempted_models": list(attempted_models),
        "mode": mode,
        "prompt_tokens": _safe_token_int(u.get("prompt_tokens")),
        "completion_tokens": _safe_token_int(u.get("completion_tokens")),
        "total_tokens": _safe_token_int(u.get("total_tokens")),
    }
    _LAST_LLM_TELEMETRY.set(dict(payload))
    if telemetry_out is not None:
        telemetry_out.clear()
        telemetry_out.update(payload)
    if failover_used:
        logger.info(
            "LLM failover active (%s): configured=%s -> actual=%s/%s (attempts=%s)",
            mode,
            configured_model,
            provider_used,
            model_used,
            attempted_models,
        )
    return payload


def _build_groq_client(settings: Settings, *, api_key: Optional[str] = None) -> AsyncOpenAI:
    key = (api_key or "").strip() if api_key else ""
    if not key:
        keys = settings.groq_api_keys()
        if not keys:
            raise LLMConfigError(
                "GROQ_API_KEY is missing or not configured. Add GROQ_API_KEY to your local `.env` file."
            )
        key = keys[0]
    return AsyncOpenAI(
        api_key=key,
        base_url=settings.groq_base_url,
        max_retries=0,
        timeout=settings.groq_timeout_sec,
    )


async def fetch_groq_chat_models(client: AsyncOpenAI) -> List[str]:
    """Fetch active text-generation model IDs from Groq, filtering audio/guard models."""
    try:
        models_response = await client.models.list()
        chat_models = [
            m.id
            for m in getattr(models_response, "data", [])
            if getattr(m, "active", True) and _is_chat_model_id(getattr(m, "id", ""))
        ]
        return chat_models
    except (AuthenticationError, PermissionDeniedError) as exc:
        raise LLMAuthError("Groq authentication failed while listing models. Check GROQ_API_KEY.") from exc
    except Exception as exc:
        logger.warning("Failed to list Groq models (%s): falling back to configured models", type(exc).__name__)
        return []


def _classify_provider_error(provider_name: str, exc: Exception) -> LLMError:
    """Translate raw SDK exceptions into clean, non-sensitive LLMError subclasses."""
    if isinstance(exc, LLMError):
        return exc

    status_code = getattr(exc, "status_code", None)
    msg_lower = str(exc).lower()

    if isinstance(exc, (AuthenticationError, PermissionDeniedError)) or status_code in (401, 403):
        return LLMAuthError(
            f"{provider_name} authentication failed. Verify the configured API key in `.env`."
        )

    if isinstance(exc, RateLimitError) or status_code == 429 or "rate limit" in msg_lower or "tpd" in msg_lower:
        return LLMRateLimitError(
            f"{provider_name} rate limit reached. Please wait a moment and try again."
        )

    if isinstance(exc, (APITimeoutError, TimeoutError, asyncio.TimeoutError)) or "timed out" in msg_lower or "timeout" in msg_lower:
        return LLMTimeoutError(f"{provider_name} request timed out. Please try again.")

    if isinstance(exc, APIConnectionError):
        return LLMProviderError(f"Could not connect to {provider_name} cloud API.")

    if isinstance(exc, BadRequestError) or status_code == 400:
        return LLMProviderError(f"{provider_name} rejected the request parameters or model ID.")

    return LLMProviderError(f"{provider_name} temporarily failed ({type(exc).__name__}).")


def _get_groq_candidate_models(settings: Settings) -> List[str]:
    """Build ordered list of Groq chat models, honoring `GROQ_MODEL` first."""
    candidates: list[str] = []
    for m in (settings.groq_model, *settings.groq_model_priority, *GROQ_MODEL_FALLBACK):
        if m and _is_chat_model_id(m) and m not in candidates:
            candidates.append(m)

    if _GROQ_MODELS_CACHE:
        available = set(_GROQ_MODELS_CACHE)
        prioritized = [m for m in candidates if m in available]
        remaining = [m for m in _GROQ_MODELS_CACHE if m not in prioritized]
        if prioritized or remaining:
            return prioritized + remaining

    return candidates


def _get_model_tiers_with_slots(
    settings: Optional[Settings] = None,
    *,
    groq_client_override: Optional[AsyncOpenAI] = None,
) -> List[Tuple[str, int, AsyncOpenAI, str]]:
    """
    Build prioritized `(provider_name, key_slot, client, model_name)` targets.
    Never exposes raw API key strings; slot indices are strictly positional.
    """
    cfg = settings or get_settings()

    if cfg.model_provider in ("OLLAMA", "OMNIROUTE") and not cfg.allow_local_models:
        raise LLMConfigError(
            f"Provider {cfg.model_provider} is disabled because ALLOW_LOCAL_MODELS=false."
        )

    if cfg.model_provider in ("MULTI", "TIERED", "AUTO"):
        providers = list(cfg.provider_priority)
    else:
        providers = [cfg.model_provider]

    if not cfg.allow_local_models:
        providers = [p for p in providers if p not in ("OLLAMA", "OMNIROUTE")]

    tiers: List[Tuple[str, int, AsyncOpenAI, str]] = []
    for prov in providers:
        if prov == "GROQ":
            candidate_models = _get_groq_candidate_models(cfg)
            if groq_client_override is not None:
                for model_name in candidate_models:
                    tiers.append(("GROQ", 0, groq_client_override, model_name))
            else:
                groq_keys = cfg.groq_api_keys()
                if not groq_keys:
                    raise LLMConfigError(
                        "GROQ_API_KEY is missing or not configured. Add GROQ_API_KEY to your local `.env` file."
                    )
                for key_slot, key in enumerate(groq_keys):
                    client = _build_groq_client(cfg, api_key=key)
                    for model_name in candidate_models:
                        tiers.append(("GROQ", key_slot, client, model_name))
        elif prov == "NVIDIA":
            logger.info("NVIDIA provider skipped (not enabled in Phase 3 Groq-primary configuration).")
            continue
        else:
            logger.warning("Unknown or disallowed LLM provider skipped: %s", prov)

    if not tiers:
        raise LLMConfigError(
            "No cloud LLM provider is active. Configure GROQ_API_KEY and MODEL_PROVIDER=GROQ in `.env`."
        )
    return tiers


def _get_model_tiers(
    settings: Optional[Settings] = None,
    *,
    groq_client_override: Optional[AsyncOpenAI] = None,
) -> List[Tuple[str, AsyncOpenAI, str]]:
    """Backwards-compatible 3-tuple view of `_get_model_tiers_with_slots`."""
    return [
        (prov, client, model_name)
        for prov, _, client, model_name in _get_model_tiers_with_slots(
            settings,
            groq_client_override=groq_client_override,
        )
    ]


async def call_model_async(
    prompt: str,
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
    *,
    settings: Optional[Settings] = None,
    client_override: Optional[AsyncOpenAI] = None,
    telemetry_out: Optional[dict[str, Any]] = None,
) -> str:
    """
    Asynchronous cloud LLM call using Groq primary provider with safe error handling
    and deterministic async HTTP client cleanup.
    """
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Prompt must be a non-empty string.")

    cfg = settings or get_settings()
    slotted_tiers = _get_model_tiers_with_slots(cfg, groq_client_override=client_override)
    tier_list = [(p, c, m) for p, _, c, m in slotted_tiers]

    eff_max_tokens = int(max_tokens if max_tokens is not None else cfg.llm_max_tokens)
    eff_temperature = float(temperature if temperature is not None else cfg.llm_temperature)
    eff_top_p = float(top_p if top_p is not None else cfg.llm_top_p)

    last_error: Optional[LLMError] = None
    tried: set[str] = set()
    attempted_models: list[str] = []

    try:
        for provider_name, key_slot, client, model_name in slotted_tiers:
            tier_key = f"{provider_name}:{key_slot}:{id(client)}:{model_name}"
            if tier_key in tried:
                continue
            tried.add(tier_key)

            ckey: CooldownKey = (provider_name, key_slot, model_name)
            if _is_model_on_cooldown(ckey):
                logger.debug("Skipping %s (provider=%s, key_slot=%d on cooldown)", model_name, provider_name, key_slot)
                continue

            attempted_models.append(model_name)
            try:
                completion = await client.chat.completions.create(
                    model=model_name,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=eff_max_tokens,
                    temperature=eff_temperature,
                    top_p=eff_top_p,
                    stream=False,
                )
                choices = getattr(completion, "choices", None) or []
                if not choices or getattr(choices[0], "message", None) is None:
                    raise LLMProviderError(f"{provider_name}/{model_name} returned an empty choices payload.")

                content = choices[0].message.content
                if content is None or not str(content).strip():
                    raise LLMProviderError(f"{provider_name}/{model_name} returned empty content.")

                usage = _extract_usage_dict(getattr(completion, "usage", None))
                _reset_model_failure_count(ckey)
                _record_llm_telemetry(
                    telemetry_out,
                    configured_model=cfg.groq_model,
                    provider_used=provider_name,
                    model_used=model_name,
                    attempted_models=attempted_models,
                    mode="sync",
                    usage=usage,
                )
                logger.info(
                    "LLM completion succeeded with %s/%s (key_slot=%d, total_tokens=%d)",
                    provider_name,
                    model_name,
                    key_slot,
                    usage["total_tokens"],
                )
                return str(content).strip()

            except Exception as exc:
                classified = _classify_provider_error(provider_name, exc)
                last_error = classified
                logger.warning("LLM error on %s/%s (key_slot=%d): %s", provider_name, model_name, key_slot, classified)

                if isinstance(classified, LLMAuthError):
                    raise classified

                if isinstance(classified, LLMRateLimitError):
                    _mark_model_cooldown(ckey, cfg.llm_cooldown_sec)
                else:
                    _record_model_failure(ckey, cfg.llm_cooldown_sec)

                await asyncio.sleep(0.25)

        if last_error is not None:
            raise last_error
        raise LLMProviderError("All configured cloud LLM models are temporarily on cooldown.")
    finally:
        await _close_owned_clients(tier_list, owned=(client_override is None))


async def call_model_async_stream(
    prompt: str,
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
    *,
    settings: Optional[Settings] = None,
    client_override: Optional[AsyncOpenAI] = None,
    telemetry_out: Optional[dict[str, Any]] = None,
) -> AsyncGenerator[str, None]:
    """
    Asynchronous streaming generator using Groq with safe handling of empty or
    missing streaming choices, mid-stream error protection, and client cleanup.
    """
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Prompt must be a non-empty string.")

    cfg = settings or get_settings()
    slotted_tiers = _get_model_tiers_with_slots(cfg, groq_client_override=client_override)
    tier_list = [(p, c, m) for p, _, c, m in slotted_tiers]

    eff_max_tokens = int(max_tokens if max_tokens is not None else cfg.llm_max_tokens)
    eff_temperature = float(temperature if temperature is not None else cfg.llm_temperature)
    eff_top_p = float(top_p if top_p is not None else cfg.llm_top_p)

    last_error: Optional[LLMError] = None
    attempted_models: list[str] = []

    try:
        for provider_name, key_slot, client, model_name in slotted_tiers:
            ckey: CooldownKey = (provider_name, key_slot, model_name)
            if _is_model_on_cooldown(ckey):
                logger.debug("Skipping %s stream (provider=%s, key_slot=%d on cooldown)", model_name, provider_name, key_slot)
                continue

            emitted_any = False
            stream_usage: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            attempted_models.append(model_name)
            try:
                try:
                    stream = await client.chat.completions.create(
                        model=model_name,
                        messages=[{"role": "user", "content": prompt}],
                        max_tokens=eff_max_tokens,
                        temperature=eff_temperature,
                        top_p=eff_top_p,
                        stream=True,
                        stream_options={"include_usage": True},
                    )
                except TypeError:
                    stream = await client.chat.completions.create(
                        model=model_name,
                        messages=[{"role": "user", "content": prompt}],
                        max_tokens=eff_max_tokens,
                        temperature=eff_temperature,
                        top_p=eff_top_p,
                        stream=True,
                    )

                _reset_model_failure_count(ckey)
                _record_llm_telemetry(
                    telemetry_out,
                    configured_model=cfg.groq_model,
                    provider_used=provider_name,
                    model_used=model_name,
                    attempted_models=attempted_models,
                    mode="stream",
                    usage=stream_usage,
                )
                logger.info("Opened LLM stream with %s/%s (key_slot=%d)", provider_name, model_name, key_slot)

                async for chunk in stream:
                    chunk_usage = getattr(chunk, "usage", None)
                    if chunk_usage is not None:
                        stream_usage = _extract_usage_dict(chunk_usage)
                    choices = getattr(chunk, "choices", None)
                    if not choices:
                        # Usage-only or heartbeat chunk
                        continue
                    delta = getattr(choices[0], "delta", None)
                    if delta is None:
                        continue
                    content = getattr(delta, "content", None)
                    if content:
                        emitted_any = True
                        yield content

                if not emitted_any:
                    raise LLMProviderError(f"{provider_name}/{model_name} stream completed with empty content.")

                _record_llm_telemetry(
                    telemetry_out,
                    configured_model=cfg.groq_model,
                    provider_used=provider_name,
                    model_used=model_name,
                    attempted_models=attempted_models,
                    mode="stream",
                    usage=stream_usage,
                )
                return

            except Exception as exc:
                classified = _classify_provider_error(provider_name, exc)
                last_error = classified
                logger.warning("LLM stream error on %s/%s (key_slot=%d): %s", provider_name, model_name, key_slot, classified)

                if emitted_any:
                    raise classified

                if isinstance(classified, LLMAuthError):
                    raise classified

                if isinstance(classified, LLMRateLimitError):
                    _mark_model_cooldown(ckey, cfg.llm_cooldown_sec)
                else:
                    _record_model_failure(ckey, cfg.llm_cooldown_sec)

                await asyncio.sleep(0.25)

        if last_error is not None:
            raise last_error
        raise LLMProviderError("All configured cloud LLM models are temporarily unavailable for streaming.")
    finally:
        await _close_owned_clients(tier_list, owned=(client_override is None))


def call_model_sync(
    prompt: str,
    max_tokens: Optional[int] = None,
    *,
    settings: Optional[Settings] = None,
    client_override: Optional[AsyncOpenAI] = None,
) -> str:
    """Synchronous completion wrapper."""
    return asyncio.run(
        call_model_async(
            prompt,
            max_tokens=max_tokens,
            settings=settings,
            client_override=client_override,
        )
    )
