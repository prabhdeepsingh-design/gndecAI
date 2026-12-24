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
import time
from typing import Any, AsyncGenerator, Dict, List, Optional, Tuple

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

# Temporary cooldown tracker to skip rate-limited or failing models briefly
_MODEL_COOLDOWNS: Dict[str, float] = {}
_model_failure_counts: Dict[str, int] = {}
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


def _mark_model_cooldown(model_name: str, cooldown_sec: float) -> None:
    _MODEL_COOLDOWNS[model_name] = time.time() + cooldown_sec
    logger.warning("Model %s placed on cooldown for %.0fs", model_name, cooldown_sec)


def _is_model_on_cooldown(model_name: str) -> bool:
    return time.time() < _MODEL_COOLDOWNS.get(model_name, 0.0)


def _record_model_failure(model_name: str, cooldown_sec: float) -> None:
    _model_failure_counts[model_name] = _model_failure_counts.get(model_name, 0) + 1
    if _model_failure_counts[model_name] >= _FAILURE_THRESHOLD:
        _mark_model_cooldown(model_name, cooldown_sec)


def _reset_model_failure_count(model_name: str) -> None:
    _model_failure_counts.pop(model_name, None)


def clear_llm_runtime_state() -> None:
    """Reset cooldowns and cached model lists (useful in tests)."""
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


def _record_llm_telemetry(
    telemetry_out: Optional[dict[str, Any]],
    *,
    configured_model: str,
    provider_used: str,
    model_used: str,
    attempted_models: List[str],
    mode: str,
) -> dict[str, Any]:
    failover_used = (model_used != configured_model) or (len(attempted_models) > 1)
    payload: dict[str, Any] = {
        "configured_model": configured_model,
        "provider_used": provider_used,
        "model_used": model_used,
        "failover_used": failover_used,
        "attempted_models": list(attempted_models),
        "mode": mode,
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


def _get_model_tiers(
    settings: Optional[Settings] = None,
    *,
    groq_client_override: Optional[AsyncOpenAI] = None,
) -> List[Tuple[str, AsyncOpenAI, str]]:
    """
    Build prioritized `(provider_name, client, model_name)` targets.
    Strictly enforces `ALLOW_LOCAL_MODELS=false` (never adds Ollama/OmniRoute)
    and keeps Groq as the default primary provider.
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

    # Never initialize local model providers when ALLOW_LOCAL_MODELS is false
    if not cfg.allow_local_models:
        providers = [p for p in providers if p not in ("OLLAMA", "OMNIROUTE")]

    tiers: List[Tuple[str, AsyncOpenAI, str]] = []
    for prov in providers:
        if prov == "GROQ":
            candidate_models = _get_groq_candidate_models(cfg)
            if groq_client_override is not None:
                for model_name in candidate_models:
                    tiers.append(("GROQ", groq_client_override, model_name))
            else:
                groq_keys = cfg.groq_api_keys()
                if not groq_keys:
                    raise LLMConfigError(
                        "GROQ_API_KEY is missing or not configured. Add GROQ_API_KEY to your local `.env` file."
                    )
                for key in groq_keys:
                    client = _build_groq_client(cfg, api_key=key)
                    for model_name in candidate_models:
                        tiers.append(("GROQ", client, model_name))
        elif prov == "NVIDIA":
            # Phase 3 disables NVIDIA unless explicitly configured in a later phase
            logger.info("NVIDIA provider skipped (not enabled in Phase 3 Groq-primary configuration).")
            continue
        else:
            logger.warning("Unknown or disallowed LLM provider skipped: %s", prov)

    if not tiers:
        raise LLMConfigError(
            "No cloud LLM provider is active. Configure GROQ_API_KEY and MODEL_PROVIDER=GROQ in `.env`."
        )
    return tiers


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
    tier_list = _get_model_tiers(cfg, groq_client_override=client_override)

    eff_max_tokens = int(max_tokens if max_tokens is not None else cfg.llm_max_tokens)
    eff_temperature = float(temperature if temperature is not None else cfg.llm_temperature)
    eff_top_p = float(top_p if top_p is not None else cfg.llm_top_p)

    last_error: Optional[LLMError] = None
    tried: set[str] = set()
    attempted_models: list[str] = []

    try:
        for provider_name, client, model_name in tier_list:
            tier_key = f"{provider_name}:{id(client)}:{model_name}"
            if tier_key in tried:
                continue
            tried.add(tier_key)

            if _is_model_on_cooldown(model_name):
                logger.debug("Skipping %s (on cooldown)", model_name)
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

                _reset_model_failure_count(model_name)
                _record_llm_telemetry(
                    telemetry_out,
                    configured_model=cfg.groq_model,
                    provider_used=provider_name,
                    model_used=model_name,
                    attempted_models=attempted_models,
                    mode="sync",
                )
                logger.info("LLM completion succeeded with %s/%s", provider_name, model_name)
                return str(content).strip()

            except Exception as exc:
                classified = _classify_provider_error(provider_name, exc)
                last_error = classified
                logger.warning("LLM error on %s/%s: %s", provider_name, model_name, classified)

                # Authentication errors affect the entire provider key — fail fast without looping models
                if isinstance(classified, LLMAuthError):
                    raise classified

                if isinstance(classified, LLMRateLimitError):
                    _mark_model_cooldown(model_name, cfg.llm_cooldown_sec)
                else:
                    _record_model_failure(model_name, cfg.llm_cooldown_sec)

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
    tier_list = _get_model_tiers(cfg, groq_client_override=client_override)

    eff_max_tokens = int(max_tokens if max_tokens is not None else cfg.llm_max_tokens)
    eff_temperature = float(temperature if temperature is not None else cfg.llm_temperature)
    eff_top_p = float(top_p if top_p is not None else cfg.llm_top_p)

    last_error: Optional[LLMError] = None
    attempted_models: list[str] = []

    try:
        for provider_name, client, model_name in tier_list:
            if _is_model_on_cooldown(model_name):
                logger.debug("Skipping %s stream (on cooldown)", model_name)
                continue

            emitted_any = False
            attempted_models.append(model_name)
            try:
                stream = await client.chat.completions.create(
                    model=model_name,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=eff_max_tokens,
                    temperature=eff_temperature,
                    top_p=eff_top_p,
                    stream=True,
                )

                _reset_model_failure_count(model_name)
                _record_llm_telemetry(
                    telemetry_out,
                    configured_model=cfg.groq_model,
                    provider_used=provider_name,
                    model_used=model_name,
                    attempted_models=attempted_models,
                    mode="stream",
                )
                logger.info("Opened LLM stream with %s/%s", provider_name, model_name)

                async for chunk in stream:
                    choices = getattr(chunk, "choices", None)
                    if not choices:
                        # Safely ignore empty-choices / usage-only / heartbeat chunks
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
                return

            except Exception as exc:
                classified = _classify_provider_error(provider_name, exc)
                last_error = classified
                logger.warning("LLM stream error on %s/%s: %s", provider_name, model_name, classified)

                # Never mix partial tokens from one model with another model's output
                if emitted_any:
                    raise classified

                if isinstance(classified, LLMAuthError):
                    raise classified

                if isinstance(classified, LLMRateLimitError):
                    _mark_model_cooldown(model_name, cfg.llm_cooldown_sec)
                else:
                    _record_model_failure(model_name, cfg.llm_cooldown_sec)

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
