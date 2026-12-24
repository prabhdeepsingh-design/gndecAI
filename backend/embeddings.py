"""
backend/embeddings.py — Cloud Embedding Provider (Google Gemini API)
==================================================================
Provides lightweight, cloud-only text embeddings via the official `google-genai`
SDK (`gemini-embedding-001`, default 768 dimensions) without loading any local
PyTorch or SentenceTransformer weights.
"""

from __future__ import annotations

import logging
import math
import random
import re
import time
from collections import deque
from typing import Any, Callable, Literal, Optional, Sequence

import numpy as np
import requests

from .config import Settings, get_settings, is_secret_configured

logger = logging.getLogger(__name__)

TaskType = Literal["RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"]
_ALLOWED_TASK_TYPES = {"RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"}
_TRANSIENT_STATUS_CODES = {408, 429, 500, 502, 503, 504}


class EmbeddingError(RuntimeError):
    """Base error for cloud embedding failures."""


class EmbeddingConfigError(EmbeddingError):
    """Raised when Gemini embedding configuration or API key is invalid/missing."""


class EmbeddingValidationError(EmbeddingError, ValueError):
    """Raised when input text or parameters fail validation."""


class EmbeddingDimensionError(EmbeddingError):
    """Raised when returned vector dimensionality does not match configured size."""


class EmbeddingAPIError(EmbeddingError):
    """Raised when the Gemini API fails after retries or returns a non-retryable error."""


class EmbeddingRateLimitError(EmbeddingAPIError):
    """Raised when Gemini API returns 429 / RESOURCE_EXHAUSTED after retry exhaustion."""

    def __init__(self, message: str, *, retry_after_sec: Optional[float] = None) -> None:
        super().__init__(message)
        self.retry_after_sec = retry_after_sec


def estimate_token_count(text: str) -> int:
    """Conservatively estimate input tokens for English/Unicode (including Gurmukhi) text."""
    s = (text or "").strip()
    if not s:
        return 0
    non_ascii = sum(1 for ch in s if ord(ch) > 127)
    ascii_chars = len(s) - non_ascii
    est = math.ceil((ascii_chars / 4.0) + (non_ascii * 0.7))
    return max(1, est)


class SlidingWindowQuotaLimiter:
    """
    Rolling-window rate limiter enforcing BOTH per-minute individual embedding
    texts (`RPM` item quota in `:batchEmbedContents`) and estimated tokens (`TPM`).
    """

    def __init__(
        self,
        *,
        max_texts_per_min: int = 80,
        max_tokens_per_min: int = 24000,
        window_sec: float = 60.0,
        clock_fn: Optional[Callable[[], float]] = None,
        sleep_fn: Optional[Callable[[float], None]] = None,
    ) -> None:
        if max_texts_per_min <= 0:
            raise EmbeddingValidationError(f"max_texts_per_min must be > 0, got {max_texts_per_min}")
        if max_tokens_per_min <= 0:
            raise EmbeddingValidationError(f"max_tokens_per_min must be > 0, got {max_tokens_per_min}")
        self.max_texts_per_min = int(max_texts_per_min)
        self.max_tokens_per_min = int(max_tokens_per_min)
        self.window_sec = float(window_sec)
        self._clock = clock_fn or time.monotonic
        self._sleep = sleep_fn or time.sleep
        self._events: deque[tuple[float, int, int]] = deque()
        self.waits_triggered = 0
        self.total_wait_sec = 0.0
        self.total_texts_recorded = 0
        self.total_tokens_recorded = 0

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_sec
        while self._events and self._events[0][0] <= cutoff:
            self._events.popleft()

    def current_window_usage(self) -> tuple[int, int]:
        """Return `(texts_in_window, tokens_in_window)` at current time."""
        self._prune(self._clock())
        texts_used = sum(ev[1] for ev in self._events)
        tokens_used = sum(ev[2] for ev in self._events)
        return texts_used, tokens_used

    def acquire(self, text_count: int, token_count: int) -> float:
        """
        Wait if needed until `text_count` items and `token_count` estimated tokens
        fit inside the rolling 60s window, then reserve them. Returns waited seconds.
        """
        if text_count <= 0:
            return 0.0
        if text_count > self.max_texts_per_min:
            raise EmbeddingValidationError(
                f"Batch text count ({text_count}) exceeds max_texts_per_min ({self.max_texts_per_min})."
            )
        if token_count > self.max_tokens_per_min:
            raise EmbeddingValidationError(
                f"Batch token count ({token_count}) exceeds max_tokens_per_min ({self.max_tokens_per_min})."
            )

        waited = 0.0
        while True:
            now = self._clock()
            self._prune(now)
            texts_used = sum(ev[1] for ev in self._events)
            tokens_used = sum(ev[2] for ev in self._events)
            if (
                texts_used + text_count <= self.max_texts_per_min
                and tokens_used + token_count <= self.max_tokens_per_min
            ):
                self._events.append((now, int(text_count), int(token_count)))
                self.total_texts_recorded += int(text_count)
                self.total_tokens_recorded += int(token_count)
                return waited

            oldest_ts = self._events[0][0]
            sleep_for = max(0.05, (oldest_ts + self.window_sec) - now + 0.05)
            self.waits_triggered += 1
            self.total_wait_sec += sleep_for
            waited += sleep_for
            self._sleep(sleep_for)

    def stats(self) -> dict[str, Any]:
        texts_used, tokens_used = self.current_window_usage()
        return {
            "max_texts_per_min": self.max_texts_per_min,
            "max_tokens_per_min": self.max_tokens_per_min,
            "texts_in_window": texts_used,
            "tokens_in_window": tokens_used,
            "waits_triggered": self.waits_triggered,
            "total_wait_sec": round(self.total_wait_sec, 3),
            "total_texts_recorded": self.total_texts_recorded,
            "total_tokens_recorded": self.total_tokens_recorded,
        }


def _l2_normalize(vec: Sequence[float]) -> list[float]:
    arr = np.asarray(vec, dtype=np.float32)
    if arr.ndim != 1:
        raise EmbeddingDimensionError(f"Expected 1D embedding vector, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise EmbeddingDimensionError("Embedding vector contains NaN or Inf values.")
    norm = float(np.linalg.norm(arr))
    if norm <= 0.0:
        raise EmbeddingDimensionError("Embedding vector has zero L2 norm.")
    return (arr / norm).tolist()


def _is_rate_limit_error(exc: Exception) -> bool:
    status_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if status_code == 429:
        return True
    msg = str(exc).lower()
    return any(marker in msg for marker in ("429", "rate limit", "resource_exhausted", "resource exhausted", "quota"))


def _extract_server_retry_delay(exc: Exception) -> Optional[float]:
    msg = str(exc)
    for pattern in (
        r"retry in (\d+(?:\.\d+)?)s",
        r"retryDelay['\"]?\s*:\s*['\"](\d+(?:\.\d+)?)s",
        r"retry-after['\"]?\s*:\s*['\"]?(\d+(?:\.\d+)?)",
    ):
        m = re.search(pattern, msg, re.IGNORECASE)
        if m:
            return min(120.0, max(1.0, float(m.group(1)) + 1.0))
    return None


def _is_transient_error(exc: Exception) -> bool:
    status_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if isinstance(status_code, int):
        if status_code in _TRANSIENT_STATUS_CODES:
            return True
        if 400 <= status_code < 500:
            return False

    cur: Optional[BaseException] = exc
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, (TimeoutError, ConnectionError, OSError)):
            return True
        name_low = type(cur).__name__.lower()
        if any(tok in name_low for tok in ("connecterror", "timeout", "readerror", "remoteprotocolerror")):
            return True
        cur = cur.__cause__ or cur.__context__

    msg = str(exc).lower()
    transient_markers = (
        "429",
        "rate limit",
        "resource_exhausted",
        "resource exhausted",
        "temporarily unavailable",
        "timeout",
        "timed out",
        "503",
        "502",
        "504",
        "500",
        "connection reset",
        "connection aborted",
        "getaddrinfo",
        "name resolution",
        "name or service",
        "network is unreachable",
    )
    return any(marker in msg for marker in transient_markers)


class GeminiEmbeddingProvider:
    """
    Reusable cloud embedding client backed by Google GenAI (`gemini-embedding-001`).

    - Uses `RETRIEVAL_DOCUMENT` when indexing documents/chunks.
    - Uses `RETRIEVAL_QUERY` when embedding user search queries.
    - L2-normalizes vectors by default so reduced-dimension (e.g. 768) Matryoshka
      vectors work accurately with cosine similarity / FAISS IndexFlatIP.
    """

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        dimension: Optional[int] = None,
        timeout_sec: Optional[float] = None,
        max_retries: Optional[int] = None,
        normalize: bool = True,
        client: Optional[Any] = None,
        settings: Optional[Settings] = None,
        sleep_fn: Optional[Callable[[float], None]] = None,
    ) -> None:
        cfg = settings or get_settings()

        self._api_key = (api_key if api_key is not None else cfg.gemini_api_key) or ""
        self.model = (model or cfg.gemini_embedding_model).strip()
        self.dimension = int(dimension if dimension is not None else cfg.gemini_embedding_dimension)
        self.timeout_sec = float(
            timeout_sec if timeout_sec is not None else cfg.gemini_embedding_timeout_sec
        )
        self.max_retries = int(
            max_retries if max_retries is not None else cfg.gemini_embedding_max_retries
        )
        self.default_batch_size = int(getattr(cfg, "gemini_embedding_batch_size", 16))
        self.default_max_texts_per_min = int(getattr(cfg, "gemini_embedding_max_texts_per_min", 80))
        self.default_max_tokens_per_min = int(getattr(cfg, "gemini_embedding_max_tokens_per_min", 24000))
        self.default_inter_batch_delay_sec = float(
            getattr(cfg, "gemini_embedding_inter_batch_delay_sec", 0.5)
        )
        self.normalize = normalize
        self._client = client
        self._sleep = sleep_fn or time.sleep
        self.total_api_calls = 0
        self.total_texts_embedded = 0
        self.total_retries = 0
        self.last_retry_after_sec: Optional[float] = None

        if not self.model:
            raise EmbeddingConfigError("GEMINI_EMBEDDING_MODEL must not be empty.")
        if self.dimension <= 0 or self.dimension > 3072:
            raise EmbeddingValidationError(
                f"Embedding dimension must be between 1 and 3072, got {self.dimension}."
            )
        if self.timeout_sec <= 0:
            raise EmbeddingValidationError(f"Timeout must be > 0 seconds, got {self.timeout_sec}.")
        if self.max_retries < 0:
            raise EmbeddingValidationError(f"max_retries must be >= 0, got {self.max_retries}.")

    def _ensure_client(self) -> Any:
        if self._client is not None:
            return self._client

        if not is_secret_configured(self._api_key):
            raise EmbeddingConfigError(
                "GEMINI_API_KEY is missing or still set to a placeholder. "
                "Add your Google Gemini API key to the local `.env` file."
            )

        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise EmbeddingConfigError(
                "google-genai SDK is not installed. Install dependencies with: "
                "pip install -r requirements-cloud.txt"
            ) from exc

        timeout_ms = max(1000, int(round(self.timeout_sec * 1000)))
        self._client = genai.Client(
            api_key=self._api_key.strip(),
            http_options=types.HttpOptions(timeout=timeout_ms),
        )
        return self._client

    @staticmethod
    def _validate_texts(texts: Sequence[str]) -> list[str]:
        if isinstance(texts, str) or not isinstance(texts, Sequence):
            raise EmbeddingValidationError("texts must be a non-empty sequence of strings.")
        if len(texts) == 0:
            raise EmbeddingValidationError("texts must not be empty.")

        cleaned: list[str] = []
        for idx, item in enumerate(texts):
            if not isinstance(item, str):
                raise EmbeddingValidationError(
                    f"Input at index {idx} must be a string, got {type(item).__name__}."
                )
            stripped = item.strip()
            if not stripped:
                raise EmbeddingValidationError(f"Input text at index {idx} must not be empty.")
            cleaned.append(stripped)
        return cleaned

    def _call_with_retry(self, batch: list[str], task_type: TaskType) -> list[list[float]]:
        client = self._ensure_client()
        from google.genai import types

        config = types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=self.dimension,
        )

        last_exc: Optional[Exception] = None
        last_retry_delay: Optional[float] = None
        for attempt in range(self.max_retries + 1):
            try:
                self.total_api_calls += 1
                response = client.models.embed_content(
                    model=self.model,
                    contents=batch if len(batch) > 1 else batch[0],
                    config=config,
                )
                raw_embeddings = getattr(response, "embeddings", None) or []
                if len(raw_embeddings) != len(batch):
                    raise EmbeddingAPIError(
                        f"Expected {len(batch)} embeddings from Gemini API, got {len(raw_embeddings)}."
                    )

                vectors: list[list[float]] = []
                for idx, emb in enumerate(raw_embeddings):
                    values = list(getattr(emb, "values", None) or [])
                    if len(values) != self.dimension:
                        raise EmbeddingDimensionError(
                            f"Vector at index {idx} returned {len(values)} dimensions; "
                            f"expected {self.dimension}."
                        )
                    vectors.append(_l2_normalize(values) if self.normalize else [float(v) for v in values])
                self.total_texts_embedded += len(batch)
                return vectors

            except (EmbeddingConfigError, EmbeddingValidationError, EmbeddingDimensionError):
                raise
            except Exception as exc:
                last_exc = exc
                server_delay = _extract_server_retry_delay(exc)
                last_retry_delay = server_delay
                self.last_retry_after_sec = server_delay
                should_retry = attempt < self.max_retries and _is_transient_error(exc)
                status_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
                logger.warning(
                    "Gemini embedding call failed (attempt %d/%d, status=%s, retry=%s): %s",
                    attempt + 1,
                    self.max_retries + 1,
                    status_code,
                    should_retry,
                    type(exc).__name__,
                )
                if not should_retry:
                    break
                self.total_retries += 1
                delay = (
                    server_delay
                    if server_delay is not None
                    else min(10.0, (0.75 * math.pow(2, attempt)) + random.uniform(0.05, 0.35))
                )
                self._sleep(delay)

        if last_exc is not None and _is_rate_limit_error(last_exc):
            raise EmbeddingRateLimitError(
                f"Gemini embedding rate limit reached ({type(last_exc).__name__}): {last_exc}",
                retry_after_sec=last_retry_delay,
            ) from last_exc

        raise EmbeddingAPIError(
            f"Gemini embedding request failed ({type(last_exc).__name__}): {last_exc}"
        ) from last_exc

    def embed_texts(
        self,
        texts: Sequence[str],
        *,
        task_type: TaskType,
        batch_size: int = 32,
        inter_batch_delay_sec: float = 0.0,
        on_batch_complete: Optional[Callable[[int, int], None]] = None,
        quota_limiter: Optional[SlidingWindowQuotaLimiter] = None,
    ) -> list[list[float]]:
        """Embed a sequence of non-empty texts in bounded, quota-aware batches."""
        if task_type not in _ALLOWED_TASK_TYPES:
            raise EmbeddingValidationError(
                f"task_type must be one of {sorted(_ALLOWED_TASK_TYPES)}, got {task_type!r}."
            )
        if batch_size <= 0:
            raise EmbeddingValidationError(f"batch_size must be > 0, got {batch_size}.")
        if inter_batch_delay_sec < 0:
            raise EmbeddingValidationError("inter_batch_delay_sec must be >= 0.")

        cleaned = self._validate_texts(texts)
        results: list[list[float]] = []
        total = len(cleaned)
        for start in range(0, total, batch_size):
            batch = cleaned[start : start + batch_size]
            if quota_limiter is not None:
                est_tokens = sum(estimate_token_count(t) for t in batch)
                quota_limiter.acquire(len(batch), est_tokens)
            results.extend(self._call_with_retry(batch, task_type=task_type))
            done = min(total, start + len(batch))
            if on_batch_complete is not None:
                on_batch_complete(done, total)
            if inter_batch_delay_sec > 0 and done < total:
                self._sleep(inter_batch_delay_sec)
        return results

    def usage_stats(self) -> dict[str, int]:
        """Return safe non-secret API call counters."""
        return {
            "total_api_calls": self.total_api_calls,
            "total_texts_embedded": self.total_texts_embedded,
            "total_retries": self.total_retries,
        }

    def embed_document(self, text: str) -> list[float]:
        """Embed a single document chunk using `RETRIEVAL_DOCUMENT`."""
        return self.embed_documents([text])[0]

    def embed_documents(
        self,
        texts: Sequence[str],
        *,
        batch_size: int = 32,
        quota_limiter: Optional[SlidingWindowQuotaLimiter] = None,
    ) -> list[list[float]]:
        """Embed one or more document chunks using `RETRIEVAL_DOCUMENT`."""
        return self.embed_texts(
            texts,
            task_type="RETRIEVAL_DOCUMENT",
            batch_size=batch_size,
            quota_limiter=quota_limiter,
        )

    def embed_query(self, query: str) -> list[float]:
        """Embed a single user search query using `RETRIEVAL_QUERY`."""
        if not isinstance(query, str) or not query.strip():
            raise EmbeddingValidationError("Query must be a non-empty string.")
        return self.embed_texts([query], task_type="RETRIEVAL_QUERY", batch_size=1)[0]


class CloudflareQwenEmbeddingProvider:
    """
    Cloudflare Workers AI REST embedding provider (`@cf/qwen/qwen3-embedding-0.6b`).

    - Uses POST https://api.cloudflare.com/client/v4/accounts/{ACCOUNT_ID}/ai/run/@cf/qwen/qwen3-embedding-0.6b
    - Produces L2-normalized 1024-dimensional embeddings for both documents and queries
    - Supports batching, timeouts, retry/backoff on 429/5xx, finite checks, and usage logging
    """

    def __init__(
        self,
        *,
        settings: Optional[Settings] = None,
        account_id: Optional[str] = None,
        api_token: Optional[str] = None,
        model: Optional[str] = None,
        dimension: Optional[int] = None,
        timeout_sec: Optional[float] = None,
        max_retries: Optional[int] = None,
        normalize: bool = True,
        sleep_fn: Callable[[float], None] = time.sleep,
        session: Optional[Any] = None,
    ) -> None:
        cfg = settings or get_settings()
        if account_id is not None or api_token is not None:
            acc = (account_id if account_id is not None else cfg.cloudflare_account_id) or ""
            tok = (api_token if api_token is not None else cfg.cloudflare_api_token) or ""
            self._credentials: list[tuple[str, str]] = (
                [(acc.strip(), tok.strip())]
                if is_secret_configured(acc) and is_secret_configured(tok)
                else []
            )
            self._account_id = acc
            self._api_token = tok
        else:
            self._credentials = cfg.cloudflare_credentials()
            self._account_id = self._credentials[0][0] if self._credentials else (cfg.cloudflare_account_id or "")
            self._api_token = self._credentials[0][1] if self._credentials else (cfg.cloudflare_api_token or "")
        self.model = (model or cfg.cloudflare_embedding_model).strip()
        self.dimension = int(dimension if dimension is not None else cfg.cloudflare_embedding_dimension)
        self.timeout_sec = float(
            timeout_sec if timeout_sec is not None else cfg.cloudflare_embedding_timeout_sec
        )
        self.max_retries = int(
            max_retries if max_retries is not None else cfg.cloudflare_embedding_max_retries
        )
        self.default_batch_size = int(getattr(cfg, "cloudflare_embedding_batch_size", 16))
        self.default_inter_batch_delay_sec = float(
            getattr(cfg, "cloudflare_embedding_inter_batch_delay_sec", 0.2)
        )
        self.normalize = normalize
        self._sleep = sleep_fn
        self._session = session or requests.Session()

        self.total_api_calls = 0
        self.total_texts_embedded = 0
        self.total_retries = 0

        if not self.model:
            raise EmbeddingConfigError("CLOUDFLARE_EMBEDDING_MODEL must not be empty.")
        if self.dimension <= 0:
            raise EmbeddingValidationError(
                f"Cloudflare embedding dimension must be > 0, got {self.dimension}."
            )
        if self.timeout_sec <= 0:
            raise EmbeddingValidationError(f"Timeout must be > 0 seconds, got {self.timeout_sec}.")
        if self.max_retries < 0:
            raise EmbeddingValidationError(f"max_retries must be >= 0, got {self.max_retries}.")

    def _endpoint_url(self, account_id: Optional[str] = None, api_token: Optional[str] = None) -> str:
        acc = account_id if account_id is not None else self._account_id
        tok = api_token if api_token is not None else self._api_token
        if not is_secret_configured(acc) or not is_secret_configured(tok):
            raise EmbeddingConfigError(
                "CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN must be configured in `.env`."
            )
        return (
            f"https://api.cloudflare.com/client/v4/accounts/{acc.strip()}"
            f"/ai/run/{self.model}"
        )

    def _call_with_retry(self, batch: list[str]) -> list[list[float]]:
        creds = self._credentials or (
            [(self._account_id.strip(), self._api_token.strip())]
            if is_secret_configured(self._account_id) and is_secret_configured(self._api_token)
            else []
        )
        if not creds:
            raise EmbeddingConfigError(
                "CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN must be configured in `.env`."
            )

        last_cred_error: Optional[Exception] = None
        for cred_idx, (acc_id, api_tok) in enumerate(creds):
            try:
                return self._call_single_credential_with_retry(batch, acc_id, api_tok)
            except (EmbeddingDimensionError, EmbeddingValidationError, EmbeddingConfigError):
                raise
            except (EmbeddingRateLimitError, EmbeddingAPIError) as exc:
                last_cred_error = exc
                if cred_idx + 1 < len(creds):
                    logger.warning(
                        "Cloudflare embedding failed on account #%d (%s); failing over to secondary account",
                        cred_idx + 1,
                        type(exc).__name__,
                    )
                    continue
                raise

        raise EmbeddingAPIError(f"Cloudflare embedding failed: {last_cred_error}")

    def _call_single_credential_with_retry(
        self, batch: list[str], account_id: str, api_token: str
    ) -> list[list[float]]:
        url = self._endpoint_url(account_id, api_token)
        headers = {
            "Authorization": f"Bearer {api_token.strip()}",
            "Content-Type": "application/json",
        }
        # Conservative truncation <= 12,000 chars (~3,000-4,000 tokens)
        payload = {"text": [t[:12000] for t in batch]}
        last_exc: Optional[Exception] = None

        for attempt in range(self.max_retries + 1):
            try:
                self.total_api_calls += 1
                resp = self._session.post(
                    url,
                    headers=headers,
                    json=payload,
                    timeout=self.timeout_sec,
                )
                status = int(getattr(resp, "status_code", 0))
                if status in _TRANSIENT_STATUS_CODES:
                    retry_after = resp.headers.get("Retry-After") if hasattr(resp, "headers") else None
                    err = EmbeddingRateLimitError(
                        f"Cloudflare embedding HTTP {status}",
                        retry_after_sec=float(retry_after) if retry_after and retry_after.isdigit() else None,
                    ) if status == 429 else EmbeddingAPIError(f"Cloudflare embedding HTTP {status}")
                    raise err
                if status != 200:
                    raise EmbeddingAPIError(
                        f"Cloudflare embedding HTTP {status}: {str(getattr(resp, 'text', ''))[:200]}"
                    )

                data = resp.json()
                if not isinstance(data, dict) or not data.get("success"):
                    raise EmbeddingAPIError(f"Cloudflare embedding API error: {data.get('errors') if isinstance(data, dict) else data}")

                raw_vecs = (data.get("result") or {}).get("data") or []
                if len(raw_vecs) != len(batch):
                    raise EmbeddingAPIError(
                        f"Expected {len(batch)} embeddings from Cloudflare API, got {len(raw_vecs)}."
                    )

                vectors: list[list[float]] = []
                for vec in raw_vecs:
                    floats = [float(x) for x in vec]
                    if len(floats) != self.dimension:
                        raise EmbeddingDimensionError(
                            f"Cloudflare embedding dimension mismatch: expected {self.dimension}, got {len(floats)}."
                        )
                    if not all(math.isfinite(x) for x in floats):
                        raise EmbeddingValidationError("Cloudflare embedding contains NaN or Inf values.")
                    vectors.append(_l2_normalize(floats) if self.normalize else floats)

                self.total_texts_embedded += len(batch)
                logger.debug(
                    "Cloudflare Qwen embedded batch=%d dim=%d total_calls=%d",
                    len(batch),
                    self.dimension,
                    self.total_api_calls,
                )
                return vectors
            except (EmbeddingDimensionError, EmbeddingValidationError, EmbeddingConfigError):
                raise
            except (requests.Timeout, requests.ConnectionError, EmbeddingAPIError) as exc:
                last_exc = exc
                is_rate = isinstance(exc, EmbeddingRateLimitError)
                is_transient = is_rate or isinstance(exc, (requests.Timeout, requests.ConnectionError)) or (
                    "HTTP 5" in str(exc) or "HTTP 408" in str(exc)
                )
                if attempt < self.max_retries and is_transient:
                    self.total_retries += 1
                    base_wait = exc.retry_after_sec if (is_rate and exc.retry_after_sec) else min(15.0, (1.5 ** attempt))
                    jitter = random.uniform(0.0, 0.3)
                    logger.warning(
                        "Cloudflare embedding retry %d/%d after %s (sleep %.2fs)",
                        attempt + 1,
                        self.max_retries,
                        type(exc).__name__,
                        base_wait + jitter,
                    )
                    self._sleep(base_wait + jitter)
                    continue
                if is_rate:
                    raise
                raise EmbeddingAPIError(f"Cloudflare embedding request failed: {exc}") from exc

        raise EmbeddingAPIError(f"Cloudflare embedding failed after retries: {last_exc}")

    def embed_texts(
        self,
        texts: Sequence[str],
        *,
        task_type: TaskType = "RETRIEVAL_DOCUMENT",
        batch_size: int = 16,
        quota_limiter: Optional[SlidingWindowQuotaLimiter] = None,
    ) -> list[list[float]]:
        if task_type not in _ALLOWED_TASK_TYPES:
            raise EmbeddingValidationError(f"Invalid task_type={task_type!r}.")
        if batch_size <= 0 or batch_size > 100:
            raise EmbeddingValidationError("batch_size must be between 1 and 100.")
        cleaned = GeminiEmbeddingProvider._validate_texts(texts)

        all_vectors: list[list[float]] = []
        total_batches = (len(cleaned) + batch_size - 1) // batch_size
        for batch_idx in range(total_batches):
            start = batch_idx * batch_size
            batch = cleaned[start : start + batch_size]
            if quota_limiter is not None:
                est_tokens = sum(estimate_token_count(t) for t in batch)
                quota_limiter.acquire(len(batch), est_tokens)
            all_vectors.extend(self._call_with_retry(batch))
            if batch_idx + 1 < total_batches and self.default_inter_batch_delay_sec > 0:
                self._sleep(self.default_inter_batch_delay_sec)
        return all_vectors

    def usage_stats(self) -> dict[str, int]:
        return {
            "total_api_calls": self.total_api_calls,
            "total_texts_embedded": self.total_texts_embedded,
            "total_retries": self.total_retries,
        }

    def embed_document(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]

    def embed_documents(
        self,
        texts: Sequence[str],
        *,
        batch_size: int = 16,
        quota_limiter: Optional[SlidingWindowQuotaLimiter] = None,
    ) -> list[list[float]]:
        return self.embed_texts(
            texts,
            task_type="RETRIEVAL_DOCUMENT",
            batch_size=batch_size,
            quota_limiter=quota_limiter,
        )

    def embed_query(self, query: str) -> list[float]:
        if not isinstance(query, str) or not query.strip():
            raise EmbeddingValidationError("Query must be a non-empty string.")
        return self.embed_texts([query], task_type="RETRIEVAL_QUERY", batch_size=1)[0]


def get_embedding_provider(
    *, settings: Optional[Settings] = None, reload_settings: bool = False
) -> CloudflareQwenEmbeddingProvider | GeminiEmbeddingProvider:
    """Factory returning the configured primary embedding provider (Cloudflare Qwen by default)."""
    cfg = settings or get_settings(reload=reload_settings)
    if cfg.embedding_provider == "cloudflare":
        return CloudflareQwenEmbeddingProvider(settings=cfg)
    if cfg.embedding_provider == "gemini":
        return GeminiEmbeddingProvider(settings=cfg)
    raise EmbeddingConfigError(
        f"Unsupported EMBEDDING_PROVIDER={cfg.embedding_provider!r}. Expected 'cloudflare' or 'gemini'."
    )
