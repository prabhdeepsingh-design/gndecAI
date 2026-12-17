"""Unit tests for CloudflareQwenEmbeddingProvider and primary provider routing."""
from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from backend.config import load_settings
from backend.embeddings import (
    CloudflareQwenEmbeddingProvider,
    EmbeddingDimensionError,
    EmbeddingRateLimitError,
    EmbeddingValidationError,
    get_embedding_provider,
)


class _FakeResponse:
    def __init__(self, status_code: int, payload: dict, headers: dict | None = None, text: str = "") -> None:
        self.status_code = status_code
        self._payload = payload
        self.headers = headers or {}
        self.text = text

    def json(self) -> dict:
        return self._payload


class _FakeSession:
    def __init__(self, responses: list[_FakeResponse]) -> None:
        self._responses = list(responses)
        self.calls = 0

    def post(self, url, headers=None, json=None, timeout=None):
        self.calls += 1
        return self._responses.pop(0)


def test_cloudflare_qwen_primary_factory(monkeypatch) -> None:
    monkeypatch.setenv("EMBEDDING_PROVIDER", "cloudflare")
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "0" * 32)
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "tok_" + "a" * 30)
    cfg = load_settings(reload_env=False, env_file=None)
    assert cfg.embedding_provider == "cloudflare"
    assert cfg.active_embedding_model == "@cf/qwen/qwen3-embedding-0.6b"
    assert cfg.active_embedding_dimension == 1024
    prov = get_embedding_provider(reload_settings=False)
    assert isinstance(prov, CloudflareQwenEmbeddingProvider)


def test_cloudflare_qwen_embed_and_retry() -> None:
    vec = [1.0] * 1024
    sess = _FakeSession([
        _FakeResponse(429, {"success": False}, headers={"Retry-After": "0"}),
        _FakeResponse(200, {"success": True, "result": {"data": [vec]}}),
    ])
    sleeps: list[float] = []
    prov = CloudflareQwenEmbeddingProvider(
        account_id="0" * 32,
        api_token="tok_" + "b" * 30,
        dimension=1024,
        max_retries=2,
        sleep_fn=sleeps.append,
        session=sess,
    )
    out = prov.embed_query("Who is the Principal of GNDEC?")
    assert len(out) == 1024
    assert math.isclose(math.sqrt(sum(x * x for x in out)), 1.0, rel_tol=1e-5)
    assert prov.usage_stats() == {"total_api_calls": 2, "total_texts_embedded": 1, "total_retries": 1}


def test_cloudflare_qwen_rejects_wrong_dim_and_nan() -> None:
    bad_dim_sess = _FakeSession([_FakeResponse(200, {"success": True, "result": {"data": [[0.1] * 768]}})])
    prov = CloudflareQwenEmbeddingProvider(account_id="0" * 32, api_token="tok_" + "b" * 30, session=bad_dim_sess)
    with pytest.raises(EmbeddingDimensionError):
        prov.embed_query("test")

    nan_sess = _FakeSession([_FakeResponse(200, {"success": True, "result": {"data": [[float("nan")] * 1024]}})])
    prov2 = CloudflareQwenEmbeddingProvider(account_id="0" * 32, api_token="tok_" + "b" * 30, session=nan_sess)
    with pytest.raises(EmbeddingValidationError):
        prov2.embed_query("test")


def test_cloudflare_qwen_rate_limit_exhausted() -> None:
    sess = _FakeSession([
        _FakeResponse(429, {"success": False}, headers={"Retry-After": "0"}),
        _FakeResponse(429, {"success": False}, headers={"Retry-After": "0"}),
    ])
    prov = CloudflareQwenEmbeddingProvider(
        account_id="0" * 32,
        api_token="tok_" + "b" * 30,
        max_retries=1,
        sleep_fn=lambda _: None,
        session=sess,
    )
    with pytest.raises(EmbeddingRateLimitError):
        prov.embed_query("test")
