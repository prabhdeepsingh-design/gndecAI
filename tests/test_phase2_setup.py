"""
tests/test_phase2_setup.py — Isolated Phase 2 Cloud-First Config & Embedding Tests
===================================================================================
Runs purely offline with strict mocks for validation/retry checks, and verifies
that zero local AI models (torch, sentence_transformers, transformers, ollama)
are imported or loaded.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def test_config_imports_cleanly_without_secrets(monkeypatch, tmp_path):
    """Settings must load cleanly even when API keys are unset, and never load local models."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("NVIDIA_NIM_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
    monkeypatch.setenv("GEMINI_EMBEDDING_DIMENSION", "768")

    from backend.config import load_settings

    settings = load_settings(reload_env=False, env_file=None)
    assert settings.allow_local_models is False
    assert settings.gemini_embedding_model == "gemini-embedding-001"
    assert settings.gemini_embedding_dimension == 768
    assert settings.use_sqlite is True
    assert settings.gemini_configured is False

    monkeypatch.setenv("GEMINI_API_KEY", "dummy-secret-must-not-leak")
    settings_with_key = load_settings(reload_env=False, env_file=None)
    assert settings_with_key.gemini_configured is True
    assert "dummy-secret-must-not-leak" not in repr(settings_with_key)

    summary = settings.redacted_summary()
    assert "gemini_configured" in summary
    assert summary["gemini_configured"] is False

    for prohibited in ("torch", "sentence_transformers", "transformers", "ollama", "whisper"):
        assert prohibited not in sys.modules, f"Prohibited local module imported: {prohibited}"


def test_config_rejects_invalid_dimension(monkeypatch):
    monkeypatch.setenv("GEMINI_EMBEDDING_DIMENSION", "0")
    from backend.config import load_settings

    with pytest.raises(ValueError, match="GEMINI_EMBEDDING_DIMENSION"):
        load_settings(reload_env=False)


def test_embedding_provider_validation_and_mocked_call(monkeypatch):
    from backend.embeddings import (
        EmbeddingConfigError,
        EmbeddingDimensionError,
        EmbeddingValidationError,
        GeminiEmbeddingProvider,
    )

    # Missing API key fails fast with explicit message
    provider_no_key = GeminiEmbeddingProvider(api_key="", model="gemini-embedding-001", dimension=768)
    with pytest.raises(EmbeddingConfigError):
        provider_no_key.embed_query("Hello GNDEC")

    # Placeholder API key fails fast
    provider_placeholder = GeminiEmbeddingProvider(
        api_key="your_gemini_api_key_here", model="gemini-embedding-001", dimension=768
    )
    with pytest.raises(EmbeddingConfigError):
        provider_placeholder.embed_query("Hello GNDEC")

    # Input validation
    provider = GeminiEmbeddingProvider(api_key="fake-test-key", model="gemini-embedding-001", dimension=768)
    with pytest.raises(EmbeddingValidationError):
        provider.embed_query("   ")
    with pytest.raises(EmbeddingValidationError):
        provider.embed_documents([])

    # Wrong dimension returned by backend raises EmbeddingDimensionError
    class BadDimModels:
        def embed_content(self, **kwargs):
            return SimpleNamespace(embeddings=[SimpleNamespace(values=[0.1, 0.2, 0.3])])

    bad_provider = GeminiEmbeddingProvider(
        api_key="fake-test-key",
        model="gemini-embedding-001",
        dimension=768,
        client=SimpleNamespace(models=BadDimModels()),
    )
    with pytest.raises(EmbeddingDimensionError):
        bad_provider.embed_query("test")

    # Valid 768-dim response is normalized and preserves exact dimension and task_type
    seen_task_types = []

    class GoodModels:
        def embed_content(self, **kwargs):
            seen_task_types.append(kwargs["config"].task_type)
            vec = [float(i + 1) for i in range(768)]
            return SimpleNamespace(embeddings=[SimpleNamespace(values=vec)])

    good_provider = GeminiEmbeddingProvider(
        api_key="fake-test-key",
        model="gemini-embedding-001",
        dimension=768,
        client=SimpleNamespace(models=GoodModels()),
    )
    doc_vec = good_provider.embed_document("GNDEC Ludhiana was established in 1956.")
    q_vec = good_provider.embed_query("When was GNDEC established?")

    assert len(doc_vec) == 768
    assert len(q_vec) == 768
    assert seen_task_types == ["RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"]

    # Transient retry succeeds on second attempt
    calls = {"n": 0}

    class FlakyModels:
        def embed_content(self, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise TimeoutError("temporary network timeout")
            return SimpleNamespace(embeddings=[SimpleNamespace(values=[0.5] * 768)])

    flaky_provider = GeminiEmbeddingProvider(
        api_key="fake-test-key",
        model="gemini-embedding-001",
        dimension=768,
        max_retries=2,
        client=SimpleNamespace(models=FlakyModels()),
    )
    vec_retry = flaky_provider.embed_query("retry test")
    assert len(vec_retry) == 768
    assert calls["n"] == 2
