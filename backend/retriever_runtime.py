"""
backend/retriever_runtime.py — Lazy Sample/Full-Isolated HybridRetriever Singleton
==================================================================================
Loads the configured index bundle based on `ACTIVE_INDEX_MODE` (`sample` by default):
- `sample`: `data/sample_index/phase4b_sample.faiss` + `data/gndec_assistant.db`
- `full`:   `data/full_index/full_corpus.faiss` + `data/gndec_full.db`

Never mixes sample and full artifacts, never falls back silently from `full` to
`sample`, and never imports any legacy local-ML modules.
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Optional

from .config import Settings, get_settings
from .embeddings import GeminiEmbeddingProvider, get_embedding_provider
from .hybrid_retriever import HybridRetriever
from .sqlite_store import SQLiteDocumentStore

logger = logging.getLogger(__name__)

_LOCK = threading.Lock()
_RETRIEVER: Optional[HybridRetriever] = None
_STORE: Optional[SQLiteDocumentStore] = None


def resolve_index_configuration(settings: Optional[Settings] = None) -> dict[str, object]:
    """Return isolated `(mode, index_dir, prefix, db_path)` for the configured index."""
    cfg = settings or get_settings()
    mode = (getattr(cfg, "active_index_mode", "sample") or "sample").strip().lower()
    if mode == "full":
        return {
            "mode": "full",
            "index_dir": Path(getattr(cfg, "full_index_dir", Path(cfg.data_dir) / "full_index")),
            "prefix": str(getattr(cfg, "full_index_prefix", "full_corpus")),
            "db_path": Path(getattr(cfg, "full_sqlite_db_path", Path(cfg.data_dir) / "gndec_full.db")),
        }
    if mode == "sample":
        return {
            "mode": "sample",
            "index_dir": Path(getattr(cfg, "sample_index_dir", Path(cfg.data_dir) / "sample_index")),
            "prefix": str(getattr(cfg, "sample_index_prefix", "phase4b_sample")),
            "db_path": Path(cfg.sqlite_db_path),
        }
    raise ValueError(f"Unsupported active_index_mode={mode!r}. Expected 'sample' or 'full'.")


def get_runtime_store(*, settings: Optional[Settings] = None) -> SQLiteDocumentStore:
    """Return shared SQLiteDocumentStore bound to configured SQLITE_DB_PATH."""
    global _STORE
    cfg = settings or get_settings()
    with _LOCK:
        if _STORE is None or Path(_STORE.db_path) != Path(cfg.sqlite_db_path):
            _STORE = SQLiteDocumentStore(db_path=cfg.sqlite_db_path, settings=cfg)
        return _STORE


def get_hybrid_retriever(
    *,
    settings: Optional[Settings] = None,
    embedding_provider: Optional[GeminiEmbeddingProvider] = None,
) -> HybridRetriever:
    """
    Lazily load HybridRetriever strictly for the configured `ACTIVE_INDEX_MODE`
    (`sample` by default). Never switches to full index unless configured.
    """
    global _RETRIEVER
    if _RETRIEVER is not None:
        return _RETRIEVER

    cfg = settings or get_settings()
    if cfg.allow_local_models:
        logger.warning("ALLOW_LOCAL_MODELS is true in config, but runtime strictly uses cloud Gemini+FAISS.")

    with _LOCK:
        if _RETRIEVER is not None:
            return _RETRIEVER

        spec = resolve_index_configuration(cfg)
        mode = str(spec["mode"])
        index_dir = Path(spec["index_dir"])
        prefix = str(spec["prefix"])
        db_path = Path(spec["db_path"])

        store = SQLiteDocumentStore(db_path=db_path, settings=cfg)
        provider = embedding_provider or get_embedding_provider(settings=cfg)

        faiss_file = index_dir / f"{prefix}.faiss"
        manifest_file = index_dir / f"{prefix}_manifest.json"

        if mode == "full":
            retriever = HybridRetriever.load_index_bundle(
                index_dir,
                store,
                prefix=prefix,
                embedding_provider=provider,
                expected_dimension=provider.dimension,
            )
            logger.info(
                "Loaded FULL HybridRetriever bundle (%d chunks, dim=%d) from %s",
                retriever.chunk_count,
                retriever.dimension,
                faiss_file,
            )
        elif faiss_file.exists() and manifest_file.exists():
            retriever = HybridRetriever.load_index_bundle(
                index_dir,
                store,
                prefix=prefix,
                embedding_provider=provider,
                expected_dimension=provider.dimension,
            )
            logger.info(
                "Loaded sample HybridRetriever from bundle (%d chunks, dim=%d)",
                retriever.chunk_count,
                retriever.dimension,
            )
        else:
            retriever = HybridRetriever.from_sqlite_store(
                store,
                embedding_model=provider.model,
                embedding_dim=provider.dimension,
                embedding_provider=provider,
            )
            logger.info(
                "Loaded sample HybridRetriever from SQLite (%d chunks, dim=%d)",
                retriever.chunk_count,
                retriever.dimension,
            )

        _RETRIEVER = retriever
        return _RETRIEVER


def set_runtime_retriever(retriever: Optional[HybridRetriever]) -> None:
    """Override the active HybridRetriever instance (for deterministic offline tests)."""
    global _RETRIEVER
    with _LOCK:
        _RETRIEVER = retriever


def reset_runtime_retriever() -> None:
    """Clear cached singleton retriever and store references."""
    global _RETRIEVER, _STORE
    with _LOCK:
        _RETRIEVER = None
        _STORE = None
