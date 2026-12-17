"""
backend/indexer.py — Resumable Batched Cloud Indexing Coordinator
===============================================================
Coordinates chunking (`backend/chunking.py`), persistent SQLite tracking
(`backend/sqlite_store.py`), and Gemini `RETRIEVAL_DOCUMENT` embeddings
(`backend/embeddings.py`) with per-batch transactional commits so interrupted
runs can resume cleanly without re-embedding unchanged chunks.
"""

from __future__ import annotations

import logging
import time
import uuid
from datetime import date
from typing import Any, Callable, Optional, Sequence

from .chunking import chunk_records, validate_chunks
from .embeddings import (
    EmbeddingRateLimitError,
    GeminiEmbeddingProvider,
    SlidingWindowQuotaLimiter,
    estimate_token_count,
    get_embedding_provider,
)
from .sqlite_store import SQLiteDocumentStore

logger = logging.getLogger(__name__)


def prepare_documents_for_indexing(
    store: SQLiteDocumentStore,
    records: Sequence[dict[str, Any]],
    *,
    target_size: int = 1000,
    overlap: int = 150,
    embedding_model: str = "gemini-embedding-001",
    embedding_dim: int = 768,
    reference_date: Optional[date] = None,
    tx_batch_size: int = 500,
) -> dict[str, Any]:
    """
    Chunk input records, validate every chunk, and upsert documents/chunks into SQLite
    in bounded transaction slices so concurrent reads/chat writes are not starved.
    """
    chunks = chunk_records(
        records,
        target_size=target_size,
        overlap=overlap,
        reference_date=reference_date,
    )
    val = validate_chunks(chunks)
    if not val["ok"]:
        raise ValueError(f"Chunk validation failed: {val['errors'][:5]}")

    doc_stats = store.upsert_documents(
        records,
        reference_date=reference_date,
        tx_batch_size=tx_batch_size,
    )
    chunk_stats = store.upsert_chunks(
        chunks,
        target_embedding_model=embedding_model,
        target_embedding_dim=embedding_dim,
        tx_batch_size=tx_batch_size,
    )
    return {
        "document_count": len(records),
        "chunk_count": len(chunks),
        "chunk_ids": [c["chunk_id"] for c in chunks],
        "chunks": chunks,
        "doc_upsert": doc_stats,
        "chunk_upsert": chunk_stats,
    }


def _select_token_bounded_batch(
    pending: Sequence[dict[str, Any]],
    *,
    start: int,
    max_items: int,
    max_tokens: int,
) -> list[dict[str, Any]]:
    """Slice next batch bounded by BOTH text count (`max_items`) and token ceiling (`max_tokens`)."""
    batch: list[dict[str, Any]] = []
    running_tokens = 0
    for idx in range(start, min(len(pending), start + max_items)):
        row = pending[idx]
        tok = estimate_token_count(row["text"])
        if batch and (running_tokens + tok > max_tokens):
            break
        batch.append(row)
        running_tokens += tok
        if running_tokens >= max_tokens:
            break
    return batch


def index_pending_chunks(
    store: SQLiteDocumentStore,
    *,
    provider: Optional[GeminiEmbeddingProvider] = None,
    chunk_ids: Optional[Sequence[str]] = None,
    scope: str = "sample",
    batch_size: Optional[int] = None,
    inter_batch_delay_sec: Optional[float] = None,
    max_chunks: Optional[int] = None,
    max_api_calls: Optional[int] = None,
    max_texts_per_min: Optional[int] = None,
    max_tokens_per_min: Optional[int] = None,
    pause_on_rate_limit: bool = False,
    quota_limiter: Optional[SlidingWindowQuotaLimiter] = None,
    run_id: Optional[str] = None,
    on_batch_saved: Optional[Callable[[int, int], None]] = None,
) -> dict[str, Any]:
    """
    Generate Gemini `RETRIEVAL_DOCUMENT` embeddings for pending/errored chunks
    with configurable run limits (`max_chunks`, `max_api_calls`), rolling-minute
    text/token rate limiting, per-batch SQLite commits, and safe pause/resume.
    """
    emb_provider = provider or get_embedding_provider()
    eff_batch_size = int(
        batch_size if batch_size is not None else getattr(emb_provider, "default_batch_size", 16)
    )
    eff_delay = float(
        inter_batch_delay_sec
        if inter_batch_delay_sec is not None
        else getattr(emb_provider, "default_inter_batch_delay_sec", 0.2)
    )
    if eff_batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {eff_batch_size}")
    if eff_delay < 0:
        raise ValueError(f"inter_batch_delay_sec must be >= 0, got {eff_delay}")
    if max_chunks is not None and max_chunks < 0:
        raise ValueError(f"max_chunks must be >= 0, got {max_chunks}")
    if max_api_calls is not None and max_api_calls < 0:
        raise ValueError(f"max_api_calls must be >= 0, got {max_api_calls}")

    eff_max_texts = int(
        max_texts_per_min
        if max_texts_per_min is not None
        else getattr(emb_provider, "default_max_texts_per_min", 80)
    )
    eff_max_tokens = int(
        max_tokens_per_min
        if max_tokens_per_min is not None
        else getattr(emb_provider, "default_max_tokens_per_min", 24000)
    )
    limiter = quota_limiter or SlidingWindowQuotaLimiter(
        max_texts_per_min=eff_max_texts,
        max_tokens_per_min=eff_max_tokens,
    )

    pending = store.get_chunks_needing_indexing(
        embedding_model=emb_provider.model,
        embedding_dim=emb_provider.dimension,
        chunk_ids=chunk_ids,
    )

    total_target = len(chunk_ids) if chunk_ids is not None else store.status_summary()["chunks"]
    skipped_unchanged = max(0, total_target - len(pending))
    active_run_id = run_id or f"{scope}_{uuid.uuid4().hex[:10]}"

    store.start_run(
        run_id=active_run_id,
        scope=scope,
        embedding_model=emb_provider.model,
        embedding_dim=emb_provider.dimension,
        total_chunks=total_target,
    )

    if not pending:
        store.update_run(
            active_run_id,
            status="completed",
            embedded_chunks=0,
            skipped_unchanged=skipped_unchanged,
            failed_chunks=0,
            api_calls=0,
        )
        return {
            "run_id": active_run_id,
            "status": "completed",
            "paused": False,
            "pause_reason": None,
            "embedding_model": emb_provider.model,
            "embedding_dim": emb_provider.dimension,
            "total_target_chunks": total_target,
            "pending_found": 0,
            "remaining_pending": 0,
            "embedded_now": 0,
            "skipped_unchanged": skipped_unchanged,
            "failed_chunks": 0,
            "api_calls": 0,
            "quota_stats": limiter.stats(),
        }

    calls_before = emb_provider.total_api_calls
    embedded_now = 0
    failed_now = 0
    batches_sent = 0
    cursor = 0
    paused = False
    pause_reason: Optional[str] = None
    last_retry_after: Optional[float] = None

    while cursor < len(pending):
        if max_chunks is not None and embedded_now >= max_chunks:
            paused = True
            pause_reason = "max_chunks"
            break
        if max_api_calls is not None and batches_sent >= max_api_calls:
            paused = True
            pause_reason = "max_api_calls"
            break

        max_allowed_items = min(eff_batch_size, limiter.max_texts_per_min)
        if max_chunks is not None:
            max_allowed_items = min(max_allowed_items, max_chunks - embedded_now)
        if max_allowed_items <= 0:
            paused = True
            pause_reason = "max_chunks"
            break

        batch = _select_token_bounded_batch(
            pending,
            start=cursor,
            max_items=max_allowed_items,
            max_tokens=limiter.max_tokens_per_min,
        )
        batch_ids = [b["chunk_id"] for b in batch]
        texts = [b["text"] for b in batch]

        try:
            vectors = emb_provider.embed_documents(
                texts,
                batch_size=len(texts),
                quota_limiter=limiter,
            )
            batches_sent += 1
            for b_id, vec in zip(batch_ids, vectors):
                if len(vec) != emb_provider.dimension:
                    raise ValueError(
                        f"Chunk {b_id} returned {len(vec)} dimensions; expected {emb_provider.dimension}"
                    )
            items = [
                (b["chunk_id"], b["content_hash"], vec)
                for b, vec in zip(batch, vectors)
            ]
            saved = store.save_chunk_embeddings(
                items,
                embedding_model=emb_provider.model,
                embedding_dim=emb_provider.dimension,
            )
            embedded_now += saved
            cursor += len(batch)
            store.update_run(
                active_run_id,
                status="running",
                embedded_chunks=embedded_now,
                skipped_unchanged=skipped_unchanged,
                failed_chunks=failed_now,
                api_calls=emb_provider.total_api_calls - calls_before,
            )
            if on_batch_saved is not None:
                on_batch_saved(embedded_now, len(pending))
        except EmbeddingRateLimitError as exc:
            batches_sent += 1
            last_retry_after = exc.retry_after_sec
            safe_err = f"{type(exc).__name__}: {exc}"
            if pause_on_rate_limit:
                # Leave paused chunks as 'pending' so clean resume picks them up without error penalty
                paused = True
                pause_reason = "rate_limit"
                store.update_run(
                    active_run_id,
                    status="paused",
                    embedded_chunks=embedded_now,
                    skipped_unchanged=skipped_unchanged,
                    failed_chunks=failed_now,
                    api_calls=emb_provider.total_api_calls - calls_before,
                    last_error=safe_err,
                )
                logger.warning(
                    "Indexing paused due to Gemini 429 rate limit (%d saved, %d remaining, retry_after=%s): %s",
                    embedded_now,
                    len(pending) - cursor,
                    last_retry_after,
                    safe_err,
                )
                break
            failed_now += len(batch)
            store.mark_chunks_error(batch_ids, safe_err)
            store.update_run(
                active_run_id,
                status="interrupted",
                embedded_chunks=embedded_now,
                skipped_unchanged=skipped_unchanged,
                failed_chunks=failed_now,
                api_calls=emb_provider.total_api_calls - calls_before,
                last_error=safe_err,
            )
            raise
        except Exception as exc:
            failed_now += len(batch)
            safe_err = f"{type(exc).__name__}: {exc}"
            store.mark_chunks_error(batch_ids, safe_err)
            store.update_run(
                active_run_id,
                status="interrupted",
                embedded_chunks=embedded_now,
                skipped_unchanged=skipped_unchanged,
                failed_chunks=failed_now,
                api_calls=emb_provider.total_api_calls - calls_before,
                last_error=safe_err,
            )
            logger.warning(
                "Indexing interrupted during batch starting at %d (%d saved so far): %s",
                cursor,
                embedded_now,
                safe_err,
            )
            raise

        more_pending = cursor < len(pending)
        hit_next_limit = (
            (max_chunks is not None and embedded_now >= max_chunks)
            or (max_api_calls is not None and batches_sent >= max_api_calls)
        )
        if eff_delay > 0 and more_pending and not hit_next_limit:
            time.sleep(eff_delay)

    remaining_pending = max(0, len(pending) - cursor)
    final_status = "paused" if (paused and remaining_pending > 0) else "completed"
    if final_status == "completed":
        paused = False
        pause_reason = None

    store.update_run(
        active_run_id,
        status=final_status,
        embedded_chunks=embedded_now,
        skipped_unchanged=skipped_unchanged,
        failed_chunks=failed_now,
        api_calls=emb_provider.total_api_calls - calls_before,
        last_error=(f"Paused ({pause_reason})" if final_status == "paused" else None),
    )

    return {
        "run_id": active_run_id,
        "status": final_status,
        "paused": paused,
        "pause_reason": pause_reason,
        "retry_after_sec": last_retry_after,
        "embedding_model": emb_provider.model,
        "embedding_dim": emb_provider.dimension,
        "total_target_chunks": total_target,
        "pending_found": len(pending),
        "remaining_pending": remaining_pending,
        "embedded_now": embedded_now,
        "skipped_unchanged": skipped_unchanged,
        "failed_chunks": failed_now,
        "api_calls": emb_provider.total_api_calls - calls_before,
        "quota_stats": limiter.stats(),
    }
