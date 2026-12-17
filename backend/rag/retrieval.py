"""
Retrieval execution stage — executes lightweight cloud-first hybrid retrieval
(Gemini RETRIEVAL_QUERY + FAISS IndexFlatIP + bilingual BM25 + RRF + trust/
policy/recency/academic metadata ranking) over the Phase 4B SQLite/FAISS store.
"""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any

from ..config import get_settings
from ..retriever_runtime import get_hybrid_retriever
from .contracts import RetrievalInput, RetrievalOutput, RetrievalResult, RetrievalSource

logger = logging.getLogger(__name__)


_ROSTER_LIST_RE = re.compile(
    r"\b(?:all|complete|full|entire|roster|list|every|saare|sari)\b|ਸਾਰੇ|ਸਾਰੀ|ਪੂਰੀ",
    re.IGNORECASE,
)


def _expand_roster_siblings(
    query: str,
    hits: list[dict[str, Any]],
    retriever: Any,
    max_siblings_per_doc: int = 6,
) -> list[dict[str, Any]]:
    """Expand multi-part faculty roster chunks when user asks for all/complete faculty."""
    if not hits or not _ROSTER_LIST_RE.search(query or ""):
        return hits
    all_chunks = getattr(retriever, "_chunks", None)
    if not isinstance(all_chunks, list) or not all_chunks:
        return hits

    seen_ids = {h.get("chunk_id") for h in hits if h.get("chunk_id")}
    expanded = list(hits)
    expanded_parents: set[str] = set()

    for h in hits:
        pid = str(h.get("parent_doc_id") or "")
        cat = str(h.get("category") or "").lower()
        q_title = str(h.get("question") or "").lower()
        if not pid or pid in expanded_parents:
            continue
        if "faculty" not in cat and "roster" not in pid.lower() and "roster" not in q_title:
            continue
        siblings = [
            c for c in all_chunks
            if isinstance(c, dict) and c.get("parent_doc_id") == pid and c.get("chunk_id") not in seen_ids
        ]
        if not siblings or len(siblings) + 1 > max_siblings_per_doc:
            continue
        expanded_parents.add(pid)
        siblings.sort(key=lambda c: int(c.get("chunk_index") or 0))
        for sib in siblings:
            sib_copy = dict(sib)
            sib_copy.setdefault("score", h.get("score"))
            sib_copy.setdefault("rrf_score", h.get("rrf_score"))
            sib_copy.setdefault("dense_score", h.get("dense_score"))
            sib_copy.setdefault("bm25_score", h.get("bm25_score"))
            sib_copy.setdefault("metadata_alignment", h.get("metadata_alignment"))
            expanded.append(sib_copy)
            if sib_copy.get("chunk_id"):
                seen_ids.add(sib_copy["chunk_id"])
    return expanded


def _hit_to_pipeline_doc(hit: dict[str, Any]) -> dict[str, Any]:
    """Normalize a HybridRetriever hit into pipeline document schema without fabricating fields."""
    acad = hit.get("academic_metadata") or {}
    meta = {
        "chunk_id": hit["chunk_id"],
        "parent_doc_id": hit["parent_doc_id"],
        "original_record_id": hit["original_record_id"],
        "source_file": hit["source_file"],
        "category": hit["category"],
        "question": hit.get("question") or acad.get("record_title") or "",
        "section": hit.get("section"),
        "page_ref": hit.get("page_ref"),
        "doc_url": hit.get("doc_url"),
        "last_updated": hit.get("last_updated"),
        "source_trust_level": hit["source_trust_level"],
        "source_classification": hit["source_classification"],
        "source_reliability": hit["source_reliability"],
        "trust_weight": hit.get("trust_weight"),
        "is_confirmed_policy": bool(hit.get("is_confirmed_policy", False)),
        "is_archived": bool(hit.get("is_archived", False)),
        "is_future": bool(hit.get("is_future", False)),
        "recency_status": hit.get("recency_status"),
        "academic_metadata": acad,
        "has_fee_conflict": bool(acad.get("fee_conflict", False)),
        "metadata_alignment": hit.get("metadata_alignment"),
        "score": hit.get("score"),
        "rrf_score": hit.get("rrf_score"),
        "dense_score": hit.get("dense_score"),
        "bm25_score": hit.get("bm25_score"),
    }
    return {
        "chunk_id": hit["chunk_id"],
        "parent_doc_id": hit["parent_doc_id"],
        "original_record_id": hit["original_record_id"],
        "question": meta["question"],
        "content": hit["text"],
        "text": hit["text"],
        "source_file": hit["source_file"],
        "category": hit["category"],
        "section": hit.get("section"),
        "page_ref": hit.get("page_ref"),
        "doc_url": hit.get("doc_url"),
        "last_updated": hit.get("last_updated"),
        "source_classification": hit["source_classification"],
        "source_reliability": hit["source_reliability"],
        "is_confirmed_policy": bool(hit.get("is_confirmed_policy", False)),
        "is_archived": bool(hit.get("is_archived", False)),
        "is_future": bool(hit.get("is_future", False)),
        "recency_status": hit.get("recency_status"),
        "academic_metadata": acad,
        "has_fee_conflict": meta["has_fee_conflict"],
        "metadata": meta,
    }


async def execute(input_: RetrievalInput) -> RetrievalOutput:
    """
    Execute hybrid retrieval on `sub_queries` using the Phase 4B sample SQLite/FAISS index.
    Never imports local neural models or alters original query text.
    """
    cfg = get_settings()
    retriever = get_hybrid_retriever(settings=cfg)
    primary_query = input_.sub_queries[0] if input_.sub_queries else ""
    top_k = max(int(input_.top_k or cfg.retrieval_k), 5)

    filters = input_.filters or {}
    confirmed_only = bool(filters.get("confirmed_only", False))
    verified_official_only = bool(filters.get("verified_official_only", False))

    assessment_bundle = await asyncio.to_thread(
        retriever.hybrid_search_with_assessment,
        primary_query,
        k=top_k,
        dense_top_n=cfg.dense_top_n,
        sparse_top_n=cfg.sparse_top_n,
        confirmed_only=confirmed_only,
        verified_official_only=verified_official_only,
    )

    hits = assessment_bundle["results"]
    if (assessment_bundle.get("coverage_assessment") or {}).get("sufficient") is not False:
        hits = _expand_roster_siblings(primary_query, hits, retriever)
    combined_docs = [_hit_to_pipeline_doc(h) for h in hits]
    scores = [float(h.get("score") or 0.0) for h in hits]

    result = RetrievalResult(
        query=assessment_bundle["original_query"],
        documents=combined_docs,
        source=RetrievalSource.HYBRID,
        scores=scores,
        metadata={
            "retrieval_method": "hybrid_faiss_bm25_rrf",
            "coverage_assessment": assessment_bundle["coverage_assessment"],
            "query_analysis": assessment_bundle["query_analysis"],
        },
    )

    return RetrievalOutput(
        results=[result],
        combined_documents=combined_docs,
        total_retrieved=len(combined_docs),
        metadata={
            "original_query": assessment_bundle["original_query"],
            "coverage_assessment": assessment_bundle["coverage_assessment"],
            "query_analysis": assessment_bundle["query_analysis"],
            "index_chunk_count": retriever.chunk_count,
        },
    )
