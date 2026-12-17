"""
backend/hybrid_retriever.py — Metadata-Aware Lightweight Hybrid Retriever
========================================================================
Zero local neural models (no PyTorch, SentenceTransformers, or CrossEncoder).

Combines:
- Exact dense inner-product search via `faiss.IndexFlatIP` over normalized
  Gemini `768`-dim vectors (`RETRIEVAL_QUERY` using original user query)
- Bilingual Punjabi (Gurmukhi + Roman) -> English keyword query expansion applied
  before `rank_bm25.BM25Okapi` without altering the user's original question
- Reciprocal Rank Fusion (RRF)
- Source reliability, policy confirmation separation, date/recency
  (`current` / `future_scheduled` / `archived` / `undated`), and academic
  metadata alignment (program, department, semester, scheme year, subject code)
- Coverage assessment flagging `insufficient_information` when requested branch,
  semester, or official policy evidence is missing
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import uuid
from pathlib import Path
from typing import Any, Optional, Sequence

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from .chunking import TRUST_WEIGHTS, extract_academic_metadata
from .embeddings import GeminiEmbeddingProvider, get_embedding_provider
from .query_normalizer import GURMUKHI_DIGIT_MAP, normalize_query_for_retrieval
from .sqlite_store import SQLiteDocumentStore

TOKEN_RE = re.compile(r"[a-z0-9\u0A00-\u0A7F\u0900-\u097F]+", re.UNICODE)
BM25_STOPWORDS = frozenset(
    {
        "what", "which", "who", "where", "when", "how", "why",
        "is", "are", "was", "were", "be", "been", "do", "does", "did",
        "the", "a", "an", "in", "at", "on", "of", "to", "for", "and",
        "or", "by", "with", "about", "from", "into", "tell", "me", "give",
        # Gurmukhi Punjabi stopwords
        "ਵਿੱਚ", "ਵਿਚ", "ਕੌਣ", "ਹੈ", "ਹਨ", "ਦੇ", "ਦਾ", "ਦੀ", "ਦੀਆਂ", "ਦਿਆਂ",
        "ਨੂੰ", "ਤੋਂ", "ਤੇ", "ਅਤੇ", "ਨੇ", "ਕੀ", "ਕਿਹੜਾ", "ਕਿਹੜੀ", "ਕਿਹੜੇ",
        "ਕਿੱਥੋਂ", "ਕਿੱਥੇ", "ਕਿਸ", "ਇਸ", "ਉਸ", "ਬਾਰੇ", "ਲਈ",
        "ਹੋ", "ਗਏ", "ਗਈ", "ਰਹੇ", "ਸੀ", "ਹੋਣਗੇ", "ਹੋਵੇਗਾ",
        "ਰਾਹੀਂ", "ਦੁਆਰਾ", "ਲੈਣ", "ਲੈਣਾ", "ਲੈਣੀ", "ਲਈਏ", "ਲਿਆ",
        "ਸਕੀਏ", "ਸਕਦੇ", "ਸਕਦਾ", "ਸਕਦੀ", "ਹੈਗਾ", "ਹੈਗੀ", "ਹੈਗੇ", "ਸੀਗਾ",
        "ਬਾਅਦ", "ਨਾਲ", "ਕੋਲ", "ਕੋਈ", "ਹੋਵੇ", "ਜਾਵੇ", "ਦੱਸੋ", "ਦੱਸ",
        "ਕਿਰਪਾ", "ਕਰਕੇ", "ਕੀਤਾ", "ਕਰਨਾ", "ਕਰਨੀ", "ਹੁੰਦਾ", "ਹੁੰਦੀ", "ਹੁੰਦੇ",
        "ਵਾਸਤੇ", "ਕਿਵੇਂ", "ਬਣਦਾ", "ਬਣਦੀ", "ਬਣਦੇ",
        # Hindi / Devanagari stopwords
        "में", "कौन", "है", "हैं", "के", "का", "की", "को", "से", "पर",
        "और", "क्या", "किस", "कहाँ", "कहां", "कैसे", "कब", "लिए",
        "थ्रू", "द्वारा", "बाद", "लिया", "लेना", "लेने", "बताओ", "बताइए",
        "चाहिए", "मिलेगा", "मिलता", "मिलती", "सकते", "सकता", "सकती",
        "जाता", "जाती", "होता", "होती", "होते", "करना", "करें", "कृपया", "हेतु",
        # Roman Punjabi stopwords
        "vich", "vichon", "kaun", "hai", "han", "hain", "ne", "nu",
        "da", "di", "de", "te", "layi", "lai", "baare", "kehra", "kehda",
        "kehdi", "kithon", "kithe", "ki", "kive", "kiven", "si", "mein",
    }
)


def tokenize_multilingual(text: str) -> list[str]:
    """Tokenize English alphanumeric words and Gurmukhi Punjabi words cleanly."""
    normalized = (text or "").translate(GURMUKHI_DIGIT_MAP).lower()
    return [tok for tok in TOKEN_RE.findall(normalized) if tok not in BM25_STOPWORDS]


def _l2_normalize_matrix(mat: np.ndarray) -> np.ndarray:
    if mat.size == 0:
        return mat
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return (mat / norms).astype(np.float32, copy=False)


def _l2_normalize_vector(vec: Sequence[float]) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(1, -1)
    norm = float(np.linalg.norm(arr))
    if norm <= 0.0:
        raise ValueError("Query embedding vector has zero L2 norm.")
    return (arr / norm).astype(np.float32, copy=False)


def evaluate_academic_alignment(
    query_intent: dict[str, Any],
    chunk: dict[str, Any],
) -> dict[str, Any]:
    """
    Evaluate how closely a chunk's structured academic metadata matches query constraints
    (program, department, semester, scheme_year, subject_codes).
    """
    doc_meta = chunk.get("academic_metadata") or extract_academic_metadata(
        title_or_section=str(chunk.get("section") or ""),
        text=str(chunk.get("text") or ""),
        url=str(chunk.get("doc_url") or chunk.get("page_ref") or ""),
    )

    q_progs = set(query_intent.get("programs") or [])
    q_depts = set(query_intent.get("departments") or [])
    q_sems = set(query_intent.get("semesters") or [])
    q_years = set(query_intent.get("scheme_years") or [])
    q_codes = set(query_intent.get("subject_codes") or [])

    d_progs = set(doc_meta.get("programs") or [])
    d_depts = set(doc_meta.get("departments") or [])
    d_sems = set(doc_meta.get("semesters") or [])
    d_years = set(doc_meta.get("scheme_years") or [])
    d_codes = set(doc_meta.get("subject_codes") or [])

    if not (q_progs or q_depts or q_sems or q_years or q_codes):
        return {
            "status": "not_applicable",
            "multiplier": 1.0,
            "dept_matched": None,
            "sem_matched": None,
            "program_matched": None,
            "mismatches": [],
        }

    mult = 1.0
    mismatches: list[str] = []
    dept_matched: Optional[bool] = None
    sem_matched: Optional[bool] = None
    prog_matched: Optional[bool] = None

    if q_depts:
        if d_depts:
            if q_depts & d_depts:
                dept_matched = True
                mult *= 1.25
            else:
                dept_matched = False
                mult *= 0.30
                mismatches.append(f"department:{sorted(q_depts)}!={sorted(d_depts)}")
        else:
            dept_matched = False
            mult *= 0.80

    if q_sems:
        if d_sems:
            if q_sems & d_sems:
                sem_matched = True
                mult *= 1.20
            else:
                sem_matched = False
                mult *= 0.40
                mismatches.append(f"semester:{sorted(q_sems)}!={sorted(d_sems)}")
        else:
            sem_matched = False
            mult *= 0.85

    if q_progs:
        if d_progs:
            if q_progs & d_progs:
                prog_matched = True
                mult *= 1.10
            else:
                prog_matched = False
                mult *= 0.45
                mismatches.append(f"program:{sorted(q_progs)}!={sorted(d_progs)}")
        else:
            prog_matched = False
            mult *= 0.90

    if q_years and d_years:
        if q_years & d_years:
            mult *= 1.25
        else:
            mult *= 0.65
            mismatches.append(f"scheme_year:{sorted(q_years)}!={sorted(d_years)}")

    if q_codes and d_codes:
        if q_codes & d_codes:
            mult *= 1.35
        else:
            mult *= 0.70

    if mismatches:
        status = "mismatch"
    elif (dept_matched is True or not q_depts) and (sem_matched is True or not q_sems) and (prog_matched is True or not q_progs):
        status = "exact"
    elif dept_matched is True or sem_matched is True or prog_matched is True:
        status = "partial"
    else:
        status = "unmatched"

    return {
        "status": status,
        "multiplier": round(mult, 4),
        "dept_matched": dept_matched,
        "sem_matched": sem_matched,
        "program_matched": prog_matched,
        "mismatches": mismatches,
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            blk = f.read(1024 * 1024)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


class HybridRetriever:
    """In-memory lightweight hybrid index loaded cleanly from SQLite or FAISS bundle."""

    def __init__(
        self,
        *,
        chunks: Sequence[dict[str, Any]],
        vectors: Optional[np.ndarray] = None,
        faiss_index: Optional[faiss.Index] = None,
        dimension: int = 768,
        embedding_provider: Optional[GeminiEmbeddingProvider] = None,
    ) -> None:
        if len(chunks) == 0:
            raise ValueError("Cannot build HybridRetriever with zero chunks.")
        if (vectors is None and faiss_index is None) or (vectors is not None and faiss_index is not None):
            raise ValueError("Provide exactly one of `vectors` or `faiss_index`.")

        self.dimension = int(dimension)
        self._provider = embedding_provider
        self._chunks: list[dict[str, Any]] = [dict(c) for c in chunks]

        if faiss_index is not None:
            if int(faiss_index.d) != self.dimension:
                raise ValueError(
                    f"Loaded FAISS index dimension {faiss_index.d} != expected {self.dimension}"
                )
            if int(faiss_index.ntotal) != len(self._chunks):
                raise ValueError(
                    f"Loaded FAISS vector count ({faiss_index.ntotal}) != chunks count ({len(self._chunks)})"
                )
            self._validate_preloaded_index_sample(faiss_index)
            self.faiss_index = faiss_index
        else:
            assert vectors is not None
            if len(chunks) != len(vectors):
                raise ValueError(f"chunks count ({len(chunks)}) != vectors count ({len(vectors)})")
            if vectors.ndim != 2 or vectors.shape[1] != self.dimension:
                raise ValueError(f"Expected vector matrix shape (N, {self.dimension}), got {vectors.shape}")
            normalized_vecs = np.ascontiguousarray(_l2_normalize_matrix(vectors), dtype=np.float32)
            self.faiss_index = faiss.IndexFlatIP(self.dimension)
            self.faiss_index.add(normalized_vecs)

        tokenized_corpus = [tokenize_multilingual(c["text"]) for c in self._chunks]
        self._bm25 = BM25Okapi(tokenized_corpus)

    @staticmethod
    def _validate_preloaded_index_sample(faiss_index: faiss.Index, *, max_probe: int = 16) -> None:
        """Sanity-check sampled vectors without reconstructing the entire float32 matrix."""
        ntotal = int(faiss_index.ntotal)
        if ntotal <= 0:
            raise ValueError("FAISS index contains 0 vectors.")
        step = max(1, ntotal // max_probe)
        probed = list(range(0, ntotal, step))[:max_probe]
        for i in probed:
            vec = np.asarray(faiss_index.reconstruct(int(i)), dtype=np.float32)
            if not np.all(np.isfinite(vec)):
                raise ValueError(f"FAISS vector at index {i} contains NaN or Inf.")
            norm = float(np.linalg.norm(vec))
            if norm <= 0.0:
                raise ValueError(f"FAISS vector at index {i} has zero norm.")

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    @classmethod
    def from_sqlite_store(
        cls,
        store: SQLiteDocumentStore,
        *,
        embedding_model: str = "gemini-embedding-001",
        embedding_dim: int = 768,
        chunk_ids: Optional[Sequence[str]] = None,
        embedding_provider: Optional[GeminiEmbeddingProvider] = None,
        batch_size: int = 256,
    ) -> "HybridRetriever":
        chunks: list[dict[str, Any]] = []
        vec_list: list[np.ndarray] = []
        for ch, vec in store.iter_indexed_chunks_with_vectors(
            embedding_model=embedding_model,
            embedding_dim=embedding_dim,
            chunk_ids=chunk_ids,
            batch_size=batch_size,
        ):
            chunks.append(ch)
            vec_list.append(vec)

        if not chunks:
            raise ValueError("No indexed chunks found in SQLite store matching criteria.")
        matrix = np.vstack(vec_list).astype(np.float32)
        return cls(
            chunks=chunks,
            vectors=matrix,
            dimension=embedding_dim,
            embedding_provider=embedding_provider,
        )

    def save_index_bundle(self, output_dir: Path, *, prefix: str = "sample") -> dict[str, str]:
        """Atomically write FAISS index + verified manifest using temp files and os.replace."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        faiss_path = output_dir / f"{prefix}.faiss"
        manifest_path = output_dir / f"{prefix}_manifest.json"

        ntotal = int(self.faiss_index.ntotal)
        if ntotal <= 0 or ntotal != len(self._chunks):
            raise ValueError(
                f"Cannot save inconsistent FAISS bundle: ntotal={ntotal}, chunks={len(self._chunks)}"
            )
        if int(self.faiss_index.d) != self.dimension:
            raise ValueError(
                f"Cannot save FAISS bundle: index dim={self.faiss_index.d} != expected {self.dimension}"
            )

        nonce = uuid.uuid4().hex[:10]
        faiss_tmp = output_dir / f".{prefix}.{nonce}.faiss.tmp"
        manifest_tmp = output_dir / f".{prefix}.{nonce}_manifest.json.tmp"

        try:
            faiss.write_index(self.faiss_index, str(faiss_tmp))
            check_idx = faiss.read_index(str(faiss_tmp))
            if int(check_idx.ntotal) != ntotal or int(check_idx.d) != self.dimension:
                raise IOError("Temporary FAISS verification read failed after write.")
            del check_idx

            faiss_sha = _sha256_file(faiss_tmp)
            manifest = {
                "bundle_version": 2,
                "dimension": self.dimension,
                "chunk_count": len(self._chunks),
                "faiss_sha256": faiss_sha,
                "chunk_ids": [c["chunk_id"] for c in self._chunks],
            }
            manifest_bytes = json.dumps(manifest, indent=2).encode("utf-8")
            with open(manifest_tmp, "wb") as f:
                f.write(manifest_bytes)
                f.flush()
                os.fsync(f.fileno())

            # Replace FAISS first, then manifest pointing to its exact SHA-256
            os.replace(faiss_tmp, faiss_path)
            os.replace(manifest_tmp, manifest_path)
            return {
                "faiss_path": str(faiss_path),
                "manifest_path": str(manifest_path),
                "faiss_sha256": faiss_sha,
            }
        finally:
            for tmp_p in (faiss_tmp, manifest_tmp):
                if tmp_p.exists():
                    try:
                        tmp_p.unlink()
                    except OSError:
                        pass

    @classmethod
    def load_index_bundle(
        cls,
        output_dir: Path,
        store: SQLiteDocumentStore,
        *,
        prefix: str = "sample",
        embedding_provider: Optional[GeminiEmbeddingProvider] = None,
        expected_dimension: Optional[int] = None,
    ) -> "HybridRetriever":
        output_dir = Path(output_dir)
        faiss_path = output_dir / f"{prefix}.faiss"
        manifest_path = output_dir / f"{prefix}_manifest.json"
        if not faiss_path.exists():
            raise FileNotFoundError(f"FAISS index file not found: {faiss_path}")
        if not manifest_path.exists():
            raise FileNotFoundError(f"FAISS manifest file not found: {manifest_path}")

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError("Invalid FAISS manifest format: expected JSON object.")

        for req_key in ("dimension", "chunk_count", "chunk_ids"):
            if req_key not in manifest:
                raise ValueError(f"FAISS manifest missing required field {req_key!r}.")

        manifest_dim = int(manifest["dimension"])
        chunk_count = int(manifest["chunk_count"])
        chunk_ids = manifest["chunk_ids"]
        if manifest_dim <= 0 or (expected_dimension is not None and manifest_dim != int(expected_dimension)):
            raise ValueError(
                f"Manifest dimension {manifest_dim} invalid or mismatches expected {expected_dimension}."
            )
        if not isinstance(chunk_ids, list) or len(chunk_ids) != chunk_count:
            raise ValueError(
                f"Manifest chunk_count ({chunk_count}) != len(chunk_ids) ({len(chunk_ids) if isinstance(chunk_ids, list) else 'invalid'})."
            )
        if len(set(chunk_ids)) != len(chunk_ids):
            raise ValueError("Manifest contains duplicate chunk_ids.")

        expected_sha = manifest.get("faiss_sha256")
        if expected_sha:
            actual_sha = _sha256_file(faiss_path)
            if actual_sha != expected_sha:
                raise ValueError(
                    f"FAISS checksum mismatch for {faiss_path.name}: expected {expected_sha[:12]}, got {actual_sha[:12]}."
                )

        loaded_faiss = faiss.read_index(str(faiss_path))
        if int(loaded_faiss.d) != manifest_dim:
            raise ValueError(
                f"FAISS index dimension ({loaded_faiss.d}) != manifest dimension ({manifest_dim})."
            )
        if int(loaded_faiss.ntotal) != len(chunk_ids):
            raise ValueError(
                f"FAISS vector count ({loaded_faiss.ntotal}) != manifest chunk_count ({len(chunk_ids)})."
            )

        chunks = store.get_chunks_by_ids(chunk_ids)
        if len(chunks) != len(chunk_ids) or [c["chunk_id"] for c in chunks] != chunk_ids:
            raise ValueError("Saved FAISS manifest chunk_ids do not match SQLite store.")

        return cls(
            chunks=chunks,
            faiss_index=loaded_faiss,
            dimension=manifest_dim,
            embedding_provider=embedding_provider,
        )

    def _get_query_vector(
        self,
        original_query: str,
        *,
        query_vector: Optional[Sequence[float]] = None,
    ) -> np.ndarray:
        if query_vector is not None:
            if len(query_vector) != self.dimension:
                raise ValueError(
                    f"query_vector dimension {len(query_vector)} != expected {self.dimension}"
                )
            return _l2_normalize_vector(query_vector)
        provider = self._provider or get_embedding_provider()
        vec = provider.embed_query(original_query)
        return _l2_normalize_vector(vec)

    def _filter_pass(
        self,
        chunk: dict[str, Any],
        *,
        confirmed_only: bool,
        verified_official_only: bool,
        exclude_archived: bool,
        exclude_future: bool,
        program_filter: Optional[str] = None,
        department_filter: Optional[str] = None,
        semester_filter: Optional[int] = None,
    ) -> bool:
        if confirmed_only and not chunk.get("is_confirmed_policy", False):
            return False
        if verified_official_only and chunk.get("source_reliability") != "verified_official":
            return False
        if exclude_archived and chunk.get("is_archived", False):
            return False
        if exclude_future and chunk.get("is_future", False):
            return False

        acad = chunk.get("academic_metadata") or {}
        if program_filter and program_filter not in (acad.get("programs") or []):
            return False
        if department_filter and department_filter not in (acad.get("departments") or []):
            return False
        if semester_filter is not None and semester_filter not in (acad.get("semesters") or []):
            return False
        return True

    def _format_hit(
        self,
        idx: int,
        *,
        score: float,
        dense_score: Optional[float] = None,
        dense_rank: Optional[int] = None,
        bm25_score: Optional[float] = None,
        bm25_rank: Optional[int] = None,
        rrf_score: Optional[float] = None,
        metadata_alignment: Optional[dict[str, Any]] = None,
        mode: str,
    ) -> dict[str, Any]:
        ch = self._chunks[idx]
        return {
            "chunk_id": ch["chunk_id"],
            "parent_doc_id": ch["parent_doc_id"],
            "original_record_id": ch["original_record_id"],
            "source_file": ch["source_file"],
            "category": ch["category"],
            "section": ch.get("section"),
            "page_ref": ch.get("page_ref"),
            "doc_url": ch.get("doc_url"),
            "last_updated": ch.get("last_updated"),
            "source_trust_level": ch["source_trust_level"],
            "source_classification": ch.get("source_classification") or ch["source_trust_level"],
            "source_reliability": ch.get("source_reliability") or "official_portal_crawl",
            "trust_weight": ch.get("trust_weight"),
            "is_confirmed_policy": bool(ch.get("is_confirmed_policy", False)),
            "is_archived": bool(ch.get("is_archived", False)),
            "is_future": bool(ch.get("is_future", False)),
            "recency_status": ch.get("recency_status"),
            "academic_metadata": ch.get("academic_metadata") or {},
            "metadata_alignment": metadata_alignment,
            "retrieval_mode": mode,
            "score": round(float(score), 6),
            "rrf_score": round(float(rrf_score), 6) if rrf_score is not None else None,
            "dense_score": round(float(dense_score), 6) if dense_score is not None else None,
            "dense_rank": dense_rank,
            "bm25_score": round(float(bm25_score), 6) if bm25_score is not None else None,
            "bm25_rank": bm25_rank,
            "text": ch["text"],
        }

    def vector_search(
        self,
        query: str,
        *,
        k: int = 5,
        query_vector: Optional[Sequence[float]] = None,
        confirmed_only: bool = False,
        verified_official_only: bool = False,
        exclude_archived: bool = False,
        exclude_future: bool = False,
    ) -> list[dict[str, Any]]:
        """Dense FAISS IndexFlatIP search using RETRIEVAL_QUERY over original query."""
        q_mat = self._get_query_vector(query, query_vector=query_vector)
        top_n = min(len(self._chunks), max(k * 4, 20))
        scores, indices = self.faiss_index.search(q_mat, top_n)
        hits: list[dict[str, Any]] = []
        for rank, (idx, sc) in enumerate(zip(indices[0], scores[0]), 1):
            if idx < 0 or float(sc) <= 0.0:
                continue
            if not self._filter_pass(
                self._chunks[idx],
                confirmed_only=confirmed_only,
                verified_official_only=verified_official_only,
                exclude_archived=exclude_archived,
                exclude_future=exclude_future,
            ):
                continue
            hits.append(
                self._format_hit(
                    int(idx),
                    score=float(sc),
                    dense_score=float(sc),
                    dense_rank=rank,
                    mode="faiss_dense",
                )
            )
            if len(hits) >= k:
                break
        return hits

    def bm25_search(
        self,
        query: str,
        *,
        k: int = 5,
        use_query_expansion: bool = True,
        confirmed_only: bool = False,
        verified_official_only: bool = False,
        exclude_archived: bool = False,
        exclude_future: bool = False,
    ) -> list[dict[str, Any]]:
        """Sparse BM25Okapi keyword search with pre-BM25 Punjabi normalization."""
        if use_query_expansion:
            q_info = normalize_query_for_retrieval(query)
            tokens = q_info["bm25_tokens"]
        else:
            tokens = tokenize_multilingual(query)

        if not tokens:
            return []
        raw_scores = self._bm25.get_scores(tokens)
        ranked_indices = np.argsort(raw_scores)[::-1]
        hits: list[dict[str, Any]] = []
        rank_counter = 0
        for idx_np in ranked_indices:
            idx = int(idx_np)
            sc = float(raw_scores[idx])
            if sc <= 0.0:
                break
            if not self._filter_pass(
                self._chunks[idx],
                confirmed_only=confirmed_only,
                verified_official_only=verified_official_only,
                exclude_archived=exclude_archived,
                exclude_future=exclude_future,
            ):
                continue
            rank_counter += 1
            hits.append(
                self._format_hit(
                    idx,
                    score=sc,
                    bm25_score=sc,
                    bm25_rank=rank_counter,
                    mode="bm25",
                )
            )
            if len(hits) >= k:
                break
        return hits

    def hybrid_search_with_assessment(
        self,
        query: str,
        *,
        k: int = 5,
        dense_top_n: int = 30,
        sparse_top_n: int = 30,
        rrf_k: int = 60,
        query_vector: Optional[Sequence[float]] = None,
        confirmed_only: bool = False,
        verified_official_only: bool = False,
        include_archived: Optional[bool] = None,
        include_future: Optional[bool] = None,
        program_filter: Optional[str] = None,
        department_filter: Optional[str] = None,
        semester_filter: Optional[int] = None,
        use_query_expansion: bool = True,
        min_dense_confidence: Optional[float] = None,
    ) -> dict[str, Any]:
        """
        Execute metadata-aware hybrid retrieval and return both ranked chunks and a
        coverage assessment (`sufficient` vs `insufficient_information`).
        Preserves `original_query` untouched.
        """
        q_info = normalize_query_for_retrieval(query)
        original_query = q_info["original_query"]
        historical_mode = (
            include_archived if include_archived is not None else q_info["historical_intent"]
        )
        future_mode = include_future if include_future is not None else q_info["future_intent"]
        academic_intent = q_info["academic_intent"]

        # 1. Dense search ALWAYS uses the untranslated/original user query first
        is_qwen = self._is_qwen_provider()
        effective_min_dense = (
            min_dense_confidence
            if min_dense_confidence is not None
            else (0.45 if is_qwen else 0.54)
        )
        q_mat = self._get_query_vector(original_query, query_vector=query_vector)
        n_dense = min(len(self._chunks), max(dense_top_n, k * 3))
        d_scores, d_indices = self.faiss_index.search(q_mat, n_dense)
        dense_by_idx: dict[int, tuple[int, float]] = {}
        d_rank = 0
        for idx_np, sc in zip(d_indices[0], d_scores[0]):
            idx = int(idx_np)
            if idx < 0 or float(sc) <= 0.0:
                continue
            if not self._filter_pass(
                self._chunks[idx],
                confirmed_only=confirmed_only,
                verified_official_only=verified_official_only,
                exclude_archived=False,
                exclude_future=False,
                program_filter=program_filter,
                department_filter=department_filter,
                semester_filter=semester_filter,
            ):
                continue
            d_rank += 1
            dense_by_idx[idx] = (d_rank, float(sc))

        # Clean cross-lingual dense fallback ONLY when raw mixed-script/phonetic voice query scored below threshold
        best_raw_dense = max((sc for _, sc in dense_by_idx.values()), default=0.0)
        dense_fallback_query = (q_info.get("dense_fallback_query") or "").strip()
        if (
            query_vector is None
            and use_query_expansion
            and dense_fallback_query
            and best_raw_dense < effective_min_dense
        ):
            fb_mat = self._get_query_vector(dense_fallback_query, query_vector=None)
            fb_scores, fb_indices = self.faiss_index.search(fb_mat, n_dense)
            fb_rank = 0
            for idx_np, sc in zip(fb_indices[0], fb_scores[0]):
                idx = int(idx_np)
                if idx < 0 or float(sc) <= 0.0:
                    continue
                if not self._filter_pass(
                    self._chunks[idx],
                    confirmed_only=confirmed_only,
                    verified_official_only=verified_official_only,
                    exclude_archived=False,
                    exclude_future=False,
                    program_filter=program_filter,
                    department_filter=department_filter,
                    semester_filter=semester_filter,
                ):
                    continue
                fb_rank += 1
                if idx in dense_by_idx:
                    old_rank, old_sc = dense_by_idx[idx]
                    dense_by_idx[idx] = (min(old_rank, fb_rank), max(old_sc, float(sc)))
                else:
                    dense_by_idx[idx] = (fb_rank, float(sc))
            q_info["dense_fallback_used"] = True

        # 2. BM25 search expands Punjabi Gurmukhi/Roman tokens into English keywords without altering original_query
        tokens = q_info["bm25_tokens"] if use_query_expansion else tokenize_multilingual(original_query)
        bm25_by_idx: dict[int, tuple[int, float]] = {}
        if tokens:
            raw_bm25 = self._bm25.get_scores(tokens)
            sorted_idx = np.argsort(raw_bm25)[::-1]
            b_rank = 0
            for idx_np in sorted_idx[: min(len(self._chunks), max(sparse_top_n * 3, k * 6))]:
                idx = int(idx_np)
                sc = float(raw_bm25[idx])
                if sc <= 0.0:
                    break
                if not self._filter_pass(
                    self._chunks[idx],
                    confirmed_only=confirmed_only,
                    verified_official_only=verified_official_only,
                    exclude_archived=False,
                    exclude_future=False,
                    program_filter=program_filter,
                    department_filter=department_filter,
                    semester_filter=semester_filter,
                ):
                    continue
                b_rank += 1
                bm25_by_idx[idx] = (b_rank, sc)
                if b_rank >= sparse_top_n:
                    break

        # 3. RRF + Trust/Reliability + Date/Recency + Academic Metadata Alignment
        candidate_indices = set(dense_by_idx) | set(bm25_by_idx)
        scored_hits: list[dict[str, Any]] = []
        for idx in candidate_indices:
            ch = self._chunks[idx]
            d_info = dense_by_idx.get(idx)
            b_info = bm25_by_idx.get(idx)

            rrf = 0.0
            if d_info is not None:
                rrf += 1.0 / (rrf_k + d_info[0])
            if b_info is not None:
                rrf += 1.0 / (rrf_k + b_info[0])

            # Trust & reliability multiplier (suppress unverified dynamic/third-party below official)
            rel = ch.get("source_reliability") or "official_portal_crawl"
            trust_w = float(ch.get("trust_weight") or TRUST_WEIGHTS.get(ch["source_trust_level"], 0.5))
            if rel == "dynamic_unverified":
                trust_mult = 0.55
            elif rel == "third_party_unverified":
                trust_mult = 0.30
            else:
                trust_mult = 0.72 + 0.28 * trust_w

            # Recency & future handling
            is_arch = bool(ch.get("is_archived", False))
            is_fut = bool(ch.get("is_future", False))
            if is_fut and not future_mode:
                recency_mult = 0.60
            elif future_mode:
                recency_mult = 1.05 if is_fut else 0.96
            elif historical_mode:
                recency_mult = 1.05 if is_arch else 0.96
            elif is_arch:
                recency_mult = 0.45
            elif ch.get("recency_status") == "current":
                recency_mult = 1.03
            else:
                recency_mult = 1.00

            # Structured academic alignment + disputed legacy fee conflict demotion
            acad_align = evaluate_academic_alignment(academic_intent, ch)
            is_fee_conflict = bool((ch.get("academic_metadata") or {}).get("fee_conflict"))
            fee_conflict_mult = 0.45 if is_fee_conflict else 1.00
            final_score = rrf * trust_mult * recency_mult * acad_align["multiplier"] * fee_conflict_mult

            scored_hits.append(
                self._format_hit(
                    idx,
                    score=final_score,
                    rrf_score=rrf,
                    dense_score=d_info[1] if d_info else None,
                    dense_rank=d_info[0] if d_info else None,
                    bm25_score=b_info[1] if b_info else None,
                    bm25_rank=b_info[0] if b_info else None,
                    metadata_alignment=acad_align,
                    mode="hybrid_rrf",
                )
            )

        scored_hits.sort(key=lambda item: item["score"], reverse=True)
        top_hits = scored_hits[:k]

        # 4. Assess evidence sufficiency cleanly (provider-aware for Qwen vs Gemini)
        top_doc_text = (top_hits[0].get("text") or "") if top_hits else ""
        top_doc_has_indic = bool(re.search(r"[\u0A00-\u0A7F\u0900-\u097F]", top_doc_text))
        mapped_src = set(q_info.get("mapped_source_tokens") or ())
        meaningful_q_tokens = {
            tok
            for tok in tokens
            if tok not in BM25_STOPWORDS
            and len(tok) >= 3
            and (top_doc_has_indic or tok not in mapped_src)
        }
        assessment = self._assess_coverage(
            top_hits=top_hits,
            academic_intent=academic_intent,
            meaningful_q_tokens=meaningful_q_tokens,
            min_dense_confidence=effective_min_dense,
            is_qwen=is_qwen,
        )

        return {
            "original_query": original_query,
            "query_analysis": q_info,
            "results": top_hits,
            "coverage_assessment": assessment,
        }

    def _is_qwen_provider(self) -> bool:
        provider = self._provider
        model_name = str(getattr(provider, "model", "") or "").lower()
        if "qwen" in model_name:
            return True
        if provider is None and self.dimension == 1024:
            return True
        return self.dimension == 1024 and "gemini" not in model_name

    @staticmethod
    def _assess_coverage(
        *,
        top_hits: list[dict[str, Any]],
        academic_intent: dict[str, Any],
        meaningful_q_tokens: set[str],
        min_dense_confidence: float,
        is_qwen: bool = False,
    ) -> dict[str, Any]:
        if not top_hits:
            return {
                "status": "insufficient_information",
                "sufficient": False,
                "reason": "No matching documents retrieved from the index.",
                "has_confirmed_policy": False,
                "has_verified_official": False,
            }

        has_confirmed_policy = any(h["is_confirmed_policy"] for h in top_hits)
        has_verified_official = any(
            h["source_reliability"] == "verified_official" for h in top_hits
        )

        q_depts = academic_intent.get("departments") or []
        q_sems = academic_intent.get("semesters") or []
        if q_depts or q_sems:
            non_mismatch_hits = [
                h for h in top_hits
                if (h.get("metadata_alignment") or {}).get("status") in {"exact", "partial"}
                and (not q_depts or (h.get("metadata_alignment") or {}).get("dept_matched") is True)
                and (not q_sems or (h.get("metadata_alignment") or {}).get("sem_matched") is True)
            ]
            if not non_mismatch_hits:
                return {
                    "status": "insufficient_information",
                    "sufficient": False,
                    "reason": (
                        f"Indexed documents do not cover the requested academic scope "
                        f"(departments={q_depts}, semesters={q_sems})."
                    ),
                    "has_confirmed_policy": has_confirmed_policy,
                    "has_verified_official": has_verified_official,
                }

        best_dense = max((h["dense_score"] or 0.0) for h in top_hits)
        best_bm25 = max((h["bm25_score"] or 0.0) for h in top_hits)
        top_doc_tokens = set(tokenize_multilingual(top_hits[0].get("text") or ""))
        lexical_overlap = (
            len(meaningful_q_tokens & top_doc_tokens) / max(1, len(meaningful_q_tokens))
            if meaningful_q_tokens
            else 1.0
        )

        if is_qwen:
            if best_dense < min_dense_confidence:
                # Permit a strong BM25 match (>= 7.0) when dense confidence is slightly below
                # the Qwen threshold, while still blocking unrelated/pure-noise matches.
                strong_bm25_ok = best_bm25 >= 7.0 and best_dense >= 0.35 and lexical_overlap >= 0.25
                standard_hybrid_ok = best_bm25 >= 4.5 and best_dense >= 0.35 and lexical_overlap >= 0.35
                if not (strong_bm25_ok or standard_hybrid_ok):
                    return {
                        "status": "insufficient_information",
                        "sufficient": False,
                        "reason": (
                            f"Low Qwen semantic and keyword match confidence "
                            f"(best_dense={best_dense:.3f}, best_bm25={best_bm25:.2f}, overlap={lexical_overlap:.2f})."
                        ),
                        "has_confirmed_policy": has_confirmed_policy,
                        "has_verified_official": has_verified_official,
                    }
        elif best_dense < min_dense_confidence and (best_bm25 < 4.5 or lexical_overlap < 0.35):
            return {
                "status": "insufficient_information",
                "sufficient": False,
                "reason": (
                    f"Low semantic and keyword match confidence "
                    f"(best_dense={best_dense:.3f}, best_bm25={best_bm25:.2f}, overlap={lexical_overlap:.2f})."
                ),
                "has_confirmed_policy": has_confirmed_policy,
                "has_verified_official": has_verified_official,
            }

        return {
            "status": "sufficient",
            "sufficient": True,
            "reason": "Relevant verified sources retrieved with aligned metadata.",
            "has_confirmed_policy": has_confirmed_policy,
            "has_verified_official": has_verified_official,
        }

    def hybrid_search(
        self,
        query: str,
        *,
        k: int = 5,
        dense_top_n: int = 30,
        sparse_top_n: int = 30,
        rrf_k: int = 60,
        query_vector: Optional[Sequence[float]] = None,
        confirmed_only: bool = False,
        verified_official_only: bool = False,
        include_archived: Optional[bool] = None,
        include_future: Optional[bool] = None,
        program_filter: Optional[str] = None,
        department_filter: Optional[str] = None,
        semester_filter: Optional[int] = None,
        use_query_expansion: bool = True,
    ) -> list[dict[str, Any]]:
        """Backwards-compatible list-returning hybrid search wrapper."""
        bundle = self.hybrid_search_with_assessment(
            query,
            k=k,
            dense_top_n=dense_top_n,
            sparse_top_n=sparse_top_n,
            rrf_k=rrf_k,
            query_vector=query_vector,
            confirmed_only=confirmed_only,
            verified_official_only=verified_official_only,
            include_archived=include_archived,
            include_future=include_future,
            program_filter=program_filter,
            department_filter=department_filter,
            semester_filter=semester_filter,
            use_query_expansion=use_query_expansion,
        )
        return bundle["results"]
