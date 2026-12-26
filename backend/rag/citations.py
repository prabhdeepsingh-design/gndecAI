"""
backend/rag/citations.py — Canonical Source Normalization, Grouping & 1:1 Citation Numbering
===========================================================================================
Builds the final deduplicated/grouped citation list BEFORE LLM prompt construction so
the context numbers `[1]..[M]` given to the LLM match the displayed UI SourceCards 1:1
without discarding distinct underlying records or provenance IDs.
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Optional

from ..chunking import detect_fee_conflict_metadata


def extract_title_from_chunk_text(text: str) -> str:
    """Deterministically extract a concise question or record title from chunk text."""
    raw = (text or "").strip()
    if not raw:
        return ""
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    if lines and lines[0].startswith("[") and lines[0].endswith("]"):
        lines = lines[1:]
    for ln in lines:
        if ln.startswith("|") or set(ln) <= {"|", "-", " "}:
            continue
        cleaned = ln.lstrip("#* ").strip()
        if cleaned.lower().startswith("url:") or cleaned.lower().startswith("note:"):
            continue
        if len(cleaned) >= 4:
            return cleaned[:180]
    return ""


def compute_source_badge(
    *,
    source_classification: str,
    source_reliability: str,
    file_name: str,
    is_confirmed_policy: bool,
    is_archived: bool,
    is_future: bool,
) -> str:
    """Resolve user-facing trust/authority badge matching frontend `resolveTrustLabel`."""
    if is_future:
        return "Scheduled"
    if is_archived:
        return "Archived"
    if source_classification == "official_faculty_profile":
        return "Faculty Profile"
    if (
        source_classification in ("official_syllabus", "official_curriculum_list")
        or file_name in ("syllabi.json", "syllabi_clean.json")
    ):
        return "Official Syllabus / Curriculum"
    if source_classification == "official_placement_info":
        return "Placement Info"
    if source_classification == "official_datesheet":
        return "Official Datesheet"
    if source_classification == "official_notice" and not is_confirmed_policy:
        return "Official Notice"
    if is_confirmed_policy:
        return "Official Policy"
    if source_classification == "dynamic_web" or source_reliability == "dynamic_unverified":
        return "Unverified Web"
    if source_classification == "third_party" or source_reliability == "third_party_unverified":
        return "Third-Party Info"
    if source_reliability == "verified_official":
        return "Official Record"
    return ""


def normalize_source_item(doc: dict[str, Any], index: int = 1) -> dict[str, Any]:
    """Normalize a retrieval hit or legacy source dict into canonical SourceCard/citation format."""
    meta = doc.get("metadata") if isinstance(doc.get("metadata"), dict) else {}
    acad = (
        doc.get("academic_metadata")
        if isinstance(doc.get("academic_metadata"), dict)
        else meta.get("academic_metadata")
        if isinstance(meta.get("academic_metadata"), dict)
        else {}
    )

    source_file = str(doc.get("source_file") or meta.get("source_file") or "knowledge_base.json")
    url = doc.get("doc_url") or doc.get("url") or meta.get("doc_url") or meta.get("url") or ""

    file_name = str(doc.get("file_name") or source_file)
    if file_name.startswith("http"):
        from urllib.parse import urlparse

        if "gndec.ac.in" in file_name:
            try:
                parsed = urlparse(file_name)
                file_name = parsed.netloc + (parsed.path[:30] if parsed.path and parsed.path != "/" else "")
            except Exception:
                file_name = "Live Web (gndec.ac.in)"
    elif "/" in source_file and not source_file.startswith("http") and not doc.get("file_name"):
        file_name = source_file.split("/")[-1]
    elif "\\" in file_name and not file_name.startswith("http"):
        file_name = file_name.split("\\")[-1]
    elif not file_name or file_name == "unknown":
        file_name = "knowledge_base.json"

    content = str(doc.get("content") or doc.get("text") or doc.get("chunk_text") or "")
    question = str(
        doc.get("question")
        or meta.get("question")
        or meta.get("title")
        or doc.get("title")
        or acad.get("record_title")
        or extract_title_from_chunk_text(content)
        or ""
    ).strip()

    section = str(doc.get("section") or meta.get("section") or "")
    page_ref = str(doc.get("page_ref") or meta.get("page_ref") or "")
    last_updated = str(doc.get("last_updated") or meta.get("last_updated") or "")
    chunk_id = str(doc.get("chunk_id") or meta.get("chunk_id") or "")
    parent_doc_id = str(doc.get("parent_doc_id") or meta.get("parent_doc_id") or "")
    original_record_id = str(
        doc.get("original_record_id") or meta.get("original_record_id") or parent_doc_id
    )

    source_classification = str(
        doc.get("source_classification")
        or meta.get("source_classification")
        or "unknown_or_undated"
    )
    source_reliability = str(
        doc.get("source_reliability")
        or meta.get("source_reliability")
        or "unknown"
    )
    is_confirmed_policy = bool(
        doc.get("is_confirmed_policy")
        if "is_confirmed_policy" in doc
        else meta.get("is_confirmed_policy", False)
    )
    is_archived = bool(
        doc.get("is_archived")
        if "is_archived" in doc
        else meta.get("is_archived", False)
    )
    is_future = bool(
        doc.get("is_future")
        if "is_future" in doc
        else meta.get("is_future", False)
    )
    recency_status = str(
        doc.get("recency_status")
        or meta.get("recency_status")
        or "undated"
    )

    if source_classification in ("official_syllabus", "official_curriculum_list") or file_name in (
        "syllabi.json",
        "syllabi_clean.json",
    ):
        is_confirmed_policy = False

    conflict_info = detect_fee_conflict_metadata(
        source_file=file_name,
        origin_ref=str(url or file_name),
        question=question,
        answer=content,
        section=section,
    )
    has_fee_conflict = bool(
        doc.get("has_fee_conflict")
        or meta.get("has_fee_conflict")
        or acad.get("fee_conflict")
        or conflict_info is not None
    )
    fee_conflict_note = str(
        doc.get("fee_conflict_note")
        or acad.get("conflict_note")
        or (conflict_info["conflict_note"] if conflict_info else "")
    )
    if has_fee_conflict:
        is_confirmed_policy = False

    source_badge = compute_source_badge(
        source_classification=source_classification,
        source_reliability=source_reliability,
        file_name=file_name,
        is_confirmed_policy=is_confirmed_policy,
        is_archived=is_archived,
        is_future=is_future,
    )
    doc_url = url if isinstance(url, str) and url.startswith(("http://", "https://")) else ""

    existing_record_ids = _unique_ordered(
        doc.get("record_ids")
        or ([original_record_id] if original_record_id else [])
    )
    existing_parent_ids = _unique_ordered(
        doc.get("parent_doc_ids")
        or ([parent_doc_id] if parent_doc_id else [])
    )
    existing_chunk_ids = _unique_ordered(
        doc.get("chunk_ids")
        or ([chunk_id] if chunk_id else [])
    )
    existing_titles = _unique_ordered(
        doc.get("record_titles")
        or ([question] if question else [])
    )
    chunk_texts = doc.get("_chunk_texts")
    if not isinstance(chunk_texts, list):
        chunk_texts = [content] if content.strip() else []

    return {
        "index": index,
        "chunk_id": chunk_id,
        "parent_doc_id": parent_doc_id,
        "original_record_id": original_record_id,
        "chunk_ids": existing_chunk_ids,
        "parent_doc_ids": existing_parent_ids,
        "record_ids": existing_record_ids,
        "record_titles": existing_titles,
        "record_count": int(doc.get("record_count") or max(1, len(existing_parent_ids or existing_record_ids))),
        "source_file": source_file,
        "file_name": file_name,
        "category": str(doc.get("category") or meta.get("category") or ""),
        "question": question,
        "section": section,
        "page_ref": page_ref,
        "last_updated": last_updated,
        "doc_url": doc_url,
        "source_classification": source_classification,
        "source_reliability": source_reliability,
        "source_badge": source_badge,
        "is_confirmed_policy": is_confirmed_policy,
        "is_archived": is_archived,
        "is_future": is_future,
        "recency_status": recency_status,
        "has_fee_conflict": has_fee_conflict,
        "fee_conflict_note": fee_conflict_note,
        "chunk_count": int(doc.get("chunk_count") or max(1, len(existing_chunk_ids))),
        "score": doc.get("score"),
        "content": content[:500],
        "content_preview": content[:200],
        "metadata": meta,
        "_chunk_texts": chunk_texts,
        "_chunk_records": doc.get("_chunk_records")
        if isinstance(doc.get("_chunk_records"), list)
        else [{"record_id": original_record_id, "question": question, "text": content, "page_ref": page_ref}],
    }


def _unique_ordered(values: Iterable[Any]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for v in values:
        s = str(v or "").strip()
        if not s or s in seen:
            continue
        seen.add(s)
        out.append(s)
    return out


def _visible_signature_key(item: dict[str, Any]) -> tuple[str, str, str, str, str, bool]:
    """Identify records that would render as visually identical SourceCards."""
    return (
        str(item.get("file_name") or item.get("source_file") or ""),
        str(item.get("section") or ""),
        str(item.get("doc_url") or ""),
        str(item.get("source_badge") or ""),
        str(item.get("page_ref") or ""),
        bool(item.get("has_fee_conflict", False)),
    )


def _merge_group_item(target: dict[str, Any], incoming: dict[str, Any]) -> None:
    target["chunk_count"] = int(target.get("chunk_count") or 1) + int(incoming.get("chunk_count") or 1)
    target["chunk_ids"] = _unique_ordered([*(target.get("chunk_ids") or []), *(incoming.get("chunk_ids") or [])])
    target["parent_doc_ids"] = _unique_ordered(
        [*(target.get("parent_doc_ids") or []), *(incoming.get("parent_doc_ids") or [])]
    )
    target["record_ids"] = _unique_ordered([*(target.get("record_ids") or []), *(incoming.get("record_ids") or [])])
    target["record_titles"] = _unique_ordered(
        [*(target.get("record_titles") or []), *(incoming.get("record_titles") or [])]
    )

    # Deduplicate exact repeated chunk text while preserving all unique records' content
    existing_texts = set(target.get("_chunk_texts") or [])
    for txt in incoming.get("_chunk_texts") or []:
        if txt and txt not in existing_texts:
            target.setdefault("_chunk_texts", []).append(txt)
            existing_texts.add(txt)

    existing_recs = target.setdefault("_chunk_records", [])
    existing_pairs = {(r.get("record_id"), r.get("text")) for r in existing_recs}
    for rec in incoming.get("_chunk_records") or []:
        pair = (rec.get("record_id"), rec.get("text"))
        if pair not in existing_pairs:
            existing_recs.append(rec)
            existing_pairs.add(pair)

    if incoming.get("has_fee_conflict"):
        target["has_fee_conflict"] = True
        if not target.get("fee_conflict_note") and incoming.get("fee_conflict_note"):
            target["fee_conflict_note"] = incoming["fee_conflict_note"]
        target["is_confirmed_policy"] = False

    target["record_count"] = max(
        1,
        len(target["parent_doc_ids"]) if target["parent_doc_ids"] else len(target["record_ids"]),
    )

    titles = target["record_titles"]
    if len(titles) == 1:
        target["question"] = titles[0]
    elif len(titles) > 1:
        preview = " · ".join(t[:70] for t in titles[:2])
        if len(titles) > 2:
            preview = f"{preview} · +{len(titles) - 2} more"
        target["question"] = preview


def deduplicate_and_group_sources(raw_docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Two-stage non-destructive deduplication and visual-card grouping:
    1. Merge multi-chunk hits from the same `parent_doc_id` preserving `chunk_count`.
    2. Group distinct records whose visible `(file_name, section, doc_url, source_badge, page_ref)`
       match, preserving all underlying `record_ids`, `record_titles`, `record_count`, and texts.
    3. Assign sequential final citation numbers `[1]..[M]` AFTER grouping.
    """
    normalized = [
        doc if ("_chunk_records" in doc and "source_badge" in doc and "record_ids" in doc)
        else normalize_source_item(doc, i + 1)
        for i, doc in enumerate(raw_docs)
    ]

    # Stage 1: Merge same parent_doc_id
    by_parent: list[dict[str, Any]] = []
    seen_parent: dict[str, dict[str, Any]] = {}
    for item in normalized:
        pid = str(item.get("parent_doc_id") or "").strip()
        if pid and pid in seen_parent:
            _merge_group_item(seen_parent[pid], item)
            continue
        cloned = {
            **item,
            "chunk_ids": list(item.get("chunk_ids") or []),
            "parent_doc_ids": list(item.get("parent_doc_ids") or []),
            "record_ids": list(item.get("record_ids") or []),
            "record_titles": list(item.get("record_titles") or []),
            "_chunk_texts": list(item.get("_chunk_texts") or []),
            "_chunk_records": list(item.get("_chunk_records") or []),
        }
        if pid:
            seen_parent[pid] = cloned
        by_parent.append(cloned)

    # Stage 2: Group visually-identical cards across distinct records while retaining all IDs & titles
    grouped: list[dict[str, Any]] = []
    seen_vis: dict[tuple[str, str, str, str, str, bool], dict[str, Any]] = {}
    for item in by_parent:
        vkey = _visible_signature_key(item)
        existing = seen_vis.get(vkey)
        if existing is not None:
            _merge_group_item(existing, item)
            continue
        item["record_count"] = max(
            1,
            len(item["parent_doc_ids"]) if item["parent_doc_ids"] else len(item["record_ids"]),
        )
        seen_vis[vkey] = item
        grouped.append(item)

    # Assign final 1..M citation indices AFTER grouping
    for idx, grp in enumerate(grouped, 1):
        grp["index"] = idx
        grp["group_key"] = (
            f"{grp.get('file_name', 'src')}|"
            f"{','.join(grp.get('record_ids') or [grp.get('parent_doc_id') or str(idx)])}"
        )

    return grouped


def serialize_citation_for_response(grp: dict[str, Any]) -> dict[str, Any]:
    """Strip internal prompt-only fields (`_chunk_texts`, `_chunk_records`) for API/SSE/storage."""
    return {
        k: v
        for k, v in grp.items()
        if not k.startswith("_")
    }


_LENTICULAR_CIT_RE = re.compile(r"【\s*(\d{1,2})(?:\s*[†:][^】\n]*)?\s*】")
_LABELED_BRACKET_CIT_RE = re.compile(r"\[\s*(\d{1,2})\s*:[^\]\n]+\]")


def normalize_inline_citations(text: Optional[str]) -> str:
    """
    Deterministically normalize model-specific inline citation markers into
    canonical `[N]` format without renumbering, inventing, or remapping sources.

    Supported formats:
      - `【1】` -> `[1]`
      - `【1†doc_2652a447cca1】` -> `[1]`
      - `【2: HOD — Electronics and Communication Engineering】` -> `[2]`
      - `[1: verified_facts.json]` -> `[1]`
      - `【3】【5】` -> `[3][5]`
    """
    if not text:
        return ""
    out = _LENTICULAR_CIT_RE.sub(r"[\1]", str(text))
    out = _LABELED_BRACKET_CIT_RE.sub(r"[\1]", out)
    return out
