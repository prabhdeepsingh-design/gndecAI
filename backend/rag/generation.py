"""
Generation stage — builds authority/recency-labeled context from hybrid retrieval,
short-circuits cleanly on insufficient information (avoiding wasted Groq calls),
calls Groq cloud LLM (supporting buffered streaming or non-streaming), and formats
verified citations strictly from retrieved source metadata.
"""

from __future__ import annotations

from contextlib import aclosing
import inspect
import logging
import re
import time
from typing import Any, Optional

from ..config import get_settings
from ..llm.llm import LLMError, call_model_async, call_model_async_stream
from ..query_normalizer import normalize_query_for_retrieval
from .citations import deduplicate_and_group_sources, serialize_citation_for_response
from .contracts import GenerationInput, GenerationOutput

logger = logging.getLogger(__name__)


def build_abstention_message(
    language_profile: str = "english",
    *,
    reason: Optional[str] = None,
    requested_lang: str = "auto",
) -> str:
    """Return a clear insufficient-information response in the user's preferred language."""
    if requested_lang == "pa-Latn" or (
        requested_lang == "auto" and language_profile in {"roman_punjabi", "mixed_roman_punjabi_english"}
    ):
        return (
            "Is sawal baare maujooda GNDEC records vich pakki jankari uplabdh nahi hai. "
            "Kripya sahi jankari layi college di official website gndec.ac.in vekho ya administration naal sampark karo."
        )

    if requested_lang == "pa-IN" or (
        requested_lang == "auto" and language_profile in {"punjabi_gurmukhi", "mixed_gurmukhi_english"}
    ):
        return (
            "ਮੌਜੂਦਾ GNDEC ਗਿਆਨ ਭੰਡਾਰ ਵਿੱਚ ਇਸ ਸਵਾਲ ਬਾਰੇ ਪੁਸ਼ਟ ਜਾਣਕਾਰੀ ਉਪਲਬਧ ਨਹੀਂ ਹੈ। "
            "ਕਿਰਪਾ ਕਰਕੇ ਅਧਿਕਾਰਤ ਵੇਰਵਿਆਂ ਲਈ gndec.ac.in ਵੇਖੋ ਜਾਂ ਕਾਲਜ ਪ੍ਰਸ਼ਾਸਨ ਨਾਲ ਸੰਪਰਕ ਕਰੋ।"
        )

    if requested_lang == "hi-IN" or (
        requested_lang == "auto" and language_profile in {"hindi", "mixed_hindi_english"}
    ):
        return (
            "वर्तमान में उपलब्ध GNDEC रिकॉर्ड में इस प्रश्न के बारे में पुष्ट जानकारी उपलब्ध नहीं है। "
            "कृपया आधिकारिक विवरण के लिए gndec.ac.in देखें या कॉलेज प्रशासन से संपर्क करें।"
        )

    # Keep internal technical/debug strings (e.g. best_dense=..., best_bm25=...) out of user replies.
    return (
        "I do not have confirmed information about that in the currently indexed GNDEC records. "
        "Please verify directly with the relevant GNDEC department or on the official portal at gndec.ac.in."
    )


_FEE_YEAR_RANGE_RE = re.compile(r"\b(20\d{2})[-–]((?:20)?\d{2})\b")
_FEE_YEAR_SINGLE_RE = re.compile(r"\b(20\d{2})\b")
_OFFICIAL_FEE_PORTAL_URL = "https://admission.gndec.ac.in/Fee_Structure.php"


def _extract_fee_conflict_evidence(grouped_sources: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
    """Collect evidence-backed source labels and academic years from conflicting fee groups only."""
    source_labels: list[str] = []
    seen_sources: set[str] = set()
    year_ranges: list[str] = []
    single_years: list[str] = []

    for grp in grouped_sources:
        if not grp.get("has_fee_conflict"):
            continue
        file_name = str(grp.get("file_name") or grp.get("source_file") or "").strip()
        idx = grp.get("index")
        base_label = f"[{idx}: {file_name}]" if idx is not None and file_name else (file_name or f"[{idx}]")
        ref_detail = str(grp.get("doc_url") or grp.get("page_ref") or "").strip()
        if ref_detail and ref_detail.lower() != file_name.lower():
            label = f"{base_label} ({ref_detail})"
        else:
            label = base_label
        if label and label not in seen_sources:
            seen_sources.add(label)
            source_labels.append(label)

        evidence_text = " ".join(
            str(grp.get(k) or "")
            for k in ("last_updated", "fee_conflict_note", "question", "content")
        )
        for m in _FEE_YEAR_RANGE_RE.finditer(evidence_text):
            yr = f"{m.group(1)}-{m.group(2)}"
            if yr not in year_ranges:
                year_ranges.append(yr)
        for m in _FEE_YEAR_SINGLE_RE.finditer(str(grp.get("last_updated") or "")):
            yr = m.group(1)
            if yr not in single_years and not any(yr in r for r in year_ranges):
                single_years.append(yr)

    years = year_ranges if year_ranges else single_years
    return source_labels[:4], years[:3]


def _build_fee_conflict_abstention_message(
    grouped_sources: list[dict[str, Any]],
    language_profile: str = "english",
    *,
    requested_lang: str = "auto",
) -> str:
    """
    Build a user-safe multilingual uncertainty message when only conflicting/disputed
    fee records were retrieved. Never outputs unsupported fee amounts or internal debug strings.
    """
    source_labels, years = _extract_fee_conflict_evidence(grouped_sources)
    sources_str = ", ".join(source_labels)
    years_str = ", ".join(years)

    if requested_lang == "pa-Latn" or (
        requested_lang == "auto" and language_profile in {"roman_punjabi", "mixed_roman_punjabi_english"}
    ):
        year_part = f" ({years_str})" if years_str else ""
        src_part = f" (sarot: {sources_str})" if sources_str else ""
        return (
            f"Is fee sawal baare maujooda GNDEC records vich conflicting/disputed jankari mili hai{year_part}{src_part}, "
            "ate pakki jankari uplabdh nahi hai. Is layi main koi fee raashi confirm nahi kar sakda. "
            f"Kripya naveen official GNDEC fee notice ate {_OFFICIAL_FEE_PORTAL_URL} te verify karo."
        )

    if requested_lang == "pa-IN" or (
        requested_lang == "auto" and language_profile in {"punjabi_gurmukhi", "mixed_gurmukhi_english"}
    ):
        year_part = f" ({years_str})" if years_str else ""
        src_part = f" (ਸਰੋਤ: {sources_str})" if sources_str else ""
        return (
            f"ਇਸ ਫ਼ੀਸ ਸਵਾਲ ਬਾਰੇ ਮੌਜੂਦਾ GNDEC ਰਿਕਾਰਡਾਂ ਵਿੱਚ ਆਪਸ ਵਿੱਚ ਮੇਲ ਨਾ ਖਾਂਦੀ/ਵਿਵਾਦਿਤ ਜਾਣਕਾਰੀ ਮਿਲੀ ਹੈ{year_part}{src_part}, "
            "ਅਤੇ ਪੁਸ਼ਟ ਜਾਣਕਾਰੀ ਉਪਲਬਧ ਨਹੀਂ ਹੈ। ਇਸ ਲਈ ਕੋਈ ਵੀ ਫ਼ੀਸ ਰਾਸ਼ੀ ਯਕੀਨੀ ਤੌਰ 'ਤੇ ਨਹੀਂ ਦੱਸੀ ਜਾ ਸਕਦੀ। "
            f"ਕਿਰਪਾ ਕਰਕੇ ਤਾਜ਼ਾ ਅਧਿਕਾਰਤ GNDEC ਫ਼ੀਸ ਨੋਟਿਸ ਅਤੇ {_OFFICIAL_FEE_PORTAL_URL} 'ਤੇ ਜਾਂਚ ਕਰੋ।"
        )

    if requested_lang == "hi-IN" or (
        requested_lang == "auto" and language_profile in {"hindi", "mixed_hindi_english"}
    ):
        year_part = f" ({years_str})" if years_str else ""
        src_part = f" (स्रोत: {sources_str})" if sources_str else ""
        return (
            f"इस शुल्क प्रश्न के बारे में वर्तमान GNDEC रिकॉर्ड में परस्पर विरोधी/विवादित जानकारी मिली है{year_part}{src_part}, "
            "और पुष्ट जानकारी उपलब्ध नहीं है। इसलिए किसी भी शुल्क राशि की पुष्टि नहीं की जा सकती। "
            f"कृपया नवीनतम आधिकारिक GNDEC शुल्क नोटिस और {_OFFICIAL_FEE_PORTAL_URL} पर सत्यापन करें।"
        )

    year_part = f" ({years_str})" if years_str else ""
    src_part = f" in {sources_str}" if sources_str else ""
    return (
        f"I cannot confirm this fee amount because only conflicting or disputed fee records{year_part} were found{src_part}, "
        "without corroboration from a current official fee table or notice. "
        f"Please check the latest official GNDEC fee notice and verify directly at {_OFFICIAL_FEE_PORTAL_URL}."
    )


def _language_instruction(requested_lang: str, language_profile: str) -> str:
    if requested_lang == "pa-Latn":
        return (
            "Respond naturally in polite, idiomatic Roman Punjabi (Latin script) using respectful plural verb agreement "
            "('han', 'padhaunde han' for faculty and officials) and Punjabi pronouns/connectors ('Eh', 'vich', 'layi', "
            "'ton', 'naal', 'ate', 'da/de/di') rather than Hindi words like 'Ye', 'ke liye', 'se', or 'kya'. Keep "
            "official English department names, designations, subject names, numbers, URLs, and @gndec.ac.in emails exact."
        )
    if requested_lang == "pa-IN" or (
        requested_lang == "auto" and language_profile == "punjabi_gurmukhi"
    ):
        return (
            "Respond in natural, respectful Punjabi (Gurmukhi script) using consistent grammatical and respectful plural "
            "agreement (prefer 'ਹਨ' and 'ਪੜ੍ਹਾਉਂਦੇ ਹਨ' for faculty and officials). Keep the response concise "
            "(prefer around 6-8 short bullet points, preserve essential facts, quotas, deadlines, portals, and helplines, "
            "and always finish with a complete sentence). Avoid awkward literal English translations or unnecessary Hindi "
            "expressions, translate 'parent' as 'ਮਾਪੇ' or 'ਮਾਤਾ-ਪਿਤਾ' and 'either parent' as 'ਮਾਤਾ ਜਾਂ ਪਿਤਾ' (never 'ਕਿਸੇ ਵੱਡੇ'), "
            "and keep official English branch codes, department names, subject codes, URLs, and @gndec.ac.in email addresses exact."
        )
    if requested_lang == "auto" and language_profile == "mixed_gurmukhi_english":
        return (
            "Respond in natural, respectful Punjabi (Gurmukhi script) using consistent plural agreement ('ਹਨ', "
            "'ਪੜ੍ਹਾਉਂਦੇ ਹਨ'), allowing natural mixing with official English department names, designations, subject "
            "names, branch codes, URLs, and @gndec.ac.in email addresses. Keep the response concise (prefer around 6-8 "
            "short bullet points, preserve essential facts, quotas, deadlines, portals, and helplines, and always finish "
            "with a complete sentence). Avoid awkward literal translations or Hindi expressions, and translate 'parent' as "
            "'ਮਾਪੇ' or 'ਮਾਤਾ-ਪਿਤਾ' and 'either parent' as 'ਮਾਤਾ ਜਾਂ ਪਿਤਾ' (never 'ਕਿਸੇ ਵੱਡੇ')."
        )
    if requested_lang == "hi-IN" or (
        requested_lang == "auto" and language_profile in {"hindi", "mixed_hindi_english"}
    ):
        return (
            "Respond in clear, simple Hindi using Devanagari script (keep official branch codes, college/faculty names, "
            "numbers, URLs, and @gndec.ac.in email addresses accurate)."
        )
    if language_profile in {"roman_punjabi", "mixed_roman_punjabi_english"}:
        return (
            "Respond naturally in polite, idiomatic Roman Punjabi (Latin script) using respectful plural verb agreement "
            "('han', 'padhaunde han' for faculty and officials) and Punjabi pronouns/connectors ('Eh', 'vich', 'layi', "
            "'ton', 'naal', 'ate', 'da/de/di') rather than Hindi words like 'Ye', 'ke liye', 'se', or 'kya'. Keep "
            "official English department names, designations, subject names, numbers, URLs, and @gndec.ac.in emails exact."
        )
    return "Respond clearly and directly in simple English."


def _authority_label(meta: dict[str, Any]) -> str:
    cls = meta.get("source_classification") or ""
    rel = meta.get("source_reliability") or ""
    is_policy = bool(meta.get("is_confirmed_policy", False))
    is_arch = bool(meta.get("is_archived", False))
    is_fut = bool(meta.get("is_future", False))

    if rel in {"dynamic_unverified", "third_party_unverified"}:
        return "UNVERIFIED WEB / EXTERNAL SNIPPET (NEVER state as confirmed GNDEC policy)"
    if is_arch:
        return "HISTORICAL / ARCHIVED OFFICIAL RECORD (Past scheme/old notice — NOT current active rule)"
    if is_fut:
        return "FUTURE / SCHEDULED OFFICIAL RECORD (Upcoming — not yet active today)"
    if meta.get("has_fee_conflict"):
        return "LEGACY / CONFLICTED FEE SUMMARY (2024-25 node/572 stub — DO NOT treat as confirmed policy or blend with fee_structures.json / 2026 notices)"
    if cls == "official_faculty_profile":
        return "VERIFIED OFFICIAL FACULTY PROFILE (Public directory info — NOT a college policy)"
    if cls == "official_syllabus":
        return "VERIFIED OFFICIAL SYLLABUS / CURRICULUM (Academic document — NOT an admission or fee policy)"
    if cls == "official_curriculum_list":
        return "VERIFIED OFFICIAL CURRICULUM / PROGRAMS OFFERED"
    if cls == "official_placement_info":
        return "VERIFIED OFFICIAL PLACEMENT INFORMATION (Informational — NOT regulatory policy)"
    if cls == "official_datesheet":
        return "VERIFIED OFFICIAL EXAMINATION DATESHEET / SCHEDULE"
    if is_policy:
        return "VERIFIED OFFICIAL COLLEGE POLICY / FEE OR ADMISSION RULE"
    return "VERIFIED OFFICIAL INFORMATION (Informational college record — NOT regulatory policy)"


def _format_citations(docs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped = deduplicate_and_group_sources(docs)
    return [serialize_citation_for_response(grp) for grp in grouped]


def build_grounded_prompt(input_: GenerationInput) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    """
    Build strict grounded prompt using pre-generation grouped citations `[1]..[M]`
    so the inline numbers supplied to the LLM match displayed UI SourceCards 1:1.
    """
    docs = input_.retrieval_output.combined_documents or []
    ret_meta = input_.retrieval_output.metadata or {}
    q_info = ret_meta.get("query_analysis") or normalize_query_for_retrieval(input_.query)
    original_query = ret_meta.get("original_query") or input_.query
    lang_profile = q_info.get("language_profile", "english")

    grouped_sources = deduplicate_and_group_sources(docs)
    citations = [serialize_citation_for_response(grp) for grp in grouped_sources]

    context_blocks: list[str] = []
    has_any_fee_conflict = any(bool(g.get("has_fee_conflict")) for g in grouped_sources)

    for grp in grouped_sources:
        authority = _authority_label(grp)
        parts = [f"[{grp['index']}] Source: {grp['file_name']} | Category: {grp['category']}"]
        rec_ids = grp.get("record_ids") or []
        if rec_ids:
            parts.append(f"Record IDs: {', '.join(rec_ids[:4])}{'...' if len(rec_ids) > 4 else ''}")
        if grp.get("record_count", 1) > 1:
            parts.append(f"Grouped Records: {grp['record_count']} ({grp.get('chunk_count', 1)} sections)")
        elif grp.get("chunk_count", 1) > 1:
            parts.append(f"Sections: {grp['chunk_count']}")
        if grp.get("question"):
            parts.append(f"Title/Question: {grp['question']}")
        if grp.get("section"):
            parts.append(f"Section: {grp['section']}")
        if grp.get("page_ref"):
            parts.append(f"Page/Ref: {grp['page_ref']}")
        if grp.get("doc_url"):
            parts.append(f"URL: {grp['doc_url']}")
        if grp.get("last_updated"):
            parts.append(f"Date/Year: {grp['last_updated']} ({grp.get('recency_status')})")
        else:
            parts.append(f"Recency: {grp.get('recency_status') or 'undated'}")
        parts.append(f"Classification: {authority}")
        header = " | ".join(parts)

        records = grp.get("_chunk_records") or []
        if len(records) <= 1:
            body_txt = (grp.get("_chunk_texts") or [grp.get("content", "")])[0].strip()
            block = f"{header}\nContent:\n{body_txt}"
        else:
            rec_lines = [f"Content ({len(records)} grouped chunks/records under citation [{grp['index']}]):"]
            for sub_i, rec in enumerate(records, 1):
                sub_title = rec.get("question") or grp.get("question") or ""
                sub_id = rec.get("record_id") or ""
                sub_hdr = f"  ({sub_i}) [{sub_id}] {sub_title}".strip()
                rec_lines.append(f"{sub_hdr}\n  {str(rec.get('text') or '').strip()}")
            block = f"{header}\n" + "\n\n".join(rec_lines)

        if grp.get("has_fee_conflict"):
            block += f"\n[FEE CONFLICT WARNING]: {grp.get('fee_conflict_note')}"
        context_blocks.append(block)

    history_lines = [
        f"{m.get('type', 'user')}: {m.get('content', '')}"
        for m in (input_.conversation_history or [])[-6:]
        if m.get("content")
    ]
    history_text = "\n".join(history_lines) if history_lines else "No prior conversation."
    effective_lang = input_.language
    if effective_lang == "auto":
        q_l = original_query.lower()
        if re.search(r"\bin punjabi\b", q_l) or "punjabi vich" in q_l or "ਪੰਜਾਬੀ ਵਿੱਚ" in original_query:
            effective_lang = "pa-IN"
        elif re.search(r"\bin hindi\b", q_l):
            effective_lang = "hi-IN"
    lang_instr = _language_instruction(effective_lang, lang_profile)
    max_cit = len(citations)
    citation_range_note = (
        f"Valid source numbers in this context are strictly [1] through [{max_cit}]. NEVER cite a number above [{max_cit}]."
        if max_cit > 0
        else "No external sources are numbered."
    )
    fee_query_matched = (
        has_any_fee_conflict
        or "fee" in original_query.lower()
        or "tfw" in original_query.lower()
        or "pms" in original_query.lower()
        or "maintenance allowance" in original_query.lower()
        or "ਫੀਸ" in original_query
        or "fees" in original_query.lower()
    )
    legacy_conflict_clause = (
        " Also explicitly disclose any conflicting legacy or undated verified_facts.json figures marked conflicted/unverified rather than blending them into current fees (cite a year or date ONLY if explicitly printed in that source text)."
        if has_any_fee_conflict
        else ""
    )
    fee_conflict_rule = (
        f"\n   - FEE CONFLICT & PROGRAM SEPARATION RULE: Expand category acronyms accurately ('TFW' = Tuition Fee Waiver, 'PMS' = Post-Matric Scholarship; '(Total)' columns in fee_structures.json represent Day Scholar fees without hostel, separate from '(Hostel Boys)' and '(Hostel Girls)'). Keep PMS strictly distinct from TFW: describe PMS maintenance allowance as covered/provided under Government norms (NEVER say the maintenance allowance itself is 'waived', and NEVER claim PMS waives all college fees). Prioritize official `fee_structures.json` tables and dated current notices, keep B.Tech and M.Tech fee amounts strictly separated by course/semester/accommodation (NEVER combine them into one unlabelled number or table), NEVER extrapolate missing semesters (e.g. Sem 6-8) if only partial rows appear in context, clearly state if a figure asked by the user is absent from the retrieved records, and keep tables/bullets concise so the response completes cleanly.{legacy_conflict_clause}"
        if fee_query_matched
        else ""
    )
    has_faculty_context = any(
        (grp.get("source_classification") == "official_faculty_profile")
        or (grp.get("source_file") == "faculty.json")
        or ("hod" in str(grp.get("question") or "").lower())
        or ("faculty" in str(grp.get("section") or "").lower())
        for grp in citations
    )
    q_lower = original_query.lower()
    faculty_query_matched = has_faculty_context or any(
        kw in q_lower
        for kw in ("faculty", "professor", "hod", "teaches", "teacher", "padhaunda", "ਪੜ੍ਹਾਉਂਦਾ", "ਅਧਿਆਪਕ", "ਕੌਣ", "kaun")
    )
    explicit_internal_detail = any(
        kw in q_lower
        for kw in (
            "employee id", "emp id", "id number", "appointment", "joining", "join date",
            "ਕਰਮਚਾਰੀ", "ਆਈ.ਡੀ", "ਨਿਯੁਕਤੀ", "ਤਾਰੀਖ",
        )
    )
    faculty_hygiene_rule = (
        "\n   - FACULTY PRESENTATION HYGIENE: For faculty and HOD answers, prioritize faculty name, designation, "
        "department, subject taught, HOD responsibility (if any), official college email, and office contact number "
        "(when relevant). Do NOT unnecessarily display internal employee IDs, appointment dates, internal roster/brochure "
        "codes (such as MD26, IB26, or roster counts), internal status labels (such as PROBABLE_CURRENT or CONFIRMED_CURRENT), "
        "or internal database/record IDs (such as fac_...) unless the user explicitly asks for that specific detail."
        if faculty_query_matched and not explicit_internal_detail
        else (
            "\n   - FACULTY PRESENTATION HYGIENE: Include the specifically requested employee ID or appointment date "
            "only when supported by the retrieved official records, and omit unrelated internal status tags "
            "(such as PROBABLE_CURRENT) or database IDs."
            if faculty_query_matched
            else ""
        )
    )

    prompt = f"""You are the official GNDEC (Guru Nanak Dev Engineering College, Ludhiana) AI College Assistant.

STRICT GROUNDING & HONESTY RULES:
1. Answer ONLY using facts explicitly present in the Retrieved GNDEC Context below. NEVER invent facts, fees, percentages, dates, URLs, page numbers, faculty designations, HOD titles, or email addresses.
2. LANGUAGE: {lang_instr}
3. SOURCE TRUST & POLICY DISTINCTION:
   - Use verified official sources first.
   - Do NOT present faculty profiles, placement info, ordinary informational records, dynamic web snippets, or third-party sources as confirmed college policy.
   - Only present public faculty names, designations, departments, HOD roles, and official college emails when they appear verbatim in the context. If asked for a department HOD and the context only shows Associate/Assistant Professors without stating HOD/Head of Department, explicitly clarify that confirmed HOD information is not in the retrieved records.{faculty_hygiene_rule}
4. DATES, ARCHIVES & CONFLICTS:
   - Never present ARCHIVED/historical notices or old 2004–2017 schemes as active current rules; clearly mention their scheme/year.
   - Label FUTURE/SCHEDULED items as upcoming/scheduled rather than already active.
   - If retrieved sources contain conflicting numbers, dates, or claims, explicitly explain the conflict citing both sources instead of silently choosing one.{fee_conflict_rule}
5. CITATIONS & INSUFFICIENT INFO:
   - {citation_range_note}
   - Cite relevant sources inline using ONLY those exact numbered sources like [1: source_file] or [2: fee_structures.json]. Include exact real section/page/URL only when provided in context.
   - If the context does not contain confirmed facts to answer the question accurately, clearly say you do not have enough confirmed information and avoid guessing.
6. NUMERICAL & COMPARISON GROUNDING:
   - Copy exact fee amounts, percentages, dates, and quotas verbatim from the retrieved context along with their source and year/scheme.
   - State a difference or numerical comparison ONLY if that difference is explicitly stated or directly supported in the retrieved context; NEVER compute differences mentally, round figures, or hardcode numbers.
7. BREVITY & FOCUS: Answer ONLY what the user actually asked. Keep answers crisp and direct (typically 1–4 short sentences or a tight bullet list). Do NOT dump unrelated faculty profiles, fee tables, hostel rules, or extra sections that were not requested. No `<think>` reasoning leakage.
8. SYLLABI & LIST FORMATTING: For syllabus, curriculum, or subject-list queries, present concise bullet lines (`Code: Subject Title`) rather than wide multi-column Markdown tables, never repeat words or phrases consecutively, and always finish cleanly with a complete sentence.

Conversation History:
{history_text}

Retrieved GNDEC Context:
{chr(10).join(context_blocks) if context_blocks else "No context documents retrieved."}

User Question:
{original_query}

Verified Grounded Answer:"""

    return prompt, citations, {
        "language_profile": lang_profile,
        "requested_language": effective_lang,
        "original_query": original_query,
    }


def _check_insufficient_before_llm(input_: GenerationInput) -> Optional[GenerationOutput]:
    """Short-circuit cleanly without spending Groq calls when retrieval evidence is insufficient."""
    docs = input_.retrieval_output.combined_documents or []
    ret_meta = input_.retrieval_output.metadata or {}
    coverage = ret_meta.get("coverage_assessment") or {}
    q_info = ret_meta.get("query_analysis") or normalize_query_for_retrieval(input_.query)
    lang_profile = q_info.get("language_profile", "english")

    if not docs or coverage.get("sufficient") is False:
        reason = coverage.get("reason")
        msg = build_abstention_message(
            lang_profile,
            reason=reason,
            requested_lang=input_.language,
        )
        return GenerationOutput(
            answer=msg,
            citations=_format_citations(docs[:2]) if docs else [],
            model="abstention_no_llm",
            tokens_used=0,
            latency_ms=0,
            metadata={
                "insufficient_information": True,
                "abstention_reason": reason or "Insufficient retrieved evidence",
                "language_profile": lang_profile,
                "buffered_verified_mode": True,
            },
        )

    # Guard against unverified-only results on policy questions
    has_verified = any(
        (d.get("source_reliability") or (d.get("metadata") or {}).get("source_reliability")) == "verified_official"
        for d in docs
    )
    if not has_verified:
        msg = build_abstention_message(
            lang_profile,
            reason="Only unverified web results were found; no confirmed official GNDEC record supports this claim.",
            requested_lang=input_.language,
        )
        return GenerationOutput(
            answer=msg,
            citations=_format_citations(docs),
            model="abstention_unverified_only",
            tokens_used=0,
            latency_ms=0,
            metadata={
                "insufficient_information": True,
                "abstention_reason": "unverified_only",
                "language_profile": lang_profile,
                "buffered_verified_mode": True,
            },
        )

    # Guard against relying SOLELY on conflicted legacy 2024-25 fee stubs without authoritative fee tables/notices
    grouped_preview = deduplicate_and_group_sources(docs)
    has_conflict_stub = any(bool(g.get("has_fee_conflict")) for g in grouped_preview)
    has_authoritative_fee_doc = any(
        g.get("source_classification") in {"official_fee_document", "official_notice"}
        and not g.get("has_fee_conflict")
        for g in grouped_preview
    )
    if has_conflict_stub and not has_authoritative_fee_doc and all(
        g.get("has_fee_conflict") or g.get("source_reliability") != "verified_official"
        for g in grouped_preview
    ):
        msg = _build_fee_conflict_abstention_message(
            grouped_preview,
            lang_profile,
            requested_lang=input_.language,
        )
        return GenerationOutput(
            answer=msg,
            citations=[serialize_citation_for_response(g) for g in grouped_preview],
            model="abstention_fee_conflict_only",
            tokens_used=0,
            latency_ms=0,
            metadata={
                "insufficient_information": True,
                "abstention_reason": "fee_conflict_without_corroboration",
                "language_profile": lang_profile,
                "buffered_verified_mode": True,
            },
        )
    return None


def _accepts_kwarg(fn: Any, kwarg: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return kwarg in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


def _collapse_repetition_loops(text: str) -> str:
    """Collapse degenerate consecutive multi-word repetition loops if an LLM gets stuck."""
    if not text:
        return text
    return re.sub(
        r"(\b[\w\-\.]+(?:\s+[\w\-\.]+){0,3}\b)(?:\s+\1){3,}",
        r"\1",
        text,
        flags=re.IGNORECASE,
    )


async def generate(input_: GenerationInput, *, use_stream_buffer: bool = False) -> GenerationOutput:
    """
    Generate candidate response from Groq into a server-side buffer (never released
    directly to users prior to `verification.verify()`). Propagates `LLMError` so
    FastAPI returns non-sensitive HTTP 429/502/503/504 codes cleanly.
    """
    start_time = time.time()
    early_abstention = _check_insufficient_before_llm(input_)
    if early_abstention is not None:
        return early_abstention

    cfg = get_settings()
    prompt, citations, p_meta = build_grounded_prompt(input_)
    telemetry: dict[str, Any] = {}
    q_low = (input_.query or "").lower()
    is_list_or_syllabus = any(
        kw in q_low
        for kw in (
            "syllabus", "syllabi", "subject", "subjects", "scheme", "curriculum",
            "faculty", "list all", "ਸਿਲੇਬਸ", "ਵਿਸ਼ੇ", "सिलेबस", "सब्जेक्ट",
        )
    )
    list_max_tokens = max(int(cfg.llm_max_tokens), 1536) if is_list_or_syllabus else None

    try:
        if use_stream_buffer:
            chunks: list[str] = []
            stream_kwargs: dict[str, Any] = {
                "prompt": prompt,
                "temperature": input_.temperature,
                "settings": cfg,
            }
            if list_max_tokens is not None and _accepts_kwarg(call_model_async_stream, "max_tokens"):
                stream_kwargs["max_tokens"] = list_max_tokens
            if _accepts_kwarg(call_model_async_stream, "telemetry_out"):
                stream_kwargs["telemetry_out"] = telemetry
            async with aclosing(call_model_async_stream(**stream_kwargs)) as stream_gen:
                async for delta in stream_gen:
                    chunks.append(delta)
            answer_text = _collapse_repetition_loops("".join(chunks).strip())
        else:
            sync_kwargs: dict[str, Any] = {
                "prompt": prompt,
                "temperature": input_.temperature,
                "settings": cfg,
            }
            if list_max_tokens is not None and _accepts_kwarg(call_model_async, "max_tokens"):
                sync_kwargs["max_tokens"] = list_max_tokens
            if _accepts_kwarg(call_model_async, "telemetry_out"):
                sync_kwargs["telemetry_out"] = telemetry
            answer_text = _collapse_repetition_loops(await call_model_async(**sync_kwargs))

        latency_ms = int((time.time() - start_time) * 1000)
        configured_model = telemetry.get("configured_model") or cfg.groq_model
        actual_model = telemetry.get("model_used") or configured_model
        failover_used = bool(telemetry.get("failover_used", False))
        attempted_models = telemetry.get("attempted_models") or [actual_model]
        provider_used = telemetry.get("provider_used") or cfg.model_provider
        if failover_used:
            logger.info(
                "[Generation] Failover model telemetry: configured=%s -> actual=%s/%s",
                configured_model,
                provider_used,
                actual_model,
            )

        prompt_tokens = int(telemetry.get("prompt_tokens") or 0)
        completion_tokens = int(telemetry.get("completion_tokens") or 0)
        total_tokens = int(telemetry.get("total_tokens") or 0)

        return GenerationOutput(
            answer=answer_text.strip(),
            citations=citations,
            model=actual_model,
            tokens_used=total_tokens,
            latency_ms=latency_ms,
            metadata={
                "context_docs": len(input_.retrieval_output.combined_documents),
                "prompt_chars": len(prompt),
                "language_profile": p_meta["language_profile"],
                "requested_language": p_meta.get("requested_language", input_.language),
                "insufficient_information": False,
                "buffered_verified_mode": True,
                "configured_model": configured_model,
                "model_used": actual_model,
                "provider_used": provider_used,
                "failover_used": failover_used,
                "attempted_models": attempted_models,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
            },
        )
    except LLMError:
        # Preserve exact auth / rate-limit / timeout error types for FastAPI error handlers
        raise
    except Exception as exc:
        logger.error("[Generation] Unexpected failure (%s): %s", type(exc).__name__, exc)
        raise
