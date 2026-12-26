"""
Verification stage — validates that generated responses are strictly supported by
retrieved GNDEC context BEFORE release to the user, without extra LLM API calls.

Checks:
1. Reasoning `<think>` / prompt-leak sanitization (`strip_scrape_leaks`).
2. Honest abstention pass-through (`insufficient_information`).
3. Fabricated email / URL / numerical / currency / HOD claim detection.
4. Multilingual (English, Punjabi Gurmukhi, Roman Punjabi) token grounding overlap.
5. Source conflict & unverified-source policy claim checks.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from ..query_normalizer import (
    ALL_TOKEN_RE,
    ASCII_WORD_RE,
    DEVANAGARI_RE,
    GURMUKHI_DIGIT_MAP,
    GURMUKHI_LEXICON,
    GURMUKHI_RE,
    HINDI_LEXICON,
    INDIC_DIGIT_MAP,
    ROMAN_PUNJABI_LEXICON,
    normalize_query_for_retrieval,
)
from ..verify import strip_scrape_leaks
from .citations import normalize_inline_citations
from .contracts import VerificationInput, VerificationOutput, VerificationStatus
from .generation import build_abstention_message

logger = logging.getLogger(__name__)

_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b", re.IGNORECASE)
_URL_RE = re.compile(r"https?://[^\s)\]>\"']+", re.IGNORECASE)
_THINK_TAG_RE = re.compile(r"<think>[\s\S]*?(?:</think>|\Z)", re.IGNORECASE)
_NUM_TOKEN_RE = re.compile(r"(?:\b\d{1,3}(?:,\d{3})+|\b\d+)(?:\.\d+)?%?")
_ACADEMIC_YEAR_RANGE_RE = re.compile(r"\b((?:19|20)\d{2})\s*[-–—/]\s*(\d{2})\b")
_HOD_CLAIM_RE = re.compile(
    r"(?i)(?:is\s+(?:currently\s+)?(?:the\s+)?(?:hod|head\s+of\s+(?:the\s+)?department)|"
    r"head\s+of\s+(?:the\s+)?department\s*\(?hod\)?\s+is)"
)
_POLICY_CLAIM_RE = re.compile(r"(?i)\b(?:confirmed\s+college\s+policy|official\s+college\s+policy)\b")
_INLINE_CITATION_RE = re.compile(r"\[(\d{1,2})(?:\s*:[^\]]*)?\]")
_LEGACY_CONFLICT_NUMS_RE = re.compile(r"\b(?:84,?829|49,?729|47,?329)\b")
_CONFLICT_ACK_RE = re.compile(
    r"(?i)(?:conflict|discrepanc|legacy|2024[-–]25|unverified|differ|cannot\s+confirm|verify\s+directly|"
    r"instead\s+of|not\s+corroborated|separately|conflicting|ਵੱਖ|ਫਰਕ|ਪੁਰਾਣ|ਪੁਸ਼ਟੀ|alag|purane)"
)
_BTECH_TFW_NUMS_RE = re.compile(r"\b(?:30,?929|51,?229|48,?829|68,?429)\b")
_MTECH_TFW_NUMS_RE = re.compile(r"\b(?:46,?559|60,?839|79,?559|31,?320|33,?459|41,?739|55,?459)\b")
_MTECH_SHARED_LATERAL_RE = re.compile(r"\b27,?839\b")
_QUERY_NUM_ABSENCE_RE = re.compile(
    r"(?i)(?:do\s+not\s+contain|does\s+not\s+contain|does\s+not\s+appear|do\s+not\s+appear|not\s+appear|"
    r"not\s+contain|not\s+mention|not\s+mentioned|not\s+found|not\s+listed|not\s+present|"
    r"not\s+reflected|no\s+mention|no\s+record|no\s+single|cannot\s+explain|cannot\s+confirm|"
    r"cannot\s+verify|absent|missing|discrepanc|conflict|unverified|legacy|"
    r"not\s+corroborated|ਨਹੀਂ|ਮੌਜੂਦ\s+ਨਹੀਂ|nahi|nhi)"
)
_AFFIRMATIVE_FEE_CLAIM_RE = re.compile(
    r"(?i)(?:fee\s+is|fees\s+(?:are|is)|payable\s+is|charges?\s+(?:are|is)|tuition\s+is|"
    r"is\s+(?:rs\.?|inr|₹)\s*\d)"
)


def _check_inline_citations(answer: str, citations: list[dict[str, Any]]) -> list[str]:
    """Ensure every inline numeric citation `[k]` maps to an active grouped source `[1..M]`."""
    if not citations:
        return []
    max_idx = len(citations)
    bad: list[int] = []
    for m in _INLINE_CITATION_RE.finditer(answer or ""):
        num = int(m.group(1))
        if num < 1 or num > max_idx:
            bad.append(num)
    if bad:
        return [f"Inline citation(s) out of displayed source range [1..{max_idx}]: {sorted(set(bad))}"]
    return []


def _check_fee_conflict_safety(answer: str, docs: list[dict[str, Any]]) -> list[str]:
    """Prevent silent blending of disputed 2024-25 TFW/PMS fees or unlabeled B.Tech vs M.Tech figures."""
    issues: list[str] = []
    norm_ans = (answer or "").translate(GURMUKHI_DIGIT_MAP)
    has_conflict_source = any(
        bool(
            d.get("has_fee_conflict")
            or (d.get("metadata") or {}).get("has_fee_conflict")
            or ((d.get("academic_metadata") or (d.get("metadata") or {}).get("academic_metadata") or {}).get("fee_conflict"))
        )
        for d in docs
    )
    if _LEGACY_CONFLICT_NUMS_RE.search(norm_ans) and has_conflict_source:
        if not _CONFLICT_ACK_RE.search(norm_ans):
            issues.append(
                "Presented legacy/conflicted 2024-25 fee figure without disclosing conflict or unverified status"
            )

    has_btech_amt = bool(_BTECH_TFW_NUMS_RE.search(norm_ans))
    has_mtech_amt = bool(
        _MTECH_TFW_NUMS_RE.search(norm_ans)
        or (_MTECH_SHARED_LATERAL_RE.search(norm_ans) and not re.search(r"(?i)\blateral\b", norm_ans))
    )
    if has_btech_amt and has_mtech_amt:
        has_btech_label = bool(re.search(r"(?i)\bb\.?\s*tech\b", norm_ans))
        has_mtech_label = bool(re.search(r"(?i)\bm\.?\s*tech\b", norm_ans))
        if not (has_btech_label and has_mtech_label):
            issues.append("Combined B.Tech and M.Tech fee figures without clearly distinguishing both programs")
    return issues


def _strip_md_for_match(text: str) -> str:
    """Normalize Markdown emphasis and narrow spaces so negation phrases match reliably."""
    cleaned = re.sub(r"[\*_`]+", "", text or "")
    cleaned = cleaned.replace("\u202f", " ").replace("\u00a0", " ")
    return re.sub(r"\s+", " ", cleaned).strip()


def _filter_negated_query_numbers(
    raw_unsupported: set[str],
    query_nums: set[str],
    answer: str,
) -> set[str]:
    """Exempt user-supplied numbers only when explicitly declared absent/disputed without affirmative fee claims."""
    if not raw_unsupported:
        return set()
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", answer or "") if p.strip()]
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", answer or "") if s.strip()]
    remaining: set[str] = set()
    for n in raw_unsupported:
        if n not in query_nums:
            remaining.add(n)
            continue
        matching_paras = [p for p in paragraphs if n in _extract_groundable_numbers(p)]
        matching_sents = [s for s in sentences if n in _extract_groundable_numbers(s)]
        if not matching_paras:
            remaining.add(n)
            continue
        has_explicit_denial = any(_QUERY_NUM_ABSENCE_RE.search(_strip_md_for_match(p)) for p in matching_paras)
        in_table_cell = any(
            ln.lstrip().startswith("|")
            and n in _extract_groundable_numbers(ln)
            and not _QUERY_NUM_ABSENCE_RE.search(_strip_md_for_match(ln))
            for p in matching_paras
            for ln in p.splitlines()
        )
        affirmative_claim = any(
            _AFFIRMATIVE_FEE_CLAIM_RE.search(_strip_md_for_match(s))
            and not _QUERY_NUM_ABSENCE_RE.search(_strip_md_for_match(s))
            for s in matching_sents
        )
        if not (has_explicit_denial and not in_table_cell and not affirmative_claim):
            remaining.add(n)
    return remaining

_STOPWORDS = frozenset(
    {
        "the", "and", "is", "are", "was", "were", "in", "on", "at", "of", "to", "for",
        "with", "by", "from", "this", "that", "as", "an", "be", "or", "it", "you", "your",
        "can", "will", "not", "no", "has", "have", "please", "source", "sources", "file",
        "section", "page", "url", "gndec", "ludhiana", "college", "guru", "nanak", "dev",
        "engineering", "information", "details", "available", "record", "records", "based",
        "according", "provided", "here", "following", "official", "department",
    }
)


def _clean_for_verification(text: str) -> str:
    """Normalize Indic digits, remove inline citations, and collapse narrow numeric spaces."""
    cleaned = (text or "").translate(INDIC_DIGIT_MAP)
    cleaned = re.sub(r"\[\d+[^\]]*\]", " ", cleaned)
    cleaned = re.sub(r"【\d+[^】]*】", " ", cleaned)
    # Rejoin thin/non-breaking spaces inside thousands-grouped numbers (e.g. 19 059 -> 19059) or before %
    cleaned = re.sub(r"(?<=\d)[\u202f\u00a0](?=\d{3}\b)", "", cleaned)
    cleaned = re.sub(r"(?<=\d)[\u202f\u00a0\s]+(?=%)", "", cleaned)
    return cleaned


def _normalize_number(tok: str) -> str:
    return tok.translate(INDIC_DIGIT_MAP).replace(",", "").strip().lower()


def _strip_academic_year_range_suffix(text: str) -> str:
    """Keep the 4-digit start year of consecutive academic-year spans (e.g. 2026-27 -> 2026)
    so the 2-digit suffix is not falsely flagged as an unsupported standalone number."""
    def _repl(match: re.Match[str]) -> str:
        start_year = int(match.group(1))
        end_suffix = int(match.group(2))
        if end_suffix == (start_year + 1) % 100:
            return match.group(1)
        return match.group(0)

    return _ACADEMIC_YEAR_RANGE_RE.sub(_repl, text)


def _extract_groundable_numbers(text: str) -> set[str]:
    cleaned = _clean_for_verification(text)
    cleaned = re.sub(r"(?m)^\s*\d+[.)]\s+", " ", cleaned)
    cleaned = _strip_academic_year_range_suffix(cleaned)
    nums: set[str] = set()
    for m in _NUM_TOKEN_RE.findall(cleaned):
        norm = _normalize_number(m)
        if not norm:
            continue
        if "%" in norm:
            nums.add(norm)
            continue
        try:
            val = float(norm)
        except ValueError:
            continue
        # Ignore small ordinal counters <= 25 unless explicitly cited as money/percent elsewhere;
        # enforce exact match on percentages, years, fees >= 100, and multi-digit codes >= 26
        if val >= 26:
            nums.add(norm.rstrip("0").rstrip(".") if "." in norm else norm)
    return nums


_PUNJABI_GRAMMAR_STOPWORDS = frozenset(
    {
        "hai", "han", "hain", "hunda", "hunde", "hundi", "vich", "vichon", "naal", "layi", "lai",
        "ki", "ke", "ka", "da", "de", "di", "nu", "te", "to", "ton", "par", "ate", "nahi", "nhi",
        "kya", "kitni", "kitna", "kinni", "kini", "kinne", "how", "much", "kiwen", "kiven", "kive",
        "koi", "ditti", "ditee", "gayi", "gayee", "har", "neeche", "sabhi", "sari", "rakam",
        "shreni", "vargi", "kitta", "jaanda", "uplabdh", "milda", "chahida", "chahidi", "baare",
        "jankari", "jaankari", "hon", "hove", "vichli", "rupees", "rupaye", "rupay", "punjabi",
        "json", "php", "pdf",
    }
)


_GENERIC_INDIC_CONCEPTS = frozenset({"लुधियाना", "ludhiane"})


def _lookup_indic_concepts(tok: str, lexicon: dict[str, tuple[str, ...]]) -> tuple[str, ...] | None:
    if tok in _GENERIC_INDIC_CONCEPTS:
        return None
    if tok in lexicon:
        return lexicon[tok]
    for base_w, exps in lexicon.items():
        if len(base_w) >= 3 and tok.startswith(base_w) and base_w not in _GENERIC_INDIC_CONCEPTS:
            return exps
    return None


def _compute_multilingual_grounding(answer: str, source_chunks_text: str) -> tuple[float, int, int]:
    """
    Compute cross-lingual concept + literal entity overlap without penalizing
    Gurmukhi prose grammar or multi-synonym BM25 expansion fan-out.
    """
    src_norm = normalize_query_for_retrieval(source_chunks_text)
    src_tokens = set(src_norm["bm25_tokens"])
    src_lower = source_chunks_text.lower()

    ans_clean = _clean_for_verification(answer).lower()
    total_units = 0
    matched_units = 0

    # 1. Check literal ASCII domain tokens (excluding Roman-Punjabi grammar & lexicon keys handled below)
    seen_ascii: set[str] = set()
    for tok in ASCII_WORD_RE.findall(ans_clean):
        if len(tok) < 3 or tok in _STOPWORDS or tok in _PUNJABI_GRAMMAR_STOPWORDS:
            continue
        if tok in ROMAN_PUNJABI_LEXICON or tok in seen_ascii:
            continue
        seen_ascii.add(tok)
        total_units += 1
        if (
            tok in src_tokens
            or tok in src_lower
            or (len(tok) >= 4 and any(st.startswith(tok[:4]) or tok.startswith(st[:4]) for st in src_tokens if len(st) >= 4))
        ):
            matched_units += 1

    # 2. Check recognized Punjabi concepts (Gurmukhi or Roman Punjabi) as 1 concept unit per domain word
    seen_concepts: set[str] = set()
    for raw_tok in ALL_TOKEN_RE.findall(ans_clean):
        if raw_tok in ROMAN_PUNJABI_LEXICON and raw_tok not in seen_concepts:
            seen_concepts.add(raw_tok)
            exps = ROMAN_PUNJABI_LEXICON[raw_tok]
            total_units += 1
            if any(exp in src_tokens or exp in src_lower for exp in exps):
                matched_units += 1
        elif GURMUKHI_RE.search(raw_tok) and raw_tok not in seen_concepts:
            exps = _lookup_indic_concepts(raw_tok, GURMUKHI_LEXICON)
            if exps is not None:
                seen_concepts.add(raw_tok)
                total_units += 1
                if any(exp in src_tokens or exp in src_lower for exp in exps):
                    matched_units += 1
        elif DEVANAGARI_RE.search(raw_tok) and raw_tok not in seen_concepts:
            exps = _lookup_indic_concepts(raw_tok, HINDI_LEXICON)
            if exps is not None:
                seen_concepts.add(raw_tok)
                total_units += 1
                if any(exp in src_tokens or exp in src_lower for exp in exps):
                    matched_units += 1

    if total_units == 0:
        # Purely unmapped prose with no verifiable domain concepts or ASCII entities
        return 0.0, 0, 0
    return matched_units / total_units, matched_units, total_units


def _extract_multilingual_tokens(text: str, *, source_has_gurmukhi: bool = True) -> set[str]:
    norm_info = normalize_query_for_retrieval(text)
    toks: set[str] = set()
    for t in norm_info["bm25_tokens"]:
        if len(t) < 3 or t in _STOPWORDS or t in _PUNJABI_GRAMMAR_STOPWORDS:
            continue
        if not source_has_gurmukhi and not t.isascii():
            continue
        toks.add(t)
    return toks


_VALID_REQUESTED_LANGS = frozenset({"auto", "en-IN", "pa-IN", "pa-Latn", "hi-IN"})


def _resolve_requested_lang(gen_meta: dict[str, Any]) -> str:
    raw = str(gen_meta.get("requested_language") or "auto").strip()
    return raw if raw in _VALID_REQUESTED_LANGS else "auto"


async def verify(input_: VerificationInput) -> VerificationOutput:
    """Verify generated answer strictly against retrieved chunk contents before display."""
    raw_answer = _THINK_TAG_RE.sub("", input_.generation_output.answer or "").strip()
    answer = strip_scrape_leaks(raw_answer)
    docs = input_.retrieval_output.combined_documents or []
    gen_meta = input_.generation_output.metadata or {}
    lang_profile = gen_meta.get("language_profile", "english")
    requested_lang = _resolve_requested_lang(gen_meta)

    if gen_meta.get("insufficient_information"):
        return VerificationOutput(
            status=VerificationStatus.GROUNDED,
            confidence=1.0,
            issues=[],
            metadata={"is_abstention": True, "verified_answer": answer},
        )

    if not answer:
        fallback = build_abstention_message(
            lang_profile,
            reason="Empty generated output",
            requested_lang=requested_lang,
        )
        return VerificationOutput(
            status=VerificationStatus.UNGROUNDED,
            confidence=0.0,
            issues=["Generated answer was empty"],
            metadata={"is_abstention": True, "verified_answer": fallback},
        )

    abstention_phrases = (
        "do not have information",
        "do not have confirmed information",
        "not enough confirmed information",
        "cannot answer",
        "uplabdh nahi",
        "ਜਾਣਕਾਰੀ ਉਪਲਬਧ ਨਹੀਂ",
        "ਪੁਸ਼ਟ ਜਾਣਕਾਰੀ ਉਪਲਬਧ ਨਹੀਂ",
        "पुष्ट जानकारी उपलब्ध नहीं",
        "जानकारी उपलब्ध नहीं है",
        "रिकॉर्ड में पुष्टि नहीं",
        "इस बारे में पुष्टि नहीं है",
    )
    if any(p in answer.lower() for p in abstention_phrases):
        return VerificationOutput(
            status=VerificationStatus.GROUNDED,
            confidence=1.0,
            issues=[],
            metadata={"is_abstention": True, "verified_answer": answer},
        )

    if not docs:
        fallback = build_abstention_message(
            lang_profile,
            reason="No retrieved supporting sources",
            requested_lang=requested_lang,
        )
        return VerificationOutput(
            status=VerificationStatus.UNGROUNDED,
            confidence=0.0,
            issues=["No retrieved sources available to ground answer"],
            metadata={"is_abstention": True, "verified_answer": fallback},
        )

    source_chunks_text = "\n".join(
        f"{d.get('content', '')} {d.get('source_file', '')} {d.get('section') or ''} "
        f"{d.get('page_ref') or ''} {d.get('doc_url') or ''} "
        f"{d.get('fee_conflict_note') or ((d.get('academic_metadata') or (d.get('metadata') or {}).get('academic_metadata') or {}).get('conflict_note') or '')}"
        for d in docs
    )
    src_lower = source_chunks_text.lower()

    issues: list[str] = []
    hallucinated = False

    # 1. Email verification
    src_emails = {e.lower() for e in _EMAIL_RE.findall(source_chunks_text)}
    ans_emails = {e.lower() for e in _EMAIL_RE.findall(answer)}
    bad_emails = ans_emails - src_emails
    if bad_emails:
        hallucinated = True
        issues.append(f"Unsupported email address(es): {sorted(bad_emails)}")

    # 2. URL verification (reject fabricated specific URLs not present in retrieved sources)
    src_urls = {u.rstrip(".,)").lower() for u in _URL_RE.findall(source_chunks_text)}
    ans_urls = {u.rstrip(".,)").lower() for u in _URL_RE.findall(answer)}
    bad_urls = {
        u for u in ans_urls
        if u not in src_urls
        and u not in {"https://gndec.ac.in", "http://gndec.ac.in"}
        and not any(u in s or s in u for s in src_urls)
    }
    if bad_urls:
        hallucinated = True
        issues.append(f"Unsupported URL(s): {sorted(bad_urls)}")

    # 3. Numerical / Percentage / Fee / Year grounding
    src_nums = _extract_groundable_numbers(source_chunks_text)
    ans_nums = _extract_groundable_numbers(answer)
    query_nums = _extract_groundable_numbers(input_.query or "")
    # Ignore citation bracket doc numbers or exact match inside contiguous text
    raw_unsupported = {n for n in (ans_nums - src_nums) if n not in src_lower}
    unsupported_nums = _filter_negated_query_numbers(raw_unsupported, query_nums, answer)
    if unsupported_nums:
        hallucinated = True
        issues.append(f"Unsupported numerical claim(s): {sorted(unsupported_nums)[:5]}")

    # 4. Strict HOD hallucination check: NEVER allow promoting a faculty member to HOD
    # unless the SAME retrieved doc contains HOD evidence AND matching name/department.
    if _HOD_CLAIM_RE.search(answer) or re.search(r"(?i)\bhod\b", answer):
        hod_docs = [
            (d.get("content", "") + " " + (d.get("section") or "")).lower()
            for d in docs
            if any(
                marker in (d.get("content", "") + " " + (d.get("section") or "")).lower()
                for marker in ("hod", "head of department", "head of the department")
            )
        ]
        if not hod_docs:
            hallucinated = True
            issues.append("Claimed HOD status without HOD evidence in retrieved sources")
        else:
            # Verify each HOD sentence is actually backed by a single HOD-bearing doc
            dept_aliases = (
                ("ece", "electronics"),
                ("cse", "computer science"),
                ("civil",),
                ("mechanical",),
                ("electrical",),
                ("information technology", "it"),
                ("computer applications", "bca", "mca"),
                ("mba", "bba", "business"),
            )
            title_skip = {
                "dr", "prof", "mr", "ms", "mrs", "sh", "smt", "head", "department", "hod",
                "is", "the", "of", "at", "and", "leads", "currently", "gndec", "ludhiana",
                "official", "contact", "email", "emails", "reachable",
            }
            for sent in re.split(r"(?<=[.!?])\s+|\n+", answer):
                if not (_HOD_CLAIM_RE.search(sent) or re.search(r"(?i)\bhod\b", sent)):
                    continue
                sent_low = sent.lower()
                sent_depts = [grp for grp in dept_aliases if any(re.search(rf"\b{re.escape(a)}\b", sent_low) for a in grp)]
                # Check candidate capitalized proper-name tokens in the HOD sentence
                proper_tokens = [
                    w.lower()
                    for w in re.findall(r"\b[A-Z][a-z]{2,}\b", sent)
                    if w.lower() not in title_skip
                ]
                matched_any_doc = False
                for hd in hod_docs:
                    dept_ok = all(any(re.search(rf"\b{re.escape(a)}\b", hd) for a in grp) for grp in sent_depts)
                    name_ok = (not proper_tokens) or any(tok in hd for tok in proper_tokens)
                    if dept_ok and name_ok:
                        matched_any_doc = True
                        break
                if not matched_any_doc:
                    hallucinated = True
                    issues.append("HOD claim/person/department is not supported by an HOD record")
                    break

    # 5. Unverified source claiming confirmed policy
    has_policy_source = any(
        bool(d.get("is_confirmed_policy", (d.get("metadata") or {}).get("is_confirmed_policy", False)))
        for d in docs
    )
    if _POLICY_CLAIM_RE.search(answer) and not has_policy_source:
        issues.append("Claimed confirmed policy without a policy-eligible source")

    # 5b. Normalize model-specific citation markers (`【1†id】`, `[1: file.json]`) -> `[1]`
    # BEFORE strict range validation so out-of-range lenticular citations are also rejected.
    answer = normalize_inline_citations(answer)
    citations = input_.generation_output.citations or []
    cit_issues = _check_inline_citations(answer, citations)
    if cit_issues:
        hallucinated = True
        issues.extend(cit_issues)

    # 5c. Fee conflict & B.Tech/M.Tech separation safety check
    fee_issues = _check_fee_conflict_safety(answer, docs)
    if fee_issues:
        hallucinated = True
        issues.extend(fee_issues)

    # 6. Multilingual concept + literal entity grounding overlap (English + Gurmukhi + Roman Punjabi)
    overlap_ratio, matched_units, total_units = _compute_multilingual_grounding(answer, source_chunks_text)

    num_score = 1.0 if not unsupported_nums else 0.0
    email_url_score = 1.0 if (not bad_emails and not bad_urls) else 0.0
    confidence = max(
        0.0,
        min(1.0, overlap_ratio * 0.45 + num_score * 0.30 + email_url_score * 0.25),
    )

    # Language-aware overlap threshold: catch off-topic generic matches (e.g. 1/4 = 0.25)
    # while allowing natural Punjabi/Hindi function words when topic concepts genuinely ground.
    lang_profile = gen_meta.get("language_profile", "english")
    is_indic_or_mixed = lang_profile in (
        "punjabi_gurmukhi",
        "roman_punjabi",
        "mixed_gurmukhi_english",
        "mixed_roman_punjabi_english",
        "hindi",
        "mixed_hindi_english",
    )
    overlap_threshold = 0.28 if is_indic_or_mixed else 0.26

    if hallucinated or overlap_ratio < overlap_threshold:
        status = VerificationStatus.HALLUCINATED if hallucinated else VerificationStatus.UNGROUNDED
        if overlap_ratio < overlap_threshold:
            issues.append(f"Low multilingual token overlap with sources ({overlap_ratio:.2f})")
        safe_fallback = build_abstention_message(
            lang_profile,
            reason="Generated response failed factual verification against retrieved GNDEC sources",
            requested_lang=requested_lang,
        )
        return VerificationOutput(
            status=status,
            confidence=confidence,
            issues=issues,
            metadata={
                "overlap_ratio": round(overlap_ratio, 3),
                "matched_units": matched_units,
                "total_units": total_units,
                "is_abstention": False,
                "fallback_applied": True,
                "verified_answer": safe_fallback,
            },
        )

    if issues or confidence < input_.threshold * 0.85:
        status = VerificationStatus.PARTIALLY_GROUNDED
    else:
        status = VerificationStatus.GROUNDED

    return VerificationOutput(
        status=status,
        confidence=confidence,
        issues=issues,
        metadata={
            "overlap_ratio": round(overlap_ratio, 3),
            "is_abstention": False,
            "fallback_applied": False,
            "verified_answer": answer,
        },
    )
