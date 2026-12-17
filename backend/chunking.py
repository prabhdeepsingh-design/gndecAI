"""
backend/chunking.py — Source Trust, Policy, Date/Recency, Academic Metadata & Chunking
=======================================================================================
Reads approved cleaned records from `data/cleaned/` only (never raw `data/` or
`data/quarantine/`), separates source reliability from official policy status,
distinguishes current vs. future_scheduled vs. archived vs. undated documents,
extracts structured academic metadata (program, department, semester, scheme,
subject codes), splits long documents (~1,000 chars, ~150-char overlap), keeps
short FAQs intact, and validates chunks for emptiness, duplicates, and PII.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
from datetime import date, datetime
from typing import Any, Iterable, Optional, Sequence
from urllib.parse import unquote

from .config import get_settings

CLEANED_FILES = (
    "college_knowledge.json",
    "faculty_directory.json",
    "syllabi_clean.json",
)

SOURCE_TO_CLASSIFICATION = {
    "admission_process.json": "official_admission_rule",
    "fee_structures.json": "official_fee_document",
    "courses_offered.json": "official_curriculum_list",
    "datesheets.json": "official_datesheet",
    "verified_facts.json": "curated_official_fact",
    "external_facts.json": "curated_official_fact",
    "notices.json": "official_notice",
    "syllabi.json": "official_syllabus",
    "faculty.json": "official_faculty_profile",
    "tnp_data.json": "official_placement_info",
    "documents/Placement_Brochure_2026.pdf": "official_placement_info",
    "gndec_facts.json": "official_portal_crawl",
    "gndec_data.json": "official_portal_crawl",
    "learned_facts.json": "dynamic_web",
}

CLASSIFICATION_TO_COARSE_TIER = {
    "official_admission_rule": "curated_official",
    "official_fee_document": "curated_official",
    "official_curriculum_list": "curated_official",
    "official_datesheet": "curated_official",
    "curated_official_fact": "curated_official",
    "official_notice": "official_document",
    "official_syllabus": "official_document",
    "official_faculty_profile": "official_faculty",
    "official_placement_info": "official_document",
    "official_portal_crawl": "official_document",
    "dynamic_web": "dynamic_web",
    "third_party": "third_party",
}

RELIABILITY_BY_CLASSIFICATION = {
    "official_admission_rule": "verified_official",
    "official_fee_document": "verified_official",
    "official_curriculum_list": "verified_official",
    "official_datesheet": "verified_official",
    "curated_official_fact": "verified_official",
    "official_notice": "verified_official",
    "official_syllabus": "verified_official",
    "official_faculty_profile": "verified_official",
    "official_placement_info": "verified_official",
    "official_portal_crawl": "official_portal_crawl",
    "dynamic_web": "dynamic_unverified",
    "third_party": "third_party_unverified",
}

TRUST_WEIGHTS_BY_CLASSIFICATION = {
    "official_admission_rule": 1.00,
    "official_fee_document": 1.00,
    "official_curriculum_list": 1.00,
    "official_datesheet": 0.96,
    "curated_official_fact": 0.98,
    "official_notice": 0.92,
    "official_syllabus": 0.92,
    "official_faculty_profile": 0.95,
    "official_placement_info": 0.88,
    "official_portal_crawl": 0.82,
    "dynamic_web": 0.50,
    "third_party": 0.25,
}

# Coarse trust lookup preserved for backwards compatibility
TRUST_WEIGHTS = {
    "curated_official": 1.00,
    "official_faculty": 0.95,
    "official_document": 0.88,
    "dynamic_web": 0.50,
    "third_party": 0.25,
}

# Only active non-archived, non-future records in policy/rule classes count as confirmed college policy
# (official syllabi and program lists remain verified_official academic records without policy status,
# and undated notices are never promoted as confirmed current policy)
POLICY_ELIGIBLE_CLASSIFICATIONS = {
    "official_admission_rule",
    "official_fee_document",
    "official_datesheet",
    "curated_official_fact",
    "official_notice",
}

_NON_POLICY_CURATED_SECTIONS = frozenset(
    {
        "history",
        "alumni",
        "rankings",
        "sports",
        "events",
        "college events",
        "campus events & festivals",
        "library",
        "facilities",
        "hostel facilities",
        "hostels & campus amenities",
        "campus",
        "co-curricular",
        "contact",
        "contact information",
        "administration",
        "administration & leadership",
        "faculty directory - subjects taught",
        "faculty development programs",
        "student services & amenities",
        "governance",
        "affiliation",
        "autonomy",
        "research",
        "academic system",
        "accreditation",
        "academic calendar",
        "programs",
        "general rules",
    }
)

_DISPUTED_LEGACY_FEE_RE = re.compile(
    r"(?:84[,.]?829|49[,.]?729|47[,.]?329|67[,.]?929|87[,.]?229|30[,.]?429)"
)
_LEGACY_FEE_YEAR_RE = re.compile(r"\b2024[-–]25\b")


def detect_fee_conflict_metadata(
    *,
    source_file: str = "",
    origin_ref: str = "",
    question: str = "",
    answer: str = "",
    section: str = "",
) -> Optional[dict[str, Any]]:
    """
    Detect known conflicting legacy (2024-25 node/572) curated fee stubs so
    they are never silently promoted as confirmed policy or blended with official portal tables.
    """
    sf = (source_file or "").strip().lower()
    orig = (origin_ref or "").strip().lower()
    blob = f"{question or ''}\n{answer or ''}"
    is_curated_fee_stub = sf in {"verified_facts.json", "gndec_facts.json"} or "node/572" in orig
    if not is_curated_fee_stub:
        return None

    has_disputed_nums = bool(_DISPUTED_LEGACY_FEE_RE.search(blob))
    has_legacy_hostel_2024 = bool(
        _LEGACY_FEE_YEAR_RE.search(blob)
        and re.search(r"\b19[,.]?300\b|\b16[,.]?900\b|\bhostel\b", blob, re.IGNORECASE)
    )
    if not (has_disputed_nums or has_legacy_hostel_2024):
        return None

    if "tfw" in blob.lower() and ("84,829" in blob or "84829" in blob):
        scope = "legacy_2024_25_btech_tfw_conflict"
    elif "pms" in blob.lower() and ("49,729" in blob or "49729" in blob):
        scope = "legacy_2024_25_btech_pms_conflict"
    else:
        scope = "legacy_2024_25_hostel_fee_notice"

    return {
        "fee_conflict": True,
        "fee_conflict_scope": scope,
        "conflict_year": "2024-25",
        "conflict_origin": "gndec.ac.in/?q=node/572",
        "conflict_note": (
            "Legacy 2024-25 summary (unverified column alignment relative to official "
            "admission.gndec.ac.in/Fee_Structure.php tables; do not blend with M.Tech or "
            "current B.Tech Day Scholar/Hosteller fee schedules)."
        ),
    }


def _is_curated_policy_eligible(
    *,
    source_file: str,
    category: str,
    section: str,
    question: str,
    answer: str,
    origin_ref: str,
) -> bool:
    """
    Allow `is_confirmed_policy=True` on curated facts ONLY for actual active
    admission/examination/attendance/hostel-conduct/statutory rules — never for
    informational college overview, history, alumni, sports, facilities, admin/contact
    directories, events, student services, or disputed legacy fee stubs.
    """
    sf = (source_file or "").strip().lower()
    if sf == "external_facts.json":
        return False
    if "placement" in (category or "").lower():
        return False
    if (section or "").strip().lower() in _NON_POLICY_CURATED_SECTIONS:
        return False
    if detect_fee_conflict_metadata(
        source_file=sf,
        origin_ref=origin_ref,
        question=question,
        answer=answer,
        section=section,
    ):
        return False
    q_low = (question or "").strip().lower()
    if any(marker in q_low for marker in ("helpline", "how to contact", "who is the controller", "address and contact")):
        return False
    return True

ARCHIVE_SECTION_RE = re.compile(
    r"(?i)(?:^\s*archives?\b|\barchives?\s*\||\bhistorical\s+circular\s+archive\b|\bold\s+scheme\b)"
)
FUTURE_EXPLICIT_INTENT_RE = re.compile(
    r"(?i)\b(?:effective|w\.e\.f\.?|scheduled|upcoming|from\s+(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+20\d{2}|effective\s+(?:session|year|20\d{2}))\b"
)
_MONTH_MAP = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

THIRD_PARTY_DOMAIN_HINTS = (
    "kollegeapply.com",
    "bridge-u.com",
    "shiksha.com",
    "collegedunia.com",
    "careers360.com",
    "quora.com",
    "github.com",
    "wikipedia.org",
)

HEADING_LINE_RE = re.compile(
    r"^(?:#{1,6}\s+|"
    r"(?:unit|module|semester|section|part|chapter)\s*[-–:#]?\s*[ivx\d]+|"
    r"(?:subject|course)\s*(?:code|title|name)\s*:|"
    r"\d+\.\s+[A-Z])",
    re.IGNORECASE,
)
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?।])\s+")
ISO_DATE_RE = re.compile(r"^(20\d{2})-(\d{2})-(\d{2})$")
YEAR_PREFIX_RE = re.compile(r"^(20\d{2})")
HISTORICAL_QUERY_RE = re.compile(
    r"(?i)\b(200\d|201[0-9]|old\s+scheme|previous\s+scheme|archive[d]?|earlier\s+batch|"
    r"batch\s+20(?:0\d|1[0-9])|historical|past\s+syllabus|old\s+notice|purana|purani)\b"
)
FUTURE_QUERY_RE = re.compile(
    r"(?i)\b(202[7-9]|203\d|upcoming|next\s+year|future|scheduled|agla|agle)\b"
)

# Academic metadata extractors
PROGRAM_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("B.Tech", re.compile(r"(?i)\bb\.?\s*tech\b")),
    ("M.Tech", re.compile(r"(?i)\bm\.?\s*tech\b")),
    ("BCA", re.compile(r"(?i)\bb\.?\s*c\.?\s*a\b")),
    ("MCA", re.compile(r"(?i)\bm\.?\s*c\.?\s*a\b")),
    ("BBA", re.compile(r"(?i)\bb\.?\s*b\.?\s*a\b")),
    ("MBA", re.compile(r"(?i)\bm\.?\s*b\.?\s*a\b")),
    ("B.Com", re.compile(r"(?i)\bb\.?\s*com\b")),
    ("B.Arch", re.compile(r"(?i)\bb\.?\s*arch\b")),
    ("B.VoC", re.compile(r"(?i)\bb\.?\s*vo?c\b")),
    ("Ph.D", re.compile(r"(?i)\bph\.?\s*d\b")),
    ("PG Diploma", re.compile(r"(?i)\bpg[\s-]*diploma|post\s*graduate\s*diploma\b")),
)

DEPT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("CSE", re.compile(r"(?i)(?:computer\s+science(?:\s*(?:&|and)\s*eng(?:g|ineering))?|\bcse\b)")),
    ("IT", re.compile(r"(?i)(?:information\s+technology|\bcs\s*(?:&|and)\s*it\b|\bmcsit\b|\besit\b|(?:b\.?\s*tech|m\.?\s*tech)\s+it\b|\bit\s+(?:dept|department|branch|sem|semester|syllabus|scheme)|\b(?-i:IT)\b)")),
    ("ECE", re.compile(r"(?i)(?:electronics(?:\s*(?:&|and)\s*communication)?|\bece\b|\bmec-\d|\beec-\d)")),
    ("EE", re.compile(r"(?i)(?:electrical\s+eng(?:g|ineering)|\bpower\s+eng(?:g|ineering)|\bee\b)")),
    ("ME", re.compile(r"(?i)(?:mechanical\s+eng(?:g|ineering)|\bme\b(?=\s+(?:dept|department|sem|scheme|syllabus)))")),
    ("CE", re.compile(r"(?i)(?:civil\s+eng(?:g|ineering)|structural\s+eng|geotechnical\s+eng|\bce\b(?=\s+(?:dept|department|sem|scheme|syllabus)))")),
    ("PE", re.compile(r"(?i)(?:production\s+eng(?:g|ineering))")),
    ("ARCH", re.compile(r"(?i)(?:school\s+of\s+architecture|\bb\.?\s*arch\b|\bm\.?\s*arch\b|architecture\s+(?:dept|department|branch|program|scheme|syllabus))")),
    ("APPSC", re.compile(r"(?i)(?:applied\s+science[s]?)")),
    ("COMP_APP", re.compile(r"(?i)(?:computer\s+applications)")),
    ("MBA_DEPT", re.compile(r"(?i)(?:business\s+administration)")),
)

ORDINAL_SEM_WORDS = {
    "first": 1,
    "1st": 1,
    "i": 1,
    "second": 2,
    "2nd": 2,
    "ii": 2,
    "third": 3,
    "3rd": 3,
    "iii": 3,
    "fourth": 4,
    "4th": 4,
    "iv": 4,
    "fifth": 5,
    "5th": 5,
    "v": 5,
    "sixth": 6,
    "6th": 6,
    "vi": 6,
    "seventh": 7,
    "7th": 7,
    "vii": 7,
    "eighth": 8,
    "8th": 8,
    "viii": 8,
}
SEM_RANGE_RE = re.compile(r"(?i)\b([1-8])(?:st|nd|rd|th)?\s*(?:to|and|&|-|–)\s*([1-8])(?:st|nd|rd|th)?\s*sem(?:ester)?s?\b")
SEM_BEFORE_RE = re.compile(
    r"(?i)\b(first|1st|second|2nd|third|3rd|fourth|4th|fifth|5th|sixth|6th|seventh|7th|eighth|8th)\s*"
    r"(?:&|and)?\s*(first|1st|second|2nd|third|3rd|fourth|4th|fifth|5th|sixth|6th|seventh|7th|eighth|8th)?\s*sem(?:ester)?\b"
)
SEM_AFTER_RE = re.compile(r"(?i)\bsem(?:ester)?\s*[-–:#]?\s*([1-8]|viii|vii|vi|iv|iii|ii|i|v)\b")
SCHEME_YEAR_RE = re.compile(r"(?i)(?:scheme|batch|onwards|syllab(?:us|i))\s*[-–:(]*\s*(20(?:0[4-9]|1\d|2[0-7]))\b|\b(20(?:0[4-9]|1\d|2[0-7]))\s*(?:scheme|batch)\b")
SUBJECT_CODE_RE = re.compile(r"\b(?:[A-Z]{2,5}[-–]\d{3,4}|BT[A-Z]{2}\d{3,4}|CS-\d{3,5}|EC-\d{3,5}|IT-\d{3,5}|ME-\d{3,5}|EE-\d{3,5}|CE-\d{3,5})\b")

# Guard against accidental student PII entering chunks
FALSE_POSITIVE_NUM_RE = re.compile(
    r"(?i)(?:https?://\S+|doi\.org/\S+|10\.\d{4,9}/\S+|"
    r"(?:ph\.?|tel\.?|telefax|fax|phone|mob\.?|mobile|helpline|contact|0161)[:.\s-]*[\d()/+][\d()\-/.,\s]{4,35}|"
    r"\bisbn[-\s:]*[\d-]{10,17}\b|\bpin[-\s:]*\d{6}\b)"
)
STUDENT_ROLL_RE = re.compile(r"\b(1[0-9]|2[0-6])\d{5}\b")
URN_CRN_RE = re.compile(r"(?i)\b(?:u\.?r\.?n\.?|c\.?r\.?n\.?|uni\.?\s*roll\s*no\.?)\s*[:#\-]?\s*\d{6,10}\b")


def query_requests_historical(query: str) -> bool:
    """Return True when the user query explicitly asks about archived/older schemes, years, or notices."""
    return bool(HISTORICAL_QUERY_RE.search(query or ""))


def query_requests_future(query: str) -> bool:
    """Return True when the user query explicitly asks about upcoming/future dates or years."""
    return bool(FUTURE_QUERY_RE.search(query or ""))


def _parse_explicit_date_info(
    last_updated: str | None,
    *,
    reference_date: date,
) -> tuple[Optional[int], bool, bool]:
    """Return `(year_int, is_future, is_exact_iso)` strictly relative to `reference_date`."""
    if not last_updated:
        return None, False, False
    raw = str(last_updated).strip()
    m_iso = ISO_DATE_RE.match(raw)
    if m_iso:
        try:
            parsed = datetime.strptime(raw, "%Y-%m-%d").date()
            return parsed.year, parsed > reference_date, True
        except ValueError:
            pass
    m_yr = YEAR_PREFIX_RE.match(raw)
    if m_yr:
        yr = int(m_yr.group(1))
        return yr, yr > reference_date.year, False
    return None, False, False


def _extract_provenance_date(
    record: dict[str, Any],
    *,
    raw_year: Optional[int],
    reference_date: date,
) -> Optional[tuple[int, bool]]:
    """
    Resolve explicit date provenance from URL filenames or unambiguous body dates
    when `last_updated` contains only a bare year (e.g. '2027' from batch spans
    like '2023-2027' or OCR artifacts alongside real dated filenames).
    Returns `(resolved_year, resolved_is_future)` or `None`.
    """
    url_blob = unquote(str(record.get("doc_url") or record.get("page_ref") or ""))
    candidates: list[date] = []
    year_only_candidates: list[int] = []

    if url_blob:
        for m in re.finditer(r"\b(20\d{2})-(\d{2})-(\d{2})\b", url_blob):
            try:
                candidates.append(date(int(m.group(1)), int(m.group(2)), int(m.group(3))))
            except ValueError:
                pass
        for m in re.finditer(
            r"(?i)(?:^|[^0-9])([0-3]?\d)[-_\s.]+(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)[-_\s.,]+(20\d{2})\b",
            url_blob,
        ):
            mon = _MONTH_MAP.get(m.group(2).lower())
            if mon:
                try:
                    candidates.append(date(int(m.group(3)), mon, int(m.group(1))))
                except ValueError:
                    pass
        for m in re.finditer(r"(?:^|[^0-9])([0-3]?\d)[-/]([0-1]?\d)[-/](20\d{2})(?:[^0-9]|$)", url_blob):
            try:
                candidates.append(date(int(m.group(3)), int(m.group(2)), int(m.group(1))))
            except ValueError:
                pass
        for m in re.finditer(r"(?:^|[^0-9])([0-3]?\d)\.(0?[1-9]|1[0-2])\.(\d{2})(?:[^0-9]|$)", url_blob):
            yy = int(m.group(3))
            full_yr = 2000 + yy if yy <= 30 else 1900 + yy
            try:
                candidates.append(date(full_yr, int(m.group(2)), int(m.group(1))))
            except ValueError:
                pass
        for m in re.finditer(
            r"(?i)\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*(?:\s*[-–/]\s*[a-z]+)?[\s._(),-]*(20\d{2})\b",
            url_blob,
        ):
            year_only_candidates.append(int(m.group(1)))

    if candidates:
        latest = max(candidates)
        return latest.year, latest > reference_date
    if year_only_candidates:
        latest_yr = max(year_only_candidates)
        return latest_yr, latest_yr > reference_date.year

    # Fall back to explicit calendar dates inside body text if bare year came from batch spans
    if raw_year is not None and raw_year > reference_date.year:
        text_blob = f"{record.get('question') or ''}\n{record.get('answer') or ''}"
        text_dates: list[date] = []
        for m in re.finditer(
            r"(?i)\b([0-3]?\d)\s+(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?),?\s+(20\d{2})\b",
            text_blob,
        ):
            mon = _MONTH_MAP.get(m.group(2).lower())
            if mon:
                try:
                    text_dates.append(date(int(m.group(3)), mon, int(m.group(1))))
                except ValueError:
                    pass
        for m in re.finditer(
            r"(?i)\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+([0-3]?\d),?\s+(20\d{2})\b",
            text_blob,
        ):
            mon = _MONTH_MAP.get(m.group(1).lower())
            if mon:
                try:
                    text_dates.append(date(int(m.group(3)), mon, int(m.group(2))))
                except ValueError:
                    pass
        if text_dates:
            latest_td = max(text_dates)
            return latest_td.year, latest_td > reference_date

    return None


def extract_academic_metadata(
    *,
    title_or_section: str = "",
    text: str = "",
    url: str = "",
) -> dict[str, Any]:
    """
    Extract structured academic metadata (`programs`, `departments`, `semesters`,
    `scheme_years`, `subject_codes`) without using any ML model.
    """
    meta_blob = f"{title_or_section} {url}".strip()
    full_blob = f"{meta_blob}\n{text[:1800]}".strip()

    programs: list[str] = []
    for prog, pat in PROGRAM_PATTERNS:
        if pat.search(full_blob):
            programs.append(prog)

    # Prefer section/title/url for department tagging so syllabus prerequisites don't cross-tag branches
    dept_scope = meta_blob or full_blob
    departments: list[str] = []
    for dept, pat in DEPT_PATTERNS:
        if pat.search(dept_scope):
            departments.append(dept)
    if not departments and text:
        for dept, pat in DEPT_PATTERNS:
            if pat.search(text[:900]):
                departments.append(dept)

    sem_set: set[int] = set()
    sem_scope = f"{title_or_section}\n{text[:900]}"
    for m in SEM_RANGE_RE.finditer(sem_scope):
        start_s, end_s = int(m.group(1)), int(m.group(2))
        if 1 <= start_s <= end_s <= 8:
            sem_set.update(range(start_s, end_s + 1))
    for m in SEM_BEFORE_RE.finditer(sem_scope):
        w1 = (m.group(1) or "").lower()
        w2 = (m.group(2) or "").lower()
        if w1 in ORDINAL_SEM_WORDS:
            sem_set.add(ORDINAL_SEM_WORDS[w1])
        if w2 in ORDINAL_SEM_WORDS:
            sem_set.add(ORDINAL_SEM_WORDS[w2])
    for m in SEM_AFTER_RE.finditer(sem_scope):
        tok = m.group(1).lower()
        if tok.isdigit() and 1 <= int(tok) <= 8:
            sem_set.add(int(tok))
        elif tok in ORDINAL_SEM_WORDS:
            sem_set.add(ORDINAL_SEM_WORDS[tok])

    scheme_years: set[int] = set()
    for m in SCHEME_YEAR_RE.finditer(full_blob):
        yr_str = m.group(1) or m.group(2)
        if yr_str:
            scheme_years.add(int(yr_str))

    subject_codes = sorted(set(SUBJECT_CODE_RE.findall(full_blob)))[:12]

    return {
        "programs": sorted(set(programs)),
        "departments": sorted(set(departments)),
        "semesters": sorted(sem_set),
        "scheme_years": sorted(scheme_years),
        "subject_codes": subject_codes,
    }


def classify_source_trust_and_recency(
    record: dict[str, Any],
    *,
    reference_date: Optional[date] = None,
) -> dict[str, Any]:
    """
    Classify source reliability, fine-grained source classification, policy authority,
    and recency (`current` | `future_scheduled` | `archived` | `undated`).

    Crucial distinctions:
    - Official faculty profiles & placement brochures have HIGH reliability
      (`verified_official`), yet `is_confirmed_policy = False`.
    - Future-dated documents (> reference_date) are classified `future_scheduled`
      rather than `current`, and `is_confirmed_policy = False`.
    - Archived/old notices & pre-2018 schemes are preserved for historical queries,
      yet marked `is_archived = True` and `is_confirmed_policy = False`.
    - Dynamic web & third-party entries NEVER receive `is_confirmed_policy = True`.
    """
    ref_date = reference_date or date.today()
    source_file = str(record.get("source_file") or "").strip()
    origin_ref = str(record.get("origin_source_ref") or record.get("doc_url") or source_file).lower()
    category = str(record.get("category") or "").strip().lower()
    section_raw = str(record.get("section") or "").strip()
    section = section_raw.lower()
    question_raw = str(record.get("question") or "").strip()
    answer_raw = str(record.get("answer") or "").strip()
    meta = record.get("metadata") or {}
    last_updated = record.get("last_updated")
    year, is_future, is_exact_iso = _parse_explicit_date_info(last_updated, reference_date=ref_date)

    # Resolve misdated bare future years (e.g., '2027' from batch ranges or OCR filenames) via provenance
    has_effective_date = last_updated is not None and str(last_updated).strip() != ""
    if is_future and not is_exact_iso:
        prov = _extract_provenance_date(record, raw_year=year, reference_date=ref_date)
        if prov is not None:
            year, is_future = prov
            has_effective_date = year is not None
        elif year is not None:
            # Bare future year appearing only in batch/academic spans (e.g. 2023-2027) without explicit future scheduling
            text_blob = f"{question_raw}\n{answer_raw}"
            in_batch_span = bool(re.search(rf"\b20\d{{2}}\s*[-–/]\s*{year}\b", text_blob))
            has_future_intent = bool(FUTURE_EXPLICIT_INTENT_RE.search(text_blob))
            if in_batch_span and not has_future_intent:
                year = None
                is_future = False
                has_effective_date = False

    # Override future check if doc explicitly claims a future session/brochure date beyond ref_date
    if any(bad in origin_ref for bad in THIRD_PARTY_DOMAIN_HINTS):
        classification = "third_party"
    elif source_file in SOURCE_TO_CLASSIFICATION:
        classification = SOURCE_TO_CLASSIFICATION[source_file]
    elif "gndec.ac.in" in origin_ref or "tnpgndec.com" in origin_ref:
        classification = "official_portal_crawl"
    else:
        classification = "third_party"

    # Fine-tune Faculty Directory curated entries so faculty records stay faculty info, never policies
    if classification == "curated_official_fact" and "faculty directory" in section:
        classification = "official_faculty_profile"

    # Fine-tune official_portal_crawl notice URLs when explicitly a notice/circular
    if classification == "official_portal_crawl" and (
        "notice" in category or "notice" in section or "circular" in section
    ):
        classification = "official_notice"

    source_trust_level = CLASSIFICATION_TO_COARSE_TIER[classification]
    source_reliability = RELIABILITY_BY_CLASSIFICATION[classification]
    trust_weight = TRUST_WEIGHTS_BY_CLASSIFICATION[classification]

    fee_conflict = detect_fee_conflict_metadata(
        source_file=source_file,
        origin_ref=origin_ref,
        question=question_raw,
        answer=answer_raw,
        section=section_raw,
    )
    if fee_conflict is not None:
        trust_weight = min(trust_weight, 0.65)

    # Archive classification takes strict precedence over future/current heuristics
    explicit_archive_section = bool(ARCHIVE_SECTION_RE.search(f"{section_raw}\n{question_raw}"))
    is_archived = explicit_archive_section
    if source_file == "syllabi.json":
        scheme_hint = meta.get("scheme_year_hint") or year
        is_archived = is_archived or bool(meta.get("is_archived_scheme")) or (
            isinstance(scheme_hint, int) and scheme_hint < 2018
        )
    elif classification in {"official_notice", "official_datesheet", "official_portal_crawl"}:
        # Notices/datesheets/crawls older than 3 years relative to reference_date are historical/old
        if year is not None and year <= (ref_date.year - 3):
            is_archived = True
    elif classification in {"official_admission_rule", "official_fee_document", "official_curriculum_list", "curated_official_fact", "official_faculty_profile", "official_placement_info"}:
        if year is not None and year <= (ref_date.year - 5):
            is_archived = True
    else:
        if year is not None and year <= (ref_date.year - 3):
            is_archived = True

    if is_archived:
        is_future = False
        recency_status = "archived"
    elif is_future:
        recency_status = "future_scheduled"
    elif has_effective_date and year is not None:
        recency_status = "current"
    else:
        recency_status = "undated"

    # Separate policy authority cleanly from source reliability:
    # - Syllabus & curriculum lists are not regulatory policies
    # - Undated official notices are never automatically confirmed as current policies
    # - Ordinary informational facts, directories, facilities & disputed fee stubs in curated files are NOT confirmed policy
    is_confirmed_policy = (
        classification in POLICY_ELIGIBLE_CLASSIFICATIONS
        and not is_archived
        and not is_future
    )
    if classification == "official_notice" and recency_status != "current":
        is_confirmed_policy = False
    if classification == "curated_official_fact" and not _is_curated_policy_eligible(
        source_file=source_file,
        category=category,
        section=section_raw,
        question=question_raw,
        answer=answer_raw,
        origin_ref=origin_ref,
    ):
        is_confirmed_policy = False
    if fee_conflict is not None:
        is_confirmed_policy = False

    return {
        "source_trust_level": source_trust_level,
        "source_classification": classification,
        "source_reliability": source_reliability,
        "trust_weight": trust_weight,
        "is_confirmed_policy": is_confirmed_policy,
        "is_archived": is_archived,
        "is_future": is_future,
        "recency_status": recency_status,
    }


def _split_into_atomic_units(segment: str, max_len: int) -> list[str]:
    seg = segment.strip()
    if len(seg) <= max_len:
        return [seg] if seg else []

    sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(seg) if s.strip()]
    if len(sentences) <= 1:
        sentences = [ln.strip() for ln in seg.splitlines() if ln.strip()]

    units: list[str] = []
    buf = ""
    for sent in sentences:
        if len(sent) > max_len:
            if buf:
                units.append(buf)
                buf = ""
            words = sent.split()
            wbuf = ""
            for w in words:
                candidate = f"{wbuf} {w}".strip() if wbuf else w
                if len(candidate) <= max_len:
                    wbuf = candidate
                else:
                    if wbuf:
                        units.append(wbuf)
                    wbuf = w
            if wbuf:
                units.append(wbuf)
            continue

        joiner = " " if buf else ""
        if len(buf) + len(joiner) + len(sent) <= max_len:
            buf = f"{buf}{joiner}{sent}"
        else:
            if buf:
                units.append(buf)
            buf = sent
    if buf:
        units.append(buf)
    return units


def _tail_for_overlap(text: str, overlap: int) -> str:
    if overlap <= 0 or not text:
        return ""
    if len(text) <= overlap:
        return text

    sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(text) if s.strip()]
    if len(sentences) > 1:
        chosen: list[str] = []
        total = 0
        for sent in reversed(sentences):
            next_len = total + (1 if chosen else 0) + len(sent)
            if chosen and next_len > int(overlap * 1.35):
                break
            chosen.append(sent)
            total = next_len
            if total >= overlap:
                break
        if chosen and total <= max(overlap * 2, overlap + 80):
            return " ".join(reversed(chosen))

    slice_start = max(0, len(text) - overlap)
    if slice_start > 0 and not text[slice_start - 1].isspace():
        next_space = text.find(" ", slice_start)
        if next_space != -1 and next_space < len(text) - 20:
            slice_start = next_space + 1
    return text[slice_start:].strip()


def split_text_with_overlap(
    text: str,
    *,
    target_size: int = 1000,
    overlap: int = 150,
) -> list[str]:
    if target_size <= 100:
        raise ValueError(f"target_size must be > 100, got {target_size}")
    if overlap < 0 or overlap >= target_size // 2:
        raise ValueError(f"overlap must satisfy 0 <= overlap < target_size // 2, got {overlap}")

    normalized = re.sub(r"\r\n?", "\n", (text or "")).strip()
    if not normalized:
        return []
    if len(normalized) <= target_size:
        return [normalized]

    raw_paras = [p.strip() for p in re.split(r"\n{2,}", normalized) if p.strip()]
    blocks: list[str] = []
    idx = 0
    while idx < len(raw_paras):
        cur = raw_paras[idx]
        if idx + 1 < len(raw_paras) and len(cur) <= 140 and (HEADING_LINE_RE.match(cur) or cur.endswith(":")):
            combined = f"{cur}\n{raw_paras[idx + 1]}"
            if len(combined) <= target_size:
                blocks.append(combined)
                idx += 2
                continue
        blocks.append(cur)
        idx += 1

    atomic_blocks: list[str] = []
    max_body = max(200, target_size)
    for blk in blocks:
        atomic_blocks.extend(_split_into_atomic_units(blk, max_body))

    chunks: list[str] = []
    current_parts: list[str] = []
    current_len = 0

    for unit in atomic_blocks:
        sep_len = 2 if current_parts else 0
        if current_len + sep_len + len(unit) <= target_size:
            current_parts.append(unit)
            current_len += sep_len + len(unit)
        else:
            if current_parts:
                chunk_text = "\n\n".join(current_parts).strip()
                chunks.append(chunk_text)
                tail = _tail_for_overlap(chunk_text, overlap)
            else:
                tail = ""

            if tail and tail != unit and len(tail) + 2 + len(unit) <= int(target_size * 1.15):
                current_parts = [tail, unit]
                current_len = len(tail) + 2 + len(unit)
            else:
                current_parts = [unit]
                current_len = len(unit)

    if current_parts:
        last_chunk = "\n\n".join(current_parts).strip()
        if last_chunk and (not chunks or last_chunk != chunks[-1]):
            if chunks and len(last_chunk) < max(120, overlap) and len(chunks[-1]) + 2 + len(last_chunk) <= int(target_size * 1.25):
                chunks[-1] = f"{chunks[-1]}\n\n{last_chunk}".strip()
            else:
                chunks.append(last_chunk)

    return chunks


def _build_context_prefix(record: dict[str, Any], part_idx: int, total_parts: int) -> str:
    section = str(record.get("section") or record.get("category") or "").strip()
    question = str(record.get("question") or "").strip()
    label = section if section and len(section) <= 120 else question[:120]
    page_ref = str(record.get("page_ref") or "").strip()
    ref_note = f" | {page_ref}" if page_ref and page_ref != section and len(page_ref) <= 40 else ""
    return f"[{record.get('category', 'GNDEC')} | {label}{ref_note} | Part {part_idx + 1}/{total_parts}]"


def chunk_record(
    record: dict[str, Any],
    *,
    target_size: int = 1000,
    overlap: int = 150,
    reference_date: Optional[date] = None,
) -> list[dict[str, Any]]:
    parent_doc_id = str(record["id"]).strip()
    original_record_id = str(record.get("original_record_id") or parent_doc_id).strip()
    question = str(record.get("question") or "").strip()
    answer = str(record.get("answer") or "").strip()
    source_file = str(record.get("source_file") or "").strip()
    category = str(record.get("category") or "").strip()
    section = record.get("section")
    page_ref = record.get("page_ref")
    doc_url = record.get("doc_url")
    last_updated = record.get("last_updated")

    if not answer and not question:
        raise ValueError(f"Record {parent_doc_id} has empty question and answer.")

    trust_info = classify_source_trust_and_recency(record, reference_date=reference_date)
    fee_conflict = detect_fee_conflict_metadata(
        source_file=source_file,
        origin_ref=str(record.get("origin_source_ref") or doc_url or source_file),
        question=question,
        answer=answer,
        section=str(section or ""),
    )
    doc_acad = extract_academic_metadata(
        title_or_section=f"{question} {section or ''}",
        text=answer,
        url=str(doc_url or page_ref or ""),
    )

    if source_file == "faculty.json":
        full_short_text = answer
    elif question and answer.lower().startswith(question.lower()):
        full_short_text = answer
    elif question:
        full_short_text = f"{question}\n\n{answer}"
    else:
        full_short_text = answer

    single_chunk_limit = max(target_size, int(target_size * 1.15))
    if len(full_short_text) <= single_chunk_limit:
        raw_bodies = [full_short_text]
        use_prefix = False
    else:
        body_target = max(400, target_size - 140)
        body_to_split = answer if len(answer) > 150 else full_short_text
        raw_bodies = split_text_with_overlap(body_to_split, target_size=body_target, overlap=overlap)
        use_prefix = True

    total = len(raw_bodies)
    chunk_rows: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()

    for idx, body in enumerate(raw_bodies):
        if use_prefix:
            header = _build_context_prefix(record, idx, total)
            if idx == 0 and question and not body.lower().startswith(question[:50].lower()) and source_file != "syllabi.json":
                full_text = f"{header}\n{question}\n\n{body}".strip()
            else:
                full_text = f"{header}\n{body}".strip()
        else:
            full_text = body.strip()

        c_hash = hashlib.sha256(full_text.encode("utf-8", errors="ignore")).hexdigest()
        if c_hash in seen_hashes:
            continue
        seen_hashes.add(c_hash)

        # Merge chunk-specific semester/subject cues with parent program/department context
        chunk_acad = extract_academic_metadata(
            title_or_section=f"{section or ''} {question if not use_prefix else ''}",
            text=body,
            url=str(doc_url or ""),
        )
        merged_acad = {
            "programs": sorted(set(doc_acad["programs"]) | set(chunk_acad["programs"])),
            "departments": sorted(set(doc_acad["departments"]) | set(chunk_acad["departments"])),
            "semesters": sorted(set(chunk_acad["semesters"]) or set(doc_acad["semesters"])),
            "scheme_years": sorted(set(doc_acad["scheme_years"]) | set(chunk_acad["scheme_years"])),
            "subject_codes": sorted(set(chunk_acad["subject_codes"]) or set(doc_acad["subject_codes"]))[:12],
        }
        if question:
            merged_acad["record_title"] = question[:220]
        if fee_conflict is not None:
            merged_acad["fee_conflict"] = True
            merged_acad["fee_conflict_scope"] = fee_conflict["fee_conflict_scope"]
            merged_acad["conflict_note"] = fee_conflict["conflict_note"]

        chunk_id = f"{parent_doc_id}_c{idx:04d}"
        chunk_rows.append(
            {
                "chunk_id": chunk_id,
                "parent_doc_id": parent_doc_id,
                "original_record_id": original_record_id,
                "chunk_index": idx,
                "total_chunks": total,
                "text": full_text,
                "body_text": body.strip(),
                "char_count": len(full_text),
                "content_hash": c_hash,
                "source_file": source_file,
                "category": category,
                "section": section,
                "page_ref": page_ref,
                "doc_url": doc_url,
                "last_updated": last_updated,
                "source_trust_level": trust_info["source_trust_level"],
                "source_classification": trust_info["source_classification"],
                "source_reliability": trust_info["source_reliability"],
                "trust_weight": trust_info["trust_weight"],
                "is_confirmed_policy": trust_info["is_confirmed_policy"],
                "is_archived": trust_info["is_archived"],
                "is_future": trust_info["is_future"],
                "recency_status": trust_info["recency_status"],
                "academic_metadata": merged_acad,
            }
        )

    actual_total = len(chunk_rows)
    for new_i, row in enumerate(chunk_rows):
        row["chunk_index"] = new_i
        row["total_chunks"] = actual_total
        row["chunk_id"] = f"{parent_doc_id}_c{new_i:04d}"

    return chunk_rows


def load_cleaned_documents(
    cleaned_dir: pathlib.Path | None = None,
    *,
    files: Sequence[str] = CLEANED_FILES,
) -> list[dict[str, Any]]:
    base = cleaned_dir or (get_settings().data_dir / "cleaned")
    docs: list[dict[str, Any]] = []
    for fname in files:
        if fname not in CLEANED_FILES:
            raise ValueError(f"Refusing non-approved dataset file: {fname!r}")
        path = base / fname
        if not path.exists():
            raise FileNotFoundError(f"Cleaned dataset file not found: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise ValueError(f"Expected JSON list in {path}")
        docs.extend(payload)
    return docs


def chunk_records(
    records: Iterable[dict[str, Any]],
    *,
    target_size: int = 1000,
    overlap: int = 150,
    reference_date: Optional[date] = None,
) -> list[dict[str, Any]]:
    all_chunks: list[dict[str, Any]] = []
    for rec in records:
        all_chunks.extend(chunk_record(rec, target_size=target_size, overlap=overlap, reference_date=reference_date))
    return all_chunks


def validate_chunks(chunks: Sequence[dict[str, Any]]) -> dict[str, Any]:
    errors: list[str] = []
    seen_ids: set[str] = set()
    seen_doc_hashes: set[tuple[str, str]] = set()
    required_keys = (
        "chunk_id",
        "parent_doc_id",
        "original_record_id",
        "source_file",
        "category",
        "source_trust_level",
        "source_classification",
        "source_reliability",
        "recency_status",
        "content_hash",
        "text",
    )

    pii_flags = 0
    for idx, ch in enumerate(chunks):
        for key in required_keys:
            val = ch.get(key)
            if val is None or (isinstance(val, str) and not val.strip()):
                errors.append(f"Chunk[{idx}] missing or empty field {key!r}")

        cid = str(ch.get("chunk_id", ""))
        if cid in seen_ids:
            errors.append(f"Duplicate chunk_id: {cid}")
        seen_ids.add(cid)

        dh = (str(ch.get("parent_doc_id", "")), str(ch.get("content_hash", "")))
        if dh in seen_doc_hashes:
            errors.append(f"Duplicate content hash within document: {cid}")
        seen_doc_hashes.add(dh)

        txt = str(ch.get("text", ""))
        if not txt.strip():
            errors.append(f"Empty chunk text at {cid}")

        cleaned_num = FALSE_POSITIVE_NUM_RE.sub(" ", txt)
        rolls = STUDENT_ROLL_RE.findall(cleaned_num)
        urns = URN_CRN_RE.findall(cleaned_num)
        if ch.get("source_file") != "syllabi.json" and (len(rolls) >= 2 or len(urns) >= 2):
            pii_flags += 1
            errors.append(f"Potential student PII detected in chunk {cid} ({ch.get('source_file')})")

    return {
        "ok": len(errors) == 0,
        "chunk_count": len(chunks),
        "pii_flags": pii_flags,
        "errors": errors,
    }
