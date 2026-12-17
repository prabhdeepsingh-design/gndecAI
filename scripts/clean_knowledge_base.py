"""
Phase 4A: GNDEC Knowledge Dataset Cleaner and Student-PII Quarantine Builder.

Reads original files under `data/` strictly in read-only mode (never modifies,
overwrites, or deletes originals), detects and quarantines student personal data
(names/roll lists, group/lab allocations, marks, seating plans, admit/merit/
detention lists, third-party unverified aggregators, off-domain web cache,
and noisy/duplicate boilerplate), and writes normalized RAG-ready datasets into
`data/cleaned/` plus an anonymized manifest in `data/quarantine/`.

Does NOT call any LLM, Gemini embedding API, or build FAISS indexes.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
from collections import Counter
from typing import Any
import fitz  # PyMuPDF (text extraction only for Placement_Brochure_2026.pdf)

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CLEANED_DIR = DATA_DIR / "cleaned"
QUARANTINE_DIR = DATA_DIR / "quarantine"

KNOWLEDGE_JSON_FILES = [
    "admission_process.json",
    "courses_offered.json",
    "fee_structures.json",
    "datesheets.json",
    "verified_facts.json",
    "external_facts.json",
    "notices.json",
    "tnp_data.json",
    "faculty.json",
    "syllabi.json",
    "gndec_facts.json",
    "gndec_data.json",
    "learned_facts.json",
]
KNOWLEDGE_PDF_FILES = [
    "documents/Placement_Brochure_2026.pdf",
]

EXCLUDED_ARTIFACT_PATTERNS = {
    "100000_rag_questions.txt": "synthetic_eval_questions",
    "500000_rag_questions.txt": "synthetic_eval_questions",
    "generated_100k_questions.txt": "synthetic_eval_questions",
    "train_pairs.jsonl": "training_pairs",
    "val_pairs.jsonl": "validation_pairs",
    "gold_set.jsonl": "eval_benchmark",
    "gold_set_500.jsonl": "eval_benchmark",
    "sample_30_eval.jsonl": "eval_benchmark",
    "eval_results_post_fixes.txt": "eval_report_log",
    "rag_evaluation_results.txt": "eval_report_log",
    "deep_rag_fact_accuracy_report.json": "eval_report_log",
    "deep_research_output.json": "research_draft_artifact",
    "firecrawl_verification.json": "verification_log",
    "live_site_fact_report.json": "verification_log",
    "rebuild_log.txt": "build_log",
}

FALSE_POSITIVE_NUM_CONTEXT_RE = re.compile(
    r"(?i)"
    r"(?:https?://\S+|doi\.org/\S+|10\.\d{4,9}/\S+|"
    r"(?:ph\.?|tel\.?|telefax|fax|phone|mob\.?|mobile|helpline|contact|0161)[:.\s-]*"
    r"[\d()/+][\d()\-/.,\s]{4,35}|"
    r"\bpin[-\s:]*\d{6}\b|"
    r"\bisbn[-\s:]*[\d-]{10,17}\b|"
    r"\binstructions\s*=\s*\d+|\bmax(?:imum)?\s+instructions\s*=\s*\d+|"
    r"ludhiana[-\s,]*1410\d{2})"
)

STUDENT_ROLL_RE = re.compile(r"\b(1[0-9]|2[0-6])\d{5}\b")
URN_CRN_WITH_NUM_RE = re.compile(
    r"(?i)\b(?:u\.?r\.?n\.?|c\.?r\.?n\.?|uni\.?\s*roll\s*no\.?|roll\s*no\.?)\s*[:#\-]?\s*\d{6,10}\b"
)
ROSTER_TABLE_HEADER_RE = re.compile(
    r"(?i)(?:"
    r"s\.?\s*no\.?\s+[^\n]{0,40}(?:roll\s*no|urn|crn)[^\n]{0,40}name|"
    r"(?:roll\s*no|urn|crn)[^\n]{0,40}(?:student\s*name|name\s+of\s+student|father.?s?\s*name)|"
    r"sr\.?\s*no\.?\s+urn\s+crn|"
    r"branch\s+roll\s*no"
    r")"
)
ROSTER_URL_OR_TITLE_RE = re.compile(
    r"(?i)(?:"
    r"list[\s_%-]+of[\s_%-]*(?:m\.?\s*tech|b\.?\s*tech|bca|mca|students|selected|admitted|award|prize|hostel|scholarship)|"
    r"students?[\s_%-]+(?:list|allot|sponsored|distinction|selected|admitted|shortlist)|"
    r"seating[\s_%-]*plan|"
    r"detention[\s_%-]*list|detained[\s_%-]*(?:list|students)|"
    r"(?:project|internal|sessional|mst)[\s_%-]*marks|marks[\s_%-]*(?:minor|major|list|sheet)|"
    r"(?:reappear|backlog)[\s_%-]*(?:notice|list|students)|"
    r"attendance[\s_%-]*(?:shortage[\s_%-]*list|list)|"
    r"(?:track|hostel|branch|section|group|lab|room|seat)[\s_%-]*allot(?:ment)?|"
    r"(?:section|sections)[\s_%-]+(?:and[\s_%-]+)?groups|"
    r"elective[\s_%-]*(?:sections?|subject[\s_%-]*group|student[\s_%-]*list)|"
    r"merit[\s_%-]*list|waitlist|counsel[l]?ing[\s_%-]*list|shortlisted|"
    r"(?:major|minor)[\s_%-]*project[\s_%-]*(?:groups?|synopsis)|"
    r"student_achievement_fulldata|recuitment[\s_%-]*result|recruitment[\s_%-]*result|"
    r"\bd2(?:cse|it|me|ce|ee|ece)\b|\bd3(?:cse|it)\b|"
    r"(?:2nd|3rd|4th)[\s_%-]*year[\s_%-]*list|"
    r"lab[\s_%-]*group(?:wise)?|smt[\s_%-]*lab[\s_%-]*groupwise|cloud[\s_%-]*computing[\s_%-]*\(202|"
    r"faculty_m\.tech_thesis|mentor[\s_%-]*mentee|mentee|"
    r"td24u\.pdf|workshop_report_atal|dcs2_qeee|nitte[\s_%-]*hackathon|jee[\s_%-]*main[\s_%-]*2017|"
    r"scraps\.pdf|statutory[\s_%-]*committees\.pdf|sde26\.pdf|"
    r"allotment[\s_%-]+of[\s_%-]+hostel"
    r")"
)
SYLLABUS_MSE_DETAINEE_RE = re.compile(r"(?i)syllabus\s+(?:of|for)\s+mse\s*[-–]?\s*[i12]")

EMAIL_RE = re.compile(r"([\w.+-]+)@([\w-]+\.[\w.-]+)")
MOBILE_RE = re.compile(r"(?<!\d)(?:\+91[-\s]?)?[6-9]\d{9}(?!\d)")

ALLOWED_OFFICIAL_DOMAINS = (
    "gndec.ac.in",
    "aicte-india.org",
    "ugc.ac.in",
    "ptu.ac.in",
    "ikgptu.ac.in",
    "tnpgndec.com",
)
THIRD_PARTY_BLOCKED_DOMAINS = (
    "kollegeapply.com",
    "bridge-u.com",
    "github.com",
    "quora.com",
    "barchart.com",
    "lse.co.uk",
    "timesofindia.indiatimes.com",
    "thewire.in",
    "facebook.com",
    "instagram.com",
    "linkedin.com",
    "youtube.com",
    "wikipedia.org",
    "shiksha.com",
    "collegedunia.com",
    "careers360.com",
)

DRUPAL_NAV_PREFIX_RE = re.compile(
    r"^.*?\bSkip to [Mm]ain [Cc]ontent\b(?:\s*(?:About Us|Home|Principal Desk|Administration|"
    r"Vision|Mission|Goals|History|Institutional Distinctiveness|Balance Sheets|Manadatory Disclosure|"
    r"Green Audit Report|Annual Report|Code of Professional Ethics|Academic(?:s)?|Admissions?|"
    r"Placements?|Contact Us|Notice Board|Departments?|Facilities?|Examinations?|Tenders|Gallery|"
    r"Grievance|Feedback|Downloads|Login|\||/|-))*\s*",
    re.DOTALL,
)
WHITESPACE_RE = re.compile(r"\s+")
EXPLICIT_ISO_DATE_RE = re.compile(r"\b(20\d{2})[-/](0[1-9]|1[0-2])[-/](0[1-9]|[12]\d|3[01])\b")
EXPLICIT_DMY_DATE_RE = re.compile(r"\b(0?[1-9]|[12]\d|3[01])[./-](0?[1-9]|1[0-2])[./-](20[12]\d)\b")
YEAR_HINT_RE = re.compile(r"\b(20(?:0[4-9]|1\d|2[0-7]))\b")


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def short_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:12]


def is_gndec_official_url(url: str) -> bool:
    u = (url or "").strip().lower()
    if not u:
        return False
    if any(bad in u for bad in THIRD_PARTY_BLOCKED_DOMAINS):
        return False
    if "gndec.ac.in" in u or "tnpgndec.com" in u or u == "tnp_scraper":
        return True
    if not u.startswith("http"):
        return True
    return any(dom in u for dom in ALLOWED_OFFICIAL_DOMAINS)


def strip_false_positive_nums(text: str) -> str:
    return FALSE_POSITIVE_NUM_CONTEXT_RE.sub(" ", text or "")


def analyze_pii_signals(
    title: str,
    url: str,
    body: str,
    trusted_curated_contact: bool = False,
    is_syllabus_pdf: bool = False,
) -> dict[str, Any]:
    combined_meta = f"{title} {url}".strip()
    cleaned_for_rolls = strip_false_positive_nums(body)

    rolls = STUDENT_ROLL_RE.findall(cleaned_for_rolls)
    urns = URN_CRN_WITH_NUM_RE.findall(cleaned_for_rolls)
    table_header = False if is_syllabus_pdf else bool(ROSTER_TABLE_HEADER_RE.search(body))

    is_mse_syllabus = bool(SYLLABUS_MSE_DETAINEE_RE.search(title))
    roster_title_hit = False if is_mse_syllabus else bool(ROSTER_URL_OR_TITLE_RE.search(combined_meta))

    emails = EMAIL_RE.findall(body)
    non_gndec_emails = [
        dom.lower() for _, dom in emails
        if "gndec.ac.in" not in dom.lower() and "icenet.net" not in dom.lower() and "aicte-india.org" not in dom.lower()
    ]
    mobiles = MOBILE_RE.findall(body)

    student_ctx = bool(
        re.search(r"(?i)\b(student|section|group|allot|detain|marks|reappear|s/o|d/o|semester|batch)\b", body[:1500])
    )
    roll_threshold = 5 if is_syllabus_pdf else 2

    reason = None
    if roster_title_hit:
        reason = "student_roster_or_directory_title"
    elif table_header:
        reason = "student_roster_table_header"
    elif len(rolls) >= roll_threshold:
        reason = "multiple_student_roll_numbers"
    elif not is_syllabus_pdf and (len(urns) >= 2 or (len(urns) >= 1 and student_ctx)):
        reason = "student_urn_crn_identifier"
    elif not is_syllabus_pdf and len(rolls) == 1 and student_ctx and not trusted_curated_contact:
        reason = "student_roll_with_student_context"
    elif not trusted_curated_contact and len(non_gndec_emails) >= 2:
        reason = "personal_email_density"
    elif not trusted_curated_contact and len(mobiles) >= 3:
        reason = "personal_mobile_density"

    return {
        "quarantine": reason is not None,
        "reason": reason,
        "roll_matches": len(rolls),
        "urn_matches": len(urns),
        "non_gndec_emails": len(non_gndec_emails),
        "mobile_matches": len(mobiles),
        "roster_title_hit": roster_title_hit,
    }


def extract_explicit_date(title: str, url: str, body: str) -> str | None:
    """Return an explicitly printed date or brochure/scheme year; return None if unavailable."""
    head = f"{title} {url} {body[:600]}"
    m_iso = EXPLICIT_ISO_DATE_RE.search(head)
    if m_iso:
        return f"{m_iso.group(1)}-{m_iso.group(2)}-{m_iso.group(3)}"
    m_dmy = EXPLICIT_DMY_DATE_RE.search(head)
    if m_dmy:
        d, mo, y = int(m_dmy.group(1)), int(m_dmy.group(2)), int(m_dmy.group(3))
        return f"{y:04d}-{mo:02d}-{d:02d}"
    yrs = [int(y) for y in YEAR_HINT_RE.findall(f"{title} {url}")]
    if yrs:
        return str(max(yrs))
    return None


def infer_category(source_file: str, existing_cat: str | None, section: str | None, question: str, answer: str) -> str:
    """Map every clean record into one canonical Phase 4A category."""
    cat = (existing_cat or "").strip()
    sec = (section or "").strip()
    blob = f"{source_file} {cat} {sec} {question} {answer[:300]}".lower()

    if "faculty" in source_file:
        return "Faculty Information"
    if "syllab" in source_file:
        return "Syllabi and Study Schemes"
    if "fee" in source_file or any(k in blob for k in ("fee structure", "tuition fee", "semester fee", "hostel charges", "refund", "payment gateway")):
        return "Fees"
    if "datesheet" in source_file or "academic calendar" in blob or "datesheet" in blob:
        return "Academic Calendar and Datesheets"
    if "admission" in source_file or "eligibility" in blob or "quota" in blob or "jee main" in blob or "spot counselling" in blob:
        return "Admissions"
    if "courses_offered" in source_file or "programs offered" in blob or "branches offered" in blob:
        return "Courses and Branches"
    if "tnp" in source_file or "placement_brochure" in source_file or "placement" in blob or "recruiter" in blob or "internship" in blob:
        return "Placements"
    if "hostel" in blob or "mess" in blob or "warden" in blob:
        return "Hostel"
    if "attendance" in blob or "condone" in blob:
        return "Attendance"
    if "examination" in blob or "re-evaluation" in blob or "credit" in blob or "grading" in blob or "sgpa" in blob or "cgpa" in blob or "controller of exam" in blob:
        return "Examination Rules"
    if any(k in blob for k in ("library", "sports", "ncc", "nss", "dispen", "bus pass", "transport", "computer center", "cafeteria", "bank", "lab", "wifi", "e-library")):
        return "Facilities"
    if any(k in blob for k in ("event", "apex", "anandutsav", "conference", "workshop", "fdp", "seminar", "hackathon", "convocation", "sports meet", "symposium")):
        return "College Events"
    if any(k in blob for k in ("contact", "helpline", "email", "address", "principal", "dean", "hod", "directory", "whatsapp")):
        return "Contact Information"
    if "notices.json" in source_file or "notice" in blob or "circular" in blob:
        return "Notices and Circulars"
    if any(k in blob for k in ("department of ", "cse.gndec", "it.gndec", "ce.gndec", "me.gndec", "ee.gndec", "ece.gndec", "mba.gndec", "mca.gndec", "architecture.gndec", "appsc.gndec")):
        return "Departments"
    cat_map = {
        "campus facilities & life": "Facilities",
        "placements & training": "Placements",
        "examinations & regulations": "Examination Rules",
        "admissions & eligibility": "Admissions",
        "academic programs & syllabi": "Courses and Branches",
        "institutional overview": "Institutional Overview",
    }
    if cat.lower() in cat_map:
        return cat_map[cat.lower()]
    if cat:
        return cat
    return "Institutional Overview"


def clean_text(text: str, strip_nav: bool = False) -> str:
    t = (text or "").replace("\x00", " ").strip()
    if strip_nav and "skip to main content" in t[:400].lower():
        idx = t.lower().find("skip to main content")
        tail = t[idx + len("skip to main content"):].lstrip()
        # Strip repeated single-line Drupal top nav menus when present cleanly
        t = DRUPAL_NAV_PREFIX_RE.sub("", t).strip() or tail
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def is_low_quality_text(text: str) -> str | None:
    s = text.strip()
    if not s:
        return "empty_content"
    if "scanned with camscanner" in s.lower() or "scanned by camscanner" in s.lower():
        if len(s) < 250:
            return "scanner_watermarks_only"
    words = re.findall(r"[A-Za-z\u0A00-\u0A7F]{2,}", s)
    if len(s) < 60 or len(words) < 8:
        return "too_short_or_fragment"
    alpha_chars = sum(c.isalpha() or ("\u0a00" <= c <= "\u0a7f") for c in s)
    digit_chars = sum(c.isdigit() for c in s)
    # Tables (fee structures, helpline numbers) have high digit ratio alongside clear prose words
    if (alpha_chars + digit_chars) / max(1, len(s)) < 0.40 or alpha_chars < 20:
        return "low_alphabetic_ratio_ocr_noise"
    return None


def main() -> None:
    CLEANED_DIR.mkdir(parents=True, exist_ok=True)
    QUARANTINE_DIR.mkdir(parents=True, exist_ok=True)

    quarantine_manifest: list[dict[str, Any]] = []
    file_stats: dict[str, dict[str, Any]] = {}

    def record_quarantine(
        source_file: str,
        idx_or_page: int | str,
        reason_code: str,
        ref_label: str,
        signals: dict[str, Any] | None = None,
    ) -> None:
        safe_label = re.sub(r"(?<!\d)\d{7,14}(?!\d)", "[MASKED_NUM]", ref_label)
        safe_label = EMAIL_RE.sub(r"[MASKED_EMAIL@\2]", safe_label)
        safe_label = MOBILE_RE.sub("[MASKED_PHONE]", safe_label)
        quarantine_manifest.append(
            {
                "source_file": source_file,
                "record_index_or_page": idx_or_page,
                "ref_hash": short_hash(f"{source_file}:{idx_or_page}:{ref_label}"),
                "reason_code": reason_code,
                "sanitized_label": safe_label[:120],
                "signals": signals or {},
            }
        )

    def init_stat(name: str, path: pathlib.Path, count: int) -> dict[str, Any]:
        st = {
            "source_file": name,
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
            "original_records": count,
            "kept_records": 0,
            "quarantined_pii_or_roster": 0,
            "excluded_third_party_or_off_domain": 0,
            "excluded_duplicates": 0,
            "excluded_noise_empty_or_overlap": 0,
        }
        file_stats[name] = st
        return st

    # 1. Clean faculty.json -> data/cleaned/faculty_directory.json
    fac_path = DATA_DIR / "faculty.json"
    fac_raw = json.loads(fac_path.read_text(encoding="utf-8"))
    fac_stat = init_stat("faculty.json", fac_path, len(fac_raw))
    fac_clean: list[dict[str, Any]] = []
    seen_fac_pairs: set[tuple[str, str]] = set()

    for idx, rec in enumerate(fac_raw):
        dept = clean_text(str(rec.get("department", "")))
        name = clean_text(str(rec.get("name", "")))
        desig = clean_text(str(rec.get("designation", "")))
        email = clean_text(str(rec.get("email", "")))
        qual = clean_text(str(rec.get("qualification", "")))
        exp = clean_text(str(rec.get("experience", "")))
        research = clean_text(str(rec.get("research_interest", "")))

        if not name or not dept:
            fac_stat["excluded_noise_empty_or_overlap"] += 1
            record_quarantine("faculty.json", idx, "missing_required_fields", f"{dept}:{name}")
            continue

        pair = (dept.lower(), name.lower())
        if pair in seen_fac_pairs:
            fac_stat["excluded_duplicates"] += 1
            record_quarantine("faculty.json", idx, "intra_department_duplicate", f"{dept} :: {desig}")
            continue
        seen_fac_pairs.add(pair)

        lines = [f"{name} — {desig or 'Faculty Member'}, Department of {dept} at GNDEC Ludhiana."]
        if email:
            lines.append(f"Official Email: {email}")
        if qual:
            lines.append(f"Qualification: {qual}")
        if exp:
            lines.append(f"Experience: {exp}")
        if research:
            lines.append(f"Research Interest: {research}")
        if rec.get("profile_url"):
            lines.append(f"Profile URL: {rec['profile_url']}")

        fac_clean.append(
            {
                "id": f"fac_{short_hash(dept + ':' + name)}",
                "question": f"Who is {name} in the {dept} department at GNDEC?",
                "answer": "\n".join(lines),
                "source_file": "faculty.json",
                "doc_url": rec.get("profile_url") or None,
                "category": "Faculty Information",
                "section": dept,
                "page_ref": None,
                "last_updated": None,
                "metadata": {
                    "name": name,
                    "department": dept,
                    "designation": desig or None,
                    "official_email": email or None,
                    "vidwan_url": rec.get("vidwan_url") or None,
                },
            }
        )
        fac_stat["kept_records"] += 1

    # 2. Clean syllabi.json -> data/cleaned/syllabi_clean.json
    syl_path = DATA_DIR / "syllabi.json"
    syl_raw = json.loads(syl_path.read_text(encoding="utf-8"))
    syl_stat = init_stat("syllabi.json", syl_path, len(syl_raw))
    syl_clean: list[dict[str, Any]] = []
    syl_doc_urls: set[str] = set()
    seen_syl_hashes: set[str] = set()

    for idx, rec in enumerate(syl_raw):
        raw_title = str(rec.get("title", "")).strip()
        first_line_title = clean_text(raw_title.splitlines()[0] if raw_title else "")
        title = first_line_title
        url = clean_text(str(rec.get("url", "")))
        source_page = clean_text(str(rec.get("source", "")))
        content = clean_text(str(rec.get("content", "")))

        if url:
            syl_doc_urls.add(url.lower())

        sig = analyze_pii_signals(
            first_line_title,
            url,
            content,
            trusted_curated_contact=False,
            is_syllabus_pdf=True,
        )
        if sig["quarantine"]:
            syl_stat["quarantined_pii_or_roster"] += 1
            record_quarantine("syllabi.json", idx, sig["reason"], first_line_title or url, sig)
            continue

        quality_err = is_low_quality_text(content)
        if quality_err or len(content) < 180:
            syl_stat["excluded_noise_empty_or_overlap"] += 1
            record_quarantine("syllabi.json", idx, quality_err or "header_only_no_syllabus_body", title or url)
            continue

        content_hash = short_hash(WHITESPACE_RE.sub(" ", content.lower()))
        if content_hash in seen_syl_hashes:
            syl_stat["excluded_duplicates"] += 1
            record_quarantine("syllabi.json", idx, "duplicate_syllabus_content", title or url)
            continue
        seen_syl_hashes.add(content_hash)

        explicit_date = extract_explicit_date(title, url, content)
        scheme_year = int(explicit_date[:4]) if explicit_date and explicit_date[:4].isdigit() else None
        is_archived = bool(scheme_year is not None and scheme_year < 2018)

        syl_clean.append(
            {
                "id": f"syl_{short_hash(url or title)}",
                "question": f"What is the syllabus and study scheme for {title}?",
                "answer": content,
                "source_file": "syllabi.json",
                "doc_url": url or None,
                "category": "Syllabi and Study Schemes",
                "section": title,
                "page_ref": url or source_page or None,
                "last_updated": explicit_date,
                "metadata": {
                    "department_page": source_page or None,
                    "scheme_year_hint": scheme_year,
                    "is_archived_scheme": is_archived,
                    "char_length": len(content),
                },
            }
        )
        syl_stat["kept_records"] += 1

    # 3. Clean Knowledge Q&A + Notices + T&P + Brochure PDF -> data/cleaned/college_knowledge.json
    college_clean: list[dict[str, Any]] = []
    seen_qa_pairs: set[tuple[str, str]] = set()
    seen_answer_hashes: set[str] = set()

    def try_add_knowledge_record(
        *,
        origin_file: str,
        rec_idx: int | str,
        question: str,
        answer: str,
        source_ref: str,
        doc_url: str | None,
        section: str | None,
        page_ref: str | None,
        category_hint: str | None,
        stat: dict[str, Any],
        trusted_curated: bool = False,
        strip_nav: bool = False,
        allow_same_answer: bool = False,
    ) -> None:
        q = clean_text(question)
        a = clean_text(answer, strip_nav=strip_nav)

        url_to_check = doc_url or source_ref or ""
        official_ok = is_gndec_official_url(url_to_check) or (
            origin_file == "notices.json" and is_gndec_official_url(source_ref)
        )
        if not official_ok:
            stat["excluded_third_party_or_off_domain"] += 1
            record_quarantine(origin_file, rec_idx, "third_party_or_off_domain_source", f"{url_to_check} | {q[:60]}")
            return

        sig = analyze_pii_signals(f"{q} {section or ''}", url_to_check, a, trusted_curated_contact=trusted_curated)
        if sig["quarantine"]:
            stat["quarantined_pii_or_roster"] += 1
            record_quarantine(origin_file, rec_idx, sig["reason"], q or url_to_check, sig)
            return

        q_err = is_low_quality_text(a)
        if not q or q_err:
            stat["excluded_noise_empty_or_overlap"] += 1
            record_quarantine(origin_file, rec_idx, q_err or "empty_question", q or url_to_check)
            return

        nq = WHITESPACE_RE.sub(" ", q.lower())
        na = WHITESPACE_RE.sub(" ", a.lower())
        ans_hash = short_hash(na)
        if (nq, na) in seen_qa_pairs or (not allow_same_answer and ans_hash in seen_answer_hashes):
            stat["excluded_duplicates"] += 1
            record_quarantine(origin_file, rec_idx, "duplicate_record", q[:90])
            return

        seen_qa_pairs.add((nq, na))
        seen_answer_hashes.add(ans_hash)

        category = infer_category(origin_file, category_hint, section, q, a)
        explicit_date = extract_explicit_date(f"{q} {section or ''}", url_to_check, a)

        college_clean.append(
            {
                "id": f"doc_{short_hash(origin_file + ':' + str(rec_idx) + ':' + nq)}",
                "question": q,
                "answer": a,
                "source_file": origin_file,
                "origin_source_ref": source_ref or None,
                "doc_url": doc_url or None,
                "category": category,
                "section": section or None,
                "page_ref": page_ref,
                "last_updated": explicit_date,
            }
        )
        stat["kept_records"] += 1

    # 3a. Curated high-trust files first
    curated_order = [
        ("admission_process.json", True),
        ("courses_offered.json", True),
        ("fee_structures.json", True),
        ("datesheets.json", True),
        ("verified_facts.json", True),
        ("external_facts.json", True),
        ("notices.json", False),
    ]
    for fname, is_trusted in curated_order:
        fpath = DATA_DIR / fname
        arr = json.loads(fpath.read_text(encoding="utf-8"))
        st = init_stat(fname, fpath, len(arr))
        for idx, rec in enumerate(arr):
            try_add_knowledge_record(
                origin_file=fname,
                rec_idx=idx,
                question=str(rec.get("question", "")),
                answer=str(rec.get("answer", "")),
                source_ref=str(rec.get("source_file", fname)),
                doc_url=rec.get("doc_url"),
                section=rec.get("section"),
                page_ref=rec.get("doc_url") or rec.get("section"),
                category_hint=rec.get("category"),
                stat=st,
                trusted_curated=is_trusted,
                strip_nav=True,
            )

    # 3b. Placement_Brochure_2026.pdf (20 pages)
    pdf_rel = "documents/Placement_Brochure_2026.pdf"
    pdf_path = DATA_DIR / pdf_rel
    with fitz.open(pdf_path) as pdf_doc:
        st_pdf = init_stat(pdf_rel, pdf_path, len(pdf_doc))
        for pno, page in enumerate(pdf_doc, 1):
            page_txt = clean_text(page.get_text("text"))
            try_add_knowledge_record(
                origin_file=pdf_rel,
                rec_idx=f"p.{pno}",
                question=f"What training and placement information is given on Page {pno} of GNDEC Placement Brochure 2026?",
                answer=page_txt,
                source_ref=pdf_rel,
                doc_url=None,
                section="Training & Placement — Placement Brochure 2026",
                page_ref=f"page {pno}",
                category_hint="Placements",
                stat=st_pdf,
                trusted_curated=True,
                strip_nav=False,
            )

    # 3c. tnp_data.json
    tnp_path = DATA_DIR / "tnp_data.json"
    tnp_raw = json.loads(tnp_path.read_text(encoding="utf-8"))
    st_tnp = init_stat("tnp_data.json", tnp_path, len(tnp_raw))
    tnp_q_counter: Counter[str] = Counter()
    for idx, rec in enumerate(tnp_raw):
        base_q = clean_text(str(rec.get("question", "")))
        ans = clean_text(str(rec.get("answer", "")))
        ans_hash = short_hash(WHITESPACE_RE.sub(" ", ans.lower()))
        if ans_hash in seen_answer_hashes:
            st_tnp["excluded_duplicates"] += 1
            record_quarantine("tnp_data.json", idx, "duplicate_record", base_q)
            continue
        tnp_q_counter[base_q] += 1
        part_num = tnp_q_counter[base_q]
        unique_q = f"{base_q} (Section {part_num})" if part_num > 1 else base_q
        try_add_knowledge_record(
            origin_file="tnp_data.json",
            rec_idx=idx,
            question=unique_q,
            answer=ans,
            source_ref=str(rec.get("source_file", "tnp_data.json")),
            doc_url=rec.get("doc_url"),
            section=f"{rec.get('section', 'Training & Placement')} (Chunk {part_num})",
            page_ref=rec.get("doc_url") or f"chunk {idx + 1}",
            category_hint="Placements",
            stat=st_tnp,
            trusted_curated=True,
            strip_nav=False,
        )

    # 3d. gndec_facts.json
    gf_path = DATA_DIR / "gndec_facts.json"
    gf_raw = json.loads(gf_path.read_text(encoding="utf-8"))
    st_gf = init_stat("gndec_facts.json", gf_path, len(gf_raw))
    for idx, rec in enumerate(gf_raw):
        doc_u = str(rec.get("source_file", ""))
        if doc_u.strip().lower() in syl_doc_urls:
            st_gf["excluded_noise_empty_or_overlap"] += 1
            record_quarantine("gndec_facts.json", idx, "covered_in_syllabi_clean", str(rec.get("question", "")))
            continue
        try_add_knowledge_record(
            origin_file="gndec_facts.json",
            rec_idx=idx,
            question=str(rec.get("question", "")),
            answer=str(rec.get("answer", "")),
            source_ref=doc_u,
            doc_url=doc_u if doc_u.startswith("http") else None,
            section=rec.get("section"),
            page_ref=doc_u or rec.get("section"),
            category_hint=rec.get("category"),
            stat=st_gf,
            trusted_curated=False,
            strip_nav=True,
        )

    # 3e. gndec_data.json (two-pass document-level quarantine)
    gd_path = DATA_DIR / "gndec_data.json"
    gd_raw = json.loads(gd_path.read_text(encoding="utf-8"))
    st_gd = init_stat("gndec_data.json", gd_path, len(gd_raw))

    poisoned_doc_keys: dict[str, str] = {}
    doc_roll_totals: Counter[str] = Counter()
    doc_email_totals: Counter[str] = Counter()
    doc_mobile_totals: Counter[str] = Counter()

    for rec in gd_raw:
        doc_key = str(rec.get("doc_url") or rec.get("source_file") or "").strip()
        if not doc_key:
            continue
        q = str(rec.get("question", ""))
        a = str(rec.get("answer", ""))
        sec = str(rec.get("section", ""))
        sig = analyze_pii_signals(f"{q} {sec}", doc_key, a, trusted_curated_contact=False)
        doc_roll_totals[doc_key] += sig["roll_matches"]
        doc_email_totals[doc_key] += sig["non_gndec_emails"]
        doc_mobile_totals[doc_key] += sig["mobile_matches"]
        if sig["quarantine"] and doc_key not in poisoned_doc_keys:
            poisoned_doc_keys[doc_key] = str(sig["reason"])

    for doc_key, total_rolls in doc_roll_totals.items():
        if doc_key in poisoned_doc_keys or doc_key.lower() in syl_doc_urls:
            continue
        if total_rolls >= 2:
            poisoned_doc_keys[doc_key] = "document_multi_roll_numbers"
        elif doc_email_totals[doc_key] >= 2:
            poisoned_doc_keys[doc_key] = "document_personal_email_density"
        elif doc_mobile_totals[doc_key] >= 3:
            poisoned_doc_keys[doc_key] = "document_personal_mobile_density"

    for idx, rec in enumerate(gd_raw):
        doc_url = str(rec.get("doc_url") or "").strip()
        src_file = str(rec.get("source_file") or "").strip()
        doc_key = doc_url or src_file

        if doc_key in poisoned_doc_keys:
            st_gd["quarantined_pii_or_roster"] += 1
            record_quarantine("gndec_data.json", idx, poisoned_doc_keys[doc_key], doc_key)
            continue

        if doc_url.lower() in syl_doc_urls:
            st_gd["excluded_noise_empty_or_overlap"] += 1
            record_quarantine("gndec_data.json", idx, "covered_in_syllabi_clean", doc_url)
            continue

        if doc_url.lower().endswith((".jpg", ".jpeg", ".png")):
            st_gd["excluded_noise_empty_or_overlap"] += 1
            record_quarantine("gndec_data.json", idx, "image_ocr_unverified", doc_url)
            continue

        try_add_knowledge_record(
            origin_file="gndec_data.json",
            rec_idx=idx,
            question=str(rec.get("question", "")),
            answer=str(rec.get("answer", "")),
            source_ref=src_file or doc_url,
            doc_url=doc_url or None,
            section=rec.get("section"),
            page_ref=doc_url or src_file,
            category_hint=None,
            stat=st_gd,
            trusted_curated=False,
            strip_nav=True,
        )

    # 3f. learned_facts.json
    lf_path = DATA_DIR / "learned_facts.json"
    lf_raw = json.loads(lf_path.read_text(encoding="utf-8"))
    st_lf = init_stat("learned_facts.json", lf_path, len(lf_raw))
    for idx, rec in enumerate(lf_raw):
        url = str(rec.get("url") or rec.get("source_file") or "").strip()
        if not ("gndec.ac.in" in url.lower() or "tnpgndec.com" in url.lower()):
            st_lf["excluded_third_party_or_off_domain"] += 1
            record_quarantine("learned_facts.json", idx, "off_domain_web_cache", url or str(rec.get("question", "")))
            continue
        try_add_knowledge_record(
            origin_file="learned_facts.json",
            rec_idx=idx,
            question=str(rec.get("question", "")),
            answer=str(rec.get("answer", "")),
            source_ref=url,
            doc_url=url if url.startswith("http") else None,
            section=rec.get("section"),
            page_ref=url or rec.get("section"),
            category_hint=None,
            stat=st_lf,
            trusted_curated=False,
            strip_nav=True,
        )

    (CLEANED_DIR / "college_knowledge.json").write_text(
        json.dumps(college_clean, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (CLEANED_DIR / "faculty_directory.json").write_text(
        json.dumps(fac_clean, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (CLEANED_DIR / "syllabi_clean.json").write_text(
        json.dumps(syl_clean, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    all_clean = college_clean + fac_clean + syl_clean
    category_counts = dict(Counter(r["category"] for r in all_clean).most_common())
    quarantine_reason_counts = dict(Counter(q["reason_code"] for q in quarantine_manifest).most_common())

    summary = {
        "total_original_records": sum(s["original_records"] for s in file_stats.values()),
        "total_clean_records": len(all_clean),
        "clean_breakdown": {
            "college_knowledge.json": len(college_clean),
            "faculty_directory.json": len(fac_clean),
            "syllabi_clean.json": len(syl_clean),
        },
        "total_quarantined_or_excluded": len(quarantine_manifest),
        "quarantine_reason_counts": quarantine_reason_counts,
        "category_counts": category_counts,
        "per_file_stats": list(file_stats.values()),
        "excluded_non_rag_artifacts": EXCLUDED_ARTIFACT_PATTERNS,
        "excluded_external_folder": "data ex/ (non-GNDEC sample IT/software/UTM files)",
    }
    (CLEANED_DIR / "cleaning_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (QUARANTINE_DIR / "quarantine_manifest.json").write_text(
        json.dumps(quarantine_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("Cleaning complete:")
    print(f"  Original records scanned : {summary['total_original_records']}")
    print(f"  Clean records written    : {summary['total_clean_records']}")
    print(f"    - college_knowledge    : {len(college_clean)}")
    print(f"    - faculty_directory    : {len(fac_clean)}")
    print(f"    - syllabi_clean        : {len(syl_clean)}")
    print(f"  Quarantined / Excluded   : {summary['total_quarantined_or_excluded']}")


if __name__ == "__main__":
    main()
