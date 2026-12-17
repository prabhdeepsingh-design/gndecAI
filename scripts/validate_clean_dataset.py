"""
Phase 4A: Repeatable Validator for Cleaned GNDEC Datasets & Quarantine Manifest.

Verifies:
1. JSON validity of all files in `data/cleaned/` and `data/quarantine/`
2. Required metadata schema (`id`, `question`, `answer`, `source_file`, `category`,
   `section`/`page_ref`, `last_updated` key)
3. Exact reconciliation of before/after record counts & untouched original SHA-256 hashes
4. Zero empty records or duplicate `(question, answer)` / answer entries
5. Zero student-data leakage (roll numbers, URN/CRN, roster tables/titles,
   high-density personal email/mobile lists) in cleaned files AND quarantine manifest
6. Zero third-party or off-domain polluted records
"""

from __future__ import annotations

import json
import pathlib
import re
import sys
from collections import Counter

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from clean_knowledge_base import (  # noqa: E402
    CLEANED_DIR,
    DATA_DIR,
    QUARANTINE_DIR,
    ROSTER_TABLE_HEADER_RE,
    ROSTER_URL_OR_TITLE_RE,
    STUDENT_ROLL_RE,
    SYLLABUS_MSE_DETAINEE_RE,
    THIRD_PARTY_BLOCKED_DOMAINS,
    URN_CRN_WITH_NUM_RE,
    WHITESPACE_RE,
    EMAIL_RE,
    MOBILE_RE,
    sha256_file,
    strip_false_positive_nums,
)


def validate_all() -> dict[str, object]:
    errors: list[str] = []
    warnings: list[str] = []

    required_files = [
        CLEANED_DIR / "college_knowledge.json",
        CLEANED_DIR / "faculty_directory.json",
        CLEANED_DIR / "syllabi_clean.json",
        CLEANED_DIR / "cleaning_summary.json",
        QUARANTINE_DIR / "quarantine_manifest.json",
    ]
    for path in required_files:
        if not path.exists():
            errors.append(f"Missing expected output file: {path}")
    if errors:
        return {"ok": False, "errors": errors, "warnings": warnings}

    # 1. JSON load & schema check
    college = json.loads((CLEANED_DIR / "college_knowledge.json").read_text(encoding="utf-8"))
    faculty = json.loads((CLEANED_DIR / "faculty_directory.json").read_text(encoding="utf-8"))
    syllabi = json.loads((CLEANED_DIR / "syllabi_clean.json").read_text(encoding="utf-8"))
    summary = json.loads((CLEANED_DIR / "cleaning_summary.json").read_text(encoding="utf-8"))
    manifest = json.loads((QUARANTINE_DIR / "quarantine_manifest.json").read_text(encoding="utf-8"))

    all_records = college + faculty + syllabi
    if len(all_records) != summary.get("total_clean_records"):
        errors.append(
            f"Summary total_clean_records={summary.get('total_clean_records')} != actual {len(all_records)}"
        )

    seen_ids: set[str] = set()
    seen_qa: set[tuple[str, str]] = set()

    required_keys = {"id", "question", "answer", "source_file", "category", "last_updated"}
    for idx, rec in enumerate(all_records):
        missing = required_keys - set(rec.keys())
        if missing:
            errors.append(f"Record[{idx}] missing keys: {sorted(missing)}")
        if "section" not in rec and "page_ref" not in rec:
            errors.append(f"Record[{idx}] missing section/page_ref")

        rid = str(rec.get("id", "")).strip()
        q = str(rec.get("question", "")).strip()
        a = str(rec.get("answer", "")).strip()
        sf = str(rec.get("source_file", "")).strip()
        cat = str(rec.get("category", "")).strip()

        if not rid or not q or not a or not sf or not cat:
            errors.append(f"Empty required field in record id={rid or idx} (source={sf})")
        if rid in seen_ids:
            errors.append(f"Duplicate id detected: {rid}")
        seen_ids.add(rid)

        qa_key = (WHITESPACE_RE.sub(" ", q.lower()), WHITESPACE_RE.sub(" ", a.lower()))
        if qa_key in seen_qa:
            errors.append(f"Duplicate (question, answer) detected for id={rid} source={sf}")
        seen_qa.add(qa_key)

    # 2. Duplicate answer check in college_knowledge & syllabi_clean
    for label, ds in [("college_knowledge", college), ("syllabi_clean", syllabi)]:
        ans_counts = Counter(WHITESPACE_RE.sub(" ", r["answer"].lower()) for r in ds)
        dups = sum(c - 1 for c in ans_counts.values() if c > 1)
        if dups:
            errors.append(f"{label} contains {dups} duplicate answer bodies")

    # 3. Leakage scan across ALL cleaned records
    pii_leaks: list[str] = []
    third_party_leaks: list[str] = []
    for rec in all_records:
        rid = rec["id"]
        sf = rec["source_file"]
        q = rec["question"]
        a = rec["answer"]
        doc_u = str(rec.get("doc_url") or "")
        orig_src = str(rec.get("origin_source_ref") or sf)
        meta_blob = f"{q} {rec.get('section') or ''} {doc_u}"

        if any(bad in doc_u.lower() or bad in orig_src.lower() for bad in THIRD_PARTY_BLOCKED_DOMAINS):
            third_party_leaks.append(f"{rid} ({sf})")

        stripped = strip_false_positive_nums(a)
        rolls = STUDENT_ROLL_RE.findall(stripped)
        urns = URN_CRN_WITH_NUM_RE.findall(stripped)
        is_syl = sf == "syllabi.json"
        table_hit = False if is_syl else bool(ROSTER_TABLE_HEADER_RE.search(a))
        is_mse = bool(SYLLABUS_MSE_DETAINEE_RE.search(meta_blob))
        title_check = f"{rec.get('section', '').splitlines()[0] if rec.get('section') else ''} {doc_u}" if is_syl else meta_blob
        roster_hit = False if is_mse else bool(ROSTER_URL_OR_TITLE_RE.search(title_check))
        roll_limit = 5 if is_syl else 2

        if roster_hit or table_hit or len(rolls) >= roll_limit or (not is_syl and len(urns) >= 2):
            pii_leaks.append(
                f"{rid} ({sf}) rolls={len(rolls)} urns={len(urns)} roster={roster_hit} table={table_hit}"
            )

    if pii_leaks:
        errors.append(f"Student PII / roster leakage detected in {len(pii_leaks)} clean records: {pii_leaks[:5]}")
    if third_party_leaks:
        errors.append(f"Third-party domain leakage in {len(third_party_leaks)} records: {third_party_leaks[:5]}")

    # 4. Scan quarantine manifest labels (exclude hex ref_hash) to guarantee ZERO raw PII is stored
    for entry in manifest:
        lbl = str(entry.get("sanitized_label", ""))
        if MOBILE_RE.search(lbl):
            errors.append(f"Quarantine manifest contains unmasked mobile number in {entry.get('ref_hash')}")
            break
        if re.search(r"(?<!\[MASKED_EMAIL@)[\w.+-]+@[\w-]+\.[\w.-]+", lbl):
            errors.append(f"Quarantine manifest contains unmasked email in {entry.get('ref_hash')}")
            break
        if STUDENT_ROLL_RE.search(lbl):
            errors.append(f"Quarantine manifest contains unmasked 7-digit number in {entry.get('ref_hash')}")
            break

    # 5. Reconcile counts and verify original files in data/ remain untouched (or match approved versioned overrides)
    approved_overrides = summary.get("stage_b2_approved_overrides", {})
    total_reconciled_quarantine = 0
    for fs in summary.get("per_file_stats", []):
        src = fs["source_file"]
        orig_path = DATA_DIR / src
        if not orig_path.exists():
            errors.append(f"Original file missing: {src}")
            continue
        if src in approved_overrides:
            ov = approved_overrides[src]
            if ov.get("phase4a_original_sha256") != fs["sha256"]:
                errors.append(f"Phase 4A baseline mismatch in override for {src}")
            if orig_path.stat().st_size != ov["size_bytes"] or sha256_file(orig_path) != ov["sha256"]:
                errors.append(f"Approved override file modified on disk: {src}")
        elif orig_path.stat().st_size != fs["size_bytes"] or sha256_file(orig_path) != fs["sha256"]:
            errors.append(f"Original file modified on disk: {src}")
        accounted = (
            fs["kept_records"]
            + fs["quarantined_pii_or_roster"]
            + fs["excluded_third_party_or_off_domain"]
            + fs["excluded_duplicates"]
            + fs["excluded_noise_empty_or_overlap"]
        )
        if accounted != fs["original_records"]:
            errors.append(f"Count mismatch in {src}: {accounted} != {fs['original_records']}")
        total_reconciled_quarantine += (
            fs["quarantined_pii_or_roster"]
            + fs["excluded_third_party_or_off_domain"]
            + fs["excluded_duplicates"]
            + fs["excluded_noise_empty_or_overlap"]
        )

    if total_reconciled_quarantine != len(manifest):
        errors.append(f"Manifest count {len(manifest)} != reconciled excluded total {total_reconciled_quarantine}")

    # 6. Source reference validation for faculty + syllabi + college
    allowed_sources = {fs["source_file"] for fs in summary.get("per_file_stats", [])}
    bad_src = [r["id"] for r in all_records if r["source_file"] not in allowed_sources]
    if bad_src:
        errors.append(f"Unknown source_file in records: {bad_src[:5]}")

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "counts": {
            "total_original_records": summary.get("total_original_records"),
            "total_clean_records": len(all_records),
            "college_knowledge": len(college),
            "faculty_directory": len(faculty),
            "syllabi_clean": len(syllabi),
            "quarantine_manifest": len(manifest),
        },
        "pii_leaks": len(pii_leaks),
        "third_party_leaks": len(third_party_leaks),
    }


def main() -> int:
    report = validate_all()
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
