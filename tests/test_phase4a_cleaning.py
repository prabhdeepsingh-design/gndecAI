"""Phase 4A tests for GNDEC knowledge base cleaning, PII quarantine, and validation."""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import clean_knowledge_base as cleaner  # noqa: E402
import validate_clean_dataset as validator  # noqa: E402


def test_student_roll_detection_distinguishes_phones_and_urls():
    # Official college landline / fax + NPTEL URL must NOT trigger student roll quarantine
    benign = (
        "Gill Park, Ludhiana 141006 Ph No. 0161-2490339 Fax No. 0161-5064742. "
        "Course video at https://nptel.ac.in/courses/106106182 and ISBN 978-93-259-7563-7."
    )
    sig_ok = cleaner.analyze_pii_signals("Course Syllabus", "https://cse.gndec.ac.in/syl.pdf", benign)
    assert sig_ok["quarantine"] is False
    assert sig_ok["roll_matches"] == 0

    # Student roster with multiple 7-digit roll numbers MUST trigger quarantine
    roster = "Section A Group List: 2304101 Student One, 2304102 Student Two, 2304103 Student Three"
    sig_bad = cleaner.analyze_pii_signals("Section Distribution", "https://cse.gndec.ac.in/sec.pdf", roster)
    assert sig_bad["quarantine"] is True
    assert sig_bad["roll_matches"] >= 2


def test_mse_detainee_syllabus_allowed_while_detention_list_quarantined():
    syl_sig = cleaner.analyze_pii_signals(
        "Syllabus of MSE -I (Internal & Detainees) for the session Jan-June, 2020",
        "https://it.gndec.ac.in/sites/default/files/MSE-I.pdf",
        "Subject Code: ESIT-101 Topics: Boolean Algebra, Karnaugh Maps, Multiplexers, Sequential Circuits.",
    )
    assert syl_sig["quarantine"] is False

    detained_sig = cleaner.analyze_pii_signals(
        "Detained Students List May 2025",
        "https://cse.gndec.ac.in/sites/default/files/detention_list.pdf",
        "Following students are detained from appearing in end semester examinations due to low attendance.",
    )
    assert detained_sig["quarantine"] is True
    assert detained_sig["reason"] == "student_roster_or_directory_title"


def test_third_party_domain_filtering():
    assert cleaner.is_gndec_official_url("https://gndec.ac.in/?q=node/10") is True
    assert cleaner.is_gndec_official_url("https://cse.gndec.ac.in/sites/default/files/a.pdf") is True
    assert cleaner.is_gndec_official_url("admission_brochure_2026.pdf") is True
    assert cleaner.is_gndec_official_url("https://www.kollegeapply.com/college/gndec") is False
    assert cleaner.is_gndec_official_url("https://indiacolleges.bridge-u.com/gndec") is False
    assert cleaner.is_gndec_official_url("https://github.com/someone/repo") is False


def test_drupal_nav_strip_and_explicit_date():
    raw = (
        "Hostel Rules | Skip to Main Content About Us Principal Desk Administration Vision "
        "Mission Goals History | Academic Admissions Hostel fees must be paid each semester."
    )
    cleaned = cleaner.clean_text(raw, strip_nav=True)
    assert "Skip to Main Content" not in cleaned
    assert "Hostel fees must be paid each semester." in cleaned

    assert cleaner.extract_explicit_date("Notice Date:23/07/2026", "https://cse.gndec.ac.in/n.pdf", "") == "2026-07-23"
    assert cleaner.extract_explicit_date("Undated Page", "https://gndec.ac.in/about", "Founded in 1956.") is None


def test_cleaned_dataset_passes_validator():
    report = validator.validate_all()
    assert report["ok"] is True, f"Validator errors: {report['errors']}"
    assert report["pii_leaks"] == 0
    assert report["third_party_leaks"] == 0
    assert report["counts"]["total_clean_records"] > 0


def test_validator_preserves_phase4a_baseline_and_rejects_unauthorized_override(tmp_path, monkeypatch):
    import json
    import shutil
    from pathlib import Path

    # Copy cleaning_summary.json and verified_facts.json to tmp_path to test tamper detection
    tmp_data = tmp_path / "data"
    tmp_cleaned = tmp_data / "cleaned"
    tmp_quarantine = tmp_data / "quarantine"
    tmp_cleaned.mkdir(parents=True)
    tmp_quarantine.mkdir(parents=True)
    for fn in ("college_knowledge.json", "faculty_directory.json", "syllabi_clean.json", "cleaning_summary.json"):
        shutil.copy2(Path("data/cleaned") / fn, tmp_cleaned / fn)
    shutil.copy2(Path("data/quarantine/quarantine_manifest.json"), tmp_quarantine / "quarantine_manifest.json")
    for fs in json.loads((tmp_cleaned / "cleaning_summary.json").read_text(encoding="utf-8"))["per_file_stats"]:
        src = Path("data") / fs["source_file"]
        if src.exists():
            (tmp_data / fs["source_file"]).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, tmp_data / fs["source_file"])

    monkeypatch.setattr(validator, "DATA_DIR", tmp_data)
    monkeypatch.setattr(validator, "CLEANED_DIR", tmp_cleaned)
    monkeypatch.setattr(validator, "QUARANTINE_DIR", tmp_quarantine)
    assert validator.validate_all()["ok"] is True

    # Tamper with verified_facts.json -> must fail
    vf = tmp_data / "verified_facts.json"
    vf.write_text(vf.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    tampered = validator.validate_all()
    assert tampered["ok"] is False
    assert any("Approved override file modified on disk: verified_facts.json" in e for e in tampered["errors"])
