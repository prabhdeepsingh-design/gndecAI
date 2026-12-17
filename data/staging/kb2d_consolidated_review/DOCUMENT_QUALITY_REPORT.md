# KB-2D Document Quality & Metadata Audit

**Validator:** `backend.chunking.chunk_records` + `backend.chunking.validate_chunks`  
**Total Audited:** `23` documents → `36` chunks (`ok: True`, `pii_flags: 0`, `errors: []`).

| Stage | `doc_id` | Chunks | Chars | `recency_status` | `is_archived` | `doc_url` Present | `last_updated` | `academic_session` Field |
|---|---|---:|---:|---|---|---|---|---|
| KB-2A | `kb2a_hostels_overview_amenities` | 1 | 931 | `current` | `False` | Yes | `2026-08-19` | Absent *(in text)* |
| KB-2A | `kb2a_hostels_rules_and_mess` | 2 | 1256 | `current` | `False` | Yes | `2026-12-08` | Absent |
| KB-2A | `kb2a_hostels_contacts_2026` | 1 | 1003 | `current` | `False` | Yes | `2026-08-19` | Absent *(in title: 2025-26)* |
| KB-2A | `kb2a_library_overview_and_resources` | 2 | 1295 | `current` | `False` | Yes | `2026-08-19` | Absent |
| KB-2A | `kb2a_library_timings_and_conflict` | 1 | 940 | `current` | `False` | Yes | `2026-08-19` | Absent |
| KB-2A | `kb2a_medical_dispensary_ambulance` | 1 | 898 | `current` | `False` | Yes | `2026-08-19` | Absent |
| KB-2A | `kb2a_sports_facilities_2026` | 1 | 820 | `current` | `False` | Yes | `2026-08-19` | Absent |
| KB-2A | `kb2a_sports_timings_charges_2017_legacy` | 1 | 1052 | `archived` | `True` | Yes | `2017-01-01` | Absent *(2017 in text)* |
| KB-2A | `kb2a_campus_amenities_bank_canteen_oat` | 1 | 678 | `current` | `False` | Yes | `2026-08-19` | Absent |
| KB-2A | `kb2a_campus_radio_and_computer_centre` | 1 | 865 | `current` | `False` | Yes | `2026-08-19` | Absent |
| KB-2B | `kb2b_scholarships_overview_directory` | 2 | 1446 | `current` | `False` | Yes | `2026-09-03` | Absent *(2026-27 in text)* |
| KB-2B | `kb2b_pms_sc_punjab_gndec` | 2 | 1524 | `current` | `False` | Yes | `2026-09-03` | Absent *(2026-27 in text)* |
| KB-2B | `kb2b_pms_required_documents_and_renewal` | 3 | 1184 | `current` | `False` | Yes | `2026-09-03` | Absent *(2026-27 in text)* |
| KB-2B | `kb2b_tfw_scheme_rules_and_coverage` | 1 | 1077 | `current` | `False` | Yes | `2026-12-08` | Absent |
| KB-2B | `kb2b_merit_and_central_scholarships` | 2 | 1428 | `current` | `False` | Yes | `2026-08-19` | Absent |
| KB-2B | `kb2b_alumni_trust_and_need_based_aid` | 2 | 1380 | `current` | `False` | Yes | `2026-08-19` | Absent |
| KB-2C | `kb2c_btech_first_year_and_counselling` | 2 | 1452 | `current` | `False` | Yes | `2026-08-19` | `2026-27 (historical deadlines)` |
| KB-2C | `kb2c_btech_lateral_entry_leet` | 1 | 949 | `current` | `False` | Yes | `2026-12-08` | `2026-27` |
| KB-2C | `kb2c_btech_documents_checklist` | 2 | 1339 | `current` | `False` | Yes | `2026-09-03` | `2026-27` |
| KB-2C | `kb2c_other_programmes_admissions` | 2 | 1662 | `current` | `False` | Yes | `2026-08-19` | `2026-27` |
| KB-2C | `kb2c_fees_2026_27_brochure_master` | 1 | 965 | `current` | `False` | Yes | `2026-08-19` | `2026-27` |
| KB-2C | `kb2c_fees_bba_bca_bvoc_barch_bcom_leet_semesters` | 2 | 1524 | `current` | `False` | Yes | `2026-12-08` | `Undated Fee_Structure.php vs 2026-27 IB26` |
| KB-2C | `kb2c_fees_hostel_ac_nonac_and_security` | 2 | 1317 | `current` | `False` | Yes | `2026-08-19` | `2026-27` |

### Metadata Assessment
- **Sufficiency for Current vs Historical Filtering:** Yes — `recency_status`, `is_archived`, `last_updated`, and `verification_status` are populated on every document (`kb2a_sports_timings_charges_2017_legacy` has `recency_status="archived"` and `is_archived=True`).
- **Optional Polish:** `SQLiteDocumentStore` / `chunk_records` does not require `academic_session`, but if uniform JSON keys are desired, `"academic_session"` can be added to `KB-2A` and `KB-2B` at ingestion assembly time without altering text.
