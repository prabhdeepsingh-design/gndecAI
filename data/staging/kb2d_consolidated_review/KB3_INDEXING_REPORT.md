# KB-3 Controlled Incremental Indexing Report

**Execution Date:** `2026-12-08`  
**Active Embedding Provider:** Cloudflare Workers AI (`@cf/qwen/qwen3-embedding-0.6b`, `1024` dimensions)

---

## 1. Backup Path & Checksum Verification
- **Backup Directory:** `data/backups/pre_kb2_ingest_20261208_165308Z/`
- **Checksum File:** `data/backups/pre_kb2_ingest_20261208_165308Z/PRE_KB2_INGEST_CHECKSUMS.json`
- **Verified SHA-256 Checksums:**
  - `data/gndec_assistant.db`: `0d71c42dedfb8ea3fb18868c5604455182dbf297d1c6e97fd6adca409a528a3e` (`6,356,992` bytes, `337` docs / `474` chunks)
  - `data/sample_index/phase4b_sample.faiss`: `52634db3c1f6a3ef90ac1fbff23cee02914242e75168db4989b2644470e5da9b` (`1,941,549` bytes, `474` vectors / `1024` dims)
  - `data/sample_index/phase4b_sample_manifest.json`: `b74a44e024565cf7e945233c3901f4d31b7962a422f11c9add08b18c48d1c445` (`15,234` bytes)

---

## 2. Staging Validation Results
Validated via `backend.chunking.chunk_records(reference_date=2026-12-08)` and `validate_chunks`:

| Collection | Documents | Chunks | Validation Status | PII Flags | Collisions |
|---|---:|---:|---|---:|---:|
| `KB-2A` Facilities | 10 | 12 | `ok: True` | 0 | 0 |
| `KB-2B` Scholarships | 6 | 12 | `ok: True` | 0 | 0 |
| `KB-2C` Admissions & Fees | 7 | 12 | `ok: True` | 0 | 0 |
| **Total Staged** | **23** | **36** | **`ok: True`** | **0** | **0** |

---

## 3. Dry-Run Results
Executed against a full copy of the backed-up SQLite DB prior to modifying active files:
- `doc_upsert`: `{"inserted": 23, "updated": 0, "unchanged": 0}`
- `chunk_upsert`: `{"inserted": 36, "updated": 0, "metadata_refreshed": 0}`
- Original 337 documents and 474 chunks: `0` content-hash changes.
- Dry-run table totals: `360` documents, `510` chunks (`474` `indexed`, `36` `pending`).
- Archived metadata verified: `kb2a_sports_timings_charges_2017_legacy` retained `is_archived=1`, `recency_status='archived'`, `last_updated='2017-01-01'`, `doc_url='https://sports.gndec.ac.in/?q=node/9'`.

---

## 4. Embedding API Batch Results
Generated embeddings **only** for the `36` newly staged chunks using `CloudflareQwenEmbeddingProvider` (`@cf/qwen/qwen3-embedding-0.6b`, `dim=1024`, `batch_size=16`):
- **API Calls:** `3` batches (`16 + 16 + 4 = 36` chunks)
- **Tokens Recorded:** `7,780`
- **Embedded Now:** `36`
- **Failed Chunks / Remaining Pending:** `0` / `0`
- **Idempotency Pass (full 510-chunk check):** `embedded_now=0`, `skipped_unchanged=510`, `api_calls=0` (confirming existing `474` chunks were never re-embedded).
- **Vector Validation:** All 36 vectors finite, `1024`-dim, L2-normalized, non-zero norm, and distinct.

---

## 5. SQLite Insertion Results
- Promoted atomically via `restore_sqlite_database(..., verify=True)` into `data/gndec_assistant.db`:
  - `integrity = "ok"`
  - `documents`: **360** (`337` original + `23` new)
  - `chunks`: **510** (`474` original + `36` new)
  - `chunk_embeddings`: **510** (`474` original + `36` new)
  - Content hashes of all 337 original documents and 474 original chunks verified unchanged against backup.

---

## 6. FAISS Update Results
- Loaded backup 474-vector `IndexFlatIP`, appended ONLY the 36 L2-normalized 1024-d vectors (`474..509`), and promoted atomically to `data/sample_index/phase4b_sample.faiss`:
  - Total FAISS vectors (`ntotal`): **510**
  - FAISS dimensions (`d`): **1024**
  - **Bitwise Equality Check:** `np.array_equal` across vectors `0..473` between pre-ingestion backup and live FAISS returned **`True`** (all original 474 vectors preserved unmodified).

---

## 7. BM25 & Manifest Verification
- `data/sample_index/phase4b_sample_manifest.json`:
  - `dimension`: `1024`
  - `chunk_count`: `510`
  - `len(chunk_ids)`: `510` unique IDs (`474` original IDs `0..473` + `36` new IDs `474..509`)
  - `faiss_sha256`: `ab9692a21cdc10e3fd76c928491c5db9108d82ac02ee1a360eb03e84bd9401d7`
- Runtime reload via `get_hybrid_retriever()`:
  - `retriever.chunk_count == 510`
  - `retriever._bm25.corpus_size == 510`
  - Live FastAPI backend (`http://127.0.0.1:8000/health`) restarted and returning `200 OK` (`groq_model: qwen/qwen3.8-27b`, `allow_local_models: false`).

---

## 8. Before-and-After Index Counts

| Metric | Before (Baseline) | After (KB-3) | Delta |
|---|---:|---:|---:|
| SQLite `documents` | 337 | 360 | +23 |
| SQLite `chunks` | 474 | 510 | +36 |
| SQLite `chunk_embeddings` | 474 | 510 | +36 |
| FAISS Vectors (`ntotal`) | 474 | 510 | +36 |
| FAISS Dimensions | 1024 | 1024 | 0 |
| BM25 Corpus Size | 474 | 510 | +36 |

---

## 9. Regression Test Results
Command: `.\.venv\Scripts\python.exe -m pytest tests/test_stage_qwen3_punjabi_retrieval.py tests/test_stage_qwen5_punjabi_and_hygiene.py tests/test_qwen_embeddings.py tests/test_phase4b_retrieval.py tests/test_phase4b1_quality.py tests/test_phase5_1_improvements.py tests/test_phase5_rag_pipeline.py tests/test_phase5_3_ux_and_history.py tests/test_phase6a1_safeguards.py tests/test_phase6b3_cleanup.py tests/test_phase6d_whisper_and_multilingual.py tests/test_stage_b2_master_data.py tests/test_stage_b7_faculty.py -q`
- **Result:** **78 passed, 1 failed** (`14.71s`).
- **Expected Baseline-Count Failure (Unweakened per Rule 8):** `tests/test_stage_b7_faculty.py::test_stage_b7_db_and_faiss_consistency` failed on `assert 360 == 337` because that earlier Stage B7 test hardcoded the pre-KB-3 document count of `337`. All Stage Qwen-3 (`14`), Stage Qwen-5 (`9`), Qwen embeddings, RAG safeguards, and Stage B2 tests **passed**.

---

## 10. Multilingual Retrieval Benchmark (30 Queries: EN / Punjabi Gurmukhi / Roman Punjabi)

Overall: **30/30 queries matched expected staged document in Top-5 with `sufficient=True`** (`0` archived docs ranked `#1`).

| Topic | Lang | Top-1 Chunk ID | Dense | BM25 | Expected Doc in Top-5? | Coverage Sufficient? | Assessment / Conflict Note |
|---|---|---|---:|---:|---|---|---|
| 1. Hostels | EN | `kb2a_hostels_overview_amenities_c0000` | 0.749 | 27.26 | Yes (#1) | True | Complete (3 Boys + 1 Girls, amenities/rules) |
| 1. Hostels | PA | `kb2a_hostels_rules_and_mess_c0000` | 0.643 | 73.02 | Yes (#1,#2) | True | Complete |
| 1. Hostels | RP | `kb2a_hostels_rules_and_mess_c0000` | 0.638 | 15.63 | Yes (#1,#2) | True | Complete |
| 2. Library Timings | EN | `kb2a_library_timings_and_conflict_c0000` | 0.574 | 16.53 | Yes (#1) | True | Partial w/ conflict (`IB26` 8–8 vs portal 7:30–6) |
| 2. Library Timings | PA | `kb2a_library_timings_and_conflict_c0000` | 0.547 | 15.15 | Yes (#1) | True | Conflict preserved |
| 2. Library Timings | RP | `kb2a_library_timings_and_conflict_c0000` | 0.481 | 10.89 | Yes (#1) | True | Conflict preserved |
| 3. PMS Scholarship | EN | `kb2b_pms_sc_punjab_gndec_c0000` | 0.693 | 19.11 | Yes (#1,#2) | True | Complete (SC Punjab <=2.5L + 17 docs) |
| 3. PMS Scholarship | PA | `kb2b_pms_sc_punjab_gndec_c0000` | 0.484 | 21.22 | Yes (#1,#2) | True | Complete |
| 3. PMS Scholarship | RP | `kb2b_pms_sc_punjab_gndec_c0000` | 0.679 | 19.11 | Yes (#1,#3) | True | Complete |
| 4. TFW vs General Fee | EN | `kb2b_tfw_scheme_rules_and_coverage_c0000` | 0.819 | 38.97 | Yes (#1) | True | Complete (Tuition only, not full fee) |
| 4. TFW vs General Fee | PA | `kb2b_tfw_scheme_rules_and_coverage_c0000` | 0.609 | 39.86 | Yes (#1) | True | Complete |
| 4. TFW vs General Fee | RP | `kb2b_tfw_scheme_rules_and_coverage_c0000` | 0.751 | 24.19 | Yes (#1) | True | Complete |
| 5. B.Tech Admission | EN | `kb2c_btech_first_year_and_counselling_c0000` | 0.788 | 24.56 | Yes (#1) | True | Complete |
| 5. B.Tech Admission | PA | `kb2c_btech_first_year_and_counselling_c0000` | 0.618 | 27.25 | Yes (#1) | True | Complete |
| 5. B.Tech Admission | RP | `kb2c_fees_bba_bca_bvoc_barch_bcom_leet_semesters_c0000` | 0.491 | 11.08 | Yes (#5) | True | `pehle` triggered 1st-sem boost; target doc at #5 |
| 6. B.Tech LEET | EN | `kb2c_btech_lateral_entry_leet_c0000` | 0.886 | 30.97 | Yes (#1) | True | Complete |
| 6. B.Tech LEET | PA | `kb2c_btech_lateral_entry_leet_c0000` | 0.734 | 20.76 | Yes (#1) | True | Complete |
| 6. B.Tech LEET | RP | `kb2c_btech_lateral_entry_leet_c0000` | 0.815 | 26.41 | Yes (#1) | True | Complete |
| 7. 2026-27 Fees | EN | `kb2c_fees_2026_27_brochure_master_c0000` | 0.860 | 29.53 | Yes (#1,#2) | True | Complete w/ Rs.500 `IB26` vs portal diff |
| 7. 2026-27 Fees | PA | `kb2c_fees_2026_27_brochure_master_c0000` | 0.679 | 40.74 | Yes (#1,#2) | True | Complete w/ diff preserved |
| 7. 2026-27 Fees | RP | `kb2c_fees_2026_27_brochure_master_c0000` | 0.819 | 45.92 | Yes (#1,#2) | True | Complete w/ diff preserved |
| 8. Admission Docs | EN | `kb2c_btech_documents_checklist_c0000` | 0.834 | 21.82 | Yes (#1) | True | Complete |
| 8. Admission Docs | PA | `kb2c_btech_lateral_entry_leet_c0000` | 0.558 | 22.34 | Yes (#4) | True | Target checklist retrieved at #4 |
| 8. Admission Docs | RP | `kb2c_btech_documents_checklist_c0000` | 0.665 | 12.08 | Yes (#1) | True | Complete |
| 9. MBA/MCA/BBA/BCA | EN | `kb2c_other_programmes_admissions_c0000` | 0.852 | 27.60 | Yes (#1) | True | Complete |
| 9. MBA/MCA/BBA/BCA | PA | `kb2c_other_programmes_admissions_c0000` | 0.639 | 34.04 | Yes (#1) | True | Complete |
| 9. MBA/MCA/BBA/BCA | RP | `kb2c_other_programmes_admissions_c0000` | 0.687 | 37.40 | Yes (#1) | True | Complete |
| 10. Deadlines | EN | `kb2b_pms_required_documents_and_renewal_c0000` | 0.650 | 8.62 | Yes (#1,#2 PMS) | True | Historical `25.09.2026` PMS; 2027-28 unsupported |
| 10. Deadlines | PA | `kb2b_pms_sc_punjab_gndec_c0000` | 0.467 | 25.60 | Yes (#1) | True | Historical `25.09.2026` PMS; 2027-28 unsupported |
| 10. Deadlines | RP | `kb2b_pms_required_documents_and_renewal_c0000` | 0.526 | 8.62 | Yes (#1,#2 PMS) | True | Historical `25.09.2026` PMS; 2027-28 unsupported |

---

## 11. Conflicts, Limitations & Observations
- **Preserved Conflicts:** `IB26.pdf` vs `Fee_Structure.php` (Rs. 500 1st-Sem diff), `IB26.pdf` vs `library.gndec.ac.in` library hours, `2025-26` vs `2026-27` PMS portals + historical `25.09.2026` deadline, SHDF `Rs. 33,000` vs `up to Rs. 40,000`, `TFW != EWS`, and `© 2017` sports fees (`is_archived=True`).
- **Retrieval Observations:**
  1. `test_stage_b7_db_and_faiss_consistency` failed only on its pre-KB-3 hardcoded count `337` (`actual == 360`).
  2. On `[5_BTech_Admission | RP]`, Roman Punjabi `"pehle"` triggered `academic_intent` `semesters=[1]` boosting semester fee docs ahead of `kb2c_btech_first_year_and_counselling_c0000` (which still appeared at #5).
  3. On `[10_Deadlines]` ("admission and PMS deadlines"), PMS deadline docs filled `#1–#2` while `kb2c_btech_first_year_and_counselling` was outside Top-5; general admission deadlines require an explicit B.Tech admission query (where `kb2c_btech_first_year_and_counselling` ranks #1 and states June–Aug 2026 dates are historical & `2027-28` unverified).

---

## 12. Rollback Status
- **Not Triggered:** All integrity gates passed (`360` docs, `510` chunks, `510` embeddings, `510x1024` FAISS, bit-for-bit equality on original `474` vectors, working backend retriever). Backup remains safely preserved at `data/backups/pre_kb2_ingest_20261208_165308Z/`.

---

## 13. Exact List of Files Created / Modified
- **Modified Active Index & DB Artifacts:**
  - `data/gndec_assistant.db`
  - `data/sample_index/phase4b_sample.faiss`
  - `data/sample_index/phase4b_sample_manifest.json`
- **Created Backup Artifacts:**
  - `data/backups/pre_kb2_ingest_20261208_165308Z/gndec_assistant.db`
  - `data/backups/pre_kb2_ingest_20261208_165308Z/phase4b_sample.faiss`
  - `data/backups/pre_kb2_ingest_20261208_165308Z/phase4b_sample_manifest.json`
  - `data/backups/pre_kb2_ingest_20261208_165308Z/PRE_KB2_INGEST_CHECKSUMS.json`
- **Created Report:**
  - `data/staging/kb2d_consolidated_review/KB3_INDEXING_REPORT.md`
- **Unmodified:** `.env`, all `backend/`, `support_ui/`, `hardware/`, `tests/`, and `KB-2A/2B/2C` files.
