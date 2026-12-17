# KB-4A Post-KB-3 Regression Test Correction & Verification Report

**Date:** `2026-12-08`  
**Scope:** Targeted post-KB-3 test maintenance and active-index integrity verification.

---

## 1. Original Failing Assertion
- **File:** `tests/test_stage_b7_faculty.py`
- **Function:** `test_stage_b7_db_and_faiss_consistency()`
- **Failing Line (pre-edit line 20):**
  - `assert c["documents"] == 337` → failed with `AssertionError: assert 360 == 337` (followed by pre-edit lines 21 and 27 expecting `474` instead of `510`).

---

## 2. Root Cause
`test_stage_b7_db_and_faiss_consistency()` hardcoded the pre-KB-3 baseline counts (`337` documents / `474` chunks & FAISS vectors). During **KB-3**, `23` verified documents and `36` chunks from `KB-2A`, `KB-2B`, and `KB-2C` were incrementally ingested into `data/gndec_assistant.db` and appended to `data/sample_index/phase4b_sample.faiss`, raising active totals to `360` documents and `510` chunks/vectors.

---

## 3. Exact Test Files Modified
- [test_stage_b7_faculty.py](file:///./tests/test_stage_b7_faculty.py)

---

## 4. Other Stale Assertions Discovered
Searched all `tests/*.py` for `\b(337|474)\b`:
- **Found:** Only the 3 assertions inside `tests/test_stage_b7_faculty.py` (`lines 20, 21, 27`).
- **Other Test Files:** `0` stale `337` or `474` assertions found in `test_stage_qwen3_punjabi_retrieval.py`, `test_stage_qwen5_punjabi_and_hygiene.py`, `test_qwen_embeddings.py`, `test_phase4b*.py`, `test_phase5*.py`, `test_phase6*.py`, or `test_stage_b2_master_data.py`.

---

## 5. Assertions Updated vs. Deliberately Preserved
- **Updated in `tests/test_stage_b7_faculty.py` (`test_stage_b7_db_and_faiss_consistency`):**
  - `assert c["documents"] == 360`
  - `assert c["chunks"] == c["chunk_embeddings"] == 510`
  - `assert ret.dimension == 1024`
  - `assert ret.faiss_index.d == 1024`
  - `assert ret.faiss_index.ntotal == c["chunks"] == c["chunk_embeddings"] == 510`
  - `assert ret.chunk_count == ret._bm25.corpus_size == manifest["chunk_count"] == 510`
- **Deliberately Preserved Unchanged:**
  - `FULL_DB` (`data/gndec_full_6b3.db`) checks: `documents == 523`, `chunks == 637`.
  - `c["chat_sessions"] >= 10`, `c["chat_history"] >= 286`.
  - `test_stage_b7_all_departments_present()` (all 14 department sections verified).
  - `test_stage_b7_2_reconciled_profiles_and_historical_labels()` (faculty URLs, names, emails, `"HISTORICAL / UNVERIFIED"`).

---

## 6. Full Pytest Regression Results
- **Command:** `.\.venv\Scripts\python.exe -m pytest tests/test_stage_qwen3_punjabi_retrieval.py tests/test_stage_qwen5_punjabi_and_hygiene.py tests/test_qwen_embeddings.py tests/test_phase4b_retrieval.py tests/test_phase4b1_quality.py tests/test_phase5_1_improvements.py tests/test_phase5_rag_pipeline.py tests/test_phase5_3_ux_and_history.py tests/test_phase6a1_safeguards.py tests/test_phase6b3_cleanup.py tests/test_phase6d_whisper_and_multilingual.py tests/test_stage_b2_master_data.py tests/test_stage_b7_faculty.py -q`
- **Result:** **79 passed, 0 failed, 1 warning in 14.93s** (LangChain `ConversationBufferWindowMemory` deprecation warning in `backend/agent.py:112`).

---

## 7. Active SQLite, FAISS, BM25 & Manifest Counts (Verified Read-Only)

| Component | Verified Value |
|---|---:|
| SQLite `documents` | **360** |
| SQLite `chunks` | **510** |
| Stored `chunk_embeddings` | **510** |
| FAISS vectors (`ntotal`) | **510** |
| FAISS dimensions (`d`) | **1024** |
| BM25 corpus size | **510** |
| Manifest `chunk_count` | **510** |
| Newly indexed KB-2 chunks (`parent_doc_id LIKE 'kb2%'`) | **36** |

---

## 8. Original 474-Vector & Archived Metadata Preservation
- **Bitwise Equality (`np.array_equal`):** Verified `True` across all `474` original vectors (`0..473`) between `data/backups/pre_kb2_ingest_20261208_165308Z/phase4b_sample.faiss` and active `data/sample_index/phase4b_sample.faiss`.
- **Archived Sports Data:** `kb2a_sports_timings_charges_2017_legacy` retains `is_archived=1`, `recency_status='archived'`, `last_updated='2017-01-01'`.

---

## 9. Remaining Failures
- **None** across all 79 tests in the 13-file regression suite.
