# KB-2D Consolidated Audit Report

**Audit Date:** `2026-12-08`  
**Scope:** Read-only cross-collection review of `KB-2A` (`data/staging/kb2a_facilities/`), `KB-2B` (`data/staging/kb2b_scholarships/`), and `KB-2C` (`data/staging/kb2c_admissions_fees/`) against the active Qwen RAG system (`data/gndec_assistant.db` + `data/sample_index/phase4b_sample.faiss`).

---

## 1. Executive Summary & Readiness Verdict

- **Active System Baseline (Verified Untouched):**
  - SQLite DB: `337` documents / `474` chunks
  - FAISS Index: `474` vectors / `1024` dimensions (`@cf/qwen/qwen3-embedding-0.6b`)
- **Staged Additions Audited:**
  - **KB-2A (Facilities):** `10` documents → `12` chunks
  - **KB-2B (Scholarships):** `6` documents → `12` chunks
  - **KB-2C (Admissions & Fees):** `7` documents (`4` Admissions + `3` Fees) → `12` chunks
  - **Total Staged:** **`23` documents → `36` validated chunks** (`~7,735` estimated tokens, `3` embedding batches at `batch_size=16`)
- **Validation Status (`chunk_records` + `validate_chunks`):**
  - `ok: True`, `validation_errors: 0`, `pii_flags: 0`, `duplicate_doc_ids: 0`.

### Readiness Recommendation
**READY FOR SEPARATELY APPROVED INCREMENTAL INDEXING** (with explicit recommendation on whether to retain `kb2a_sports_timings_charges_2017_legacy` as `archived` or exclude it, and optional addition of `academic_session` to KB-2A/KB-2B metadata).

---

## 2. Key Cross-Collection Findings
1. **Zero `doc_id` collisions** and **zero high-overlap duplicates** (`Jaccard >= 0.30`) between the 23 staged documents and the 337 active DB documents.
2. **All major official conflicts are transparently preserved** rather than silently overwritten (`IB26.pdf` vs `Fee_Structure.php` Rs. 500 difference; `IB26.pdf` vs `library.gndec.ac.in` library hours; `2025-26` vs `2026-27` PMS portals; `IB26.pdf` vs ERP SHDF amount; `2017` vs `2026` Sports data).
3. **Temporal safety:** `2026` admission/PMS deadlines (`25.09.2026`, June–Aug 2026) are marked historical as of `2026-12-08`; `2027-28` dates are explicitly flagged as unverified.
4. **Companion Reports:**
   - [CROSS_COLLECTION_DUPLICATE_REPORT.md](./CROSS_COLLECTION_DUPLICATE_REPORT.md)
   - [CROSS_COLLECTION_CONFLICT_REPORT.md](./CROSS_COLLECTION_CONFLICT_REPORT.md)
   - [DOCUMENT_QUALITY_REPORT.md](./DOCUMENT_QUALITY_REPORT.md)
   - [RETRIEVAL_TEST_PLAN.md](./RETRIEVAL_TEST_PLAN.md)
   - [PROPOSED_INDEX_UPDATE_PLAN.md](./PROPOSED_INDEX_UPDATE_PLAN.md)
