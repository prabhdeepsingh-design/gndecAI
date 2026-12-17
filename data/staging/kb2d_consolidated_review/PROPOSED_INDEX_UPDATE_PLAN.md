# KB-2D Proposed Index-Update Plan

## 1. Quantitative Impact
- **Current Active State:** `337` documents / `474` chunks (`1024`-dim Qwen `phase4b_sample.faiss`)
- **Staged Additions:**
  - `KB-2A`: `10` docs / `12` chunks
  - `KB-2B`: `6` docs / `12` chunks
  - `KB-2C`: `7` docs / `12` chunks
  - **Total New:** `23` docs / `36` chunks (`~7,735` tokens → `3` Cloudflare Qwen API batches at `batch_size=16`)
- **Expected Post-Ingestion Totals:**
  - If all 23 retained: **`360` documents / `510` chunks** (`1024`-dim `phase4b_sample.faiss`)
  - If `kb2a_sports_timings_charges_2017_legacy` is excluded: **`359` documents / `509` chunks**

---

## 2. Document Inclusion, Exclusion & Revision Recommendations
1. **Retain (22 `current` documents):** All 22 current staged documents (`9` KB-2A, `6` KB-2B, `7` KB-2C) pass schema, PII, and conflict checks and fill verified gaps.
2. **Conditional Decision — `kb2a_sports_timings_charges_2017_legacy` (`1` chunk):**
   - **Option A (Recommended): Retain with `is_archived=True`, `recency_status="archived"`** — `HybridRetriever` applies `recency_mult=0.72` so 2026 facilities rank first, while users asking specifically about pool/gym charges get the transparent `© 2017 — verify current rates` disclaimer instead of a dead end.
   - **Option B: Exclude** — omit if strict 2026-only sports info is preferred.
3. **Optional Minor Revision:** Copy `academic_session` explicitly onto KB-2A/KB-2B JSON records if uniform metadata keys across all 23 docs are desired (no content change).

---

## 3. Safe Execution Sequence (To Run Only After Explicit Approval)
1. **Pre-Flight Backup:** Copy `data/gndec_assistant.db`, `data/sample_index/phase4b_sample.faiss`, and `data/sample_index/phase4b_sample_manifest.json` to a timestamped folder under `data/backups/pre_kb2_ingest_<timestamp>/` and record SHA-256 checksums.
2. **Staged Dry-Run:** Validate combined staging manifest (`23` docs / `36` chunks) against `SQLiteDocumentStore` backup copy (0 ID collisions).
3. **Incremental Qwen Embedding (`1024`-d):** Embed **only** the `36` new chunks via `CloudflareQwenEmbeddingProvider` (`@cf/qwen/qwen3-embedding-0.6b`, `dim=1024`, `batch_size=16`) — do **not** re-embed the existing `474` chunks.
4. **Atomic Bundle Update:** Upsert the `23` docs / `36` chunks into SQLite, append the `36` normalized `1024`-d vectors to `IndexFlatIP`, rebuild BM25/manifest, and verify `ntotal == 510` and `dim == 1024`.
5. **Post-Ingestion Verification:**
   - Run all `tests/test_stage_qwen3_punjabi_retrieval.py`, `tests/test_stage_qwen5_punjabi_and_hygiene.py`, `tests/test_qwen_embeddings.py`, and existing RAG regression tests.
   - Run the 10-topic `RETRIEVAL_TEST_PLAN.md` benchmark across English, Gurmukhi, and Roman Punjabi.
6. **Rollback Plan:** If any regression or mismatch occurs, stop backend, restore `gndec_assistant.db`, `phase4b_sample.faiss`, and `phase4b_sample_manifest.json` from `data/backups/pre_kb2_ingest_<timestamp>/`, verify SHA-256 checksums, and reset runtime retriever.
