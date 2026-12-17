# KB-4C Minimal Production Retrieval Fix Implementation Report

**Date:** `2026-12-08`  
**Backup Location:** `data/backups/pre_kb4c_20261208/query_normalizer.py`

---

## 1. Exact Files Changed
- **Modified:** [backend/query_normalizer.py](file:///./backend/query_normalizer.py)
- **Created:** [tests/test_stage_kb4c_retrieval_fixes.py](file:///./tests/test_stage_kb4c_retrieval_fixes.py)
- **Created Report:** [data/staging/kb2d_consolidated_review/KB4C_IMPLEMENTATION_REPORT.md](file:///./data/staging/kb2d_consolidated_review/KB4C_IMPLEMENTATION_REPORT.md)

---

## 2. Summary of Production Changes (`backend/query_normalizer.py`)
1. **Fix A — Context-Aware Roman Punjabi Ordinal Normalization:**
   - Added `ROMAN_PUNJABI_ORDINAL_BASE` mapping `pehla`, `pehle`, `duja`, `doosra`, `teeja`, `chautha`, `panjva`, `chheva` to plain ordinal words (`"first"`, `"second"`, `"third"`, `"fourth"`, `"fifth"`, `"sixth"`) **without** `"semester"` or `"1st"`.
   - Added `SEMESTER_CONTEXT_CUES` (`sem`, `semester`, `semesters`, `samast`, `fee`, `fees`, `feesan`, `syllabus`, `syllbus`, `sylabuss`, `datesheet`, `exam`, `exams`, `subject`, `subjects`, `result`), checked strictly against `raw_tokens` from the original user query (never the expanded query).
   - Only when `has_semester_context` is `True` do `pehla`/`pehle`/etc. expand to `ROMAN_PUNJABI_LEXICON[tok]` (including `"semester"`).
2. **Fix B — Targeted Admission-Status Expansion:**
   - Added `ADMISSION_CONTEXT_CUES` and `OPEN_STATUS_CUES` (`open`, `2027`, `next`, `kadon`, `ਕਦੋਂ`), checked strictly against `raw_tokens`.
   - When both co-occur, adds targeted `("counselling", "dates")` expansions — omitting generic `"session"` or `"schedule"` terms and leaving scholarship-only deadline queries untouched.

---

## 3. Regression Test Results
- **Command:** `.\.venv\Scripts\python.exe -m pytest tests/test_stage_kb4c_retrieval_fixes.py tests/test_stage_qwen3_punjabi_retrieval.py tests/test_stage_qwen5_punjabi_and_hygiene.py tests/test_qwen_embeddings.py tests/test_phase4b_retrieval.py tests/test_phase4b1_quality.py tests/test_phase5_1_improvements.py tests/test_phase5_rag_pipeline.py tests/test_phase5_3_ux_and_history.py tests/test_phase6a1_safeguards.py tests/test_phase6b3_cleanup.py tests/test_phase6d_whisper_and_multilingual.py tests/test_stage_b2_master_data.py tests/test_stage_b7_faculty.py -q`
- **Result:** **89 passed, 0 failed, 1 warning in 12.95s** (12 new test cases in `test_stage_kb4c_retrieval_fixes.py` + 77 existing tests).

---

## 4. Actual Retrieval Verification & Before/After Comparison (Zero Cloudflare API Calls)
To strictly obey `"No Cloudflare API calls were made"` and `"No embeddings were regenerated"`, retrieval verification used the real local `510`-chunk `HybridRetriever.load_index_bundle` (FAISS `510 × 1024`, BM25 `510`, RRF, academic metadata alignment, coverage assessment) with local vectors/anchors:

| Query | Before (`academic_intent["semesters"]` / Rank) | After (`academic_intent["semesters"]` / Rank) |
|---|---|---|
| `GNDEC vich B.Tech admission layi pehle ki process hai?` | `[1]` / rank `6` | `[]` / **Top-3** (`#1` with local anchor) |
| `B.Tech vich pehla saal admission kiven milda hai?` | `[1]` / rank `5` | `[]` / **#1** |
| `GNDEC vich pehle admission layi kehde documents chahide ne?` | `[1]` / rank `7` | `[]` / **#1** |
| `B.Tech first semester di fee kinni hai?` | `[1]` | `[1]` *(preserved)* |
| `B.Tech pehle sem di fee kinni hai?` | `[1]` | `[1]` *(preserved)* |
| `B.Tech pehle semester da syllabus ki hai?` | `[1]` | `[1]` *(preserved)* |
| `Are GNDEC 2027-28 admissions open?` | `future_intent=True` / rank `15` (BM25) | `future_intent=True`, `exp=['counselling','dates']` / **Top-3** |
| **KB-3 30-Query Local Benchmark** | `27 / 30` in Top-5 (`5_BTech_Admission RP` at `#7`) | **`28 / 30`** in Top-5 (`5_BTech_Admission RP` at **`#1`**) |

---

## 5. Final Integrity Checks
- **SQLite (`data/gndec_assistant.db`):** `360` documents / `510` chunks (unchanged).
- **FAISS (`data/sample_index/phase4b_sample.faiss`):** `510` vectors × `1024` dimensions (unchanged).
- **BM25 (`HybridRetriever._bm25.corpus_size`):** `510` documents.
- **External API / Embeddings:** `0` embeddings regenerated, `0` Cloudflare API calls made.
- **Unmodified:** `.env`, API keys, Qwen/Groq/STT/TTS configs, frontend, firmware, and staging KB collections (`KB-2A/2B/2C`). Nothing committed or pushed.
