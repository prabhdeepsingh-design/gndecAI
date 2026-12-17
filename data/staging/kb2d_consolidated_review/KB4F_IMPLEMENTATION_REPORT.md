# KB-4F — Minimal Production Fixes & Regression Report

**Date:** 2026-12-08  
**Based on:** KB-4E audit (`KB4E_MULTILINGUAL_QUALITY_AUDIT_REPORT.md`)  
**Status:** Implemented & locally verified (live application/browser/LLM verification pending)

---

## 1. Pre-Change Backup & Baseline Integrity

All four modified production files were backed up prior to editing into:
- `data/backups/pre_kb4f_20261208_230627/`

| File | Original SHA-256 | Post-KB-4F SHA-256 |
|---|---|---|
| `backend/query_normalizer.py` | `CFCE4DCF338114A0F5C2F88265BCA45AE7EF2177F8F41C3939B27A3803F2ED6B` | `BBA1FC8395937CC886D523F2231C8A194746BE637642E9AC3432045FFA763D8B` |
| `backend/hybrid_retriever.py` | `3795CA659953BF8DF7687448C0A59AB62B76CA3E1D5B0BF22801BF6294CB5DA2` | `4BB82106C9E76FDCB2EDB693DF45A0DA0EF7CEFB09F9CB1B0C94B83D133DA5A5` |
| `backend/rag/generation.py` | `F7E5D741B67977DF992AD7469225F0F71D48BF9897D76FFC796818F98987596A` | `BB385DE996F7FC12078EEC5733A43ED56928A6A28D10810FF60B30B3848E5C6A` |
| `backend/rag/verification.py` | `60F06BDD208FE05535E6B63F2439DED2B3C73AAE9C466C60AECA3D6C090AC9CF` | `E6EA6574B2EB89AED7662F9D8C8D0B269AD5D61150EBEF2A27F24E232746326D` |

### Active Index & Model Baseline (Unchanged)
- **SQLite (`data/gndec_assistant.db`):** `360` documents, `510` chunks, `510` chunk embeddings
- **FAISS (`data/sample_index/phase4b_sample.faiss`):** `510` vectors × `1024` dimensions
- **Manifest (`data/sample_index/phase4b_sample_manifest.json`):** `510` chunk IDs
- **Embedding config:** `embedding_provider=cloudflare`, `cloudflare_embedding_model=@cf/qwen/qwen3-embedding-0.6b`, `cloudflare_embedding_dimension=1024`
- **LLM config:** `groq_model=qwen/qwen3.8-27b`, `llm_max_tokens=1024`

---

## 2. Implemented Fixes

1. **Gurmukhi Scholarship & Admission Normalization (`backend/query_normalizer.py`)**
   - Narrowed `GURMUKHI_LEXICON["ਸਕਾਲਰਸ਼ਿਪ"]` from `("scholarship", "pms", "tfw", "fee", "waiver")` to `("scholarship", "pms")`.
   - Added Gurmukhi mappings: `ਪੰਜਾਬ` → `("punjab",)`, `ਪੋਸਟ` → `("post",)`, `ਮੈਟ੍ਰਿਕ` → `("matric", "pms")`, `ਯੋਗ` → `("eligible", "eligibility")`, `ਸ਼ੁਰੂ` → `("open", "start")`, `ਆਮਦਨ` → `("income",)`.
   - Added `"ਸ਼ੁਰੂ"` to `OPEN_STATUS_CUES`.

2. **Gurmukhi Auxiliary Stopwords (`backend/query_normalizer.py`, `backend/hybrid_retriever.py`)**
   - Added `("ਹੋ", "ਗਏ", "ਗਈ", "ਰਹੇ", "ਸੀ", "ਹੋਣਗੇ", "ਹੋਵੇਗਾ")` to both `GURMUKHI_STOPWORDS` and `BM25_STOPWORDS`.

3. **Roman Punjabi Marker Expansion (`backend/query_normalizer.py`)**
   - Added `kadon`, `kado`, `honge`, `hoga`, `kehriyan`, `ne`, `shuru` to `ROMAN_PUNJABI_MARKERS` while preserving KB-4C `ROMAN_PUNJABI_ORDINAL_BASE`, `SEMESTER_CONTEXT_CUES`, and English false-positive protection.

4. **Concise Gurmukhi Answer Rule (`backend/rag/generation.py`)**
   - Updated `_language_instruction()` for `pa-IN` / `punjabi_gurmukhi` and `mixed_gurmukhi_english` to instruct concise answers (~6–8 short bullet points preserving essential facts, quotas, deadlines, portals, and helplines, finishing with a complete sentence) without changing `llm_max_tokens=1024`.

5. **Strict Numerical & Comparison Grounding (`backend/rag/generation.py`)**
   - Added rule `6. NUMERICAL & COMPARISON GROUNDING` in `build_grounded_prompt()` requiring verbatim amounts/percentages/dates/quotas with sources/years, and forbidding mental arithmetic, rounding, or hardcoded figures.

6. **Verification Fallback Language Alignment (`backend/rag/generation.py`, `backend/rag/verification.py`)**
   - Propagated `requested_language` via `GenerationOutput.metadata` (also included in `p_meta`).
   - Added `_resolve_requested_lang()` in `backend/rag/verification.py` and passed `requested_lang` into all three `build_abstention_message(...)` calls in `verify()` while keeping caller signatures, overlap thresholds, and factual rejection intact.

---

## 3. Regression Test Results (Offline, Zero External API Calls)

- **Targeted KB-4F + KB-4C suite (`pytest tests/test_stage_kb4f_multilingual_quality.py tests/test_stage_kb4c_retrieval_fixes.py -v`):**
  - **16 passed, 0 failed** in `1.70s`.
- **15-file offline regression suite (`tests/test_stage_*.py` + `tests/test_phase4*.py` + `tests/test_phase5*.py` + `tests/test_phase6*.py`):**
  - **92 passed, 1 failed** in `40.77s`.
  - The single failure (`tests/test_stage2_voice_and_tts.py::test_tts_auth_sanitization_pcm_to_wav_cache_and_key_failover`) is unrelated to KB-4F: its key-failover assertion expects `AIza_dummy_secondary_key_654321` whereas `.env` supplies a real secondary TTS key.
  - All 92 RAG, retrieval, multilingual, Gurmukhi/Roman Punjabi normalization, prompt grounding, and verification tests passed.

---

## 4. Pending Live Verification

Per KB-4F scope, no live Cloudflare embedding calls, live Groq/Gemini LLM calls, or live browser E2E runs were executed in this stage. Live application verification remains pending.
