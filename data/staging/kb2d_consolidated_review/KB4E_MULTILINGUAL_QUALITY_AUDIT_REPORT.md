# KB-4E — Multilingual Language Detection, Grounding & Answer Quality Audit Report

**Audit Date:** `2026-12-08`  
**Mode:** Read-only code inspection + isolated offline experiment (`0` production files modified, `0` Cloudflare API calls).

---

## 1. Exact Root Cause of Q14 (`ਪੰਜਾਬ ਪੋਸਟ ਮੈਟ੍ਰਿਕ ਸਕਾਲਰਸ਼ਿਪ ਲਈ ਕੌਣ ਯੋਗ ਹੈ?`)
1. `GURMUKHI_LEXICON["ਸਕਾਲਰਸ਼ਿਪ"]` (`backend/query_normalizer.py`) maps `"ਸਕਾਲਰਸ਼ਿਪ"` to `("scholarship", "pms", "tfw", "fee", "waiver")`. Including `"fee"`, `"tfw"`, `"waiver"` caused the fee table `kb2c_fees_bba_bca_bvoc_barch_bcom_leet_semesters_c0000` (`BM25 = 24.07`) to outrank `kb2b_pms_sc_punjab_gndec`.
2. `"ਪੰਜਾਬ"`, `"ਪੋਸਟ"`, `"ਮੈਟ੍ਰਿਕ"`, `"ਯੋਗ"` were missing from `GURMUKHI_LEXICON`, so fallback transliteration emitted `'pnjab'`, `'posat'`, `'maitrik'`, `'yog'` into `bm25_tokens` / `meaningful_q_tokens`.
3. This dropped semantic + lexical confidence in `HybridRetriever._assess_coverage()` below the Qwen threshold, causing an `insufficient_information` abstention before the LLM ran.

---

## 2. Exact Root Cause of Q19 (`ਕੀ GNDEC ਵਿੱਚ 2027–28 ਦੇ ਦਾਖਲੇ ਸ਼ੁਰੂ ਹੋ ਗਏ ਹਨ?`)
1. `"ਸ਼ੁਰੂ"` (`shuru` / open / start) was missing from `GURMUKHI_LEXICON` and `OPEN_STATUS_CUES`, and Gurmukhi auxiliary verbs (`"ਹੋ"`, `"ਗਏ"`) were missing from `GURMUKHI_STOPWORDS` / `BM25_STOPWORDS`.
2. Transliteration emitted `'shuroo'`, `'ho'`, `'ge'` alongside `'28'` (from `2027–28`), diluting `lexical_overlap` and Qwen dense similarity below `_assess_coverage()` thresholds and triggering pre-LLM abstention.

---

## 3. Exact Root Cause of Q20 (`GNDEC 2027-28 admission kadon start honge?`)
1. **Language Misdetection:** `kadon` and `honge` were absent from `ROMAN_PUNJABI_MARKERS` (`backend/query_normalizer.py`), so `_detect_language_profile()` classified Q20 as `"english"`.
2. **Verification Rejection:** The LLM answered in Roman Punjabi/Hinglish matching the user's phrasing, which produced low token overlap (`< 0.26`) against English retrieved chunks in `backend/rag/verification.py` (`verify()`, line `497`), causing a false-rejection fallback (`status = UNGROUNDED`).
3. **English Error Fallback:** `verify()` called `build_abstention_message(lang_profile, reason=...)` with `lang_profile="english"`, emitting the English verification-failure message.

---

## 4. Exact Root Cause of Q22 (`GNDEC hostel vich kehriyan facilities ne?`)
- Only `"vich"` matched `ROMAN_PUNJABI_MARKERS` (`roman_hits == 1`, while `"kehriyan"` and `"ne"` were missing from `ROMAN_PUNJABI_MARKERS`, and neither `"hostel"` nor `"facilities"` is in `ROMAN_PUNJABI_LEXICON`).
- `_detect_language_profile()` (`backend/query_normalizer.py:319-323`) therefore returned `"english"` instead of `"roman_punjabi"`, so `_language_instruction()` gave English instructions and the LLM replied in Hindi/Hinglish (`"mein"`, `"ke liye"`, `"aur"`).

---

## 5. Exact Cause of Q5 Truncation (`GNDEC ਵਿੱਚ B.Tech ਵਿੱਚ ਦਾਖਲਾ ਕਿਵੇਂ ਮਿਲਦਾ ਹੈ?`)
- `settings.llm_max_tokens` (`backend/config.py:418`) is **`1024`**.
- Q5 retrieved 5 dense chunks (`B.Tech First-Year`, `LEET`, `PG & Other UG`, `Admission Documents`, `Courses Offered`).
- Generating a comprehensive bulleted list of branches, quotas, steps, documents, and helplines in **Gurmukhi UTF-8** (~2.5–3× more BPE tokens per word than English) exhausted `1024` completion tokens mid-word (`...ਸੀਟਾਂ ਭ`), while `call_model_async_stream` (`backend/llm/llm.py:461-476`) yields tokens without inspecting `finish_reason == "length"`.

---

## 6. Exact Cause of Q11 Arithmetic Error (`B.Tech first semester di fee kinni hai?`)
- Retrieved sources cleanly stated both `₹67,929` (`IB26.pdf`) and `₹68,429` (`Fee_Structure.php`), plus `"Rs. 500 higher"` in `kb2c_fees_2026_27_brochure_master`.
- In `Q11`, the LLM attempted its own Roman Punjabi phrasing (`"1 k Rs. da farak hai"`) instead of copying `"Rs. 500"` directly, while `Q12` on the same records got `Rs. 500` right.
- `build_grounded_prompt()` has no rule forbidding unverified mental arithmetic differences across conflicting figures.

---

## 7. Verification Fallback Diagnosis (`backend/rag/verification.py`)
- Lines `322`, `348`, and `501` call `build_abstention_message(lang_profile, reason=...)`:
  - `build_abstention_message()` (`backend/rag/generation.py:25-60`) already supports `roman_punjabi`, `punjabi_gurmukhi`, `hindi`, and `english`.
  - However, `verification.py` never forwards `requested_lang` (if explicitly selected by the user), and whenever `_detect_language_profile()` misclassifies a Roman Punjabi query as `"english"` (as in `Q20`), `lang_profile` forces an English verification-failure message.

---

## 8. Relevant Functions & Source-Code Locations
- `backend/query_normalizer.py`: `GURMUKHI_LEXICON`, `GURMUKHI_STOPWORDS`, `ROMAN_PUNJABI_MARKERS`, `OPEN_STATUS_CUES`, `_detect_language_profile()` (lines `303–323`), `normalize_query_for_retrieval()`.
- `backend/hybrid_retriever.py`: `BM25_STOPWORDS` (lines `39–55`), `_assess_coverage()` (lines `770–860`).
- `backend/rag/generation.py`: `build_abstention_message()` (lines `25–60`), `_language_instruction()` (lines `63–105`), `build_grounded_prompt()` (lines `140–275`).
- `backend/rag/verification.py`: `verify()` (lines `305–534`, esp. `486–517`).
- `backend/config.py`: `llm_max_tokens = 1024` (line `418`).

---

## 9. Existing vs. Isolated Candidate Experiment Results (Zero API Calls)
Executed in `scratch/kb4e_experiment/run_kb4e_audit.py` and `test_kb4e_candidates.py` across all 23 KB-4D queries:
- **Language Detection Accuracy:** Improved from `21/23` (`Q20`, `Q22` misclassified as `english`) → **`23/23`** (`Q20` and `Q22` detected as `roman_punjabi`).
- **English False-Positive Check (`NEW_MARKERS`):** `0` false-positive marker hits across all 6 English test queries (`"Who is the principal..."`, `"What are the library timings..."`, `"Are GNDEC 2027-28 admissions open?"`, etc.).
- **Q14 (`ਪੰਜਾਬ ਪੋਸਟ ਮੈਟ੍ਰਿਕ...`):** Top BM25 moved from fee table `kb2c_fees_*` (`24.07`) → `doc_0b7ef4b72fcf_c0001` (`32.69`, `overlap = 0.583`).
- **Q19 (`ਕੀ GNDEC ਵਿੱਚ 2027–28...`):** BM25 score improved (`32.0 → 44.01`, `overlap = 0.455`).
- **Roman Punjabi Fallback Sample:** `build_abstention_message("roman_punjabi")` outputs natural Roman Punjabi instead of English.

---

## 10. Regression Risks
1. **Adding `"ne"` to `ROMAN_PUNJABI_MARKERS`:** Risk is negligible in English (`"ne"` is not a standard English word, `0` hits in tests), though uppercase `"NE"` (North-East) if lowercased could hit 1 marker; `roman_hits >= 2` threshold protects single-token accidents.
2. **Narrowing `GURMUKHI_LEXICON["ਸਕਾਲਰਸ਼ਿਪ"]`:** Removing `"fee"`, `"tfw"`, `"waiver"` prevents fee tables from beating scholarship docs; verify `"ਸਕਾਲਰਸ਼ਿਪ"` still retrieves TFW/PMS docs cleanly via `"scholarship"` + `"pms"`.
3. **Gurmukhi Conciseness vs Completeness (`Q5`):** A conciseness rule must keep essential facts (JEE Main, quotas, helplines) while trimming verbose repetition so output completes well under `1024` tokens (or modestly raise `llm_max_tokens` to `1400` if needed).

---

## 11. Recommended Minimal Production Changes (For Future Approval)
1. **`backend/query_normalizer.py`:**
   - Add `"ਪੰਜਾਬ": ("punjab",)`, `"ਪੋਸਟ": ("post",)`, `"ਮੈਟ੍ਰਿਕ": ("matric", "pms")`, `"ਯੋਗ": ("eligible", "eligibility")`, `"ਸ਼ੁਰੂ": ("open", "start")`, `"ਆਮਦਨ": ("income",)` to `GURMUKHI_LEXICON`, and narrow `"ਸਕਾਲਰਸ਼ਿਪ"` to `("scholarship", "pms")`.
   - Add `"ਹੋ"`, `"ਗਏ"`, `"ਗਈ"`, `"ਰਹੇ"`, `"ਸੀ"`, `"ਹੋਣਗੇ"`, `"ਹੋਵੇਗਾ"` to `GURMUKHI_STOPWORDS` (and `"ਸ਼ੁਰੂ"` to `OPEN_STATUS_CUES`).
   - Add `"kadon"`, `"kado"`, `"honge"`, `"hoga"`, `"kehriyan"`, `"ne"`, `"shuru"` to `ROMAN_PUNJABI_MARKERS`.
2. **`backend/hybrid_retriever.py`:**
   - Mirror those Gurmukhi auxiliaries in `BM25_STOPWORDS`.
3. **`backend/rag/generation.py` & `backend/rag/verification.py`:**
   - Add a concise Gurmukhi formatting instruction (~6–8 concise bullets) so `pa-IN` responses finish cleanly without mid-word truncation.
   - Add a numerical comparison rule: quote conflicting figures verbatim and state differences **only** if explicitly written in context (never do unverified mental arithmetic).
   - Forward `requested_lang` to `build_abstention_message()` in `verification.py`.

---

## 12. Files Inspected & Temporary Files Created
- **Inspected (Unmodified):** `backend/query_normalizer.py`, `backend/hybrid_retriever.py`, `backend/rag/generation.py`, `backend/rag/verification.py`, `backend/config.py`, `backend/llm/llm.py`.
- **Temporary Scratch Files (Outside Repo):**
  - `<workspace>
  - `<workspace>
- **Created Audit Report:** `data/staging/kb2d_consolidated_review/KB4E_MULTILINGUAL_QUALITY_AUDIT_REPORT.md`
