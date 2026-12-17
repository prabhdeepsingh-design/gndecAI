# KB-4D — Real Application Multilingual End-to-End Verification Report

**Test Date:** `2026-12-08`  
**Frontend URL:** `http://127.0.0.1:5173` (Language selector: `Automatic`, sequential execution with `~2.5s` pacing)  
**Backend URL:** `http://127.0.0.1:8000` (`/api/ask_stream`, restarted prior to testing so KB-4C `backend/query_normalizer.py` changes were live)  
**Browser Recording:** `<workspace>

---

## 1. Pre-Test Integrity Checks
- **SQLite (`data/gndec_assistant.db`):** `360` documents / `510` chunks.
- **FAISS (`data/sample_index/phase4b_sample.faiss`):** `510` vectors × `1024` dimensions.
- **BM25 Corpus:** `510` chunks.
- **Embedding Provider:** Cloudflare Workers AI (`@cf/qwen/qwen3-embedding-0.6b`, `1024` dims).
- **LLM Config:** `GROQ` (`qwen/qwen3.8-27b`, `allow_local_models=false`).
- **KB-4C Present:** Verified `ROMAN_PUNJABI_ORDINAL_BASE` active.
- **Services Status:** Both Vite (`5173`) and FastAPI (`8000`) returned `HTTP 200 OK`.

---

## 2. Results for All 23 Sequential Browser Queries

| # | Query | Lang Detected | Time (s) | SourceCards | Supported & Grounded? | Status |
|---|---|---|---:|---:|---|---|
| **1** | Who is the principal of GNDEC? | `english` | ~3.16 | 5 (`[1]` clicked → opened `node/6` cleanly) | Yes (`Dr. Sehijpal Singh`) | **FULL PASS** |
| **2** | GNDEC ਦੇ ਮੌਜੂਦਾ ਪ੍ਰਿੰਸੀਪਲ ਕੌਣ ਹਨ? | `mixed_gurmukhi_english` | ~3.07 | 5 (`verified_facts.json` #2) | Yes (`ਡਾ. ਸੇਹਿਜਪਾਲ ਸਿੰਘ`, respectful `ਹਨ`) | **FULL PASS** |
| **3** | GNDEC da principal kaun hai? | `roman_punjabi` | ~3.08 | 5 (`verified_facts.json` #1) | Yes (minor `"Unki"`/`"Unka"` phrasing) | **FULL PASS** |
| **4** | What is the admission process for B.Tech first year at GNDEC? | `english` | ~3.05 | 4 (`admission_process.json`) | Yes (June–Aug 2026 marked historical) | **FULL PASS** |
| **5** | GNDEC ਵਿੱਚ B.Tech ਵਿੱਚ ਦਾਖਲਾ ਕਿਵੇਂ ਮਿਲਦਾ ਹੈ? | `mixed_gurmukhi_english` | ~3.05 | 5 (`admission_process.json` #1–4) | Yes, **but answer cut off mid-word** (`...ਸੀਟਾਂ ਭ`) | **PARTIAL PASS** |
| **6** | GNDEC vich B.Tech admission layi pehle ki process hai? | `roman_punjabi` | ~3.06 | 4 (`admission_process.json`) | Yes (KB-4C fixed `pehle` — no fee hijack!) | **FULL PASS** |
| **7** | What is the eligibility for B.Tech lateral entry through LEET? | `english` | ~3.60 | 5 (`LEET` #1) | Yes (Diploma/B.Sc. Maths 45%/40%) | **FULL PASS** |
| **8** | B.Tech LEET ਰਾਹੀਂ ਦਾਖਲੇ ਲਈ ਕੀ ਯੋਗਤਾ ਹੈ? | `mixed_gurmukhi_english` | ~3.56 | 3 (`LEET` #1) | Yes (clean Gurmukhi) | **FULL PASS** |
| **9** | B.Tech LEET admission layi kinne marks chahide ne? | `roman_punjabi` | ~3.54 | 4 (`LEET` #1) | Yes (clean Roman Punjabi) | **FULL PASS** |
| **10** | What is the B.Tech first-semester fee for 2026–27? | `english` | ~3.59 | 4 (`IB26` #1, `Fee_Structure` #2) | Yes (`₹67,929` vs `₹68,429`, `₹500` diff) | **FULL PASS** |
| **11** | B.Tech first semester di fee kinni hai? | `roman_punjabi` | ~3.57 | 4 (`Fee_Structure` #1, `IB26` #2) | Figures accurate (`67,929`/`68,429`), **misstated diff as `"1 k Rs."`** | **PARTIAL PASS** |
| **12** | B.Tech pehle sem di fee kinni hai? | `roman_punjabi` | ~3.57 | 4 (`IB26` #1) | Yes (`67,929` vs `68,429`, `Rs. 500` diff) | **FULL PASS** |
| **13** | What is the Punjab Post-Matric Scholarship eligibility for SC students? | `english` | ~3.63 | 4 (`Rev PMS 2026-27.pdf` #1) | Yes (SC Punjab, `<= Rs. 2.50 lakh`) | **FULL PASS** |
| **14** | ਪੰਜਾਬ ਪੋਸਟ ਮੈਟ੍ਰਿਕ ਸਕਾਲਰਸ਼ਿਪ ਲਈ ਕੌਣ ਯੋਗ ਹੈ? | `punjabi_gurmukhi` | ~3.56 | **0** | Returned Gurmukhi insufficient-info fallback | **FAIL** |
| **15** | PMS scholarship layi family income kinni honi chahidi hai? | `roman_punjabi` | ~3.56 | 4 (`[1]` clicked → opened `Rev PMS 2026-27.pdf` cleanly) | Yes (`2.50 lakh`) | **FULL PASS** |
| **16** | What are the GNDEC admission and PMS scholarship deadlines? | `english` | ~3.56 | 4 (`PMS` #1–3) | Yes (`25 Sept 2026` PMS, no admission deadline) | **FULL PASS** |
| **17** | GNDEC admission ate PMS scholarship di last date ki hai? | `roman_punjabi` | ~3.58 | 3 (`PMS` #1–3) | Yes (`25 Sept 2026` noted as already passed) | **FULL PASS** |
| **18** | Are GNDEC 2027–28 admissions open? | `english` | ~3.58 | 4 (`admission_process.json`) | Yes (2026 historical, 2027–28 unverified) | **FULL PASS** |
| **19** | ਕੀ GNDEC ਵਿੱਚ 2027–28 ਦੇ ਦਾਖਲੇ ਸ਼ੁਰੂ ਹੋ ਗਏ ਹਨ? | `mixed_gurmukhi_english` | ~3.55 | **0** | Returned Gurmukhi insufficient-info fallback | **FAIL** |
| **20** | GNDEC 2027-28 admission kadon start honge? | `english` *(misdetected)* | ~3.54 | **0** | Triggered English factual-verification failure fallback | **FAIL** |
| **21** | What facilities are available in GNDEC hostels? | `english` | ~3.66 | 5 (`IB26` Hostels #1) | Yes (4 hostels, Wi-Fi, washing machines, etc.) | **FULL PASS** |
| **22** | GNDEC hostel vich kehriyan facilities ne? | `english` *(misdetected)* | ~3.56 | 4 (`IB26` Hostels #1) | Facts accurate, **but answered in Hindi/Hinglish** (`mein`, `ke liye`, `aur`) | **PARTIAL PASS** |
| **23** | GNDEC library timings ki han? | `roman_punjabi` | ~3.56 | 5 (`Library Conflict` #1) | Yes (`8–8` / `9–5` vs `7:30–6` / `10–4` preserved) | **FULL PASS** |

---

## 3. Source-Card Verification
- In-domain rendered answers (`20 / 23`) displayed `3–5` accurate SourceCards matching the retrieved `verified_facts.json`, `admission_process.json`, and `fee_structures.json` records.
- Interactive click tests confirmed `[1]` on Query 1 (`www.gndec.ac.in/?q=node%2F6`) and `[1]` on Query 15 (`Rev PMS 2026-27.pdf`) opened cleanly in new browser tabs.
- Failed/abstained queries (`Q14`, `Q19`, `Q20`) rendered `0` SourceCards as expected.

---

## 4. Language, Historical/Future Date & Faculty Accuracy
- **Historical & Future Dates:** `Q4`, `Q6`, `Q16`, `Q17`, and `Q18` accurately preserved June–Aug 2026 admission dates and `25 September 2026` PMS hard-copy deadline as **historical**, and `Q18` explicitly stated `2027–28` dates are not yet verified without inventing opening dates.
- **Fees (`General` / `PMS` / `TFW` / `Hostel`):** Distinct and accurate on `Q10`, `Q12`, `Q13`, `Q15`, with `Q11` making one arithmetic phrasing slip (`"1 k Rs."` instead of `Rs. 500`).
- **Faculty Hygiene (`Q1–Q3`):** No employee IDs (`10039`), appointment dates (`28.09.1992`), or internal status tags (`CONFIRMED_CURRENT`) leaked into Principal answers.
- **Punjabi Quality:** Gurmukhi (`Q2`, `Q8`) and Roman Punjabi (`Q6`, `Q9`, `Q12`, `Q15`, `Q17`, `Q23`) were natural and respectful (`ਹਨ` / `han`), except Hindi-like pronouns in `Q3` (`Unki`/`Unka`), Hinglish in `Q22`, and mid-word truncation in `Q5`.

---

## 5. Latency & API Errors
- **HTTP / API / SSE Errors:** **0** (`23 / 23` returned `HTTP 200 OK`, `0` Groq `429` rate limits under sequential `~2.5s` pacing).
- **End-to-End UI Latency:** Consistent `~3.05s – 3.66s` per query.

---

## 6. Failure & Partial-Pass Classification

| Query | Outcome | Primary Classification | Root Cause Summary (Observed) |
|---|---|---|---|
| **Q14** | Fail | `Query normalization` + `Retrieval/ranking` | `"ਪੰਜਾਬ"`, `"ਯੋਗ"`, `"ਪੋਸਟ"`, `"ਮੈਟ੍ਰਿਕ"` lacked lexicon mappings and transliterated to `'pnjab'`, `'yog'`, `'posat'`, `'maitrik'`, reducing lexical overlap below Qwen coverage threshold. |
| **Q19** | Fail | `Query normalization` + `Retrieval/ranking` | `"ਸ਼ੁਰੂ"`, `"ਹੋ"`, `"ਗਏ"` transliterated to `'shuroo'`, `'ho'`, `'ge'` (not in `GURMUKHI_STOPWORDS`), diluting lexical overlap on `2027–28` Gurmukhi query below Qwen coverage threshold. |
| **Q20** | Fail | `LLM grounding` + `Query normalization` | `lang_profile` detected `english` (`kadon`/`honge` missing from `ROMAN_PUNJABI_MARKERS`), and `verification.verify()` rejected the generated answer, emitting an English error fallback. |
| **Q5** | Partial | `LLM grounding` / `External API` | `llm_max_tokens=1024` (Gurmukhi UTF-8 tokenization overhead) truncated a long bulleted answer mid-word (`...ਸੀਟਾਂ ਭ`). |
| **Q11** | Partial | `LLM grounding` | Arithmetic phrasing error (`"1 k Rs. da farak"`) despite retrieving both `67,929` and `68,429`. |
| **Q22** | Partial | `Query normalization` + `Punjabi language quality` | `lang_profile` detected `english` (`kehriyan`/`ne` missing from `ROMAN_PUNJABI_MARKERS`), causing Hinglish/Hindi response (`ke liye`, `aur`). |

---

## 7. Overall Pass Rate Summary
- **Full Pass:** **`17 / 23`** (`73.9%`)
- **Partial Pass:** **`3 / 23`** (`13.0%` — `Q5`, `Q11`, `Q22`)
- **Fail:** **`3 / 23`** (`13.0%` — `Q14`, `Q19`, `Q20`)
- **Functional Success (In-Domain Answer Rendered with Grounded Sources):** **`20 / 23`** (`87.0%`), **`0` HTTP/429 errors**, **`0` fabricated 2027–28 dates**.

---

## 8. Recommended Minimal Next Steps (Not Implemented Here)
1. **Gurmukhi Scholarship/Admission Lexicon & Stopwords (`backend/query_normalizer.py` & `backend/hybrid_retriever.py`):** Add `"ਪੰਜਾਬ": ("punjab",)`, `"ਪੋਸਟ": ("post",)`, `"ਮੈਟ੍ਰਿਕ": ("matric", "pms")`, `"ਯੋਗ": ("eligible", "eligibility")`, `"ਸ਼ੁਰੂ": ("open", "start")`, and Gurmukhi auxiliary verbs (`"ਹੋ"`, `"ਗਏ"`, `"ਗਈ"`, `"ਰਹੇ"`) to `GURMUKHI_STOPWORDS` / `BM25_STOPWORDS`.
2. **Roman Punjabi Markers (`backend/query_normalizer.py`):** Add `"kadon"`, `"honge"`, `"kehriyan"`, `"ne"`, `"hoga"`, `"shuru"` to `ROMAN_PUNJABI_MARKERS` so `Q20` and `Q22` classify as `roman_punjabi` rather than `english`.
3. **Gurmukhi Conciseness / Token Headroom (`backend/rag/generation.py`):** Instruct Gurmukhi (`pa-IN`) responses to stay concise (~6–8 bullets max) so long answers (`Q5`) do not truncate at `llm_max_tokens`.
4. **Verification Fallback Localization (`backend/rag/verification.py`):** Ensure verification-failure abstentions (`Q20`) honor Roman Punjabi / Gurmukhi rather than falling back to English.
