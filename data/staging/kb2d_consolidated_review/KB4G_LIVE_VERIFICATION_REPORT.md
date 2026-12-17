# KB-4G — Controlled Live Application Verification Report

**Date:** 2026-12-08  
**Mode:** Live browser/application verification (`http://localhost:5173` -> `http://127.0.0.1:8000`)  
**Language Mode:** Automatic (`lang=auto`)  
**Session:** Clean guest browser session (`session_id=1796751801553`)

---

## 1. Pre-Test Integrity Checks & Backend Restart

- **Backend Health (`GET /health`):** `200 OK` (`status=ok`, `llm_provider=GROQ`, `groq_model=qwen/qwen3.8-27b`)
- **Frontend (`GET http://127.0.0.1:5173/`):** `200 OK` (Vite dev server `task-3779`)
- **SQLite (`data/gndec_assistant.db`):** `360` documents, `510` chunks, `510` chunk embeddings
- **FAISS (`data/sample_index/phase4b_sample.faiss`):** `510` vectors × `1024` dimensions
- **Manifest (`data/sample_index/phase4b_sample_manifest.json`):** `510` chunk IDs
- **Embedding Config:** `cloudflare`, `@cf/qwen/qwen3-embedding-0.6b`, `1024` dim
- **LLM Config:** `GROQ`, `qwen/qwen3.8-27b`, `llm_max_tokens=1024`
- **Backend Restart:** With user approval, stopped pre-KB-4F Uvicorn process (`task-4343`) and started `task-4496` (`uvicorn backend.app:app --host 0.0.0.0 --port 8000`) so KB-4F changes in `backend/query_normalizer.py`, `backend/hybrid_retriever.py`, `backend/rag/generation.py`, and `backend/rag/verification.py` were active in memory (`Loaded sample HybridRetriever from bundle (510 chunks, dim=1024)`).

---

## 2. Summary of Live Results (13 Queries)

- **Section 3 (Six Previously Affected Queries — `Q14`, `Q19`, `Q20`, `Q22`, `Q5`, `Q11`):** **6 PASS, 0 PARTIAL, 0 FAIL**
- **Section 4 (Seven Language Regression Checks — `R1`–`R7`):** **6 PASS, 1 PARTIAL, 0 FAIL**
- **Overall KB-4G (13 Queries):** **12 PASS, 1 PARTIAL, 0 FAIL (`13/13` functional answers)**
- **HTTP / API Errors:** `0` user-facing errors (`13/13` `/api/ask_stream` returned `HTTP 200`, `status=grounded`).
- **Upstream Groq Rate-Limit Telemetry:** `qwen/qwen3.8-27b` hit two transient upstream `429 Too Many Requests` errors (at `Q20` and `R6`) and automatically failed over to `GROQ/openai/gpt-oss-120b` with 60s cooldown, returning grounded HTTP 200 responses.
- **Truncation:** `0` truncated responses across all 13 queries.
- **Source Cards:** All source cards rendered cleanly across all 13 queries.
- **Note on Metrics:** Backend INFO logs do not emit per-query BM25/dense scores or `language_profile`; `language_profile` values below were verified offline via `normalize_query_for_retrieval()`, while verification status, model used, and failover state were read directly from `task-4496.log`.

---

## 3. Detailed Results — Six Previously Affected Queries

| ID | Query | `language_profile` (normalizer) | Model Used (Log) | Verification (Log) | Time | Classification |
|---|---|---|---|---|---|---|
| Q14 | ਪੰਜਾਬ ਪੋਸਟ ਮੈਟ੍ਰਿਕ ਸਕਾਲਰਸ਼ਿਪ ਲਈ ਕੌਣ ਯੋਗ ਹੈ? | `punjabi_gurmukhi` | `qwen/qwen3.8-27b` | `grounded` | ~2.04s | **PASS** |
| Q19 | ਕੀ GNDEC ਵਿੱਚ 2027–28 ਦੇ ਦਾਖਲੇ ਸ਼ੁਰੂ ਹੋ ਗਏ ਹਨ? | `mixed_gurmukhi_english` | `qwen/qwen3.8-27b` | `grounded` | ~2.54s | **PASS** |
| Q20 | GNDEC 2027-28 admission kadon start honge? | `mixed_roman_punjabi_english` | `openai/gpt-oss-120b` (failover) | `grounded` | ~2.57s | **PASS** |
| Q22 | GNDEC hostel vich kehriyan facilities ne? | `roman_punjabi` | `openai/gpt-oss-120b` (failover) | `grounded` | ~2.54s | **PASS** |
| Q5 | GNDEC ਵਿੱਚ B.Tech ਵਿੱਚ ਦਾਖਲਾ ਕਿਵੇਂ ਮਿਲਦਾ ਹੈ? | `mixed_gurmukhi_english` | `openai/gpt-oss-120b` (failover) | `grounded` | ~2.56s | **PASS** |
| Q11 | B.Tech first semester di fee kinni hai? | `roman_punjabi` | `openai/gpt-oss-120b` (failover) | `grounded` | ~2.63s | **PASS** |

### Per-Query Notes (Section 3)
1. **Q14 (`PASS`):** Gurmukhi response; `[1] verified_facts.json` (PMS) ranked #1; accurately states SC Punjab residency and `2.50 ਲੱਖ` annual family income limit; no BBA/BCA fee table dominating. *(Minor LLM inline typo: wrote `verified_factors.json` in 4 inline tags while `[1]` source card is `verified_facts.json`.)*
2. **Q19 (`PASS`):** Complete Gurmukhi response; retrieved `admission_process.json` records (`PG & Other UG`, `B.Tech LEET`, `BCA`, `Admission Documents`); explicitly states 2027–28 admission start is not confirmed and avoids inventing dates.
3. **Q20 (`PASS`):** Detected `mixed_roman_punjabi_english`; natural Roman Punjabi response; cites `[2]` (`B.Tech First-Year Admissions`), notes June–August 2026 schedule is historical and 2027–28 dates are unverified.
4. **Q22 (`PASS`):** Detected `roman_punjabi`; natural Roman Punjabi response covering all 4 hostels and grounded amenities from `[1]` (`Hostels`); no Hindi/Hinglish fallback.
5. **Q5 (`PASS`):** Complete, non-truncated Gurmukhi bulleted response covering JEE Main, 10+2 PCM, 85% Punjab quota (70% rural / 30% urban), 50% Sikh minority (SRE), 15% All-India, 5% TFW (`< ₹8 ਲੱਖ`), IKGPTU + GNDEC Spot/Direct counselling, and required documents; `[1]` `B.Tech First-Year Admissions` ranked #1.
6. **Q11 (`PASS`):** Natural Roman Punjabi response; explicitly distinguishes both published figures (`IB26.pdf` -> `Rs. 67,929` vs undated `Fee_Structure.php` / `fee_structures.json` -> `Rs. 68,429`) without inventing or misstating a ₹500 difference.

---

## 4. Detailed Results — Seven Language Regression Checks

| ID | Query | `language_profile` (normalizer) | Model Used (Log) | Verification (Log) | Time | Classification |
|---|---|---|---|---|---|---|
| R1 | Who is the principal of GNDEC? | `english` | `qwen/qwen3.8-27b` | `grounded` | ~2.57s | **PASS** |
| R2 | GNDEC ਦਾ ਪ੍ਰਿੰਸੀਪਲ ਕੌਣ ਹੈ? | `mixed_gurmukhi_english` | `qwen/qwen3.8-27b` | `grounded` | ~2.56s | **PASS** |
| R3 | GNDEC da principal kaun hai? | `roman_punjabi` | `qwen/qwen3.8-27b` | `grounded` | ~2.56s | **PARTIAL** |
| R4 | What are the library timings? | `english` | `qwen/qwen3.8-27b` | `grounded` | ~2.53s | **PASS** |
| R5 | GNDEC ਲਾਇਬ੍ਰੇਰੀ ਦੇ ਸਮੇਂ ਕੀ ਹਨ? | `mixed_gurmukhi_english` | `qwen/qwen3.8-27b` | `grounded` | ~2.54s | **PASS** |
| R6 | GNDEC library timings ki han? | `roman_punjabi` | `openai/gpt-oss-120b` (failover) | `grounded` | ~2.57s | **PASS** |
| R7 | B.Tech admission layi kehde documents chahide han? | `mixed_roman_punjabi_english` | `openai/gpt-oss-120b` (failover) | `grounded` | ~2.53s | **PASS** |

### Per-Query Notes (Section 4)
- **R1 (`PASS`), R2 (`PASS`):** Grounded Principal (`Dr. Sehijpal Singh` / `Dr. Sehijpal Singh Khangura`), `principal@gndec.ac.in`, `0161-5064501` / `0161-5064500`, clean language match.
- **R3 (`PARTIAL`):** Grounded facts and `[1]` Official Administration & Principal Directory card, mostly Roman Punjabi (`da`, `han`, `ate`), but used Hindi possessive pronouns `Unki` / `Unka` instead of Punjabi `Uhna di` / `Uhna da`.
- **R4 (`PASS`), R5 (`PASS`), R6 (`PASS`):** All three languages preserved the official library-timing conflict (`IB26.pdf` Mon–Fri 8:00 AM–8:00 PM / Sat 9:00 AM–5:00 PM vs `library.gndec.ac.in` Mon–Fri 7:30 AM–6:00 PM / Circulation 10:00 AM–4:00 PM) and provided librarian contact details (`librarian@gndec.ac.in`, `0161-5064597-98`).
- **R7 (`PASS`):** Natural Roman Punjabi response grounded in `[1]` `Admission Documents`. *(Minor note: ended with `(ਸਰੋਤ: [1])` in Gurmukhi.)*

---

## 5. KB-4D vs KB-4G Comparison

| Metric | KB-4D (Pre-KB-4F, 23 queries) | KB-4G (Post-KB-4F, 13 targeted queries) |
|---|---|---|
| Full Passes | 17 / 23 | 12 / 13 |
| Partial Passes | 3 / 23 | 1 / 13 (`R3` Hindi pronouns `Unki`/`Unka`) |
| Failures | 3 / 23 (`Q14`, `Q19`, `Q20`) | 0 / 13 |
| Functional Answers | 20 / 23 | 13 / 13 |
| Previously Affected 6 Queries (`Q14`, `Q19`, `Q20`, `Q22`, `Q5`, `Q11`) | 0 full passes (3 fail, 3 partial) | **6 / 6 PASS** |
| Mid-sentence Truncation | Observed in `Q5` | None observed (`0 / 13`) |
| HTTP Errors | 0 | 0 (with 2 automatic Groq failover recoveries) |

*Note: KB-4G tested the 6 previously affected queries plus 7 targeted regression queries rather than all 23 KB-4D queries.*

---

## 6. Remaining Observations & Recommendation

1. **Minor cosmetic items observed (non-blocking):**
   - `R3`: LLM occasionally mixes Hindi pronouns (`Unki`/`Unka`) in Roman Punjabi (`PARTIAL`).
   - `Q14`: LLM mistyped `verified_factors.json` instead of `verified_facts.json` in 4 inline citation tags (source card `[1]` remained accurate).
   - `R7`: LLM appended `(ਸਰੋਤ: [1])` at the end of a Roman Punjabi answer.
2. **Upstream Groq RPM rate limits:** `qwen/qwen3.8-27b` hit two 429s under sequential 3–5s spacing and failed over cleanly to `openai/gpt-oss-120b`.
3. **Recommendation:** KB-4F fixes are verified in live end-to-end execution. No urgent retrieval or truncation blockers remain; optionally tighten Roman Punjabi pronoun guidance (`uhna da/di/de` instead of `unki/unka`) and inline citation filename exactness in a future prompt polish pass if desired.
