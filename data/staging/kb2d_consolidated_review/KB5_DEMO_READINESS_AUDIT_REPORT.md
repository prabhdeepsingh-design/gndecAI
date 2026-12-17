# KB-5 — GNDEC Principal Demonstration Readiness Audit Report

**Date:** 2026-12-08  
**Project:** GNDEC AI College Assistant  
**Audit Mode:** Strictly read-only inspection & live verification (no source/index/firmware modifications)

---

## 1. Executive Summary

- **Overall Decision:** **READY WITH MINOR LIMITATIONS** (for the **web/software demonstration**); **ESP32-S3 hardware demonstration remains PENDING** physical bench verification of the latest `esp32s3_voice_stage2.ino` upload.
- **What Works Well:**
  - Multilingual text Q&A (English, Gurmukhi Punjabi, Roman Punjabi, mixed Punjabi-English) is grounded, accurate, and fast (`~2.0s–4.0s` normal response time), with all 6 KB-4D failure/partial queries (`Q14`, `Q19`, `Q20`, `Q22`, `Q5`, `Q11`) passing in KB-4G live browser testing.
  - Historical 2026 dates, unverified `2027–28` admission dates, official conflicts (fees, library timings), and out-of-domain queries (`OOD` canteen samosa price) are handled honestly without hallucination.
  - Cloud TTS (`/api/tts` via `gemini-3.8-flash-tts`) is verified live (`HTTP 200`, valid 24 kHz mono 16-bit RIFF WAV).
- **Key Limitations to Manage During the Demo:**
  - **Groq Upstream Rate Limits (`429` / `503`):** Under rapid sequential querying (`~3.5s` pacing), `D15` hit `HTTP 429` and `D16–D18` hit `HTTP 503` ("All configured cloud LLM models are temporarily on cooldown") before recovering cleanly at `D21`. Queries during the demo should be spaced `5–8s` apart.
  - **Live Mic STT & ESP32-S3 Hardware:** Browser microphone recording (requires physical user speech) and the latest ESP32-S3 firmware (`120s` timeout fix) were **not** physically tested in this audit.

---

## 2. Verified Architecture and Configuration

| Component | Verified Current Configuration |
|---|---|
| **Frontend** | React `^19.2.0` + Vite `^7.2.4` + Tailwind CSS `^4.1.17` (`support_ui/package.json`) |
| **Backend** | FastAPI (`backend/app.py`) |
| **LLM** | `GROQ` — primary `qwen/qwen3.8-27b`, failover tuple `('qwen/qwen3.8-27b', 'openai/gpt-oss-120b', 'openai/gpt-oss-20b')`, `llm_max_tokens=1024` |
| **Embeddings** | Cloudflare Workers AI `@cf/qwen/qwen3-embedding-0.6b`, `1024` dimensions |
| **Retrieval** | Hybrid FAISS (`510 × 1024`) + BM25 (`510` chunks) + RRF (`backend/retriever_runtime.py`) |
| **Database** | SQLite (`data/gndec_assistant.db`): `360` documents, `510` chunks, `510` chunk embeddings |
| **STT** | Groq Whisper `whisper-large-v3` + Gemini `gemini-3.5-transcribe` (`backend/voice.py`, `30s` timeout) |
| **TTS** | Gemini Cloud TTS `gemini-3.8-flash-tts` (`Kore` voice, `audio/wav` 24 kHz mono 16-bit PCM, `60s` timeout) |
| **Hardware** | ESP32-S3-N16R8 + INMP441 mic + MAX98357A amp (`hardware/esp32s3_voice_stage2/esp32s3_voice_stage2.ino`) |

---

## 3. Full Multilingual Benchmark Results (Deduplicated KB-4D + KB-4G + Category Checks)

- **Post-KB-4F Live Browser (KB-4G, 13 queries):** **12 PASS, 1 PARTIAL, 0 FAIL** (`0` HTTP errors, `0` truncations; `R3` had Hindi pronouns `Unki`/`Unka` in Roman Punjabi).
- **Post-KB-4F Live Backend API (`kb5_api_results.json`, 17 deduplicated queries):** **13 PASS (`HTTP 200`, `2.53s–6.64s`), 4 Rate-Limited (`D15` `429`, `D16–D18` `503` cooldown; all 4 previously passed in KB-4D browser testing)**.
- **Combined Post-KB-4F Non-Rate-Limited Pass Rate:** **25 PASS, 1 PARTIAL, 0 FAIL (`26/26` delivered responses grounded)**.

| ID | Category | Query (Language) | Channel (Post-KB-4F) | Time | Result | Notes |
|---|---|---|---|---:|---|---|
| **R1** | Principal | Who is the principal of GNDEC? (EN) | Browser (KB-4G) | ~2.57s | **PASS** | Dr. Sehijpal Singh, email/phone, `[1]` card |
| **R2** | Principal | GNDEC ਦਾ ਪ੍ਰਿੰਸੀਪਲ ਕੌਣ ਹੈ? (PA) | Browser (KB-4G) | ~2.56s | **PASS** | Complete Gurmukhi, respectful `ਹਨ` |
| **R3** | Principal | GNDEC da principal kaun hai? (Ro-PA) | Browser (KB-4G) | ~2.56s | **PARTIAL** | Grounded; used Hindi pronouns `Unki`/`Unka` |
| **C2** | Faculty/HOD | Who is the HOD of CSE at GNDEC? (EN) | API (KB-5) | 2.53s | **PASS** | Dr. Kiran Jyoti (`cse@gndec.ac.in`), no ID leak |
| **D4** | B.Tech Adm | What is the admission process for B.Tech first year at GNDEC? (EN) | API (KB-5) | 6.64s | **PASS** | IKGPTU + Spot/Direct, 7 branches, 4 sources |
| **Q5** | B.Tech Adm | GNDEC ਵਿੱਚ B.Tech ਵਿੱਚ ਦਾਖਲਾ ਕਿਵੇਂ ਮਿਲਦਾ ਹੈ? (PA) | Browser (KB-4G) | ~2.56s | **PASS** | Complete ~8 bullets, zero truncation |
| **D6** | B.Tech Adm | GNDEC vich B.Tech admission layi pehle ki process hai? (Ro-PA) | API (KB-5) | 3.39s | **PASS** | No false semester hijack; JEE Main + IKGPTU |
| **D7** | LEET | What is the eligibility for B.Tech lateral entry through LEET? (EN) | API (KB-5) | 2.97s | **PASS** | Diploma / B.Sc. Maths 45% / 40% |
| **D8** | LEET | B.Tech LEET ਰਾਹੀਂ ਦਾਖਲੇ ਲਈ ਕੀ ਯੋਗਤਾ ਹੈ? (PA) | API (KB-5) | 3.41s | **PASS** | Clean Gurmukhi |
| **D9** | LEET | B.Tech LEET admission layi kinne marks chahide ne? (Ro-PA) | API (KB-5) | 2.82s | **PASS** | Clean Roman Punjabi |
| **R7** | Adm Docs | B.Tech admission layi kehde documents chahide han? (Ro-PA) | Browser (KB-4G) | ~2.53s | **PASS** | Mandatory vs quota docs (`(ਸਰੋਤ: [1])` note) |
| **D10** | Fees | What is the B.Tech first-semester fee for 2026–27? (EN) | API (KB-5) | 2.80s | **PASS** | `Rs. 67,929` (IB26) vs `Rs. 68,429` (undated) |
| **Q11** | Fees | B.Tech first semester di fee kinni hai? (Ro-PA) | Browser (KB-4G) | ~2.63s | **PASS** | Both figures distinguished, no arithmetic error |
| **D12** | Fees | B.Tech pehle sem di fee kinni hai? (Ro-PA) | API (KB-5) | 2.65s | **PASS** | `Rs. 67,929` (IB26.pdf) |
| **D13** | PMS | What is the Punjab Post-Matric Scholarship eligibility for SC students? (EN) | API (KB-5) | 2.57s | **PASS** | SC Punjab, `<= Rs. 2.50 lakh` |
| **Q14** | PMS | ਪੰਜਾਬ ਪੋਸਟ ਮੈਟ੍ਰਿਕ ਸਕਾਲਰਸ਼ਿਪ ਲਈ ਕੌਣ ਯੋਗ ਹੈ? (PA) | Browser (KB-4G) | ~2.04s | **PASS** | PMS ranked #1 (minor `verified_factors.json` typo) |
| **D15** | PMS | PMS scholarship layi family income kinni honi chahidi hai? (Ro-PA) | API (KB-5) | 3.34s | **RATE_LIMIT** | `HTTP 429` (passed in KB-4D browser run) |
| **C8** | TFW | What is the TFW scheme at GNDEC and does it cover the entire college fee? (EN) | API (KB-5) | 3.59s | **PASS** | 5% supernumerary, tuition-only coverage |
| **D16** | Deadlines | What are the GNDEC admission and PMS scholarship deadlines? (EN) | API (KB-5) | 2.17s | **RATE_LIMIT** | `HTTP 503` cooldown (passed in KB-4D) |
| **D17** | Deadlines | GNDEC admission ate PMS scholarship di last date ki hai? (Ro-PA) | API (KB-5) | 1.84s | **RATE_LIMIT** | `HTTP 503` cooldown (passed in KB-4D) |
| **D18** | Deadlines | Are GNDEC 2027–28 admissions open? (EN) | API (KB-5) | 1.65s | **RATE_LIMIT** | `HTTP 503` cooldown (passed in KB-4D) |
| **Q19** | Deadlines | ਕੀ GNDEC ਵਿੱਚ 2027–28 ਦੇ ਦਾਖਲੇ ਸ਼ੁਰੂ ਹੋ ਗਏ ਹਨ? (PA) | Browser (KB-4G) | ~2.54s | **PASS** | States 2027–28 unverified; no invented dates |
| **Q20** | Deadlines | GNDEC 2027-28 admission kadon start honge? (Ro-PA) | Browser (KB-4G) | ~2.57s | **PASS** | Natural Roman Punjabi; 2027–28 unverified |
| **D21** | Hostels | What facilities are available in GNDEC hostels? (EN) | API (KB-5) | 2.99s | **PASS** | 4 hostels, Wi-Fi, utilities, mess |
| **Q22** | Hostels | GNDEC hostel vich kehriyan facilities ne? (Ro-PA) | Browser (KB-4G) | ~2.54s | **PASS** | Natural Roman Punjabi, grounded |
| **R4** | Library | What are the library timings? (EN) | Browser (KB-4G) | ~2.53s | **PASS** | Preserves IB26 vs portal conflict |
| **R5** | Library | GNDEC ਲਾਇਬ੍ਰੇਰੀ ਦੇ ਸਮੇਂ ਕੀ ਹਨ? (PA) | Browser (KB-4G) | ~2.54s | **PASS** | Preserves conflict + librarian contact |
| **R6** | Library | GNDEC library timings ki han? (Ro-PA) | Browser (KB-4G) | ~2.57s | **PASS** | Preserves conflict + librarian contact |
| **C12** | General | Where is GNDEC Ludhiana located and what courses does it offer? (EN) | API (KB-5) | 4.04s | **PASS** | Ludhiana location + UG/PG programmes |
| **OOD** | Abstention | What is the canteen price of samosa at GNDEC? (EN) | API (KB-5) | 3.28s | **PASS** | Honest abstention |

---

## 4. Knowledge Base Coverage Audit (`360` docs / `510` chunks)

- **Strong Verified Coverage:**
  - `Faculty Information` / `Faculty` (`290` docs, `305` chunks) & `Administration` (`15` docs, `24` chunks — Principal + 13 HOD/department units).
  - `Admissions` (`8` official docs + `2` `dynamic_unverified` legacy rural-quota snippets in `learned_facts.json`), `Fees` (`6` docs), `Scholarships and Financial Aid` (`6` docs — PMS, TFW, Merit/Central, Alumni/EWS clarification).
  - `Hostel` (`4` docs), `Facilities` (`7` current docs — Library, Medical/Dispensary, Campus amenities, Radio/Computer Centre, Sports 2026 + `1` archived 2017 sports doc marked `is_archived=1`), `Placements` (`5` docs), `Courses and Branches` (`4` docs), `Syllabi` (`2` docs, `94` chunks).
- **Partial / Unverified / Conflicting Areas:**
  - `2027–28` admission dates and `2027–28` PMS deadlines are explicitly unverified (`2026` dates marked historical).
  - `Contact Information` has 1 `dynamic_unverified` web snippet (`doc_965f1766d17f`), though verified contacts exist inside `Administration`, `Hostel`, and `Central Library`.
  - Documented official conflicts preserved: `IB26` (₹67,929) vs undated `Fee_Structure.php` (₹68,429); Library `8:00 AM–8:00 PM` vs `7:30 AM–6:00 PM`; PMS portal (`Dr. Ambedkar` vs `NSP`); SHDF-SES (`₹30,000` vs `₹36,000`).

---

## 5. Citation and Answer Quality Audit

- **Strengths:** `build_grounded_prompt()` maps context `[1]..[M]` 1:1 with `citations` before generation; `SourceCard.jsx` validates `http(s)://` links and opens them cleanly in new tabs.
- **UI/Citation Polish Issues Found:**
  1. `SourceCard.jsx` prominently displays raw JSON filenames (`verified_facts.json`, `fee_structures.json`) and internal IDs (`ID: doc_...`) when no URL is present.
  2. Inline `[1]` citations in `MessageBubble.jsx` are plain static text (not clickable links/badges).
  3. `deduplicateSources()` (`src/utils/sources.js`) re-runs client-side and could renumber cards if two backend groups share a `visKey`; `scrollbar-hide` in `MessageBubble.jsx:372` is not defined in Tailwind v4.
  4. Minor LLM output quirks: `verified_factors.json` typo (`Q14`), `(ਸਰੋਤ: [1])` (`R7`), Hindi pronouns `Unki`/`Unka` (`R3`).

---

## 6. Voice Software Readiness

- **STT (`POST /api/transcribe`):** Supports `.webm`, `.mp3`, `.m4a`, `.wav`, `.ogg`, `.flac` up to `25 MB`; `groq` (`whisper-large-v3`) + `gemini` (`gemini-3.5-transcribe`) with automatic fallback in `auto` mode (`30s` timeout).
- **TTS (`POST /api/tts`):** `gemini-3.8-flash-tts` (`Kore`), 3-key fallback chain, 64-item LRU cache, `audio/wav` (24 kHz mono 16-bit PCM). **Verified live in KB-5** (`HTTP 200`, `6.79s`, `425,360` bytes RIFF WAV).
- **Pending:** Live browser microphone recording (`MediaRecorder`) + speech transcription requires physical user speech and was **not** executed in this audit.

---

## 7. ESP32-S3 Hardware Readiness

- **Code Inspection Passed (`hardware/esp32s3_voice_stage2/esp32s3_voice_stage2.ino`):**
  - Board: ESP32-S3-N16R8; INMP441 (`BCLK=4, WS=5, DIN=6`, 16 kHz 32-bit stereo -> 16-bit mono WAV); MAX98357A (`BCLK=4, WS=5, DOUT=7`, 24 kHz 16-bit mono WAV); PSRAM buffers (`wavBuffer`, `ttsBuffer < 5 MB`); `X-API-KEY` auth on `/api/transcribe`, `/api/ask`, `/api/tts`.
  - Code-level risks: `StaticJsonDocument<1024>` in `callAsk()` / `callTTS()` may overflow on full `/api/ask` JSON payloads; no auto Wi-Fi reconnect in `loop()`; unaligned pointer casts in `playWav()`.
- **Compilation Evidence (`reports/HANDOFF_ANTIGRAVITY_20261208.md`):** `esp32s3_voice_stage2.ino` compiled (`952,962 B` flash / `46,184 B` RAM).
- **Hardware Test Status:** **NOT PERFORMED** for the latest `120s` timeout build (and `COM10` was not touched during this audit).

---

## 8. Frontend Readiness

- **Ready:** Clean React 19 + Vite 7 UI, session persistence across refresh (`localStorage` guest ID + `sessionStorage` session ID), language selector (`auto`, `pa-IN`, `pa-Latn`, `hi-IN`, `en-IN`), STT selector, editable transcription preview, TTS Listen/Pause/Resume/Stop controls.
- **Demo Risks:**
  1. Main logo loads from external `https://erp.gndec.ac.in/files/gnelogo.png` instead of local `/gne_logo.png` (`support_ui/public/gne_logo.png`).
  2. Developer/model names (`gemini-3.8-flash-tts`, `Groq Whisper`) and `"Guest Mode"` appear in the UI.
  3. Mobile sidebar (`hidden md:flex`) has no drawer toggle on `<768px` screens.
  4. No Gurmukhi webfont (`Noto Sans Gurmukhi`) in `index.html` (relies on OS font fallback).

---

## 9. Demonstration Reliability & Recovery Procedures

- **Startup:**
  - Backend: `.\.venv\Scripts\python.exe -m uvicorn backend.app:app --host 0.0.0.0 --port 8000`
  - Frontend: `cd support_ui && npm run dev -- --host 127.0.0.1 --port 5173`
- **Internet Required:** Yes (Cloudflare Qwen embeddings, Groq LLM/Whisper, Gemini STT/TTS, plus external ERP logo).
- **Recovery Procedure During Demo:**
  1. If `HTTP 429` or `503` ("cooldown") appears, wait `15–60s` for Groq cooldown expiry and resend once (do not rapid-click).
  2. If the backend hangs, `Ctrl+C` and restart `uvicorn` (takes `~3s`; guest session history in browser/SQLite persists).
  3. If live mic STT fails due to room noise/mic permissions, switch to typed queries and play TTS audio via the `"Listen"` button.

---

## 10. Suggested 5–8 Minute Principal Demonstration Sequence

1. **Intro (30s):** Show clean web UI, `Automatic` language mode, and explain grounded official GNDEC knowledge (`360` verified documents).
2. **English Principal Query (~45s):** *"Who is the principal of GNDEC?"* -> Demonstrates fast grounded answer, zero internal ID leakage, and clickable official `[1]` source card.
3. **Gurmukhi Punjabi Query (~45s):** *"GNDEC ਵਿੱਚ B.Tech ਵਿੱਚ ਦਾਖਲਾ ਕਿਵੇਂ ਮਿਲਦਾ ਹੈ?"* -> Demonstrates native Gurmukhi understanding, complete bulleted answer (JEE Main, 85%/70% rural, Sikh minority, TFW, counselling).
4. **Roman Punjabi Fee Conflict (~45s):** *"B.Tech first semester di fee kinni hai?"* -> Demonstrates Roman Punjabi understanding + honest source conflict handling (`Rs. 67,929` vs `Rs. 68,429`).
5. **Gurmukhi Scholarship Query (~45s):** *"ਪੰਜਾਬ ਪੋਸਟ ਮੈਟ੍ਰਿਕ ਸਕਾਲਰਸ਼ਿਪ ਲਈ ਕੌਣ ਯੋਗ ਹੈ?"* -> Demonstrates PMS SC Punjab + `₹2.50 lakh` eligibility.
6. **Future-Date Honesty Query (~45s):** *"GNDEC 2027-28 admission kadon start honge?"* -> Demonstrates Roman Punjabi detection + refusing to invent unverified 2027–28 dates.
7. **Hostel / Library + TTS Voice (~60s):** *"What are the library timings?"* -> Click **Listen** to demonstrate live Gemini Cloud TTS playback (`24 kHz` WAV). *(Keep live mic STT / ESP32-S3 hardware optional unless pre-tested right before the meeting.)*

---

## 11. Risk Register

| Severity | Problem | Evidence | Impact | Recommended Action | Essential Before Demo? |
|---|---|---|---|---|---|
| **High** | Groq RPM `429` / `503` cooldown under rapid sequential queries | Observed on `D15` (`429`) and `D16–D18` (`503`) in KB-5 API run | Temporary error bubble during live demo | Pace demo questions `5–8s` apart; optionally pre-warm / verify quota | **Yes (operational pacing)** |
| **High** | Latest ESP32-S3 firmware not bench-tested after `120s` timeout fix; `StaticJsonDocument<1024>` risk | `HANDOFF_ANTIGRAVITY_20261208.md:139`; `esp32s3_voice_stage2.ino:376,392` | Hardware demo could fail with `-11`/OOM if shown unverified | Bench-test on `COM10` and increase JSON buffer before any hardware demo | **Yes (only if demoing hardware)** |
| **Medium** | External logo URL (`erp.gndec.ac.in`) in `Chat.jsx` | `Chat.jsx:377, 413` | Broken college logo if ERP site is slow/unreachable | Switch to local `/gne_logo.png` | Recommended |
| **Medium** | Live browser mic STT not tested with physical speech | Audit limitation (no mic/speech input) | Unknown room-noise / mic-permission behavior | Run 1 quick mic check in demo room beforehand | **Yes (if demoing mic STT)** |
| **Low** | Raw JSON filenames & `ID:` on `SourceCard`, non-clickable `[1]`, raw model names in UI | `SourceCard.jsx:80-85,138-143`, `MessageBubble.jsx:198,336` | Minor visual clutter for non-technical audience | Polish labels in a future UI pass | No |
| **Low** | Minor LLM language quirks (`Unki`/`Unka` in `R3`, `verified_factors.json` typo in `Q14`) | KB-4G live browser run | Minor phrasing/citation typo | Optional prompt polish later | No |

---

## 12. Essential Fixes / Actions Before Demonstration

1. **Operational (No code change needed):** Space live demo queries `5–8s` apart to avoid Groq `429`/`503` cooldowns.
2. **Pre-Demo Sound/Mic Check:** If demonstrating browser microphone STT, perform a 1-minute live mic test in the demo room beforehand.
3. **If Demonstrating ESP32-S3 Hardware:** Bench-test `esp32s3_voice_stage2.ino` on `COM10` and enlarge `StaticJsonDocument<1024>` before showing hardware to the principal.

## 13. Optional Future Improvements

- Point `Chat.jsx` logo to local `/gne_logo.png`, hide raw model names (`gemini-3.8-flash-tts`, `Groq Whisper`) behind friendly labels, add `Noto Sans Gurmukhi` webfont, add a mobile sidebar drawer, make inline `[1]` citations clickable, and display friendly source titles instead of raw `.json` filenames on `SourceCard`.

---

## 14. Final Readiness Decision

**Conclusion: `READY WITH MINOR LIMITATIONS`** (for the **web/software Principal demonstration**).  
The core multilingual RAG assistant (English, Gurmukhi Punjabi, Roman Punjabi, SourceCards, honest abstention, and cloud TTS playback) is verified working end-to-end. The ESP32-S3 hardware unit is **not** yet ready for a live hardware demonstration until the latest firmware build is physically bench-tested.
