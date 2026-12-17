# KB-4B — Roman Punjabi Query Normalization & Retrieval Quality Audit Report

**Audit Date:** `2026-12-08`  
**Mode:** Read-only audit + isolated offline experiment (`0` production files modified, `0` Cloudflare API calls).

---

## 1. Exact Root Cause of Issue A (`pehle` False Semester Detection)
1. In `backend/query_normalizer.py` (lines `232–239`), `ROMAN_PUNJABI_LEXICON` unconditionally maps Roman Punjabi ordinal/sequence words to `"semester"`:
   - `"pehla": ("1st", "first", "semester")`
   - `"pehle": ("1st", "first", "semester")`
   - (and similarly `"duja"`, `"doosra"`, `"teeja"`, `"chautha"`, `"panjva"`, `"chheva"`).
2. In `normalize_query_for_retrieval()` (line `465`), `extract_academic_metadata(title_or_section=bm25_query, text="", url="")` runs on the **expanded** `bm25_query` string rather than checking whether semester context actually exists.
3. Because `"1st first semester"` appears verbatim in `bm25_query`, `SEM_BEFORE_RE` in `backend/chunking.py` (lines `340–343`) matches `first semester` and outputs `academic_intent["semesters"] = [1]`.
4. In `backend/hybrid_retriever.py` (`evaluate_academic_alignment`, lines `137–148`), any chunk tagged with `semesters: [1]` (such as fee tables) receives `sem_matched=True` (`multiplier = 1.20`), while `kb2c_btech_first_year_and_counselling` (`semesters: []`) receives `sem_matched=False` (`multiplier = 0.85`), creating a **1.41×** artificial RRF advantage for fee chunks over admission chunks plus BM25 `"semester"` pollution.

---

## 2. Exact Root Cause of Issue B (General Admission Deadline Retrieval)
1. **No Admission- or Deadline-Intent Balancing:** Neither `query_normalizer.py` nor `hybrid_retriever.py` has a dedicated admission-intent or deadline-intent handler.
2. **Term Density Skew:** In the 510-chunk index, `kb2b_pms_sc_punjab_gndec` and `kb2b_pms_required_documents_and_renewal` contain multiple occurrences of `"deadline"`, `"last date"`, `"due date"`, and `"25.09.2026"`, whereas `kb2c_btech_first_year_and_counselling` mentions `"deadlines"` only once (`"next academic-session deadlines are not yet verified"`). Consequently, combined queries (`"admission and PMS deadlines"`) let PMS chunks occupy the top slots while `kb2c_btech_first_year_and_counselling` drops out of Top-5 in dense+hybrid fusion.
3. **Future-Year / Open-Admissions Queries (`"Are GNDEC 2027-28 admissions open?"`):** The query lacks explicit `"counselling"` / `"dates"` / `"schedule"` tokens, so older `admission_process.json` quota docs (`doc_0b7ef4b72fcf`, `doc_44b14404bc1b`) outrank `kb2c_btech_first_year_and_counselling` (rank `15` in offline BM25), even though only `kb2c_btech_first_year_and_counselling` carries the explicit `2026 historical / 2027-28 unverified` disclaimer.

---

## 3. Relevant Source-Code Locations & Functions
- `backend/query_normalizer.py`: `ROMAN_PUNJABI_LEXICON` (lines `232–239`), `normalize_query_for_retrieval()` (lines `340–476`, esp. line `465`).
- `backend/chunking.py`: `ORDINAL_SEM_WORDS` (lines `313–338`), `SEM_RANGE_RE` / `SEM_BEFORE_RE` / `SEM_AFTER_RE` (lines `339–344`), `extract_academic_metadata()` (lines `479–542`).
- `backend/hybrid_retriever.py`: `evaluate_academic_alignment()` (lines `71–192`), `hybrid_search_with_assessment()` (lines `624–761`).

---

## 4. Reproduction Results (Offline 510-Chunk BM25 + Metadata Alignment, Zero API Calls)

### Phase 2 — Issue A Queries
| ID | Query | Current `semesters` | Current Top-1 | Current Target Rank | Candidate `semesters` | Candidate Top-1 | Candidate Target Rank |
|---|---|---:|---|---:|---:|---|---:|
| **A1** | `GNDEC vich B.Tech admission layi pehle ki process hai?` | `[1]` | `kb2c_fees_hostel_ac_nonac_and_security_c0001` (`14.09`) | **6** | `[]` | `kb2c_other_programmes_admissions_c0000` (`13.31`) | **3** |
| **A2** | `GNDEC vich B.Tech admission da process ki hai?` | `[]` | `kb2c_other_programmes_admissions_c0000` (`13.31`) | **6** | `[]` | `kb2c_other_programmes_admissions_c0000` (`13.31`) | **6** |
| **A3** | `B.Tech vich pehla saal admission kiven milda hai?` | `[1]` | `kb2c_fees_hostel_ac_nonac_and_security_c0001` (`11.54`) | **5** | `[]` | `kb2c_btech_first_year_and_counselling_c0000` (`20.76`) | **1** |
| **A4** | `B.Tech first semester di fee kinni hai?` | `[1]` | `kb2c_fees_bba_bca_bvoc_barch_bcom_leet_semesters_c0000` (`17.82`) | **8** *(fee table #1)* | `[1]` | *(preserved)* | **8** *(preserved)* |
| **A5** | `GNDEC vich pehle admission layi kehde documents chahide ne?` | `[1]` | `doc_578d40d58f78_c0001` (`13.29`) | **7** | `[]` | `kb2c_btech_documents_checklist_c0000` (`14.73`) | **1** |
| **A6** | `B.Tech LEET admission da process ki hai?` | `[]` | `kb2c_btech_lateral_entry_leet_c0000` (`17.35`) | **1** | `[]` | `kb2c_btech_lateral_entry_leet_c0000` (`17.35`) | **1** |

### Phase 3 — Issue B Queries
| ID | Query | Current Target Rank | Candidate Target Rank | Observation |
|---|---|---:|---:|---|
| **B1-EN** | `GNDEC B.Tech admission dates and deadlines.` | **2** | **2** | Target in Top-3 |
| **B1-PA** | `GNDEC B.Tech ਦਾਖਲੇ ਦੀਆਂ ਤਾਰੀਖਾਂ ਅਤੇ ਆਖਰੀ ਤਾਰੀਖ ਕੀ ਹੈ?` | **1** | **2** | Generic `"session"`/`"schedule"` slightly elevated LEET (`#1`) |
| **B1-RP** | `GNDEC B.Tech dakhle diyan dates ate deadlines ki han?` | **2** | **2** | Target in Top-3 |
| **B2-EN** | `GNDEC admission deadline for the next academic session.` | **1** | **2** | Same `"session"` side-effect on LEET |
| **B3-EN** | `GNDEC PMS scholarship application deadline.` | **1** | **1** | `kb2b_pms_sc_punjab_gndec_c0001` (`25.09.2026` historical) |
| **B4-EN** | `GNDEC admission and scholarship deadlines.` | **1** *(with `kb2b_pms_*` #2–#3)* | **2** | Both admission & PMS docs present in Top-3 |
| **B5-EN** | `When does B.Tech counselling happen at GNDEC?` | **2** | **2** | Target in Top-3 |
| **B6-EN** | `Are GNDEC 2027-28 admissions open?` | **15** | **2** | Huge improvement (`15 -> 2`) when `"open"`/`"dates"` expanded |

---

## 5. Offline 30-Query KB-3 Baseline Comparison
- **Current Normalizer (Offline BM25 + Metadata):** `27 / 30` in Top-5.
- **Candidate Normalizer (Offline BM25 + Metadata):** **`28 / 30` in Top-5**:
  - `5_BTech_Admission (RP)` (`"GNDEC vich B.Tech pehle saal da dakhla ate counselling kiven hundi hai?"`): `semesters` changed from `[1]` → `[]`, moving `kb2c_btech_first_year_and_counselling` from **rank 7 → rank 1**.
  - Zero regressions across all English, Punjabi Gurmukhi, Roman Punjabi, and OOD checks.

---

## 6. Recommended Minimal Production Fix (For a Future Stage)
1. **Context-Gate Roman Punjabi Ordinals (`backend/query_normalizer.py`):**
   - Change `pehla`, `pehle`, `duja`, `doosra`, `teeja`, `chautha`, `panjva`, `chheva` in `ROMAN_PUNJABI_LEXICON` to omit `"semester"` and `"1st"` unless an explicit semester/academic-term cue (`sem`, `semester`, `samast`, `fee`, `fees`, `feesan`, `syllabus`, `datesheet`, `exam`, `result`, `subject`) is present in `raw_tokens`. Otherwise expand `"pehle"`/`"pehla"` only to `"first"`.
2. **Targeted Admission-Status Expansion (`backend/query_normalizer.py`):**
   - When admission + `"open"` / `"2027"` / `"next"` / `"schedule"` appear, expand gently to `("counselling", "dates")` (avoiding generic `"session"` / `"schedule"` that elevated LEET on `B1-PA`/`B2-EN`).
   - Optionally in a later stage, add multi-topic diversity (reserving at least 1 slot each for `Admissions` and `Scholarships` when both intents appear in the same query) without altering Qwen confidence thresholds (`0.45`) or embeddings (`1024`-dim).

---

## 7. Risks & Regressions to Watch
- Removing `"semester"` from `pehle`/`pehla` must **still** preserve `semesters=[1]` when the user actually asks `"B.Tech first semester di fee"` or `"B.Tech pehle sem da syllabus"`.
- Expanding `"open"`/`"2027"` with `"session"`/`"schedule"` can boost LEET (`1`-chunk doc) over B.Tech 1st-year; therefore avoid `"session"`/`"schedule"` in `B.Tech` admission-deadline expansions.

---

## 8. Proposed Regression Tests Before Any Production Edit
1. `"GNDEC vich B.Tech admission layi pehle ki process hai?"` → `academic_intent["semesters"] == []`, `kb2c_btech_first_year_and_counselling` in Top-3.
2. `"B.Tech vich pehla saal admission kiven milda hai?"` → `academic_intent["semesters"] == []`, `kb2c_btech_first_year_and_counselling` at `#1`.
3. `"GNDEC vich pehle admission layi kehde documents chahide ne?"` → `academic_intent["semesters"] == []`, `kb2c_btech_documents_checklist` at `#1`.
4. `"B.Tech first semester di fee kinni hai?"` and `"B.Tech pehle sem di fee kinni hai?"` → `academic_intent["semesters"] == [1]` (preserved).
5. `"Are GNDEC 2027-28 admissions open?"` → `kb2c_btech_first_year_and_counselling` in Top-3 (`future_intent == True`, historical 2026 dates & 2027–28 unverified).

---

## 9. Files Inspected & Temporary Files Created
- **Inspected (Unmodified):** `backend/query_normalizer.py`, `backend/chunking.py`, `backend/hybrid_retriever.py`, `backend/retriever_runtime.py`.
- **Temporary Scratch Files (Outside Repo):**
  - `<workspace>
  - `<workspace>
- **Created Audit Report:** `data/staging/kb2d_consolidated_review/KB4B_RETRIEVAL_AUDIT_REPORT.md`
