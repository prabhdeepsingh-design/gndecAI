# KB-2B Duplicate Check & Conflict Report

## 1. Duplicate Check Against Active Knowledge Base (`data/gndec_assistant.db`)

- **Existing Scholarship Mentions in Active DB (`337` docs / `474` chunks):**
  - `doc_0b7ef4b72fcf` (`admission_process.json`): Brief 1-sentence summaries of TFW (`5%` seats, `< Rs. 8 Lakhs`) and PMS (`SC/ST` Punjab `< Rs. 2.5 Lakhs`, `"100% fee concession"`).
  - `doc_b557aeae6b16`, `doc_1dcd57cdb532`, `doc_4ae75a06983a` (`fee_structures.json`): Numeric `PMS` and `TFW` columns across semesters.
- **Duplicate Assessment:**
  - `0` `doc_id` collisions across all **6 staged `kb2b_*` records**.
  - None of the 17-item PMS document checklist, 2026-27 NSP portal switch, AICTE Pragati, Minorities PMS, SHDF, Alumni Scholarships, PG TA, or Academic/Sports prizes currently exist in `data/gndec_assistant.db`.

---

## 2. Conflicting Official Facts (Preserved Explicitly)

1. **PMS Application Portal (`2025-26` vs `2026-27`):**
   - `PMS 2025 Notice.pdf` (`2025-08-06`) directed SC students to **Punjab State Portal (`http://www.scholarships.punjab.gov.in`)** for Freeship Card & application.
   - `Rev PMS 2026-27.pdf` (`2026-09-03`) directs both fresh and renewal SC students for `2026-27` to **National Scholarship Portal (NSP: `https://scholarships.gov.in/`)**.
2. **PMS "100% Fee Concession" (`admission_process.json`) vs Actual Payable Fee (`fee_structures.json` & `IB26.pdf`):**
   - `doc_0b7ef4b72fcf_c0001` (`admission_process.json`) describes PMS as `"100% fee concession and reimbursement"`, whereas `fee_structures.json` lists non-zero `PMS (Total)` payable fees (e.g., B.Tech Sem 1: `Rs. 21,119`) and `IB26.pdf` p.21 states `"Tuition Fee and Maintenance Allowance"`. Both are disclosed transparently.
3. **SHDF Scholarship Amount (`IB26.pdf` vs `erp.gndec.ac.in`):**
   - `IB26.pdf` p.21 (`2026-08-19`) lists `Rs. 33,000/- per year`.
   - `erp.gndec.ac.in/noticeboard/shdf-ses-scholarships-%E2%80%93-2025` (`2025-08-08`) lists `"Up to Rs. 40,000/- per year per student"`.
   - Both amounts are preserved in `kb2b_alumni_trust_and_need_based_aid`.
4. **Expired `2026-27` Hard-Copy Deadline:**
   - `Rev PMS 2026-27.pdf` (`03.09.2026`) lists `25.09.2026` as the DSW hard-copy submission deadline. Because `today = 2026-12-08`, this date is explicitly labeled as the historical `2026-27` published deadline, not an active future deadline.
