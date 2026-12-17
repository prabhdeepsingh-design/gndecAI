# KB-2A Duplicate Check & Conflict Report

## 1. Duplicate Check Against Active Knowledge Base (`data/gndec_assistant.db`)

- **Existing Active Records Checked:** `337` documents / `474` chunks.
- **Existing Facilities-Related Records in Active DB:**
  1. `doc_2dac4bd300f5` (`verified_facts.json`, Category: `Hostel`): *"Who is the Chief Warden at GNDEC?"*
  2. `doc_9739f1254e82` (`verified_facts.json`, Category: `Facilities`): *"Does GNDEC have NCC and NSS units?"*
  3. `doc_b557aeae6b16`, `doc_1dcd57cdb532`, `doc_4ae75a06983a` (`fee_structures.json`, Category: `Fees`): Hostel Boys / Hostel Girls fee tables.
- **Duplicate Assessment:**
  - None of the **10 staged `kb2a_*` documents** collide on `doc_id` with any existing document in `data/gndec_assistant.db`.
  - `kb2a_hostels_contacts_2026` includes the full 2025-26 Warden/Caretaker directory (and Chief Warden `Dr. Shehbaaz Singh Brar` for completeness); if ingested later, verify whether `doc_2dac4bd300f5` (`Who is the Chief Warden at GNDEC?`) aligns with `Dr. Shehbaaz Singh Brar` (`98779-33535`) or supersedes an older name.
  - Within `facilities_staged.json`, all 10 records are scoped to distinct sub-topics with zero internal duplication.

---

## 2. Unresolved & Conflicting Official Facts (Preserved Explicitly)

1. **Central Library Opening Hours & Collection Counts (`IB26.pdf` vs `library.gndec.ac.in`):**
   - `IB26.pdf` (p.13, `2026-08-19`): **8:00 AM – 8:00 PM (Mon–Fri)**, **9:00 AM – 5:00 PM (Sat)**; `97,507+` books, `7,058` e-books, `09` print journals, `24,714` online journals.
   - `https://library.gndec.ac.in/?q=node/2` (accessed `2026-12-08`): **Opening 07:30 AM – 06:00 PM (Mon–Fri)**, **Circulation 10:00 AM – 04:00 PM (Mon–Fri)** (no Saturday hours); `97,586` volumes, `21,660` titles, `360` e-books, `3,325` e-journals, `04` print journals.
   - **Handling:** Stored together in `kb2a_library_timings_and_conflict` (`CONFLICT_UNRESOLVED`); not silently merged.

2. **Hostel Caretaker & Warden Contacts (`IB26.pdf` / `Helpline Hostel Querries.pdf` vs `hostel_rules.html` / `Hostels_3.pdf`):**
   - `IB26.pdf` (2026) and `Helpline Hostel Querries.pdf` (2025-26) agree on Wardens & Caretakers across Hostels 1, 2, 4, 5 (note `IB26.pdf` also lists a second Hostel 4 Warden, `Dr. Rajvir Kaur`, `88723-00538`, and Club Attendant `Ms. Baljinder Kaur`, `80547-80669`).
   - Undated `hostel_rules.html` lists older caretaker entries (`97806-12890` for H2; `Mrs. Gurpreet Kaur`, `99143-61995` for H4) and `Hostels_3.pdf` lists superseded allotment caretakers (`Mr. Kewal Singh`, `Mr. Jagmail Singh`, etc.).
   - **Handling:** Current 2025-26/IB26 contacts are primary in `kb2a_hostels_contacts_2026` with legacy discrepancy noted.

3. **Sports Timings & Nominal Charges (`sports.gndec.ac.in` `© 2017` vs `IB26.pdf` `2026`):**
   - `IB26.pdf` (2026) confirms the **existence** of the facilities (Gym boys-01/girls-01, 25x12m 6-lane swimming pool, shooting range, grounds), but does **not** publish 2026 timings or fee rates.
   - `sports.gndec.ac.in/?q=node/9` (`© 2017`) lists Gym Rs. 50/month, Swimming pool Rs. 100/50/1000 & timings, Billiards Rs. 100/sem + Rs. 20/hr, and ground rental fees.
   - **Handling:** Kept strictly separated in `kb2a_sports_timings_charges_2017_legacy` (`recency_status="archived"`, `is_archived=true`, `HISTORICAL_2017_NEEDS_CURRENT_CONFIRMATION`).

4. **Missing Information Not Found in Official Sources (No Fabrication):**
   - Exact **total hostel room/bed capacity** (total beds per hostel 1, 2, 4, 5) — not specified in `IB26.pdf`, `hostel_rules.html`, or `Helpline Hostel Querries.pdf`.
   - Exact **Dispensary OPD opening hours** — not listed in `IB26.pdf` or `hostel_rules.html`.
   - Exact **Canteen / Bank branch name / Post Office opening hours** — `IB26.pdf` confirms their presence on campus without branch names or hours.
   - Exact **current 2026 Sports Gym & Swimming Pool timings/fees** — only `© 2017` figures exist online.
