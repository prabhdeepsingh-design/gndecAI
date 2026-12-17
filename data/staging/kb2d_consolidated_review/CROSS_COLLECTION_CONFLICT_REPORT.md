# KB-2D Cross-Collection Conflict Report

All identified conflicts across official GNDEC sources are preserved transparently in the staged records:

## 1. Fees (`KB-2C` & `KB-2B` vs Active DB)
- **`IB26.pdf` (`2026-08-19`, Session `2026-27`) vs `Fee_Structure.php` (`fee_structures.json`, Undated):**
  - 1st-Semester General Day Scholar totals in `IB26.pdf` p.23 are uniformly **Rs. 500 lower** than `Fee_Structure.php` across all listed programmes (e.g., B.Tech 1st Sem: `Rs. 67,929` vs `Rs. 68,429`; MBA/MCA: `Rs. 62,839` vs `Rs. 63,339`; M.Tech: `Rs. 60,339` vs `Rs. 60,839`).
  - 2nd-Semester fees match (`Rs. 58,190` for B.Tech).
  - Non-AC Hostel fees match; `IB26.pdf` additionally documents **AC Hostel Rooms** (`Rs. 37,000` / `Rs. 32,000` for 1st-yr Boys & Girls).
- **General vs PMS vs TFW:** TFW waives tuition only (`B.Tech Sem 1: Rs. 30,929` vs `Rs. 68,429` General); `doc_0b7ef4b72fcf` loosely states `"100% fee concession"` for PMS whereas `fee_structures.json` shows non-zero `PMS (Total)` charges (`Rs. 21,119` B.Tech Sem 1).

## 2. Scholarships (`KB-2B`)
- **PMS Portal & Deadlines (`2025-26` vs `2026-27`):** `PMS 2025 Notice.pdf` (`06.08.2025`) used `scholarships.punjab.gov.in`; `Rev PMS 2026-27.pdf` (`03.09.2026`) directs both fresh and renewal SC applicants to **NSP (`https://scholarships.gov.in/`)**. Its `25.09.2026` hard-copy deadline is historical as of `2026-12-08`.
- **SHDF-SES Amount:** `IB26.pdf` p.21 lists `Rs. 33,000/yr`; GNDEC ERP notice (`2025-08-08`) lists `up to Rs. 40,000/yr`.
- **TFW vs EWS:** Explicitly kept distinct; no separate GNDEC EWS fee-concession policy is documented.
- **General NSP Schemes (`PM-USP`, `Saksham`) vs GNDEC-Listed Schemes:** Distinguished in `SOURCE_VERIFICATION_REPORT.md`.

## 3. Facilities (`KB-2A`)
- **Library Timings & Counts (`CONFLICT_UNRESOLVED`):** `IB26.pdf` p.13 (`8:00 AM–8:00 PM Mon–Fri`, `9:00 AM–5:00 PM Sat`, `97,507+` books) vs `https://library.gndec.ac.in/?q=node/2` (`Opening 07:30 AM–06:00 PM Mon–Fri`, `Circulation 10:00 AM–04:00 PM`, `97,586` volumes).
- **Hostel Caretaker Contacts:** `IB26.pdf` (2026) and `Helpline Hostel Querries.pdf` (`2025-26`) match and supersede undated `hostel_rules.html` / `Hostels_3.pdf` caretaker numbers.
- **Sports Charges & Timings:** `IB26.pdf` (`2026`) confirms facilities exist; `sports.gndec.ac.in/?q=node/9` (`© 2017`) fees/timings are quarantined in `kb2a_sports_timings_charges_2017_legacy` (`is_archived=True`).

## 4. Admissions (`KB-2C`)
- **Historical `2026` Dates vs Unverified `2027-28`:** June–Aug 2026 dates are marked historical; `https://admission.gndec.ac.in/` returned **HTTP 500** on `2026-12-08`, so `2027-28` dates are marked unverified.
- **Missing Admission Rules:** Exact JEE/LEET tie-breaking rules, 10+2 PCM minimum % cutoff, B.Voc/BCA-LEET detailed intake rules, and transport/bus fees remain unavailable from official sources.
