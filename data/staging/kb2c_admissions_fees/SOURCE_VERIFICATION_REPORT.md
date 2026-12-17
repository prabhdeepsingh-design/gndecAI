# KB-2C Source Verification Report — GNDEC Admissions & Fee Structures

**Date Accessed:** `2026-12-08`  
**Staging Folder:** `data/staging/kb2c_admissions_fees/`

---

## Verified Official Primary Sources Used

| # | Source Title | Exact URL | Publication / Update Date | Session | Reliability & Status |
|---|---|---|---|---|---|
| 1 | **GNDEC Information Brochure 2026 (`IB26.pdf`, pp.23, 57)** | `https://gndec.ac.in/sites/default/files/IB26.pdf` | `2026-08-19` | `2026-27` | `verified_official` (`current`) — Official `*FEE STRUCTURE 2026-27` (all 9 programmes, Non-AC & AC hostel fees, security refund rule), B.Arch CoA/IKGPTU eligibility & 50:50 NATA merit (`p.57` notes 2025-26 wording inside B.Arch block) |
| 2 | **GNDEC Admission Process Corpus (`admission_process.json`, 9 records)** | `https://admission.gndec.ac.in/` | Undated (prior verified crawl; portal HTTP 500 on `2026-12-08`) | `2025-26 / 2026-27` | `verified_official` — Only 4 of 9 records are in active `gndec_assistant.db`; remaining 5 (B.Tech 1st yr, LEET, M.Tech/MBA/MCA, B.Arch, Entrance Exams) used to stage non-duplicative KB-2C records |
| 3 | **GNDEC Fee Structure Table (`fee_structures.json` via `Fee_Structure.php`)** | `https://admission.gndec.ac.in/Fee_Structure.php` | Undated (in repo; live URL returned 51-byte shell on `2026-12-08`) | Prior/current portal table | `verified_official` — Only 3 of 8 records (`B.Tech`, `MBA/MCA`, `M.Tech`) are in active DB; 5 missing programmes (`BBA/BCA`, `B.Voc`, `B.Arch`, `B.Com`, `B.Tech LEET`) staged in `kb2c_fees_*` |
| 4 | **GNDEC Revised PMS Notice (`Rev PMS 2026-27.pdf`)** | `https://gndec.ac.in/sites/default/files/Rev%20PMS%202026-27.pdf` | `2026-09-03` | `2026-27` | `verified_official` — Cross-referenced for PMS scholarship document requirements |

---

## Live Official URLs Checked on `2026-12-08` That Were Unavailable
- `https://admission.gndec.ac.in/` → **HTTP 500 Internal Server Error**
- `https://admission.gndec.ac.in/admission/` → **HTTP 500 Internal Server Error**
- `https://admission.gndec.ac.in/admission_web/` → **HTTP 500 Internal Server Error**
- `https://admission.gndec.ac.in/admission_direct/` → **HTTP 500 Internal Server Error**
- `https://admission.gndec.ac.in/Fee_Structure.php` → Returned empty 51-character body.
- Third-party college portals (`shiksha`, `careers360`, etc.): Excluded.
