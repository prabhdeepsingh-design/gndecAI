# KB-2C Duplicate Check & Conflict Report

## 1. Duplicate Check Against Active DB (`337` docs) & Staging (`KB-2A`, `KB-2B`)
- **`doc_id` Collisions:** `0` collisions with `data/gndec_assistant.db`, `KB-2A` (`10` docs), or `KB-2B` (`6` docs).
- **Content Overlap:**
  - Active DB already holds `doc_b557aeae6b16` (`B.Tech` Sem 1–8), `doc_1dcd57cdb532` (`MBA/MCA`), and `doc_4ae75a06983a` (`M.Tech`) from `fee_structures.json`. Therefore `kb2c_fees_bba_bca_bvoc_barch_bcom_leet_semesters` stages **only** the 5 missing programmes (`B.Tech LEET`, `BBA/BCA`, `B.Voc`, `B.Arch`, `B.Com`) instead of duplicating `B.Tech`/`MBA`/`M.Tech` full tables.
  - Active DB has `doc_44b14404bc1b`, `doc_0b7ef4b72fcf`, `doc_1712d9334d32`, `doc_578d40d58f78` (`admission_process.json`); KB-2C adds structured, URL-backed `B.Tech 1st Year`, `LEET`, `Document Checklist`, and `Other Programmes` records with explicit `2026-12-08` session status (`2026` dates historical, next session unverified).

---

## 2. Conflicting Fee Figures (`IB26.pdf` 2026-27 vs `Fee_Structure.php`)

| Programme | `IB26.pdf` p.23 (`2026-08-19`, 2026-27) 1st / 2nd Sem | `Fee_Structure.php` (`fee_structures.json`, Undated) 1st / 2nd Sem | Difference |
|---|---:|---:|---:|
| **B.Tech (1st Year)** | `Rs. 67,929` / `Rs. 58,190` | `Rs. 68,429` / `Rs. 58,190` | `-Rs. 500` in 1st Sem (`IB26` lower) |
| **B.Arch** | `Rs. 54,039` / `Rs. 43,300` | `Rs. 54,539` / `Rs. 43,300` | `-Rs. 500` in 1st Sem |
| **BCA** | `Rs. 46,889` / `Rs. 37,150` | `Rs. 47,389` / `Rs. 37,150` | `-Rs. 500` in 1st Sem |
| **BBA** | `Rs. 46,889` / `Rs. 37,150` | `Rs. 47,389` / `Rs. 37,150` | `-Rs. 500` in 1st Sem |
| **B.Voc (Interior Design)** | `Rs. 56,339` / `Rs. 47,600` | `Rs. 56,839` / `Rs. 47,600` | `-Rs. 500` in 1st Sem |
| **B.Com** | `Rs. 46,439` / `Rs. 37,700` | `Rs. 46,939` / `Rs. 37,700` | `-Rs. 500` in 1st Sem |
| **M.Tech** | `Rs. 60,339` / `Rs. 50,600` | `Rs. 60,839` / `Rs. 50,600` | `-Rs. 500` in 1st Sem |
| **MBA / MCA** | `Rs. 62,839` / `Rs. 53,100` | `Rs. 63,339` / `Rs. 53,100` | `-Rs. 500` in 1st Sem |
| **Hostel Non-AC** | Matches `fee_structures.json` (`20,300 / 15,300` Boys; `17,900 / 12,900` Girls) | Matches | `Rs. 0` |
| **Hostel AC (1st Yr)** | `Rs. 37,000` / `Rs. 32,000` | Not listed in `fee_structures.json` | New in `IB26.pdf` |

- **Note:** Both `IB26.pdf` (`2026-27`, `2026-08-19`) and `Fee_Structure.php` figures are preserved transparently; never silently overwrite one with the other.
- **Note on Historical Schedules:** `learned_facts.json` (`doc_7e87608a2da3`, `doc_67c81e2dd4f6`) in the active DB remains `dynamic_unverified` and is superseded by curated `admission_process.json` + `kb2c_*` records.
