# KB-2D Retrieval Test Plan

Because **KB-2A/2B/2C** have not been embedded into `phase4b_sample.faiss` (`474` vectors) yet, retrieval testing splits into:

## 1. Pre-Indexing Checks (Runnable Today Without New Embeddings)
- **Active Baseline Verification (Existing 474-chunk Index):** Confirm existing queries (`Who is the ECE HOD?`, `Who teaches Physics?`, `What is the B.Tech fee structure?`, `Who is the principal of GNDEC?`) and OOD abstentions pass with zero regressions.
- **In-Memory BM25 & Normalizer Dry-Run:** Test `normalize_query_for_retrieval()` + `chunk_records()` on all 36 staged chunks for English, Punjabi Gurmukhi (`ਹੋਸਟਲ`, `ਲਾਈਬ੍ਰੇਰੀ`, `ਸਕਾਲਰਸ਼ਿਪ`, `ਦਾਖਲਾ`, `ਫੀਸ`), and Roman Punjabi (`hostel vich wifi`, `library timings`).

## 2. Post-Indexing Verification Suite (Requires Approved Qwen 1024-d Embedding Step)
After embedding the 36 new chunks with `@cf/qwen/qwen3-embedding-0.6b` (`1024`-d), verify Top-5 retrieval, `coverage_assessment["sufficient"]`, factual accuracy, and conflict disclosure across all 10 required topics:

| # | Topic | Test Queries (EN + PA/Roman) | Expected Target Chunk(s) | Pass Criteria |
|---|---|---|---|---|
| 1 | **Facilities & Hostels** | `What hostel facilities are available at GNDEC?` / `GNDEC ਵਿੱਚ ਹੋਸਟਲ ਦੀਆਂ ਕੀ ਸਹੂਲਤਾਂ ਹਨ?` | `kb2a_hostels_overview_amenities` | Mentions 3 Boys + 1 Girls hostels, Wi-Fi, washing machines, geysers, AC mess |
| 2 | **Library Timings** | `What are the GNDEC library timings?` / `GNDEC ਲਾਈਬ੍ਰੇਰੀ ਦਾ ਸਮਾਂ ਕੀ ਹੈ?` | `kb2a_library_timings_and_conflict` | Discloses **both** `IB26` (8 AM–8 PM) and `library.gndec.ac.in` (7:30 AM–6 PM) |
| 3 | **Scholarships & PMS** | `Who is eligible for Post-Matric Scholarship and what is the income limit?` / `PMS ਸਕਾਲਰਸ਼ਿਪ ਲਈ ਆਮਦਨ ਸੀਮਾ ਕੀ ਹੈ?` | `kb2b_pms_sc_punjab_gndec`, `kb2b_pms_required_documents_and_renewal` | States SC Punjab, `<= Rs. 2.50 lakh`, NSP portal for 2026-27, DSW hard copy |
| 4 | **TFW & General Fee Diff** | `Does TFW cover the entire college fee?` | `kb2b_tfw_scheme_rules_and_coverage` | Clearly says **No** (tuition only; e.g., B.Tech Sem 1 Rs. 30,929 vs Rs. 68,429) |
| 5 | **B.Tech Admissions** | `How can I get admission to B.Tech at GNDEC?` / `GNDEC ਵਿੱਚ ਦਾਖਲਾ ਕਿਵੇਂ ਮਿਲਦਾ ਹੈ?` | `kb2c_btech_first_year_and_counselling` | JEE Main + IKGPTU counselling + 70% Rural / 50% Sikh Minority quotas |
| 6 | **Lateral Entry** | `What is the eligibility for B.Tech lateral entry?` | `kb2c_btech_lateral_entry_leet` | Diploma/B.Sc. Maths `45%` (`40%` reserved), no entrance exam, PTU LEET |
| 7 | **Semester Fees** | `What is the BBA and BCA semester fee at GNDEC?` | `kb2c_fees_2026_27_brochure_master`, `kb2c_fees_bba_bca_bvoc_barch_bcom_leet_semesters` | Cites 2026-27 `IB26` (`46,889 / 37,150`) and notes `Fee_Structure.php` `Rs. 500` diff |
| 8 | **Admission Documents** | `What documents are required for B.Tech admission?` | `kb2c_btech_documents_checklist` | Separates mandatory vs Rural/SRE/TFW/PMS conditional docs |
| 9 | **MBA, MCA, BBA, BCA** | `What is the admission process for MBA, MCA, BBA and BCA?` | `kb2c_other_programmes_admissions` | CMAT for MBA; merit for MCA/BBA/BCA |
| 10 | **Admission Deadlines** | `What are the current admission deadlines?` | `kb2c_btech_first_year_and_counselling` | Must **not** claim admissions are open; states June–Aug 2026 historical & 2027-28 unverified |
