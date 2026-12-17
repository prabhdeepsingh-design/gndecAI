# KB-2D Cross-Collection Duplicate & Retrieval Competition Report

## 1. Document ID Uniqueness
- **Total Staged IDs:** `23` (`0` duplicate IDs within staging).
- **Collisions with Active DB (`337` docs):** `0`.

---

## 2. Exact & Near-Duplicate Analysis (`Jaccard >= 0.30`)

### A. Staged vs Active DB (`337` documents)
- **Result:** `0` document pairs reached `Jaccard >= 0.30`.
- **Semantic / Topic Overlap Requiring Awareness (Retrieval Competition):**
  1. `doc_2dac4bd300f5` (*Who is the Chief Warden at GNDEC?*) ↔ `kb2a_hostels_contacts_2026`: Keep **separate**; `kb2a_hostels_contacts_2026` covers all Wardens & Caretakers across Hostels 1, 2, 4, 5.
  2. `doc_0b7ef4b72fcf` (*Admissions & Quotas* in `admission_process.json`) ↔ `kb2b_pms_sc_punjab_gndec`, `kb2b_tfw_scheme_rules_and_coverage`, `kb2c_btech_first_year_and_counselling`: Keep **separate**; staged docs provide official `2026-27` PMS checklist/NSP update, TFW non-tuition breakdown, and B.Tech counselling details missing from `doc_0b7ef4b72fcf`.
  3. `doc_b557aeae6b16`, `doc_1dcd57cdb532`, `doc_4ae75a06983a` (`fee_structures.json` in DB) ↔ `kb2c_fees_2026_27_brochure_master`: Keep **separate** (`kb2c_fees_2026_27_brochure_master` carries the dated `2026-08-19` `IB26.pdf` summary, while `doc_b557aeae6b16` has Sem 1–8 General/PMS/TFW B.Tech rows). `kb2c_fees_bba_bca_bvoc_barch_bcom_leet_semesters` intentionally covers **only** the 5 programmes absent from the active DB.
  4. `doc_7e87608a2da3` & `doc_67c81e2dd4f6` (`learned_facts.json`, `dynamic_unverified` rural-quota web snippets in active DB): Already demoted (`trust_weight=0.50`); candidates for future quarantine/cleanup, not blocking KB-2 ingestion.

### B. Staged vs Staged (`23` documents)
Only **2** intra-stage pairs showed `Jaccard >= 0.30`:
1. `kb2b_scholarships_overview_directory` ↔ `kb2b_alumni_trust_and_need_based_aid` (`Jaccard = 0.301`): **Keep separate** — one is the 4-category overview directory, the other holds detailed trust/EWS rules.
2. `kb2c_fees_2026_27_brochure_master` ↔ `kb2c_fees_bba_bca_bvoc_barch_bcom_leet_semesters` (`Jaccard = 0.339`): **Keep separate** — one holds the dated `2026-27` `IB26.pdf` summary across all 9 programmes, the other holds Sem 1–10 General/PMS/TFW tables for the 5 missing programmes.

- **Merge Recommendation:** **None** of the 23 staged documents need to be merged; keeping them modular (`1–3` chunks each) improves RRF precision and avoids diluting dense embeddings.
