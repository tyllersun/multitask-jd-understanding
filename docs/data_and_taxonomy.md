[← Back to README](../README.md) · **English** | [繁體中文](./data_and_taxonomy.zh-TW.md)

**Chapters**: [Architecture & Mathematical Theory](./architecture.md) · [Zero-Gemini ACL, Hybrid OSR & Flywheel](./acl_and_osr.md) · [Empirical Benchmarks & Ablations](./benchmarks.md) · **Data Curation & V4→V5 Taxonomy**

---

# Data Curation Evolution (149.1K Clean Splits), Zero-Leakage & V4→V5 Taxonomy

![Cumulative Clean Human Data Curation & Golden 300 Impact](figures/fig7_data_curation_evolution.png)

* **Figure 7 ([`fig7_data_curation_evolution.png`](figures/fig7_data_curation_evolution.png))**: Cumulative growth of clean human-curated splits (`0` company overlap against holdout cohorts) and corresponding Golden 300 gains across Skill Strict F1, Role L2, and HYBRID Role L2.

### 5.1 Five-Layer Zero-Leakage & Quality Governance Contract
1. **Company-Normalized Disjoint Splits**: Locks `5,595`–`5,611` holdout companies (`Silver val/test`, `Golden 300`, `dev_frozen=1,098`, `tier1_test_frozen=1,633`, `flagged_test=20` across `16` unseen companies), enforcing `0` overlap.
2. **KG Entity & Corporate-Group Leakage Audit**: KG entity resolution over `107.8K` + `Golden 300` caught `178` cross-source alias `company_id`s (`402` rows / `13.26%`) and `205` `group_id`s (`520` rows / `17.16%`) missed by string normalization alone, motivating `KgCompanyResolver` in [`active_learning/flywheel_sampler.py`](../src/active_learning/flywheel_sampler.py).
3. **5-Band 64-Bit SimHash Near-Duplicate Filtering**: Enforces Hamming distance `> 4` against all holdout/train cohorts to eliminate cross-platform repost leaks.
4. **Per-Company Diversity Cap (`≤ 2`–`3` rows/wave)** + **Metadata Leakage Masking**: Prevents template memorization and masks cheating `taiwanjobs` industry strings (`89` rows).
5. **Surgical Head Loss Masking & Density QC**: Masks unannotated or drifted heads (`1,398` `sen` and `280` `mgr` in early Tier-1 supplement; `skill_pos_supervise=False` on sparse skill subsets while keeping `negated` spans) and blocks incoming waves with `< 4.5` skills/JD.

### 5.2 Dataset Evolution (`Silver Bootstrap` → `149.1K Clean V5 Corpus`)

| Data Wave | Diagnostic Motivation | Selection Design | Clean Split Counts |
|---|---|---|---|
| **Bootstrap Silver Corpus** | Initial multi-task training; later audited at `36.2%` FN poison & `12.5x` CJK suffix noise | LLM distillation + expansion | `roles_v8` (`22,590`), `bodies_v8` (`22,644`); test `2,135` / `1,997` |
| **Golden Dataset v1** ([`golden_v1_manifest.json`](../experiments/golden_eval/golden_v1_manifest.json)) | Zero-leakage blind human benchmark (`50` dual-annotated IAA `κ_L2 ≥ 0.80`, `κ_L1 ≥ 0.85`) | `CLEAR=184`, `HYBRID=103`, `BORDERLINE_OOT=4`, `OOT=9` | **`300`** JDs / **`2,244`** pos + **`11`** negated skills |
| **Error-Driven 2K Human Audit** ([`human_train_v1_manifest.json`](../experiments/golden_eval/human_train_v1_manifest.json)) | Fix weak CJK domains, OOT boundary, sibling confusions, ultra-long & negations | `P0=850` (CJK `550`, OOT `300`), `P1=650`, `P2=500` | **`1,753`** train + `240` dev (`1,993` clean) |
| **20K Detoxified Unified Split** | Replace poisoned silver skills + add Tier-1 labels (`12,452` cos) | Detox relabel (`12.5K`) + Hard BQ (`7.5K`) | **`19,486`** Unified (`16,753` tr / `1,098` dev / `1,633` test) |
| **Tier-1 & Tail Supplements** | Complete Tier-1; target AI Builder/Integrator, 16 tail L2, 5 weak ind, explicit negations | `Pack 1` (`2,391`) + `Pack 2` (`2,422`) + `Pack v2` (`3,453`) | **`27,820`** total (`25,019` tr + `50`/`20` flagged) |
| **50K Neural Active Learning** | Neural AL scaling (`384d` MPS scoring `74,521` candidates, `30,698` cos) | 8 buckets: Weak CJK `12K`, Hybrid `9.8K`, Tail Ind `9K`, Tail L2/OOT `6K`, etc. | **`77,820`** total (`74,917` tr + `152`/`20` flagged) |
| **20K Multi-Source Gap Closure** | Target EN non-104 ultra-long (`4.2K`), weak domain skills (`11.5K`), QF (`1.2K`), AI Integrator (`2K`) | `10,965` cos (`17,507` 104, `1,456` LinkedIn, `961` Cake) | **`97,820`** total (`94,760` tr + `309`/`20` flagged) |
| **10K ACL Hard-Case Mining** | Zero-Gemini ACL hard-case mining from `40,072` candidates (`8,181` cos, max `3/co`) | Conformal/MV `3K`, OSR/QF `1.5K`, Mgr/Sen `1.8K`, Ind `1.5K`, AI `987`, Grey Skills `1.2K` | **`107,820`** total (`104,700` tr + `369`/`20` flagged, `0` leak) |
| **55K Wave 5 (`V5` Expansion)** | `70,850` (`8.46%`) V9.9 OOT audit reveals `12` missing high-frequency TW occupations | `54,464` clean CSVs; `0` company/group overlap; `648` company-disjoint `v5_new12_test` | **`149,126`** unified (`139,425` KG-clean tr + `648` V5 test + `620`/`20` flagged) |

<details>
<summary>Expand Human Annotation Rules, 16 L1 / 81→93 L2 Role Taxonomy (V4→V5) & 17 Skill Categories</summary>

#### Three Core Annotation Rules
1. **Body Beats Title**: Assign the primary role based on `> 50%` of core daily responsibilities in `body`.
2. **Most Specific L2**: Prefer specific L2 labels (`backend_engineer`, `frontend_engineer`, `fullstack_engineer`, `mobile_engineer`) over generic `software_engineer` whenever supported by the text.
3. **Verbatim Skill Spans Only**: Copy minimal noun phrases verbatim from `body`, stripping modifiers like "familiarity with / ability / experience" (e.g., `"財務報表分析"` instead of `"熟悉財務報表分析能力"`), splitting conjunctions, excluding degrees/benefits, and tagging explicit exclusions (e.g., "React not required") as `assertion="negated"` to enforce `0%` leakage.

#### Complete Role Taxonomy (16 L1 / 81 L2 + `unknown` OOT)
- `commercial_customer` (5): `customer_success`, `customer_support`, `implementation_consultant`, `marketing`, `sales`
- `construction_mep_ehs` (5): `architect_interior_designer`, `automotive_maintenance_technician`, `civil_construction_engineer`, `ehs_safety_specialist`, `mep_electrical_technician`
- `corporate` (8): `administrative_assistant`, `finance_accounting`, `financial_services_broker`, `hr`, `legal`, `operations`, `patent_ip_specialist`, `recruiter`
- `data_ai` (5): `ai_researcher`, `data_analyst`, `data_engineer`, `data_scientist`, `ml_engineer`
- `education_research` (3): `education_support`, `research`, `teacher`
- `facility_security_transport` (4): `cleaner_housekeeper`, `driver_delivery`, `property_management`, `security_guard`
- `hardware_semiconductor` (5): `embedded_engineer`, `field_application_engineer`, `firmware_engineer`, `hardware_engineer`, `ic_design_engineer`
- `healthcare` (5): `care_worker`, `nurse`, `pharmacist`, `physician`, `social_worker_counselor`
- `it_cloud_security` (8): `cloud_engineer`, `database_administrator`, `devops_engineer`, `it_support`, `network_engineer`, `security_engineer`, `sre`, `system_administrator`
- `manufacturing_engineering` (6): `equipment_engineer`, `facilities_engineer`, `manufacturing_quality_engineer`, `mechanical_engineer`, `process_engineer`, `production_operator`
- `media_creative_content` (3): `content_editor_translator`, `host_performer_creator`, `video_photo_producer`
- `product_project_design` (6): `business_analyst`, `graphic_designer`, `product_manager`, `project_manager`, `ui_designer`, `ux_designer`
- `retail_hospitality` (5): `cook`, `food_service_worker`, `hotel_front_desk`, `retail_associate`, `store_manager`
- `software` (6): `backend_engineer`, `frontend_engineer`, `fullstack_engineer`, `mobile_engineer`, `qa_engineer`, `software_engineer`
- `supply_chain` (4): `logistics_specialist`, `procurement_specialist`, `supply_chain_planner`, `warehouse_operator`
- `wellness_personal_service` (3): `beauty_hair_specialist`, `fitness_sports_coach`, `pet_groomer_vet`

#### V5 Expansion Additions (`+12` L2 Roles → `job-role-v5`: `16` L1 / `93` L2 + `unknown` OOT)
- `commercial_customer` (`+2`): `aesthetic_fitness_consultant`, `sales_assistant_trade`
- `construction_mep_ehs` (`+2`): `real_estate_land_developer` (normalized under `construction_mep_ehs` to keep 16 L1 families), `skilled_trades_technician`
- `corporate` (`+3`): `general_affairs_secretary`, `insurance_underwriting_claims`, `part_time_general_intern`
- `hardware_semiconductor` (`+1`): `electrical_control_rd_engineer`
- `healthcare` (`+4`): `allied_health_specialist`, `dental_clinic_assistant`, `optometrist`, `rehab_therapist`

#### 17 Skill Categories (`skill_category`) & 4 Assertions (`assertion`)
- **Categories**: `programming_language`, `framework`, `database`, `cloud`, `devops`, `data`, `security`, `hardware`, `design`, `office`, `natural_language`, `business`, `finance_legal`, `healthcare_clinical`, `construction_mep`, `soft_skill`, `other`.
- **Assertions**: `required`, `preferred`, `mentioned`, `negated`.

</details>
