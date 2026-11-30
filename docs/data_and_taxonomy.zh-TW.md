[← 返回首頁 README](../README.zh-TW.md) · [English](./data_and_taxonomy.md) | **繁體中文**

**技術專章**：[系統架構與數學理論](./architecture.zh-TW.md) · [Zero-Gemini ACL、Hybrid OSR 與主動學習飛輪](./acl_and_osr.zh-TW.md) · [完整實證基準與消融研究](./benchmarks.zh-TW.md) · **資料演進、零洩漏治理與 V4→V5 體系**

---

# 資料演進史（149.1K 潔淨切分）、零洩漏治理與 V4→V5 職類體系

![累積潔淨人工資料演化與 Golden 300 效能推進](figures/fig7_data_curation_evolution.png)

* **圖 7（[`fig7_data_curation_evolution.png`](figures/fig7_data_curation_evolution.png)）**：潔淨人工訓練集累積進程（與鎖定 holdout 公司 `0` 重疊）及其在全盲 Golden 300 推動 Skill Strict F1、Role L2 與 HYBRID Role L2 連續躍升之實證。

### 5.1 五層零洩漏資料防線與品質治理契約
1. **公司正規化全域零重疊**：鎖定 `5,595`–`5,611` 家 holdout 公司（涵蓋 `Silver val/test`、`Golden 300`、`dev_frozen=1,098`、`tier1_test_frozen=1,633`、`flagged_test=20` 對應 `16` 家未見公司），嚴格維持 `0` 重疊。
2. **KG 實體與企業集團防洩漏稽核**：對 `107.8K` + `Golden 300` 執行 KG 實體比對，發現純字串正規化遺漏 `178` 個跨來源 `company_id`（`402` 列 / `13.26%`）與 `205` 個 `group_id`（`520` 列 / `17.16%`），進而於 [`active_learning/flywheel_sampler.py`](../src/active_learning/flywheel_sampler.py) 實作 `KgCompanyResolver` 雙層封鎖。
3. **5-Band 64-Bit SimHash 近重複剔除**：所有歷史訓練集與評估集間維持 Hamming 距離 `> 4`，阻斷轉載與換標題重貼洩漏。
4. **每公司配額上限（`≤ 2`–`3` 筆／波）+ 站方 Metadata 洩漏遮蔽**：防止背誦大廠制式模板，並屏蔽過度洩漏標籤的 `taiwanjobs` 原始欄位（`89` 筆）。
5. **外科式損失遮罩與密度防漂移閘門**：針對早期 Tier-1 補標未涵蓋欄位設定 `1,398` `sen` / `280` `mgr` 遮罩；針對稀疏正技能批次保留 `negated` span 而遮蔽 `skill_pos_supervise`；對新回收 CSV 強制攔截低於 `4.5` 技能／篇之標註漂移。

### 5.2 資料波次演進總覽（`銀標起步` → `149.1K V5 全量潔淨語料`）

| 資料波次 | 觸發補料的診斷痛點 | 定向選樣策略 | 潔淨規模與切分 |
|---|---|---|---|
| **銀標起步語料** | 早期起步資料；後經稽核含 `36.2%` 漏標毒害與 `12.5x` 詞尾雜訊 | LLM 蒸餾 + 擴增 | `roles_v8` (`22,590`)、`bodies_v8` (`22,644`)；測試 `2,135` / `1,997` |
| **Golden Dataset v1**（[`golden_v1_manifest.json`](../experiments/golden_eval/golden_v1_manifest.json)） | 零洩漏全盲黃金評測尺規（`50` 筆雙人 IAA `κ_L2 ≥ 0.80`, `κ_L1 ≥ 0.85`） | `CLEAR=184`、`HYBRID=103`、`BORDERLINE_OOT=4`、`OOT=9` | **`300`** 筆 / **`2,244`** 正例 + **`11`** 否定技能 |
| **誤差導向 2K 人工稽核**（[`human_train_v1_manifest.json`](../experiments/golden_eval/human_train_v1_manifest.json)） | 補強 CJK 弱領域、OOT 邊界、兄弟混淆、超長文與否定語氣 | `P0=850`（CJK `550`, OOT `300`）、`P1=650`、`P2=500` | **`1,753`** train + `240` dev（`1,993` 潔淨列） |
| **20K 去毒統一人工集** | 徹底清除銀標毒害並新增 Tier-1 標註（`12,452` 家公司） | 去毒重標（`12.5K`）+ 高難抽樣（`7.5K`） | **`19,486`** Unified（`16,753` tr / `1,098` dev / `1,633` test） |
| **Tier-1 與長尾補強包** | 補齊 Tier-1；補強 AI Builder/Integrator、16 個長尾 L2、5 弱勢產業與明確技能否定 | `Pack 1` (`2,391`) + `Pack 2` (`2,422`) + `Pack v2` (`3,453`) | **`27,820`** 總計（`25,019` tr + `50`/`20` 異常列） |
| **50K 神經主動學習** | 以 `384d` MPS 評分 `74,521` 候選集擴容至 `75K`（`30,698` 家未見公司） | 8 桶定向：Weak CJK `12K`、Hybrid `9.8K`、Tail Ind `9K`、Tail L2/OOT `6K` 等 | **`77,820`** 總計（`74,917` tr + `152`/`20` 異常列） |
| **20K 多來源補洞** | 鎖定非 104 英文超長文（`4.2K`）、弱域技能（`11.5K`）、QF 異常（`1.2K`）、AI Integrator（`2K`） | `10,965` 家公司（`17,507` 104、`1,456` LinkedIn、`961` Cake） | **`97,820`** 總計（`94,760` tr + `309`/`20` 異常列） |
| **10K ACL 困難樣本挖掘** | Zero-Gemini ACL 困難樣本挖掘（自 `40,072` 候選挑出 `8,181` 家公司，每公司 `≤ 3`） | Conformal/MV `3K`、OSR/QF `1.5K`、Mgr/Sen `1.8K`、Ind `1.5K`、AI `987`、Grey Skills `1.2K` | **`107,820`** 總計（`104,700` tr + `369`/`20` 異常列，`0` 洩漏） |
| **55K Wave 5（`V5` 體系擴展）** | V9.9 全庫審計發現 `70,850`（`8.46%`）OOT 中包含 12 類台灣高頻缺失職位 | `54,464` 筆原生 CSV；KG 實體／集團零重疊 + 648 筆 `v5_new12_test` 盲測 | **`149,126`** 統一集（`139,425` KG 潔淨 tr + `648` V5 test + `620`/`20` 異常列） |

<details>
<summary>展開人工標註三大鐵則、16 L1 / 81→93 L2 職類表（V4→V5）與 17 類技能定義</summary>

#### 人工標註三大鐵則
1. **內文職責優先於標題（Body Beats Title）**：以 `body` 日常工作佔比 `> 50%` 決定核心職類。
2. **最精準單一 L2（Most Specific L2）**：可歸入 `backend_engineer`／`frontend_engineer`／`fullstack_engineer`／`mobile_engineer` 時不退回泛稱 `software_engineer`。
3. **技能原文逐字一致（Verbatim Only）**：直接複製原文最小名詞片語，剝除「熟悉／能力／經驗／佳」等修飾語（例如僅標 `"財務報表分析"` 而非 `"熟悉財務報表分析能力"`），並列詞拆開、不標學歷／福利；明確否定（如「不需具備 React」）標為 `assertion="negated"` 以強制測試 `0%` 洩漏。

#### V4 完整職類體系（16 L1 / 81 L2 + `unknown` OOT）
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

#### V5 體系擴展新增（`+12` 個 L2 職類 → `job-role-v5`：`16` L1 / `93` L2 + `unknown` OOT）
- `commercial_customer` (`+2`): `aesthetic_fitness_consultant`, `sales_assistant_trade`
- `construction_mep_ehs` (`+2`): `real_estate_land_developer`（正規化歸入 `construction_mep_ehs` 以維持 16 個 L1 家族）, `skilled_trades_technician`
- `corporate` (`+3`): `general_affairs_secretary`, `insurance_underwriting_claims`, `part_time_general_intern`
- `hardware_semiconductor` (`+1`): `electrical_control_rd_engineer`
- `healthcare` (`+4`): `allied_health_specialist`, `dental_clinic_assistant`, `optometrist`, `rehab_therapist`

#### 17 大技能類別（`skill_category`）與 4 語氣（`assertion`）
- **類別**：`programming_language`, `framework`, `database`, `cloud`, `devops`, `data`, `security`, `hardware`, `design`, `office`, `natural_language`, `business`, `finance_legal`, `healthcare_clinical`, `construction_mep`, `soft_skill`, `other`。
- **語氣**：`required`（必要）、`preferred`（加分）、`mentioned`（工具環境提及）、`negated`（明確不需要）。

</details>
