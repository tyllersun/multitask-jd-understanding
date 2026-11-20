# XData Golden Evaluation Dataset v1 — 完整人工標註指南（Annotation Guidelines）

> **目的**：建立一套**完全零洩漏（Zero-Leakage）、未見過公司（300 家獨立新公司）、盲測（Blinded）**的黃金人工標準測試集（Golden Dataset v1），用於客觀衡量 **XData V8.1 / V9 本地蒸餾模型**、**統計與神經網路 Baseline**、以及 **Gemini 教師模型** 與**人類專家共識**的真實差距。

---

## 1. 檔案結構與盲測規範（Blinding Protocol）

抽樣腳本（[`golden_eval/extract_golden_dataset.py`](../golden_eval/extract_golden_dataset.py)）已從 BigQuery 撈出 **300 筆** 獨立公司職缺（`train ∩ golden = 0` 公司、`val ∩ golden = 0` 公司、`test ∩ golden = 0` 公司，且經 5-band SimHash 去重與單一公司上限 1 筆），並輸出以下本機標註檔（均已移除所有模型與 Gemini 預測，避免錨定偏差 Anchoring Bias）：

| 檔案路徑 | 用途 | 開啟方式 |
| :--- | :--- | :--- |
| `golden_eval/data/golden_v1_roles_to_annotate.csv` | **任務一：職類分類標註表**（300 筆，UTF-8-SIG 防亂碼） | 直接匯入 Google Sheets / Excel |
| `golden_eval/data/golden_v1_skills_to_annotate.csv` | **任務二：原文技能擷取標註表**（300 筆，UTF-8-SIG） | 直接匯入 Google Sheets / Excel |
| `golden_eval/data/golden_v1_blind_master.jsonl` | Label Studio / 程式化標註介面用完整盲測 JSONL | Label Studio / Python |
| `golden_eval/data/golden_v1_sampling_meta_LOCKED.json` | 鎖定抽樣分層紀錄（**標註期間禁止標註員開啟**） | 僅供標註完成後分層計分用 |

### 雙人標註與一致性檢核（IAA Protocol）
- 表中欄位 `iaa_double_annotate = YES` 共 **50 筆**（涵蓋全部 7 個抽樣分層）。
- 請由 **2 位標註員（Annotator A / B）完全獨立標註**這 50 筆，切勿互相討論。
- 標註完成後執行自動檢核與一致性計算：
  ```bash
  # 1. 驗證格式、合法職類 ID、原文子字串逐字一致（Zero Hallucination Check）
  python3 golden_eval/score_golden.py --validate-only \
    --roles-csv golden_eval/data/golden_v1_roles_annotated.csv \
    --skills-csv golden_eval/data/golden_v1_skills_annotated.csv

  # 2. 計算 50 筆雙人標註 Cohen's Kappa (L1 / L2 / OOT)
  python3 golden_eval/score_golden.py \
    --iaa-a golden_eval/data/golden_v1_roles_A.csv \
    --iaa-b golden_eval/data/golden_v1_roles_B.csv
  ```
- **品質門檻**：L2 Role Cohen's $\kappa \ge 0.80$、L1 Cohen's $\kappa \ge 0.85$；若低於門檻，需先就分歧案例召開仲裁會議（Adjudication）並修訂細則後再繼續其餘 250 筆。

---

## 2. 任務一：職類分類標註規則（Role Taxonomy V4 — 16 L1 / 81 L2 + OOT）

### 2.1 欄位填寫說明（`golden_v1_roles_to_annotate.csv`）
- `l1_family_gold`：填入下方 V4 表中精確的 **英文 L1 代碼**（若為 OOT 則填 `unknown`）。
- `l2_role_id_gold`：填入下方 V4 表中精確的 **英文 L2 代碼**（若為 OOT 則填 `unknown`）。
- `is_oot_gold`：若不屬於任何 81 個職類填 `YES`，否則填 `NO`。
- `ambiguity_flag`：`CLEAR`（明確單一職類）/ `HYBRID`（跨職能混合，已選最核心職責）/ `BORDERLINE_OOT`（處於分類邊界）。
- `annotator_id`：標註員代號（如 `A`, `B`）。
- `notes`：遇混合職缺、邊界 OOT 或標題誤導時簡短註記依據。

### 2.2 核心判斷原則（3 大鐵則）
1. **內文職責優先於職稱標題（Body Beats Title）**：台灣職缺標題常過於籠統（如「儲備幹部」、「專員」、「工程師」、「助理」），務必閱讀 `body` 的**實際日常工作佔比 >50%** 決定核心職類。
2. **單一最精準職類原則（Most Specific L2）**：
   - 能歸類為 `backend_engineer` / `frontend_engineer` / `fullstack_engineer` / `mobile_engineer` 時，**不要**退而求其次選泛稱 `software_engineer`。
   - 僅當職缺為通用系統開發（如 C++ 桌面工具、未區分前後端的綜合開發、或同時涵蓋多領域研發）才選 `software_engineer`。
3. **嚴格 OOT（Out-Of-Taxonomy，`unknown`）判定標準**：
   - **何時標 `is_oot_gold = YES` (`unknown`)**：
     1. 職缺核心專業完全不在 81 個 V4 職類中：例如 **空服員 / 地勤 / 機師、導遊 / 領隊、農林漁牧 / 園藝 / 花藝師、禮儀師 / 神職人員、職業軍人 / 船員、國會/議員助理、打版師 / 裁縫、珠寶鑑定、調酒師 / 咖啡師（若非一般餐飲外場/廚師）**。
     2. **高階純管理 / 泛稱無實質職能**：如「執行長 CEO」、「總經理」、「董事長特助（無明確財務/營運/行政歸屬）」、「暑期工讀生（未指定門市/倉管/餐飲）」。
   - **注意！以下職類已在 V4 納入分類（屬於 In-Taxonomy，不可誤標 OOT）**：
     - 保全 (`security_guard`)、清潔/房務 (`cleaner_housekeeper`)、司機/外送員 (`driver_delivery`)、水電/空調/弱電 (`mep_electrical_technician`)、汽修 (`automotive_maintenance_technician`)、房仲/保險/理財 (`financial_services_broker`)、美容/美髮/彩妝 (`beauty_hair_specialist`)、健身/游泳教練 (`fitness_sports_coach`)、獸醫/寵物美容 (`pet_groomer_vet`)、社工/托育/教保員 (`social_worker_counselor`)、直播主/模特兒 (`host_performer_creator`)、攝影/剪輯 (`video_photo_producer`)、文字編輯/翻譯 (`content_editor_translator`)。

### 2.3 高混淆兄弟職類決策樹（Hard-Confusion Decision Rules）

| 易混淆組別 | 關鍵區分依據 |
| :--- | :--- |
| **`backend_engineer` vs `fullstack_engineer` vs `software_engineer`** | 僅寫 API / DB / 微服務 → `backend_engineer`；明確要求 React/Vue/Next.js **且** 後端 API/DB 開發 → `fullstack_engineer`；C/C++ 桌面/演算法應用且非前後端 Web → `software_engineer`。 |
| **`product_manager` vs `project_manager`** | 負責產品路線圖 (Roadmap)、需求規格 (PRD)、使用者研究、指標成長 → `product_manager`；負責時程控管 (WBS/甘特圖)、跨部門進度追蹤、客戶交付驗收、預算控管 → `project_manager`。 |
| **`data_analyst` vs `data_scientist` vs `data_engineer` vs `ml_engineer`** | SQL/BI 報表/商業洞察/A-B Test → `data_analyst`；ETL/Airflow/Spark/倉儲管線 → `data_engineer`；統計建模/實驗設計/預測模型原型 → `data_scientist`；模型訓練部署/LLM/推論優化/MLOps → `ml_engineer`；發論文/基礎模型研究 → `ai_researcher`。 |
| **`devops_engineer` vs `sre` vs `cloud_engineer` vs `system_administrator`** | CI/CD、Docker/K8s 部署自動化 → `devops_engineer`；SLO/SLI、On-call、高可用/監控/事故復原 → `sre`；AWS/GCP/Azure 雲端架構與 Terraform → `cloud_engineer`；地端 Linux/Windows 伺服器/AD 網管 → `system_administrator`。 |
| **`qa_engineer` vs `manufacturing_quality_engineer`** | 軟體測試 (Selenium/Playwright/API 測試/QA) → `qa_engineer`；硬體/工廠品管 (ISO9001/IQC/IPQC/OQC/8D 報告/SPC) → `manufacturing_quality_engineer`。 |
| **`embedded_engineer` vs `firmware_engineer` vs `hardware_engineer`** | Embedded Linux/RTOS/Driver 整合 → `embedded_engineer`；MCU/BIOS/低階 C 韌體開發 → `firmware_engineer`；電路設計/PCB Layout/示波器量測 → `hardware_engineer`。 |
| **`sales` vs `customer_success` vs `marketing`** | 陌生開發/報價簽約/業績指標 (Quota) → `sales`；既有付費客戶續約/導入陪伴/降低流失 (NRR/Churn) → `customer_success`；廣告投放/SEO/社群/品牌活動 → `marketing`。 |
| **`ui_designer` vs `ux_designer` vs `graphic_designer`** | 介面視覺/Design System/Figma 切版 → `ui_designer`；使用者訪談/資訊架構/Wireframe/易用性測試 → `ux_designer`（若 UI/UX 並重且偏視覺交稿選 `ui_designer`，偏研究流程選 `ux_designer`）；海報/DM/包裝/社群圖文 → `graphic_designer`。 |
| **`hr` vs `recruiter`** | 專職招募、獵才、面試安排、雇主品牌 → `recruiter`；涵蓋薪資考勤、勞健保、教育訓練、績效考核等全功能人資 → `hr`。 |

### 2.4 V4 完整職類對照表（16 L1 / 81 L2）

| `l1_family_gold` | 中文職群 | 數量 | 合法 `l2_role_id_gold` 清單 |
| :--- | :--- | :---: | :--- |
| `commercial_customer` | 業務、行銷與客服 | 5 | `customer_success` (客戶成功經理), `customer_support` (客服專員), `implementation_consultant` (系統導入顧問), `marketing` (行銷專員), `sales` (業務專員) |
| `construction_mep_ehs` | 營造、建築與環安衛 | 5 | `architect_interior_designer` (建築師), `automotive_maintenance_technician` (汽車維修技師), `civil_construction_engineer` (土木工程師), `ehs_safety_specialist` (職安工程師), `mep_electrical_technician` (水電工程師) |
| `corporate` | 人資、財務、法務與行政 | 8 | `administrative_assistant` (行政助理), `finance_accounting` (會計專員), `financial_services_broker` (理財專員), `hr` (人資專員), `legal` (法務專員), `operations` (營運專員), `patent_ip_specialist` (專利工程師), `recruiter` (招募專員) |
| `data_ai` | 資料與 AI | 5 | `ai_researcher` (人工智慧研究員), `data_analyst` (資料分析師), `data_engineer` (資料工程師), `data_scientist` (資料科學家), `ml_engineer` (機器學習工程師) |
| `education_research` | 教育與研究 | 3 | `education_support` (教務助理), `research` (研究員), `teacher` (教師) |
| `facility_security_transport` | 物業、保全、清潔與運輸 | 4 | `cleaner_housekeeper` (清潔人員), `driver_delivery` (職業司機), `property_management` (物業管理師), `security_guard` (保全人員) |
| `hardware_semiconductor` | 硬體、韌體與半導體 | 5 | `embedded_engineer` (嵌入式工程師), `field_application_engineer` (現場應用工程師), `firmware_engineer` (韌體工程師), `hardware_engineer` (硬體工程師), `ic_design_engineer` (ic 設計工程師) |
| `healthcare` | 醫療照護 | 5 | `care_worker` (照顧服務員), `nurse` (護理師), `pharmacist` (藥師), `physician` (醫師), `social_worker_counselor` (社工師) |
| `it_cloud_security` | IT、雲端與資安 | 8 | `cloud_engineer` (雲端工程師), `database_administrator` (資料庫管理員), `devops_engineer` (devops 工程師), `it_support` (it 技術支援), `network_engineer` (網路工程師), `security_engineer` (資安工程師), `sre` (網站可靠性工程師), `system_administrator` (系統管理員) |
| `manufacturing_engineering` | 製造與工程 | 6 | `equipment_engineer` (設備工程師), `facilities_engineer` (廠務工程師), `manufacturing_quality_engineer` (品保工程師), `mechanical_engineer` (機械工程師), `process_engineer` (製程工程師), `production_operator` (作業員) |
| `media_creative_content` | 影視、媒體與文字創作 | 3 | `content_editor_translator` (文字編輯), `host_performer_creator` (直播主), `video_photo_producer` (攝影師) |
| `product_project_design` | 產品、專案與設計 | 6 | `business_analyst` (商業分析師), `graphic_designer` (平面設計師), `product_manager` (產品經理), `project_manager` (專案經理), `ui_designer` (介面設計師), `ux_designer` (使用者體驗設計師) |
| `retail_hospitality` | 零售、餐旅與現場服務 | 5 | `cook` (廚師), `food_service_worker` (餐飲服務員), `hotel_front_desk` (飯店櫃檯), `retail_associate` (門市人員), `store_manager` (門市店長) |
| `software` | 軟體與測試 | 6 | `backend_engineer` (後端工程師), `frontend_engineer` (前端工程師), `fullstack_engineer` (全端工程師), `mobile_engineer` (行動應用工程師), `qa_engineer` (軟體測試工程師), `software_engineer` (軟體工程師) |
| `supply_chain` | 供應鏈、物流與採購 | 4 | `logistics_specialist` (物流專員), `procurement_specialist` (採購專員), `supply_chain_planner` (供應鏈規劃師), `warehouse_operator` (倉管員) |
| `wellness_personal_service` | 美容、健身與生活服務 | 3 | `beauty_hair_specialist` (美容師), `fitness_sports_coach` (健身教練), `pet_groomer_vet` (獸醫師) |

---

## 3. 任務二：原文技能擷取標註規則（17 Categories + 4 Assertions）

### 3.1 輸出格式（`gold_skills_json`）
每筆職缺請於 `gold_skills_json` 填入 JSON Array，每項技能包含 3 個欄位：
```json
[
  {"term": "Python", "skill_category": "programming_language", "assertion": "required"},
  {"term": "Kubernetes", "skill_category": "devops", "assertion": "preferred"},
  {"term": "護理師執照", "skill_category": "healthcare_clinical", "assertion": "required"},
  {"term": "財務報表編製", "skill_category": "finance_legal", "assertion": "required"}
]
```

### 3.2 原文逐字與中文邊界規則（CRITICAL — 解決 CJK 邊界歧義）
1. **嚴格原文子字串（Verbatim Substring Only）**：`term` **必須與 `body` 中的字元完全一致**（直接複製貼上），**禁止**自行翻譯、改寫、簡化或補字（例如原文寫 `"熟練 Python 3"` 應複製 `"Python"` 或 `"Python 3"`，不可自行改成 `"Python 語言"`）。
2. **緊密最小名詞片語原則（Minimal Complete Noun Phrase）**：
   - **剝除修飾動詞與程度詞**：原文 `"熟悉財務報表分析能力"` → 標 **`"財務報表分析"`**（不要把 `"熟悉"`、`"具備"`、`"能力"`、`"經驗"`、`"佳"`、`"尤佳"` 含入 span！）。
   - **保留完整專業術語**：原文 `"乙級室內配線技術士"` → 標完整 **`"乙級室內配線技術士"`**（不要截斷成 `"室內配線"`）；原文 `"Google Cloud Platform"` → 標完整 **`"Google Cloud Platform"`**。
   - **並列分隔拆開標**：原文 `"Python/Go/Rust"` → 拆成 3 筆：`"Python"`, `"Go"`, `"Rust"`；原文 `"Word、Excel、PowerPoint"` → 拆成 3 筆。
   - **同篇重複技能只列 1 次**：若 `"SQL"` 在職責與條件都出現，保留語氣最強者（優先序：`required` > `preferred` > `mentioned`；若某技能被明確否定則標 `negated`）。
3. **明確排除清單（Non-Skills — 不可標註）**：
   - 學歷/科系（`"大學畢業"`, `"資工系"`）、年資（`"3年以上經驗"`）、地點/福利/薪資（`"週休二日"`, `"年終獎金"`, `"台北信義區"`）、公司名/產品名（非通用工具）、聯絡方式、純職稱本身（除非是明確證照如 `"會計師執照"` / `"護理師證書"`）。
   - **空泛形容詞**：`"抗壓性高"`、`"負責任"`、`"細心"`、`"熱情"` 若非具體可評估軟實力（如 `"跨部門溝通"`, `"簡報技巧"`, `"團隊領導"`），**不要過度標註**。

### 3.3 17 大技能類別對照表（`skill_category`）

| `skill_category` | 定義與代表範例（中英文皆可） |
| :--- | :--- |
| `programming_language` | 程式語言：`Python`, `Java`, `TypeScript`, `C++`, `Go`, `SQL`, `Verilog`, `VBA` |
| `framework` | 開發框架與函式庫：`React`, `Vue`, `Spring Boot`, `FastAPI`, `PyTorch`, `TensorFlow`, `.NET` |
| `database` | 資料庫與儲存：`PostgreSQL`, `MySQL`, `Redis`, `MongoDB`, `Oracle DB`, `Elasticsearch`, `BigQuery` |
| `cloud` | 雲端平台與服務：`AWS`, `GCP`, `Azure`, `EC2`, `S3`, `Cloud Run`, `Firebase` |
| `devops` | CI/CD、容器、監控、網管：`Docker`, `Kubernetes`, `Terraform`, `Jenkins`, `Git`, `Linux`, `Prometheus`, `Cisco` |
| `data` | 資料工程、分析、BI、AI/ML 方法：`Spark`, `Airflow`, `Tableau`, `Power BI`, `LLM`, `RAG`, `A/B Testing`, `機器學習`, `數據分析` |
| `security` | 資安工具、標準與防護：`ISO 27001`, `OWASP`, `滲透測試`, `SIEM`, `Firewall`, `SOC`, `資訊安全` |
| `hardware` | 硬體、半導體、嵌入式、製造設備：`PCB Layout`, `RTOS`, `示波器`, `SMT`, `AutoCAD` (機械), `SolidWorks`, `PLC`, `SPC`, `8D` |
| `design` | UI/UX、平面、影音、3D 工具：`Figma`, `Photoshop`, `Illustrator`, `After Effects`, `Premiere`, `Blender`, `使用者研究` |
| `office` | 辦公軟體與協作：`Excel`, `Word`, `PowerPoint`, `Google Sheets`, `Notion`, `Jira`, `樞紐分析` |
| `natural_language` | 外語能力與語言檢定：`英文`, `日文`, `多益`, `TOEIC 700`, `JLPT N1`, `中英口譯`, `台語` |
| `business` | 商業、行銷、業務、供應鏈、人資、專案管理：`SEO`, `GA4`, `Google Ads`, `CRM`, `Salesforce`, `SAP`, `ERP`, `PMP`, `Scrum`, `陌生開發`, `進出口報關`, `薪資結算` |
| `finance_legal` | 財會、稅務、審計、法務、合規、智財：`IFRS`, `財務報表編製`, `稅務申報`, `成本會計`, `契約審閱`, `專利檢索`, `KYC`, `AML`, `會計師執照` |
| `healthcare_clinical` | 醫療臨床、護理、藥學、長照、檢驗：`護理師執照`, `藥師證書`, `ACLS`, `BLS`, `靜脈注射`, `病歷管理`, `衛教`, `復健治療`, `照顧服務員結業證書` |
| `construction_mep` | 建築、營造、水電、機電、消防、環安衛：`BIM`, `Revit`, `甲級電匠`, `室內配線`, `高低壓配電`, `空調HVAC`, `消防設備師`, `工地主任執照`, `職業安全衛生管理員` |
| `soft_skill` | 具體可評估職場軟實力：`跨部門溝通`, `專案協調`, `簡報能力`, `談判技巧`, `團隊領導`, `問題解決` |
| `other` | 明確技能/執照但不屬於上述 16 類：`堆高機執照`, `職業大貨車駕照`, `丙級中餐烹調`, `美容乙級證照`, `良民證` |

### 3.4 4 種技能語氣（`assertion`）

| `assertion` | 判定標準與常見中文/英文訊號 |
| :--- | :--- |
| `required` | 必要條件、基本門檻：「熟悉…」、「精通…」、「具備…證照」、「須有…經驗」、「Must have」、「Required」、「Proficient in」 |
| `preferred` | 加分條件、優先錄取：「佳」、「尤佳」、「優先考慮」、「有…經驗者優先」、「Plus」、「Bonus」、「Nice to have」、「Preferred」 |
| `mentioned` | 出現於工作內容/工具環境描述，未明言必要或加分：「日常使用 Jira 追蹤進度」、「專案環境為 GCP」 |
| `negated` | 明確排除/不需要：「不需具備…」、「無…經驗亦可」、「非必要」、「免…執照」、「No prior X required」— **務必標為 `negated`，供測試模型是否達到 0% 否定洩漏！** |

---

## 4. 完整標註範例（Worked Examples）

### 範例 1（雙語軟體 + 否定句）
- **Title**: `Senior Backend Engineer (Python / Go)`
- **Body**: `【工作內容】1. 負責微服務 API 開發與 PostgreSQL 效能調校 2. 維護 GCP 上之 Kubernetes 叢集 【條件要求】1. 熟悉 Python 或 Go 開發 2. 具備 Docker 經驗尤佳 3. 不需具備前端 React 開發經驗`
- **Role**: `l1_family_gold = software`, `l2_role_id_gold = backend_engineer`, `is_oot_gold = NO`
- **Skills**:
  ```json
  [
    {"term": "PostgreSQL", "skill_category": "database", "assertion": "mentioned"},
    {"term": "GCP", "skill_category": "cloud", "assertion": "mentioned"},
    {"term": "Kubernetes", "skill_category": "devops", "assertion": "mentioned"},
    {"term": "Python", "skill_category": "programming_language", "assertion": "required"},
    {"term": "Go", "skill_category": "programming_language", "assertion": "required"},
    {"term": "Docker", "skill_category": "devops", "assertion": "preferred"},
    {"term": "React", "skill_category": "framework", "assertion": "negated"}
  ]
  ```

### 範例 2（台灣傳統中文弱勢領域：醫療/營造）
- **Title**: `社區門診護理師（無經驗可）`
- **Body**: `1. 具護理師執照或護士執照 2. 協助醫師跟診、抽血、靜脈注射及衛教指導 3. 具備 ACLS 證照佳，無醫院臨床經驗亦可`
- **Role**: `l1_family_gold = healthcare`, `l2_role_id_gold = nurse`, `is_oot_gold = NO`
- **Skills**:
  ```json
  [
    {"term": "護理師執照", "skill_category": "healthcare_clinical", "assertion": "required"},
    {"term": "護士執照", "skill_category": "healthcare_clinical", "assertion": "required"},
    {"term": "抽血", "skill_category": "healthcare_clinical", "assertion": "mentioned"},
    {"term": "靜脈注射", "skill_category": "healthcare_clinical", "assertion": "mentioned"},
    {"term": "衛教指導", "skill_category": "healthcare_clinical", "assertion": "mentioned"},
    {"term": "ACLS", "skill_category": "healthcare_clinical", "assertion": "preferred"}
  ]
  ```

### 範例 3（嚴格 OOT）
- **Title**: `日文團體旅遊領隊 / 導遊`
- **Body**: `帶團前往日本九州、北海道，需具備外語領隊執照與日文 N1 檢定。`
- **Role**: `l1_family_gold = unknown`, `l2_role_id_gold = unknown`, `is_oot_gold = YES`, `ambiguity_flag = CLEAR`
- **Skills**:
  ```json
  [
    {"term": "外語領隊執照", "skill_category": "other", "assertion": "required"},
    {"term": "日文 N1", "skill_category": "natural_language", "assertion": "required"}
  ]
  ```
