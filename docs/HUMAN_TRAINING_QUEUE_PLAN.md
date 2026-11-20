# XData High-ROI Human-Annotation Training Queue v1（2,000 筆高價值人工訓練集）

> **設計原則**：不是隨機抽樣，而是嚴格根據 **XData V8.1 & V9 零洩漏基準實測弱點** 所鎖定的 **6 大高報酬率（High-ROI）補齊分層**，並以數學保證與既有 `val`、`test` 及 **Golden Evaluation Dataset v1（300 家公司）** 之公司重疊為 **0**、既有 `job_id` 重疊為 **0**、5-band SimHash 近似重複為 **0**，每家公司最多 2 筆。

---

## 1. 為什麼挑這 2,000 筆？（Error-Driven 6 大分層與優先級）

請團隊依照 **`P0_Critical → P1_High → P2_Medium`** 順序分批標註，每完成一個 Tier 就能立刻做一次微調迭代並於 Golden Dataset v1 驗收增益：

| Priority Tier | Target Bucket | 筆數 | 針對的實測模型弱點 | 預期標註完成後的模型提升 |
| :---: | :--- | :---: | :--- | :--- |
| **`P0_Critical`** | **`T1_cjk_weak_domains`** | **550** | 中文弱勢領域技能召回最低：`finance_legal (7.8%)`、`healthcare_clinical (16.5%)`、`construction_mep (17.2%)`、`business (22.1%)`；LLM 銀標對中文專有名詞邊界高度不一致 | 中文技能 Recall (`CJK R`) 與 4 大弱勢領域 F1 顯著躍升 |
| **`P0_Critical`** | **`T2_oot_and_border`** | **300** | V3→V4 升級時移除 2,099 筆過期舊 OOT 樣本，導致真 V4 OOT 訓練多樣性偏低（目前需靠 Mahalanobis / Hybrid OSR 才拉到 `Rec@95%=67.1%`） | 直接強化 24 顆球面 OOT 原型與邊界分辨能力，拉升 OOT AUROC & Recall |
| **`P1_High`** | **`T3_hard_confusion`** | **350** | 線上主要錯分集中於高混淆兄弟職類：`BE/FS/SWE`、`PM/PjM/BA`、`DA/DE/DS/ML`、`DevOps/SRE/Cloud`、`QA/工廠品保`、`Embedded/FW/HW`、`UI/UX/平面` | 直接降低高混淆兄弟對誤判，推升整體 L2 Acc 與 Macro-F1 |
| **`P1_High`** | **`T4_tail_and_new18`** | **300** | V4 新晉升 18 職類與低頻長尾職類（`patent_ip_specialist`, `ai_researcher`, `dba`, `host_performer_creator`, `pet_groomer_vet`, `ehs_safety`, `automotive_mep` 等）樣本數少於 180 筆 | 拉平長尾類別表現，強化 V4 81 類均衡度 |
| **`P2_Medium`** | **`T5_ultra_long_jds`** | **250** | 語料中僅 ~1% 超過 `1,500 tokens`（`>=1,800` 字元），V9 (`SP-DyChunk`, `K<=8`) 需更多超長雙語/中文 JD 人工精標來發揮跨頁擷取潛力 | 擴大 V9 在超長職缺 Role 與尾部技能擷取優勢 |
| **`P2_Medium`** | **`T6_negation_assert`** | **250** | 銀標在 `required / preferred / mentioned / negated` 語氣上雜訊大，導致目前 `matched_assert_acc` 卡在 `~65.8%`（低於 XLM-R `75.5%`） | 預期將技能語氣準確率推升至 `75%+` 並維持 `0%` 否定洩漏 |
| **合計** | **6 大高價值分層** | **2,000** | **`P0 = 850` / `P1 = 650` / `P2 = 500`** | **零洩漏、不與任何評測集（val/test/Golden v1）重疊** |

---

## 2. 標註方式與檔案分工

所有標註規則完全沿用同一套標準手冊：**`XData_Golden_v1_Annotation_Guidelines`**（16 L1 / 81 L2 + OOT 邊界 + 17 類技能中文最小片語邊界 + 4 語氣）。

### Google Drive 訓練標註檔結構（已與 Golden 評測資料夾完全隔離）
- **優先級分冊 CSV / Google Sheets（可直接依領域指派給不同標註員）**：
  - `human_train_v1_p0_critical.csv`（850 筆：`T1_cjk_weak_domains` 550 + `T2_oot_and_border` 300）
  - `human_train_v1_p1_high.csv`（650 筆：`T3_hard_confusion` 350 + `T4_tail_and_new18` 300）
  - `human_train_v1_p2_medium.csv`（500 筆：`T5_ultra_long_jds` 250 + `T6_negation_assert` 250）
  - `human_train_v1_all_2000.csv`（2,000 筆總表，含 `priority_tier`, `target_bucket`, `focus_domain_or_reason`）
  - `human_train_v1_master.jsonl`（Label Studio 匯入格式）
- **重要隔離原則**：
  - **絕對不可**將 Golden Evaluation Dataset v1（300 筆）混入本訓練集，否則會污染最終評測基準！
  - 標註完成後將 `review_status` 改為 `DONE`，匯出 CSV 並用 `golden_eval/score_golden.py --validate-only` 驗證格式與原文逐字一致後，即可透過 `active_learning/flywheel_sampler.py`（70% 歷史金標 Replay + 30% 新增人工金標）安全併入下一輪訓練。
