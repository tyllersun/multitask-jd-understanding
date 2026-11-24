# xdata-model-training

XData 統一職缺理解模型的 **訓練、評測、校準、Zero-Gemini ACL（Active Continuous Learning）與 Per-Channel Mixed INT8 ONNX 匯出管線（`v1`–`v9.7`）**。

> **全平台導覽**：[xdata-infra 平台總手冊](https://github.com/Xchange-Taiwan/xdata-infra/blob/main/README.md) · **線上 Zero-Gemini ACL 部署與 Serving 整合**：[xdata-pipelines 技術手冊](https://github.com/Xchange-Taiwan/xdata-pipelines/blob/main/README.md)
>
> **檔案追蹤政策**：大型權重（`*.pt`、`*.onnx`、`onnx_bundle_*/`）、Tokenizer（`checkpoints/tokenizer/`）、`.npz` 校準包（`acl_calibration.npz`）與原始／標註資料集（`data/`、`shadow/`）均由 `.gitignore` 嚴格排除；Git 僅追蹤訓練／匯出／校準程式、測試、本技術手冊、ONNX I/O 契約與輕量 JSON 評測報告。

## 目錄

- [1. 關鍵檔案與架構演進（`v1`–`v9.7`）](#1-關鍵檔案與架構演進v1v97)
- [2. V9.7 Zero-Gemini ACL 架構、數學原理與實證基準](#2-v97-zero-gemini-acl-架構數學原理與實證基準)
- [3. V8 / V9 多任務共享架構與消融研究摘要](#3-v8--v9-多任務共享架構與消融研究摘要)
- [4. Active Learning 飛輪、Silver-Poison Guard 與 8 道上線閘門](#4-active-learning-飛輪silver-poison-guard-與-8-道上線閘門)
- [5. 黃金人工評測與高價值訓練標註規範（V4 81 職類 / 17 類技能）](#5-黃金人工評測與高價值訓練標註規範v4-81-職類--17-類技能)
- [6. ONNX I/O 跨庫契約、訓練匯出指令與 Cloud Build PR CI](#6-onnx-io-跨庫契約訓練匯出指令與-cloud-build-pr-ci)

---

## 1. 關鍵檔案與架構演進（`v1`–`v9.7`）

| 類別 | 檔案與職責 |
|---|---|
| **模型與分窗前處理** | • [`model.py`](model.py)：統一 `v1`–`v6`（`multilingual-e5-small` + DualZoneRoleHead + FactorizedSpanHead）。<br>• [`model_v7.py`](model_v7.py)：多視窗（`4×384`）`CrossChunkContextFusion`、`LatentZoneSalienceHead`、`BandedSpanHeadV7`。<br>• [`model_v8.py`](model_v8.py)：升級 `job-role-v4`（16 L1 / 81 L2）、17 類技能、24 Spherical OOT 原型與 PCGrad 梯度手術。<br>• [`model_v9.py`](model_v9.py)：`SP-DyChunk` + `1D ChunkRoPE`（`RotaryCrossChunkFusionV9`）+ `ZoneGatedRoleHeadV9`（支援動態 `K<=8` 至 ~3,072 tokens）。<br>• [`model_v95_tier1.py`](model_v95_tier1.py)：`XDataUnifiedModelV95`（`m4_attn_routed` 384d / `m5_base_native` 768d）9 頭統一架構：Role L1/L2、Verbatim Skills、Industry (18)、Seniority (CORAL+CLS+has-gate)、Manager (3)、AI Adoption (4)、Secondary Role + Hybrid Gate、Dual-Field Meta 遮罩與梯度隔離 `QualityFlagHead` (3)。<br>• [`condenser.py`](condenser.py)、[`raw_chunker.py`](raw_chunker.py)、[`raw_chunker_v9.py`](raw_chunker_v9.py)：原文多視窗打包、精確字元偏移與段落顯著性剪枝。 |
| **V9.7 ONNX 匯出與 ACL 校準** | • [`export_onnx_v97.py`](export_onnx_v97.py)：將 V9.5/V9.6/V9.7（`Exp 11C`）匯出為 Per-Channel Mixed INT8 ONNX（`QuantizedWordEmbedding` + 量化編碼器 `MatMul`/`Gemm` + FP32 頭部與 `FFN output.dense`），支援 eager 匯出、x86 `reduce_range=True`（PR #6）與 `lzone_negated_idx=1`／雙字集技能門檻設定，並自動內嵌 `acl_calibration.npz`。<br>• [`build_v97_acl_calibration.py`](build_v97_acl_calibration.py)：於 `dev` 擬合 **Split Conformal Prediction**、**Hybrid OSR**（Ledoit-Wolf Mahalanobis + Free Energy + Spherical OOT Margin + $p_{\text{oot}}$）與 **Multi-View $P(\text{L1}\mid\text{Industry})$**。<br>• [`active_learning/flywheel_sampler.py`](active_learning/flywheel_sampler.py)：5 訊號 AL 評分、SimHash + 公司 + `z_doc` 餘弦去重、Silver-Poison Guard、Per-Head 遮罩、分層 Experience Replay 與 8 道 Canary 上線閘門（PR #6 修正迴圈變數捕獲）。<br>• [`paths.py`](paths.py)：雙模式根目錄／`XDATA_PIPELINES_ROOT` 路徑解析。 |
| **訓練與舊版匯出** | `train_mac.py`、`train_v5.py`–`train_v8.py`（CUDA FP16 / TPU BF16 / Apple MPS）；`export_onnx.py`、`export_onnx_v6.py`–`export_onnx_v8.py`、`qat_quantize.py`、`role_calibration.py`（Float64 溫度校準）。 |
| **契約、基準與評測** | [`config/onnx_io_contract.json`](config/onnx_io_contract.json)、[`benchmark_study/`](benchmark_study/)（11 模型比較、Fair 5-Arm V9 消融、CJK 診斷、混合量化、8 法 OSR 與 AL 模擬報告）、[`golden_eval/`](golden_eval/)（Golden 300 盲測抽取／驗證與 2,000 筆高報酬訓練佇列）、[`tests/`](tests/)。 |

![XData Unified Model Architecture](docs/v8-architecture.svg)

---

## 2. V9.7 Zero-Gemini ACL 架構、數學原理與實證基準

在無外部 Gemini API 配額下，V9.7 不變動模型權重，透過 `dev (1,098)` 統計校準與確定性推論路由，實現 **本地 INT8 ONNX 高把握發布 + 階層保底 + 開放集拒答 + 持續學習閉環**：

```mermaid
flowchart LR
  CKPT["Exp 11C Checkpoint\n(e5-base 768d / m5_base_native)"] --> EXP["export_onnx_v97.py\n(Per-Channel Mixed INT8, x86 reduce_range=True)"]
  DEV["Held-out dev split (1,098)\n(zero company leak)"] --> CAL["build_v97_acl_calibration.py\n(Conformal + Ledoit-Wolf OSR + P(L1|Ind))"]
  EXP & CAL --> BUNDLE["ONNX Bundle\n(xdata_unified_v97_int8.onnx + acl_calibration.npz)"]
  BUNDLE --> SERVE["xdata-pipelines Runtime\n(Local Accept / Same-L1 / Hybrid OSR / Partial Commit)"]
  SERVE --> AL["ALSidecarLedger\n(Margin + Multi-View + OSR Priority + SimHash)"]
  AL --> HUMAN["Human Audit / Sheet Clusters"]
  HUMAN --> FLY["flywheel_sampler.py\n(Silver-Poison Guard + Replay + 8-Gate Promotion)"]
  FLY --> CKPT
```

### 2.1 Split Conformal Prediction（LAC）與階層式 L1 保底拒答

以 Float64 溫度縮放融合 L2 與 L1 logits 取得聯合機率 $p_{\text{joint}}(c \mid x) = \operatorname{softmax}(\log p_{\text{L2}}(x) + \alpha_{\text{cal}}\log p_{\text{L1}}(\pi(c)\mid x))_c$，採用 **Least Ambiguous Classifier (LAC)** 不符合度分數 $s_i = 1 - p_{\text{joint}}(y_i \mid x_i)$。於獨立 `dev` 校準集（$n_{\text{cal}} = 1{,}086$）依有限樣本修正式計算分位數：

$$\hat{q}_{1-\alpha} = \operatorname{Quantile}\!\left(\{s_i\}_{i=1}^{n_{\text{cal}}},\; \min\!\left(1,\; \frac{\lceil (n_{\text{cal}}+1)(1-\alpha) \rceil}{n_{\text{cal}}}\right)\right)$$

預測集合 $\mathcal{C}_\alpha(x) = \{c \in \mathcal{Y}_{\text{L2}} : 1 - p_{\text{joint}}(c \mid x) \le \hat{q}_{1-\alpha}\}$ 在可交換性假設下保證 $\mathbb{P}(Y_{\text{new}} \in \mathcal{C}_\alpha(X_{\text{new}})) \ge 1 - \alpha$：
- $|\mathcal{C}_\alpha(x)| = 1$：Conformal Singleton 直出 `local_accept`（可搭配 `NeuralSingletonFirst` 覆寫衝突的 `title_rule`）。
- $2 \le |\mathcal{C}_\alpha(x)| \le 3$ 且同 L1 家族：Hierarchical Hedging，降級輸出 `local_accept_l1_only`（保留 L1 家族準確率而不硬猜 L2）。
- 其餘跨 L1 或高歧義樣本：在 `zero_gemini_mode` 下非阻塞寫入 AL 佇列。

### 2.2 Hybrid Open-Set Recognition（OSR）四特徵融合閘門

純神經 `p_oot` 對跨領域未見職缺過度自信。本系統於單位超球面表徵 $\mathbf{z} = \mathbf{z}_{\text{doc}} / \|\mathbf{z}_{\text{doc}}\|_2$ 融合四項互補訊號：
1. **收縮類中心與 Ledoit-Wolf Shrinkage Mahalanobis 距離**：對 `dev` 樣本數 $\ge 3$ 的類別計算 $\boldsymbol{\mu}_c = \operatorname{normalize}(0.5\,\mathbf{w}_{\text{l2}, c} + 0.5\,\bar{\mathbf{z}}_c)$ 與正定協方差逆矩陣 $\hat{\boldsymbol{\Sigma}}_{\text{LW}}^{-1}$，計算最近馬氏距離 $\min_c \sqrt{(\mathbf{z}-\boldsymbol{\mu}_c)^\top \hat{\boldsymbol{\Sigma}}_{\text{LW}}^{-1}(\mathbf{z}-\boldsymbol{\mu}_c)}$。
2. **Free Energy Score**：$E(x) = -\log\sum_{c=1}^{|\mathcal{Y}_{\text{L2}}|} \exp(s_{\text{L2}, c})$。
3. **Spherical OOT Margin**：24 個 `OnlineSphericalEMeansOOT` 原型最大餘弦相似度減去已知職類原型最大相似度 $\max_m \mathbf{z}^\top \mathbf{w}_{\text{oot}, m} - \max_c \mathbf{z}^\top \mathbf{w}_{\text{l2}, c}$。
4. **原生軟最大機率 $p_{\text{oot}}$**。

經 z-score 標準化後由平衡 `LogisticRegression(C=0.5)` 融合並校準 95% in-taxonomy 保留閾值 $\tau_{95}$。

### 2.3 Multi-View $P(\text{L1}\mid\text{Industry})$ 與 `Exp 11C` 實證數據

以 Laplace 平滑（$+0.5$）於 `dev` 建立 `18 x 16` $P(\text{L1}\mid\text{Industry})$ 條件機率表（`< 0.05` 判定產業—職類跨頭衝突），結合詞彙規則、原型最近鄰與聯合預測構成 Four-View Co-Testing。

- **本機正式匯出（`xdata_v95_m11c_v97_e5base_75k_wave2_v2.pt`）**：`602.7 MB` INT8 ONNX（量化 `276` 個編碼器 `MatMul`/`Gemm`，保留 `100` 個頭部與 `FFN output.dense` 為 FP32）+ `1,399.39 KB` `acl_calibration.npz`；`dev` Conformal $\alpha=0.08 \Rightarrow \hat{q}=0.906051$、Hybrid OSR **`dev_auroc = 0.9987`**（`thr_95ret = -1.551657`）。
- **`Tier1_Test (1,633)`**：Role L2 **`0.8728`**；`title_rule != Exp 11C` 7 筆衝突中 **`Exp 11C` 贏 `6` 筆 / 規則 `0` 筆**；Conformal Singleton 覆蓋 `76.6%`（準確率 **`94.96%`**）、`152` 筆同 L1 保底 **`98.0%`**；Hybrid OSR AUROC **`0.9591`（`Rec@95%Ret = 85.7%`）**；Margin Top-20% 人工覆核捕獲 `64.4%` 錯誤將有效 L2 推至 **`95.47%`**。
- **`Golden (300)`**：Role L2 **`0.8247`**（CLEAR **`0.9348`**）；Hybrid OSR AUROC **`0.9145`（`Rec@95%Ret = 66.7%` vs 原生 `22.2%`，3x 提升）**；Body Skill F1 **`63.89%`**（Relax `68.39%`）vs 純字典 `19.53%`，搭配 Optimistic Partial Commit 將卡住率降至 **`0%`**；未收錄詞群聚於 Top-50 / Top-200 / Top-500 提供 **`41.8x` / `21.2x` / `12.3x`** 標註槓桿。

---

## 3. V8 / V9 多任務共享架構與消融研究摘要

> 為維持零洩漏評測，V8.1/V9 基準與消融研究嚴格採用 **公司分群 + 5-band 全文 SimHash 去重切分**（`roles_v8.jsonl`: `22,590` 筆，Test `2,135` 家未見公司；`bodies_v8.jsonl`: `22,644` 筆，Test `1,997` 家未見公司，CJK 佔比提升至 `54.2%`）。

- **V8 多任務骨幹（119.7M）**：`multilingual-e5-small`（4×384 視窗）+ `CrossChunkContextFusion` + `LatentZoneSalienceHead`（5 區：`0=NOISE, 1=NEGATED, 2=DUTY, 3=REQ_REQUIRED, 4=REQ_PREFERRED`）+ Banded PU GlobalPointer（`W=14`）+ Stage-2 17 類 × 3 語氣分類頭 + PCGrad 雙向梯度投影（消除任務負遷移，使 Skill F1 `+3.05 pp`、CJK Recall `+8.04 pp`）+ **Float64 雙層溫度校準**（修正 FP32 L-BFGS-B 下溢凍結，將 ECE 由 `0.0401 → 0.0217` 降幅 `-45.9%`）。
- **V9 `SP-DyChunk` 長文本架構（121.4M）**：解決超長雙語 JD（`>1,500 tokens`）4 窗截斷痛點。以顯著性剪枝動態分窗（`K_train<=6, K_infer<=8`，`64-tok` 滑動重疊）+ 2 層 Pre-LN Cross-Chunk Transformer 搭配無參數 **1D `ChunkRoPE`** + `ZoneGatedRoleHeadV9`（依 $1 - \bar{p}_{\text{NOISE}}$ 加權抑制福利／公司介紹視窗）。

<details>
<summary>展開完整消融與實證研究摘要（Fair 5-Arm V9 / CJK 雙門檻 / 混合量化 / 8 法 OSR / Golden 300）</summary>

1. **Fair 5-Arm 控制預算消融（`3,500` steps from scratch, seed `2028`, Kaggle T4）**：
   - **Arm 1 (V8.1 Control, `K<=4`)**：Role Macro-F1 `87.85%`、New-18 L2 `92.84%`、Ultra-Long Skill R `55.32%`。
   - **Arm 5 (Full V9 `SP-DyChunk`)**：在完全相同步數與種子的無暖啟比較下，Role Macro-F1 **`88.59% (+0.74 pp)`**、New-18 L2 **`94.43% (+1.59 pp)`**、Role L1 **`92.84% (+0.44 pp)`**、ASCII Skill R **`71.86% (+1.85 pp)`**、Ultra-Long Skill R **`57.39%`（Arm 4 達 `58.57%`, `+3.25 pp`）**，且動態分窗使 GPU 推論延遲降低 `-34%～-40%`（`13.14 → 7.94 ms/doc`）。
2. **CJK 技能 5 類漏抓診斷與雙字集門檻**：
   - `14,280` 筆黃金詞條中，`39.4%` 的中文測試技能為訓練集零次出現（`zero_shot_0`），且 `31.0%` 漏抓落在 `[-1.50, -0.45)` 次門檻區間。不重訓模型直接採用雙字集門檻（`thr_ascii=-0.25, thr_cjk=-0.70`），於真實人工 Golden 300 使 V9 中文 Strict F1 **`+3.75 pp`（CJK R `+4.98 pp`）**、`construction_mep` F1 **`+10.80 pp`**。
3. **混合精度與 Per-Channel 量化研究（8 種方案）**：
   - 揭穿「只留 FP32 頭部即可」假說：Transformer 編碼器 `FFN output.dense`（12 層）存在極端逐通道離群值，預設 per-tensor 動態 INT8 造成 `3.973` logit 漂移與 `-9.37 pp` CJK Recall 崩跌。
   - 改採 **`per_channel=True` + FP32 保留 `FFN output.dense` 與任務頭**後，最大 logit 漂移大降 **`-78.0%`（`3.973 → 0.873`）**、Role Macro-F1 **`88.87%`（反超 FP32）**、保留 **`99.3%`** FP32 Skill F1，並於 Golden 300 較傳統 INT8 提升 **`+3.79 pp` Skill F1 與 `+11.11 pp` OOT Recall**。
4. **OOT 開放集偵測基準（8 種演算法）**：
   - 原生 softmax `p_oot` 於 V9 僅達 `AUROC 0.8473`（`Rec@95%Ret = 37.80%`）；改用 Energy Score 即升至 `0.8896`（`62.20%`），而 **Ledoit-Wolf Mahalanobis + Hybrid OSR** 更推進至 **`AUROC 0.9284`、`Rec@95%Ret = 67.07%（+29.27 pp）`、`AUPR 2.16x`**。
5. **11 模型基準與 Golden 300 盲測對比**：
   - V9 (`121.4M`) 在 Role Macro-F1（`0.8974` vs `XLM-R-base 278M` `0.8744`）與 Skill Extraction 同時超越兩顆共 `556M` 的 `XLM-R` 獨立模型（且僅需極小邊際成本，對比 Gemini 全庫 `820k` 掃描 `$428–$960`）；Human Golden 300（2,255 人工標註詞條）驗證 V9 奪雙任務第一（Role CLEAR L2 `88.04%`、Strict Skill F1 `42.77%`、Ultra-Long Skill F1 `50.56%`、`0%` 原文幻覺）。

</details>

---

## 4. Active Learning 飛輪、Silver-Poison Guard 與 8 道上線閘門

`active_learning/flywheel_sampler.py` 實作零浪費持續學習飛輪（模擬顯示 15% 標註量即可達全量 99% Macro-F1，50% 資料量反超 100% 全量訓練）：

1. **5 訊號多任務取樣 (`score_multitask_candidate`)**：融合 L2 Margin（`0.30`）、Energy/OSR 新穎度（`0.25`）、Rare-class 反比權重（`0.20`）、CJK 稀疏度（`0.15`）與超長文本加權（`0.10`），搭配 **64-bit SimHash + 公司上限（`≤3`）+ `z_doc` 餘弦相似度閾值（`0.92`）**去重；對齊 Golden/Test 保留公司鎖定清單零污染。
2. **Silver-Poison Guard（`passes_skill_density_and_suffix_audit`）與 Per-Head Mask（`compute_eligible_heads_mask`）**：長文（`≥300` 字）正技能 `< 5` 個或「…能力／經驗／技巧／知識」詞尾佔比 `> 2%` 者屏蔽 `skill_pos_supervise`，防止稀疏銀標毒化訓練；其餘未標任務維持 `0` 監督遮罩。
3. **分層 Experience Replay 與 8 道 Canary 上線閘門（`verify_eight_gate_promotion`）**：
   - 依 70% 歷史黃金 + 30% 新增核准標籤混合微調；
   - 上線前必須全數通過：(1) Overall Role L2、(2) Tail / New-18 L2、(3) CJK Skill Recall、(4) OOT AUROC、(5) Negated Leak `≤ 1.5%`、(6) 校準 ECE、(7) **Tier-1 屬性非退步（`≥ -0.005`）**、(8) **零原文幻覺且 CPU p95 延遲 `≤ 120 ms`**。

---

## 5. 黃金人工評測與高價值訓練標註規範（V4 81 職類 / 17 類技能）

- **Golden Dataset v1（`300` 筆未見公司盲測，`50` 筆雙人 IAA 檢核 $\kappa_{\text{L2}}\ge 0.80, \kappa_{\text{L1}}\ge 0.85$）**：`golden_eval/extract_golden_dataset.py` 與 `score_golden.py`。
- **High-ROI Human Training Queue v1（`2,000` 筆錯誤驅動訓練佇列，`golden_eval/extract_human_training_dataset.py`）**：嚴格與 `val`/`test`/Golden 零公司重疊，依 `P0_Critical (850)`（CJK 弱勢領域 550 + OOT 邊界 300）→ `P1_High (650)`（高混淆兄弟職類 350 + 長尾與 New-18 300）→ `P2_Medium (500)`（超長 JD 250 + 否定語氣 250）順序標註。

<details>
<summary>展開人工標註核心鐵則、V4 16 L1 / 81 L2 職類表與 17 類技能定義</summary>

#### 標註三大鐵則
1. **內文職責優先於標題（Body Beats Title）**：以 `body` 日常工作佔比 `>50%` 決定核心職類。
2. **最精準單一 L2（Most Specific L2）**：可歸入 `backend_engineer`／`frontend_engineer`／`fullstack_engineer`／`mobile_engineer` 時不退回泛稱 `software_engineer`。
3. **技能原文逐字一致（Verbatim Only）**：直接複製原文最小名詞片語，剝除「熟悉／能力／經驗／佳」等修飾語（例如「熟悉財務報表分析能力」→ 僅標 `"財務報表分析"`），並列詞拆開、不標學歷／福利／空泛形容詞；明確否定（如「不需具備 React」）標為 `assertion="negated"` 以測試 0% 洩漏。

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

#### 17 大技能類別（`skill_category`）與 4 語氣（`assertion`）
- **類別**：`programming_language`, `framework`, `database`, `cloud`, `devops`, `data`, `security`, `hardware`, `design`, `office`, `natural_language`, `business`, `finance_legal`, `healthcare_clinical`, `construction_mep`, `soft_skill`, `other`。
- **語氣**：`required`（必要）、`preferred`（加分）、`mentioned`（工具環境提及）、`negated`（明確不需要）。

</details>

---

## 6. ONNX I/O 跨庫契約、訓練匯出指令與 Cloud Build PR CI

- **ONNX I/O 跨庫契約（`config/onnx_io_contract.json`, PR #5）**：與 `xdata-pipelines/config/onnx_io_contract.json` 維持逐鍵完全一致（涵蓋 `v5`–`v9.7` 檔名對照、`v8_output_names`、`v97_output_names_fallback` 16 個輸出張量、Industry 18 類、Seniority 6/7 類、Manager/AI Adoption/QualityFlag 標籤與 `max_span_width=14`），並由 `xdata-infra/tools/cross_repo_contracts.py` 跨庫自動核對。

```bash
# 1. 匯出 V9.7 Per-Channel Mixed INT8 ONNX + 擬合 Conformal / Hybrid OSR / Multi-View ACL 校準包
export XDATA_PIPELINES_ROOT=/path/to/xdata-pipelines
export PYTHONPATH=/path/to/xdata-pipelines:.
python3 export_onnx_v97.py \
  --ckpt path/to/xdata_v95_m11c_v97_e5base_75k_wave2_v2.pt \
  --report-json path/to/m11c_v97_e5base_75k_wave2_v2_report.json \
  --arch m5_base_native \
  --backbone intfloat/multilingual-e5-base \
  --out-dir onnx_bundle_v97_exp11c \
  --dev-splits-jsonl path/to/v97_wave2_v2_full_splits_enriched_local.jsonl \
  --acl-threads 4

# 2. V8 / V7 舊版訓練與匯出
python3 -u train_v8.py && python3 -u export_onnx_v8.py

# 3. 本機靜態與單元/契約測試
python3 -m compileall -q .
ruff check --select F821 .
python3 -m unittest discover -s tests -v
python3 -m unittest tests/test_onnx_io_contract.py -v
```

**Cloud Build PR CI（PR #5）**：[`cloudbuild-pr.yaml`](cloudbuild-pr.yaml) 與 [`tools/pr_test_receipt.py`](tools/pr_test_receipt.py) 於低權限 `xdata-pr-ci` SA 下執行 `compileall`、`ruff-f821`、`unittest` 與 `onnx-io-contract` 四大套件，並將符合 `schema_version: 1` 的統一 Test Receipt 寫入隔離結果桶。

<details>
<summary>核心參考文獻（References）</summary>

1. **Conformal & Selective Classification**: Vovk et al. (2005) *Algorithmic Learning in a Random World*; Papadopoulos et al. (2002) *ECML*; Sadinle, Lei & Wasserman (2019) *JASA* (LAC); Angelopoulos & Bates (2023) *Foundations and Trends in ML*; Deng et al. (2012) *CVPR* (Hierarchical Hedging); Geifman & El-Yaniv (2017) *NeurIPS*.
2. **Open-Set Recognition & OOD**: Scheirer et al. (2013) *IEEE TPAMI*; Geng et al. (2021) *IEEE TPAMI*; Lee et al. (2018) *NeurIPS* (Mahalanobis); Ledoit & Wolf (2004) *JMVA* (Shrinkage Precision); Liu et al. (2020) *NeurIPS* (Energy); Snell et al. (2017) *NeurIPS* (Prototypical Networks).
3. **Multi-Task, Span, RoPE & Quantization**: Wang et al. (2024) *Multilingual E5*; Su et al. (2021) *RoFormer*; Su et al. (2022) *Global Pointer*; Kiryo et al. (2017) *NeurIPS* (PU Learning); Menon et al. (2021) *ICLR* (Logit Adjustment); Yu et al. (2020) *NeurIPS* (PCGrad); Guo et al. (2017) *ICML* (Calibration); Dettmers et al. (2022) *NeurIPS* (`LLM.int8()`); Bondarenko et al. (2021) *EMNLP* (Transformer Quantization Outliers).
4. **Active & Continual Learning**: Settles (2009); Scheffer et al. (2001); Blum & Mitchell (1998); Muslea et al. (2000) (Co-Testing); Sener & Savarese (2018) *ICLR*; Rolnick et al. (2019) *NeurIPS* (Experience Replay); Mundt et al. (2023) *Neural Networks*; Charikar (2002) *STOC* (SimHash).

</details>
