# xdata-model-training

[English (Primary)](./README.md) | **繁體中文**

XData 統一職缺理解模型的 **訓練、評測、校準、Zero-Gemini ACL（Active Continuous Learning）與 Per-Channel Mixed INT8 ONNX 匯出管線（`v1`–`v9.7`）**。

> **全平台導覽**：跨服務平台總覽請見 `Xchange-Taiwan/xdata-infra`（`README.md`），線上 Zero-Gemini ACL 部署與 Serving 整合請見 `Xchange-Taiwan/xdata-pipelines`（`README.md`）。
>
> **檔案追蹤政策**：大型權重（`*.pt`、`*.onnx`、`onnx_bundle_*/`）、Tokenizer（`checkpoints/tokenizer/`）、`.npz` 校準包（`acl_calibration.npz`）與原始／標註資料集（`data/`、`shadow/`）均由 [`.gitignore`](.gitignore) 嚴格排除；Git 僅追蹤訓練／匯出／校準程式、測試、本技術手冊、ONNX I/O 契約與輕量 JSON 評測報告。

---

## 核心亮點摘要（`V9.7 / Exp 11C` INT8 ONNX）

| 基準 / 能力項目 | 評測範圍 | 實證成果 |
|---|---|---|
| **主要職類分類（`L2`）** | `Tier1_Test (1,633)` / `Golden (300)` | **`0.8728`**（7 筆 `title_rule` 衝突贏 `6` 筆 vs 規則 `0` 筆）/ **`0.8247`**（`CLEAR 0.9348`） |
| **Split Conformal 單例直出（`local_accept`）** | `Tier1_Test (1,633)`, $`\alpha = 0.08`$ | **`76.6%`** 覆蓋率下達 **`94.96%`** 準確率 |
| **階層式 L1 保底（`local_accept_l1_only`）** | `Tier1_Test`（$`2 \le \lvert \mathcal{C}_\alpha \rvert \le 3`$ 且同 L1） | `152` 筆保底樣本達 **`98.0%`** L1 準確率 |
| **Hybrid OSR（開放集拒答）** | `dev` / `Tier1_Test` / `Golden (300)` | AUROC **`0.9987`** / **`0.9591`**（`Rec@95%Ret 85.7%`）/ **`0.9145`**（`Rec@95%Ret 66.7%`，原生 3 倍） |
| **原文技能 Span 抽取** | `Golden (300)` 內文技能 | **`63.89%`** Strict F1（**`68.39%`** Relaxed）對比純字典 `19.53%`；**`0%`** 原文幻覺 |
| **Per-Channel Mixed INT8 量化** | `V9` / `Exp 11C` ONNX（`602.7 MB`） | 保留 `FFN output.dense` 與頭部為 FP32，最大 L2 Logit 漂移大降 **`-78.0%`**（`3.973 -> 0.873`） |

---

## 目錄

- [1. 關鍵檔案與架構演進（v1–v9.7）](#1-關鍵檔案與架構演進v1v97)
- [2. V9.7 Zero-Gemini ACL 架構、數學原理與實證基準](#2-v97-zero-gemini-acl-架構數學原理與實證基準)
- [3. V8 / V9 多任務共享架構與消融研究摘要](#3-v8--v9-多任務共享架構與消融研究摘要)
- [4. Active Learning 飛輪、Silver-Poison Guard 與 8 道上線閘門](#4-active-learning-飛輪silver-poison-guard-與-8-道上線閘門)
- [5. 黃金人工評測與高價值訓練標註規範（V4 81 職類 / 17 類技能）](#5-黃金人工評測與高價值訓練標註規範v4-81-職類--17-類技能)
- [6. ONNX I/O 跨庫契約、訓練匯出指令與 PR CI](#6-onnx-io-跨庫契約訓練匯出指令與-pr-ci)

---

## 1. 關鍵檔案與架構演進（v1–v9.7）

| 類別 | 檔案與職責 |
|---|---|
| **模型與分窗前處理** | • [`model.py`](model.py)：統一 `v1`–`v6`（`multilingual-e5-small` + `DualZoneRoleHead` + `FactorizedSpanHead`）。<br>• [`model_v7.py`](model_v7.py)：多視窗（`4 x 384`）`CrossChunkContextFusion`、`LatentZoneSalienceHead`、`BandedSpanHeadV7`。<br>• [`model_v8.py`](model_v8.py)：升級 `job-role-v4`（`16` L1 / `81` L2）、`17` 類技能、`24` Spherical OOT 原型與 PCGrad 梯度手術。<br>• [`model_v9.py`](model_v9.py)：`SP-DyChunk` + `1D ChunkRoPE`（`RotaryCrossChunkFusionV9`）+ `ZoneGatedRoleHeadV9`（支援動態 `K <= 8` 至約 3,072 tokens）。<br>• [`model_v95_tier1.py`](model_v95_tier1.py)：`XDataUnifiedModelV95`（`m4_attn_routed` `384d` / `m5_base_native` `768d`）9 頭統一架構：Role L1/L2、Verbatim Skills、Industry (`18`)、Seniority (`CORAL` + `CLS` + `has_gate`)、Manager (`3`)、AI Adoption (`4`)、Secondary Role + Hybrid Gate、Dual-Field Meta 遮罩與梯度隔離 `QualityFlagHead` (`3`)。<br>• [`condenser.py`](condenser.py)、[`raw_chunker.py`](raw_chunker.py)、[`raw_chunker_v9.py`](raw_chunker_v9.py)：原文多視窗打包、精確字元偏移與段落顯著性剪枝。 |
| **V9.7 ONNX 匯出與 ACL 校準** | • [`export_onnx_v97.py`](export_onnx_v97.py)：將 V9.5/V9.6/V9.7（`Exp 11C`）匯出為 Per-Channel Mixed INT8 ONNX（`QuantizedWordEmbedding` + 量化編碼器 `MatMul`/`Gemm` + FP32 頭部與 `FFN output.dense`），支援 eager 匯出、x86 `reduce_range=True` 與 `lzone_negated_idx=1`／雙字集技能門檻設定，並自動內嵌 `acl_calibration.npz`。<br>• [`build_v97_acl_calibration.py`](build_v97_acl_calibration.py)：於 `dev` 擬合 **Split Conformal Prediction**、**OOF Hybrid OSR**（坍縮原型過濾 + Out-of-Fold Ledoit-Wolf Mahalanobis + Free Energy + Spherical OOT Margin + $`p_{\text{oot}}`$）與 **Multi-View `P(L1 | Industry)`**。<br>• [`active_learning/flywheel_sampler.py`](active_learning/flywheel_sampler.py)：5 訊號 AL 評分、SimHash + 公司上限 + $`\mathbf{z}_{\text{doc}}`$ 餘弦去重、Silver-Poison Guard、Per-Head 遮罩、分層 Experience Replay 與 8 道 Canary 上線閘門。<br>• [`paths.py`](paths.py)：雙模式根目錄／`XDATA_PIPELINES_ROOT` 路徑解析。 |
| **訓練與舊版匯出** | [`train_mac.py`](train_mac.py)、[`train_v5.py`](train_v5.py)–[`train_v8.py`](train_v8.py)（CUDA FP16 / TPU BF16 / Apple MPS）；[`export_onnx.py`](export_onnx.py)、[`export_onnx_v6.py`](export_onnx_v6.py)–[`export_onnx_v8.py`](export_onnx_v8.py)、[`qat_quantize.py`](qat_quantize.py)、[`role_calibration.py`](role_calibration.py)（Float64 溫度校準）。 |
| **契約、基準與評測** | [`config/onnx_io_contract.json`](config/onnx_io_contract.json)、[`benchmark_study/`](benchmark_study/)（11 模型比較、Fair 5-Arm V9 消融、CJK 診斷、混合量化、8 法 OSR 與 AL 模擬報告）、[`golden_eval/`](golden_eval/)（Golden 300 盲測抽取／驗證與 2,000 筆高報酬訓練佇列）、[`tests/`](tests/)。 |

![XData Unified Model Architecture](docs/v8-architecture.svg)

---

## 2. V9.7 Zero-Gemini ACL 架構、數學原理與實證基準

在無外部 Gemini API 配額下，V9.7 不變動模型權重，透過 `dev (1,098)` 統計校準與確定性推論路由，實現 **本地 INT8 ONNX 高把握發布 + 階層保底 + 開放集拒答 + 持續學習閉環**：

```mermaid
flowchart LR
  CKPT["Exp 11C Checkpoint<br/>(e5-base 768d / m5_base_native)"] --> EXP["export_onnx_v97.py<br/>(Per-Channel Mixed INT8, x86 reduce_range=True)"]
  DEV["Held-out dev split (1,098)<br/>(zero company leak)"] --> CAL["build_v97_acl_calibration.py<br/>(Conformal + OOF Ledoit-Wolf OSR + P(L1|Ind))"]
  EXP --> BUNDLE["ONNX Bundle<br/>(xdata_unified_v97_int8.onnx + acl_calibration.npz)"]
  CAL --> BUNDLE
  BUNDLE --> SERVE["xdata-pipelines Runtime<br/>(Local Accept / Same-L1 / Hybrid OSR / Partial Commit)"]
  SERVE --> AL["ALSidecarLedger<br/>(Margin + Multi-View + OSR Priority + SimHash)"]
  AL --> HUMAN["Human Audit / Sheet Clusters"]
  HUMAN --> FLY["flywheel_sampler.py<br/>(Silver-Poison Guard + Replay + 8-Gate Promotion)"]
  FLY --> CKPT
```

### 2.1 Split Conformal Prediction（LAC）與階層式 L1 保底拒答

以 Float64 溫度縮放融合 L2 與 L1 logits，取得聯合機率：

```math
p_{\text{joint}}(c \mid x) = \operatorname{softmax}\!\Big(\log p_{\text{L2}}(x) + \alpha_{\text{cal}} \log p_{\text{L1}}(\pi(c) \mid x)\Big)_c
```

其中 $`\pi(c)`$ 將細粒度 L2 職類 $`c \in \mathcal{Y}_{\text{L2}}`$ 映射至對應 L1 家族。採用 **Least Ambiguous Classifier (LAC)** 不符合度分數 $`s_i = 1 - p_{\text{joint}}(y_i \mid x_i)`$，於獨立 `dev` 校準集（$`n_{\text{cal}} = 1{,}086`$）依有限樣本修正式計算分位數：

```math
\hat{q}_{1-\alpha} = \operatorname{Quantile}\!\left(\{s_i\}_{i=1}^{n_{\text{cal}}},\; \min\!\left(1,\; \frac{\lceil (n_{\text{cal}}+1)(1-\alpha) \rceil}{n_{\text{cal}}}\right)\right)
```

在可交換性假設下，預測集合：

```math
\mathcal{C}_\alpha(x) = \big\{c \in \mathcal{Y}_{\text{L2}} : 1 - p_{\text{joint}}(c \mid x) \le \hat{q}_{1-\alpha}\big\}
```

保證 $`\mathbb{P}(Y_{\text{new}} \in \mathcal{C}_\alpha(X_{\text{new}})) \ge 1 - \alpha`$，並依下列規則路由：
- **單元素（`local_accept`）**：當 $`\lvert \mathcal{C}_\alpha(x) \rvert = 1`$ 時，由 Conformal Singleton 本地直出（可搭配 `NeuralSingletonFirst` 覆寫衝突的 `title_rule`）。
- **階層式 L1 保底（`local_accept_l1_only`）**：當 $`2 \le \lvert \mathcal{C}_\alpha(x) \rvert \le 3`$ 且候選同屬單一 L1 家族時，降級輸出 L1 家族以保留高準確率而不硬猜 L2。
- **跨 L1 或高歧義樣本**：於 `zero_gemini_mode` 下非阻塞寫入主動學習佇列。

### 2.2 Hybrid Open-Set Recognition（OSR）四特徵融合閘門

純神經 `p_oot` 對跨領域未見職缺過度自信。本系統於單位超球面表徵 $`\mathbf{z} = \mathbf{z}_{\text{doc}} / \lVert \mathbf{z}_{\text{doc}} \rVert_2`$ 融合四項互補訊號：

1. **坍縮原型過濾與 Out-of-Fold Ledoit-Wolf Mahalanobis 距離**：
   - 先檢測與任一已知 L2 職類原型餘弦相似度達 $`0.90`$ 以上之坍縮 OOT 原型並予以排除，同時依每列精確球面縮放比例重新計算非坍縮 OOT logits。
   - 對 `dev` 樣本數 $`\ge 3`$ 的 L2 類別計算收縮質心 $`\boldsymbol{\mu}_c = \operatorname{normalize}(0.5\,\mathbf{w}_{\text{l2}, c} + 0.5\,\bar{\mathbf{z}}_c)`$ 與 Ledoit-Wolf 正定精度矩陣 $`\hat{\boldsymbol{\Sigma}}_{\text{LW}}^{-1}`$，定義最近馬氏距離：

```math
d_{\text{Maha}}(\mathbf{z}) = \min_{c} \sqrt{(\mathbf{z} - \boldsymbol{\mu}_c)^\top \hat{\boldsymbol{\Sigma}}_{\text{LW}}^{-1} (\mathbf{z} - \boldsymbol{\mu}_c)}
```

   - 校準階段嚴格採用 **分層 Out-of-Fold 交叉驗證（`oof_cv`，最多 `5` 折）** 計算 `maha_oof`，徹底消除樣本內質心與協方差距離洩漏；最終則輸出全量 `dev` 質心與 $`\hat{\boldsymbol{\Sigma}}_{\text{LW}}^{-1}`$ 供線上推論使用。
2. **未縮放 Free Energy Score**：

```math
E(x) = -\log \sum_{c=1}^{\lvert \mathcal{Y}_{\text{L2}} \rvert} \exp(s_{\text{L2}, c})
```

3. **Spherical OOT Margin**（僅對有效非坍縮 OOT 原型集合 $`\mathcal{M}_{\text{valid}}`$ 計算）：

```math
m_{\text{sph}}(\mathbf{z}) = \max_{m \in \mathcal{M}_{\text{valid}}} \mathbf{z}^\top \mathbf{w}_{\text{oot}, m} - \max_{c} \mathbf{z}^\top \mathbf{w}_{\text{l2}, c}
```

4. **原生（經坍縮清理之）軟最大機率**：$`p_{\text{oot}}`$。

四項特徵經 z-score 標準化後，以平衡權重 L2 正則化邏輯斯迴歸（`L-BFGS-B`、`C=0.5`）並強制 **非負權重約束（`coef_nonnegative=True`）** 融合，最終於 `dev` 校準 95%（$`\tau_{95}`$）與 90%（$`\tau_{90}`$）in-taxonomy 保留閾值。

### 2.3 Multi-View P(L1 | Industry) 與 Exp 11C 實證數據

以 Laplace 平滑（$`+0.5`$）於 `dev` 建立 `18 x 16` 條件機率矩陣 $`P(\text{L1} \mid \text{Industry})`$（`< 0.05` 判定產業—職類跨頭衝突），結合詞彙規則、原型最近鄰與聯合預測構成 Four-View Co-Testing。

- **本機正式匯出（`xdata_v95_m11c_v97_e5base_75k_wave2_v2.pt`）**：`602.7 MB` INT8 ONNX（量化 `276` 個編碼器 `MatMul`/`Gemm`，保留 `100` 個頭部與 `FFN output.dense` 為 FP32）+ `1,399.39 KB` `acl_calibration.npz`；`dev` Conformal $`\alpha = 0.08 \Rightarrow \hat{q}_{0.92} = 0.906051`$、Hybrid OSR `dev_auroc = 0.9987`（$`\tau_{95} = -1.551657`$）。
- **`Tier1_Test (1,633)`**：Role L2 **`0.8728`**；`title_rule != Exp 11C` `7` 筆衝突中 **`Exp 11C` 贏 `6` 筆 / 規則 `0` 筆**；Conformal Singleton 覆蓋 `76.6%`（準確率 **`94.96%`**）、`152` 筆同 L1 保底達 **`98.0%`**；Hybrid OSR AUROC **`0.9591`**（`Rec@95%Ret = 85.7%`）；Margin Top-20% 人工覆核可捕獲 `64.4%` 錯誤並將有效 L2 推至 **`95.47%`**。
- **`Golden (300)`**：Role L2 **`0.8247`**（`CLEAR` **`0.9348`**）；Hybrid OSR AUROC **`0.9145`**（`Rec@95%Ret = 66.7%` vs 原生 `22.2%`，**3 倍提升**）；Body Skill F1 **`63.89%`**（Relax **`68.39%`**）對比純字典 `19.53%`，搭配 Optimistic Partial Commit 將卡住率降至 **`0%`**；未收錄詞群聚於 Top-50 / Top-200 / Top-500 提供 **`41.8x` / `21.2x` / `12.3x`** 標註槓桿。

---

## 3. V8 / V9 多任務共享架構與消融研究摘要

> 為維持零洩漏評測，V8.1/V9 基準與消融研究嚴格採用 **公司分群 + 5-band 全文 SimHash 去重切分**（`roles_v8.jsonl`: `22,590` 筆，Test `2,135` 家未見公司；`bodies_v8.jsonl`: `22,644` 筆，Test `1,997` 家未見公司，CJK 佔比提升至 `54.2%`）。

- **V8 多任務骨幹（`119.7M`）**：`multilingual-e5-small`（`4 x 384` 視窗）+ `CrossChunkContextFusion` + `LatentZoneSalienceHead`（5 區：`0=NOISE, 1=NEGATED, 2=DUTY, 3=REQ_REQUIRED, 4=REQ_PREFERRED`）+ Banded PU GlobalPointer（`W=14`）+ Stage-2 17 類 x 3 語氣分類頭 + PCGrad 雙向梯度投影（消除任務負遷移，使 Skill F1 `+3.05 pp`、CJK Recall `+8.04 pp`）+ **Float64 雙層溫度校準**（修正 FP32 L-BFGS-B 下溢凍結，將 ECE 由 `0.0401 -> 0.0217` 降幅 `-45.9%`）。
- **V9 `SP-DyChunk` 長文本架構（`121.4M`）**：解決超長雙語 JD（`> 1,500` tokens）4 窗截斷痛點。以顯著性剪枝動態分窗（`K_train <= 6`, `K_infer <= 8`，`64`-tok 滑動重疊）+ 2 層 Pre-LN Cross-Chunk Transformer 搭配無參數 **1D `ChunkRoPE`** + `ZoneGatedRoleHeadV9`（依 $`1 - \bar{p}_{\text{NOISE}}`$ 加權抑制福利／公司介紹視窗）。

<details>
<summary>展開完整消融與實證研究摘要（Fair 5-Arm V9 / CJK 雙門檻 / 混合量化 / 8 法 OSR / Golden 300）</summary>

1. **Fair 5-Arm 控制預算消融（`3,500` steps from scratch, seed `2028`, Kaggle T4）**：
   - **Arm 1 (V8.1 Control, `K <= 4`)**：Role Macro-F1 `87.85%`、New-18 L2 `92.84%`、Ultra-Long Skill R `55.32%`。
   - **Arm 5 (Full V9 `SP-DyChunk`)**：在完全相同步數與種子的無暖啟比較下，Role Macro-F1 **`88.59% (+0.74 pp)`**、New-18 L2 **`94.43% (+1.59 pp)`**、Role L1 **`92.84% (+0.44 pp)`**、ASCII Skill R **`71.86% (+1.85 pp)`**、Ultra-Long Skill R **`57.39%`**（**Arm 4** 達 **`58.57%`, `+3.25 pp`**），且動態分窗使 GPU 推論延遲降低 `-34%` 至 `-40%`（`13.14 -> 7.94 ms/doc`）。
2. **CJK 技能 5 類漏抓診斷與雙字集門檻**：
   - `14,280` 筆黃金詞條中，`39.4%` 的中文測試技能為訓練集零次出現（`zero_shot_0`），且 `31.0%` 漏抓落在 `[-1.50, -0.45)` 次門檻區間。不重訓模型直接採用雙字集門檻（`thr_ascii=-0.25`, `thr_cjk=-0.70`），於真實人工 Golden 300 使 V9 中文 Strict F1 **`+3.75 pp`**（`CJK R +4.98 pp`）、`construction_mep` F1 **`+10.80 pp`**。
3. **混合精度與 Per-Channel 量化研究（8 種方案）**：
   - 揭穿「只留 FP32 頭部即可」假說：Transformer 編碼器 `FFN output.dense`（12 層）存在極端逐通道離群值，預設 per-tensor 動態 INT8 造成 `3.973` Logit 漂移與 `-9.37 pp` CJK Recall 崩跌。
   - 改採 **`per_channel=True` + FP32 保留 `FFN output.dense` 與任務頭**後，最大 Logit 漂移大降 **`-78.0%`**（`3.973 -> 0.873`）、Role Macro-F1 **`88.87%`（反超 FP32）**、保留 **`99.3%`** FP32 Skill F1，並於 Golden 300 較傳統 INT8 提升 **`+3.79 pp` Skill F1 與 `+11.11 pp` OOT Recall**。
4. **OOT 開放集偵測基準（8 種演算法）**：
   - 原生 softmax `p_oot` 於 V9 僅達 `AUROC 0.8473`（`Rec@95%Ret = 37.80%`）；改用 Energy Score 即升至 `0.8896`（`62.20%`），而 **Ledoit-Wolf Mahalanobis + Hybrid OSR** 更推進至 **`AUROC 0.9284`**、**`Rec@95%Ret = 67.07% (+29.27 pp)`**、**`AUPR 2.16x`**。
5. **11 模型基準與 Golden 300 盲測對比**：
   - V9（`121.4M`）在 Role Macro-F1（`0.8974` vs `XLM-R-base 278M` `0.8744`）與 Skill Extraction 同時超越兩顆共 `556M` 的 `XLM-R` 獨立模型（且僅需極小邊際成本，對比 Gemini 全庫 `820k` 掃描 `` `$428–$960` ``）；Human Golden 300（`2,255` 人工標註詞條）驗證 V9 奪雙任務第一（Role `CLEAR` L2 `88.04%`、Strict Skill F1 `42.77%`、Ultra-Long Skill F1 `50.56%`、`0%` 原文幻覺）。

</details>

---

## 4. Active Learning 飛輪、Silver-Poison Guard 與 8 道上線閘門

[`active_learning/flywheel_sampler.py`](active_learning/flywheel_sampler.py) 實作零浪費持續學習飛輪（模擬顯示 15% 標註量即可達全量 99% Macro-F1，50% 資料量反超 100% 全量訓練）：

1. **5 訊號多任務取樣（`score_multitask_candidate`）**：融合 L2 Margin（`0.30`）、Energy/OSR 新穎度（`0.25`）、Rare-class 反比權重（`0.20`）、CJK 稀疏度（`0.15`）與超長文本加權（`0.10`），搭配 **64-bit SimHash + 公司上限（`<= 3`）+ $`\mathbf{z}_{\text{doc}}`$ 餘弦相似度閾值（`0.92`）**去重，並對齊 Golden/Test 保留公司鎖定清單零污染。
2. **Silver-Poison Guard（`passes_skill_density_and_suffix_audit`）與 Per-Head Mask（`compute_eligible_heads_mask`）**：長文（`>= 300` 字）正技能 `< 5` 個或「…能力／經驗／技巧／知識」詞尾佔比 `> 2%` 者屏蔽 `skill_pos_supervise`，防止稀疏銀標毒化訓練；其餘未標任務維持 `0` 監督遮罩。
3. **分層 Experience Replay 與 8 道 Canary 上線閘門（`verify_eight_gate_promotion`）**：
   - 依 `70%` 歷史黃金 + `30%` 新增核准標籤混合微調；
   - 上線前必須全數通過：(1) Overall Role L2、(2) Tail / New-18 L2、(3) CJK Skill Recall、(4) OOT AUROC、(5) Negated Leak `<= 1.5%`、(6) 校準 ECE、(7) **Tier-1 屬性非退步（`>= -0.005`）**、(8) **零原文幻覺且 CPU p95 延遲 `<= 120 ms`**。

---

## 5. 黃金人工評測與高價值訓練標註規範（V4 81 職類 / 17 類技能）

- **Golden Dataset v1（`300` 筆未見公司盲測，`50` 筆雙人 IAA 檢核 $`\kappa_{\text{L2}} \ge 0.80`$, $`\kappa_{\text{L1}} \ge 0.85`$ ）**：[`golden_eval/extract_golden_dataset.py`](golden_eval/extract_golden_dataset.py) 與 [`golden_eval/score_golden.py`](golden_eval/score_golden.py)。
- **High-ROI Human Training Queue v1（`2,000` 筆錯誤驅動訓練佇列，[`golden_eval/extract_human_training_dataset.py`](golden_eval/extract_human_training_dataset.py)）**：嚴格與 `val`/`test`/Golden 零公司重疊，依 `P0_Critical (850)`（CJK 弱勢領域 `550` + OOT 邊界 `300`）→ `P1_High (650)`（高混淆兄弟職類 `350` + 長尾與 New-18 `300`）→ `P2_Medium (500)`（超長 JD `250` + 否定語氣 `250`）順序標註。

<details>
<summary>展開人工標註核心鐵則、V4 16 L1 / 81 L2 職類表與 17 類技能定義</summary>

#### 標註三大鐵則
1. **內文職責優先於標題（Body Beats Title）**：以 `body` 日常工作佔比 `> 50%` 決定核心職類。
2. **最精準單一 L2（Most Specific L2）**：可歸入 `backend_engineer`／`frontend_engineer`／`fullstack_engineer`／`mobile_engineer` 時不退回泛稱 `software_engineer`。
3. **技能原文逐字一致（Verbatim Only）**：直接複製原文最小名詞片語，剝除「熟悉／能力／經驗／佳」等修飾語（例如僅標 `"財務報表分析"` 而非 `"熟悉財務報表分析能力"`），並列詞拆開、不標學歷／福利／空泛形容詞；明確否定（如「不需具備 React」）標為 `assertion="negated"` 以測試 `0%` 洩漏。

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

## 6. ONNX I/O 跨庫契約、訓練匯出指令與 PR CI

- **ONNX I/O 跨庫契約（[`config/onnx_io_contract.json`](config/onnx_io_contract.json)）**：與 `xdata-pipelines/config/onnx_io_contract.json` 維持逐鍵完全一致（涵蓋 `v5`–`v9.7` 檔名對照、`v8_output_names`、`v97_output_names_fallback` 16 個輸出張量、Industry 18 類、Seniority 6/7 類、Manager/AI Adoption/QualityFlag 標籤與 `max_span_width=14`），並由 [`tests/test_onnx_io_contract.py`](tests/test_onnx_io_contract.py) 驗證。

```bash
# 1. 匯出 V9.7 Per-Channel Mixed INT8 ONNX + 擬合 Conformal / OOF Hybrid OSR / Multi-View ACL 校準包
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

# 3. 本機靜態與單元／契約測試
python3 -m compileall -q *.py
ruff check --select F821 *.py
python3 -m unittest discover -s tests -v
python3 -m unittest tests/test_onnx_io_contract.py -v
```

- **CI 驗證管線**：
  - **GitHub Actions（[`.github/workflows/checks.yml`](.github/workflows/checks.yml)）**：於每次 push / PR 執行 `compileall`、`ruff check --select F821` 與 `unittest discover -s tests`。
  - **Cloud Build PR CI（[`cloudbuild-pr.yaml`](cloudbuild-pr.yaml) 與 [`tools/pr_test_receipt.py`](tools/pr_test_receipt.py)）**：於低權限 `xdata-pr-ci` SA 下執行 `compileall`、`ruff-f821`、`unittest` 與 `onnx-io-contract` 四大套件，並產出符合 `schema_version: 1` 的統一 Test Receipt。

<details>
<summary>核心參考文獻（References）</summary>

1. **Conformal & Selective Classification**: Vovk et al. (2005) *Algorithmic Learning in a Random World*; Papadopoulos et al. (2002) *ECML*; Sadinle, Lei & Wasserman (2019) *JASA* (LAC); Angelopoulos & Bates (2023) *Foundations and Trends in ML*; Deng et al. (2012) *CVPR* (Hierarchical Hedging); Geifman & El-Yaniv (2017) *NeurIPS*.
2. **Open-Set Recognition & OOD**: Scheirer et al. (2013) *IEEE TPAMI*; Geng et al. (2021) *IEEE TPAMI*; Lee et al. (2018) *NeurIPS* (Mahalanobis); Ledoit & Wolf (2004) *JMVA* (Shrinkage Precision); Liu et al. (2020) *NeurIPS* (Energy); Snell et al. (2017) *NeurIPS* (Prototypical Networks).
3. **Multi-Task, Span, RoPE & Quantization**: Wang et al. (2024) *Multilingual E5*; Su et al. (2021) *RoFormer*; Su et al. (2022) *Global Pointer*; Kiryo et al. (2017) *NeurIPS* (PU Learning); Menon et al. (2021) *ICLR* (Logit Adjustment); Yu et al. (2020) *NeurIPS* (PCGrad); Guo et al. (2017) *ICML* (Calibration); Dettmers et al. (2022) *NeurIPS* (`LLM.int8()`); Bondarenko et al. (2021) *EMNLP* (Transformer Quantization Outliers).
4. **Active & Continual Learning**: Settles (2009); Scheffer et al. (2001); Blum & Mitchell (1998); Muslea et al. (2000) (Co-Testing); Sener & Savarese (2018) *ICLR*; Rolnick et al. (2019) *NeurIPS* (Experience Replay); Mundt et al. (2023) *Neural Networks*; Charikar (2002) *STOC* (SimHash).

</details>
