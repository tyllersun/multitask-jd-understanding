# xdata-model-training

Training, evaluation, calibration, Zero-Gemini ACL (Active Continuous Learning), and Per-Channel Mixed INT8 ONNX export pipeline for the XData unified job-role, verbatim skill, and Tier-1 attribute models (`v1`–`v9.7`).

- **V8 Reference:** [Architecture, methodology, benchmarks and references (繁體中文)](docs/V8_MODEL_ARCHITECTURE.md) · [Architecture figure](docs/v8-architecture.svg).
- **Zero-Gemini ACL & Pipeline Serving Companion:** [`Xchange-Taiwan/xdata-pipelines#116`](https://github.com/Xchange-Taiwan/xdata-pipelines/pull/116) · `xdata_pipeline/cleaning/README.md`

> **Note:** Model weights (`*.pt`, `*.onnx`, `onnx_bundle_*/`), tokenizers, `.npz` calibration bundles (`acl_calibration.npz`), and raw datasets (`data/`, `shadow/`) are intentionally excluded via `.gitignore`. Only training/export/calibration code, tests, documentation, and lightweight JSON evaluation reports are tracked.

## Key Files

- **Architecture & Preprocessing**
  - `model.py` — Unified `v1`–`v6` multi-task model (`intfloat/multilingual-e5-small` + dual-zone role head + factorized span head).
  - `model_v7.py` — End-to-end `v7` multi-window (`4×384`) architecture with `CrossChunkContextFusion`, `LatentZoneSalienceHead`, `CrossChunkSalienceRoleHead`, and configurable `BandedSpanHeadV7` (PU banded GlobalPointer).
  - `model_v8.py` — V7 shared encoder with `job-role-v4` (16 L1 / 81 L2), 17 skill categories, and V7 warm-start support.
  - `model_v9.py` — `SP-DyChunk` + `1D ChunkRoPE` (`RotaryCrossChunkFusionV9`) + `ZoneGatedRoleHeadV9`.
  - `model_v95_tier1.py` — `XDataUnifiedModelV95` (`m4_attn_routed` / `m5_base_native` `768d`): 9-head unified architecture adding Industry (18), Seniority (CORAL + CLS + has-gate), Manager, AI Adoption, Secondary Role + Hybrid Gate, Dual-Field Meta (`company_name` / `industry_raw` dropout masking), and gradient-isolated `QualityFlagHead`.
  - `condenser.py`, `raw_chunker.py`, `raw_chunker_v9.py` — Text window packing, exact raw character offsets, and zone salience pruning.
- **V9.7 ONNX Export, Zero-Gemini ACL Calibration & Active Learning Flywheel**
  - `export_onnx_v97.py` — Exports V9.5/V9.6/V9.7 (`Exp 11C`) checkpoints to Per-Channel Mixed INT8 ONNX (`QuantizedWordEmbedding` + quantized encoder `MatMul`/`Gemm` + FP32 heads & `FFN output.dense`), writes V9.7 thresholds (`lzone_negated_idx=1`, dual-script span, `ai_bias`), and optionally embeds `acl_calibration.npz`.
  - `build_v97_acl_calibration.py` — Fits post-hoc **Split Conformal Prediction** quantiles, **Ledoit-Wolf Shrinkage Mahalanobis + Free Energy + Spherical OOT Margin Hybrid OSR**, and **Multi-View `P(L1 | Industry)`** compatibility tables on held-out `dev` splits.
  - `active_learning/flywheel_sampler.py` — Multi-task AL acquisition scorer, SimHash + company + `z_doc` cosine diversity deduplication, **Silver-Poison Guard** (`passes_skill_density_and_suffix_audit`), per-head supervision masks (`compute_eligible_heads_mask`), stratified historical **Experience Replay**, and **8-Gate Canary Promotion Contract** (`verify_eight_gate_promotion`).
  - `paths.py` — Dual-mode root / `XDATA_PIPELINES_ROOT` path resolution.
- **Training, Remote Execution & Legacy Export (`v1`–`v8`)**
  - `train_mac.py`, `train_v5.py`, `train_v6.py`, `train_v7.py`, `train_v8.py` — Multi-task training scripts (CUDA FP16, TPU BF16, Apple MPS).
  - `export_onnx.py`, `export_onnx_v6.py`, `export_onnx_v7.py`, `export_onnx_v8.py`, `qat_quantize.py`, `role_calibration.py` — Legacy V5–V8 INT8 ONNX export & Float64 temperature calibration.
- **Tests & Verification**
  - `tests/test_v97_pipeline_integration.py` — M4 (`384d`) & M5 (`768d`) Mixed INT8 ONNX export parity + `acl_calibration.npz` + live `UnifiedOnnxCascade` integration + 8-Gate AL Flywheel & Silver-Poison Guard checks.
  - `tests/test_research_modules.py`, `tests/test_role_calibration.py`, `tests/test_v8_fixes.py` — Existing calibration, flywheel, and hygiene unit tests.

---

## V9.7 Zero-Gemini ACL 技術架構、數學原理與實證結果

在無法依賴外部 Gemini API（或需極小化 API 成本）的生產情境下，XData V9.7 將系統重構為 **本地 INT8 ONNX 確定性決策 + 統計校準拒答 + 四視角分歧排序 + 人機持續學習閉環（Active Continuous Learning, ACL）**，訓練權重完全不變，僅透過 `dev (1,098)` 統計擬合與推論路由重組即可發揮高精度本地理解能力。

### 1. 架構資料流（Offline Calibration -> Online Routing -> Continual Replay）

```mermaid
flowchart LR
  CKPT["Exp 11C Checkpoint\n(e5-base 768d / m5_base_native)"] --> EXP["export_onnx_v97.py\n(Per-Channel INT8 + FP32 Heads/FFN.out)"]
  DEV["Held-out dev split (1,098)\n(zero company leak)"] --> CAL["build_v97_acl_calibration.py\n(Conformal + Ledoit-Wolf OSR + P(L1|Ind))"]
  EXP & CAL --> BUNDLE["ONNX Bundle\n(xdata_unified_v97_int8.onnx + acl_calibration.npz)"]
  BUNDLE --> SERVE["xdata-pipelines Runtime\n(Local Accept / Same-L1 / Hybrid OSR / Partial Commit)"]
  SERVE --> AL["ALSidecarLedger\n(Margin + Multi-View + OSR Priority + SimHash)"]
  AL --> HUMAN["Human Audit / Sheet Clusters"]
  HUMAN --> FLY["flywheel_sampler.py\n(Silver-Poison Guard + Replay + 8-Gate Promotion)"]
  FLY --> CKPT
```

### 2. 核心演算法與數學原理

#### (a) Split Conformal Prediction（LAC）與階層式 L1 保底拒答（`build_v97_acl_calibration.py`）
以 Float64 溫度縮放融合 L2 與 L1 logits 取得聯合機率 $p_{\text{joint}}(c \mid x) = \operatorname{softmax}(\log p_{\text{L2}}(x) + \alpha_{\text{cal}}\log p_{\text{L1}}(\pi(c)\mid x))_c$，採用 **Least Ambiguous Classifier (LAC)** 不符合度分數 $s_i = 1 - p_{\text{joint}}(y_i \mid x_i)$（Sadinle et al., 2019）。於獨立 `dev` 校準集（$n_{\text{cal}} = 1{,}086$）依有限樣本修正式計算分位數（Papadopoulos et al., 2002；Vovk et al., 2005）：

$$\hat{q}_{1-\alpha} = \operatorname{Quantile}\!\left(\{s_i\}_{i=1}^{n_{\text{cal}}},\; \min\!\left(1,\; \frac{\lceil (n_{\text{cal}}+1)(1-\alpha) \rceil}{n_{\text{cal}}}\right)\right)$$

於可交換性假設下保證 $\mathbb{P}(Y_{\text{new}} \in \mathcal{C}_\alpha(X_{\text{new}})) \ge 1 - \alpha$，其中預測集合 $\mathcal{C}_\alpha(x) = \{c \in \mathcal{Y}_{\text{L2}} : 1 - p_{\text{joint}}(c \mid x) \le \hat{q}_{1-\alpha}\}$：
- $|\mathcal{C}_\alpha(x)| = 1$：Conformal Singleton 直出 `local_accept`（可搭配 `NeuralSingletonFirst` 覆寫衝突的 `title_rule`）。
- $2 \le |\mathcal{C}_\alpha(x)| \le 3$ 且同 L1 家族：Hierarchical Hedging（Deng et al., 2012），降級輸出 `local_accept_l1_only`（保住高準確 L1 家族而不強猜 L2）。
- 其餘高歧義或跨 L1 樣本：在 `zero_gemini_mode` 下非阻塞進入 AL 佇列。

#### (b) Hybrid Open-Set Recognition（OSR）四特徵融合閘門
純神經 `p_oot` 對跨領域未見詞彙或非 JD 雜訊仍常過度自信。本模組於單位超球面表徵 $\mathbf{z} = \mathbf{z}_{\text{doc}} / \|\mathbf{z}_{\text{doc}}\|_2$ 融合四種互補幾何與密度統計量：
1. **收縮類中心與 Ledoit-Wolf Shrinkage Mahalanobis 距離**（Lee et al., 2018；Ledoit & Wolf, 2004）：對 `dev` 樣本數 $\ge 3$ 的類別計算 $\boldsymbol{\mu}_c = \operatorname{normalize}(0.5\,\mathbf{w}_{\text{l2}, c} + 0.5\,\bar{\mathbf{z}}_c)$，並估計高維正定精度矩陣 $\hat{\boldsymbol{\Sigma}}_{\text{LW}}^{-1}$，計算最近馬氏距離 $\min_c \sqrt{(\mathbf{z}-\boldsymbol{\mu}_c)^\top \hat{\boldsymbol{\Sigma}}_{\text{LW}}^{-1}(\mathbf{z}-\boldsymbol{\mu}_c)}$。
2. **Free Energy Score**（Liu et al., 2020）：$E(x) = -\log\sum_{c=1}^{|\mathcal{Y}_{\text{L2}}|} \exp(s_{\text{L2}, c})$。
3. **Spherical OOT Margin**：`OnlineSphericalEMeansOOT` 24 原型最大餘弦相似度減去已知類別原型最大餘弦相似度 $\max_m \mathbf{z}^\top \mathbf{w}_{\text{oot}, m} - \max_c \mathbf{z}^\top \mathbf{w}_{\text{l2}, c}$。
4. **原生軟最大機率 $p_{\text{oot}}$**。

經 z-score 標準化後由平衡 `LogisticRegression(C=0.5)` 融合，並於 `dev` 設定 95% in-taxonomy 保留閾值 $\tau_{95}$，有效阻絕未見 OOT 職缺外洩。

#### (c) Multi-View 條件相容表 $P(\text{L1}\mid\text{Industry})$ 與 ACL 飛輪閉環（`flywheel_sampler.py`）
- **跨頭相容先驗**：以 Laplace 平滑（$+0.5$）於 `dev` 建立 `18 x 16` $P(\text{L1}\mid\text{Industry})$ 條件機率表（低於 `0.05` 判定產業—職類跨頭衝突），配合詞彙視角、原型最近鄰與聯合預測構成 Four-View Co-Testing（Blum & Mitchell, 1998；Muslea et al., 2000）。
- **多任務採樣與三重去重**：`score_multitask_candidate` 融合 L2 Margin、Industry 熵、OOT 邊界、Hybrid/Tier-1 不確定性、長尾反比先驗、CJK 灰區密度與教師分歧，並結合 **64-bit SimHash（Charikar, 2002）**、公司上限與 `z_doc` 餘弦相似度閾值（預設 `0.92`）防止重複或同質樣本浪費審核預算（Sener & Savarese, 2018）。
- **Silver-Poison Guard 與 Per-Head Mask**（`passes_skill_density_and_suffix_audit`, `compute_eligible_heads_mask`）：針對長文（`>= 300` 字）正技能 `< 5` 個或中文「…能力／經驗／技巧／知識」詞尾佔比 `> 2%` 者屏蔽 `skill_pos_supervise`，阻絕稀疏漏標回歸；各頭部維持獨立 0/1 監督遮罩。
- **Experience Replay & 8-Gate Canary Promotion**（`build_replay_buffer`, `verify_eight_gate_promotion`）：依職類分層回放歷史黃金集以防災難遺忘（Rolnick et al., 2019；Mundt et al., 2023），上線前需通過 Role / Tail-New18 / CJK Recall / OOT AUROC / Negated Leak (`<= 1.5%`) / ECE / **Tier-1 非退步（`-0.005`）** / **零幻覺且 CPU p95 延遲 `<= 120 ms`** 共八道自動化閘門。

### 3. `Exp 11C` 實證數據與 CLI 指令

- **本機正式匯出（`xdata_v95_m11c_v97_e5base_75k_wave2_v2.pt`）**：
  - `602.7 MB` INT8 ONNX（量化 `276` 個編碼器 `MatMul`/`Gemm`，保留 `100` 個頭部與 `FFN output.dense` 為 FP32）+ `1,399.39 KB` `acl_calibration.npz`
  - `dev (1,098)` ACL 校準：Conformal $n_{\text{cal}} = 1{,}086$（$\alpha = 0.08 \Rightarrow \hat{q} = 0.906051$）；Hybrid OSR **`dev_auroc = 0.9987`**（$n_{\text{oot}}=12$, `thr_95ret = -1.551657`）；Multi-View `18 x 16` $P(\text{L1}\mid\text{Industry})$。
- **Kaggle T4 盲測表現**：
  - `Tier1_Test (1,633)`：Role L2 `0.8728`；`title_rule != Exp 11C` 7 筆衝突中 **`Exp 11C` 贏 `6` 筆 / 規則 `0` 筆**；Conformal（$\alpha=0.08$）Singleton `76.6%` 覆蓋（**`94.96%`** 準確率）、`152` 筆同 L1 保底達 **`98.0%`**；Hybrid OSR AUROC **`0.9591`（`Rec@95%Ret = 85.7%` vs 原生 `71.4%`）**；Margin Top-20% HITL 捕獲 `64.4%` 錯誤將有效 L2 推至 **`95.47%`**。
  - `Golden (300)`：Role L2 `0.8247`（CLEAR `0.9348`）；Hybrid OSR AUROC **`0.9145`（`Rec@95%Ret = 66.7%` vs 原生 `22.2%`，3 倍提升）**；Body Skill F1 **`63.89%`**（Relax `68.39%`）對比純字典 `19.53%`，搭配 Optimistic Partial Commit 將卡住率由 `78.3%` 降至 **`0%`**；未收錄詞群聚於 Top-50 / Top-200 / Top-500 提供 **`41.8x` / `21.2x` / `12.3x`** 標註槓桿。

```bash
# Export V9.7 Per-Channel Mixed INT8 ONNX bundle + fit Conformal / Hybrid OSR / Multi-View ACL calibration on dev split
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

# Integration tests (M4/M5 INT8 parity + acl_calibration.npz + 8-Gate AL Flywheel)
python3 -m unittest tests/test_v97_pipeline_integration.py -v
```

### 4. 參考文獻（References）

1. **Conformal Prediction**: Vovk, V., Gammerman, A., & Shafer, G. (2005). *Algorithmic Learning in a Random World*. Springer; Papadopoulos, H. et al. (2002). *Inductive Confidence Machines for Regression* (ECML); Sadinle, M., Lei, J., & Wasserman, L. (2019). *Least Ambiguous Set-Valued Classifiers with Bounded Error Levels*. *JASA*, 114(525), 223–234; Angelopoulos, A. N., & Bates, S. (2023). *Conformal Prediction: A Gentle Introduction*. *Foundations and Trends in ML*, 16(4) (arXiv:2107.07511).
2. **Hierarchical Hedging & Selective Classification**: Deng, J. et al. (2012). *Hedging Your Bets: Optimizing Accuracy-Specificity Trade-offs in Large Scale Visual Recognition*. *CVPR*; Geifman, Y., & El-Yaniv, R. (2017). *Selective Classification for Deep Neural Networks*. *NeurIPS*.
3. **Open-Set Recognition & OOD**: Scheirer, W. J. et al. (2013). *Toward Open Set Recognition*. *IEEE TPAMI*, 35(7); Geng, C., Huang, S.-J., & Chen, S. (2021). *Recent Advances in Open Set Recognition: A Survey*. *IEEE TPAMI*, 43(10); Lee, K. et al. (2018). *A Simple Unified Framework for Detecting Out-of-Distribution Samples and Adversarial Attacks*. *NeurIPS*; Ledoit, O., & Wolf, M. (2004). *A well-conditioned estimator for large-dimensional covariance matrices*. *JMVA*, 88(2); Liu, W. et al. (2020). *Energy-based Out-of-distribution Detection*. *NeurIPS*.
4. **Multi-View Co-Testing & Active Learning**: Settles, B. (2009). *Active Learning Literature Survey*. Univ. of Wisconsin–Madison CS TR 1648; Scheffer, T. et al. (2001). *Active Hidden Markov Models for Information Extraction*. *IDA*; Blum, A., & Mitchell, T. (1998). *Combining Labeled and Unlabeled Data with Co-Training*. *COLT*; Muslea, I., Minton, S., & Knoblock, C. A. (2000). *Selective Sampling With Redundant Views (Co-Testing)*. *AAAI*; Sener, O., & Savarese, S. (2018). *Active Learning for Convolutional Neural Networks: A Core-Set Approach*. *ICLR*.
5. **Continual Learning, Replay, Deduplication & Outlier-Aware INT8**: Rolnick, D. et al. (2019). *Experience Replay for Continual Learning*. *NeurIPS*; Mundt, M. et al. (2023). *A Wholistic View of Continual Learning with Deep Neural Networks: Forgotten Lessons and the Bridge to Active and Open World Learning*. *Neural Networks*, 160; Charikar, M. S. (2002). *Similarity Estimation Techniques from Rounding Algorithms*. *STOC*; Guo, C. et al. (2017). *On Calibration of Modern Neural Networks*. *ICML*; Dettmers, T. et al. (2022). *LLM.int8()* (*NeurIPS*); Bondarenko, Y., Nagel, M., & Blankevoort, T. (2021). *Understanding and Overcoming the Challenges of Efficient Transformer Quantization* (*EMNLP*).

## V8 training and evaluation

Run from the model repository with the V8 datasets and taxonomy artifacts in `data/`, the tokenizer in `checkpoints/tokenizer/`, and the V7 checkpoint in `checkpoints/`. Add the `xdata-pipelines` checkout to `PYTHONPATH`.

```bash
python3 -u train_v8.py
python3 -u export_onnx_v8.py
```

Use `build_v8_datasets.py` to rebuild the datasets from existing annotations. The preparation scripts assume a local `xdata-pipelines` checkout path via `PIPELINES_ROOT`. `curate_v8_data.py` generates annotations using BigQuery and Gemini, and `backfill_v8_roles_to_gcs.py` handles role backfill.

## V7 quickstart

Ensure `xdata-pipelines` is on `PYTHONPATH` (for taxonomy & cleaning contracts):

```bash
export PYTHONPATH=/path/to/xdata-pipelines:/path/to/xdata-model-training

# Local Apple Silicon MPS / CUDA training (v7)
python3 -u train_v7.py

# Export INT8 ONNX & run all 5 benchmarks (v7)
python3 -u export_onnx_v7.py

# Or submit remotely to Google Colab (T4 -> TPU v5e-1 fallback)
python3 -u submit_colab_train.py --gpu T4 --session xdata-v7-accel --script train_v7.py --export-script export_onnx_v7.py --version v7
```
