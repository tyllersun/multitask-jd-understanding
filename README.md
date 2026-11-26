# xdata-model-training

**English** | [繁體中文](./README.zh-TW.md)

Training, evaluation, statistical calibration, Zero-Gemini Active Continuous Learning (ACL), and Per-Channel Mixed INT8 ONNX export pipeline for the **XData Unified Job Description Understanding Model** (`v1`–`v9.7`).

> **Platform Overview**: Companion platform documentation lives in `Xchange-Taiwan/xdata-infra` (`README.md`) and serving/deployment integration in `Xchange-Taiwan/xdata-pipelines` (`README.md`).
>
> **Artifact Tracking Policy**: Large model weights (`*.pt`, `*.onnx`, `onnx_bundle_*/`), tokenizers (`checkpoints/tokenizer/`), `.npz` calibration bundles (`acl_calibration.npz`), and raw/labeled datasets (`data/`, `shadow/`) are strictly excluded via [`.gitignore`](.gitignore). Git tracks only training/export/calibration code, tests, documentation, the ONNX I/O contract, and lightweight JSON evaluation reports.

---

## Key Highlights (`V9.7 / Exp 11C` INT8 ONNX)

| Benchmark / Capability | Scope | Key Result |
|---|---|---|
| **Primary Job Role (`L2`)** | `Tier1_Test (1,633)` / `Golden (300)` | **`0.8728`** (`6` wins vs `0` for `title_rule` on 7 conflicts) / **`0.8247`** (`CLEAR 0.9348`) |
| **Split Conformal Singleton (`local_accept`)** | `Tier1_Test (1,633)`, $`\alpha = 0.08`$ | **`76.6%`** coverage at **`94.96%`** accuracy |
| **Hierarchical L1 Hedging (`local_accept_l1_only`)** | `Tier1_Test` ($`2 \le \lvert \mathcal{C}_\alpha \rvert \le 3`$, same L1) | **`98.0%`** L1 accuracy across `152` hedged rows |
| **Hybrid OSR (OOT Detection)** | `dev` / `Tier1_Test` / `Golden (300)` | AUROC **`0.9987`** / **`0.9591`** (`Rec@95%Ret 85.7%`) / **`0.9145`** (`Rec@95%Ret 66.7%`, 3x over native) |
| **Verbatim Skill Span Extraction** | `Golden (300)` body skills | **`63.89%`** Strict F1 (**`68.39%`** Relaxed) vs `19.53%` lexicon baseline; **`0%`** hallucination |
| **Per-Channel Mixed INT8 Quantization** | `V9` / `Exp 11C` ONNX (`602.7 MB`) | **`-78.0%`** max L2 logit drift (`3.973 -> 0.873`) by keeping `FFN output.dense` and heads in FP32 |

---

## Table of Contents

- [1. Repository Layout & Model Evolution (v1–v9.7)](#1-repository-layout--model-evolution-v1v97)
- [2. V9.7 Zero-Gemini ACL Architecture, Math & Benchmarks](#2-v97-zero-gemini-acl-architecture-math--benchmarks)
- [3. V8 / V9 Multi-Task Shared Backbone & Ablation Summary](#3-v8--v9-multi-task-shared-backbone--ablation-summary)
- [4. Active Learning Flywheel, Silver-Poison Guard & 8-Gate Promotion](#4-active-learning-flywheel-silver-poison-guard--8-gate-promotion)
- [5. Human Golden Evaluation & Annotation Guidelines (V4 Taxonomy)](#5-human-golden-evaluation--annotation-guidelines-v4-taxonomy)
- [6. Cross-Repo ONNX I/O Contract, CLI Commands & PR CI](#6-cross-repo-onnx-io-contract-cli-commands--pr-ci)

---

## 1. Repository Layout & Model Evolution (v1–v9.7)

| Category | Files & Responsibilities |
|---|---|
| **Models & Window Chunking** | • [`model.py`](model.py): Unified `v1`–`v6` (`multilingual-e5-small` + `DualZoneRoleHead` + `FactorizedSpanHead`).<br>• [`model_v7.py`](model_v7.py): Multi-window (`4 x 384`) `CrossChunkContextFusion`, `LatentZoneSalienceHead`, and `BandedSpanHeadV7`.<br>• [`model_v8.py`](model_v8.py): Upgraded to `job-role-v4` (`16` L1 / `81` L2), `17` skill categories, `24` spherical OOT prototypes, and PCGrad.<br>• [`model_v9.py`](model_v9.py): `SP-DyChunk` + `1D ChunkRoPE` (`RotaryCrossChunkFusionV9`) + `ZoneGatedRoleHeadV9` (dynamic `K <= 8` windows up to ~3,072 tokens).<br>• [`model_v95_tier1.py`](model_v95_tier1.py): `XDataUnifiedModelV95` (`m4_attn_routed` `384d` / `m5_base_native` `768d`) 9-head architecture: Role L1/L2, Verbatim Skills, Industry (`18`), Seniority (`CORAL` + `CLS` + `has_gate`), Manager (`3`), AI Adoption (`4`), Secondary Role + Hybrid Gate, Dual-Field Meta masking, and gradient-isolated `QualityFlagHead` (`3`).<br>• [`condenser.py`](condenser.py), [`raw_chunker.py`](raw_chunker.py), [`raw_chunker_v9.py`](raw_chunker_v9.py): Multi-window raw text packing, exact character offsets, and salience pruning. |
| **V9.7 ONNX Export & ACL Calibration** | • [`export_onnx_v97.py`](export_onnx_v97.py): Exports V9.5/V9.6/V9.7 (`Exp 11C`) to Per-Channel Mixed INT8 ONNX (`QuantizedWordEmbedding` + quantized encoder `MatMul`/`Gemm` + FP32 heads & `FFN output.dense`), supporting eager export, x86 `reduce_range=True`, `lzone_negated_idx=1`, script-aware skill thresholds, and embedded `acl_calibration.npz`.<br>• [`build_v97_acl_calibration.py`](build_v97_acl_calibration.py): Fits **Split Conformal Prediction**, **OOF Hybrid OSR** (collapsed-prototype guard + out-of-fold Ledoit-Wolf Mahalanobis + Free Energy + Spherical OOT Margin + $`p_{\text{oot}}`$), and **Multi-View `P(L1 | Industry)`** on `dev`.<br>• [`active_learning/flywheel_sampler.py`](active_learning/flywheel_sampler.py): 5-signal AL scoring, SimHash + company cap + $`\mathbf{z}_{\text{doc}}`$ cosine deduplication, Silver-Poison Guard, per-head masks, stratified Experience Replay, and 8-gate canary promotion.<br>• [`paths.py`](paths.py): Dual-mode root & `XDATA_PIPELINES_ROOT` resolver. |
| **Training & Legacy Exporters** | [`train_mac.py`](train_mac.py), [`train_v5.py`](train_v5.py)–[`train_v8.py`](train_v8.py) (CUDA FP16 / TPU BF16 / Apple MPS); [`export_onnx.py`](export_onnx.py), [`export_onnx_v6.py`](export_onnx_v6.py)–[`export_onnx_v8.py`](export_onnx_v8.py), [`qat_quantize.py`](qat_quantize.py), [`role_calibration.py`](role_calibration.py) (Float64 temperature calibration). |
| **Contracts, Benchmarks & Eval** | [`config/onnx_io_contract.json`](config/onnx_io_contract.json), [`benchmark_study/`](benchmark_study/) (11-model benchmark, Fair 5-Arm V9 ablation, CJK diagnostic, mixed quantization, 8-method OSR, and AL simulation reports), [`golden_eval/`](golden_eval/) (Golden 300 blind extraction/scoring and 2,000-row high-ROI training queue), [`tests/`](tests/). |

![XData Unified Model Architecture](docs/v8-architecture.svg)

---

## 2. V9.7 Zero-Gemini ACL Architecture, Math & Benchmarks

In environments without external Gemini API quota, V9.7 keeps model weights frozen and combines held-out `dev (1,098)` statistical calibration with deterministic runtime routing to enable **high-confidence local INT8 ONNX commits, hierarchical L1 hedging, open-set rejection, and a continuous learning loop**:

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

### 2.1 Split Conformal Prediction (LAC) & Hierarchical L1 Hedging

Using Float64 temperature scaling, L2 and L1 logits are fused into a calibrated joint distribution:

```math
p_{\text{joint}}(c \mid x) = \operatorname{softmax}\!\Big(\log p_{\text{L2}}(x) + \alpha_{\text{cal}} \log p_{\text{L1}}(\pi(c) \mid x)\Big)_c
```

where $`\pi(c)`$ maps each L2 class $`c \in \mathcal{Y}_{\text{L2}}`$ to its parent L1 family. Following the **Least Ambiguous Classifier (LAC)**, the nonconformity score is $`s_i = 1 - p_{\text{joint}}(y_i \mid x_i)`$. On the held-out in-taxonomy `dev` calibration set ($`n_{\text{cal}} = 1{,}086`$), the finite-sample quantile is computed as:

```math
\hat{q}_{1-\alpha} = \operatorname{Quantile}\!\left(\{s_i\}_{i=1}^{n_{\text{cal}}},\; \min\!\left(1,\; \frac{\lceil (n_{\text{cal}}+1)(1-\alpha) \rceil}{n_{\text{cal}}}\right)\right)
```

Under exchangeability, the prediction set

```math
\mathcal{C}_\alpha(x) = \big\{c \in \mathcal{Y}_{\text{L2}} : 1 - p_{\text{joint}}(c \mid x) \le \hat{q}_{1-\alpha}\big\}
```

guarantees $`\mathbb{P}(Y_{\text{new}} \in \mathcal{C}_\alpha(X_{\text{new}})) \ge 1 - \alpha`$. Inference routes each JD deterministically:
- **Singleton (`local_accept`)**: When $`\lvert \mathcal{C}_\alpha(x) \rvert = 1`$, accept the L2 prediction locally (optionally overriding conflicting `title_rule` heuristics via `NeuralSingletonFirst`).
- **Hierarchical Hedging (`local_accept_l1_only`)**: When $`2 \le \lvert \mathcal{C}_\alpha(x) \rvert \le 3`$ and every candidate shares the same L1 parent, emit the L1 family with high precision instead of guessing among sibling L2 roles.
- **Ambiguous / Cross-L1**: In `zero_gemini_mode`, log non-blocking to the Active Learning sidecar queue.

### 2.2 Hybrid Open-Set Recognition (OSR) Four-Signal Gate

Because a standalone neural softmax head ($`p_{\text{oot}}`$) is overconfident on unseen cross-domain JDs, V9.7 calibrates a four-feature OSR detector on unit hypersphere embeddings $`\mathbf{z} = \mathbf{z}_{\text{doc}} / \lVert \mathbf{z}_{\text{doc}} \rVert_2`$:

1. **Collapsed OOT Prototype Guard & Out-of-Fold Ledoit-Wolf Mahalanobis Distance**:
   - Any OOT prototype $`\mathbf{w}_{\text{oot}, m}`$ whose maximum cosine similarity to any known L2 prototype reaches $`0.90`$ or higher is flagged as collapsed and excluded from calibration; affected OOT logits are recomputed from non-collapsed OOT prototypes using exact per-row spherical scale.
   - For each L2 class with $`\ge 3`$ `dev` samples, shrunk centroids are constructed as $`\boldsymbol{\mu}_c = \operatorname{normalize}(0.5\,\mathbf{w}_{\text{l2}, c} + 0.5\,\bar{\mathbf{z}}_c)`$ alongside the Ledoit-Wolf shrinkage precision matrix $`\hat{\boldsymbol{\Sigma}}_{\text{LW}}^{-1}`$:

```math
d_{\text{Maha}}(\mathbf{z}) = \min_{c} \sqrt{(\mathbf{z} - \boldsymbol{\mu}_c)^\top \hat{\boldsymbol{\Sigma}}_{\text{LW}}^{-1} (\mathbf{z} - \boldsymbol{\mu}_c)}
```

   - During calibration, $`d_{\text{Maha}}`$ is computed via strict **stratified out-of-fold cross-validation** (`oof_cv`, up to `5` folds) to eliminate in-sample centroid/precision distance leakage, while full-`dev` centroids and $`\hat{\boldsymbol{\Sigma}}_{\text{LW}}^{-1}`$ are exported for serving.
2. **Unscaled Free Energy Score**:

```math
E(x) = -\log \sum_{c=1}^{\lvert \mathcal{Y}_{\text{L2}} \rvert} \exp(s_{\text{L2}, c})
```

3. **Spherical OOT Cosine Margin** (over valid non-collapsed OOT prototypes $`\mathcal{M}_{\text{valid}}`$):

```math
m_{\text{sph}}(\mathbf{z}) = \max_{m \in \mathcal{M}_{\text{valid}}} \mathbf{z}^\top \mathbf{w}_{\text{oot}, m} - \max_{c} \mathbf{z}^\top \mathbf{w}_{\text{l2}, c}
```

4. **Native (sanitized) OOT probability**: $`p_{\text{oot}}`$.

All four signals are z-score standardized and fused via balanced L2-regularized logistic regression (`L-BFGS-B`, `C=0.5`) with **non-negative feature weights** (`coef_nonnegative=True`), locking thresholds for `95%` ($`\tau_{95}`$) and `90%` ($`\tau_{90}`$) in-taxonomy retention on `dev`.

### 2.3 Multi-View P(L1 | Industry) Compatibility & Exp 11C Benchmarks

A Laplace-smoothed ($`+0.5`$) `18 x 16` conditional matrix $`P(\text{L1} \mid \text{Industry})`$ is estimated on `dev` (cross-head conflict threshold `< 0.05`) and combined with lexicon rules, prototype nearest neighbors, and joint predictions for **Four-View Co-Testing**.

- **Local Production Export (`xdata_v95_m11c_v97_e5base_75k_wave2_v2.pt`)**: `602.7 MB` Per-Channel Mixed INT8 ONNX (`276` quantized encoder `MatMul`/`Gemm` ops; `100` heads + `FFN output.dense` kept in FP32) + `1,399.39 KB` `acl_calibration.npz`; `dev` Conformal $`\alpha = 0.08 \Rightarrow \hat{q}_{0.92} = 0.906051`$, Hybrid OSR `dev_auroc = 0.9987` ($`\tau_{95} = -1.551657`$).
- **`Tier1_Test (1,633)`**: Role L2 **`0.8728`**; on `7` `title_rule != Exp 11C` disagreements, **`Exp 11C` wins `6` vs `0` for rules**; Conformal Singleton covers `76.6%` at **`94.96%`** accuracy; `152` Same-L1 hedged rows reach **`98.0%`** L1 accuracy; Hybrid OSR AUROC **`0.9591`** (`Rec@95%Ret = 85.7%`); auditing top-20% lowest-margin rows catches `64.4%` of errors and lifts effective L2 accuracy to **`95.47%`**.
- **`Golden (300)`**: Role L2 **`0.8247`** (`CLEAR` **`0.9348`**); Hybrid OSR AUROC **`0.9145`** (`Rec@95%Ret = 66.7%` vs `22.2%` native, **3x gain**); Body Skill F1 **`63.89%`** (Relaxed **`68.39%`**) vs `19.53%` lexicon baseline, with Optimistic Partial Commit reducing stall rate to **`0%`**; unmapped terms clustered in Top-50 / Top-200 / Top-500 provide **`41.8x` / `21.2x` / `12.3x`** annotation leverage.

---

## 3. V8 / V9 Multi-Task Shared Backbone & Ablation Summary

> All V8.1/V9 benchmarks and ablations enforce **strict company-level disjoint splits + 5-band full-text SimHash deduplication** (`roles_v8.jsonl`: `22,590` rows, `2,135` unseen-company test JDs; `bodies_v8.jsonl`: `22,644` rows, `1,997` unseen-company test JDs with `54.2%` CJK coverage).

- **V8 Multi-Task Backbone (`119.7M`)**: `multilingual-e5-small` (`4 x 384` windows) + `CrossChunkContextFusion` + `LatentZoneSalienceHead` (`5` zones: `0=NOISE, 1=NEGATED, 2=DUTY, 3=REQ_REQUIRED, 4=REQ_PREFERRED`) + Banded PU GlobalPointer (`W=14`) + Stage-2 `17` skill categories x `3` assertions + symmetric **PCGrad** (`+3.05 pp` Skill F1, `+8.04 pp` CJK Recall) + **Float64 Hierarchical Temperature Calibration** (fixing FP32 L-BFGS-B underflow, cutting ECE `-45.9%` from `0.0401` to `0.0217`).
- **V9 `SP-DyChunk` Long-Context Backbone (`121.4M`)**: Eliminates 4-window truncation on ultra-long bilingual JDs (`> 1,500` tokens) via salience-ranked dynamic chunking (`K_train <= 6`, `K_infer <= 8`, `64`-token sliding overlap) + 2-layer Pre-LN Cross-Chunk Transformer with parameter-free **1D `ChunkRoPE`** + `ZoneGatedRoleHeadV9` (suppressing boilerplate/benefits windows via $`1 - \bar{p}_{\text{NOISE}}`$).

<details>
<summary>Expand Full Ablation & Empirical Study Summaries (Fair 5-Arm V9 / CJK Dual Thresholds / Mixed Quantization / 8-Method OSR / Golden 300)</summary>

1. **Fair 5-Arm Controlled-Budget Ablation (`3,500` steps from scratch, seed `2028`, Kaggle T4)**:
   - **Arm 1 (V8.1 Control, `K <= 4`)**: Role Macro-F1 `87.85%`, New-18 L2 `92.84%`, Ultra-Long Skill R `55.32%`.
   - **Arm 5 (Full V9 `SP-DyChunk`)**: Under identical steps and random seed without warm-start, improves Role Macro-F1 to **`88.59% (+0.74 pp)`**, New-18 L2 to **`94.43% (+1.59 pp)`**, Role L1 to **`92.84% (+0.44 pp)`**, ASCII Skill R to **`71.86% (+1.85 pp)`**, and Ultra-Long Skill R to **`57.39%`** (**Arm 4** reaches **`58.57%`, `+3.25 pp`**), while dynamic windowing cuts T4 inference latency by `-34%` to `-40%` (`13.14 -> 7.94 ms/doc`).
2. **CJK Skill 5-Bucket Miss Diagnostics & Script-Aware Dual Thresholds**:
   - Across `14,280` golden skill spans, `39.4%` of CJK test skills never appear in the training set (`zero_shot_0`), and `31.0%` of misses lie in the sub-threshold band `[-1.50, -0.45)`. Without retraining, script-aware thresholds (`thr_ascii=-0.25`, `thr_cjk=-0.70`) lift Golden 300 CJK Strict F1 by **`+3.75 pp`** (`CJK R +4.98 pp`) and `construction_mep` F1 by **`+10.80 pp`**.
3. **Mixed-Precision & Per-Channel Quantization Study (`8` Regimes)**:
   - Refuted the "FP32 heads only" hypothesis: transformer `FFN output.dense` layers (`12` layers) exhibit extreme per-channel outliers, causing naive per-tensor dynamic INT8 to suffer `3.973` max L2 logit drift and a `-9.37 pp` CJK Recall drop.
   - Switching to **`per_channel=True` + FP32 `FFN output.dense` and task heads** slashes max logit drift by **`-78.0%`** (`3.973 -> 0.873`), lifts Role Macro-F1 to **`88.87%` (exceeding FP32)**, retains **`99.3%`** of FP32 Skill F1, and beats legacy INT8 on Golden 300 by **`+3.79 pp` Skill F1** and **`+11.11 pp` OOT Recall**.
4. **OOT Open-Set Recognition Benchmark (`8` Detectors)**:
   - Native softmax `p_oot` on V9 achieves only `AUROC 0.8473` (`Rec@95%Ret = 37.80%`); Energy Score improves to `0.8896` (`62.20%`), while **Ledoit-Wolf Mahalanobis + Hybrid OSR** reaches **`AUROC 0.9284`**, **`Rec@95%Ret = 67.07% (+29.27 pp)`**, and **`2.16x` AUPR**.
5. **11-Model Benchmark & Golden 300 Blind Evaluation**:
   - V9 (`121.4M`) outperforms two separate `XLM-R-base` models totaling `556M` parameters on both Role Macro-F1 (`0.8974` vs `0.8744`) and Skill Extraction at minimal local cost (compared to `` `$428–$960` `` per full `820k` Gemini scan). On Human Golden 300 (`2,255` manually annotated spans), V9 ranks #1 across both tasks (Role `CLEAR` L2 `88.04%`, Strict Skill F1 `42.77%`, Ultra-Long Skill F1 `50.56%`, `0%` verbatim hallucination).

</details>

---

## 4. Active Learning Flywheel, Silver-Poison Guard & 8-Gate Promotion

[`active_learning/flywheel_sampler.py`](active_learning/flywheel_sampler.py) implements the zero-waste continual learning flywheel (offline pool simulations show `15%` annotation budget achieves `99%` of full-pool Macro-F1, and `50%` exceeds `100%` noisy-pool training):

1. **5-Signal Multi-Task Candidate Scoring (`score_multitask_candidate`)**: Combines L2 margin (`0.30`), Energy/OSR novelty (`0.25`), inverse rare-class weight (`0.20`), CJK sparsity (`0.15`), and ultra-long text bonus (`0.10`), paired with **64-bit SimHash + per-company cap (`<= 3`) + $`\mathbf{z}_{\text{doc}}`$ cosine deduplication (`0.92`)** and strict holdout-company isolation.
2. **Silver-Poison Guard (`passes_skill_density_and_suffix_audit`) & Per-Head Mask (`compute_eligible_heads_mask`)**: Long JDs (`>= 300` chars) with `< 5` positive skills or `> 2%` CJK generic-suffix noise are blocked from `skill_pos_supervise` to prevent sparse silver labels from poisoning recall; unannotated heads receive `0` loss mask.
3. **Stratified Experience Replay & 8-Gate Canary Promotion (`verify_eight_gate_promotion`)**:
   - Fine-tunes on a `70%` historical golden + `30%` newly approved replay mix.
   - Requires passing all 8 gates before rollout: (1) Overall Role L2, (2) Tail / New-18 L2, (3) CJK Skill Recall, (4) OOT AUROC, (5) Negated Leak `<= 1.5%`, (6) Calibration ECE, (7) **Tier-1 attribute non-regression (`>= -0.005`)**, and (8) **Zero verbatim hallucinations & CPU p95 latency `<= 120 ms`**.

---

## 5. Human Golden Evaluation & Annotation Guidelines (V4 Taxonomy)

- **Golden Dataset v1 (`300` unseen-company blind JDs; `50` dual-annotated IAA $`\kappa_{\text{L2}} \ge 0.80`$, $`\kappa_{\text{L1}} \ge 0.85`$ )**: [`golden_eval/extract_golden_dataset.py`](golden_eval/extract_golden_dataset.py) and [`golden_eval/score_golden.py`](golden_eval/score_golden.py).
- **High-ROI Human Training Queue v1 (`2,000` error-driven JDs, [`golden_eval/extract_human_training_dataset.py`](golden_eval/extract_human_training_dataset.py))**: Zero company overlap with `val`/`test`/Golden; prioritized across `P0_Critical (850)` (CJK weak domains `550` + OOT boundary `300`), `P1_High (650)` (sibling confusions `350` + tail/New-18 `300`), and `P2_Medium (500)` (ultra-long JDs `250` + negated assertions `250`).

<details>
<summary>Expand Annotation Rules, V4 16 L1 / 81 L2 Role Taxonomy & 17 Skill Categories</summary>

#### Three Core Annotation Rules
1. **Body Beats Title**: Assign the primary role based on `> 50%` of core daily responsibilities in `body`.
2. **Most Specific L2**: Prefer specific L2 labels (`backend_engineer`, `frontend_engineer`, `fullstack_engineer`, `mobile_engineer`) over generic `software_engineer` whenever supported by the text.
3. **Verbatim Skill Spans Only**: Copy minimal noun phrases verbatim from `body`, stripping modifiers like "familiarity with / ability / experience" (e.g., `"財務報表分析"` instead of `"熟悉財務報表分析能力"`), splitting conjunctions, excluding degrees/benefits, and tagging explicit exclusions (e.g., "React not required") as `assertion="negated"` to enforce `0%` leakage.

#### V4 Complete Role Taxonomy (16 L1 / 81 L2 + `unknown` OOT)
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

#### 17 Skill Categories (`skill_category`) & 4 Assertions (`assertion`)
- **Categories**: `programming_language`, `framework`, `database`, `cloud`, `devops`, `data`, `security`, `hardware`, `design`, `office`, `natural_language`, `business`, `finance_legal`, `healthcare_clinical`, `construction_mep`, `soft_skill`, `other`.
- **Assertions**: `required`, `preferred`, `mentioned`, `negated`.

</details>

---

## 6. Cross-Repo ONNX I/O Contract, CLI Commands & PR CI

- **Cross-Repo ONNX I/O Contract ([`config/onnx_io_contract.json`](config/onnx_io_contract.json))**: Kept key-for-key identical with `xdata-pipelines/config/onnx_io_contract.json` (covering `v5`–`v9.7` bundle filenames, `v8_output_names`, `v97_output_names_fallback` across 16 output tensors, 18 Industry labels, 6/7 Seniority labels, Manager/AI Adoption/QualityFlag labels, and `max_span_width=14`), verified by [`tests/test_onnx_io_contract.py`](tests/test_onnx_io_contract.py).

```bash
# 1. Export V9.7 Per-Channel Mixed INT8 ONNX + fit Conformal / OOF Hybrid OSR / Multi-View ACL bundle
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

# 2. Legacy V8 training & export
python3 -u train_v8.py && python3 -u export_onnx_v8.py

# 3. Local static, unit, and contract checks
python3 -m compileall -q *.py
ruff check --select F821 *.py
python3 -m unittest discover -s tests -v
python3 -m unittest tests/test_onnx_io_contract.py -v
```

- **CI Pipelines**:
  - **GitHub Actions ([`.github/workflows/checks.yml`](.github/workflows/checks.yml))**: Runs `compileall`, `ruff check --select F821`, and `unittest discover -s tests` on every push and PR.
  - **Cloud Build PR CI ([`cloudbuild-pr.yaml`](cloudbuild-pr.yaml) & [`tools/pr_test_receipt.py`](tools/pr_test_receipt.py))**: Runs `compileall`, `ruff-f821`, `unittest`, and `onnx-io-contract` under the least-privilege `xdata-pr-ci` service account and writes a `schema_version: 1` test receipt.

<details>
<summary>Core References</summary>

1. **Conformal & Selective Classification**: Vovk et al. (2005) *Algorithmic Learning in a Random World*; Papadopoulos et al. (2002) *ECML*; Sadinle, Lei & Wasserman (2019) *JASA* (LAC); Angelopoulos & Bates (2023) *Foundations and Trends in ML*; Deng et al. (2012) *CVPR* (Hierarchical Hedging); Geifman & El-Yaniv (2017) *NeurIPS*.
2. **Open-Set Recognition & OOD**: Scheirer et al. (2013) *IEEE TPAMI*; Geng et al. (2021) *IEEE TPAMI*; Lee et al. (2018) *NeurIPS* (Mahalanobis); Ledoit & Wolf (2004) *JMVA* (Shrinkage Precision); Liu et al. (2020) *NeurIPS* (Energy); Snell et al. (2017) *NeurIPS* (Prototypical Networks).
3. **Multi-Task, Span, RoPE & Quantization**: Wang et al. (2024) *Multilingual E5*; Su et al. (2021) *RoFormer*; Su et al. (2022) *Global Pointer*; Kiryo et al. (2017) *NeurIPS* (PU Learning); Menon et al. (2021) *ICLR* (Logit Adjustment); Yu et al. (2020) *NeurIPS* (PCGrad); Guo et al. (2017) *ICML* (Calibration); Dettmers et al. (2022) *NeurIPS* (`LLM.int8()`); Bondarenko et al. (2021) *EMNLP* (Transformer Quantization Outliers).
4. **Active & Continual Learning**: Settles (2009); Scheffer et al. (2001); Blum & Mitchell (1998); Muslea et al. (2000) (Co-Testing); Sener & Savarese (2018) *ICLR*; Rolnick et al. (2019) *NeurIPS* (Experience Replay); Mundt et al. (2023) *Neural Networks*; Charikar (2002) *STOC* (SimHash).

</details>
