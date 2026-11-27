# multitask-jd-understanding

**English** | [繁體中文](./README.zh-TW.md)

Training, statistical calibration, Zero-Gemini Active Continuous Learning (ACL), ablation benchmark suite, and Per-Channel Mixed INT8 ONNX export pipeline for the **XData Unified Bilingual Multi-Task Job Description Understanding Model** (`v1`–`v9.9`).

> **Repository Role & PR Policy**: This personal repository ([`tyllersun/multitask-jd-understanding`](https://github.com/tyllersun/multitask-jd-understanding)) is mirrored from `Xchange-Taiwan/xdata-model-training` and serves as the primary development, research documentation, and Pull Request workspace for ongoing iterations of this unified JD understanding model.
>
> **Artifact Tracking Policy**: Large model weights (`*.pt`, `*.onnx`, `*.safetensors`, `onnx_bundle_*/`), tokenizers (`checkpoints/tokenizer/`), `.npz` calibration bundles (`acl_calibration.npz`), and raw/labeled datasets (`data/`, `shadow/`, `*.jsonl`) are strictly excluded via [`.gitignore`](.gitignore). Git tracks only training/export/calibration code, unit tests, documentation, paper figures, ONNX I/O contracts, and lightweight JSON evaluation reports.

---

## Key SOTA Highlights (`V9.7 Exp 11C` & `V9.8 Exp 12` INT8 ONNX / `V9` Backbone)

| Benchmark / Capability | Scope & Model | Verified Key Result |
|---|---|---|
| **Primary Job Role (`L2` / `CLEAR`)** | `Tier1_Test (1,633)` / `Golden (300)` (`Exp 12`, `95K`) | **`0.8747`** (`MF1 0.8027`, `L1 0.9218`) / **`0.8454`** (`CLEAR 0.9402`, `HYB 0.6796`) |
| **Exp 11C Production INT8 Bundle** | `Tier1_Test (1,633)` / `Golden (300)` (`Exp 11C`, `75K`) | **`0.8728`** (`6` wins vs `0` for `title_rule` on 7 conflicts) / **`0.8247`** (`CLEAR 0.9348`) |
| **Split Conformal Singleton (`local_accept`)** | `Tier1_Test (1,633)`, $`\alpha = 0.08`$ (`Exp 11C` / `Exp 12`) | **`76.6%`–`77.46%`** coverage at **`94.52%`–`94.96%`** accuracy |
| **Hierarchical L1 Hedging (`local_accept_l1_only`)** | `Tier1_Test`, $`2 \le \lvert \mathcal{C}_\alpha \rvert \le 3`$, same L1 | **`98.0%`–`98.58%`** L1 accuracy (`152` / `143` hedged rows) |
| **Hybrid OSR (OOT Detection)** | `dev` / `Tier1_Test` / `Golden (300)` (`Exp 11C`) | AUROC **`0.9987`** / **`0.9591`** (`Rec@95%Ret 85.7%`) / **`0.9145`** (`Rec@95%Ret 66.7%`, 3x vs native) |
| **7D KG Skill-PMI OSR Calibration** | `Wave 4 (9,940)` 5-fold GroupKFold (PR #10) | In-Tax FPR at `@98%` OOT recall **`27.37% -> 23.04%`** (`-4.33 pp`) |
| **Verbatim Skill Span Extraction** | `Golden (300)` body skills (`Exp 12` / `Exp 11C` INT8) | **`64.47%`** (`68.97%` Relaxed) / **`63.89%`** INT8 vs `19.53%` lexicon; **`0%`** hallucination |
| **Tier-1 Attributes (`Industry` / `Sen` / `Mgr` / `AI`)** | `Tier1_Test (1,633)` (`Exp 10B` / `Exp 12`) | Ind **`0.6969 / 0.6724 MF1`**, Sen **`0.7297`**, Mgr **`0.7205`** (`Exp 11C`), AI Cal **`0.8021`** (`Exp 12`) |
| **QualityFlag Anomaly Detection** | `20` real unseen + `1,633` clean (`Exp 10A` / `Exp 11C`) | Real AUROC **`0.9617`** (`R@FPR1% 75.0%`) / **`0.9528`** (`R@FPR2% 75.0%`); Synth **`0.9684`** |
| **Per-Channel Mixed INT8 Quantization** | `V9` / `Exp 11C` (`602.7 MB`) / `Exp 12` (`602.46 MB`) | **`-78.0%`** max L2 logit drift (`3.973 -> 0.873`); `Exp 12` `1.245x` CPU speedup (`0.855` vs `0.850` FP32) |
| **Parameter & Inference Efficiency** | `V9 (121.4M)` vs dual `XLM-R-base (556M)` | Beats `556M` dual models on Role MF1 (`0.8974` vs `0.8744`) & Skill F1 at **`-39.6%`** T4 latency |

---

## Table of Contents

- [1. Problem-to-Method Master Matrix](#1-problem-to-method-master-matrix)
- [2. End-to-End Architecture, Tensor Shapes & Mathematical Theory](#2-end-to-end-architecture-tensor-shapes--mathematical-theory)
- [3. Zero-Gemini ACL Calibration, Hybrid OSR & Active Learning Flywheel](#3-zero-gemini-acl-calibration-hybrid-osr--active-learning-flywheel)
- [4. Empirical Benchmarks & Ablation Studies (Studies 0–8 & V9.7–V9.8)](#4-empirical-benchmarks--ablation-studies-studies-08--v97v98)
- [5. Data Curation Evolution (Wave 0–4 / 107.8K), Zero-Leakage & V4 Taxonomy](#5-data-curation-evolution-wave-04--1078k-zero-leakage--v4-taxonomy)
- [6. Repository Layout, ONNX I/O Contract, CLI Commands, CI & References](#6-repository-layout-onnx-io-contract-cli-commands-ci--references)

---

## 1. Problem-to-Method Master Matrix

In large-scale Traditional Chinese and cross-lingual recruitment pipelines, replacing expensive frontier LLM API calls (`` `$428–$960` `` per 820k-JD scan at `350–900 ms`) with a single lightweight local encoder creates severe multi-task, long-context, quantization, calibration, and open-world challenges. Every architectural component in this repository directly resolves a concrete failure mode identified through controlled diagnostics:

| # | Concrete Failure Mode / Bottleneck | Method Introduced | Core Mechanism & Theory | Quantified Impact |
|---:|---|---|---|---|
| **1** | **512-token truncation cliff** drops skills in ultra-long JDs (`4.07%` ASCII misses in V8.1) | **`SP-DyChunk`** ([`raw_chunker_v9.py`](raw_chunker_v9.py)) | Salience-scored segment packing (`K_train <= 6`, `K_infer <= 8`, `L <= 384`, `96`-char overlap, exact char offsets) | Truncation misses **`-98.9%`** (`62 -> 0` ASCII); T4 latency **`-39.6%`** (`13.14 -> 7.94 ms/doc`) |
| **2** | **Permutation-symmetric chunk fusion** blends boilerplate/benefits into job duties (`Arm 3` regression) | **`1D ChunkRoPE` + Zero-Init Gate** ([`model_v9.py`](model_v9.py)) | 2-layer Pre-LN Cross-Chunk Transformer with parameter-free `1D SinusoidalRoPE` along window axis + `tanh(g_ctx)` | Role Macro-F1 **`+0.56 pp`** (`87.74% -> 88.30%`), Ultra-Long Skill R **`58.57%`** (`+3.25 pp`) |
| **3** | **Benefits/boilerplate & negated clauses** pollute role pooling and skill span scores | **`LatentZoneSalienceHead` + `ZoneGatedRoleHeadV9`** | 5-zone token salience (`NOISE, NEGATED, REQ, DUTIES, SOFT`), `1 - p_NOISE` log-gating, and clamped `invalid_zone_pen` | OOT recall restored **`51.22% -> 60.98%`** in Fair 5-Arm; negated leak **`1/11`–`2/11`** |
| **4** | **81-class long-tail imbalance, sibling confusion & dead OOT prototypes** | **Spherical Prototypes + `OnlineSphericalEMeansOOT`** | Logit Adjustment + Sibling/Top-3 Hard Margins + cosine-annealed spherical EMA + orthogonal dead-prototype splitting (`dead_frac=0.18`) | Prevents prototype collapse; drives New-18 L2 to **`94.96%`** (V9) |
| **5** | **BIO collapse on CJK skills** (`0.0005` R), `O(L^2)` memory, and **`36.2%` silver false-negative poisoning** | **Two-Stage Banded PU GlobalPointer** ([`model_v7.py`](model_v7.py)) | Linear-memory $`O(K \cdot L \cdot W)`$ (`W=12/14`) RoPE bilinear proposal + ZLPR/Circle Loss with PU lexicon ignore mask + hard-neg margin `0.45` | Golden Skill F1 **`31.46% -> 64.47%`** (`Exp 12`), **`0.00%`** verbatim hallucination |
| **6** | **Silver-label gradient interference** vs **clean 8-task plasticity lock-in** | **Regime-Aware Optimization: `PCGrad` vs High-Plasticity Warm-Start** | Encoder-only symmetric `PCGrad` on noisy silver V8.1; disabled on clean 9-head V9.5+ in favor of Head Warmup + `enc_lr=2.2e-5` + EMA `0.996` | V8.1 `-PCGrad` loses `-8.04 pp` CJK R; V9.5 `Exp 8` hits Golden Skill **`0.6090`** |
| **7** | **Flat heads fail Tier-1 (`Exp 1`)**, reverse feedback hurts Role (`Exp 3`), and **`384d` capacity ceiling** | **Read-Only `m4_attn_routed` / `m5_base_native` (`768d`) + Dual-Field Meta** ([`model_v95_tier1.py`](model_v95_tier1.py)) | Task-specific `_MultiQueryAttnPool`, CORAL Seniority, Focal+Ordinal AI, Secondary+Hybrid Gate, `e5-base 768d`, Meta Dropout (`0.40/0.45/0.20`) | `Exp 10B`: Ind MF1 **`0.6724` (`+13.68 pp`)**, Sen **`0.7297`**, Mgr **`0.7164`**, Text-Only Ind **`+3.20 pp`** |
| **8** | **Crawler title-body mismatches (`77.1%`)**, malformed JDs (`22.9%`), and **`Pack v1/v2` annotation drift** | **`QualityFlagHead` + Surgical Loss Masks** ([`model_v95_tier1.py`](model_v95_tier1.py)) | Explicit `zone_logits.detach()` gradient firewall + 6-sample dynamic token corruption + `sen/mgr/skill_pos` per-head masks | Real QF AUROC **`0.9617`** (`Exp 10A`) / **`0.9528`** (`Exp 11C`); Synth AUROC **`0.9684`** |
| **9** | **FP32 L-BFGS-B underflow** freezes hierarchical temperature optimization (`ECE=0.0401`) | **Float64 Hierarchical Calibration** ([`role_calibration.py`](role_calibration.py)) | Float64 L-BFGS-B fitting `(T1, T2, alpha)` on `dev` without underflowing softmax gradients | ECE cut **`-45.9%`** (`0.0401 -> 0.0217`) with zero retraining |
| **10** | **`39.4%` zero-shot CJK skills** & `31.0%` conservative sub-threshold band `[-1.50, -0.45)` | **Script-Aware Dual Threshold Decoding** | Separate `dev`-calibrated logits thresholds `(thr_ascii, thr_cjk)` compensating CJK score under-calibration | Golden CJK Strict F1 **`+3.75 pp`** (`+4.98 pp` CJK R, `+10.80 pp` MEP F1) without retraining |
| **11** | **Per-channel outliers in 12-layer `FFN output.dense`** break naive INT8 (`3.973` drift, `-9.37 pp` CJK R) | **Per-Channel Mixed INT8 + `QuantizedWordEmbedding`** ([`export_onnx_v97.py`](export_onnx_v97.py)) | `per_channel=True` + x86 `reduce_range=True`, keeping `FFN output.dense` & heads in FP32, and per-row INT8+FP16 embeddings | Max L2 drift **`-78.0%`** (`3.973 -> 0.873`); Role MF1 **`88.87%`** (> FP32); `Exp 12` **`1.245x`** speedup |
| **12** | **Zero-Gemini deployment needs bounded-error local routing** | **Split Conformal Prediction (LAC) + Same-L1 Hedging** ([`build_v97_acl_calibration.py`](build_v97_acl_calibration.py)) | Finite-sample quantile $`\hat{q}_{1-\alpha}`$ on joint calibrated L1/L2 probabilities; Singleton accept vs same-L1 set hedge | **`76.6%`–`77.46%`** Singleton coverage at **`94.52%`–`94.96%`** acc; **`98.0%`–`98.58%`** Same-L1 acc |
| **13** | **Overconfident `p_oot`**, collapsed OOT prototypes, and in-sample Mahalanobis leakage | **OOF Hybrid OSR (4D / 7D KG Skill-PMI)** ([`build_v97_acl_calibration.py`](build_v97_acl_calibration.py)) | `0.75` collapsed-prototype filter + 5-fold stratified OOF Ledoit-Wolf Mahalanobis + Energy + Spherical Margin + `p_oot` (+ optional 7D Skill-PMI) via `coef >= 0` logistic fusion | Golden OOT `Rec@95%Ret` **3x** (`22.2% -> 66.7%`); 7D Skill-PMI cuts `@98%` FPR **`-4.33 pp`** |
| **14** | **Cross-source company/group leaks (`13.26%`/`17.16%`)**, silver poisoning & forgetting | **KG-Guarded Active Learning Flywheel** ([`active_learning/flywheel_sampler.py`](active_learning/flywheel_sampler.py)) | 5-signal AL score + 64-bit SimHash + `KgCompanyResolver` entity/group holdout guard + Silver-Poison Guard + 70/30 Replay + 8-Gate Promotion | `15%` AL budget hits `99%` full-pool F1; `50%` beats `100%` noisy pool (`0.9116` vs `0.9097`) |

---

## 2. End-to-End Architecture, Tensor Shapes & Mathematical Theory

### 2.1 Nine-Head Joint Output Space & Visual Architecture

Given an input job posting $`x = (t, b, c_{\text{name}}, r_{\text{ind}})`$ consisting of title $`t`$, raw multi-paragraph body $`b`$ (typically `500–5,000` characters mixing English technical terms and Traditional Chinese), optional company name $`c_{\text{name}}`$, and optional platform raw industry string $`r_{\text{ind}}`$, `XDataUnifiedModelV95` ([`model_v95_tier1.py`](model_v95_tier1.py)) encodes the document once and emits **9 structured prediction heads**:

| # | Head / Task | Output Space $`\mathcal{Y}_m`$ | Core Modeling Strategy | Module |
|---:|---|---|---|---|
| **0** | **Latent Token Zone Salience** | `5` zones (`NOISE`, `NEGATED`, `REQ`, `DUTIES`, `SOFT`) | Token MLP (`D -> 128 -> 5`) driving downstream pooling & span penalties | `LatentZoneSalienceHead` |
| **1** | **Primary Job Role (L1 / L2 / OOT)** | `job-role-v4`: `16` L1 + `81` L2 + `24` OOT prototypes (`unknown`) | Zone-gated pooling + Spherical Cosine Prototypes + Spherical `e-means` | `ZoneGatedRoleHeadV9` |
| **2** | **Verbatim Skill Span Extraction** | Exact char spans $`[c_s, c_e)`$ x `17` categories x `4` assertions | Two-stage decoupled: 1D RoPE Banded GlobalPointer ($`W=12/14`$) + Stage-2 MLP | `BandedSpanHeadV7` |
| **3** | **Industry Vertical** | `18` standardized cross-platform industries | Multi-query attention + Text/Noise views + Dual-Field Masked Meta | `industry_head` (`ind_attn_pool`) |
| **4** | **Seniority Level** | `7` classes: `unspecified` gate + `6` ordinal ranks | Hierarchical: `has_gate` + `6`-class CE + CORAL cumulative ordinal logits | `seniority_has_gate` / `cls` / `coral` |
| **5** | **People Manager** | `3` classes (`false`, `true`, `unspecified`) | Multi-query clean attention + concatenated Title / Duties / Doc pooling | `manager_head` (`mgr_attn_pool`) |
| **6** | **AI Adoption Level** | `4` ordinal classes (`none`, `ai_user`, `ai_builder`, `ai_integrator`) | Strict $`-\infty`$ mask on `NOISE`/`NEGATED` + Focal Loss + Soft Ordinal L1 | `ai_head` (`ai_attn_pool`) |
| **7** | **Secondary Role & Hybrid Gate** | `81` L2 secondary roles + scalar Hybrid Gate $`\sigma(\text{logit})`$ | Residual projection $`\mathbf{z}_{\text{sec}}`$ vs `w_l2` + entropy/margin/divergence gate | `sec_proj` / `hybrid_gate` |
| **8** | **Data Quality Flag (`V9.6+`)** | `3` classes (`clean`, `title_body_mismatch`, `non_jd_or_malformed`) | Title/body contrast + `.detach()` zone ratios + dynamic token corruption | `quality_flag_head` |

![XData V9.5/V9.6 End-to-End System Architecture](docs/figures/fig1_v96_architecture.svg)

* **Figure 1 ([`fig1_v96_architecture.svg`](docs/figures/fig1_v96_architecture.svg))**: End-to-end `XDataUnifiedModelV95` architecture (`m4_attn_routed` `384d` and `m5_base_native` `768d`), showing `SP-DyChunk` dynamic windows, `RotaryCrossChunkFusionV9` (`1D ChunkRoPE`), `LatentZoneSalienceHead`, `ZoneGatedRoleHeadV9`, `BandedSpanHeadV7`, read-only Tier-1 multi-query attention branches, Dual-Field Meta fusion, and gradient-isolated `QualityFlagHead`. (Legacy V8 architecture diagram: [`docs/v8-architecture.svg`](docs/v8-architecture.svg).)

### 2.2 Complete Tensor Dimension Trace (`e5-small 384d` vs `e5-base 768d`)

| Pipeline Stage | Module / Tensor | `e5-small` (`D=384`) | `e5-base` (`D=768`) | Structural Notes |
|---|---|---|---|---|
| **0. Input** | `SP-DyChunk` Windows | `(B, K, L)` (`L<=384`) | `(B, K, L)` (`L<=384`) | Includes `input_ids`, `attn_mask`, `is_title`, `chunk_mask`, `has_title`, `raw_offsets` |
| **1. Backbone** | `E5 Encoder (12L)` | `(B, K, L, 384)` | `(B, K, L, 768)` | Frozen 250k XLM-R embeddings; `21.6M` vs `85.6M` core params; non-reentrant grad ckpt |
| **2. Cross-Chunk** | `RotaryCrossChunkFusionV9` | `(B, K, L, 384)` | `(B, K, L, 768)` | 2-layer Pre-LN Transformer, `6` vs `12` heads ($`d_h=64`$), `1D ChunkRoPE`, `tanh(ctx_gate)` |
| **3. Zone Head** | `LatentZoneSalienceHead` | `(B, K, L, 5)` | `(B, K, L, 5)` | Token MLP `D -> 128 -> 5`; produces `zone_probs` and span penalty |
| **4. Role Head** | `ZoneGatedRoleHeadV9` | `z_doc: (B, 384)` -> `81/16/24` | `z_doc: (B, 768)` -> `81/16/24` | `[v_t, v_b0, v_b1, v_chunk_gated, has_title]` (`4D+1 -> D`) projected onto $`\mathbb{S}^{D-1}`$ |
| **5a. Span Stage-1** | `BandedSpanHeadV7` | `(B, K, L, W)` + BIO `(B, K, L, 3)` | `(B, K, L, W)` + BIO `(B, K, L, 3)` | `gp_dim=64`, `W=12` (V9.5+ `12`, V8/contract `max_span_width=14`), 1D RoPE + Zone Penalty |
| **5b. Span Stage-2** | `span_cls` / `span_assert` | `(N_cand, 1984)` -> `17 / 4` | `(N_cand, 3904)` -> `17 / 4` | `5D + 32(w_emb) + 32(zone10->32)`: `1984d` @ `384d`, `3904d` @ `768d` |
| **6a. Industry** | `industry_head` | `(B, 1536)` / Meta `(B, 2306)` -> `18` | `(B, 3072)` / Meta `(B, 4610)` -> `18` | `4D` text-only; `6D+2` with Dual-Field Masked Meta (`320 -> 384` hidden) |
| **6b. Seniority** | `seniority_trunk` (`CORAL`) | `(B, 1536) -> 256 -> (1, 6, 5)` | `(B, 3072) -> 256 -> (1, 6, 5)` | `has_gate(1)` + `cls_head(6)` + `coral_w(1)+bias(5)` + 5x Multi-Sample Dropout |
| **6c. Manager & AI** | `mgr` & `ai` Heads | `(B, 1536) -> 256 -> 3 / 4` | `(B, 3072) -> 256 -> 3 / 4` | `ai_attn_pool` applies $`-\infty`$ mask on `NOISE` and `NEGATED` tokens |
| **6d. SecRole & Hyb** | `sec_proj` + `hybrid_gate` | `(B, 1152->384)` + `(B, 772->1)` | `(B, 2304->768)` + `(B, 1540->1)` | `sec: 3D->D->D` dot `w_l2`; `hyb: 2D+4 -> 192 -> 1` |
| **7. Quality Flag** | `QualityFlagHead` | `(B, 1542) -> 256 -> 3` | `(B, 3078) -> 256 -> 3` | `4D + 6 -> 256 -> 3`; `zone_logits.float().detach()` enforces zero gradient leak |

![Four Technical Mechanisms Deep Dive](docs/figures/fig2_mechanisms_deep_dive.svg)

* **Figure 2 ([`fig2_mechanisms_deep_dive.svg`](docs/figures/fig2_mechanisms_deep_dive.svg))**: Deep dive into the four core algorithmic mechanisms: **(A)** `SP-DyChunk` salience pruning & `1D ChunkRoPE`, **(B)** $`O(K \cdot L \cdot W)`$ `BandedSpanHeadV7` & PU masking, **(C)** Spherical Role Prototypes & `OnlineSphericalEMeansOOT` orthogonal splitting, **(D)** Dual-Field Masked Meta & dynamic token corruption.

### 2.3 Mathematical Formulations of Core Modules

#### A. `SP-DyChunk` & `1D ChunkRoPE` Cross-Chunk Fusion ([`raw_chunker_v9.py`](raw_chunker_v9.py), [`model_v9.py`](model_v9.py))
Body paragraphs are merged up to `max_seg_chars = 550` with `WINDOW_OVERLAP_CHARS_V9 = 96` and each window prepends `query: [title] <title>` while tracking exact `(raw_char_start, raw_char_end)` character offsets (`L <= 384`). Window `0` is always retained; overflow segments beyond the window budget (`MAX_WINDOWS_V9_TRAIN = 6`, `MAX_WINDOWS_V9_INFER = 8`) are prioritized by a salience heuristic (base `1.0`, `+2.0` duty/requirement headers, `-1.5` company intro/benefits/EEO boilerplate, `+0.6` when `>= 3` ASCII tech terms, `+0.5` certification/action verbs, floored at `0.05`).

For window $`k \in \{0, \dots, K-1\}`$, the chunk summary $`\mathbf{x}_k = 0.5\,\mathbf{h}_{k, 0} + 0.5\,\mathbf{v}_{\text{mean}, k}`$ is processed by a 2-layer Pre-LN Transformer with `1D SinusoidalRoPE` applied to queries and keys along the chunk index axis $`k`$ (fixed head dim $`d_h = 64`$), and fused back via a **zero-initialized** channel gate $`\mathbf{g}_{\text{ctx}}`$ (guaranteeing an exact identity mapping at step 0 for warm-starts):

```math
H = H_{\text{local}} + \tanh(\mathbf{g}_{\text{ctx}}) \odot \operatorname{LayerNorm}\!\big(\mathbf{X}^{(2)}\big)[:, :, \text{None}, :]
```

#### B. Spherical Role Prototypes & `OnlineSphericalEMeansOOT` ([`model_v9.py`](model_v9.py), [`train_v6.py`](train_v6.py))
Document representation $`\mathbf{z}_{\text{doc}} \in \mathbb{S}^{D-1}`$ is formed from `[v_title, v_body0, v_body1, v_chunk_gated, has_title]` (`4D + 1 -> D`, L2-normalized), where `v_chunk_gated` down-weights boilerplate windows via $`1 - \bar{p}_{\text{NOISE}, k}`$. Cosine similarities against `81` L2, `16` L1, and `24` OOT prototypes are scaled by learnable log-temperatures (initialized at $`\log 20`$ / $`\log 16`$).

To prevent OOT prototype collapse across `M = 24` centroids, `OnlineSphericalEMeansOOT` assigns each OOT training sample to its nearest spherical prototype and updates it via cosine-annealed EMA ($`\alpha_{\max}=0.12, \alpha_{\min}=0.015`$). Every `revive_every = 50` steps, any prototype whose assignment count falls below $`0.18 \cdot \bar{N}`$ (`dead_frac = 0.18`) is revived by orthogonally splitting the largest donor prototype $`\mathbf{c}_{\text{donor}}`$ along a random unit tangent vector $`\mathbf{n}_\perp`$:

```math
\alpha_t = \alpha_{\min} + \frac{1}{2}(\alpha_{\max} - \alpha_{\min})\!\left(1 + \cos\!\left(\frac{\pi t}{T}\right)\right), \qquad \mathbf{c}_j \leftarrow \operatorname{normalize}\!\big(\mathbf{c}_j + \alpha_t (\bar{\mathbf{z}}_j - \mathbf{c}_j)\big)
```

```math
\mathbf{c}_{\pm} = \operatorname{normalize}\!\big(\mathbf{c}_{\text{donor}} \pm 0.04\,\mathbf{n}_\perp\big)
```

Primary role supervision combines Logit-Adjusted Hierarchical Cross-Entropy (`L1` weight `0.50`) + Sibling Margin (`0.35`, $`m=0.18`$) + Top-3 Hard-Confusion Margin (`0.50`, $`m=0.20`$) + Bidirectional OOT Margin (`0.55`, $`m=0.16`$) + Prototype Orthogonality Regularization (`0.08`).

#### C. Asymmetric PU Banded GlobalPointer ([`model_v7.py`](model_v7.py))
Stage 1 restricts candidate spans to a band $`w \in \{0, \dots, W-1\}`$ (`W=12` in `V9.5+`, reducing complexity from $`O(K \cdot L^2)`$ to $`O(K \cdot L \cdot W)`$) using 1D RoPE bilinear scoring (`gp_dim=64`) minus a learnable, clamped (`[0.0, 5.0]`, init `1.5`) zone penalty on the `NOISE`/`NEGATED` log-odds difference. To eliminate the `36.2%` silver false-negative poisoning without suppressing recall, unlabeled lexicon-matched spans $`\mathcal{U}`$ are masked out of the negative set (`pu_ign`), while explicit negated/hard-negative spans $`\mathcal{H}_{\text{neg}}`$ receive an extra margin $`\delta_{\text{neg}} = 0.45`$:

```math
\mathcal{L}_{\text{PU}} = \log\!\left(1 + \sum_{(s,d) \in \mathcal{P}} \exp(m_+ - s_{s,d})\right) + \log\!\left(1 + \sum_{(s,d) \in \mathcal{N} \setminus \mathcal{U}} \exp\!\big(s_{s,d} + \delta_{\text{neg}}\,\mathbb{I}[(s,d) \in \mathcal{H}_{\text{neg}}]\big)\right)
```

Stage 2 classifies surviving proposals using `[h_s, h_e, h_mean, h_left6, h_right6, width_emb(32), zone_proj(10->32)]` (`5D + 64`) into `17` skill categories and `4` assertions (`required`, `preferred`, `mentioned`, `negated`).

#### D. Tier-1 Multi-Task Composite Loss, CORAL Seniority, Dual-Field Meta & `QualityFlagHead` ([`model_v95_tier1.py`](model_v95_tier1.py))
Tier-1 branches follow a strict **read-only attention** rule (established after `Exp 3` proved reverse feedback degrades Primary Role) using independent `_MultiQueryAttnPool(D, n_queries=2, hidden=128)` modules:

```math
\mathcal{L}_{\text{T1}} = 0.90\,\mathcal{L}_{\text{ind}} + 0.85\,\mathcal{L}_{\text{sen}} + 0.70\,\mathcal{L}_{\text{mgr}} + 1.05\,\mathcal{L}_{\text{ai}} + 0.65\,\mathcal{L}_{\text{hyb}} + 0.75\,\mathcal{L}_{\text{sec}}
```

- **Seniority (`CORAL` + `has_gate` + 5x MS-Dropout)**: Combines a binary `has_gate` (`unspecified` vs specified) with 6-class CE and shared-weight CORAL cumulative logits (`coral_bias` initialized linearly from `1.2` to `-1.2` across 5 thresholds) and 5-fold Multi-Sample Dropout (`0.10..0.30`).
- **AI Adoption (`Focal` + `Soft Ordinal L1`)**: Uses inverse class weights `[1.0, 1.4, 2.0, 2.5]` with Focal $`\gamma = 1.5`$ plus expected-rank `SmoothL1` (`0.15`), while `ai_attn_pool` applies a hard $`-\infty`$ mask to `NOISE`/`NEGATED` tokens.
- **Dual-Field Meta Dropout**: `company_name` and `industry_raw` are encoded by the shared backbone (`encode_short_text`, guarding empty inputs via `(attn > 0).sum(1) > 2`) and randomly masked during training with `co_drop_p=0.40`, `ind_raw_drop_p=0.45`, and `both_meta_drop_p=0.20`, forcing text fallback competence while leveraging real company/industry signals when present.
- **Gradient-Isolated `QualityFlagHead` (`V9.6+`)**: Takes `[v_t, v_b, v_t*v_b, |v_t-v_b|, cos(v_t, v_b), has_title, log(1+|B|)/6, log(1+|T|)/4, f_duty+req, f_noise+neg]` (`4D + 6 -> 256 -> 3`) with **`zone_logits.float().detach()`** to isolate gradients from the 8 primary/Tier-1 heads, trained via a 6-sample dynamic corruption batch (`2` clean incl. Hybrid hard negatives + `2` cross-JD `title_body_mismatch` + `1` synthetic malformed/redirect/event + `1` real `flagged_train`, class weights `[1.0, 1.4, 1.8]`, label smoothing `0.03`).

#### E. Optimization Regime Theory: Symmetric `PCGrad` vs Clean-Data High-Plasticity ([`train_v8.py`](train_v8.py))
In noisy silver-label dual-task training (`V8.1`), conflicting encoder gradients between role classification ($`\mathbf{g}_r`$) and noisy skill extraction ($`\mathbf{g}_s`$) are resolved via unscaled FP32 symmetric projection:

```math
\mathbf{g}_{\text{comb}} = \begin{cases} \left(\mathbf{g}_s - \dfrac{\mathbf{g}_s^\top \mathbf{g}_r}{\lVert \mathbf{g}_r \rVert_2^2}\,\mathbf{g}_r\right) + \left(\mathbf{g}_r - \dfrac{\mathbf{g}_s^\top \mathbf{g}_r}{\lVert \mathbf{g}_s \rVert_2^2}\,\mathbf{g}_s\right), & \text{if } \mathbf{g}_s^\top \mathbf{g}_r < 0 \\ \mathbf{g}_s + \mathbf{g}_r, & \text{otherwise} \end{cases}
```

Empirically, removing `PCGrad` on silver V8.1 drops Skill F1 by `-3.05 pp` and CJK Recall by `-8.04 pp`. Conversely, once training transitions to **clean human-curated 9-head data (`V9.5+`)**, `PCGrad` and low encoder LR over-constrain representation plasticity; disabling `PCGrad` in favor of **Stage-1 Head Warmup (`350–500` steps) + High-Plasticity Warm-Start (`enc_lr=2.2e-5`, `t1_lr=2.2e-4`) + `EMA (decay=0.996)`** (or full `768d` scratch training) unlocks both Tier-1 accuracy and `0.6447` Golden Skill F1.

#### F. Float64 Calibration & Outlier-Aware Per-Channel Mixed INT8 Quantization ([`role_calibration.py`](role_calibration.py), [`export_onnx_v97.py`](export_onnx_v97.py))
1. **Float64 Temperature Scaling**: Fitting `(T1, T2, alpha)` in FP32 suffers L-BFGS-B line-search underflow; switching to Float64 cuts ECE by **`-45.9%`** (`0.0401 -> 0.0217`).
2. **Per-Channel Mixed INT8**: Transformer `FFN output.dense` layers across all 12 encoder blocks exhibit massive per-channel activation outliers, causing naive per-tensor dynamic INT8 (even with FP32 task heads) to suffer `3.973`–`3.992` max L2 logit drift and `-9.37 pp` CJK Recall collapse. Keeping **`FFN output.dense` and all task heads in FP32** while applying **`per_channel=True` (`reduce_range=True` for x86 AVX2)** to the remaining `MatMul`/`Gemm` ops plus `QuantizedWordEmbedding` (per-row `int8` + `float16` scale, shrinking the 250k vocabulary from `~384 MB` to `~97 MB`) slashes max logit drift by **`-78.0%`** (`3.973 -> 0.873`) and preserves `99.3%`–`100%+` of FP32 task accuracy.

---

## 3. Zero-Gemini ACL Calibration, Hybrid OSR & Active Learning Flywheel

In production environments without external Gemini API quota, `V9.7+` freezes model weights and runs [`build_v97_acl_calibration.py`](build_v97_acl_calibration.py) strictly on the held-out `dev (1,098)` split (`0` company overlap with `train`, `tier1_test`, or `Golden 300`), exporting `acl_calibration.npz` and `model_manifest.json` alongside the Mixed INT8 ONNX bundle:

```mermaid
flowchart LR
  CKPT["Exp 11C / Exp 12 Checkpoint<br/>(e5-base 768d / m5_base_native)"] --> EXP["export_onnx_v97.py<br/>(Per-Channel Mixed INT8, x86 reduce_range=True)"]
  DEV["Held-out dev split (1,098)<br/>(zero company leak)"] --> CAL["build_v97_acl_calibration.py<br/>(Conformal + OOF Ledoit-Wolf OSR + P(L1|Ind))"]
  EXP --> BUNDLE["ONNX Bundle<br/>(xdata_unified_v97_int8.onnx + acl_calibration.npz)"]
  CAL --> BUNDLE
  BUNDLE --> SERVE["Serving Runtime<br/>(Local Accept / Same-L1 / Hybrid OSR / Partial Commit)"]
  SERVE --> AL["ALSidecarLedger<br/>(Margin + Multi-View + OSR Priority + SimHash)"]
  AL --> HUMAN["Human Audit / Sheet Clusters"]
  HUMAN --> FLY["flywheel_sampler.py<br/>(KG Guard + Silver-Poison Guard + Replay + 8-Gate)"]
  FLY --> CKPT
```

### 3.1 Split Conformal Prediction (LAC) & Hierarchical Same-L1 Hedging

Using Float64 temperature scaling (`T1, T2, alpha`), L2 and L1 logits are fused into a calibrated joint distribution:

```math
p_{\text{joint}}(c \mid x) = \operatorname{softmax}\!\Big(\log p_{\text{L2}}(x) + \alpha_{\text{cal}} \log p_{\text{L1}}(\pi(c) \mid x)\Big)_c
```

where $`\pi(c)`$ maps each L2 role $`c \in \mathcal{Y}_{\text{L2}}`$ to its parent L1 family. Following the **Least Ambiguous Classifier (LAC)**, the nonconformity score is $`s_i = 1 - p_{\text{joint}}(y_i \mid x_i)`$. On the held-out in-taxonomy `dev` set ($`n_{\text{cal}} = 1{,}086`$), the finite-sample quantile for miscoverage target $`\alpha \in \{0.05, 0.08, 0.10, 0.12\}`$ is:

```math
\hat{q}_{1-\alpha} = \operatorname{Quantile}\!\left(\{s_i\}_{i=1}^{n_{\text{cal}}},\; \min\!\left(1,\; \frac{\lceil (n_{\text{cal}}+1)(1-\alpha) \rceil}{n_{\text{cal}}}\right)\right)
```

Under exchangeability, the prediction set

```math
\mathcal{C}_\alpha(x) = \big\{c \in \mathcal{Y}_{\text{L2}} : 1 - p_{\text{joint}}(c \mid x) \le \hat{q}_{1-\alpha}\big\}
```

guarantees $`\mathbb{P}(Y_{\text{new}} \in \mathcal{C}_\alpha(X_{\text{new}})) \ge 1 - \alpha`$. Deterministic runtime routing acts as follows:
- **Singleton (`local_accept`)**: When $`\lvert \mathcal{C}_\alpha(x) \rvert = 1`$, commit the L2 role locally (optionally overriding conflicting `title_rule` heuristics via `NeuralSingletonFirst`).
- **Hierarchical Hedging (`local_accept_l1_only`)**: When $`2 \le \lvert \mathcal{C}_\alpha(x) \rvert \le 3`$ and every candidate shares the same L1 parent, emit the high-precision L1 family rather than guessing among ambiguous sibling L2 roles.
- **Cross-L1 / High Ambiguity**: Log non-blocking to the Active Learning sidecar queue for targeted human review.

### 3.2 Out-of-Fold Hybrid Open-Set Recognition (4D Base & Optional 7D KG Skill-PMI)

Because native neural softmax $`p_{\text{oot}}`$ is overconfident on unseen cross-domain JDs, V9.7+ calibrates a non-negative meta-detector on unit hypersphere embeddings $`\mathbf{z} = \mathbf{z}_{\text{doc}} / \lVert \mathbf{z}_{\text{doc}} \rVert_2`$:

1. **Collapsed OOT Prototype Guard & Sanitization**: Any OOT prototype $`\mathbf{w}_{\text{oot}, m}`$ whose maximum cosine similarity to any known L2 prototype meets or exceeds `_COLLAPSED_OOT_L2_COS_MAX = 0.75` (aligned across training, calibration, inference, and [`config/onnx_io_contract.json`](config/onnx_io_contract.json)) is excluded ($`\mathcal{M}_{\text{valid}}`$), and OOT logits are recomputed from $`\mathcal{M}_{\text{valid}}`$ using exact per-row spherical scale.
2. **Stratified Out-of-Fold Ledoit-Wolf Mahalanobis Distance**: For every L2 class with $`\ge 3`$ `dev` samples, shrunk centroids are constructed as $`\boldsymbol{\mu}_c = \operatorname{normalize}(0.5\,\mathbf{w}_{\text{l2}, c} + 0.5\,\bar{\mathbf{z}}_c)`$ alongside the analytical Ledoit-Wolf shrinkage precision matrix $`\hat{\boldsymbol{\Sigma}}_{\text{LW}}^{-1}`$:

```math
d_{\text{Maha}}(\mathbf{z}) = \min_{c} \sqrt{(\mathbf{z} - \boldsymbol{\mu}_c)^\top \hat{\boldsymbol{\Sigma}}_{\text{LW}}^{-1} (\mathbf{z} - \boldsymbol{\mu}_c)}
```

   During `dev` calibration, `maha_oof` is computed strictly via **stratified out-of-fold cross-validation** (`oof_cv`, up to `5` folds) to eliminate in-sample centroid and covariance leakage, while full-`dev` centroids and $`\hat{\boldsymbol{\Sigma}}_{\text{LW}}^{-1}`$ are exported for inference.
3. **Unscaled Free Energy Score**:

```math
E(x) = -\log \sum_{c=1}^{\lvert \mathcal{Y}_{\text{L2}} \rvert} \exp(s_{\text{L2}, c})
```

4. **Spherical OOT Cosine Margin** (over non-collapsed OOT prototypes $`\mathcal{M}_{\text{valid}}`$):

```math
m_{\text{sph}}(\mathbf{z}) = \max_{m \in \mathcal{M}_{\text{valid}}} \mathbf{z}^\top \mathbf{w}_{\text{oot}, m} - \max_{c} \mathbf{z}^\top \mathbf{w}_{\text{l2}, c}
```

5. **Sanitized Native OOT Probability**: $`p_{\text{oot}}`$.
6. **Optional 7D KG Skill-PMI Features (`PR #10`)**: When a Knowledge Graph `role_skill_json` matrix (`osr_skill_role_pmi`) is supplied to `fit_acl_calibration`, compiled regex lexicon matches against KG `edges_role_skill` PMI yield three negated compatibility features—`neg_skill_compat_top1`, `neg_skill_compat_max_cset`, and `neg_n_matched_lex_skills`—with zero label leakage. Because in-taxonomy JDs exhibit higher role-skill PMI compatibility, negating them ensures higher values indicate OOT risk.

All 4 (or 7) signals are z-score standardized and fused via balanced L2-regularized logistic regression (`L-BFGS-B`, `C=0.5`) with **non-negative feature weights** (`coef_nonnegative=True`), locking thresholds for `95%` ($`\tau_{95}`$) and `90%` ($`\tau_{90}`$) in-taxonomy retention on `dev`.

### 3.3 Multi-View `P(L1 | Industry)`, KG Leakage Guard & 8-Gate Flywheel

- **Multi-View Co-Testing**: A Laplace-smoothed ($`+0.5`$) `18 x 16` conditional matrix $`P(\text{L1} \mid \text{Industry})`$ is estimated on `dev` (flagging cross-head conflict when `< 0.05`) and fused with lexicon rules, prototype nearest neighbors, and joint predictions, prioritizing active learning via `0.65*(1 - margin) + 0.25*mv_conflict + 0.10*osr_risk`.
- **KG Entity & Corporate-Group Leakage Guard (`KgCompanyResolver`, `PR #10`)**: In [`active_learning/flywheel_sampler.py`](active_learning/flywheel_sampler.py), fail-open lookup maps cross-source company aliases to canonical `company_id` and `group_id`, blocking both same-entity and same-corporate-group holdout leaks (automatically exempting `is_agency=True` recruiting agencies from group blocking) and keying the per-company diversity cap on canonical `company_id`.
- **5-Signal Candidate Scoring, Silver-Poison Guard & 8-Gate Promotion**: Combines L2 margin, OSR novelty, rare-class inverse prior, CJK sparsity, and ultra-long bonuses with 64-bit SimHash + $`\mathbf{z}_{\text{doc}}`$ cosine deduplication (`0.92`). `passes_skill_density_and_suffix_audit` blocks long JDs (`>= 300` chars) with `< 5` skills or `> 2%` CJK generic-suffix noise from `skill_pos_supervise`; fine-tuning uses `70%` historical golden + `30%` new replay; and `verify_eight_gate_promotion` requires passing all 8 gates before canary promotion:
  1. Overall Role L2 (`>= -0.003`)
  2. Tail / New-18 L2 (`>= -0.005`)
  3. CJK Skill Recall (`>= -0.003` / improvement)
  4. OOT AUROC (`>= -0.010`)
  5. Negated Skill Leak `<= 1.5%`
  6. Calibration ECE (`<= +0.003`)
  7. Tier-1 attribute non-regression (`>= -0.005`)
  8. `0` verbatim hallucinations & CPU p95 latency `<= 120 ms`

---

## 4. Empirical Benchmarks & Ablation Studies (Studies 0–8 & V9.7–V9.8)

> All V8.1/V9+ benchmarks enforce **strict company-level disjoint splits + 5-band 64-bit SimHash deduplication** (`roles_v8.jsonl`: `22,590` rows, `2,135` unseen-company test JDs; `bodies_v8.jsonl`: `22,644` rows, `1,997` unseen-company test JDs with `54.2%` CJK coverage; `Tier1_Test`: `1,633` unseen-company JDs; `Golden 300`: `300` human blind JDs with `2,255` annotated skill spans).

### 4.1 Full Cross-Generation Architectural Evolution (V5–V9.8)

| Version | Bottleneck Diagnosed | Architectural & Algorithmic Solution | Key Empirical Gain |
|---|---|---|---|
| **V5–V6** | TF-IDF & 1-window BERT fail on long JDs, OOT, and free-text skills | Condensed dual-head distillation + Spherical `e-means` OOT (`M=24`) | Established spherical role space & dynamic OOT prototypes |
| **V7** | `condenser.py` fragile reordering; BIO / dense GP fail multi-window | Direct multi-window `4x384` + `LatentZoneSalienceHead` + $`O(K\cdot L\cdot W)`$ `BandedSpanHeadV7` | `100%` exact char-offset span recovery + linear memory |
| **V8 / V8.1** | `job-role-v4` negative transfer (`-PCGrad`); FP32 L-BFGS-B underflow | Symmetric encoder-only `PCGrad` + PU mask + Float64 calibration + `` `$4.67` `` silver expansion | Role MF1 `0.8875`, Skill F1 `0.4844`, ECE **`-45.9%`** (`0.0401 -> 0.0217`) |
| **V9 (`SP-DyChunk`)** | `K<=4` drops `4.07%` long-JD skills; unordered chunk fusion | `SP-DyChunk` (`K_tr<=6, K_ev<=8`) + 2L `1D ChunkRoPE` + `ZoneGatedRoleHeadV9` | Truncation misses **`-98.9%`**; Role MF1 **`0.8974`** (> `556M` XLM-R); latency **`-39.6%`** |
| **V9.5 (`m4 + Meta`)** | Flat heads fail Tier-1; feedback hurts Role; PCGrad locks plasticity | Read-only `_MultiQueryAttnPool` + CORAL + High-Plasticity Warm-Start + EMA + Masked Meta | Golden Skill **`0.6090`**, HYBRID **`67.96%`**, Industry **`+9.26 pp MF1`** |
| **V9.6 (`Exp 10A/10B`)** | `77.1%` crawler mismatches; Pack v1 drift; `384d` capacity ceiling | `QualityFlagHead` (`.detach()` + 6-sample corruption) + Surgical masks + `e5-base 768d` | `Exp 10B`: Ind MF1 **`0.6724`**, Sen **`0.7297`**, Mgr **`0.7164`**, G300 HYB **`0.6893`**; `Exp 10A` QF AUROC **`0.9617`** |
| **V9.7 (`Exp 11C` INT8)** | Zero-Gemini deployment & `75K` Wave 2 v2 scale-up | Split Conformal (LAC) + OOF Hybrid OSR + `P(L1 \mid Ind)` + Per-Channel Mixed INT8 (`602.7 MB`) | `Tier1_Test` L2 **`0.8728`**, Conformal `76.6%@94.96%`, Golden OSR AUROC **`0.9145`**, Body Skill **`63.89%`** |
| **V9.8 (`Exp 12` Wave 3)** | `95K` Wave 3 target gaps (EN non-104, weak CJK skills, AI integrator) | `m5_base_native` (`289.35M`) on `94,760` train + `reduce_range=True` INT8 (`602.46 MB`) | `Tier1_Test` L2 **`0.8747`** (`MF1 0.8027`), Golden L2 **`0.8454`** (`CLEAR 0.9402`), Skill **`64.47%`**, AI Cal **`0.8021`** |

### 4.2 Study 0 & Study 1: Cross-Paradigm 11-Model Benchmark & Fair 5-Arm V9 Ablation

![Evolution and Fair 5-Arm V9 Ablation](docs/figures/fig3_evolution_and_fair_v9_ablation.png)

* **Figure 3 ([`fig3_evolution_and_fair_v9_ablation.png`](docs/figures/fig3_evolution_and_fair_v9_ablation.png))**: **(a)** Study 0 parameter-efficiency and latency comparison (`121.4M` V9 vs `556M` dual `XLM-R-base`); **(b)** Study 1 controlled `3,500`-step Fair 5-Arm V9 ablation isolating each architectural delta.

#### Study 0: Cross-Paradigm & Core Ablations ([`run_kaggle_ablation_suite.py`](benchmark_study/run_kaggle_ablation_suite.py), Test `2,135` Role / `1,997` Skill)

| Model / Ablation Variant | Architecture | Params | Role L1 | Role L2 | Role MF1 | New-18 Acc | Ultra-Long L2 | OOT Rec (Ret) | Skill F1 | ASCII R | CJK R | Ultra-Long Skill F1 | Latency / Cost |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Baseline A** | TF-IDF+LogReg / Lexicon | 0M | 0.9099 | 0.8753 | 0.8530 | 0.8859 | — | 0.8049 (0.7876) | 0.3243 | 0.6999 | 0.2423 | — | 0.044–10.1 ms CPU / `` `$0` `` |
| **Baseline B / C** | `E5-small` 1-Win Linear / 35-Tag BIO | 117.7M | 0.9089 | 0.8417 | 0.7019 | 0.8833 | 0.8453 | 0.6707 (0.6342) | 0.0727 | 0.1072 | 0.0005 | — | 3.18–3.63 ms T4 / `` `$0` `` |
| **Baseline D** | `XLM-R-base` 1-Win (2 separate models) | 278.1M (556M) | **0.9391** | **0.9065** | 0.8744 | 0.9284 | 0.9245 | **0.8293** (0.8587) | 0.4064 | 0.4995 | 0.2399 | — | 7.01–7.47 ms T4 (2.2x) / `` `$0` `` |
| **XData V8** | Unified `K<=4` (pre-expansion) | 119.7M | 0.9216 | 0.8816 | 0.8770 | 0.8939 | 0.9019 | 0.6341 (**0.9562**) | 0.4269 | 0.6695 | 0.1355 | 0.5591 | 13.14–13.91 ms T4 / `` `$0` `` |
| **Abl: `-PCGrad`** | V8.1 without PCGrad (3k steps) | 119.7M | 0.9216 | 0.8850 | 0.8807 | 0.9204 | 0.9132 | 0.5732 (0.9347) | 0.4539 | 0.6744 | 0.2070 | 0.5485 | 13.13–13.94 ms T4 / `` `$0` `` |
| **Abl: `K=1`** | V8.1 forced single window 384 tok | 119.7M | 0.9260 | 0.8802 | 0.8750 | 0.9284 | 0.8755 | 0.6707 (0.9299) | 0.3442 | 0.3853 | 0.1744 | **0.1822** (`R=0.1109`) | 3.88–5.36 ms T4 / `` `$0` `` |
| **Abl: `-F64 Calib`** | Frozen `t1=t2=1.0, a=0.45` (`ECE=0.0401`) | 119.7M | 0.9279 | 0.8899 | 0.8826 | 0.9363 | 0.9132 | 0.5122 (0.9518) | — | — | — | — | FP32 Unified / `` `$0` `` |
| **XData V8.1 (FP32)** | Unified V8 + silver expansion (`` `$4.67` ``) + F64 (`ECE=0.0217`) | **119.7M** | 0.9269 | 0.8899 | 0.8875 | 0.9310 | 0.9170 | 0.5000 (0.9537) | **0.4844** (`-0.45`) | 0.7242 | **0.2874** | 0.5535 (`R=0.5888`) | 13.1–13.9 ms T4 / `` `$0` `` |
| **XData V8.1 (Per-Tensor INT8)** | Legacy Per-Tensor dynamic INT8 (`115.2 MB`) | 119.7M | 0.9226 | 0.8782 | 0.8730 | 0.9125 | — | 0.5000 (0.9508) | 0.4411 | 0.6466 | 0.1872 | — | **10.67 ms p50 CPU** / `` `$0` `` |
| **XData V9 (`SP-DyChunk`)** | **Dynamic-`K<=8` + `ChunkRoPE` + Zone-Gate** | **121.4M** | 0.9274 | 0.8958 | **0.8974** | **0.9496** | **0.9283** | 0.5732 (0.9191) | 0.4782 (`-0.45`) | **0.7441** | 0.2756 | **0.5630** (`R=0.6195`) | **7.94 / 9.16 ms T4 (-39.6%)** / `` `$0` `` |
| **Baseline E (Teacher)** | `gemini-decision-1` / `flash-lite` | Frontier | Ref | Ref | Ref | Ref | Ref | Ref | Ref | Ref | Ref | Ref | 350–900 ms / `` `$428–$960` `` |

#### Study 1: Controlled Fair 5-Arm V9 Ablation ([`run_fair_v9_ablation.py`](benchmark_study/run_fair_v9_ablation.py), `3,500` steps from scratch, seed `2028`)

| Arm | Incremental Architectural Delta | Params | Avg/Max Win | Role L1 | Role L2 | **Macro-F1** | **New-18 L2** | Ultra-Long L2 | **OOT Rec (Ret)** | **NLL / ECE** | Skill F1 (`-0.35`) | ASCII R (`-0.35`) | **Ultra-Long Skill F1 (R)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Arm 1** | V8.1 Control (`K<=4`, 1L fusion) | 119.65M | 1.56 / 4 | 92.40% | **88.80%** | 87.85% | 92.84% | 91.32% | **60.98%** (92.6%) | 0.5606 / 0.0165 | 46.87% | 70.01% | 55.02% (55.32%) |
| **Arm 2** | + `SP-DyChunk` (`K_tr=6/K_ev=8`) | 119.65M | 1.60 / 8 | 92.55% | 88.70% | 87.71% | 93.10% | 91.32% | 47.56% (**96.4%**) | **0.4898 / 0.0148** | 46.96% | 71.58% | 55.57% (57.48%) |
| **Arm 3** | + 2L Pre-LN Fusion *(no `ChunkRoPE`)* | 121.42M | 1.60 / 8 | 92.30% | 88.50% | 87.74% | 94.16% | 91.32% | 56.10% (94.0%) | 0.5371 / 0.0280 | 46.91% | 71.68% | **55.81%** (57.71%) |
| **Arm 4** | + **1D `ChunkRoPE`** | 121.42M | 1.60 / 8 | 92.55% | **88.80%** | 88.30% | **94.43%** | **91.70%** | 51.22% (94.8%) | 0.5258 / 0.0195 | **46.97%** | 71.74% | 54.97% (**58.57%**) |
| **Arm 5** | + **Zone-Gated Pooling (Full V9)** | 121.42M | 1.60 / 8 | **92.84%** | 88.70% | **88.59%** | **94.43%** | **91.70%** | **60.98%** (93.4%) | 0.5272 / 0.0180 | **46.97%** | **71.86%** | 55.66% (57.39%) |

### 4.3 Studies 2–4: CJK Sparsity, Mixed-Precision Outlier Quantization & 8-Method OSR

![Zero-Retrain Diagnostics: CJK Sparsity, Quantization Pareto, and V9 OSR](docs/figures/fig4_cjk_quant_osr_diagnostics.png)

* **Figure 4 ([`fig4_cjk_quant_osr_diagnostics.png`](docs/figures/fig4_cjk_quant_osr_diagnostics.png))**: **(a)** Study 2 CJK zero-shot sparsity (`39.4%` unseen test skills) & sub-threshold miss buckets; **(b)** Study 3 quantization latency–drift–accuracy Pareto frontier; **(c)** Study 4 V9 8-method OSR comparison.

#### Study 2: 5-Bucket CJK Skill Miss Diagnostics ([`run_cjk_skill_diagnostic.py`](benchmark_study/run_cjk_skill_diagnostic.py))

| Miss Failure Bucket | V8.1 ASCII (`n=1,523`) | **V8.1 CJK (`n=6,520`)** | V9 ASCII (`n=1,459`) | **V9 CJK (`n=6,630`)** | Diagnostic Finding |
|---|---:|---:|---:|---:|---|
| 1. Exceeds `max_span_width=12` | 2 (0.13%) | 13 (0.20%) | 2 (0.14%) | 13 (0.20%) | Ruled out: widening increases noise |
| 2. Truncated beyond 4 windows | 62 (4.07%) | 28 (0.43%) | **0 (0.00%)** | **1 (0.02%)** | **Solved by V9 (`-98.9%` truncation misses)** |
| 3. Partial overlap (`IoU >= 0.5`) | 405 (26.59%) | 762 (11.69%) | 395 (27.07%) | 759 (11.45%) | Silver suffix boundary noise |
| 4. Sub-threshold `[-1.50, -0.45)` | 557 (36.57%) | **2,019 (30.97%)** | 602 (41.26%) | **2,028 (30.59%)** | **Fixed zero-retrain via `(thr_ascii=-0.25, thr_cjk=-0.70)`** |
| 5. Deep miss (`logit < -1.50`) | 497 (32.63%) | **3,698 (56.72%)** | 460 (31.53%) | **3,829 (57.75%)** | **`zero_shot_0` = `39.4%` CJK (`12.23%` R) vs `16.9%` ASCII** |

On Golden 300 without retraining, script-aware thresholds (`thr_ascii=-0.25, thr_cjk=-0.70`) boost V9 CJK Strict F1 **`+3.75 pp`** (`29.42% -> 33.17%`), CJK Recall **`+4.98 pp`**, and `construction_mep` F1 **`+10.80 pp`**.

#### Study 3: Mixed-Precision & Per-Channel Outlier Quantization ([`run_mixed_precision_quant.py`](benchmark_study/run_mixed_precision_quant.py), [`run_quant_outlier_fix.py`](benchmark_study/run_quant_outlier_fix.py))

| Quantization Regime | Size | CPU 4T p50 (p95) | **Max L2 Logit Drift** | Role L2 | **Role MF1** | **Skill F1** | **CJK R** | Healthcare R | Fin/Legal R |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. **FP32 Reference** | 180.0 MB | 23.46 ms (144.8) | `0.000` | 88.99% | 88.75% | 48.45% | 28.74% | 31.16% | 14.21% |
| 2. Legacy Per-Tensor `QInt8` (all 114 MatMuls) | 115.3 MB | 11.95 ms (66.8) | `3.973` | 87.58% | 86.91% | 44.65% | 19.37% | 17.52% | 8.93% |
| 3. Per-Tensor `QInt8` + FP32 Heads *(Negative)* | 117.4 MB | **10.69 ms** (65.1) | `3.992` | 87.53% | 86.86% | 44.67% | 19.39% | 17.65% | 8.93% |
| 4. Per-Tensor `QInt8` + FP32 L10–11 & Heads *(Neg)* | 127.5 MB | 14.08 ms (82.7) | `3.790` | 87.53% | 86.47% | 44.48% | 18.92% | 17.15% | 8.56% |
| 5. **Per-Channel `QInt8` (all 114 MatMuls)** | **115.5 MB** | 12.94 ms (66.2) | `2.487` (-37%) | 89.14% | 88.67% | 47.90% | 27.06% | 29.16% | **13.84%** |
| 6. **Per-Channel `QInt8` + FP32 Heads** *(Speed Pareto)* | **117.6 MB** | **12.30 ms** (66.5) | `2.525` (-36%) | **89.19%** | 88.70% | 47.90% | 27.03% | **29.16%** | 13.66% |
| 7. Per-Channel `QUInt8` + FP32 Heads | 117.6 MB | 11.19 ms (66.1) | `2.411` (-39%) | 88.70% | 88.27% | 47.81% | 26.59% | 27.66% | 12.93% |
| 8. **Per-Channel `QInt8` + FP32 FFN `output.dense` + Heads** | 137.8 MB | 18.75 ms (100.1) | **`0.873` (-78.0%)** | **89.19%** | **88.87%** *(>FP32)* | **48.12%** *(99.3% FP32)* | **27.27%** *(+7.90 pp)* | 29.04% | 13.48% |

#### Study 4: 8-Method OSR Benchmark ([`run_oot_osr_benchmark.py`](benchmark_study/run_oot_osr_benchmark.py)) + 7D KG Skill-PMI (`PR #10`)

| OSR Detector | V8.1 AUROC | V8.1 AUPR | V8.1 Rec@95%Ret | **V9 AUROC** | **V9 AUPR** | **V9 Rec@95%Ret** | **V9 Rec@90%Ret** |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1. Native `p_oot_cal` *(baseline)* | 0.8589 | 0.2613 | 39.02% | 0.8473 | 0.2376 | 37.80% | 54.88% |
| 2. Softmax Entropy $`H(p)`$ | 0.8268 | 0.2626 | 37.80% | 0.7896 | 0.2408 | 35.37% | 51.22% |
| 3. `1 - MSP` | 0.8794 | 0.3355 | 52.44% | 0.8785 | 0.3063 | 46.34% | 67.07% |
| 4. `-max z_c` (Max Logit) | 0.8623 | 0.4000 | 51.22% | 0.8834 | 0.3944 | 56.10% | 67.07% |
| 5. **Energy Score** *(stateless)* | 0.8669 | 0.4053 | 53.66% | 0.8896 | 0.4057 | **62.20%** | 67.07% |
| 6. Spherical OOT Cosine Margin | 0.8729 | 0.2920 | 47.56% | 0.8633 | 0.2631 | 41.46% | 57.32% |
| 7. **Ledoit-Wolf Mahalanobis** (`384d` emb) | 0.9188 | **0.5294** (`2.03x`) | **64.63%** | 0.9173 | **0.5137** (`2.16x`) | 65.85% | 75.61% |
| 8. **Calibrated Hybrid OSR Meta-Detector** | **0.9262** | 0.5282 | 60.98% | **0.9284** | 0.5045 | **67.07%** | **79.27%** |

Adding **7D KG Skill-PMI** (`PR #10`) in `build_v97_acl_calibration.py` (`5`-fold company-grouped GroupKFold on Wave 4, `9,940` rows) further lowers In-Taxonomy FPR at `@98%` OOT recall from **`27.37% -> 23.04%` (`-4.33 pp`)** and at `@99%` OOT recall from **`30.34% -> 27.83%` (`-2.51 pp`)**.

### 4.4 Studies 5 & 7: Offline AL Simulation & Real `AL-2K` / `Wave 1` Detoxification

![Active Learning Simulation and Study 7 Real 2K Ablation](docs/figures/fig5_active_learning_and_cascade.png)

* **Figure 5 ([`fig5_active_learning_and_cascade.png`](docs/figures/fig5_active_learning_and_cascade.png))**: **(a)** Study 5 offline AL pool simulation (`17,733` JDs: `15%` budget achieves `99%` full-pool Macro-F1; `50%` beats `100%` noisy pool at `0.9116` vs `0.9097`, proving denoising selection); **(b)** Study 7 real `AL-2K` 5-arm ablation on Golden 300.

| Experiment / Data Wave | Clean Human `n` | Golden Role L1 / **L2** | CLEAR / HYBRID L2 | **Skill Strict F1** | Skill P / R | **Dev-F1.5 R / CJK R** | Relaxed R / F1 | Silver Role L2 / CJK R |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline A (Rules)** | 0 | — | — | `0.3146` | 25.7% / 40.6% | — / 29.4% | — / 0.4714 | — |
| **V8.1 Per-Channel Mixed INT8** | 0 | 83.51% / 74.57% | 85.33% / 57.28% | `0.3684` | — | — | — | — |
| **Pre-AL V9 Baseline (`Arm 0`)** | 0 | 84.5% / 76.6% | 88.0% / 57.3% | `0.4677` (`0.4524` Dual) | 45.8% / 47.8% | 54.5% / 48.0% | 60.1% / 52.5% | **89.58%** / 27.53% |
| **AL Control: `Random-744` (`Arm 1`)** | 744 | 86.3% / 79.4% | 90.8% / 58.3% | `0.5194` | 57.4% / 47.5% | 62.8% / 59.4% | 68.7% / 57.5% | 88.85% / 32.84% |
| **AL `P0_Critical-744` (`Arm 2`)** | 744 | **86.6% / 80.8%** | **91.3% / 61.2%** | `0.5259` | 57.3% / 48.6% | 62.4% / **62.0%** | 68.3% / **58.0%** | 88.70% / **33.78%** |
| **AL Full-1753 Balanced PU (`Arm 3`)** | 1,753 | **89.4% / 82.1%** | **93.5% / 61.2%** | `0.5412` (`0.5438` Dual) | 56.0% / 52.4% | 64.1% / 61.7% | 70.3% / 59.2% | 89.19% / 31.87% |
| **AL Full-1753 `pos_weight=1.65` (`Arm 4`)** *(Neg)* | 1,753 | 89.4% / 82.1% | 93.5% / 61.2% | `0.5008` (`0.5322` F1.5) | 59.3% / 43.3% | 54.9% / 49.2% | 59.9% / 57.9% | 88.85% / — |
| **`V9-Wave1` (`19,486` detoxified human)** | 16,753 tr | **88.32% / 81.79%** | **90.22% / 66.02%** | **`0.5796`** | 52.43% / **64.80%** | **73.93% / 76.41%** | **81.51%** / **63.83%** | 87.97% / **41.45%** |

### 4.5 Study 8: Tier-1 Multi-Task Scaling (`Exp 1`–`Exp 12`) & Zero-Gemini ACL Benchmarks

![V9.5 & V9.6 Tier-1 11-Experiment Ablation and Meta Scaling](docs/figures/fig6_v95_tier1_ablation_and_meta.png)

* **Figure 6 ([`fig6_v95_tier1_ablation_and_meta.png`](docs/figures/fig6_v95_tier1_ablation_and_meta.png))**: **(a)** `Exp 1–10B` Tier-1 progression; **(b)** `Exp 9` vs `Exp 10A` vs `Exp 10B` Dual-Field Meta 3-mode evaluation on `Tier1_Test (1,633)`.

#### Tier-1 Scaling Table (`Exp 1`–`Exp 10B` on `16K–25K` + `Exp 11A–12` on `25K–95K` / `e5-base 768d`)

| Exp | Key Architecture / Data Change | Params (T1) | Industry Acc / **MF1** | Seniority **MF1** (MAE) | Manager **MF1** (`TrueF1`) | **AI Cal MF1** (`HN_FPR`) | SecRole **Hyb F1** (`SetF1`) | Primary Role L2 (`T1`) | **Golden L2 (CLEAR / HYB)** | **Golden Skill F1** (Relaxed) |
|---|---|---:|---|---|---|---|---|---|---|---|
| **Exp 1** | `m1_naive_flat` (linear heads, 0+2k) | 121.47M (0.04M) | 0.3552 / 0.2056 | 0.1629 (0.661) | 0.3304 (0.0625) | 0.3006 (`0.1273`) | 0.4235 (0.6262) | **0.8797** | 0.8213 (— / 0.6505) | 0.5920 (—) |
| **Exp 2** | `m2_zone_routed` (+CORAL, 350+2k) | 123.06M (1.64M) | 0.5236 / 0.4533 | 0.5935 (0.442) | 0.6354 (0.5039) | 0.6707 (`0.0636`) | 0.4943 (0.7844) | 0.8747 | 0.8247 (— / 0.6505) | 0.5965 (—) |
| **Exp 3** | `m3_cross_conditioned` *(Neg)* | 123.56M (2.13M) | 0.5242 / 0.4515 | 0.5873 (0.424) | 0.6374 (0.5060) | 0.7066 (`0.1364`) | 0.4880 (0.7794) | 0.8598 | 0.8351 (— / **0.6893**) | 0.5968 (—) |
| **Exp 4** | `m2` `-PCGrad` + EMA + MS-Drop | 123.06M (1.64M) | 0.5205 / 0.4532 | 0.6226 (0.400) | 0.6376 (0.4904) | 0.6714 (**`0.0364`**) | 0.4861 (0.7836) | 0.8685 | 0.8316 (— / **0.6893**) | 0.5961 (—) |
| **Exp 5** | `m4_attn_routed` + 3-PCGrad | 126.07M (4.65M) | 0.5695 / 0.5141 | 0.6230 (0.383) | 0.6660 (0.5455) | 0.6984 (`0.0455`) | 0.5730 (0.8289) | 0.8697 | 0.8282 (— / 0.6796) | 0.5946 (—) |
| **Exp 6** | `m4` Clean Champ (`-PCGrad`, EMA) | 125.57M (4.15M) | 0.5732 / 0.5168 | 0.6347 (0.385) | 0.6663 (0.5285) | 0.7265 (**`0.0273`**) | 0.5620 (0.8207) | 0.8722 | 0.8247 (— / 0.6796) | 0.5953 (—) |
| **Exp 7** | `m4` Scratch (`e5-small`, 3.5k) | 125.57M (4.15M) | 0.6032 / 0.5538 | 0.7041 (0.314) | 0.6774 (0.5316) | 0.7516 (`0.0364`) | 0.5404 (0.7760) | 0.8288 | 0.7938 (— / 0.6214) | 0.5807 (—) |
| **Exp 8** | `m4` High-Plasticity (`enc=2.2e-5`) | 125.57M (4.15M) | 0.5915 / 0.5356 | 0.6983 (0.325) | 0.6835 (0.5565) | 0.6912 (`0.0455`) | 0.5744 (0.8213) | 0.8654 | 0.8247 (— / 0.6505) | `0.6090` (—) |
| **Exp 9** | `Exp 8` + Dual-Field Masked Meta | 125.97M (4.54M) | 0.6681 / 0.6282 | 0.6959 (0.323) | 0.6968 (0.5984) | 0.6566 (`0.0818`) | 0.5803 (0.8341) | 0.8697 | 0.8282 (— / 0.6796) | `0.6087` (—) |
| **Exp 10A** | V9.6 `384d` Warm-Start (`25K` + QF) | 126.36M (4.94M) | 0.6754 / 0.6408 | 0.7036 (0.337) | 0.6824 (0.5428) | 0.7575 (`0.0545`) | 0.5494 (0.8006) | 0.8586 | 0.8041 (— / 0.6505) | 0.5837 (—) |
| **Exp 10B** | V9.6 `e5-base 768d` Scratch (`25K`) | 305.74M (13.99M) | **0.6969 / 0.6724** | 0.7297 (0.291) | 0.7164 (0.5971) | 0.7514 (`0.0636`) | 0.5625 (0.8175) | 0.8356 | 0.8179 (— / **0.6893**) | 0.6013 (—) |
| **Exp 11A** | V9.7 `m5_base_native` (`25K`, 450+4.5k) | 289.35M (6.17M) | 0.6889 / 0.6578 | **0.7470 (0.260)** | **0.7225** (0.6094) | 0.7490 (`0.0455`) | 0.6006 (0.8282) | 0.8555 | 0.8247 (0.9076 / 0.6796) | 0.6046 (0.6741) |
| **Exp 11B** | V9.7 `75K` Wave 2 v1 *(sparse noise)* | 289.35M (6.17M) | 0.6160 / 0.5717 | 0.6801 (0.392) | 0.6878 (0.5443) | 0.7487 (`0.0818`) | 0.4681 (0.6832) | 0.7419 | 0.6838 (0.7935 / 0.4951) | 0.4266 (0.5325) |
| **Exp 11C** | V9.7 `75K` Wave 2 v2 (`500+9k`) | 289.35M (6.17M) | 0.6724 / 0.6362 | 0.7152 (0.308) | 0.7205 (**0.6336**) | 0.7621 (`0.1000`) | 0.6285 (0.8536) | 0.8728 | 0.8247 (0.9348 / 0.6311) | 0.6375 (`0.6835`) |
| **Exp 12** | **V9.8 `95K` Wave 3 (`0+5.5k`)** | 289.35M (6.17M) | 0.6797 / 0.6508 | 0.7289 (0.305) | 0.6962 (0.6000) | **0.8021** (`0.0727`) | **0.6291 (0.8617)** | **0.8747** | **0.8454 (0.9402 / 0.6796)** | **0.6447 (0.6897)** |

*(Note: `Exp 11C` ONNX INT8 export achieves `63.89%` Strict / `68.39%` Relaxed body skill F1 on Golden 300; `Exp 12` `Tier1_Test` Primary Role L1 reaches `0.9218`, L2 Macro-F1 `0.8027`, and conditional secondary role Top-1 `0.6651` / Top-3 `0.8637`.)*

#### Dual-Field Meta 3-Mode Inference Ablation (`Tier1_Test = 1,633`, Acc / MF1)

| Inference Mode | `Exp 9` (`384d`) | `Exp 10A` (`384d`) | `Exp 10B` (`768d`) | `Exp 11A` (`25K`) | `Exp 11C` (`75K`) | `Exp 12` (`95K`) |
|---|---:|---:|---:|---:|---:|---:|
| **Full Mode** (`Company + Raw Ind + Text`) | 0.6681 / 0.6282 | 0.6754 / 0.6408 | **0.6969 / 0.6724** | 0.6889 / 0.6578 | 0.6724 / 0.6362 | 0.6797 / 0.6508 |
| **Company-Only** (masked `industry_raw`) | 0.6565 / 0.6201 | 0.6620 / 0.6289 | **0.6908 / 0.6619** | 0.6834 / 0.6524 | 0.6852 / 0.6478 | **0.6950 / 0.6620** |
| **Text-Only Fallback** (both meta masked) | 0.5879 / 0.5327 | 0.5836 / 0.5352 | **0.6136 / 0.5676** | 0.5977 / 0.5677 | 0.6258 / 0.5803 | **0.6289 / 0.5862** |

#### `QualityFlagHead` Anomaly Detection (`1,633` Clean vs `20` Real Unseen + `200` Synthetic)

| Model | Real AUROC | Real PR-AUC | R@FPR 1% | R@FPR 2% | Real F1 (`0.5` / dev thr) | Synth AUROC |
|---|---:|---:|---:|---:|---:|---:|
| **Exp 10A (`384d`)** | **0.9617** | **0.5943** | **0.7500** | **0.7500** | **0.6000** / — | 0.9600 |
| **Exp 10B (`768d`)** | 0.9496 | 0.4413 | 0.5500 | 0.5500 | 0.1739 / — | **0.9684** |
| **Exp 11C (`75K`)** | 0.9528 | 0.5381 | 0.6500 | **0.7500** | 0.5000 / 0.4375 | — |
| **Exp 12 (`95K`)** | 0.9376 | 0.5572 | 0.6500 | **0.7500** | 0.4444 / 0.4906 | — |

#### Zero-Gemini ACL & INT8 Production Calibration (`Exp 11C` & [`Exp 12` INT8 Calibration Summary](benchmark_study/results/v95_tier1/exp12_v98_e5base_95k_wave3/acl_calibration_int8_summary.json))

- **`Exp 11C` Production INT8 Bundle (`602.7 MB`, `276` quantized encoder ops, `100` FP32 head/`FFN output.dense` ops, `1,399.39 KB` `acl_calibration.npz`)**:
  - `dev` ($`n_{\text{cal}}=1{,}086`$): Conformal $`\hat{q}_{0.92} = 0.906051`$; Hybrid OSR `dev_auroc = 0.9987` ($`\tau_{95} = -1.551657`$).
  - `Tier1_Test (1,633)`: Role L2 `0.8728` (beats `title_rule` `6` to `0` on `7` conflicts); Conformal Singleton covers `76.6%` at `94.96%` acc; `152` Same-L1 hedged rows reach `98.0%`; Hybrid OSR AUROC `0.9591` (`Rec@95%Ret = 85.7%`); auditing top-20% lowest-margin rows catches `64.4%` of errors and lifts effective L2 accuracy to **`95.47%`**.
  - `Golden (300)`: Role L2 `0.8247` (`CLEAR 0.9348`); Hybrid OSR AUROC `0.9145` (`Rec@95%Ret = 66.7%` vs `22.2%` native); Body Skill F1 `63.89%` (`68.39%` Relaxed); unmapped term clustering Top-50 / Top-200 / Top-500 gives **`41.8x` / `21.2x` / `12.3x`** annotation leverage.
- **`Exp 12` (`95K` Wave 3) INT8 Bundle ([`onnx_int8_export_report.json`](benchmark_study/results/v95_tier1/exp12_v98_e5base_95k_wave3/onnx_int8_export_report.json)) & ACL Evaluation**:
  - Per-Channel `reduce_range=True` INT8 (`602.46 MB`, `252` quantized encoder ops, `124` FP32 ops): `200`-row benchmark achieves **`0.855` L2 accuracy** (vs `0.850` FP32) at **`1.245x` CPU speedup** (`194.04s` vs `241.63s`, max abs drift `1.10974`).
  - Conformal on `Tier1_Test` ($`\alpha = 0.05 / 0.08 / 0.10 / 0.12`$): Singleton coverage `66.50% / 77.46% / 82.12% / 86.41%` at **`97.32% / 94.52% / 93.18% / 92.46%`** accuracy; Same-L1 hedging hits **`98.62% / 98.58% / 100.0% / 100.0%`** L1 accuracy (`218 / 143 / 115 / 82` rows); on `Golden 300` ($`\alpha = 0.08`$), Singleton covers `77.33%` at `91.15%` acc and Same-L1 hits `95.83%`.
  - `Exp 12` OSR: `Tier1_Test` Energy AUROC **`0.9604`** & Ledoit-Wolf Mahalanobis `Rec@95%Ret = 76.19%`; `Golden 300` Ledoit-Wolf Mahalanobis AUROC **`0.9164` (`Rec@95%Ret = 66.67%`, 3x vs `22.22%` native)**.
  - Multi-View & HITL ROI: Full multi-view agreement covers `66.56%` at `93.01%` acc (`Tier1_Test`); `5% / 10% / 15% / 20%` HITL margin audit lifts effective L2 from `87.47%` to **`90.20% / 92.49% / 94.42% / 95.60%`** on `Tier1_Test` and from `84.54%` to **`87.29% / 89.00% / 91.75% / 93.81%`** on `Golden 300`.
  - `Wave 4 (10,000)` ACL Hard-Case Audit (`Exp 12`): On `9,940` clean hard cases, `Exp 12` achieves `79.43%` Role L2, `91.76%` Conformal set coverage, **`99.52%` Hybrid OSR recall** (vs `65.71%` native `p_oot >= 0.5`), `83.02%` AI Macro-F1, and `0.9308` QF AUROC.

---

## 5. Data Curation Evolution (Wave 0–4 / 107.8K), Zero-Leakage & V4 Taxonomy

![Eight Waves of Targeted Data Curation, Wave 2 50K Queue, and Golden 300 Impact](docs/figures/fig7_data_curation_evolution.png)

* **Figure 7 ([`fig7_data_curation_evolution.png`](docs/figures/fig7_data_curation_evolution.png))**: Cumulative growth of clean human-curated splits (`0` company overlap against holdout cohorts) and corresponding Golden 300 gains across Skill Strict F1, Role L2, and HYBRID Role L2.

### 5.1 Five-Layer Zero-Leakage & Quality Governance Contract
1. **Company-Normalized Disjoint Splits**: Locks `5,595`–`5,611` holdout companies (`Silver val/test`, `Golden 300`, `dev_frozen=1,098`, `tier1_test_frozen=1,633`, `flagged_test=20` across `16` unseen companies), enforcing `0` overlap.
2. **KG Entity & Corporate-Group Leakage Audit (`PR #10`)**: KG v5 entity resolution over `107.8K` (`V9.9`) + `Golden 300` caught `178` cross-source alias `company_id`s (`402` rows / `13.26%`) and `205` `group_id`s (`520` rows / `17.16%`) missed by string normalization alone, motivating `KgCompanyResolver` in [`active_learning/flywheel_sampler.py`](active_learning/flywheel_sampler.py).
3. **5-Band 64-Bit SimHash Near-Duplicate Filtering**: Enforces Hamming distance `> 4` against all holdout/train cohorts to eliminate cross-platform repost leaks.
4. **Per-Company Diversity Cap (`<= 2`–`3` rows/wave)** + **Metadata Leakage Masking**: Prevents template memorization and masks cheating `taiwanjobs` industry strings (`89` rows).
5. **Surgical Head Loss Masking & Density QC**: Masks unannotated or drifted heads (`1,398` `sen` and `280` `mgr` in `Pack v1`; `skill_pos_supervise=False` on sparse `Pack v2` while keeping `negated` spans) and blocks incoming waves with `< 4.5` skills/JD (`validate_wave2_labeled_csv`).

### 5.2 Dataset Evolution (`Wave 0` → `Wave 4 / V9.9 107.8K`)

| Wave / Dataset | Diagnostic Motivation | Selection Design | Clean Split Counts |
|---|---|---|---|
| **Wave 0: Silver** | Bootstrap V8/V9; later audited at `36.2%` FN poison & `12.5x` CJK suffix noise | LLM distillation + expansion | `roles_v8` (`22,590`), `bodies_v8` (`22,644`); test `2,135` / `1,997` |
| **Golden Dataset v1** ([`golden_v1_manifest.json`](golden_eval/golden_v1_manifest.json)) | Zero-leakage blind human benchmark (`50` dual-annotated IAA $`\kappa_{\text{L2}} \ge 0.80`$, $`\kappa_{\text{L1}} \ge 0.85`$) | `CLEAR=184`, `HYBRID=103`, `BORDERLINE_OOT=4`, `OOT=9` | **`300`** JDs / **`2,244`** pos + **`11`** negated skills |
| **Wave 1A: `AL-2K`** ([`human_train_v1_manifest.json`](golden_eval/human_train_v1_manifest.json)) | Fix weak CJK domains, OOT boundary, sibling confusions, ultra-long & negations | `P0=850` (CJK `550`, OOT `300`), `P1=650`, `P2=500` | **`1,753`** train + `240` dev (`1,993` clean) |
| **Wave 1B: `Wave 1 20K`** | Replace poisoned silver skills + add Tier-1 labels (`12,452` cos) | Part A Detox (`12.5K`) + Part B Hard BQ (`7.5K`) | **`19,486`** Unified v2 (`16,753` tr / `1,098` dev / `1,633` test) |
| **Wave 2–3: `Pack v1` & `Pack v2`** | Complete `Part04` Tier-1; target AI Builder/Integrator, 16 tail L2, 5 weak ind, explicit negations | `Pack 1` (`2,391`) + `Pack 2` (`2,422`) + `Pack v2` (`3,453`) | **`27,820`** V9.6 (`25,019` tr + `50`/`20` flagged) |
| **Wave 4 (`Wave 2 50K` AL)** | Neural AL scaling (`Exp 10A` MPS scoring `74,521` candidates, `30,698` cos) | 8 buckets: Weak CJK `12K`, Hybrid `9.8K`, Tail Ind `9K`, Tail L2/OOT `6K`, etc. | **`77,820`** V9.7 v2 (`74,917` tr + `152`/`20` flagged) |
| **Wave 5 (`Wave 3 20K`)** | Target EN non-104 ultra-long (`4.2K`), weak domain skills (`11.5K`), QF (`1.2K`), AI Integrator (`2K`) | `10,965` cos (`17,507` 104, `1,456` LinkedIn, `961` Cake) | **`97,820`** V9.8 (`94,760` tr + `309`/`20` flagged) |
| **Wave 6 (`Wave 4 10K` ACL)** | `Exp 12` Zero-Gemini ACL hard-case mining from `40,072` candidates (`8,181` cos, max `3/co`) | Conformal/MV `3K`, OSR/QF `1.5K`, Mgr/Sen `1.8K`, Ind `1.5K`, AI `987`, Grey Skills `1.2K` | **`107,820`** V9.9 (`104,700` tr + `369`/`20` flagged, `0` leak) |

<details>
<summary>Expand Human Annotation Rules, V4 16 L1 / 81 L2 Role Taxonomy & 17 Skill Categories</summary>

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

## 6. Repository Layout, ONNX I/O Contract, CLI Commands, CI & References

| Category | Files & Responsibilities |
|---|---|
| **Models & Window Chunking** | • [`model.py`](model.py): `v1`–`v6` (`multilingual-e5-small` + `DualZoneRoleHead` + `FactorizedSpanHead`).<br>• [`model_v7.py`](model_v7.py): Multi-window (`4 x 384`) `CrossChunkContextFusion`, `LatentZoneSalienceHead`, `BandedSpanHeadV7`.<br>• [`model_v8.py`](model_v8.py): `job-role-v4` (`16` L1 / `81` L2), `17` skill categories, `24` spherical OOT prototypes, PCGrad.<br>• [`model_v9.py`](model_v9.py): `SP-DyChunk` + `1D ChunkRoPE` (`RotaryCrossChunkFusionV9`) + `ZoneGatedRoleHeadV9` (`K <= 8`).<br>• [`model_v95_tier1.py`](model_v95_tier1.py): `XDataUnifiedModelV95` (`m4_attn_routed` `384d` / `m5_base_native` `768d`) 9-head architecture.<br>• [`condenser.py`](condenser.py), [`raw_chunker.py`](raw_chunker.py), [`raw_chunker_v9.py`](raw_chunker_v9.py), [`v8_taxonomy_v4.py`](v8_taxonomy_v4.py), [`domain_rules.py`](domain_rules.py), [`infer.py`](infer.py). |
| **V9.7+ ONNX Export & ACL Calibration** | • [`export_onnx_v97.py`](export_onnx_v97.py): Per-Channel Mixed INT8 ONNX export (`QuantizedWordEmbedding`, `reduce_range=True`, `lzone_negated_idx=1`, script-aware thresholds, embedded `acl_calibration.npz`).<br>• [`build_v97_acl_calibration.py`](build_v97_acl_calibration.py): Split Conformal (LAC), 4D/7D OOF Hybrid OSR (`_COLLAPSED_OOT_L2_COS_MAX = 0.75`), and `P(L1 \mid Industry)`.<br>• [`active_learning/flywheel_sampler.py`](active_learning/flywheel_sampler.py): `KgCompanyResolver`, 5-signal AL scoring, SimHash + `z_doc` dedup, Silver-Poison Guard, Replay, 8-Gate Promotion.<br>• [`paths.py`](paths.py): Dual-mode root & `XDATA_PIPELINES_ROOT` resolver. |
| **Training & Legacy Exporters** | [`train_mac.py`](train_mac.py), [`train_v5.py`](train_v5.py)–[`train_v8.py`](train_v8.py); [`export_onnx.py`](export_onnx.py), [`export_onnx_v6.py`](export_onnx_v6.py)–[`export_onnx_v8.py`](export_onnx_v8.py), [`qat_quantize.py`](qat_quantize.py), [`role_calibration.py`](role_calibration.py). |
| **Contracts, Benchmarks & Eval** | [`config/onnx_io_contract.json`](config/onnx_io_contract.json) (16 ONNX tensors, `collapsed_oot_l2_cos_max=0.75`, `max_span_width=14`), [`benchmark_study/`](benchmark_study/), [`golden_eval/`](golden_eval/), [`tests/`](tests/), [`.github/workflows/checks.yml`](.github/workflows/checks.yml), [`cloudbuild-pr.yaml`](cloudbuild-pr.yaml), [`tools/pr_test_receipt.py`](tools/pr_test_receipt.py). |

```bash
# 1. Export V9.7/V9.8 Per-Channel Mixed INT8 ONNX + fit Conformal / OOF Hybrid OSR / Multi-View ACL bundle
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

<details>
<summary>Core Academic References (18 Entries)</summary>

1. **Multilingual E5**: Wang et al. (2024). *Multilingual E5 Text Embeddings: A Technical Report*. arXiv:2402.05672.
2. **GlobalPointer (NER / Span)**: Su et al. (2022). *Global Pointer: Novel Efficient Span-based Approach for Named Entity Recognition*. arXiv:2208.03054.
3. **Rotary Position Embedding (RoPE / ChunkRoPE)**: Su et al. (2021). *RoFormer: Enhanced Transformer with Rotary Position Embedding*. arXiv:2104.09864.
4. **Prototypical Networks**: Snell, Swersky & Zemel (2017). *Prototypical Networks for Few-shot Learning*. NeurIPS.
5. **Logit Adjustment**: Menon et al. (2021). *Long-Tail Learning via Logit Adjustment*. ICLR.
6. **Multi-Task Gradient Surgery (PCGrad)**: Yu et al. (2020). *Gradient Surgery for Multi-Task Learning*. NeurIPS.
7. **Positive-Unlabeled Risk Estimation**: Kiryo et al. (2017). *Positive-Unlabeled Learning with Non-Negative Risk Estimator*. NeurIPS.
8. **CORAL Ordinal Regression**: Cao, Mirjalili & Raschka (2020). *Rank Consistent Ordinal Regression for Neural Networks*. *Pattern Recognition Letters*.
9. **Focal Loss**: Lin et al. (2017). *Focal Loss for Dense Object Detection*. ICCV.
10. **Temperature Calibration**: Guo et al. (2017). *On Calibration of Modern Neural Networks*. ICML.
11. **Split Conformal Prediction & LAC**: Vovk et al. (2005) *Algorithmic Learning in a Random World*; Papadopoulos et al. (2002) *ECML*; Sadinle, Lei & Wasserman (2019) *JASA*; Angelopoulos & Bates (2023) *Foundations and Trends in ML*.
12. **Hierarchical Hedging & Selective Classification**: Deng et al. (2012) *CVPR*; Geifman & El-Yaniv (2017) *NeurIPS*.
13. **Open-Set Recognition & OOD**: Scheirer et al. (2013) *IEEE TPAMI*; Geng et al. (2021) *IEEE TPAMI*; Liu et al. (2020) *NeurIPS* (Energy); Lee et al. (2018) *NeurIPS* (Mahalanobis); Ledoit & Wolf (2004) *JMVA* (Shrinkage Precision).
14. **Multi-View Co-Testing, Active Learning & Core-Set**: Blum & Mitchell (1998) *COLT*; Muslea, Minton & Knoblock (2000) *AAAI*; Settles (2009); Scheffer et al. (2001) *IDA*; Sener & Savarese (2018) *ICLR*.
15. **Continual Learning & Experience Replay**: Rolnick et al. (2019) *NeurIPS*; Mundt et al. (2023) *Neural Networks*.
16. **Multi-Sample Dropout**: Inoue (2019). *Multi-Sample Dropout for Accelerated Training and Better Generalization*. arXiv:1905.09788.
17. **SimHash**: Charikar (2002). *Similarity Estimation Techniques from Rounding Algorithms*. *STOC*.
18. **Per-Channel & Outlier-Aware Quantization**: Dettmers et al. (2022) *NeurIPS* (`LLM.int8()`); Bondarenko, Nagel & Blankevoort (2021) *EMNLP*.

</details>
