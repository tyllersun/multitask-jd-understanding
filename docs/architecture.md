[← Back to README](../README.md) · **English** | [繁體中文](./architecture.zh-TW.md)

**Chapters**: **Architecture & Mathematical Theory** · [Zero-Gemini ACL, Hybrid OSR & Flywheel](./acl_and_osr.md) · [Empirical Benchmarks & Ablations](./benchmarks.md) · [Data Curation & V4→V5 Taxonomy](./data_and_taxonomy.md)

---

# End-to-End Architecture, Tensor Shapes & Mathematical Theory

### 2.1 Nine-Head Joint Output Space & Visual Architecture

Given an input job posting `x = (t, b, c_name, r_ind)` consisting of title `t`, raw multi-paragraph body `b` (typically `500–5,000` characters mixing English technical terms and Traditional Chinese), optional company name `c_name`, and optional platform raw industry string `r_ind`, `XDataUnifiedModelV95` ([`model_v95_tier1.py`](../src/model_v95_tier1.py)) encodes the document once and emits **9 structured prediction heads**:

| # | Head / Task | Output Space | Core Modeling Strategy | Module |
|---:|---|---|---|---|
| **0** | **Latent Token Zone Salience** | `5` zones (`NOISE`, `NEGATED`, `REQ`, `DUTIES`, `SOFT`) | Token MLP (`D → 128 → 5`) driving downstream pooling & span penalties | `LatentZoneSalienceHead` |
| **1** | **Primary Job Role (L1 / L2 / OOT)** | `job-role-v4`: `16` L1 + `81` L2 + `24` OOT prototypes (`unknown`) | Zone-gated pooling + Spherical Cosine Prototypes + Spherical `e-means` | `ZoneGatedRoleHeadV9` |
| **2** | **Verbatim Skill Span Extraction** | Exact char spans `[c_s, c_e)` × `17` categories × `4` assertions | Two-stage decoupled: 1D RoPE Banded GlobalPointer (`W=12/14`) + Stage-2 MLP | `BandedSpanHeadV7` |
| **3** | **Industry Vertical** | `18` standardized cross-platform industries | Multi-query attention + Text/Noise views + Dual-Field Masked Meta | `industry_head` (`ind_attn_pool`) |
| **4** | **Seniority Level** | `7` classes: `unspecified` gate + `6` ordinal ranks | Hierarchical: `has_gate` + `6`-class CE + CORAL cumulative ordinal logits | `seniority_has_gate` / `cls` / `coral` |
| **5** | **People Manager** | `3` classes (`false`, `true`, `unspecified`) | Multi-query clean attention + concatenated Title / Duties / Doc pooling | `manager_head` (`mgr_attn_pool`) |
| **6** | **AI Adoption Level** | `4` ordinal classes (`none`, `ai_user`, `ai_builder`, `ai_integrator`) | Strict `−∞` mask on `NOISE`/`NEGATED` + Focal Loss + Soft Ordinal L1 | `ai_head` (`ai_attn_pool`) |
| **7** | **Secondary Role & Hybrid Gate** | `81` L2 secondary roles + scalar Hybrid Gate `σ(logit)` | Residual projection `z_sec` vs `w_l2` + entropy/margin/divergence gate | `sec_proj` / `hybrid_gate` |
| **8** | **Data Quality Flag** | `3` classes (`clean`, `title_body_mismatch`, `non_jd_or_malformed`) | Title/body contrast + `.detach()` zone ratios + dynamic token corruption | `quality_flag_head` |

![XData End-to-End Multi-Task System Architecture](figures/fig1_v96_architecture.svg)

* **Figure 1 ([`fig1_v96_architecture.svg`](figures/fig1_v96_architecture.svg))**: End-to-end 9-head `XDataUnifiedModelV95` architecture (`384d` attention-routed and `768d` native base), showing `SP-DyChunk` dynamic windows, `RotaryCrossChunkFusionV9` (`1D ChunkRoPE`), `LatentZoneSalienceHead`, `ZoneGatedRoleHeadV9`, `BandedSpanHeadV7`, read-only Tier-1 multi-query attention branches, Dual-Field Meta fusion, and gradient-isolated `QualityFlagHead`. (Earlier dual-task multi-window diagram: [`docs/v8-architecture.svg`](figures/v8-architecture.svg).)

### 2.2 Complete Tensor Dimension Trace (`e5-small 384d` vs `e5-base 768d`)

| Pipeline Stage | Module / Tensor | `e5-small` (`D=384`) | `e5-base` (`D=768`) | Structural Notes |
|---|---|---|---|---|
| **0. Input** | `SP-DyChunk` Windows | `(B, K, L)` (`L≤384`) | `(B, K, L)` (`L≤384`) | Includes `input_ids`, `attn_mask`, `is_title`, `chunk_mask`, `has_title`, `raw_offsets` |
| **1. Backbone** | `E5 Encoder (12L)` | `(B, K, L, 384)` | `(B, K, L, 768)` | Frozen 250k XLM-R embeddings; `21.6M` vs `85.6M` core params; non-reentrant grad ckpt |
| **2. Cross-Chunk** | `RotaryCrossChunkFusionV9` | `(B, K, L, 384)` | `(B, K, L, 768)` | 2-layer Pre-LN Transformer, `6` vs `12` heads (`d_h=64`), `1D ChunkRoPE`, `tanh(ctx_gate)` |
| **3. Zone Head** | `LatentZoneSalienceHead` | `(B, K, L, 5)` | `(B, K, L, 5)` | Token MLP `D → 128 → 5`; produces `zone_probs` and span penalty |
| **4. Role Head** | `ZoneGatedRoleHeadV9` | `z_doc: (B, 384) → 81/16/24` | `z_doc: (B, 768) → 81/16/24` | `[v_t, v_b0, v_b1, v_chunk_gated, has_title]` (`4D+1 → D`) projected onto `𝕊^(D−1)` |
| **5a. Span Stage-1** | `BandedSpanHeadV7` | `(B, K, L, W)` + BIO `(B, K, L, 3)` | `(B, K, L, W)` + BIO `(B, K, L, 3)` | `gp_dim=64`, `W=12` (contract `max_span_width=14`), 1D RoPE + Zone Penalty |
| **5b. Span Stage-2** | `span_cls` / `span_assert` | `(N_cand, 1984) → 17 / 4` | `(N_cand, 3904) → 17 / 4` | `5D + 32(w_emb) + 32(zone10→32)`: `1984d` @ `384d`, `3904d` @ `768d` |
| **6a. Industry** | `industry_head` | `(B, 1536)` / Meta `(B, 2306) → 18` | `(B, 3072)` / Meta `(B, 4610) → 18` | `4D` text-only; `6D+2` with Dual-Field Masked Meta (`320 → 384` hidden) |
| **6b. Seniority** | `seniority_trunk` (`CORAL`) | `(B, 1536) → 256 → (1, 6, 5)` | `(B, 3072) → 256 → (1, 6, 5)` | `has_gate(1)` + `cls_head(6)` + `coral_w(1)+bias(5)` + 5x Multi-Sample Dropout |
| **6c. Manager & AI** | `mgr` & `ai` Heads | `(B, 1536) → 256 → 3 / 4` | `(B, 3072) → 256 → 3 / 4` | `ai_attn_pool` applies `−∞` mask on `NOISE` and `NEGATED` tokens |
| **6d. SecRole & Hyb** | `sec_proj` + `hybrid_gate` | `(B, 1152→384)` + `(B, 772→1)` | `(B, 2304→768)` + `(B, 1540→1)` | `sec: 3D→D→D` dot `w_l2`; `hyb: 2D+4 → 192 → 1` |
| **7. Quality Flag** | `QualityFlagHead` | `(B, 1542) → 256 → 3` | `(B, 3078) → 256 → 3` | `4D + 6 → 256 → 3`; `zone_logits.float().detach()` enforces zero gradient leak |

![Four Technical Mechanisms Deep Dive](figures/fig2_mechanisms_deep_dive.svg)

* **Figure 2 ([`fig2_mechanisms_deep_dive.svg`](figures/fig2_mechanisms_deep_dive.svg))**: Deep dive into the four core algorithmic mechanisms: **(A)** `SP-DyChunk` salience pruning & `1D ChunkRoPE`, **(B)** `O(K · L · W)` `BandedSpanHeadV7` & PU masking, **(C)** Spherical Role Prototypes & `OnlineSphericalEMeansOOT` orthogonal splitting, **(D)** Dual-Field Masked Meta & dynamic token corruption.

### 2.3 Mathematical Formulations of Core Modules

#### A. `SP-DyChunk` & `1D ChunkRoPE` Cross-Chunk Fusion ([`raw_chunker_v9.py`](../src/raw_chunker_v9.py), [`model_v9.py`](../src/model_v9.py))
Body paragraphs are merged up to `max_seg_chars = 550` with `WINDOW_OVERLAP_CHARS_V9 = 96` and each window prepends `query: [title] <title>` while tracking exact `(raw_char_start, raw_char_end)` character offsets (`L ≤ 384`). Window `0` is always retained; overflow segments beyond the window budget (`MAX_WINDOWS_V9_TRAIN = 6`, `MAX_WINDOWS_V9_INFER = 8`) are prioritized by a salience heuristic (base `1.0`, `+2.0` duty/requirement headers, `-1.5` company intro/benefits/EEO boilerplate, `+0.6` when `≥ 3` ASCII tech terms, `+0.5` certification/action verbs, floored at `0.05`).

For window `k ∈ {0, ..., K − 1}`, the chunk summary `x_k = 0.5 · h_{k,0} + 0.5 · v_{mean,k}` is processed by a 2-layer Pre-LN Transformer with `1D SinusoidalRoPE` applied to queries and keys along the chunk index axis `k` (fixed head dim `d_h = 64`), and fused back via a **zero-initialized** channel gate `g_ctx` (guaranteeing an exact identity mapping at step 0 for warm-starts):

![Cross-Chunk Gated Fusion Equation](equations/eq01_chunkrope_fusion.png)

#### B. Spherical Role Prototypes & `OnlineSphericalEMeansOOT` ([`model_v9.py`](../src/model_v9.py), [`train_v6.py`](../src/train_v6.py))
Document representation `z_doc ∈ 𝕊^(D−1)` is formed from `[v_title, v_body0, v_body1, v_chunk_gated, has_title]` (`4D + 1 → D`, L2-normalized), where `v_chunk_gated` down-weights boilerplate windows via `1 − p̄_NOISE,k`. Cosine similarities against `81` L2, `16` L1, and `24` OOT prototypes are scaled by learnable log-temperatures (initialized at `log 20` / `log 16`).

To prevent OOT prototype collapse across `M = 24` centroids, `OnlineSphericalEMeansOOT` assigns each OOT training sample to its nearest spherical prototype and updates it via cosine-annealed EMA (`α_max = 0.12`, `α_min = 0.015`). Every `revive_every = 50` steps, any prototype whose assignment count falls below `0.18 · N̄` (`dead_frac = 0.18`) is revived by orthogonally splitting the largest donor prototype `c_donor` along a random unit tangent vector `n_⊥`:

![Cosine-Annealed Spherical OOT EMA Update](equations/eq02_spherical_emeans_ema.png)

![Dead OOT Prototype Orthogonal Splitting](equations/eq03_orthogonal_split.png)

Primary role supervision combines Logit-Adjusted Hierarchical Cross-Entropy (`L1` weight `0.50`) + Sibling Margin (`0.35`, `m=0.18`) + Top-3 Hard-Confusion Margin (`0.50`, `m=0.20`) + Bidirectional OOT Margin (`0.55`, `m=0.16`) + Prototype Orthogonality Regularization (`0.08`).

#### C. Asymmetric PU Banded GlobalPointer ([`model_v7.py`](../src/model_v7.py))
Stage 1 restricts candidate spans to a band `w ∈ {0, ..., W − 1}` (`W=12`, reducing complexity from `O(K · L²)` to `O(K · L · W)`) using 1D RoPE bilinear scoring (`gp_dim=64`) minus a learnable, clamped (`[0.0, 5.0]`, init `1.5`) zone penalty on the `NOISE`/`NEGATED` log-odds difference. To eliminate the `36.2%` silver false-negative poisoning without suppressing recall, unlabeled lexicon-matched spans `U` are masked out of the negative set (`pu_ign`), while explicit negated/hard-negative spans `H_neg` receive an extra margin `δ_neg = 0.45`:

![Asymmetric PU Banded GlobalPointer Loss](equations/eq04_pu_globalpointer_loss.png)

Stage 2 classifies surviving proposals using `[h_s, h_e, h_mean, h_left6, h_right6, width_emb(32), zone_proj(10→32)]` (`5D + 64`) into `17` skill categories and `4` assertions (`required`, `preferred`, `mentioned`, `negated`).

#### D. Tier-1 Multi-Task Composite Loss, CORAL Seniority, Dual-Field Meta & `QualityFlagHead` ([`model_v95_tier1.py`](../src/model_v95_tier1.py))
Tier-1 branches follow a strict **read-only attention** rule (established after reverse feedback degraded Primary Role) using independent `_MultiQueryAttnPool(D, n_queries=2, hidden=128)` modules:

![Tier-1 Multi-Task Composite Loss](equations/eq05_tier1_composite_loss.png)

- **Seniority (`CORAL` + `has_gate` + 5x MS-Dropout)**: Combines a binary `has_gate` (`unspecified` vs specified) with 6-class CE and shared-weight CORAL cumulative logits (`coral_bias` initialized linearly from `1.2` to `-1.2` across 5 thresholds) and 5-fold Multi-Sample Dropout (`0.10..0.30`).
- **AI Adoption (`Focal` + `Soft Ordinal L1`)**: Uses inverse class weights `[1.0, 1.4, 2.0, 2.5]` with Focal `γ = 1.5` plus expected-rank `SmoothL1` (`0.15`), while `ai_attn_pool` applies a hard `−∞` mask to `NOISE`/`NEGATED` tokens.
- **Dual-Field Meta Dropout**: `company_name` and `industry_raw` are encoded by the shared backbone (`encode_short_text`, guarding empty inputs via `(attn > 0).sum(1) > 2`) and randomly masked during training with `co_drop_p=0.40`, `ind_raw_drop_p=0.45`, and `both_meta_drop_p=0.20`, forcing text fallback competence while leveraging real company/industry signals when present.
- **Gradient-Isolated `QualityFlagHead`**: Takes `[v_t, v_b, v_t*v_b, |v_t−v_b|, cos(v_t, v_b), has_title, log(1+|B|)/6, log(1+|T|)/4, f_duty+req, f_noise+neg]` (`4D + 6 → 256 → 3`) with **`zone_logits.float().detach()`** to isolate gradients from the 8 primary/Tier-1 heads, trained via a 6-sample dynamic corruption batch (`2` clean incl. Hybrid hard negatives + `2` cross-JD `title_body_mismatch` + `1` synthetic malformed/redirect/event + `1` real `flagged_train`, class weights `[1.0, 1.4, 1.8]`, label smoothing `0.03`).

#### E. Optimization Regime Theory: Symmetric `PCGrad` vs Clean-Data High-Plasticity ([`train_v8.py`](../src/train_v8.py))
In noisy silver-label dual-task training, conflicting encoder gradients between role classification (`g_r`) and noisy skill extraction (`g_s`) are resolved via unscaled FP32 symmetric projection:

![Symmetric Encoder-Only PCGrad Projection](equations/eq06_pcgrad_projection.png)

Empirically, removing `PCGrad` on noisy silver labels drops Skill F1 by `-3.05 pp` and CJK Recall by `-8.04 pp`. Conversely, once training transitions to **clean human-curated 9-head data**, `PCGrad` and low encoder LR over-constrain representation plasticity; disabling `PCGrad` in favor of **Stage-1 Head Warmup (`350–500` steps) + High-Plasticity Warm-Start (`enc_lr=2.2e-5`, `t1_lr=2.2e-4`) + `EMA (decay=0.996)`** (or full `768d` scratch training) unlocks both Tier-1 accuracy and `0.6447` Golden Skill F1.

#### F. Float64 Calibration & Outlier-Aware Per-Channel Mixed INT8 Quantization ([`role_calibration.py`](../src/role_calibration.py), [`export_onnx_v97.py`](../src/export_onnx_v97.py))
1. **Float64 Temperature Scaling**: Fitting `(T1, T2, α)` in FP32 suffers L-BFGS-B line-search underflow; switching to Float64 cuts ECE by **`-45.9%`** (`0.0401 → 0.0217`).
2. **Per-Channel Mixed INT8**: Transformer `FFN output.dense` layers across all 12 encoder blocks exhibit massive per-channel activation outliers, causing naive per-tensor dynamic INT8 (even with FP32 task heads) to suffer `3.973`–`3.992` max L2 logit drift and `-9.37 pp` CJK Recall collapse. Keeping **`FFN output.dense` and all task heads in FP32** while applying **`per_channel=True` (`reduce_range=True` for x86 AVX2)** to the remaining `MatMul`/`Gemm` ops plus `QuantizedWordEmbedding` (per-row `int8` + `float16` scale, shrinking the 250k vocabulary from `~384 MB` to `~97 MB`) slashes max logit drift by **`-78.0%`** (`3.973 → 0.873`) and preserves `99.3%`–`100%+` of FP32 task accuracy.

### 2.4 V11 Fast Production Architecture (`XDataUnifiedModelV11Fast` — `4.6×` Smaller, `3.5×–3.7×` Faster)

To cut Cloud Run CPU latency and container cold-start download cost without sacrificing V10.0's 9-head multi-task accuracy, **V11.0 (`Exp 15`, Arm 3 v9)** introduces six coupled architecture and export upgrades ([`model_v11_fast.py`](../src/model_v11_fast.py), [`raw_chunker_v11.py`](../src/raw_chunker_v11.py), [`vocab_pruner_v11.py`](../src/vocab_pruner_v11.py), [`export_onnx_v11.py`](../src/export_onnx_v11.py)):

1. **`6L + FFN-2048` Distilled Student with `OutlierClippedQAT`**: Halves the backbone depth (`12L → 6L`) and narrows the FFN (`3072 → 2048`) while inserting foldable `ffn_outlier_clip_val = 6.0` fake-quantization gates during distillation so **all 6 `FFN output.dense` projections** can be safely quantized to Per-Channel INT8 (zero FP32 encoder MatMuls remaining in ONNX).
2. **`250K → 50K` Pruned Bilingual Vocabulary (`vocab_pruner_v11.py`)**: Retains the top 50,000 Traditional Chinese, English, and technical subwords by corpus frequency, cutting `tokenizer.json` from `17.1 MB → 1.96 MB` (`-88.5%`) and `word_embeddings` by `~5×`.
3. **Sentence-Aligned Packing (`overlap=0`) & Native 2D Active-Window Collation (`raw_chunker_v11.py`)**: Splits JD bodies cleanly along sentence/newline/bullet boundaries without duplicating characters and flattens variable-length batches into `[N_active_windows, L_batch]` + `doc_ids` + `win_pos_ids`, eliminating the `28%–42%` empty padding windows of rectangular `[B, max_K, max_L]` batching.
4. **Decoupled 2-Layer `LightweightMetaEncoder` (`14.17 MB` INT8) with LRU Cache**: Fixes the V10.0 ONNX graph bug where the 12-layer encoder was traced 3× into one monolithic graph; `company_name` and `industry_raw` are encoded once by a standalone `2L/256d` INT8 encoder and cached in a thread-safe LRU cache (`4,096` entries, `47.6%` hit rate on live evaluation).
5. **`SharedMultiQueryAttnPool`**: Fuses the 5 separate Tier-1 multi-query attention pools (`ind`, `sen`, `mgr`, `ai`, `sec`) into a single batched projection matrix over `[N_win, L, total_q]`, minimizing kernel dispatch overhead on CPU.
6. **Frozen-Backbone `HybridSpanRefinerV11` + Dedicated `span_zone_head`**: To recover V10.0-grade verbatim skill span F1 while guaranteeing **bit-exact zero regression** on Role, Tier-1, and QualityFlag, the encoder and all doc-level heads are frozen during final refinement and a lightweight residual block (3 dilated depthwise Conv1d blocks `d = 1, 2, 4` with gated GLU + 1 layer `256d` multi-head self-attention + dedicated `span_zone_head`) refines `h_span` directly before `BandedSpanHeadV7`.

The resulting split INT8 ONNX bundle (`xdata_v11_main_int8.onnx` `117.6 MB` + `xdata_v11_meta_encoder_int8.onnx` `14.2 MB` + `span_heads.npz` `6.1 MB` + `tokenizer.json` `1.96 MB` + `acl_calibration.npz` `1.48 MB` + manifest) totals **`135.19 MB`** and is built reproducibly by [`src/build_v110_prod_bundle.py`](../src/build_v110_prod_bundle.py).
