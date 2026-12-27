# multitask-jd-understanding

**English** | [繁體中文](./README.zh-TW.md)

Training, statistical calibration, Zero-Gemini Active Continuous Learning (ACL), ablation benchmark suite, and Per-Channel Mixed INT8 ONNX export pipeline for the **XData Unified Bilingual Multi-Task Job Description Understanding Model** (`job-role-v4/v5`, `17` skill categories × `4` assertions, and Tier-1 attributes).

> **Repository Role & Artifact Policy**: Mirrored from `Xchange-Taiwan/xdata-model-training` as the primary research, documentation, and PR development workspace ([`tyllersun/multitask-jd-understanding`](https://github.com/tyllersun/multitask-jd-understanding)). Large weights (`*.pt`, `*.onnx`, `*.safetensors`), `.npz` calibration bundles, and raw/labeled datasets (`data/`, `*.jsonl`) are excluded via [`.gitignore`](.gitignore); Git tracks code, tests, ONNX I/O contracts, evaluation JSONs, and paper assets.

---

## Documentation Map (Where to Start)

| Reader Goal | Recommended Guide | Highlights |
|---|---|---|
| **Architecture & Math Theory** | [`docs/architecture.md`](docs/architecture.md) ([繁中](docs/architecture.zh-TW.md)) | 9-head joint outputs, `384d`/`768d` tensor traces, `SP-DyChunk` + `1D ChunkRoPE`, Spherical OOT `e-means`, PU Banded GlobalPointer, `PCGrad`, Mixed INT8 |
| **Zero-Gemini ACL & OSR** | [`docs/acl_and_osr.md`](docs/acl_and_osr.md) ([繁中](docs/acl_and_osr.zh-TW.md)) | Split Conformal (LAC) + Same-L1 hedging, 4D/7D OOF Hybrid OSR + KG Skill-PMI, Multi-View `P(L1 ∣ Industry)`, `KgCompanyResolver` & 8-Gate Flywheel |
| **Benchmarks & 837K Audit** | [`docs/benchmarks.md`](docs/benchmarks.md) ([繁中](docs/benchmarks.zh-TW.md)) | Cross-paradigm & 5-arm ablations, CJK sparsity diagnostics, Quantization Pareto, 8-method OSR, Tier-1 scaling, V5 93-class & 837K full-corpus audit |
| **Data Evolution & Taxonomy** | [`docs/data_and_taxonomy.md`](docs/data_and_taxonomy.md) ([繁中](docs/data_and_taxonomy.zh-TW.md)) | `Silver Bootstrap → 149.1K Clean V5 Corpus`, 5-layer zero-leakage governance, 3 annotation rules, full `16` L1 / `81→93` L2 taxonomy & `17` skill categories |
| **Core Model & Export Code** | [`src/README.md`](src/README.md) | Flagship V11.0 Fast (`src/model_v11_fast.py`, `src/export_onnx_v11.py`, `src/build_v110_prod_bundle.py`) & V9.5–V10.0 (`src/model_v95_tier1.py`, `src/export_onnx_v97.py`) |
| **Experiments & Evaluation** | [`experiments/README.md`](experiments/README.md) | Zero-leakage ablation runners (`experiments/benchmark_study/`), Golden 300 scoring (`experiments/golden_eval/`), Kaggle kernels, v1–v8 reports |

---

## Performance Benchmarks at a Glance

![Key Performance Benchmarks by Concrete Upgrade](docs/figures/fig0a_hero_performance_overview.png)

![Cross-Paradigm Parameter Efficiency & Multi-Task Attribute Scaling](docs/figures/fig0b_milestone_multitask_bars.png)

| Capability | Evaluation Scope & Setup | Verified Result |
|---|---|---|
| **Primary Job Role (`L2` / `CLEAR`)** | `Tier1_Test (1,633)` / `Golden (300)` (`105K Wave 4`, 81-cls / `95K`, 768d) | **`0.8834`** (`MF1 0.8143`, `L1 0.9280`) / **`0.8419`–`0.8454`** (`CLEAR 0.9402`) |
| **V5 93-Class Taxonomy Expansion** | `v5_new12_test (648)` / V4-masked `Tier1_Test (400)` (`145K Wave 5`, Exp 14) | New-12 **`87.77%`** MF1 (`81.05%` Acc), OOT Rec **`95.00%`**, AUROC **`0.9697`**; V4-masked **`0.8725`** |
| **Production INT8 ONNX Bundle** | `Tier1_Test (1,633)` / `Golden (300)` (75K Neural AL, 768d Mixed INT8) | **`0.8728`** (`6` wins vs `0` for `title_rule` on 7 conflicts) / **`0.8247`** (`CLEAR 0.9348`) |
| **Split Conformal Singleton (`local_accept`)** | `Tier1_Test (1,633)`, `α = 0.08` (75K / 95K ACL calibration) | **`76.6%`–`77.46%`** coverage at **`94.52%`–`94.96%`** accuracy |
| **Hierarchical L1 Hedging (`local_accept_l1_only`)** | `Tier1_Test`, `2 ≤ \|C_α(x)\| ≤ 3` sharing same L1 | **`98.0%`–`98.58%`** L1 accuracy (`152` / `143` hedged rows) |
| **Hybrid OSR (Open-Set OOT Detection)** | `dev` / `Tier1_Test` / `Golden (300)` (75K INT8 ACL) | AUROC **`0.9987`** / **`0.9591`** (`Rec@95%Ret 85.7%`) / **`0.9145`** (`Rec@95%Ret 66.7%`, 3.0x vs native) |
| **7D KG Skill-PMI OSR Calibration** | `Wave 4 (9,940)` 5-fold GroupKFold | In-Tax FPR at `@98%` OOT recall **`27.37% → 23.04%`** (`-4.33 pp`) |
| **Verbatim Skill Span Extraction** | `Golden (300)` body skills (`145K V5` / `95K` / `75K` vs lexicon) | **`64.58%`** (`69.32%` Relaxed) / **`64.47%`** / `63.89%` INT8 vs `19.53%` lexicon; **`0%`** hallucination |
| **Full-Corpus 837K Production Re-Tagging** | `837,573` DB JDs (`811,572` unique scopes, V9.9 → V10.0 93-cls) | OOT cut **`8.46% → 5.60%`** (`-23,918` OOT, `-33.8%` rel); 12 new V5 roles capture **`32,968`** JDs (**`97.10%`** Skill cov) |
| **Tier-1 Attributes (`Industry` / `Sen` / `Mgr` / `AI`)** | `Tier1_Test (1,633)` (768d Backbone & 95K Gap Closure) | Ind **`0.6969 / 0.6724 MF1`**, Sen **`0.7297`**, Mgr **`0.7205`**, AI Cal **`0.8021`** |
| **QualityFlag Anomaly Detection** | `20` real unseen + `1,633` clean (`384d` / `75K 768d`) | Real AUROC **`0.9617`** (`R@FPR1% 75.0%`) / **`0.9528`** (`R@FPR2% 75.0%`); Synth **`0.9684`** |
| **Per-Channel Mixed INT8 Quantization** | `384d` (`137.8 MB`) / `768d` (`602.7` & `602.46 MB`) | **`-78.0%`** max L2 logit drift (`3.973 → 0.873`); `1.245x` CPU speedup (`0.855` vs `0.850` FP32) |
| **Parameter & Inference Efficiency** | Dynamic-Chunk Single Encoder (`121.4M`) vs Dual `XLM-R-base` (`556M`) | Beats `556M` dual models on Role MF1 (`0.8974` vs `0.8744`) & Skill F1 at **`-39.6%`** T4 latency |
| **V11.3 P2 Production INT8 Bundle (`wsp-surgery` + Wave 9)** | `8L + FFN 2048` selective FP32 (`5/43`) + `2L/256d` Meta (`16.23 MB`) + frozen P2 + **4D OSR** ([`v11.3-arm7-wsp-opt-p2`](https://github.com/tyllersun/multitask-jd-understanding/releases/tag/v11.3-arm7-wsp-opt-p2)) | **`183.03 MB`** (`161.58 MiB` gzip); `tier1` Manager **`0.6893`** (`+8.21 pp`), OSR AUROC **`0.9480`**, Conf70 L2 **`0.9495`**; `qf_eval` R@2%FPR **`0.65`** (`+20 pp`); record `sea_eval` across all metrics (L2 **`0.6957`**, Skill Strict **`0.5872`**); `golden_300` L2 MF1 **`0.7883`**, `ex_all_983_fp` **`125`** (`-32%` vs V11.0) |
| **V11.0 Fast Production INT8 Bundle (Exp 15)** | `6L + FFN 2048 Outlier-QAT + 50K Vocab + HybridSpanRefinerV11` ([`v11.0-arm3-v9`](https://github.com/tyllersun/multitask-jd-understanding/releases/tag/v11.0-arm3-v9)) | **`135.19 MB`** (**`4.6×` smaller** vs V10.0); CPU **`68.26 ms/doc`** mix / **`230.35 ms/doc`** long (**`3.52×–3.73×` faster**); `Tier-1 L2 0.8356`, `Golden L2 0.7904`, `Skill Strict/Rel 0.5947/0.6810`, `neg_leak=0`, `QF AUROC 0.9661`, `dev OSR AUROC 0.9467` |
| **V11.0 53.8K Production Backfill Audit** | `53,866` pending JDs (`52,277` unique scopes, T4 FP16 in `600.5s`, `87.1 scopes/s`) | **`100.0%`** verbatim, **`98.41%`** full-body skill cov (`11.82` avg), **`97.10%`** `local_accept`, **`2.75%`** OOT, **`0.15%`** quarantine, **`0`** validation errors |

---

## System Architecture at a Glance

![XData End-to-End Multi-Task System Architecture](docs/figures/fig1_v96_architecture.svg)

`XDataUnifiedModelV95` ([`src/model_v95_tier1.py`](src/model_v95_tier1.py)) encodes a raw job posting once (`384d` `multilingual-e5-small` or `768d` `multilingual-e5-base`) with `SP-DyChunk` + `1D ChunkRoPE` and emits **9 structured prediction heads** (Zone Salience, Primary L1/L2/OOT Role, Verbatim Skill Spans, Industry, Seniority, Manager, AI Adoption, Secondary Role + Hybrid Gate, and gradient-isolated QualityFlag). See [`docs/architecture.md`](docs/architecture.md) for complete tensor traces and equations.

---

## Problem-to-Method Master Matrix

In large-scale Traditional Chinese and cross-lingual recruitment pipelines, replacing expensive frontier LLM API calls (`USD 428–960` per 820k-JD scan at `350–900 ms`) with a single lightweight local encoder requires solving 14 concrete bottlenecks:

| # | Concrete Failure Mode / Bottleneck | Method Introduced | Core Mechanism & Theory | Quantified Impact |
|---:|---|---|---|---|
| **1** | **512-token truncation cliff** drops skills in ultra-long JDs (`4.07%` ASCII misses in fixed 4-window packing) | **`SP-DyChunk`** ([`src/raw_chunker_v9.py`](src/raw_chunker_v9.py)) | Salience-scored segment packing (`K_train ≤ 6`, `K_infer ≤ 8`, `L ≤ 384`, `96`-char overlap, exact char offsets) | Truncation misses **`-98.9%`** (`62 → 0` ASCII); T4 latency **`-39.6%`** (`13.14 → 7.94 ms/doc`) |
| **2** | **Permutation-symmetric chunk fusion** blends boilerplate/benefits into job duties | **`1D ChunkRoPE` + Zero-Init Gate** ([`src/model_v9.py`](src/model_v9.py)) | 2-layer Pre-LN Cross-Chunk Transformer with parameter-free `1D SinusoidalRoPE` along window axis + `tanh(g_ctx)` | Role Macro-F1 **`+0.56 pp`** (`87.74% → 88.30%`), Ultra-Long Skill R **`58.57%`** (`+3.25 pp`) |
| **3** | **Benefits/boilerplate & negated clauses** pollute role pooling and skill span scores | **`LatentZoneSalienceHead` + `ZoneGatedRoleHeadV9`** | 5-zone token salience (`NOISE, NEGATED, REQ, DUTIES, SOFT`), `1 − p_NOISE` log-gating, and clamped `invalid_zone_pen` | OOT recall restored **`51.22% → 60.98%`** in controlled ablation; negated leak **`1/11`–`2/11`** |
| **4** | **81-class long-tail imbalance, sibling confusion & dead OOT prototypes** | **Spherical Prototypes + `OnlineSphericalEMeansOOT`** | Logit Adjustment + Sibling/Top-3 Hard Margins + cosine-annealed spherical EMA + orthogonal dead-prototype splitting (`dead_frac=0.18`) | Prevents prototype collapse; drives rare/New-18 role L2 to **`94.96%`** |
| **5** | **BIO collapse on CJK skills** (`0.0005` R), `O(L²)` memory, and **`36.2%` silver false-negative poisoning** | **Two-Stage Banded PU GlobalPointer** ([`src/model_v7.py`](src/model_v7.py)) | Linear-memory `O(K · L · W)` (`W=12/14`) RoPE bilinear proposal + ZLPR/Circle Loss with PU lexicon ignore mask + hard-neg margin `0.45` | Golden Skill F1 **`31.46% → 64.47%`**, **`0.00%`** verbatim hallucination |
| **6** | **Silver-label gradient interference** vs **clean 8-task plasticity lock-in** | **Regime-Aware Optimization: `PCGrad` vs High-Plasticity Warm-Start** | Encoder-only symmetric `PCGrad` on noisy silver labels; disabled on clean 9-head labels in favor of Head Warmup + `enc_lr=2.2e-5` + EMA `0.996` | Silver `-PCGrad` loses `-8.04 pp` CJK R; High-Plasticity Warm-Start hits Golden Skill **`0.6090`** |
| **7** | **Flat heads fail Tier-1 attributes**, reverse feedback hurts Role, and **`384d` capacity ceiling** | **Read-Only Multi-Query Attention (`384d`/`768d`) + Dual-Field Meta** ([`src/model_v95_tier1.py`](src/model_v95_tier1.py)) | Task-specific `_MultiQueryAttnPool`, CORAL Seniority, Focal+Ordinal AI, Secondary+Hybrid Gate, `e5-base 768d`, Meta Dropout (`0.40/0.45/0.20`) | `768d` scaling lifts Ind MF1 **`+13.68 pp`** (`0.6724`), Sen **`0.7297`**, Mgr **`0.7164`**, Text-Only Ind **`+3.20 pp`** |
| **8** | **Crawler title-body mismatches (`77.1%`)**, malformed JDs (`22.9%`), and **annotation density drift** | **`QualityFlagHead` + Surgical Loss Masks** ([`src/model_v95_tier1.py`](src/model_v95_tier1.py)) | Explicit `zone_logits.detach()` gradient firewall + 6-sample dynamic token corruption + `sen/mgr/skill_pos` per-head masks | Real QF AUROC **`0.9617`** (`384d`) / **`0.9528`** (`75K 768d`); Synth **`0.9684`** |
| **9** | **FP32 L-BFGS-B underflow** freezes hierarchical temperature optimization (`ECE=0.0401`) | **Float64 Hierarchical Calibration** ([`src/role_calibration.py`](src/role_calibration.py)) | Float64 L-BFGS-B fitting `(T1, T2, α)` on `dev` without underflowing softmax gradients | ECE cut **`-45.9%`** (`0.0401 → 0.0217`) with zero retraining |
| **10** | **`39.4%` zero-shot CJK skills** & `31.0%` conservative sub-threshold band `[-1.50, -0.45)` | **Script-Aware Dual Threshold Decoding** | Separate `dev`-calibrated logits thresholds `(thr_ascii, thr_cjk)` compensating CJK score under-calibration | Golden CJK Strict F1 **`+3.75 pp`** (`+4.98 pp` CJK R, `+10.80 pp` MEP F1) without retraining |
| **11** | **Per-channel outliers in 12-layer `FFN output.dense`** break naive INT8 (`3.973` drift, `-9.37 pp` CJK R) | **Per-Channel Mixed INT8 + `QuantizedWordEmbedding`** ([`src/export_onnx_v97.py`](src/export_onnx_v97.py)) | `per_channel=True` + x86 `reduce_range=True`, keeping `FFN output.dense` & heads in FP32, and per-row INT8+FP16 embeddings | Max L2 drift **`-78.0%`** (`3.973 → 0.873`); Role MF1 **`88.87%`** (> FP32); **`1.245x`** CPU speedup |
| **12** | **Zero-Gemini deployment needs bounded-error local routing** | **Split Conformal Prediction (LAC) + Same-L1 Hedging** ([`src/build_v97_acl_calibration.py`](src/build_v97_acl_calibration.py)) | Finite-sample quantile `q̂_{1−α}` on joint calibrated L1/L2 probabilities; Singleton accept vs same-L1 set hedge | **`76.6%`–`77.46%`** Singleton coverage at **`94.52%`–`94.96%`** acc; **`98.0%`–`98.58%`** Same-L1 acc |
| **13** | **Overconfident `p_oot`**, collapsed OOT prototypes, and in-sample Mahalanobis leakage | **OOF Hybrid OSR (4D / 7D KG Skill-PMI)** ([`src/build_v97_acl_calibration.py`](src/build_v97_acl_calibration.py)) | `0.75` collapsed-prototype filter + 5-fold stratified OOF Ledoit-Wolf Mahalanobis + Energy + Spherical Margin + `p_oot` (+ optional 7D Skill-PMI) via `coef ≥ 0` logistic fusion | Golden OOT `Rec@95%Ret` **3.0x** (`22.2% → 66.7%`); 7D Skill-PMI cuts `@98%` FPR **`-4.33 pp`** |
| **14** | **Cross-source company/group leaks (`13.26%`/`17.16%`)**, silver poisoning & forgetting | **KG-Guarded Active Learning Flywheel** ([`src/active_learning/flywheel_sampler.py`](src/active_learning/flywheel_sampler.py)) | 5-signal AL score + 64-bit SimHash + `KgCompanyResolver` entity/group holdout guard + Silver-Poison Guard + 70/30 Replay + 8-Gate Promotion | `15%` AL budget hits `99%` full-pool F1; `50%` beats `100%` noisy pool (`0.9116` vs `0.9097`) |
| **15** | **12L CPU latency & 627 MB bundle bottleneck** in zero-Gemini Cloud Run daily inference | **V11 Fast Split-Graph Compression + Frozen-Backbone Span Refiner** ([`src/model_v11_fast.py`](src/model_v11_fast.py), [`src/export_onnx_v11.py`](src/export_onnx_v11.py)) | `6L FFN-2048` + `OutlierClippedQAT` + `50K` pruned vocab + decoupled `2L` meta encoder (LRU cached) + `overlap=0` 2D active-window packing + `HybridSpanRefinerV11` (`d=1,2,4` dilated conv + `256d` MHSA) & dedicated `span_zone_head` | **`135.19 MB`** (**`4.6×` smaller**), CPU **`3.52×–3.73×` faster** (`68.26 ms` mix), zero regression on Role/Tier-1/QF, `dev OSR AUROC 0.9467` |

---

## Repository Structure

```text
multitask-jd-understanding/
├── README.md / README.zh-TW.md      # Concise bilingual entry guides & benchmark summary
├── docs/                            # Technical chapters (EN / 繁中), figures & equation PNGs
│   ├── architecture(.zh-TW).md      #   9-head model, tensor traces & math derivations
│   ├── acl_and_osr(.zh-TW).md       #   Split Conformal, 4D/7D Hybrid OSR & 8-Gate Flywheel
│   ├── benchmarks(.zh-TW).md        #   Ablations, diagnostics, V5 93-class & 837K audit
│   ├── data_and_taxonomy(.zh-TW).md #   149.1K data evolution, zero-leakage & V4→V5 taxonomy
│   ├── figures/ & equations/        #   Paper SVG/PNG diagrams & mobile-safe LaTeX PNGs
├── src/                             # Core model, chunker, calibration & ONNX export code
│   ├── model_v11_fast.py            #   ★ Flagship V11.0 6L FFN-2048 + HybridSpanRefinerV11
│   ├── raw_chunker_v11.py           #   ★ Sentence-aligned (overlap=0) 2D active-window packer
│   ├── vocab_pruner_v11.py          #   ★ 250K → 50K frequency/domain vocabulary pruner
│   ├── export_onnx_v11.py           #   ★ Split meta + main INT8 ONNX exporter (no dup encoder)
│   ├── build_v110_prod_bundle.py    #   ★ Reproducible V110 span_heads + dev ACL calibrator
│   ├── model_v95_tier1.py           #   V9.5–V10.0 9-head unified teacher model (384d/768d)
│   ├── raw_chunker_v9.py / model_v9.py # SP-DyChunk + 1D ChunkRoPE + ZoneGatedRoleHeadV9
│   ├── export_onnx_v97.py           #   Per-Channel Mixed INT8 + V5 CLI + embedded ACL
│   ├── build_v97_acl_calibration.py #   Conformal LAC + OOF Hybrid OSR + Multi-View ACL
│   ├── active_learning/             #   KgCompanyResolver + 5-signal AL + 8-Gate verifier
│   └── ...                          #   Foundational V7/V8 models, trainers, inference, QAT
├── experiments/                     # Benchmarks, Golden 300 eval, Kaggle runners & v1-v8 logs
│   ├── benchmark_study/             #   Ablation scripts & verified JSON reports (Exp 1–15)
│   ├── golden_eval/                 #   Golden 300 blind extraction, IAA & scoring
│   ├── kaggle/                      #   Self-contained Kaggle T4 training/ablation runners
│   └── checkpoints_history/         #   Historical v1–v8 calibration & metrics JSON reports
├── scripts/                         # Data curation, dataset building, shadow & GCS backfill
├── legacy/                          # Superseded v2–v8 scripts preserved for reproducibility
├── config/                          # config/onnx_io_contract.json (16-tensor ONNX contract)
├── tests/                           # Unit, calibration, KG ACL, and ONNX contract tests
├── tools/                           # generate_readme_assets.py & pr_test_receipt.py
└── .github/ & cloudbuild-pr.yaml    # CI workflows (compileall, ruff F821, unittest)
```

---

## Pretrained Model Releases

- **V11.3 P2 INT8 ONNX Bundle (`v11.3-arm7-wsp-opt-p2`, current production, `183.03 MB`)**: Download `xdata-unified-v113-onnx-bundle.tar.gz` + `SHA256SUMS.txt` from [GitHub Releases (`v11.3-arm7-wsp-opt-p2`)](https://github.com/tyllersun/multitask-jd-understanding/releases/tag/v11.3-arm7-wsp-opt-p2). Full bilingual release notes and cross-version comparison table: [`docs/releases/v11.3-arm7-wsp-opt-p2.md`](docs/releases/v11.3-arm7-wsp-opt-p2.md).
- **V11.0 Fast INT8 ONNX Bundle (`v11.0-arm3-v9`, previous production, `135.19 MB`)**: Download `xdata-unified-v110-onnx-bundle.tar.gz` + `SHA256SUMS.txt` from [GitHub Releases (`v11.0-arm3-v9`)](https://github.com/tyllersun/multitask-jd-understanding/releases/tag/v11.0-arm3-v9). Contains `xdata_v11_main_int8.onnx`, `xdata_v11_meta_encoder_int8.onnx`, `span_heads.npz`, `tokenizer.json` (50K pruned), `acl_calibration.npz`, `model_manifest.json`, and `acl_calibration_summary.json`.

---

## Quickstart CLI & Verification

```bash
# 1a. Build & calibrate V11.0 Fast production INT8 ONNX bundle
python3 src/build_v110_prod_bundle.py \
  --arm3-dir path/to/arm3_6l_ffn2048_qat \
  --v100-manifest path/to/v100_model_manifest.json \
  --dev-jsonl path/to/v101_wave6_full_splits.jsonl \
  --out-dir v110_onnx_bundle \
  --threads 4

# 1b. Export legacy V9.7–V10.0 12L Per-Channel Mixed INT8 ONNX + ACL bundle
export XDATA_PIPELINES_ROOT=/path/to/xdata-pipelines
export PYTHONPATH=/path/to/xdata-pipelines:src:.
python3 src/export_onnx_v97.py \
  --ckpt path/to/xdata_v95_m11c_v97_e5base_75k_wave2_v2.pt \
  --report-json path/to/m11c_v97_e5base_75k_wave2_v2_report.json \
  --arch m5_base_native \
  --backbone intfloat/multilingual-e5-base \
  --out-dir onnx_bundle_v97_exp11c \
  --dev-splits-jsonl path/to/v97_wave2_v2_full_splits_enriched_local.jsonl \
  --acl-threads 4

# 2. Regenerate README performance charts & equation PNGs
python3 tools/generate_readme_assets.py

# 3. Local static, unit, and ONNX I/O contract checks
python3 -m compileall -q src scripts legacy experiments tools tests
ruff check --select F821 src scripts legacy experiments tools tests
PYTHONPATH=src:experiments python3 -m unittest discover -s tests -v
python3 -m unittest discover -s tests -p "test_onnx_io_contract.py" -v
```

See [`.github/workflows/checks.yml`](.github/workflows/checks.yml), [`cloudbuild-pr.yaml`](cloudbuild-pr.yaml), [`config/onnx_io_contract.json`](config/onnx_io_contract.json), and [`tools/pr_test_receipt.py`](tools/pr_test_receipt.py) for CI and contract enforcement details.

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
