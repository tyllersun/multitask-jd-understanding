[← Back to README](../README.md) · **English** | [繁體中文](./benchmarks.zh-TW.md)

**Chapters**: [Architecture & Mathematical Theory](./architecture.md) · [Zero-Gemini ACL, Hybrid OSR & Flywheel](./acl_and_osr.md) · **Empirical Benchmarks & Ablations** · [Data Curation & V4→V5 Taxonomy](./data_and_taxonomy.md)

---

# Empirical Benchmarks & Ablation Studies

> All benchmarks enforce **strict company-level disjoint splits + 5-band 64-bit SimHash deduplication** (`roles_v8.jsonl`: `22,590` rows, `2,135` unseen-company test JDs; `bodies_v8.jsonl`: `22,644` rows, `1,997` unseen-company test JDs with `54.2%` CJK coverage; `Tier1_Test`: `1,633` unseen-company JDs; `Golden 300`: `300` human blind JDs with `2,255` annotated skill spans).

### 4.1 Architectural Evolution by Concrete Change

| Milestone (Concrete Upgrade) | Bottleneck Diagnosed | Architectural & Algorithmic Solution | Key Empirical Gain |
|---|---|---|---|
| **Condensed Dual-Head + Spherical OOT** | TF-IDF & 1-window BERT fail on long JDs, OOT, and free-text skills | Condensed dual-head distillation + Spherical `e-means` OOT (`M=24`) | Established spherical role space & dynamic OOT prototypes |
| **Raw `4×384` Multi-Window + Banded GP** | Text condenser fragile; BIO / dense GP fail multi-window | Direct multi-window `4×384` + `LatentZoneSalienceHead` + `O(K·L·W)` `BandedSpanHeadV7` | `100%` exact char-offset span recovery + linear memory |
| **81-Role Taxonomy + PCGrad + F64 Calib** | Negative transfer (`-PCGrad`); FP32 L-BFGS-B underflow | Symmetric encoder-only `PCGrad` + PU mask + Float64 calibration + `USD 4.67` silver expansion | Role MF1 `0.8875`, Skill F1 `0.4844`, ECE **`-45.9%`** (`0.0401 → 0.0217`) |
| **`SP-DyChunk` + `1D ChunkRoPE` + Zone-Gate** | `K≤4` drops `4.07%` long-JD skills; unordered chunk fusion | `SP-DyChunk` (`K_tr≤6, K_ev≤8`) + 2L `1D ChunkRoPE` + `ZoneGatedRoleHeadV9` | Truncation misses **`-98.9%`**; Role MF1 **`0.8974`** (> `556M` XLM-R); latency **`-39.6%`** |
| **Read-Only 9-Head + Dual-Field Meta** | Flat heads fail Tier-1; feedback hurts Role; PCGrad locks plasticity | Read-only `_MultiQueryAttnPool` + CORAL + High-Plasticity Warm-Start + EMA + Masked Meta | Golden Skill **`0.6090`**, HYBRID **`67.96%`**, Industry **`+9.26 pp MF1`** |
| **`QualityFlagHead` + `768d` Backbone** | `77.1%` crawler mismatches; sparse drift; `384d` capacity ceiling | `QualityFlagHead` (`.detach()` + 6-sample corruption) + Surgical masks + `e5-base 768d` | `768d`: Ind MF1 **`0.6724`**, Sen **`0.7297`**, Mgr **`0.7164`**, G300 HYB **`0.6893`**; `384d` QF AUROC **`0.9617`** |
| **75K Neural AL + Zero-Gemini ACL + Mixed INT8** | Zero-Gemini deployment & `75K` active learning scale-up | Split Conformal (LAC) + OOF Hybrid OSR + `P(L1 ∣ Ind)` + Per-Channel Mixed INT8 (`602.7 MB`) | `Tier1_Test` L2 **`0.8728`**, Conformal `76.6%@94.96%`, Golden OSR **`0.9145`**, Body Skill **`63.89%`** |
| **95K Multi-Source Gap Closure + 7D KG OSR** | EN non-104 ultra-long, weak CJK skills, AI integrator & KG alias leaks | `94,760` train + `reduce_range=True` INT8 (`602.46 MB`) + `KgCompanyResolver` + 7D Skill-PMI OSR | `Tier1_Test` L2 **`0.8747`** (`MF1 0.8027`), Golden L2 **`0.8454`** (`CLEAR 0.9402`), Skill **`64.47%`**, AI Cal **`0.8021`** |

### 4.2 Cross-Paradigm Benchmark & Controlled 5-Arm Dynamic-Chunk Ablation

![Cross-Paradigm & Controlled 5-Arm Dynamic-Chunk Ablation](figures/fig3_evolution_and_fair_v9_ablation.png)

* **Figure 3 ([`fig3_evolution_and_fair_v9_ablation.png`](figures/fig3_evolution_and_fair_v9_ablation.png))**: **(a)** Cross-paradigm parameter-efficiency and latency comparison (`121.4M` dynamic-chunk encoder vs `556M` dual `XLM-R-base`); **(b)** Controlled `3,500`-step 5-arm ablation isolating each architectural delta.

#### Cross-Paradigm & Core Removal Ablations ([`run_kaggle_ablation_suite.py`](../experiments/benchmark_study/run_kaggle_ablation_suite.py), Test `2,135` Role / `1,997` Skill)

| Model / Ablation Variant | Architecture | Params | Role L1 | Role L2 | Role MF1 | New-18 Acc | Ultra-Long L2 | OOT Rec (Ret) | Skill F1 | ASCII R | CJK R | Ultra-Long Skill F1 | Latency / Cost |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Lexicon & TF-IDF Baseline** | TF-IDF+LogReg / Lexicon | 0M | 0.9099 | 0.8753 | 0.8530 | 0.8859 | — | 0.8049 (0.7876) | 0.3243 | 0.6999 | 0.2423 | — | 0.044–10.1 ms CPU / `USD 0` |
| **1-Win Linear / BIO Baseline** | `E5-small` 1-Win Linear / 35-Tag BIO | 117.7M | 0.9089 | 0.8417 | 0.7019 | 0.8833 | 0.8453 | 0.6707 (0.6342) | 0.0727 | 0.1072 | 0.0005 | — | 3.18–3.63 ms T4 / `USD 0` |
| **Dual `XLM-R-base` Baseline** | `XLM-R-base` 1-Win (2 separate models) | 278.1M (556M) | **0.9391** | **0.9065** | 0.8744 | 0.9284 | 0.9245 | **0.8293** (0.8587) | 0.4064 | 0.4995 | 0.2399 | — | 7.01–7.47 ms T4 (2.2x) / `USD 0` |
| **4-Win Pre-Expansion** | Unified `K≤4` (before silver expansion) | 119.7M | 0.9216 | 0.8816 | 0.8770 | 0.8939 | 0.9019 | 0.6341 (**0.9562**) | 0.4269 | 0.6695 | 0.1355 | 0.5591 | 13.14–13.91 ms T4 / `USD 0` |
| **Abl: Drop `PCGrad`** | 4-Win without PCGrad (3k steps) | 119.7M | 0.9216 | 0.8850 | 0.8807 | 0.9204 | 0.9132 | 0.5732 (0.9347) | 0.4539 | 0.6744 | 0.2070 | 0.5485 | 13.13–13.94 ms T4 / `USD 0` |
| **Abl: Force Single Window (`K=1`)** | Forced single window 384 tok | 119.7M | 0.9260 | 0.8802 | 0.8750 | 0.9284 | 0.8755 | 0.6707 (0.9299) | 0.3442 | 0.3853 | 0.1744 | **0.1822** (`R=0.1109`) | 3.88–5.36 ms T4 / `USD 0` |
| **Abl: Freeze FP32 Calib** | Frozen `t1=t2=1.0, a=0.45` (`ECE=0.0401`) | 119.7M | 0.9279 | 0.8899 | 0.8826 | 0.9363 | 0.9132 | 0.5122 (0.9518) | — | — | — | — | FP32 Unified / `USD 0` |
| **4-Win + Silver Expansion + F64** | `K≤4` + PCGrad + `USD 4.67` data + F64 (`ECE=0.0217`) | **119.7M** | 0.9269 | 0.8899 | 0.8875 | 0.9310 | 0.9170 | 0.5000 (0.9537) | **0.4844** (`-0.45`) | 0.7242 | **0.2874** | 0.5535 (`R=0.5888`) | 13.1–13.9 ms T4 / `USD 0` |
| **Legacy Per-Tensor INT8** | Naive Per-Tensor dynamic INT8 (`115.2 MB`) | 119.7M | 0.9226 | 0.8782 | 0.8730 | 0.9125 | — | 0.5000 (0.9508) | 0.4411 | 0.6466 | 0.1872 | — | **10.67 ms p50 CPU** / `USD 0` |
| **`SP-DyChunk` + `ChunkRoPE` + ZoneGate** | **Dynamic-`K≤8` + `ChunkRoPE` + Zone-Gate** | **121.4M** | 0.9274 | 0.8958 | **0.8974** | **0.9496** | **0.9283** | 0.5732 (0.9191) | 0.4782 (`-0.45`) | **0.7441** | 0.2756 | **0.5630** (`R=0.6195`) | **7.94 / 9.16 ms T4 (-39.6%)** / `USD 0` |
| **Frontier LLM Teacher** | `gemini-decision-1` / `flash-lite` | Frontier | Ref | Ref | Ref | Ref | Ref | Ref | Ref | Ref | Ref | Ref | 350–900 ms / `USD 428–960` |

#### Controlled 5-Arm Dynamic-Chunk Ablation ([`run_fair_v9_ablation.py`](../experiments/benchmark_study/run_fair_v9_ablation.py), `3,500` steps from scratch, seed `2028`)

| Incremental Architectural Step | Params | Avg/Max Win | Role L1 | Role L2 | **Macro-F1** | **New-18 L2** | Ultra-Long L2 | **OOT Rec (Ret)** | **NLL / ECE** | Skill F1 (`-0.35`) | ASCII R (`-0.35`) | **Ultra-Long Skill F1 (R)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1. Fixed 4-Win Control (`K≤4`, 1L fusion)** | 119.65M | 1.56 / 4 | 92.40% | **88.80%** | 87.85% | 92.84% | 91.32% | **60.98%** (92.6%) | 0.5606 / 0.0165 | 46.87% | 70.01% | 55.02% (55.32%) |
| **2. + `SP-DyChunk` (`K_tr=6/K_ev=8`)** | 119.65M | 1.60 / 8 | 92.55% | 88.70% | 87.71% | 93.10% | 91.32% | 47.56% (**96.4%**) | **0.4898 / 0.0148** | 46.96% | 71.58% | 55.57% (57.48%) |
| **3. + 2L Pre-LN Fusion *(no `ChunkRoPE`)*** | 121.42M | 1.60 / 8 | 92.30% | 88.50% | 87.74% | 94.16% | 91.32% | 56.10% (94.0%) | 0.5371 / 0.0280 | 46.91% | 71.68% | **55.81%** (57.71%) |
| **4. + `1D ChunkRoPE` (Positional Order)** | 121.42M | 1.60 / 8 | 92.55% | **88.80%** | 88.30% | **94.43%** | **91.70%** | 51.22% (94.8%) | 0.5258 / 0.0195 | **46.97%** | 71.74% | 54.97% (**58.57%**) |
| **5. + Zone-Gated Chunk Pooling (Full)** | 121.42M | 1.60 / 8 | **92.84%** | 88.70% | **88.59%** | **94.43%** | **91.70%** | **60.98%** (93.4%) | 0.5272 / 0.0180 | **46.97%** | **71.86%** | 55.66% (57.39%) |

### 4.3 Zero-Retrain Diagnostics: CJK Sparsity, Mixed-Precision Outlier Quantization & 8-Method OSR

![Zero-Retrain Diagnostics: CJK Sparsity, Quantization Pareto, and OSR](figures/fig4_cjk_quant_osr_diagnostics.png)

* **Figure 4 ([`fig4_cjk_quant_osr_diagnostics.png`](figures/fig4_cjk_quant_osr_diagnostics.png))**: **(a)** CJK zero-shot sparsity (`39.4%` unseen test skills) & sub-threshold miss buckets; **(b)** Quantization latency–drift–accuracy Pareto frontier; **(c)** 8-method OSR comparison.

#### 5-Bucket CJK Skill Miss Diagnostics ([`run_cjk_skill_diagnostic.py`](../experiments/benchmark_study/run_cjk_skill_diagnostic.py))

| Miss Failure Bucket | Fixed 4-Win ASCII (`n=1,523`) | **Fixed 4-Win CJK (`n=6,520`)** | Dynamic-`K≤8` ASCII (`n=1,459`) | **Dynamic-`K≤8` CJK (`n=6,630`)** | Diagnostic Finding |
|---|---:|---:|---:|---:|---|
| 1. Exceeds `max_span_width=12` | 2 (0.13%) | 13 (0.20%) | 2 (0.14%) | 13 (0.20%) | Ruled out: widening increases noise |
| 2. Truncated beyond 4 windows | 62 (4.07%) | 28 (0.43%) | **0 (0.00%)** | **1 (0.02%)** | **Solved by `SP-DyChunk` (`-98.9%` misses)** |
| 3. Partial overlap (`IoU ≥ 0.5`) | 405 (26.59%) | 762 (11.69%) | 395 (27.07%) | 759 (11.45%) | Silver suffix boundary noise |
| 4. Sub-threshold `[-1.50, -0.45)` | 557 (36.57%) | **2,019 (30.97%)** | 602 (41.26%) | **2,028 (30.59%)** | **Fixed zero-retrain via `(thr_ascii=-0.25, thr_cjk=-0.70)`** |
| 5. Deep miss (`logit < -1.50`) | 497 (32.63%) | **3,698 (56.72%)** | 460 (31.53%) | **3,829 (57.75%)** | **`zero_shot_0` = `39.4%` CJK (`12.23%` R) vs `16.9%` ASCII** |

On Golden 300 without retraining, script-aware thresholds (`thr_ascii=-0.25, thr_cjk=-0.70`) boost CJK Strict F1 **`+3.75 pp`** (`29.42% → 33.17%`), CJK Recall **`+4.98 pp`**, and `construction_mep` F1 **`+10.80 pp`**.

#### Mixed-Precision & Per-Channel Outlier Quantization ([`run_mixed_precision_quant.py`](../experiments/benchmark_study/run_mixed_precision_quant.py), [`run_quant_outlier_fix.py`](../experiments/benchmark_study/run_quant_outlier_fix.py))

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

#### 8-Method OSR Benchmark ([`run_oot_osr_benchmark.py`](../experiments/benchmark_study/run_oot_osr_benchmark.py)) + 7D KG Skill-PMI

| OSR Detector | 4-Win AUROC | 4-Win AUPR | 4-Win Rec@95%Ret | **DyChunk AUROC** | **DyChunk AUPR** | **DyChunk Rec@95%Ret** | **DyChunk Rec@90%Ret** |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1. Native `p_oot_cal` *(baseline)* | 0.8589 | 0.2613 | 39.02% | 0.8473 | 0.2376 | 37.80% | 54.88% |
| 2. Softmax Entropy `H(p)` | 0.8268 | 0.2626 | 37.80% | 0.7896 | 0.2408 | 35.37% | 51.22% |
| 3. `1 − MSP` | 0.8794 | 0.3355 | 52.44% | 0.8785 | 0.3063 | 46.34% | 67.07% |
| 4. `-max z_c` (Max Logit) | 0.8623 | 0.4000 | 51.22% | 0.8834 | 0.3944 | 56.10% | 67.07% |
| 5. **Energy Score** *(stateless)* | 0.8669 | 0.4053 | 53.66% | 0.8896 | 0.4057 | **62.20%** | 67.07% |
| 6. Spherical OOT Cosine Margin | 0.8729 | 0.2920 | 47.56% | 0.8633 | 0.2631 | 41.46% | 57.32% |
| 7. **Ledoit-Wolf Mahalanobis** (`384d` emb) | 0.9188 | **0.5294** (`2.03x`) | **64.63%** | 0.9173 | **0.5137** (`2.16x`) | 65.85% | 75.61% |
| 8. **Calibrated Hybrid OSR Meta-Detector** | **0.9262** | 0.5282 | 60.98% | **0.9284** | 0.5045 | **67.07%** | **79.27%** |

Adding **7D KG Skill-PMI** in `build_v97_acl_calibration.py` (`5`-fold company-grouped GroupKFold on `Wave 4`, `9,940` rows) further lowers In-Taxonomy FPR at `@98%` OOT recall from **`27.37% → 23.04%` (`-4.33 pp`)** and at `@99%` OOT recall from **`30.34% → 27.83%` (`-2.51 pp`)**.

### 4.4 Offline AL Simulation & Real Human Detoxification Ablations

![Active Learning Simulation and Real 2K Ablation](figures/fig5_active_learning_and_cascade.png)

* **Figure 5 ([`fig5_active_learning_and_cascade.png`](figures/fig5_active_learning_and_cascade.png))**: **(a)** Offline AL pool simulation (`17,733` JDs: `15%` budget achieves `99%` full-pool Macro-F1; `50%` beats `100%` noisy pool at `0.9116` vs `0.9097`, proving denoising selection); **(b)** Real `2K` human continual-learning ablation on Golden 300.

| Data Intervention / Regime | Clean Human `n` | Golden Role L1 / **L2** | CLEAR / HYBRID L2 | **Skill Strict F1** | Skill P / R | **Dev-F1.5 R / CJK R** | Relaxed R / F1 | Silver Role L2 / CJK R |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline: Rules & Lexicon** | 0 | — | — | `0.3146` | 25.7% / 40.6% | — / 29.4% | — / 0.4714 | — |
| **4-Win Mixed INT8 (Silver Only)** | 0 | 83.51% / 74.57% | 85.33% / 57.28% | `0.3684` | — | — | — | — |
| **Pre-AL Dynamic-Chunk Baseline** | 0 | 84.5% / 76.6% | 88.0% / 57.3% | `0.4677` (`0.4524` Dual) | 45.8% / 47.8% | 54.5% / 48.0% | 60.1% / 52.5% | **89.58%** / 27.53% |
| **Control: Random 744 Human JDs** | 744 | 86.3% / 79.4% | 90.8% / 58.3% | `0.5194` | 57.4% / 47.5% | 62.8% / 59.4% | 68.7% / 57.5% | 88.85% / 32.84% |
| **Targeted Critical-Priority 744 JDs** | 744 | **86.6% / 80.8%** | **91.3% / 61.2%** | `0.5259` | 57.3% / 48.6% | 62.4% / **62.0%** | 68.3% / **58.0%** | 88.70% / **33.78%** |
| **Full 2K Audit (`1,753` Balanced PU)** | 1,753 | **89.4% / 82.1%** | **93.5% / 61.2%** | `0.5412` (`0.5438` Dual) | 56.0% / 52.4% | 64.1% / 61.7% | 70.3% / 59.2% | 89.19% / 31.87% |
| **Full 2K + `pos_weight=1.65` *(Negative)*** | 1,753 | 89.4% / 82.1% | 93.5% / 61.2% | `0.5008` (`0.5322` F1.5) | 59.3% / 43.3% | 54.9% / 49.2% | 59.9% / 57.9% | 88.85% / — |
| **20K Detoxified Human Dataset** | 16,753 tr | **88.32% / 81.79%** | **90.22% / 66.02%** | **`0.5796`** | 52.43% / **64.80%** | **73.93% / 76.41%** | **81.51%** / **63.83%** | 87.97% / **41.45%** |

### 4.5 Tier-1 Multi-Task Scaling & Zero-Gemini ACL Benchmarks

![Tier-1 Multi-Task Ablation and Meta Scaling](figures/fig6_v95_tier1_ablation_and_meta.png)

* **Figure 6 ([`fig6_v95_tier1_ablation_and_meta.png`](figures/fig6_v95_tier1_ablation_and_meta.png))**: **(a)** Incremental progression across Tier-1 architectural & data scaling steps; **(b)** Dual-Field Meta 3-mode evaluation on `Tier1_Test (1,633)`.

#### Tier-1 Scaling Table (`Tier1_Test 1,633` & `Golden 300`, Grouped by Concrete Change)

| Architectural / Data Change | Params (T1) | Industry Acc / **MF1** | Seniority **MF1** (MAE) | Manager **MF1** (`TrueF1`) | **AI Cal MF1** (`HN_FPR`) | SecRole **Hyb F1** (`SetF1`) | Primary Role L2 (`T1`) | **Golden L2 (CLEAR / HYB)** | **Golden Skill F1** (Relaxed) |
|---|---:|---|---|---|---|---|---|---|---|
| **Flat Linear Heads (0+2k)** | 121.47M (0.04M) | 0.3552 / 0.2056 | 0.1629 (0.661) | 0.3304 (0.0625) | 0.3006 (`0.1273`) | 0.4235 (0.6262) | **0.8797** | 0.8213 (— / 0.6505) | 0.5920 (—) |
| **+ Zone Pooling & CORAL (350+2k)** | 123.06M (1.64M) | 0.5236 / 0.4533 | 0.5935 (0.442) | 0.6354 (0.5039) | 0.6707 (`0.0636`) | 0.4943 (0.7844) | 0.8747 | 0.8247 (— / 0.6505) | 0.5965 (—) |
| **+ Cross-Conditioned Feedback *(Neg)*** | 123.56M (2.13M) | 0.5242 / 0.4515 | 0.5873 (0.424) | 0.6374 (0.5060) | 0.7066 (`0.1364`) | 0.4880 (0.7794) | 0.8598 | 0.8351 (— / **0.6893**) | 0.5968 (—) |
| **+ Drop PCGrad + EMA + MS-Dropout** | 123.06M (1.64M) | 0.5205 / 0.4532 | 0.6226 (0.400) | 0.6376 (0.4904) | 0.6714 (**`0.0364`**) | 0.4861 (0.7836) | 0.8685 | 0.8316 (— / **0.6893**) | 0.5961 (—) |
| **+ Read-Only Multi-Query Attn + 3-PCGrad** | 126.07M (4.65M) | 0.5695 / 0.5141 | 0.6230 (0.383) | 0.6660 (0.5455) | 0.6984 (`0.0455`) | 0.5730 (0.8289) | 0.8697 | 0.8282 (— / 0.6796) | 0.5946 (—) |
| **+ Read-Only Multi-Query (`-PCGrad`, EMA)** | 125.57M (4.15M) | 0.5732 / 0.5168 | 0.6347 (0.385) | 0.6663 (0.5285) | 0.7265 (**`0.0273`**) | 0.5620 (0.8207) | 0.8722 | 0.8247 (— / 0.6796) | 0.5953 (—) |
| **+ From Scratch (`e5-small 384d`, 3.5k)** | 125.57M (4.15M) | 0.6032 / 0.5538 | 0.7041 (0.314) | 0.6774 (0.5316) | 0.7516 (`0.0364`) | 0.5404 (0.7760) | 0.8288 | 0.7938 (— / 0.6214) | 0.5807 (—) |
| **+ High-Plasticity Warm-Start (`enc=2.2e-5`)** | 125.57M (4.15M) | 0.5915 / 0.5356 | 0.6983 (0.325) | 0.6835 (0.5565) | 0.6912 (`0.0455`) | 0.5744 (0.8213) | 0.8654 | 0.8247 (— / 0.6505) | `0.6090` (—) |
| **+ Dual-Field Masked Meta Fusion** | 125.97M (4.54M) | 0.6681 / 0.6282 | 0.6959 (0.323) | 0.6968 (0.5984) | 0.6566 (`0.0818`) | 0.5803 (0.8341) | 0.8697 | 0.8282 (— / 0.6796) | `0.6087` (—) |
| **+ 25K Data + `QualityFlagHead` (`384d`)** | 126.36M (4.94M) | 0.6754 / 0.6408 | 0.7036 (0.337) | 0.6824 (0.5428) | 0.7575 (`0.0545`) | 0.5494 (0.8006) | 0.8586 | 0.8041 (— / 0.6505) | 0.5837 (—) |
| **+ `768d` Backbone Scratch (`e5-base`, 25K)** | 305.74M (13.99M) | **0.6969 / 0.6724** | 0.7297 (0.291) | 0.7164 (0.5971) | 0.7514 (`0.0636`) | 0.5625 (0.8175) | 0.8356 | 0.8179 (— / **0.6893**) | 0.6013 (—) |
| **+ Native `768d` Warmup (`25K`, 450+4.5k)** | 289.35M (6.17M) | 0.6889 / 0.6578 | **0.7470 (0.260)** | **0.7225** (0.6094) | 0.7490 (`0.0455`) | 0.6006 (0.8282) | 0.8555 | 0.8247 (0.9076 / 0.6796) | 0.6046 (0.6741) |
| **+ 75K Neural AL v1 *(Sparse Label Noise)*** | 289.35M (6.17M) | 0.6160 / 0.5717 | 0.6801 (0.392) | 0.6878 (0.5443) | 0.7487 (`0.0818`) | 0.4681 (0.6832) | 0.7419 | 0.6838 (0.7935 / 0.4951) | 0.4266 (0.5325) |
| **+ 75K Neural AL Clean Labels (`500+9k`)** | 289.35M (6.17M) | 0.6724 / 0.6362 | 0.7152 (0.308) | 0.7205 (**0.6336**) | 0.7621 (`0.1000`) | 0.6285 (0.8536) | 0.8728 | 0.8247 (0.9348 / 0.6311) | 0.6375 (`0.6835`) |
| **+ 95K Multi-Source Gap Closure (`0+5.5k`)** | 289.35M (6.17M) | 0.6797 / 0.6508 | 0.7289 (0.305) | 0.6962 (0.6000) | **0.8021** (`0.0727`) | **0.6291 (0.8617)** | 0.8747 | **0.8454 (0.9402 / 0.6796)** | 0.6447 (0.6897) |
| **+ 105K Wave 4 ACL Hard-Cases (`0+4k`, 81-cls)** | 289.35M (6.17M) | 0.6791 / 0.6481 | 0.7213 (0.298) | 0.6777 (0.5954) | 0.7736 (`0.0727`) | 0.6196 (0.8425) | **0.8834** | 0.8419 (0.9402 / 0.6699) | 0.6373 (0.6840) |
| **+ 145K Wave 5 V5 93-Class Warm-Start (`400+5k`)** | 289.35M (6.17M) | 0.6712 / 0.6413 | 0.7027 (0.294) | 0.6538 (0.5683) | 0.7780 (`0.0727`) | 0.6138 (0.8204) | `0.8443*` (`0.8725` V4-m) | `0.7904*` (0.9130 / 0.5825) | **0.6458 (0.6932)** |

*(Notes: The 75K INT8 ONNX bundle achieves `63.89%` Strict / `68.39%` Relaxed body skill F1 on Golden 300. `Exp 13` (`105K Wave 4`, [`report`](../experiments/benchmark_study/results/v95_tier1/exp13_v99_e5base_105k_wave4/m13_v99_e5base_105k_wave4_report.json)) sets a new high on frozen V4 `Tier1_Test` Role L2 (`0.8834`, L1 `0.9280`, Macro-F1 `0.8143`). `*` In `Exp 14` (`145K Wave 5 V5`, [`report`](../experiments/benchmark_study/results/v95_tier1/exp14_v100_e5base_145k_wave5_v5/m14_v100_e5base_145k_wave5_v5_report.json)), `tier1_test_1633` and `Golden 300` carry frozen V4 81-class labels; `5.25%` of sampled `tier1_test` rows legitimately migrate to the 12 finer V5 classes (e.g., `dental_clinic_assistant`, `skilled_trades_technician`, `sales_assistant_trade`, `real_estate_land_developer`, `general_affairs_secretary`), while V4-masked `Tier1_Test (N=400)` L2 accuracy holds at `0.8725`, Golden `in_tax_retention` jumps `86.25% → 93.81%`, and `oot_auroc_p_oot` surges `0.6544 → 0.7931`.)*

#### Dual-Field Meta 3-Mode Inference Ablation (`Tier1_Test = 1,633`, Acc / MF1)

| Inference Mode | `384d` + Meta | `384d` + QF (25K) | `768d` Scratch (25K) | `768d` Native (25K) | `768d` Clean 75K | `768d` Clean 95K | `768d` 105K W4 | `768d` 145K V5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Full Mode** (`Company + Raw Ind + Text`) | 0.6681 / 0.6282 | 0.6754 / 0.6408 | **0.6969 / 0.6724** | 0.6889 / 0.6578 | 0.6724 / 0.6362 | 0.6797 / 0.6508 | 0.6791 / 0.6481 | 0.6712 / 0.6413 |
| **Company-Only** (masked `industry_raw`) | 0.6565 / 0.6201 | 0.6620 / 0.6289 | 0.6908 / 0.6619 | 0.6834 / 0.6524 | 0.6852 / 0.6478 | **0.6950 / 0.6620** | 0.6938 / 0.6600 | 0.6883 / 0.6541 |
| **Text-Only Fallback** (both meta masked) | 0.5879 / 0.5327 | 0.5836 / 0.5352 | 0.6136 / 0.5676 | 0.5977 / 0.5677 | 0.6258 / 0.5803 | **0.6289 / 0.5862** | **0.6295** / 0.5837 | **0.6295** / 0.5852 |

#### `QualityFlagHead` Anomaly Detection (`1,633` Clean vs `20` Real Unseen + `200` Synthetic)

| Model Configuration | Real AUROC | Real PR-AUC | R@FPR 1% | R@FPR 2% | Real F1 (`0.5` / dev thr) | Synth AUROC |
|---|---:|---:|---:|---:|---:|---:|
| **`384d` + `QualityFlagHead` (25K)** | **0.9617** | **0.5943** | **0.7500** | **0.7500** | **0.6000** / — | 0.9600 |
| **`768d` Scratch (25K)** | 0.9496 | 0.4413 | 0.5500 | 0.5500 | 0.1739 / — | **0.9684** |
| **`768d` Clean 75K Neural AL** | 0.9528 | 0.5381 | 0.6500 | **0.7500** | 0.5000 / 0.4375 | — |
| **`768d` Clean 95K Gap Closure** | 0.9376 | 0.5572 | 0.6500 | **0.7500** | 0.4444 / 0.4906 | — |
| **`768d` 105K Wave 4 ACL (Exp 13)** | 0.9321 | 0.5039 | 0.6000 | 0.7000 | 0.3846 / 0.4127 | 0.9583 |
| **`768d` 145K Wave 5 V5 (Exp 14)** | 0.9351 | 0.4789 | 0.4500 | 0.5500 | 0.3846 / 0.3571 | 0.9400 |

#### Zero-Gemini ACL & INT8 Production Calibration (75K Production Bundle & [`95K INT8 Reports`](../experiments/benchmark_study/results/v95_tier1/exp12_v98_e5base_95k_wave3/acl_calibration_int8_summary.json))

- **75K Production INT8 Bundle (`602.7 MB`, `276` quantized encoder ops, `100` FP32 head/`FFN output.dense` ops, `1,399.39 KB` `acl_calibration.npz`)**:
  - `dev` (`n_cal = 1,086`): Conformal `q̂_0.92 = 0.906051`; Hybrid OSR `dev_auroc = 0.9987` (`τ_95 = -1.551657`).
  - `Tier1_Test (1,633)`: Role L2 `0.8728` (beats `title_rule` `6` to `0` on `7` conflicts); Conformal Singleton covers `76.6%` at `94.96%` acc; `152` Same-L1 hedged rows reach `98.0%`; Hybrid OSR AUROC `0.9591` (`Rec@95%Ret = 85.7%`); auditing top-20% lowest-margin rows catches `64.4%` of errors and lifts effective L2 accuracy to **`95.47%`**.
  - `Golden (300)`: Role L2 `0.8247` (`CLEAR 0.9348`); Hybrid OSR AUROC `0.9145` (`Rec@95%Ret = 66.7%` vs `22.2%` native); Body Skill F1 `63.89%` (`68.39%` Relaxed); unmapped term clustering Top-50 / Top-200 / Top-500 gives **`41.8x` / `21.2x` / `12.3x`** annotation leverage.
- **95K Multi-Source INT8 Bundle ([`onnx_int8_export_report.json`](../experiments/benchmark_study/results/v95_tier1/exp12_v98_e5base_95k_wave3/onnx_int8_export_report.json)) & ACL Evaluation**:
  - Per-Channel `reduce_range=True` INT8 (`602.46 MB`, `252` quantized encoder ops, `124` FP32 ops): `200`-row benchmark achieves **`0.855` L2 accuracy** (vs `0.850` FP32) at **`1.245x` CPU speedup** (`194.04s` vs `241.63s`, max abs drift `1.10974`).
  - Conformal on `Tier1_Test` (`α = 0.05 / 0.08 / 0.10 / 0.12`): Singleton coverage `66.50% / 77.46% / 82.12% / 86.41%` at **`97.32% / 94.52% / 93.18% / 92.46%`** accuracy; Same-L1 hedging hits **`98.62% / 98.58% / 100.0% / 100.0%`** L1 accuracy (`218 / 143 / 115 / 82` rows); on `Golden 300` (`α = 0.08`), Singleton covers `77.33%` at `91.15%` acc and Same-L1 hits `95.83%`.
  - OSR: `Tier1_Test` Energy AUROC **`0.9604`** & Ledoit-Wolf Mahalanobis `Rec@95%Ret = 76.19%`; `Golden 300` Ledoit-Wolf Mahalanobis AUROC **`0.9164` (`Rec@95%Ret = 66.67%`, 3.0x vs `22.22%` native)**.
  - Multi-View & HITL ROI: Full multi-view agreement covers `66.56%` at `93.01%` acc (`Tier1_Test`); `5% / 10% / 15% / 20%` HITL margin audit lifts effective L2 from `87.47%` to **`90.20% / 92.49% / 94.42% / 95.60%`** on `Tier1_Test` and from `84.54%` to **`87.29% / 89.00% / 91.75% / 93.81%`** on `Golden 300`.
  - `10,000`-row Hard-Case ACL Audit: On `9,940` clean hard cases, reaches `79.43%` Role L2, `91.76%` Conformal set coverage, **`99.52%` Hybrid OSR recall** (vs `65.71%` native `p_oot ≥ 0.5`), `83.02%` AI Macro-F1, and `0.9308` QF AUROC.

### 4.6 V5 93-Class Expansion (Exp 14) & 837K Full-Corpus Production Audit

Following the **V9.9 (Exp 13)** full-corpus scan of `837,573` production job postings (`70,850` OOT jobs = `8.46%`), **V10.0 (`Exp 14`)** curates Wave 5 (`54,464` human-verified clean rows), expands `job-role-v4` (`81` L2) to **`job-role-v5` (`16` L1 / `93` L2)** via an index-aligned `81 → 93` warm-start (`z_doc` centroid initialization for the `12` new classes + `400` warmup + `5,000` joint steps), and re-tags all `811,572` deduplicated job scopes (`837,573` DB jobs) ([`Exp 14 Report`](../experiments/benchmark_study/results/v95_tier1/exp14_v100_e5base_145k_wave5_v5/m14_v100_e5base_145k_wave5_v5_report.json), [`837K Corpus Audit JSON`](../experiments/benchmark_study/results/v95_tier1/exp14_v100_e5base_145k_wave5_v5/v100_full_corpus_tagging_audit.json)).

![V5 93-Class Holdout & 837K Full-Corpus Audit](figures/fig8_v100_v5_expansion_and_corpus_audit.png)

* **Figure 8 ([`fig8_v100_v5_expansion_and_corpus_audit.png`](figures/fig8_v100_v5_expansion_and_corpus_audit.png))**: **(a)** Company-disjoint blind holdout F1 (`v5_new12_test`, `n=648`) across the `12` new V5 roles (`87.77%` Macro-F1, `95.00%` OOT recall, `0.9697` OOT AUROC); **(b)** Full-corpus `837,573`-job OOT rate reduction from V9.9 (`8.46%`) to V10.0 (`5.60%`, `-33.8%` relative).

#### 12 New V5 Role Classes: Blind Holdout (`v5_new12_test`) & 837K Production Capture

| New V5 Role Class (`role_id`) | Test `n` | Precision | Recall | **Holdout F1** | **837K Corpus Jobs** | % of Corpus | Rescued from V9.9 OOT |
|---|---:|---:|---:|---:|---:|---:|---:|
| `optometrist` | 30 | 1.0000 | 0.9667 | **0.9831** | 1,152 | 0.138% | 869 |
| `rehab_therapist` | 40 | 0.9524 | 1.0000 | **0.9756** | 1,628 | 0.194% | 1,615 |
| `insurance_underwriting_claims` | 13 | 1.0000 | 0.8462 | **0.9167** | 2,222 | 0.265% | 851 |
| `aesthetic_fitness_consultant` | 35 | 0.9677 | 0.8571 | **0.9091** | 1,668 | 0.199% | 769 |
| `dental_clinic_assistant` | 40 | 0.8444 | 0.9500 | **0.8941** | 4,769 | 0.569% | 3,503 |
| `skilled_trades_technician` | 40 | 0.9429 | 0.8250 | **0.8800** | 777 | 0.093% | 674 |
| `real_estate_land_developer` | 40 | 1.0000 | 0.7750 | **0.8732** | 4,634 | 0.553% | 1,006 |
| `sales_assistant_trade` | 40 | 0.9412 | 0.8000 | **0.8649** | 4,239 | 0.506% | 3,969 |
| `allied_health_specialist` | 40 | 1.0000 | 0.7250 | **0.8406** | 447 | 0.053% | 433 |
| `part_time_general_intern` | 40 | 0.9375 | 0.7500 | **0.8333** | 3,903 | 0.466% | 2,137 |
| `electrical_control_rd_engineer` | 40 | 1.0000 | 0.7000 | **0.8235** | 1,904 | 0.227% | 646 |
| `general_affairs_secretary` | 40 | 0.9600 | 0.6000 | **0.7385** | **5,625** | **0.672%** | 3,340 |
| **Total / New-12 Aggregate (`n=438` + `150` V4 ctrl + `60` OOT)** | **648** | — | — | **MF1 `0.8777`** | **32,968** | **3.936%** | **19,812** |

#### Five-Platform Full-Corpus Quality Audit (`837,573` DB Jobs, `811,572` Unique Scopes)

| Platform (`source`) | DB Jobs | Raw Skill Cov | **V10.0 Skill Cov** | **V10.0 Seniority Cov** | V9.9 OOT Rate | **V10.0 OOT Rate** | Title-Body Mismatch | Non-JD / Malformed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `104` | 720,913 | 33.96% | **96.93%** | 76.61% | 8.98% | **5.60%** | 0.05% | 0.73% |
| `cake` | 88,302 | 65.77% | **99.30%** | 87.00% | 5.34% | 5.77% | 0.03% | 0.35% |
| `linkedin` | 19,618 | 0.00% | **99.38%** | **88.82%** | 4.29% | 5.85% | 0.05% | 1.37% |
| `taiwanjobs` | 6,126 | 0.00% | 82.47% | 85.18% | 5.50% | **2.97%** | 0.08% | 1.00% |
| `yourator` | 2,614 | 27.16% | **86.19%** | 76.01% | 7.46% | **6.04%** | 0.42% | 11.67% |
| **All Production DB** | **837,573** | — | **97.10%** | **78.06%** | **8.46%** (`70,850`) | **5.60%** (`46,932`) | **0.05%** (`435`) | **0.75%** (`6,240`) |

### 4.7 V11 Fast Pareto Compression (Exp 15, Arm 3 v9), ACL Calibration & 53.8K Backfill Audit

To accelerate daily zero-Gemini Cloud Run inference, **V11.0 (`Exp 15`, Arm 3 v9)** distills the 12-layer V10.0 teacher into a `6L + FFN-2048 + OutlierClippedQAT + 50K Pruned Vocab` split INT8 ONNX bundle with a frozen-backbone `HybridSpanRefinerV11` and dedicated `span_zone_head` ([`ONNX Audit JSON`](../experiments/benchmark_study/results/v11_fast/exp15_v11_arm3_v9/exp15_v11_arm3_v9_onnx_audit.json), [`ACL Summary JSON`](../experiments/benchmark_study/results/v11_fast/exp15_v11_arm3_v9/v110_acl_calibration_summary.json), [`53.8K Backfill Audit JSON`](../experiments/benchmark_study/results/v11_fast/exp15_v11_arm3_v9/v11_v9_pending_53k_backfill_audit.json)).

#### V10.0 vs V11.0 (Arm 3 v9) Production Bundle Comparison

| Metric | V10.0 (`12L` INT8) | **V11.0 (`6L` Arm 3 v9 INT8)** | Note |
|---|---:|---:|---|
| **Total Bundle Size** | `~627 MB` | **`135.19 MB`** (`125.65 MB` ONNX) | **`4.6×` smaller** (`tokenizer.json`: `17.1 → 1.96 MB`) |
| **CPU Latency (2T, `mix_20` / `long_10`)** | `~240–254 ms` / `~810+ ms` | **`68.26 ms` / `230.35 ms`** | **`3.52×–3.73×` faster** (zero dup encoder) |
| **Held-Out `dev` L2 Accuracy (`n=1,086`)** | — | **`0.8232`** | Split INT8 ONNX w/ raw meta encoder |
| **Hybrid OSR `dev` AUROC (`oof_cv`, 5-fold)** | `0.7584` (`n_oot=12`) | **`0.9467`** (`n_oot=92`) | Collapsed OOT protos reduced **`6 → 3`** (`[4, 17, 18]`) |
| **Stage-2 Span Parity (`max_abs_diff`)** | — | `cat=4.3e-06`, `assert=1.8e-06` | Verified NumPy vs PyTorch |
| **`Tier1_Test (1,633)` Role L1 / L2 / MF1** | `— / 0.8443* / —` | **`0.9082 / 0.8356 / 0.7031`** | Bit-exact zero regression vs Arm 3 v5 |
| **`Tier1_Test (1,633)` Skill Strict / Relaxed (`+0.50`)** | — | **`0.5947 / 0.6810`** (`neg_leak=6`) | Dual `(+0.25/+0.50)`: `0.5924 / 0.6797` |
| **`Golden (300)` Role L1 / L2 / Skill (`+0.25/+0.50`)** | `— / 0.7904* / 0.6458` | **`0.8866 / 0.7904 / 0.5860 (0.6677 Rel)`** | **`neg_leak = 0`** on Golden 300 |
| **`QualityFlag` Real AUROC (`1,633` vs `20`)** | `0.9351` | **`0.9661`** (`R@FPR2% = 0.65`) | Improved separation |
| **`v5_new12_test (648)` L1 / L2 / OOT Rec** | `— / 0.8105 / 0.9500` | **`0.8724 / 0.7432 / 0.9000`** | `Ind MF1 0.8329`, `Sen Acc 0.7731`, `Mgr MF1 0.7912` |

#### V11.0 53,866-Job Production Backfill Quality Audit (`52,277` Unique Scopes, T4 FP16 in `600.5s`, `87.1 scopes/s`)

| Platform (`source`) | Jobs (`n`) | Full-Body `n` | `local_accept` | OOT | Quarantine | Full-Body Skill Cov | Avg Skills / Job | Seniority Cov | AI Non-Zero | Avg L2 Conf |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `104` | 34,027 | 14,965 | 96.72% | 3.07% | 0.21% | 97.67% | 7.39 | 76.99% | 3.42% | 0.7850 |
| `cake` | 15,527 | 15,527 | 97.86% | 2.13% | 0.01% | **99.69%** | 16.43 | 96.50% | 25.09% | 0.7287 |
| `linkedin` | 2,197 | 1,468 | 96.04% | 3.87% | 0.09% | 99.18% | 14.25 | 83.80% | 7.97% | 0.7284 |
| `yourator` | 1,784 | 1,775 | **98.88%** | 0.95% | 0.17% | 98.59% | 8.42 | 69.34% | 7.68% | 0.8080 |
| `taiwanjobs` | 331 | 325 | 97.89% | 2.11% | 0.00% | 67.38% | 3.11 | 59.21% | 0.91% | 0.8645 |
| **All Backfill (`0` errors)** | **53,866** | **34,060** | **97.10%** | **2.75%** | **0.15%** | **98.41%** | **11.82** | **82.53%** | **9.98%** | **0.7677** |

*(Total extracted skills: `402,629`; verbatim offset match rate: **`100.0%`**; schema/contract validation errors: **`0`**.)*
