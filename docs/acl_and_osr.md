[← Back to README](../README.md) · **English** | [繁體中文](./acl_and_osr.zh-TW.md)

**Chapters**: [Architecture & Mathematical Theory](./architecture.md) · **Zero-Gemini ACL, Hybrid OSR & Flywheel** · [Empirical Benchmarks & Ablations](./benchmarks.md) · [Data Curation & V4→V5 Taxonomy](./data_and_taxonomy.md)

---

# Zero-Gemini ACL Calibration, Hybrid OSR & Active Learning Flywheel

In production environments without external Gemini API quota, model weights are frozen and [`build_v97_acl_calibration.py`](../src/build_v97_acl_calibration.py) runs strictly on the held-out `dev (1,098)` split (`0` company overlap with `train`, `tier1_test`, or `Golden 300`), exporting `acl_calibration.npz` and `model_manifest.json` alongside the Mixed INT8 ONNX bundle:

![Zero-Gemini ACL Closed-Loop Pipeline](figures/fig_acl_closed_loop.png)

### 3.1 Split Conformal Prediction (LAC) & Hierarchical Same-L1 Hedging

Using Float64 temperature scaling (`T1, T2, α`), L2 and L1 logits are fused into a calibrated joint distribution where `π(c)` maps each L2 role `c ∈ Y_L2` to its parent L1 family:

![Hierarchical L1/L2 Calibrated Joint Probability](equations/eq07_joint_calibrated_prob.png)

Following the **Least Ambiguous Classifier (LAC)**, the nonconformity score is `s_i = 1 − p_joint(y_i ∣ x_i)`. On the held-out in-taxonomy `dev` set (`n_cal = 1,086`), the finite-sample quantile `q̂_{1−α}` and prediction set `C_α(x)` for miscoverage target `α ∈ {0.05, 0.08, 0.10, 0.12}` guarantee marginal coverage `P(Y_new ∈ C_α(X_new)) ≥ 1 − α` under exchangeability:

![Split Conformal Quantile & Prediction Set](equations/eq08_conformal_quantile_set.png)

Deterministic runtime routing acts as follows:
- **Singleton (`local_accept`)**: When `|C_α(x)| = 1`, commit the L2 role locally (optionally overriding conflicting `title_rule` heuristics via `NeuralSingletonFirst`).
- **Hierarchical Hedging (`local_accept_l1_only`)**: When `2 ≤ |C_α(x)| ≤ 3` and every candidate shares the same L1 parent, emit the high-precision L1 family rather than guessing among ambiguous sibling L2 roles.
- **Cross-L1 / High Ambiguity**: Log non-blocking to the Active Learning sidecar queue for targeted human review.

### 3.2 Out-of-Fold Hybrid Open-Set Recognition (4D Base & Optional 7D KG Skill-PMI)

Because native neural softmax `p_oot` is overconfident on unseen cross-domain JDs, a non-negative meta-detector is calibrated on unit hypersphere embeddings `z = z_doc / ‖z_doc‖₂`:

1. **Collapsed OOT Prototype Guard & Sanitization**: Any OOT prototype `w_{oot,m}` whose maximum cosine similarity to any known L2 prototype meets or exceeds `_COLLAPSED_OOT_L2_COS_MAX = 0.75` (aligned across training, calibration, inference, and [`config/onnx_io_contract.json`](../config/onnx_io_contract.json)) is excluded (`M_valid`), and OOT logits are recomputed from `M_valid` using exact per-row spherical scale.
2. **Stratified Out-of-Fold Ledoit-Wolf Mahalanobis Distance**: For every L2 class with `≥ 3` `dev` samples, shrunk centroids `μ_c = normalize(0.5 · w_{l2,c} + 0.5 · z̄_c)` are paired with the analytical Ledoit-Wolf shrinkage precision matrix `Σ̂_LW⁻¹`:

![Out-of-Fold Ledoit-Wolf Shrinkage Mahalanobis Distance](equations/eq09_mahalanobis_distance.png)

   During `dev` calibration, `maha_oof` is computed strictly via **stratified out-of-fold cross-validation** (`oof_cv`, up to `5` folds) to eliminate in-sample centroid and covariance leakage, while full-`dev` centroids and `Σ̂_LW⁻¹` are exported for inference.
3. **Unscaled Free Energy Score**:

![Unscaled Free Energy Score](equations/eq10_free_energy.png)

4. **Spherical OOT Cosine Margin** (over non-collapsed OOT prototypes `M_valid`):

![Spherical OOT Cosine Margin](equations/eq11_spherical_oot_margin.png)

5. **Sanitized Native OOT Probability**: `p_oot`.
6. **Optional 7D KG Skill-PMI Features**: When a Knowledge Graph `role_skill_json` matrix (`osr_skill_role_pmi`) is supplied to `fit_acl_calibration`, compiled regex lexicon matches against KG `edges_role_skill` PMI yield three negated compatibility features—`neg_skill_compat_top1`, `neg_skill_compat_max_cset`, and `neg_n_matched_lex_skills`—with zero label leakage. Because in-taxonomy JDs exhibit higher role-skill PMI compatibility, negating them ensures higher values indicate OOT risk.

All 4 (or 7) signals are z-score standardized and fused via balanced L2-regularized logistic regression (`L-BFGS-B`, `C=0.5`) with **non-negative feature weights** (`coef_nonnegative=True`), locking thresholds for `95%` (`τ_95`) and `90%` (`τ_90`) in-taxonomy retention on `dev`.

### 3.3 Multi-View `P(L1 ∣ Industry)`, KG Leakage Guard & 8-Gate Flywheel

- **Multi-View Co-Testing**: A Laplace-smoothed (`+0.5`) `18 × 16` conditional matrix `P(L1 ∣ Industry)` is estimated on `dev` (flagging cross-head conflict when `< 0.05`) and fused with lexicon rules, prototype nearest neighbors, and joint predictions, prioritizing active learning via `0.65·(1 − margin) + 0.25·mv_conflict + 0.10·osr_risk`.
- **KG Entity & Corporate-Group Leakage Guard (`KgCompanyResolver`)**: In [`active_learning/flywheel_sampler.py`](../src/active_learning/flywheel_sampler.py), fail-open lookup maps cross-source company aliases to canonical `company_id` and `group_id`, blocking both same-entity and same-corporate-group holdout leaks (automatically exempting `is_agency=True` recruiting agencies from group blocking) and keying the per-company diversity cap on canonical `company_id`.
- **5-Signal Candidate Scoring, Silver-Poison Guard & 8-Gate Promotion**: Combines L2 margin, OSR novelty, rare-class inverse prior, CJK sparsity, and ultra-long bonuses with 64-bit SimHash + `z_doc` cosine deduplication (`0.92`). `passes_skill_density_and_suffix_audit` blocks long JDs (`≥ 300` chars) with `< 5` skills or `> 2%` CJK generic-suffix noise from `skill_pos_supervise`; fine-tuning uses `70%` historical golden + `30%` new replay; and `verify_eight_gate_promotion` requires passing all 8 gates before canary promotion:
  1. Overall Role L2 (`≥ -0.003`)
  2. Tail / New-18 L2 (`≥ -0.005`)
  3. CJK Skill Recall (`≥ -0.003` / improvement)
  4. OOT AUROC (`≥ -0.010`)
  5. Negated Skill Leak `≤ 1.5%`
  6. Calibration ECE (`≤ +0.003`)
  7. Tier-1 attribute non-regression (`≥ -0.005`)
  8. `0` verbatim hallucinations & CPU p95 latency `≤ 120 ms`
