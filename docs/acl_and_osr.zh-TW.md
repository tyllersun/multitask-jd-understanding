[← 返回首頁 README](../README.zh-TW.md) · [English](./acl_and_osr.md) | **繁體中文**

**技術專章**：[系統架構與數學理論](./architecture.zh-TW.md) · **Zero-Gemini ACL、Hybrid OSR 與主動學習飛輪** · [完整實證基準與消融研究](./benchmarks.zh-TW.md) · [資料演進、零洩漏治理與 V4→V5 體系](./data_and_taxonomy.zh-TW.md)

---

# Zero-Gemini ACL 校準、Hybrid OSR 與主動學習飛輪理論

在無外部 Gemini API 配額的環境下，系統凍結模型權重，嚴格於獨立 `dev (1,098)` 切分執行 [`build_v97_acl_calibration.py`](../src/build_v97_acl_calibration.py)（與 `train`、`tier1_test`、`Golden 300` 完全零公司重疊），產出 `acl_calibration.npz` 與 `model_manifest.json` 併入混合 INT8 ONNX 套件：

![Zero-Gemini 主動持續學習（ACL）閉環流程圖](figures/fig_acl_closed_loop.png)

### 3.1 Split Conformal Prediction（LAC）與階層式同 L1 保底

先以 Float64 溫度縮放（`T1, T2, α`）融合 L2 與 L1 logits，其中 `π(c)` 將 L2 職類 `c ∈ Y_L2` 映射至母類別 L1：

![Hierarchical L1/L2 Calibrated Joint Probability](equations/eq07_joint_calibrated_prob.png)

採用 **Least Ambiguous Classifier (LAC)** 不符合度分數 `s_i = 1 − p_joint(y_i ∣ x_i)`，於獨立 in-taxonomy `dev` 校準集（`n_cal = 1,086`）依有限樣本修正式計算各風險水準 `α ∈ {0.05, 0.08, 0.10, 0.12}` 之分位數 `q̂_{1−α}` 與預測集合 `C_α(x)`，在可交換性假設下保證 `P(Y_new ∈ C_α(X_new)) ≥ 1 − α`：

![Split Conformal Quantile & Prediction Set](equations/eq08_conformal_quantile_set.png)

推論期據此執行確定性路由：
- **單例直出（`local_accept`）**：當 `|C_α(x)| = 1` 時，由神經預測直接定案（可透過 `NeuralSingletonFirst` 覆寫衝突的 `title_rule` 規則）。
- **階層式 L1 保底（`local_accept_l1_only`）**：當 `2 ≤ |C_α(x)| ≤ 3` 且所有候選職類同屬單一 L1 家族時，安全降級輸出 L1 家族，避免在相似兄弟職類間硬猜出錯。
- **跨 L1／高歧義樣本**：非阻塞寫入主動學習佇列交由低成本人工／聚類覆核。

### 3.2 Out-of-Fold Hybrid OSR（4D 基礎版與選配 7D KG Skill-PMI）

因原生神經軟最大機率 `p_oot` 在未見跨領域職缺上容易過度自信，系統於單位超球面表徵 `z = z_doc / ‖z_doc‖₂` 建立非負融合 OSR 偵測器：

1. **坍縮 OOT 原型防護與重算**：凡與任一已知 L2 職類原型餘弦相似度達 `_COLLAPSED_OOT_L2_COS_MAX = 0.75`（與線上推論及 [`config/onnx_io_contract.json`](../config/onnx_io_contract.json) 對齊）以上之坍縮 OOT 原型一律排除出有效集合 `M_valid`，並依每列精確球面縮放比例重算潔淨 OOT logits。
2. **分層 Out-of-Fold Ledoit-Wolf Mahalanobis 距離**：對 `dev` 樣本數 `≥ 3` 的 L2 類別建構收縮質心 `μ_c = normalize(0.5 · w_{l2,c} + 0.5 · z̄_c)` 與解析式 Ledoit-Wolf 收縮精度矩陣 `Σ̂_LW⁻¹`：

![Out-of-Fold Ledoit-Wolf Shrinkage Mahalanobis Distance](equations/eq09_mahalanobis_distance.png)

   校準期間嚴格採用 **分層 Out-of-Fold 交叉驗證（`oof_cv`，最多 `5` 折）** 計算 `maha_oof`，徹底根除樣本內質心與協方差距離洩漏；最終匯出全量 `dev` 質心與 `Σ̂_LW⁻¹` 供線上推論使用。
3. **未縮放 Free Energy 分數**：

![Unscaled Free Energy Score](equations/eq10_free_energy.png)

4. **球面 OOT 餘弦邊際**（僅跨非坍縮原型 `M_valid` 計算）：

![Spherical OOT Cosine Margin](equations/eq11_spherical_oot_margin.png)

5. **經坍縮清理之原生 OOT 機率**：`p_oot`。
6. **選配 7D KG Skill-PMI 特徵**：當傳入知識圖譜 `role_skill_json`（`osr_skill_role_pmi`）時，對原文進行無標籤洩漏的正規表達式詞典比對，將 KG `edges_role_skill` PMI 相容度取負號得到 `neg_skill_compat_top1`、`neg_skill_compat_max_cset`、`neg_n_matched_lex_skills` 三項特徵（數值愈大代表技能與體系內職類越不匹配、越可能是 OOT）。

所有 4 維（或 7 維）訊號經 z-score 標準化後，以平衡權重 L2 正則化邏輯斯迴歸（`L-BFGS-B`、`C=0.5`）並強制 **非負權重約束（`coef_nonnegative=True`）** 擬合，在 `dev` 鎖定 `95%`（`τ_95`）與 `90%`（`τ_90`）體系內保留率閾值。

### 3.3 Multi-View `P(L1 ∣ Industry)`、KG 實體集團防洩漏與 8 道上線閘門

- **多視角交叉驗證（Multi-View Co-Testing）**：於 `dev` 估計 Laplace 平滑（`+0.5`）`18 × 16` 條件機率矩陣 `P(L1 ∣ Industry)`（跨頭衝突閾值 `< 0.05`），結合詞彙規則、原型最近鄰與聯合神經預測構成四視角交叉檢查，並依 `0.65·(1 − margin) + 0.25·mv_conflict + 0.10·osr_risk` 排序待覆核隊列。
- **KG 實體與企業集團防洩漏守衛（`KgCompanyResolver`）**：實作於 [`active_learning/flywheel_sampler.py`](../src/active_learning/flywheel_sampler.py)，具備 fail-open 設計，將跨來源公司別名映射至標準 `company_id` 與 `group_id`，同時阻擋相同企業實體與相同企業集團的 holdout 洩漏（對 `is_agency=True` 人力仲介自動豁免同集團封鎖），並以標準 `company_id` 執行每公司多樣性上限。
- **5 訊號 AL 採樣、Silver-Poison Guard 與 8 道 Canary 閘門**：融合 L2 Margin、OSR 新穎度、稀有類別反比權重、CJK 稀疏度與超長文加權，搭配 64-bit SimHash 與 `z_doc` 餘弦去重（`0.92`）。`passes_skill_density_and_suffix_audit` 攔截長文（`≥ 300` 字）少於 `5` 個正技能或含 `> 2%` 中文詞尾雜訊列；微調採用 `70%` 歷史黃金 + `30%` 新增核准混合重播；`verify_eight_gate_promotion` 須全數通過 8 道門檻方可推進上線：
  1. 整體 Role L2（`≥ -0.003`）
  2. 長尾 / New-18 L2（`≥ -0.005`）
  3. CJK 技能召回率
  4. OOT AUROC（`≥ -0.010`）
  5. 否定技能洩漏率 `≤ 1.5%`
  6. 校準 ECE 退步容忍
  7. Tier-1 屬性非退步（`≥ -0.005`）
  8. `0` 原文幻覺且 CPU p95 延遲 `≤ 120 ms`
