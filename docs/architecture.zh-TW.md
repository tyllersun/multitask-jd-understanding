[← 返回首頁 README](../README.zh-TW.md) · [English](./architecture.md) | **繁體中文**

**技術專章**：**系統架構與數學理論** · [Zero-Gemini ACL、Hybrid OSR 與主動學習飛輪](./acl_and_osr.zh-TW.md) · [完整實證基準與消融研究](./benchmarks.zh-TW.md) · [資料演進、零洩漏治理與 V4→V5 體系](./data_and_taxonomy.zh-TW.md)

---

# 端對端系統架構、張量維度與核心數學理論

### 2.1 九大聯合輸出空間與系統架構圖

給定單筆原始職缺 `x = (t, b, c_name, r_ind)`，其中 `t` 為職稱、`b` 為完整多段落內文（常見 `500–5,000` 字元且中英夾雜）、`c_name` 為可選公司名稱、`r_ind` 為可選站方原始產業字串，`XDataUnifiedModelV95`（[`model_v95_tier1.py`](../src/model_v95_tier1.py)）僅需一次前向編碼即聯合輸出 **8 項業務任務 + 1 項底層潛在區域（共 9 個頭部）**：

| # | 任務 / 頭部名稱 | 輸出空間 | 核心建模策略 | 對應模組 |
|---:|---|---|---|---|
| **0** | **Latent Token Zone Salience** | `5` 類 token 區域（`NOISE`, `NEGATED`, `REQ`, `DUTIES`, `SOFT`） | Token MLP（`D → 128 → 5`），軟性門控下游池化與 Span 懲罰 | `LatentZoneSalienceHead` |
| **1** | **Primary Job Role (L1 / L2 / OOT)** | `job-role-v4`：`16` L1 + `81` L2 + `24` OOT 原型（`unknown`） | 區域門控池化 + 球面餘弦原型 + Spherical `e-means` | `ZoneGatedRoleHeadV9` |
| **2** | **Verbatim Skill Span Extraction** | 原文字元偏移 `[c_s, c_e)` × `17` 類 × `4` 語氣 | 兩階段分解：1D RoPE 帶狀 GlobalPointer（`W=12/14`）+ Stage-2 MLP | `BandedSpanHeadV7` |
| **3** | **Industry Vertical** | `18` 類跨平台標準化產業 | Multi-Query 注意力 + 文本／Noise 雙視圖 + 雙欄遮罩 Meta | `industry_head` (`ind_attn_pool`) |
| **4** | **Seniority Level** | `7` 類：`unspecified` 門控 + `6` 階有序 | 階層式：`has_gate` + `6` 類 CE + CORAL 累積有序 logits | `seniority_has_gate` / `cls` / `coral` |
| **5** | **People Manager** | `3` 類（`false`, `true`, `unspecified`） | Multi-Query 清潔注意力 + Title / Duties / Doc 串接 | `manager_head` (`mgr_attn_pool`) |
| **6** | **AI Adoption Level** | `4` 類有序（`none`, `ai_user`, `ai_builder`, `ai_integrator`） | 對 `NOISE`/`NEGATED` 設 `−∞` 遮罩 + Focal Loss + Soft Ordinal L1 | `ai_head` (`ai_attn_pool`) |
| **7** | **Secondary Role & Hybrid Gate** | `81` L2 次要職類 + 1 維 Hybrid Gate `σ(logit)` | 殘差投影 `z_sec` 對比 `w_l2` + 熵／餘量／分歧門控 | `sec_proj` / `hybrid_gate` |
| **8** | **Data Quality Flag** | `3` 類（`clean`, `title_body_mismatch`, `non_jd_or_malformed`） | 標題／內文對比 + `.detach()` 區域比例 + 動態 token 損壞合成 | `quality_flag_head` |

![XData 端對端多任務系統架構圖](figures/fig1_v96_architecture.svg)

* **圖 1（[`fig1_v96_architecture.svg`](figures/fig1_v96_architecture.svg)）**：`XDataUnifiedModelV95` 端對端 9 頭架構（支援 `384d` 與 `768d`），呈現 `SP-DyChunk` 動態分窗、`RotaryCrossChunkFusionV9`（`1D ChunkRoPE`）、`LatentZoneSalienceHead`、`ZoneGatedRoleHeadV9`、`BandedSpanHeadV7`、只讀 Tier-1 多查詢注意力、雙欄 Meta 融合與梯度隔離 `QualityFlagHead`。（早期雙任務架構圖見 [`docs/v8-architecture.svg`](figures/v8-architecture.svg)。）

### 2.2 完整端對端張量維度追蹤表（`e5-small 384d` vs `e5-base 768d`）

| 管線階段 | 模組 / 張量 | `e5-small` (`D=384`) | `e5-base` (`D=768`) | 關鍵構造細節 |
|---|---|---|---|---|
| **0. Input** | `SP-DyChunk` Windows | `(B, K, L)` (`L≤384`) | `(B, K, L)` (`L≤384`) | 含 `input_ids`, `attn_mask`, `is_title`, `chunk_mask`, `has_title`, `raw_offsets` |
| **1. Backbone** | `E5 Encoder (12L)` | `(B, K, L, 384)` | `(B, K, L, 768)` | 凍結 250k XLM-R 詞表；`21.6M` vs `85.6M` 核心參數；非重入梯度檢查點 |
| **2. Cross-Chunk** | `RotaryCrossChunkFusionV9` | `(B, K, L, 384)` | `(B, K, L, 768)` | 2 層 Pre-LN Transformer，`6` vs `12` 頭（`d_h=64`），`1D ChunkRoPE`，`tanh(ctx_gate)` |
| **3. Zone Head** | `LatentZoneSalienceHead` | `(B, K, L, 5)` | `(B, K, L, 5)` | Token MLP `D → 128 → 5`；產出 `zone_probs` 與 Span 區域懲罰 |
| **4. Role Head** | `ZoneGatedRoleHeadV9` | `z_doc: (B, 384) → 81/16/24` | `z_doc: (B, 768) → 81/16/24` | `[v_t, v_b0, v_b1, v_chunk_gated, has_title]`（`4D+1 → D`）投影至 `𝕊^(D−1)` |
| **5a. Span Stage-1** | `BandedSpanHeadV7` | `(B, K, L, W)` + BIO `(B, K, L, 3)` | `(B, K, L, W)` + BIO `(B, K, L, 3)` | `gp_dim=64`, `W=12`（契約 `max_span_width=14`），1D RoPE + 區域懲罰 |
| **5b. Span Stage-2** | `span_cls` / `span_assert` | `(N_cand, 1984) → 17 / 4` | `(N_cand, 3904) → 17 / 4` | `5D + 32(w_emb) + 32(zone10→32)`：`1984d` @ `384d`、`3904d` @ `768d` |
| **6a. Industry** | `industry_head` | `(B, 1536)` / Meta `(B, 2306) → 18` | `(B, 3072)` / Meta `(B, 4610) → 18` | 無 Meta `4D`；雙欄遮罩 Meta `6D+2`（隱藏層 `320 → 384`） |
| **6b. Seniority** | `seniority_trunk` (`CORAL`) | `(B, 1536) → 256 → (1, 6, 5)` | `(B, 3072) → 256 → (1, 6, 5)` | `has_gate(1)` + `cls_head(6)` + `coral_w(1)+bias(5)` + 5 重 MS-Dropout |
| **6c. Manager & AI** | `mgr` & `ai` Heads | `(B, 1536) → 256 → 3 / 4` | `(B, 3072) → 256 → 3 / 4` | `ai_attn_pool` 對 `NOISE` 與 `NEGATED` 嚴格施加 `−∞` 遮罩 |
| **6d. SecRole & Hyb** | `sec_proj` + `hybrid_gate` | `(B, 1152→384)` + `(B, 772→1)` | `(B, 2304→768)` + `(B, 1540→1)` | `sec: 3D→D→D` 點積 `w_l2`；`hyb: 2D+4 → 192 → 1` |
| **7. Quality Flag** | `QualityFlagHead` | `(B, 1542) → 256 → 3` | `(B, 3078) → 256 → 3` | `4D + 6 → 256 → 3`；`zone_logits.float().detach()` 阻斷梯度回傳 |

![四大核心演算法機制深研圖](figures/fig2_mechanisms_deep_dive.svg)

* **圖 2（[`fig2_mechanisms_deep_dive.svg`](figures/fig2_mechanisms_deep_dive.svg)）**：四大核心演算法機制圖解——**(A)** `SP-DyChunk` 顯著性剪枝與 `1D ChunkRoPE`、**(B)** `O(K · L · W)` `BandedSpanHeadV7` 與 PU 遮罩、**(C)** 球面職類原型與 `OnlineSphericalEMeansOOT` 正交分裂、**(D)** 雙欄遮罩 Meta 與動態 token 損壞合成。

### 2.3 核心數學原理剖析

#### A. `SP-DyChunk` 與 `1D ChunkRoPE` 跨窗融合（[`raw_chunker_v9.py`](../src/raw_chunker_v9.py)、[`model_v9.py`](../src/model_v9.py)）
內文按段落合併至 `max_seg_chars = 550` 並保留 `WINDOW_OVERLAP_CHARS_V9 = 96` 字元重疊，每窗強制前置 `query: [title] <標題>` 並追蹤精確字元偏移 `(raw_char_start, raw_char_end)`（`L ≤ 384`）。視窗 `0` 無條件保留，其餘超出預算（訓練 `MAX_WINDOWS_V9_TRAIN = 6`、推論 `MAX_WINDOWS_V9_INFER = 8`）的段落依顯著性打分排序（基礎分 `1.0`、職責/條件標題 `+2.0`、福利/公司介紹/反歧視 `-1.5`、`≥ 3` 個 ASCII 技術詞 `+0.6`、證照/實作動作詞 `+0.5`，下限 `0.05`）。

對第 `k ∈ {0, ..., K − 1}` 窗建構摘要向量 `x_k = 0.5 · h_{k,0} + 0.5 · v_{mean,k}`，經 2 層 Pre-LN Transformer（沿視窗軸 `k` 對 `Q`/`K` 施作無參數 `1D SinusoidalRoPE`，每頭維度固定 `d_h = 64`），最後透過**零初始化**通道閘門 `g_ctx` 回融（確保 Warm-Start 第 0 步為嚴格恆等映射）：

![Cross-Chunk Gated Fusion Equation](equations/eq01_chunkrope_fusion.png)

#### B. 球面職類原型與 `OnlineSphericalEMeansOOT`（[`model_v9.py`](../src/model_v9.py)、[`train_v6.py`](../src/train_v6.py)）
`ZoneGatedRoleHeadV9` 以 `1 − p̄_NOISE,k` 抑制廣告／福利視窗的權重，將 `[v_title, v_body0, v_body1, v_chunk_gated, has_title]`（`4D + 1 → D`）L2 正規化為單位球面向量 `z_doc ∈ 𝕊^(D−1)`，再與 `81` 個 L2、`16` 個 L1 及 `24` 個 OOT 原型計算溫度縮放餘弦相似度（初值 `log 20` / `log 16`）。

為避免 `M = 24` 個 OOT 原型坍縮，`OnlineSphericalEMeansOOT` 於每批真實 OOT 樣本進行球面最近鄰指派並以餘弦退火學習率（`α_max = 0.12`, `α_min = 0.015`）EMA 更新；每 `revive_every = 50` 步檢查累計分配數，若低於 `0.18 · N̄`（`dead_frac = 0.18`），則取最大捐贈原型 `c_donor` 沿隨機單位正交切向量 `n_⊥` 分裂復活：

![Cosine-Annealed Spherical OOT EMA Update](equations/eq02_spherical_emeans_ema.png)

![Dead OOT Prototype Orthogonal Splitting](equations/eq03_orthogonal_split.png)

主職類複合損失結合 Logit-Adjusted 階層式 CE（L1 權重 `0.50`）+ Sibling Margin（`0.35`, `m=0.18`）+ Top-3 Hard-Confusion Margin（`0.50`, `m=0.20`）+ 雙向 OOT Margin（`0.55`, `m=0.16`）+ 原型正交正則（`0.08`）。

#### C. 非對稱 PU 帶狀 GlobalPointer（[`model_v7.py`](../src/model_v7.py)）
Stage 1 將候選跨度限制於帶寬 `w ∈ {0, ..., W − 1}`（`W=12`，記憶體由 `O(K · L²)` 降至線性 `O(K · L · W)`），以 1D RoPE 雙線性打分（`gp_dim=64`）並扣除夾限於 `[0.0, 5.0]`（初值 `1.5`）的 `NOISE`/`NEGATED` log-odds 懲罰。為消除 `36.2%` 銀標假陰性漏標毒害而不傷害召回，詞典命中的未標記候選 `U` 自負集合排除（`pu_ign`），同時對明確否定／硬負例 `H_neg` 施加額外邊際 `δ_neg = 0.45`：

![Asymmetric PU Banded GlobalPointer Loss](equations/eq04_pu_globalpointer_loss.png)

Stage 2 將通過門檻的區間 `[s, e]` 拼接 `[h_s, h_e, h_mean, h_left6, h_right6, width_emb(32), zone_proj(10→32)]`（`5D + 64`），分類 `17` 類技能與 `4` 種語氣（`required`, `preferred`, `mentioned`, `negated`）。

#### D. Tier-1 複合損失、CORAL 資歷、雙欄 Meta 與 `QualityFlagHead`（[`model_v95_tier1.py`](../src/model_v95_tier1.py)）
Tier-1 分支遵循實證確立的**「只讀不回傳（Read-Only Attention）」**原則（反向回饋會傷及主職類），各自以獨立 `_MultiQueryAttnPool(D, n_queries=2, hidden=128)` 抽取表徵：

![Tier-1 Multi-Task Composite Loss](equations/eq05_tier1_composite_loss.png)

- **Seniority（`CORAL` + `has_gate` + 5 重 MS-Dropout）**：結合二元 `has_gate`（有無揭露資歷）、6 類 CE 與共享權重 CORAL 累積序數 logits（`coral_bias` 初始化線性遞減 `1.2` 至 `-1.2`）及 5 重 Multi-Sample Dropout（`0.10..0.30`）。
- **AI Adoption（`Focal` + `Soft Ordinal L1`）**：逆類別權重 `[1.0, 1.4, 2.0, 2.5]` 搭配 Focal `γ = 1.5` 與期望階 `SmoothL1`（`0.15`），且 `ai_attn_pool` 對 `NOISE`/`NEGATED` token 嚴格施加 `−∞` 遮罩。
- **雙欄防偏誤遮罩 Meta**：`company_name` 與 `industry_raw` 經共享骨幹 `encode_short_text` 編碼（以 `(attn > 0).sum(1) > 2` 過濾空字串），訓練期隨機以 `co_drop_p=0.40`、`ind_raw_drop_p=0.45`、`both_meta_drop_p=0.20` 遮蔽，兼顧無欄位時的純文本能力與有欄位時的高準度。
- **梯度隔離 `QualityFlagHead`**：構造 `[v_t, v_b, v_t*v_b, |v_t−v_b|, cos(v_t, v_b), has_title, log(1+|B|)/6, log(1+|T|)/4, f_duty+req, f_noise+neg]`（`4D + 6 → 256 → 3`），顯式呼叫 **`zone_logits.float().detach()`** 阻斷梯度污染其餘 8 個任務頭；訓練時以每步 6 筆動態損壞合成批次（2 筆乾淨含 Hybrid 難負例 + 2 筆跨 JD 錯配 + 1 筆模板損壞 + 1 筆真實 `flagged_train`，權重 `[1.0, 1.4, 1.8]`，label smoothing `0.03`）訓練。

#### E. 最佳化體制轉換理論：`PCGrad` vs 潔淨資料高可塑性（[`train_v8.py`](../src/train_v8.py)）
在雜訊銀標雙任務時期，於 unscaled FP32 計算技能梯度 `g_s` 與職類梯度 `g_r` 的對稱梯度投影：

![Symmetric Encoder-Only PCGrad Projection](equations/eq06_pcgrad_projection.png)

在雜訊銀標階段拿掉 `PCGrad` 會讓 Skill F1 跌 `-3.05 pp`、CJK Recall 跌 `-8.04 pp`；但進入潔淨全人工 9 任務後，過強的梯度投影會鎖死新任務可塑性，因此改為關閉 `PCGrad` 並採用 **Stage-1 Head Warmup（`350–500` 步）+ High-Plasticity Warm-Start（`enc_lr=2.2e-5`, `t1_lr=2.2e-4`）+ `EMA (decay=0.996)`**（或 `768d` 從頭訓練），方能同時突破 Tier-1 與 Golden 技能指標。

#### F. Float64 校準與異常值感知 Per-Channel Mixed INT8 量化（[`role_calibration.py`](../src/role_calibration.py)、[`export_onnx_v97.py`](../src/export_onnx_v97.py)）
1. **Float64 階層溫度校準**：修正 FP32 L-BFGS-B 梯度下溢凍結問題，於 `dev` 擬合 `(T1, T2, α)`，使 ECE 大幅下降 **`-45.9%`**（`0.0401 → 0.0217`）。
2. **Per-Channel Mixed INT8**：實驗證實 12 層 Transformer `FFN output.dense` 存在極端逐通道離群值，若僅保留頭部為 FP32 仍會有 `3.992` Logit 漂移；將 **`FFN output.dense` 與所有任務頭保留為 FP32**，其餘編碼器 `MatMul`/`Gemm` 採用 **`per_channel=True`（x86 `reduce_range=True`）** 搭配 `QuantizedWordEmbedding`（per-row `int8` + `float16` scale，250k 詞表由 `~384 MB` 壓至 `~97 MB`），即可將最大 L2 Logit 漂移大減 **`-78.0%`**（`3.973 → 0.873`）並完整保留精度。

### 2.4 V11 Fast 正式架構（`XDataUnifiedModelV11Fast` — 體積縮小 `4.6×`、速度提升 `3.5×–3.7×`）

為在不犧牲 V10.0 九頭多任務精度的前提下大幅降低 Cloud Run CPU 延遲與冷啟動下載成本，**V11.0（`Exp 15`, Arm 3 v9）** 導入六項結構與匯出升級（[`model_v11_fast.py`](../src/model_v11_fast.py)、[`raw_chunker_v11.py`](../src/raw_chunker_v11.py)、[`vocab_pruner_v11.py`](../src/vocab_pruner_v11.py)、[`export_onnx_v11.py`](../src/export_onnx_v11.py)）：

1. **`6L + FFN-2048` 蒸餾學生與 `OutlierClippedQAT`**：編碼器層數減半（`12L → 6L`）、FFN 縮窄（`3072 → 2048`），並於蒸餾訓練插入可折疊的 `ffn_outlier_clip_val = 6.0` 量化感知閘門，使 **全部 6 層 `FFN output.dense`** 都能安全量化為 Per-Channel INT8（ONNX 內零剩餘 FP32 編碼器 MatMul）。
2. **`250K → 50K` 裁剪雙語詞表（`vocab_pruner_v11.py`）**：依語料詞頻保留前 50,000 個繁中、英文與技術子詞，`tokenizer.json` 由 `17.1 MB → 1.96 MB`（`-88.5%`），詞嵌入表縮小約 `5×`。
3. **句界對齊打包（`overlap=0`）與原生 2D 有效視窗打包（`raw_chunker_v11.py`）**：沿句尾／換行／項目符號切分而不重複字元，並將變長批次攤平為 `[N_active_windows, L_batch]` + `doc_ids` + `win_pos_ids`，徹底消除矩形 `[B, max_K, max_L]` 批次中 `28%–42%` 的空 padding 視窗。
4. **分離式 2 層 `LightweightMetaEncoder`（`14.17 MB` INT8）與 LRU 快取**：修復 V10.0 單圖匯出把 12 層編碼器重複追蹤 3 次的瓶頸；`company_name` 與 `industry_raw` 改由獨立 `2L/256d` INT8 編碼器計算一次並存入執行緒安全 LRU 快取（`4,096` 筆，實測命中率 `47.6%`）。
5. **`SharedMultiQueryAttnPool`**：將 5 個獨立的 Tier-1 多查詢注意力池化（`ind`, `sen`, `mgr`, `ai`, `sec`）合併為單一矩陣投射 `[N_win, L, total_q]`，減少 CPU kernel 排程開銷。
6. **凍結骨幹 `HybridSpanRefinerV11` + 獨立 `span_zone_head`**：為拉回逼近 V10.0 的原文技能 Span F1 同時保證 Role、Tier-1 與 QualityFlag **bit-exact 零退化**，最終精煉階段凍結骨幹與所有文件級任務頭，僅以輕量殘差模組（3 層膨脹深度捲積 `d = 1, 2, 4` + GLU 門控 + 1 層 `256d` 多頭自注意力 + 獨立 `span_zone_head`）於 `BandedSpanHeadV7` 前精煉 `h_span`。

最終分離式 INT8 ONNX 套件（`xdata_v11_main_int8.onnx` `117.6 MB` + `xdata_v11_meta_encoder_int8.onnx` `14.2 MB` + `span_heads.npz` `6.1 MB` + `tokenizer.json` `1.96 MB` + `acl_calibration.npz` `1.48 MB` + manifest）總計 **`135.19 MB`**，可由 [`src/build_v110_prod_bundle.py`](../src/build_v110_prod_bundle.py) 一鍵重現建置。
