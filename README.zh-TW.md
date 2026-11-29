# multitask-jd-understanding

[English](./README.md) | **繁體中文**

**XData 雙語多任務職缺理解統一模型** 的完整端對端訓練、統計校準、Zero-Gemini 主動持續學習（ACL）、控制變因消融基準套件與 Per-Channel Mixed INT8 ONNX 匯出管線。

> **儲存庫定位與 PR 開發規範**：本個人儲存庫（[`tyllersun/multitask-jd-understanding`](https://github.com/tyllersun/multitask-jd-understanding)）自 `Xchange-Taiwan/xdata-model-training` 鏡像複製並獨立演進，作為本統一職缺理解模型後續研究迭代與 Pull Request 的主要開發基地。
>
> **檔案追蹤政策**：大型模型權重（`*.pt`、`*.onnx`、`*.safetensors`、`onnx_bundle_*/`）、Tokenizer（`checkpoints/tokenizer/`）、`.npz` 校準包（`acl_calibration.npz`）與原始／標註資料集（`data/`、`shadow/`、`*.jsonl`）均透過 [`.gitignore`](.gitignore) 嚴格排除於 Git 之外；Git 僅追蹤訓練／匯出／校準程式碼、單元測試、技術專論、論文圖表、渲染公式圖卡、ONNX I/O 契約與輕量 JSON 評測報告。

---

## 核心效能比較總覽

![依具體改動區分之關鍵效能基準長條圖](docs/figures/fig0a_hero_performance_overview.png)

![跨範式參數效率與多任務屬性擴展長條圖](docs/figures/fig0b_milestone_multitask_bars.png)

| 核心能力 | 評測範圍與訓練配置 | 實證關鍵成果 |
|---|---|---|
| **主要職類分類（`L2` / `CLEAR`）** | `Tier1_Test (1,633)` / `Golden (300)`（`105K Wave 4` 81 類 / `95K`, 768d） | **`0.8834`**（`MF1 0.8143`, `L1 0.9280`） / **`0.8419`–`0.8454`**（`CLEAR 0.9402`） |
| **V5 93 類職類體系擴展** | `v5_new12_test (648)` / V4 遮罩 `Tier1_Test (400)`（`145K Wave 5`, Exp 14） | New-12 **`87.77%`** MF1（Acc `81.05%`）、OOT 召回 **`95.00%`**、AUROC **`0.9697`**；V4 遮罩 **`0.8725`** |
| **正式 INT8 ONNX 套件** | `Tier1_Test (1,633)` / `Golden (300)`（75K 神經 AL + 768d Mixed INT8） | **`0.8728`**（7 筆 `title_rule` 衝突贏 `6` 筆 vs 規則 `0` 筆） / **`0.8247`**（`CLEAR 0.9348`） |
| **Split Conformal 單例直出（`local_accept`）** | `Tier1_Test (1,633)`，`α = 0.08`（75K / 95K ACL 校準） | **`76.6%`–`77.46%`** 覆蓋率下達 **`94.52%`–`94.96%`** 準確率 |
| **階層式 L1 保底（`local_accept_l1_only`）** | `Tier1_Test`，`2 ≤ \|C_α(x)\| ≤ 3` 且同 L1 | **`98.0%`–`98.58%`** L1 準確率（`152` / `143` 筆保底樣本） |
| **Hybrid OSR（開放集拒答）** | `dev` / `Tier1_Test` / `Golden (300)`（75K INT8 ACL） | AUROC **`0.9987`** / **`0.9591`**（`Rec@95%Ret 85.7%`） / **`0.9145`**（`Rec@95%Ret 66.7%`，原生 3.0 倍） |
| **7D KG Skill-PMI OSR 校準** | `Wave 4 (9,940)` 5-fold GroupKFold | `@98%` OOT 召回下 In-Tax 誤報率由 **`27.37% → 23.04%`**（`-4.33 pp`） |
| **原文技能 Span 抽取** | `Golden (300)` 內文技能（`145K V5` / `95K` / `75K` 對比純字典） | **`64.58%`**（Relaxed **`69.32%`**） / **`64.47%`** / `63.89%` INT8 對比字典 `19.53%`；**`0%`** 原文幻覺 |
| **全庫 837K 職缺重標記（V10.0）** | `837,573` 筆 DB 職缺（`811,572` 筆去重文本，V9.9 → V10.0 93 類） | OOT 率 **`8.46% → 5.60%`**（淨減 `23,918` 筆，`-33.8%` 相對降幅）；12 新類捕獲 **`32,968`** 筆、技能覆蓋 **`97.10%`** |
| **Tier-1 屬性（`Industry` / `Sen` / `Mgr` / `AI`）** | `Tier1_Test (1,633)`（768d 骨幹與 95K 多來源補洞） | Ind **`0.6969 / 0.6724 MF1`**、Sen **`0.7297`**、Mgr **`0.7205`**、AI Cal **`0.8021`** |
| **QualityFlag 資料異常偵測** | `20` 筆真實未見異常 + `1,633` 乾淨（`384d` / `75K 768d`） | Real AUROC **`0.9617`**（`R@FPR1% 75.0%`） / **`0.9528`**（`R@FPR2% 75.0%`）；Synth **`0.9684`** |
| **Per-Channel Mixed INT8 量化** | `384d` (`137.8 MB`) / `768d` (`602.7` & `602.46 MB`) | 最大 L2 Logit 漂移大降 **`-78.0%`**（`3.973 → 0.873`）；CPU 加速 `1.245x`（`0.855` vs `0.850` FP32） |
| **參數量與推論延遲效率** | 動態分窗單一編碼器（`121.4M`）對比雙模型 `XLM-R-base`（`556M`） | Role MF1（`0.8974` vs `0.8744`）與 Skill F1 雙雙反超，且 GPU 延遲降低 **`-39.6%`** |

---

## 目錄

- [1. 問題對方法總覽對照表（Problem → Method → Theory → Impact）](#1-問題對方法總覽對照表problem--method--theory--impact)
- [2. 端對端系統架構、張量維度與核心數學理論](#2-端對端系統架構張量維度與核心數學理論)
- [3. Zero-Gemini ACL 校準、Hybrid OSR 與主動學習飛輪理論](#3-zero-gemini-acl-校準hybrid-osr-與主動學習飛輪理論)
- [4. 完整實證基準與消融研究結果](#4-完整實證基準與消融研究結果)
- [5. 資料演進史（149.1K 潔淨切分）、零洩漏治理與 V4→V5 職類體系](#5-資料演進史1491k-潔淨切分零洩漏治理與-v4v5-職類體系)
- [6. 檔案結構、ONNX I/O 契約、CLI 指令、CI 與參考文獻](#6-檔案結構onnx-io-契約cli-指令ci-與參考文獻)

---

## 1. 問題對方法總覽對照表（Problem → Method → Theory → Impact）

在大型繁體中文與跨語系招聘資料平台上，若全面依賴前沿 LLM API 掃描 820k 筆職缺，單輪推論成本高達 `USD 428–960` 且延遲達 `350–900 ms`。然而要將單一輕量本地編碼器推進至高精度與零幻覺推論，實務上必須解決 14 個具體痛點；下表完整對應每個問題、解法、理論機制與量化收益：

| # | 實務痛點 / 失敗模式 | 提出的方法 | 核心機制與理論 | 量化實證影響 |
|---:|---|---|---|---|
| **1** | **512-token 截斷懸崖**：超長 JD 尾端技能大量遺漏（固定 4 窗打包英文截斷遺漏 `4.07%`） | **`SP-DyChunk` 顯著性動態分窗**（[`raw_chunker_v9.py`](raw_chunker_v9.py)） | 顯著性打分保留核心段落（`K_train ≤ 6`, `K_infer ≤ 8`, `L ≤ 384`, `96` 字元重疊），精確維護原文偏移 | 截斷遺漏大降 **`-98.9%`**（`62 → 0`）；T4 延遲降 **`-39.6%`**（`13.14 → 7.94 ms/doc`） |
| **2** | **無位置跨窗注意力置換對稱盲點**：把福利宣傳混入主職責 | **`1D ChunkRoPE` + 零初始化閘門**（[`model_v9.py`](model_v9.py)） | 2 層 Pre-LN Cross-Chunk Transformer 沿視窗軸套用無參數 `1D SinusoidalRoPE` + `tanh(g_ctx)` | Role Macro-F1 **`+0.56 pp`**（`87.74% → 88.30%`）、超長技能召回 **`58.57%`**（`+3.25 pp`） |
| **3** | **公司簡介／福利與否定句污染池化與技能分數** | **`LatentZoneSalienceHead` + `ZoneGatedRoleHeadV9`** | 5 類 token 語意區（`NOISE, NEGATED, REQ, DUTIES, SOFT`）、`1 − p_NOISE` 對數門控與夾限 `invalid_zone_pen` | 控制消融 OOT 召回拉回 **`60.98%`**；否定詞洩漏壓至 **`1/11`–`2/11`** |
| **4** | **81 類長尾不平衡、兄弟職類混淆與 OOT 原型坍縮** | **球面原型空間 + `OnlineSphericalEMeansOOT`** | Logit Adjustment + Sibling/Top-3 邊際損失 + 餘弦退火球面 EMA + 僵死原型正交切分（`dead_frac=0.18`） | 防止原型坍縮，推動長尾 / New-18 準確率達 **`94.96%`** |
| **5** | **BIO 標註在中文技能完全崩潰**（CJK R `0.0005`）、`O(L²)` 記憶體爆炸與 **`36.2%` 銀標漏標毒害** | **兩階段帶狀 PU GlobalPointer**（[`model_v7.py`](model_v7.py)） | 線性記憶體 `O(K · L · W)`（`W=12/14`）RoPE 雙線性提案 + ZLPR/Circle Loss 搭配 PU 詞典忽略遮罩與否定邊際 `0.45` | Golden 技能 F1 由 **`31.46% → 64.47%`**，維持 **`0.00%`** 原文幻覺 |
| **6** | **雜訊銀標多任務梯度衝突** vs **乾淨 8 任務微調可塑性鎖死** | **體制感知最佳化：`PCGrad` vs 高可塑性 Warm-Start** | 雜訊銀標用 Encoder-Only 對稱 `PCGrad`；潔淨 9 頭改用 Head Warmup + `enc_lr=2.2e-5` + EMA `0.996` | 銀標移除 PCGrad 使 CJK R 暴跌 `-8.04 pp`；高可塑性微調創 Golden 技能 **`0.6090`** |
| **7** | **線性頭學不動 Tier-1**、反向回饋傷主職類與 **`384d` 容量上限** | **只讀多查詢注意力（`384d`/`768d`）+ 雙欄 Meta**（[`model_v95_tier1.py`](model_v95_tier1.py)） | 任務專用 `_MultiQueryAttnPool`、CORAL 資歷、Focal+序數 AI、次要職類+Hybrid Gate、`e5-base 768d`、雙欄遮罩（`0.40/0.45/0.20`） | `768d` 擴容推動 Ind MF1 **`0.6724`（`+13.68 pp`）**、Sen **`0.7297`**、Mgr **`0.7164`**、純文字 Ind **`+3.20 pp`** |
| **8** | **爬蟲職稱內文錯配（`77.1%`）**、畸形文（`22.9%`）與 **標註密度漂移** | **`QualityFlagHead` + 外科式分頭損失遮罩**（[`model_v95_tier1.py`](model_v95_tier1.py)） | `zone_logits.detach()` 零梯度防火牆 + 每步 6 筆動態損壞合成 + `sen/mgr/skill_pos` 獨立 0/1 遮罩 | Real QF AUROC **`0.9617`**（`384d`） / **`0.9528`**（`75K 768d`）；Synth **`0.9684`** |
| **9** | **FP32 L-BFGS-B 下溢凍結**導致機率嚴重失校（`ECE=0.0401`） | **Float64 雙層溫度校準**（[`role_calibration.py`](role_calibration.py)） | 於 `dev` 以 Float64 最佳化 `(T1, T2, α)`，徹底消除 softmax 梯度下溢 | ECE 大降 **`-45.9%`**（`0.0401 → 0.0217`），完全不需重訓 |
| **10** | **`39.4%` 中文測試技能為零樣本**且 `31.0%` 落在次門檻區間 `[-1.50, -0.45)` | **雙字集門檻解碼（Script-Aware Dual Threshold）** | 於 `dev` 分別校準英文與中文門檻 `(thr_ascii, thr_cjk)`，補償 CJK 低頻分數偏保守問題 | 不重訓直接提升 Golden CJK F1 **`+3.75 pp`**（CJK R `+4.98 pp`、機電 `+10.80 pp`） |
| **11** | **12 層 `FFN output.dense` 逐通道離群值**導致傳統 INT8 崩潰（`3.973` 漂移、`-9.37 pp` CJK R） | **Per-Channel Mixed INT8 + `QuantizedWordEmbedding`**（[`export_onnx_v97.py`](export_onnx_v97.py)） | `per_channel=True` + x86 `reduce_range=True`、保留 `FFN output.dense` 與任務頭為 FP32、250k 詞表壓至 `~97 MB` | Max L2 漂移大降 **`-78.0%`**（`3.973 → 0.873`）、Role MF1 **`88.87%`**（反超 FP32）、CPU 加速 `1.245x` |
| **12** | **無 Gemini API 配額下仍需有限樣本誤差保證之本地直出路由** | **Split Conformal Prediction (LAC) + 同 L1 保底**（[`build_v97_acl_calibration.py`](build_v97_acl_calibration.py)） | 依融合聯合機率之 LAC 不符合度分數估計有限樣本分位數 `q̂_{1−α}`，區分 Singleton 直出與同 L1 保底 | **`76.6%`–`77.46%`** Singleton 覆蓋達 **`94.52%`–`94.96%`** 準確率；同 L1 保底達 **`98.0%`–`98.58%`** |
| **13** | **原生 `p_oot` 過度自信**、OOT 原型坍縮與樣本內馬氏距離洩漏 | **OOF Hybrid OSR（4D / 7D KG Skill-PMI）**（[`build_v97_acl_calibration.py`](build_v97_acl_calibration.py)） | `0.75` 坍縮原型過濾 + 分層 5 折 OOF Ledoit-Wolf 馬氏距離 + Free Energy + 球面邊際 + `p_oot`（+ 選配 7D Skill-PMI）非負融合 | Golden OOT `Rec@95%Ret` **3.0 倍**（`22.2% → 66.7%`）；7D Skill-PMI 再降 `@98%` 誤報 **`-4.33 pp`** |
| **14** | **跨平台公司／集團別名洩漏（`13.26%`/`17.16%`）**、銀標毒害與災難遺忘 | **KG 防洩漏主動學習飛輪**（[`active_learning/flywheel_sampler.py`](active_learning/flywheel_sampler.py)） | 5 訊號 AL 評分 + 64-bit SimHash + `KgCompanyResolver` 實體／集團封鎖 + Silver-Poison Guard + 70/30 Replay + 8 道閘門 | `15%` 預算即達全量 `99%` Macro-F1；`50%` 預算（`0.9116`）反超 `100%` 雜訊全池（`0.9097`） |

---

## 2. 端對端系統架構、張量維度與核心數學理論

### 2.1 九大聯合輸出空間與系統架構圖

給定單筆原始職缺 `x = (t, b, c_name, r_ind)`，其中 `t` 為職稱、`b` 為完整多段落內文（常見 `500–5,000` 字元且中英夾雜）、`c_name` 為可選公司名稱、`r_ind` 為可選站方原始產業字串，`XDataUnifiedModelV95`（[`model_v95_tier1.py`](model_v95_tier1.py)）僅需一次前向編碼即聯合輸出 **8 項業務任務 + 1 項底層潛在區域（共 9 個頭部）**：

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

![XData 端對端多任務系統架構圖](docs/figures/fig1_v96_architecture.svg)

* **圖 1（[`fig1_v96_architecture.svg`](docs/figures/fig1_v96_architecture.svg)）**：`XDataUnifiedModelV95` 端對端 9 頭架構（支援 `384d` 與 `768d`），呈現 `SP-DyChunk` 動態分窗、`RotaryCrossChunkFusionV9`（`1D ChunkRoPE`）、`LatentZoneSalienceHead`、`ZoneGatedRoleHeadV9`、`BandedSpanHeadV7`、只讀 Tier-1 多查詢注意力、雙欄 Meta 融合與梯度隔離 `QualityFlagHead`。（早期雙任務架構圖見 [`docs/v8-architecture.svg`](docs/v8-architecture.svg)。）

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

![四大核心演算法機制深研圖](docs/figures/fig2_mechanisms_deep_dive.svg)

* **圖 2（[`fig2_mechanisms_deep_dive.svg`](docs/figures/fig2_mechanisms_deep_dive.svg)）**：四大核心演算法機制圖解——**(A)** `SP-DyChunk` 顯著性剪枝與 `1D ChunkRoPE`、**(B)** `O(K · L · W)` `BandedSpanHeadV7` 與 PU 遮罩、**(C)** 球面職類原型與 `OnlineSphericalEMeansOOT` 正交分裂、**(D)** 雙欄遮罩 Meta 與動態 token 損壞合成。

### 2.3 核心數學原理剖析

#### A. `SP-DyChunk` 與 `1D ChunkRoPE` 跨窗融合（[`raw_chunker_v9.py`](raw_chunker_v9.py)、[`model_v9.py`](model_v9.py)）
內文按段落合併至 `max_seg_chars = 550` 並保留 `WINDOW_OVERLAP_CHARS_V9 = 96` 字元重疊，每窗強制前置 `query: [title] <標題>` 並追蹤精確字元偏移 `(raw_char_start, raw_char_end)`（`L ≤ 384`）。視窗 `0` 無條件保留，其餘超出預算（訓練 `MAX_WINDOWS_V9_TRAIN = 6`、推論 `MAX_WINDOWS_V9_INFER = 8`）的段落依顯著性打分排序（基礎分 `1.0`、職責/條件標題 `+2.0`、福利/公司介紹/反歧視 `-1.5`、`≥ 3` 個 ASCII 技術詞 `+0.6`、證照/實作動作詞 `+0.5`，下限 `0.05`）。

對第 `k ∈ {0, ..., K − 1}` 窗建構摘要向量 `x_k = 0.5 · h_{k,0} + 0.5 · v_{mean,k}`，經 2 層 Pre-LN Transformer（沿視窗軸 `k` 對 `Q`/`K` 施作無參數 `1D SinusoidalRoPE`，每頭維度固定 `d_h = 64`），最後透過**零初始化**通道閘門 `g_ctx` 回融（確保 Warm-Start 第 0 步為嚴格恆等映射）：

![Cross-Chunk Gated Fusion Equation](docs/equations/eq01_chunkrope_fusion.png)

#### B. 球面職類原型與 `OnlineSphericalEMeansOOT`（[`model_v9.py`](model_v9.py)、[`train_v6.py`](train_v6.py)）
`ZoneGatedRoleHeadV9` 以 `1 − p̄_NOISE,k` 抑制廣告／福利視窗的權重，將 `[v_title, v_body0, v_body1, v_chunk_gated, has_title]`（`4D + 1 → D`）L2 正規化為單位球面向量 `z_doc ∈ 𝕊^(D−1)`，再與 `81` 個 L2、`16` 個 L1 及 `24` 個 OOT 原型計算溫度縮放餘弦相似度（初值 `log 20` / `log 16`）。

為避免 `M = 24` 個 OOT 原型坍縮，`OnlineSphericalEMeansOOT` 於每批真實 OOT 樣本進行球面最近鄰指派並以餘弦退火學習率（`α_max = 0.12`, `α_min = 0.015`）EMA 更新；每 `revive_every = 50` 步檢查累計分配數，若低於 `0.18 · N̄`（`dead_frac = 0.18`），則取最大捐贈原型 `c_donor` 沿隨機單位正交切向量 `n_⊥` 分裂復活：

![Cosine-Annealed Spherical OOT EMA Update](docs/equations/eq02_spherical_emeans_ema.png)

![Dead OOT Prototype Orthogonal Splitting](docs/equations/eq03_orthogonal_split.png)

主職類複合損失結合 Logit-Adjusted 階層式 CE（L1 權重 `0.50`）+ Sibling Margin（`0.35`, `m=0.18`）+ Top-3 Hard-Confusion Margin（`0.50`, `m=0.20`）+ 雙向 OOT Margin（`0.55`, `m=0.16`）+ 原型正交正則（`0.08`）。

#### C. 非對稱 PU 帶狀 GlobalPointer（[`model_v7.py`](model_v7.py)）
Stage 1 將候選跨度限制於帶寬 `w ∈ {0, ..., W − 1}`（`W=12`，記憶體由 `O(K · L²)` 降至線性 `O(K · L · W)`），以 1D RoPE 雙線性打分（`gp_dim=64`）並扣除夾限於 `[0.0, 5.0]`（初值 `1.5`）的 `NOISE`/`NEGATED` log-odds 懲罰。為消除 `36.2%` 銀標假陰性漏標毒害而不傷害召回，詞典命中的未標記候選 `U` 自負集合排除（`pu_ign`），同時對明確否定／硬負例 `H_neg` 施加額外邊際 `δ_neg = 0.45`：

![Asymmetric PU Banded GlobalPointer Loss](docs/equations/eq04_pu_globalpointer_loss.png)

Stage 2 將通過門檻的區間 `[s, e]` 拼接 `[h_s, h_e, h_mean, h_left6, h_right6, width_emb(32), zone_proj(10→32)]`（`5D + 64`），分類 `17` 類技能與 `4` 種語氣（`required`, `preferred`, `mentioned`, `negated`）。

#### D. Tier-1 複合損失、CORAL 資歷、雙欄 Meta 與 `QualityFlagHead`（[`model_v95_tier1.py`](model_v95_tier1.py)）
Tier-1 分支遵循實證確立的**「只讀不回傳（Read-Only Attention）」**原則（反向回饋會傷及主職類），各自以獨立 `_MultiQueryAttnPool(D, n_queries=2, hidden=128)` 抽取表徵：

![Tier-1 Multi-Task Composite Loss](docs/equations/eq05_tier1_composite_loss.png)

- **Seniority（`CORAL` + `has_gate` + 5 重 MS-Dropout）**：結合二元 `has_gate`（有無揭露資歷）、6 類 CE 與共享權重 CORAL 累積序數 logits（`coral_bias` 初始化線性遞減 `1.2` 至 `-1.2`）及 5 重 Multi-Sample Dropout（`0.10..0.30`）。
- **AI Adoption（`Focal` + `Soft Ordinal L1`）**：逆類別權重 `[1.0, 1.4, 2.0, 2.5]` 搭配 Focal `γ = 1.5` 與期望階 `SmoothL1`（`0.15`），且 `ai_attn_pool` 對 `NOISE`/`NEGATED` token 嚴格施加 `−∞` 遮罩。
- **雙欄防偏誤遮罩 Meta**：`company_name` 與 `industry_raw` 經共享骨幹 `encode_short_text` 編碼（以 `(attn > 0).sum(1) > 2` 過濾空字串），訓練期隨機以 `co_drop_p=0.40`、`ind_raw_drop_p=0.45`、`both_meta_drop_p=0.20` 遮蔽，兼顧無欄位時的純文本能力與有欄位時的高準度。
- **梯度隔離 `QualityFlagHead`**：構造 `[v_t, v_b, v_t*v_b, |v_t−v_b|, cos(v_t, v_b), has_title, log(1+|B|)/6, log(1+|T|)/4, f_duty+req, f_noise+neg]`（`4D + 6 → 256 → 3`），顯式呼叫 **`zone_logits.float().detach()`** 阻斷梯度污染其餘 8 個任務頭；訓練時以每步 6 筆動態損壞合成批次（2 筆乾淨含 Hybrid 難負例 + 2 筆跨 JD 錯配 + 1 筆模板損壞 + 1 筆真實 `flagged_train`，權重 `[1.0, 1.4, 1.8]`，label smoothing `0.03`）訓練。

#### E. 最佳化體制轉換理論：`PCGrad` vs 潔淨資料高可塑性（[`train_v8.py`](train_v8.py)）
在雜訊銀標雙任務時期，於 unscaled FP32 計算技能梯度 `g_s` 與職類梯度 `g_r` 的對稱梯度投影：

![Symmetric Encoder-Only PCGrad Projection](docs/equations/eq06_pcgrad_projection.png)

在雜訊銀標階段拿掉 `PCGrad` 會讓 Skill F1 跌 `-3.05 pp`、CJK Recall 跌 `-8.04 pp`；但進入潔淨全人工 9 任務後，過強的梯度投影會鎖死新任務可塑性，因此改為關閉 `PCGrad` 並採用 **Stage-1 Head Warmup（`350–500` 步）+ High-Plasticity Warm-Start（`enc_lr=2.2e-5`, `t1_lr=2.2e-4`）+ `EMA (decay=0.996)`**（或 `768d` 從頭訓練），方能同時突破 Tier-1 與 Golden 技能指標。

#### F. Float64 校準與異常值感知 Per-Channel Mixed INT8 量化（[`role_calibration.py`](role_calibration.py)、[`export_onnx_v97.py`](export_onnx_v97.py)）
1. **Float64 階層溫度校準**：修正 FP32 L-BFGS-B 梯度下溢凍結問題，於 `dev` 擬合 `(T1, T2, α)`，使 ECE 大幅下降 **`-45.9%`**（`0.0401 → 0.0217`）。
2. **Per-Channel Mixed INT8**：實驗證實 12 層 Transformer `FFN output.dense` 存在極端逐通道離群值，若僅保留頭部為 FP32 仍會有 `3.992` Logit 漂移；將 **`FFN output.dense` 與所有任務頭保留為 FP32**，其餘編碼器 `MatMul`/`Gemm` 採用 **`per_channel=True`（x86 `reduce_range=True`）** 搭配 `QuantizedWordEmbedding`（per-row `int8` + `float16` scale，250k 詞表由 `~384 MB` 壓至 `~97 MB`），即可將最大 L2 Logit 漂移大減 **`-78.0%`**（`3.973 → 0.873`）並完整保留精度。

---

## 3. Zero-Gemini ACL 校準、Hybrid OSR 與主動學習飛輪理論

在無外部 Gemini API 配額的環境下，系統凍結模型權重，嚴格於獨立 `dev (1,098)` 切分執行 [`build_v97_acl_calibration.py`](build_v97_acl_calibration.py)（與 `train`、`tier1_test`、`Golden 300` 完全零公司重疊），產出 `acl_calibration.npz` 與 `model_manifest.json` 併入混合 INT8 ONNX 套件：

![Zero-Gemini 主動持續學習（ACL）閉環流程圖](docs/figures/fig_acl_closed_loop.png)

### 3.1 Split Conformal Prediction（LAC）與階層式同 L1 保底

先以 Float64 溫度縮放（`T1, T2, α`）融合 L2 與 L1 logits，其中 `π(c)` 將 L2 職類 `c ∈ Y_L2` 映射至母類別 L1：

![Hierarchical L1/L2 Calibrated Joint Probability](docs/equations/eq07_joint_calibrated_prob.png)

採用 **Least Ambiguous Classifier (LAC)** 不符合度分數 `s_i = 1 − p_joint(y_i ∣ x_i)`，於獨立 in-taxonomy `dev` 校準集（`n_cal = 1,086`）依有限樣本修正式計算各風險水準 `α ∈ {0.05, 0.08, 0.10, 0.12}` 之分位數 `q̂_{1−α}` 與預測集合 `C_α(x)`，在可交換性假設下保證 `P(Y_new ∈ C_α(X_new)) ≥ 1 − α`：

![Split Conformal Quantile & Prediction Set](docs/equations/eq08_conformal_quantile_set.png)

推論期據此執行確定性路由：
- **單例直出（`local_accept`）**：當 `|C_α(x)| = 1` 時，由神經預測直接定案（可透過 `NeuralSingletonFirst` 覆寫衝突的 `title_rule` 規則）。
- **階層式 L1 保底（`local_accept_l1_only`）**：當 `2 ≤ |C_α(x)| ≤ 3` 且所有候選職類同屬單一 L1 家族時，安全降級輸出 L1 家族，避免在相似兄弟職類間硬猜出錯。
- **跨 L1／高歧義樣本**：非阻塞寫入主動學習佇列交由低成本人工／聚類覆核。

### 3.2 Out-of-Fold Hybrid OSR（4D 基礎版與選配 7D KG Skill-PMI）

因原生神經軟最大機率 `p_oot` 在未見跨領域職缺上容易過度自信，系統於單位超球面表徵 `z = z_doc / ‖z_doc‖₂` 建立非負融合 OSR 偵測器：

1. **坍縮 OOT 原型防護與重算**：凡與任一已知 L2 職類原型餘弦相似度達 `_COLLAPSED_OOT_L2_COS_MAX = 0.75`（與線上推論及 [`config/onnx_io_contract.json`](config/onnx_io_contract.json) 對齊）以上之坍縮 OOT 原型一律排除出有效集合 `M_valid`，並依每列精確球面縮放比例重算潔淨 OOT logits。
2. **分層 Out-of-Fold Ledoit-Wolf Mahalanobis 距離**：對 `dev` 樣本數 `≥ 3` 的 L2 類別建構收縮質心 `μ_c = normalize(0.5 · w_{l2,c} + 0.5 · z̄_c)` 與解析式 Ledoit-Wolf 收縮精度矩陣 `Σ̂_LW⁻¹`：

![Out-of-Fold Ledoit-Wolf Shrinkage Mahalanobis Distance](docs/equations/eq09_mahalanobis_distance.png)

   校準期間嚴格採用 **分層 Out-of-Fold 交叉驗證（`oof_cv`，最多 `5` 折）** 計算 `maha_oof`，徹底根除樣本內質心與協方差距離洩漏；最終匯出全量 `dev` 質心與 `Σ̂_LW⁻¹` 供線上推論使用。
3. **未縮放 Free Energy 分數**：

![Unscaled Free Energy Score](docs/equations/eq10_free_energy.png)

4. **球面 OOT 餘弦邊際**（僅跨非坍縮原型 `M_valid` 計算）：

![Spherical OOT Cosine Margin](docs/equations/eq11_spherical_oot_margin.png)

5. **經坍縮清理之原生 OOT 機率**：`p_oot`。
6. **選配 7D KG Skill-PMI 特徵**：當傳入知識圖譜 `role_skill_json`（`osr_skill_role_pmi`）時，對原文進行無標籤洩漏的正規表達式詞典比對，將 KG `edges_role_skill` PMI 相容度取負號得到 `neg_skill_compat_top1`、`neg_skill_compat_max_cset`、`neg_n_matched_lex_skills` 三項特徵（數值愈大代表技能與體系內職類越不匹配、越可能是 OOT）。

所有 4 維（或 7 維）訊號經 z-score 標準化後，以平衡權重 L2 正則化邏輯斯迴歸（`L-BFGS-B`、`C=0.5`）並強制 **非負權重約束（`coef_nonnegative=True`）** 擬合，在 `dev` 鎖定 `95%`（`τ_95`）與 `90%`（`τ_90`）體系內保留率閾值。

### 3.3 Multi-View `P(L1 ∣ Industry)`、KG 實體集團防洩漏與 8 道上線閘門

- **多視角交叉驗證（Multi-View Co-Testing）**：於 `dev` 估計 Laplace 平滑（`+0.5`）`18 × 16` 條件機率矩陣 `P(L1 ∣ Industry)`（跨頭衝突閾值 `< 0.05`），結合詞彙規則、原型最近鄰與聯合神經預測構成四視角交叉檢查，並依 `0.65·(1 − margin) + 0.25·mv_conflict + 0.10·osr_risk` 排序待覆核隊列。
- **KG 實體與企業集團防洩漏守衛（`KgCompanyResolver`）**：實作於 [`active_learning/flywheel_sampler.py`](active_learning/flywheel_sampler.py)，具備 fail-open 設計，將跨來源公司別名映射至標準 `company_id` 與 `group_id`，同時阻擋相同企業實體與相同企業集團的 holdout 洩漏（對 `is_agency=True` 人力仲介自動豁免同集團封鎖），並以標準 `company_id` 執行每公司多樣性上限。
- **5 訊號 AL 採樣、Silver-Poison Guard 與 8 道 Canary 閘門**：融合 L2 Margin、OSR 新穎度、稀有類別反比權重、CJK 稀疏度與超長文加權，搭配 64-bit SimHash 與 `z_doc` 餘弦去重（`0.92`）。`passes_skill_density_and_suffix_audit` 攔截長文（`≥ 300` 字）少於 `5` 個正技能或含 `> 2%` 中文詞尾雜訊列；微調採用 `70%` 歷史黃金 + `30%` 新增核准混合重播；`verify_eight_gate_promotion` 須全數通過 8 道門檻方可推進上線：
  1. 整體 Role L2（`≥ -0.003`）
  2. 長尾 / New-18 L2（`≥ -0.005`）
  3. CJK 技能召回率
  4. OOT AUROC（`≥ -0.010`）
  5. 否定技能洩漏率 `≤ 1.5%`
  6. 校準 ECE 退步容忍
  7. Tier-1 屬性非退步（`≥ -0.005`）
  8. `0` 原文幻覺且 CPU p95 延遲 `≤ 120 ms`

---

## 4. 完整實證基準與消融研究結果

> 所有基準實驗均強制執行 **公司級零重疊切分 + 5-band 64-bit SimHash 近重複剔除**（`roles_v8.jsonl`：`22,590` 筆、`2,135` 家未見公司測試集；`bodies_v8.jsonl`：`22,644` 筆、`1,997` 家未見公司測試集且 CJK 佔比 `54.2%`；`Tier1_Test`：`1,633` 筆；`Golden 300`：`300` 筆全盲人工標註含 `2,255` 技能片段）。

### 4.1 依具體改動區分之架構演化總覽

| 演進階段（具體改動內容） | 診斷出的核心瓶頸 | 架構與演算法對策 | 實證關鍵收益 |
|---|---|---|---|
| **濃縮文本雙頭 + 球面 OOT 原型** | TF-IDF 與單視窗 BERT 無法處理長文、OOT 與自由技能 Span | 濃縮文本雙頭蒸餾 + 球面 `e-means` OOT 原型（`M=24`） | 建立球面職類空間與 OOT 動態簇基礎 |
| **原文直連 `4×384` 多視窗 + 帶狀 GP** | `condenser.py` 文字重排脆性高；BIO / 稠密 GP 難負荷多視窗 | 原文直連多視窗 `4×384` + `LatentZoneSalienceHead` + `O(K·L·W)` `BandedSpanHeadV7` | `100%` 原文字元偏移還原與線性記憶體掃描 |
| **81 職類體系 + 對稱 PCGrad + F64 校準** | 負遷移（`-PCGrad`）；FP32 L-BFGS-B 下溢 | Encoder-Only 對稱 `PCGrad` + PU 遮罩 + Float64 校準 + `USD 4.67` 擴增 | Role MF1 `0.8875`、Skill F1 `0.4844`、ECE **`-45.9%`**（`0.0401 → 0.0217`） |
| **`SP-DyChunk` + `1D ChunkRoPE` + 區域門控** | `K≤4` 造成長文 `4.07%` 截斷遺漏；無序融合混入福利雜訊 | `SP-DyChunk`（`K_tr≤6, K_ev≤8`）+ 2L `1D ChunkRoPE` + `ZoneGatedRoleHeadV9` | 截斷遺漏 **`-98.9%`**；Role MF1 **`0.8974`**（勝 `556M` XLM-R）；延遲 **`-39.6%`** |
| **只讀 9 頭多查詢注意力 + 雙欄遮罩 Meta** | 線性頭學不動 Tier-1；回傳傷主職類；PCGrad 鎖死可塑性 | 只讀 `_MultiQueryAttnPool` + CORAL + 高可塑性 Warm-Start + EMA + 雙欄 Meta | Golden 技能 **`0.6090`**、HYBRID **`67.96%`**、Industry **`+9.26 pp MF1`** |
| **`QualityFlagHead` + `768d` 骨幹擴容** | 爬蟲 `77.1%` 錯配；稀疏標註漂移；`384d` 容量瓶頸 | `QualityFlagHead`（`.detach()` + 6 筆動態損壞）+ 外科遮罩 + `e5-base 768d` | `768d`：Ind MF1 **`0.6724`**、Sen **`0.7297`**、Mgr **`0.7164`**、G300 HYB **`0.6893`**；`384d` QF **`0.9617`** |
| **75K 神經 AL + Zero-Gemini ACL + Mixed INT8** | 無 Gemini API 部署需求與 `75K` 主動學習擴容 | Split Conformal (LAC) + OOF Hybrid OSR + `P(L1 ∣ Ind)` + Mixed INT8 (`602.7 MB`) | `Tier1_Test` L2 **`0.8728`**、Conformal `76.6%@94.96%`、Golden OSR **`0.9145`**、Body Skill **`63.89%`** |
| **95K 多來源補洞 + 7D KG Skill-PMI OSR** | EN 非 104 超長文、弱域中文技能、AI Integrator 與集團別名洩漏 | `94,760` 筆訓練 + `reduce_range=True` INT8 (`602.46 MB`) + `KgCompanyResolver` + 7D Skill-PMI | `Tier1_Test` L2 **`0.8747`**（`MF1 0.8027`）、Golden L2 **`0.8454`**（`CLEAR 0.9402`）、Skill **`64.47%`**、AI Cal **`0.8021`** |

### 4.2 跨範式基準與嚴格同起跑線 5 臂動態分窗消融

![跨範式基準與 5 臂動態分窗消融](docs/figures/fig3_evolution_and_fair_v9_ablation.png)

* **圖 3（[`fig3_evolution_and_fair_v9_ablation.png`](docs/figures/fig3_evolution_and_fair_v9_ablation.png)）**：**(a)** 參數量與推論延遲效率對比（`121.4M` 動態分窗模型擊敗 `556M` 雙 `XLM-R-base` 模型）；**(b)** 嚴格固定 `3,500` 步之 5 臂逐步消融歸因。

#### 跨範式基準與核心模組移除消融（[`run_kaggle_ablation_suite.py`](benchmark_study/run_kaggle_ablation_suite.py)，測試集 `2,135` Role / `1,997` Skill）

| 模型 / 消融變體 | 核心架構與方法 | 參數量 | Role L1 | Role L2 | Role MF1 | New-18 Acc | Ultra-Long L2 | OOT Rec (Ret) | Skill F1 | ASCII R | CJK R | Ultra-Long Skill F1 | 推論延遲 / 成本 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **詞彙規則 & TF-IDF 基線** | TF-IDF+LogReg / 規則字典 | 0M | 0.9099 | 0.8753 | 0.8530 | 0.8859 | — | 0.8049 (0.7876) | 0.3243 | 0.6999 | 0.2423 | — | 0.044–10.1 ms CPU / `USD 0` |
| **單窗 Linear / BIO 基線** | `E5-small` 單窗 Linear / 35-Tag BIO | 117.7M | 0.9089 | 0.8417 | 0.7019 | 0.8833 | 0.8453 | 0.6707 (0.6342) | 0.0727 | 0.1072 | 0.0005 | — | 3.18–3.63 ms T4 / `USD 0` |
| **雙獨立 `XLM-R-base` 基線** | `XLM-R-base` 單窗（雙分開模型） | 278.1M (556M) | **0.9391** | **0.9065** | 0.8744 | 0.9284 | 0.9245 | **0.8293** (0.8587) | 0.4064 | 0.4995 | 0.2399 | — | 7.01–7.47 ms T4 (2.2x) / `USD 0` |
| **4 窗擴增前基線** | Unified `K≤4`（擴增前） | 119.7M | 0.9216 | 0.8816 | 0.8770 | 0.8939 | 0.9019 | 0.6341 (**0.9562**) | 0.4269 | 0.6695 | 0.1355 | 0.5591 | 13.14–13.91 ms T4 / `USD 0` |
| **消融：移除 `PCGrad`** | 4 窗移除梯度手術（3k 步） | 119.7M | 0.9216 | 0.8850 | 0.8807 | 0.9204 | 0.9132 | 0.5732 (0.9347) | 0.4539 | 0.6744 | 0.2070 | 0.5485 | 13.13–13.94 ms T4 / `USD 0` |
| **消融：強制單視窗 (`K=1`)** | 強制單窗 384 tokens | 119.7M | 0.9260 | 0.8802 | 0.8750 | 0.9284 | 0.8755 | 0.6707 (0.9299) | 0.3442 | 0.3853 | 0.1744 | **0.1822** (`R=0.1109`) | 3.88–5.36 ms T4 / `USD 0` |
| **消融：凍結 FP32 校準** | 凍結 `t1=t2=1.0, a=0.45` (`ECE=0.0401`) | 119.7M | 0.9279 | 0.8899 | 0.8826 | 0.9363 | 0.9132 | 0.5122 (0.9518) | — | — | — | — | FP32 Unified / `USD 0` |
| **4 窗 + 銀標擴增 + F64 校準** | `K≤4` + PCGrad + `USD 4.67` 擴增 + F64 (`ECE=0.0217`) | **119.7M** | 0.9269 | 0.8899 | 0.8875 | 0.9310 | 0.9170 | 0.5000 (0.9537) | **0.4844** (`-0.45`) | 0.7242 | **0.2874** | 0.5535 (`R=0.5888`) | 13.1–13.9 ms T4 / `USD 0` |
| **舊版 Per-Tensor INT8** | Per-Tensor 動態 INT8 (`115.2 MB`) | 119.7M | 0.9226 | 0.8782 | 0.8730 | 0.9125 | — | 0.5000 (0.9508) | 0.4411 | 0.6466 | 0.1872 | — | **10.67 ms p50 CPU** / `USD 0` |
| **`SP-DyChunk` + `ChunkRoPE` + ZoneGate** | **Dynamic-`K≤8` + `ChunkRoPE` + Zone-Gate** | **121.4M** | 0.9274 | 0.8958 | **0.8974** | **0.9496** | **0.9283** | 0.5732 (0.9191) | 0.4782 (`-0.45`) | **0.7441** | 0.2756 | **0.5630** (`R=0.6195`) | **7.94 / 9.16 ms T4 (-39.6%)** / `USD 0` |
| **前沿 LLM 教師模型** | `gemini-decision-1` / `flash-lite` | Frontier | Ref | Ref | Ref | Ref | Ref | Ref | Ref | Ref | Ref | Ref | 350–900 ms / `USD 428–960` |

#### 控制預算 5 臂動態分窗消融（[`run_fair_v9_ablation.py`](benchmark_study/run_fair_v9_ablation.py)，`3,500` 步從零訓練，種子 `2028`）

| 架構漸進增量 | Params | Avg/Max Win | Role L1 | Role L2 | **Macro-F1** | **New-18 L2** | Ultra-Long L2 | **OOT Rec (Ret)** | **NLL / ECE** | Skill F1 (`-0.35`) | ASCII R (`-0.35`) | **Ultra-Long Skill F1 (R)** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1. 固定 4 窗控制組 (`K≤4`, 1L fusion)** | 119.65M | 1.56 / 4 | 92.40% | **88.80%** | 87.85% | 92.84% | 91.32% | **60.98%** (92.6%) | 0.5606 / 0.0165 | 46.87% | 70.01% | 55.02% (55.32%) |
| **2. + `SP-DyChunk` (`K_tr=6/K_ev=8`)** | 119.65M | 1.60 / 8 | 92.55% | 88.70% | 87.71% | 93.10% | 91.32% | 47.56% (**96.4%**) | **0.4898 / 0.0148** | 46.96% | 71.58% | 55.57% (57.48%) |
| **3. + 2L Pre-LN 融合 *（無 `ChunkRoPE`）*** | 121.42M | 1.60 / 8 | 92.30% | 88.50% | 87.74% | 94.16% | 91.32% | 56.10% (94.0%) | 0.5371 / 0.0280 | 46.91% | 71.68% | **55.81%** (57.71%) |
| **4. + `1D ChunkRoPE`（視窗順序編碼）** | 121.42M | 1.60 / 8 | 92.55% | **88.80%** | 88.30% | **94.43%** | **91.70%** | 51.22% (94.8%) | 0.5258 / 0.0195 | **46.97%** | 71.74% | 54.97% (**58.57%**) |
| **5. + Zone-Gated 池化（完整版）** | 121.42M | 1.60 / 8 | **92.84%** | 88.70% | **88.59%** | **94.43%** | **91.70%** | **60.98%** (93.4%) | 0.5272 / 0.0180 | **46.97%** | **71.86%** | 55.66% (57.39%) |

### 4.3 零重訓瓶頸診斷：CJK 稀疏度、混合精度異常值量化與 8 法 OSR

![零重訓瓶頸診斷：CJK 稀疏度、量化帕累托與 OSR](docs/figures/fig4_cjk_quant_osr_diagnostics.png)

* **圖 4（[`fig4_cjk_quant_osr_diagnostics.png`](docs/figures/fig4_cjk_quant_osr_diagnostics.png)）**：**(a)** 中文零樣本稀疏性（`39.4%` 測試技能未出現於訓練集）與次門檻漏抓分層；**(b)** 量化延遲—漂移—準度帕累托前沿；**(c)** 8 種 OSR 偵測器比較。

#### CJK 技能五桶遺漏歸因（[`run_cjk_skill_diagnostic.py`](benchmark_study/run_cjk_skill_diagnostic.py)）

| 遺漏錯誤歸因桶 | 固定 4 窗 ASCII (`n=1,523`) | **固定 4 窗 CJK (`n=6,520`)** | 動態 `K≤8` ASCII (`n=1,459`) | **動態 `K≤8` CJK (`n=6,630`)** | 診斷結論 |
|---|---:|---:|---:|---:|---|
| 1. 超過 `max_span_width=12` | 2 (0.13%) | 13 (0.20%) | 2 (0.14%) | 13 (0.20%) | 排除：放寬寬度只會增加雜訊 |
| 2. 超出 4 窗截斷 | 62 (4.07%) | 28 (0.43%) | **0 (0.00%)** | **1 (0.02%)** | **被 `SP-DyChunk` 徹底解決（截斷遺漏 `-98.9%`）** |
| 3. 邊界局部重疊（`IoU ≥ 0.5`） | 405 (26.59%) | 762 (11.69%) | 395 (27.07%) | 759 (11.45%) | 銀標冗餘詞尾邊界雜訊 |
| 4. 次門檻 `[-1.50, -0.45)` | 557 (36.57%) | **2,019 (30.97%)** | 602 (41.26%) | **2,028 (30.59%)** | **透過 `(thr_ascii=-0.25, thr_cjk=-0.70)` 零重訓修復** |
| 5. 深度遺漏（`logit < -1.50`） | 497 (32.63%) | **3,698 (56.72%)** | 460 (31.53%) | **3,829 (57.75%)** | **`zero_shot_0` 佔 CJK `39.4%`（`12.23%` R）vs ASCII `16.9%`** |

於 Golden 300 不重訓直接採用雙字集門檻（`thr_ascii=-0.25, thr_cjk=-0.70`），中文 Strict F1 提升 **`+3.75 pp`**（`29.42% → 33.17%`）、CJK Recall **`+4.98 pp`**、`construction_mep` F1 **`+10.80 pp`**。

#### 混合精度與逐通道異常值量化消融（[`run_mixed_precision_quant.py`](benchmark_study/run_mixed_precision_quant.py)、[`run_quant_outlier_fix.py`](benchmark_study/run_quant_outlier_fix.py)）

| 量化方案 | ONNX 體積 | CPU 4T p50 (p95) | **Max L2 Logit 漂移** | Role L2 | **Role MF1** | **Skill F1** | **CJK R** | Healthcare R | Fin/Legal R |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. **FP32 參考基準** | 180.0 MB | 23.46 ms (144.8) | `0.000` | 88.99% | 88.75% | 48.45% | 28.74% | 31.16% | 14.21% |
| 2. 舊版 Per-Tensor `QInt8`（全 114 MatMuls） | 115.3 MB | 11.95 ms (66.8) | `3.973` | 87.58% | 86.91% | 44.65% | 19.37% | 17.52% | 8.93% |
| 3. Per-Tensor `QInt8` + FP32 Heads *（負面）* | 117.4 MB | **10.69 ms** (65.1) | `3.992` | 87.53% | 86.86% | 44.67% | 19.39% | 17.65% | 8.93% |
| 4. Per-Tensor `QInt8` + FP32 L10–11 & Heads *（負面）* | 127.5 MB | 14.08 ms (82.7) | `3.790` | 87.53% | 86.47% | 44.48% | 18.92% | 17.15% | 8.56% |
| 5. **Per-Channel `QInt8`（全 114 MatMuls）** | **115.5 MB** | 12.94 ms (66.2) | `2.487` (-37%) | 89.14% | 88.67% | 47.90% | 27.06% | 29.16% | **13.84%** |
| 6. **Per-Channel `QInt8` + FP32 Heads** *（速度帕累托）* | **117.6 MB** | **12.30 ms** (66.5) | `2.525` (-36%) | **89.19%** | 88.70% | 47.90% | 27.03% | **29.16%** | 13.66% |
| 7. Per-Channel `QUInt8` + FP32 Heads | 117.6 MB | 11.19 ms (66.1) | `2.411` (-39%) | 88.70% | 88.27% | 47.81% | 26.59% | 27.66% | 12.93% |
| 8. **Per-Channel `QInt8` + FP32 FFN `output.dense` + Heads** | 137.8 MB | 18.75 ms (100.1) | **`0.873` (-78.0%)** | **89.19%** | **88.87%** *(>FP32)* | **48.12%** *(99.3% FP32)* | **27.27%** *(+7.90 pp)* | 29.04% | 13.48% |

#### 8 法 OSR 基準（[`run_oot_osr_benchmark.py`](benchmark_study/run_oot_osr_benchmark.py)）+ 7D KG Skill-PMI

| OSR 偵測器 | 4 窗 AUROC | 4 窗 AUPR | 4 窗 Rec@95%Ret | **動態分窗 AUROC** | **動態分窗 AUPR** | **動態分窗 Rec@95%Ret** | **動態分窗 Rec@90%Ret** |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1. 原生 `p_oot_cal` *（基線）* | 0.8589 | 0.2613 | 39.02% | 0.8473 | 0.2376 | 37.80% | 54.88% |
| 2. Softmax Entropy `H(p)` | 0.8268 | 0.2626 | 37.80% | 0.7896 | 0.2408 | 35.37% | 51.22% |
| 3. `1 − MSP` | 0.8794 | 0.3355 | 52.44% | 0.8785 | 0.3063 | 46.34% | 67.07% |
| 4. `-max z_c`（Max Logit） | 0.8623 | 0.4000 | 51.22% | 0.8834 | 0.3944 | 56.10% | 67.07% |
| 5. **Energy Score** *（無狀態）* | 0.8669 | 0.4053 | 53.66% | 0.8896 | 0.4057 | **62.20%** | 67.07% |
| 6. Spherical OOT Cosine Margin | 0.8729 | 0.2920 | 47.56% | 0.8633 | 0.2631 | 41.46% | 57.32% |
| 7. **Ledoit-Wolf Mahalanobis** (`384d` emb) | 0.9188 | **0.5294** (`2.03x`) | **64.63%** | 0.9173 | **0.5137** (`2.16x`) | 65.85% | 75.61% |
| 8. **Calibrated Hybrid OSR Meta-Detector** | **0.9262** | 0.5282 | 60.98% | **0.9284** | 0.5045 | **67.07%** | **79.27%** |

加入 **7D KG Skill-PMI** 後，於 `Wave 4`（`9,940` 筆）5-fold 公司分群 GroupKFold 驗證下，將 `@98%` OOT 召回率之體系內誤報率由 **`27.37% → 23.04%`（`-4.33 pp`）**、將 `@99%` 誤報率由 **`30.34% → 27.83%`（`-2.51 pp`）**。

### 4.4 離線主動學習模擬與真實 `2K` / `20K` 去毒實證

![離線主動學習模擬與真實 2K 去毒實驗](docs/figures/fig5_active_learning_and_cascade.png)

* **圖 5（[`fig5_active_learning_and_cascade.png`](docs/figures/fig5_active_learning_and_cascade.png)）**：**(a)** 離線 AL 模擬（`17,733` 筆池中 `15%` 預算即達全量 `99%` Macro-F1，且 `50%` 預算以 `0.9116` 反超 `100%` 雜訊全池 `0.9097`）；**(b)** 真實 `2K` 人工持續學習五臂實驗於 Golden 300 之實證比較。

| 資料介入 / 訓練配置 | 潔淨人工 `n` | Golden Role L1 / **L2** | CLEAR / HYBRID L2 | **Skill Strict F1** | Skill P / R | **Dev-F1.5 R / CJK R** | Relaxed R / F1 | Silver Role L2 / CJK R |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **規則與詞典基線** | 0 | — | — | `0.3146` | 25.7% / 40.6% | — / 29.4% | — / 0.4714 | — |
| **4 窗 Mixed INT8（純銀標）** | 0 | 83.51% / 74.57% | 85.33% / 57.28% | `0.3684` | — | — | — | — |
| **AL 前動態分窗基線** | 0 | 84.5% / 76.6% | 88.0% / 57.3% | `0.4677` (`0.4524` Dual) | 45.8% / 47.8% | 54.5% / 48.0% | 60.1% / 52.5% | **89.58%** / 27.53% |
| **對照組：隨機抽樣 744 筆人工** | 744 | 86.3% / 79.4% | 90.8% / 58.3% | `0.5194` | 57.4% / 47.5% | 62.8% / 59.4% | 68.7% / 57.5% | 88.85% / 32.84% |
| **定向關鍵優先 744 筆人工** | 744 | **86.6% / 80.8%** | **91.3% / 61.2%** | `0.5259` | 57.3% / 48.6% | 62.4% / **62.0%** | 68.3% / **58.0%** | 88.70% / **33.78%** |
| **完整 2K 稽核（`1,753` 平衡 PU）** | 1,753 | **89.4% / 82.1%** | **93.5% / 61.2%** | `0.5412` (`0.5438` Dual) | 56.0% / 52.4% | 64.1% / 61.7% | 70.3% / 59.2% | 89.19% / 31.87% |
| **完整 2K + `pos_weight=1.65` *（負面）*** | 1,753 | 89.4% / 82.1% | 93.5% / 61.2% | `0.5008` (`0.5322` F1.5) | 59.3% / 43.3% | 54.9% / 49.2% | 59.9% / 57.9% | 88.85% / — |
| **20K 全去毒人工集** | 16,753 tr | **88.32% / 81.79%** | **90.22% / 66.02%** | **`0.5796`** | 52.43% / **64.80%** | **73.93% / 76.41%** | **81.51%** / **63.83%** | 87.97% / **41.45%** |

### 4.5 Tier-1 多任務擴展與 Zero-Gemini ACL 實測

![Tier-1 多任務消融與 Meta 擴展](docs/figures/fig6_v95_tier1_ablation_and_meta.png)

* **圖 6（[`fig6_v95_tier1_ablation_and_meta.png`](docs/figures/fig6_v95_tier1_ablation_and_meta.png)）**：**(a)** 依架構與資料改動累積之 Tier-1 演進軌跡；**(b)** 雙欄遮罩 Meta 三模式推論對比。

#### Tier-1 多任務擴展總表（`Tier1_Test 1,633` 與 `Golden 300`，依具體改動標記）

| 架構 / 資料具體改動 | Params (T1) | Industry Acc / **MF1** | Seniority **MF1** (MAE) | Manager **MF1** (`TrueF1`) | **AI Cal MF1** (`HN_FPR`) | SecRole **Hyb F1** (`SetF1`) | Primary Role L2 (`T1`) | **Golden L2 (CLEAR / HYB)** | **Golden Skill F1** (Relaxed) |
|---|---:|---|---|---|---|---|---|---|---|
| **無區域池化線性頭 (0+2k)** | 121.47M (0.04M) | 0.3552 / 0.2056 | 0.1629 (0.661) | 0.3304 (0.0625) | 0.3006 (`0.1273`) | 0.4235 (0.6262) | **0.8797** | 0.8213 (— / 0.6505) | 0.5920 (—) |
| **+ 區域池化與 CORAL (350+2k)** | 123.06M (1.64M) | 0.5236 / 0.4533 | 0.5935 (0.442) | 0.6354 (0.5039) | 0.6707 (`0.0636`) | 0.4943 (0.7844) | 0.8747 | 0.8247 (— / 0.6505) | 0.5965 (—) |
| **+ 跨頭反向回饋 *（負面結果）*** | 123.56M (2.13M) | 0.5242 / 0.4515 | 0.5873 (0.424) | 0.6374 (0.5060) | 0.7066 (`0.1364`) | 0.4880 (0.7794) | 0.8598 | 0.8351 (— / **0.6893**) | 0.5968 (—) |
| **+ 拿掉 PCGrad + EMA + MS-Dropout** | 123.06M (1.64M) | 0.5205 / 0.4532 | 0.6226 (0.400) | 0.6376 (0.4904) | 0.6714 (**`0.0364`**) | 0.4861 (0.7836) | 0.8685 | 0.8316 (— / **0.6893**) | 0.5961 (—) |
| **+ 只讀多查詢注意力 + 3-PCGrad** | 126.07M (4.65M) | 0.5695 / 0.5141 | 0.6230 (0.383) | 0.6660 (0.5455) | 0.6984 (`0.0455`) | 0.5730 (0.8289) | 0.8697 | 0.8282 (— / 0.6796) | 0.5946 (—) |
| **+ 只讀多查詢（`-PCGrad`, EMA）** | 125.57M (4.15M) | 0.5732 / 0.5168 | 0.6347 (0.385) | 0.6663 (0.5285) | 0.7265 (**`0.0273`**) | 0.5620 (0.8207) | 0.8722 | 0.8247 (— / 0.6796) | 0.5953 (—) |
| **+ 從頭訓練（`e5-small 384d`, 3.5k）** | 125.57M (4.15M) | 0.6032 / 0.5538 | 0.7041 (0.314) | 0.6774 (0.5316) | 0.7516 (`0.0364`) | 0.5404 (0.7760) | 0.8288 | 0.7938 (— / 0.6214) | 0.5807 (—) |
| **+ 高可塑性暖啟（`enc=2.2e-5`）** | 125.57M (4.15M) | 0.5915 / 0.5356 | 0.6983 (0.325) | 0.6835 (0.5565) | 0.6912 (`0.0455`) | 0.5744 (0.8213) | 0.8654 | 0.8247 (— / 0.6505) | `0.6090` (—) |
| **+ 雙欄遮罩 Meta 融合** | 125.97M (4.54M) | 0.6681 / 0.6282 | 0.6959 (0.323) | 0.6968 (0.5984) | 0.6566 (`0.0818`) | 0.5803 (0.8341) | 0.8697 | 0.8282 (— / 0.6796) | `0.6087` (—) |
| **+ 25K 資料與 `QualityFlagHead`（`384d`）** | 126.36M (4.94M) | 0.6754 / 0.6408 | 0.7036 (0.337) | 0.6824 (0.5428) | 0.7575 (`0.0545`) | 0.5494 (0.8006) | 0.8586 | 0.8041 (— / 0.6505) | 0.5837 (—) |
| **+ `768d` 骨幹從頭訓練（`e5-base`, 25K）** | 305.74M (13.99M) | **0.6969 / 0.6724** | 0.7297 (0.291) | 0.7164 (0.5971) | 0.7514 (`0.0636`) | 0.5625 (0.8175) | 0.8356 | 0.8179 (— / **0.6893**) | 0.6013 (—) |
| **+ 原生 `768d` 暖啟（`25K`, 450+4.5k）** | 289.35M (6.17M) | 0.6889 / 0.6578 | **0.7470 (0.260)** | **0.7225** (0.6094) | 0.7490 (`0.0455`) | 0.6006 (0.8282) | 0.8555 | 0.8247 (0.9076 / 0.6796) | 0.6046 (0.6741) |
| **+ 75K 神經 AL v1 *（稀疏標籤雜訊）*** | 289.35M (6.17M) | 0.6160 / 0.5717 | 0.6801 (0.392) | 0.6878 (0.5443) | 0.7487 (`0.0818`) | 0.4681 (0.6832) | 0.7419 | 0.6838 (0.7935 / 0.4951) | 0.4266 (0.5325) |
| **+ 75K 神經 AL 潔淨重標（`500+9k`）** | 289.35M (6.17M) | 0.6724 / 0.6362 | 0.7152 (0.308) | 0.7205 (**0.6336**) | 0.7621 (`0.1000`) | 0.6285 (0.8536) | 0.8728 | 0.8247 (0.9348 / 0.6311) | 0.6375 (`0.6835`) |
| **+ 95K 多來源補洞（`0+5.5k`）** | 289.35M (6.17M) | 0.6797 / 0.6508 | 0.7289 (0.305) | 0.6962 (0.6000) | **0.8021** (`0.0727`) | **0.6291 (0.8617)** | 0.8747 | **0.8454 (0.9402 / 0.6796)** | 0.6447 (0.6897) |
| **+ 105K Wave 4 ACL 難例（`0+4k`, 81 類）** | 289.35M (6.17M) | 0.6791 / 0.6481 | 0.7213 (0.298) | 0.6777 (0.5954) | 0.7736 (`0.0727`) | 0.6196 (0.8425) | **0.8834** | 0.8419 (0.9402 / 0.6699) | 0.6373 (0.6840) |
| **+ 145K Wave 5 V5 93 類暖啟（`400+5k`）** | 289.35M (6.17M) | 0.6712 / 0.6413 | 0.7027 (0.294) | 0.6538 (0.5683) | 0.7780 (`0.0727`) | 0.6138 (0.8204) | `0.8443*` (`0.8725` V4 遮罩) | `0.7904*` (0.9130 / 0.5825) | **0.6458 (0.6932)** |

*(註：75K INT8 ONNX 匯出於 Golden 300 達 `63.89%` Strict / `68.39%` Relaxed 內文技能 F1；`Exp 13`（`105K Wave 4`，[`報表`](benchmark_study/results/v95_tier1/exp13_v99_e5base_105k_wave4/m13_v99_e5base_105k_wave4_report.json)）創下凍結 V4 `Tier1_Test` 主職類 L2 新高（`0.8834`、L1 `0.9280`、Macro-F1 `0.8143`）。`*` `Exp 14`（`145K Wave 5 V5`，[`報表`](benchmark_study/results/v95_tier1/exp14_v100_e5base_145k_wave5_v5/m14_v100_e5base_145k_wave5_v5_report.json)）評估時，`tier1_test_1633` 與 `Golden 300` 仍採用凍結 V4 81 類標籤；抽樣實測顯示有 `5.25%` 樣本正確遷移至 12 個更細緻的 V5 新類別（如 `dental_clinic_assistant`、`skilled_trades_technician`、`sales_assistant_trade`、`real_estate_land_developer`、`general_affairs_secretary`），若限縮於 V4 81 類則 `Tier1_Test (N=400)` 準確率達 `0.8725`，且 Golden 300 `In-Tax Retention` 由 `86.25% → 93.81%`、`OOT AUROC (p_oot)` 由 `0.6544 → 0.7931`。)*

#### 雙欄 Meta 三模式推論消融（`Tier1_Test = 1,633`, Acc / MF1）

| 推論欄位可用度 | `384d` + Meta | `384d` + QF (25K) | `768d` 從頭 (25K) | `768d` 原生 (25K) | `768d` 潔淨 75K | `768d` 潔淨 95K | `768d` 105K W4 | `768d` 145K V5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Full Mode**（`Company + Raw Ind + Text`） | 0.6681 / 0.6282 | 0.6754 / 0.6408 | **0.6969 / 0.6724** | 0.6889 / 0.6578 | 0.6724 / 0.6362 | 0.6797 / 0.6508 | 0.6791 / 0.6481 | 0.6712 / 0.6413 |
| **Company-Only**（遮蔽 `industry_raw`） | 0.6565 / 0.6201 | 0.6620 / 0.6289 | 0.6908 / 0.6619 | 0.6834 / 0.6524 | 0.6852 / 0.6478 | **0.6950 / 0.6620** | 0.6938 / 0.6600 | 0.6883 / 0.6541 |
| **Text-Only Fallback**（雙欄全空） | 0.5879 / 0.5327 | 0.5836 / 0.5352 | 0.6136 / 0.5676 | 0.5977 / 0.5677 | 0.6258 / 0.5803 | **0.6289 / 0.5862** | **0.6295** / 0.5837 | **0.6295** / 0.5852 |

#### `QualityFlagHead` 異常偵測基準（`1,633` 乾淨列 vs `20` 筆真實未見異常 + `200` 筆合成）

| 模型配置 | Real AUROC | Real PR-AUC | R@FPR 1% | R@FPR 2% | Real F1（`0.5` / dev 門檻） | Synth AUROC |
|---|---:|---:|---:|---:|---:|---:|
| **`384d` + `QualityFlagHead` (25K)** | **0.9617** | **0.5943** | **0.7500** | **0.7500** | **0.6000** / — | 0.9600 |
| **`768d` 從頭訓練 (25K)** | 0.9496 | 0.4413 | 0.5500 | 0.5500 | 0.1739 / — | **0.9684** |
| **`768d` 潔淨 75K 神經 AL** | 0.9528 | 0.5381 | 0.6500 | **0.7500** | 0.5000 / 0.4375 | — |
| **`768d` 潔淨 95K 補洞** | 0.9376 | 0.5572 | 0.6500 | **0.7500** | 0.4444 / 0.4906 | — |
| **`768d` 105K Wave 4 ACL（Exp 13）** | 0.9321 | 0.5039 | 0.6000 | 0.7000 | 0.3846 / 0.4127 | 0.9583 |
| **`768d` 145K Wave 5 V5（Exp 14）** | 0.9351 | 0.4789 | 0.4500 | 0.5500 | 0.3846 / 0.3571 | 0.9400 |

#### Zero-Gemini ACL 與 INT8 線上校準實證（75K 正式套件與 [`95K INT8 校準摘要`](benchmark_study/results/v95_tier1/exp12_v98_e5base_95k_wave3/acl_calibration_int8_summary.json)）

- **75K 正式 INT8 套件（`602.7 MB`、量化 `276` 個編碼器運算元、保留 `100` 個頭部與 `FFN output.dense` 為 FP32、`1,399.39 KB` `acl_calibration.npz`）**：
  - `dev`（`n_cal = 1,086`）：Conformal `q̂_0.92 = 0.906051`；Hybrid OSR `dev_auroc = 0.9987`（`τ_95 = -1.551657`）。
  - `Tier1_Test (1,633)`：Role L2 `0.8728`（7 筆 `title_rule` 衝突贏 `6` 筆 / 規則 `0` 筆）；Conformal 單例覆蓋 `76.6%` 達 `94.96%` 準確率；`152` 筆同 L1 保底達 `98.0%`；Hybrid OSR AUROC `0.9591`（`Rec@95%Ret = 85.7%`）；Margin Top-20% 人工覆核捕獲 `64.4%` 錯誤並推升有效 L2 至 **`95.47%`**。
  - `Golden (300)`：Role L2 `0.8247`（`CLEAR 0.9348`）；Hybrid OSR AUROC `0.9145`（`Rec@95%Ret = 66.7%` vs 原生 `22.2%`）；Body Skill F1 `63.89%`（Relax `68.39%`）；未收錄詞群聚於 Top-50 / Top-200 / Top-500 提供 **`41.8x` / `21.2x` / `12.3x`** 標註槓桿。
- **95K 多來源 INT8 套件（[`onnx_int8_export_report.json`](benchmark_study/results/v95_tier1/exp12_v98_e5base_95k_wave3/onnx_int8_export_report.json)）與 ACL 實測**：
  - Per-Channel `reduce_range=True` INT8（`602.46 MB`、量化 `252` 個編碼器運算元、保留 `124` 個 FP32 節點）：200 筆對照基準獲 **`0.855` L2 準確率**（高於 FP32 `0.850`），CPU 加速 **`1.245x`**（`194.04s` vs `241.63s`，max abs 漂移 `1.10974`）。
  - `Tier1_Test` Conformal（`α = 0.05 / 0.08 / 0.10 / 0.12`）：單例覆蓋 `66.50% / 77.46% / 82.12% / 86.41%`，準確率達 **`97.32% / 94.52% / 93.18% / 92.46%`**；同 L1 保底更達 **`98.62% / 98.58% / 100.0% / 100.0%`**（`218 / 143 / 115 / 82` 筆）；`Golden 300`（`α = 0.08`）單例覆蓋 `77.33%` 達 `91.15%`、同 L1 保底達 `95.83%`。
  - OSR：`Tier1_Test` Energy AUROC **`0.9604`**、Ledoit-Wolf Mahalanobis `Rec@95%Ret = 76.19%`；`Golden 300` Ledoit-Wolf Mahalanobis AUROC **`0.9164`（`Rec@95%Ret = 66.67%`，原生 `22.22%` 的 3.0 倍）**。
  - 多視角與 HITL 投資報酬率：四視角全數一致覆蓋 `66.56%` 達 `93.01%` 準確率；依 `5% / 10% / 15% / 20%` 人工覆核低邊際樣本，可將有效 L2 由 `87.47%` 推升至 **`90.20% / 92.49% / 94.42% / 95.60%`**（`Tier1_Test`）及由 `84.54%` 推升至 **`87.29% / 89.00% / 91.75% / 93.81%`**（`Golden 300`）。
  - `10,000` 筆困難樣本稽核：`9,940` 筆乾淨困難樣本上，Role L2 `79.43%`、Conformal 集合覆蓋 `91.76%`、**Hybrid OSR 召回達 `99.52%`**（原生 `p_oot ≥ 0.5` 僅 `65.71%`）、AI Macro-F1 `83.02%`、QF AUROC `0.9308`。

### 4.6 V5 93 類體系擴展（Exp 14）與 837K 全庫正式推論審計

針對 **V9.9（Exp 13）** 全庫 `837,573` 筆線上職缺掃描揭露的 `70,850` 筆 OOT（`8.46%`），**V10.0（`Exp 14`）** 引入 Wave 5 潔淨人工標註（`54,464` 筆），將 `job-role-v4`（`81` 類）擴展為 **`job-role-v5`（`16` L1 / `93` L2）**，並採用對齊式 `81 → 93` 暖啟（12 新類以 `z_doc` 質心初始化 + `400` 步頭部暖身 + `5,000` 步聯合微調），最後於 Kaggle + Colab 平行完成全庫 `811,572` 筆去重文本（`837,573` 筆 DB 職缺）重標記（[`Exp 14 報表`](benchmark_study/results/v95_tier1/exp14_v100_e5base_145k_wave5_v5/m14_v100_e5base_145k_wave5_v5_report.json)、[`837K 全庫審計 JSON`](benchmark_study/results/v95_tier1/exp14_v100_e5base_145k_wave5_v5/v100_full_corpus_tagging_audit.json)）。

![V5 93 類盲測與 837K 全庫重標記審計圖](docs/figures/fig8_v100_v5_expansion_and_corpus_audit.png)

* **圖 8（[`fig8_v100_v5_expansion_and_corpus_audit.png`](docs/figures/fig8_v100_v5_expansion_and_corpus_audit.png)）**：**(a)** 12 個 V5 新增職業類別於公司不重疊盲測集（`v5_new12_test`, `n=648`）之 F1 表現（`New-12 Macro-F1 = 87.77%`、`OOT Recall = 95.00%`、`OOT AUROC = 0.9697`）；**(b)** 全庫 `837,573` 筆職缺 OOT 率由 V9.9（`8.46%`）降至 V10.0（`5.60%`，相對降幅 `-33.8%`）。

#### 12 個 V5 新增職業類別：盲測（`v5_new12_test`）與 837K 全庫捕獲統計

| V5 新增類別 (`role_id`) | 測試 `n` | Precision | Recall | **盲測 F1** | **全庫捕獲數** | 佔全庫% | 原先為 V9.9 OOT 數 |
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
| **總計 / New-12 彙總（`n=438` + `150` V4 對照 + `60` OOT）** | **648** | — | — | **MF1 `0.8777`** | **32,968** | **3.936%** | **19,812** |

#### 五大平台全庫品質與覆蓋率審計（`837,573` 筆 DB 職缺 / `811,572` 筆去重文本）

| 平台 (`source`) | 職缺數 | Raw 技能% | **V10.0 技能%** | **V10.0 資歷%** | V9.9 OOT% | **V10.0 OOT%** | Title-Body 不符% | 非 JD / 殘缺% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `104` | 720,913 | 33.96% | **96.93%** | 76.61% | 8.98% | **5.60%** | 0.05% | 0.73% |
| `cake` | 88,302 | 65.77% | **99.30%** | 87.00% | 5.34% | 5.77% | 0.03% | 0.35% |
| `linkedin` | 19,618 | 0.00% | **99.38%** | **88.82%** | 4.29% | 5.85% | 0.05% | 1.37% |
| `taiwanjobs` | 6,126 | 0.00% | 82.47% | 85.18% | 5.50% | **2.97%** | 0.08% | 1.00% |
| `yourator` | 2,614 | 27.16% | **86.19%** | 76.01% | 7.46% | **6.04%** | 0.42% | 11.67% |
| **全庫總計** | **837,573** | — | **97.10%** | **78.06%** | **8.46%** (`70,850`) | **5.60%** (`46,932`) | **0.05%** (`435`) | **0.75%** (`6,240`) |

---

## 5. 資料演進史（149.1K 潔淨切分）、零洩漏治理與 V4→V5 職類體系

![累積潔淨人工資料演化與 Golden 300 效能推進](docs/figures/fig7_data_curation_evolution.png)

* **圖 7（[`fig7_data_curation_evolution.png`](docs/figures/fig7_data_curation_evolution.png)）**：潔淨人工訓練集累積進程（與鎖定 holdout 公司 `0` 重疊）及其在全盲 Golden 300 推動 Skill Strict F1、Role L2 與 HYBRID Role L2 連續躍升之實證。

### 5.1 五層零洩漏資料防線與品質治理契約
1. **公司正規化全域零重疊**：鎖定 `5,595`–`5,611` 家 holdout 公司（涵蓋 `Silver val/test`、`Golden 300`、`dev_frozen=1,098`、`tier1_test_frozen=1,633`、`flagged_test=20` 對應 `16` 家未見公司），嚴格維持 `0` 重疊。
2. **KG 實體與企業集團防洩漏稽核**：對 `107.8K` + `Golden 300` 執行 KG 實體比對，發現純字串正規化遺漏 `178` 個跨來源 `company_id`（`402` 列 / `13.26%`）與 `205` 個 `group_id`（`520` 列 / `17.16%`），進而於 [`active_learning/flywheel_sampler.py`](active_learning/flywheel_sampler.py) 實作 `KgCompanyResolver` 雙層封鎖。
3. **5-Band 64-Bit SimHash 近重複剔除**：所有歷史訓練集與評估集間維持 Hamming 距離 `> 4`，阻斷轉載與換標題重貼洩漏。
4. **每公司配額上限（`≤ 2`–`3` 筆／波）+ 站方 Metadata 洩漏遮蔽**：防止背誦大廠制式模板，並屏蔽過度洩漏標籤的 `taiwanjobs` 原始欄位（`89` 筆）。
5. **外科式損失遮罩與密度防漂移閘門**：針對早期 Tier-1 補標未涵蓋欄位設定 `1,398` `sen` / `280` `mgr` 遮罩；針對稀疏正技能批次保留 `negated` span 而遮蔽 `skill_pos_supervise`；對新回收 CSV 強制攔截低於 `4.5` 技能／篇之標註漂移。

### 5.2 資料波次演進總覽（`銀標起步` → `149.1K V5 全量潔淨語料`）

| 資料波次 | 觸發補料的診斷痛點 | 定向選樣策略 | 潔淨規模與切分 |
|---|---|---|---|
| **銀標起步語料** | 早期起步資料；後經稽核含 `36.2%` 漏標毒害與 `12.5x` 詞尾雜訊 | LLM 蒸餾 + 擴增 | `roles_v8` (`22,590`)、`bodies_v8` (`22,644`)；測試 `2,135` / `1,997` |
| **Golden Dataset v1**（[`golden_v1_manifest.json`](golden_eval/golden_v1_manifest.json)） | 零洩漏全盲黃金評測尺規（`50` 筆雙人 IAA `κ_L2 ≥ 0.80`, `κ_L1 ≥ 0.85`） | `CLEAR=184`、`HYBRID=103`、`BORDERLINE_OOT=4`、`OOT=9` | **`300`** 筆 / **`2,244`** 正例 + **`11`** 否定技能 |
| **誤差導向 2K 人工稽核**（[`human_train_v1_manifest.json`](golden_eval/human_train_v1_manifest.json)） | 補強 CJK 弱領域、OOT 邊界、兄弟混淆、超長文與否定語氣 | `P0=850`（CJK `550`, OOT `300`）、`P1=650`、`P2=500` | **`1,753`** train + `240` dev（`1,993` 潔淨列） |
| **20K 去毒統一人工集** | 徹底清除銀標毒害並新增 Tier-1 標註（`12,452` 家公司） | 去毒重標（`12.5K`）+ 高難抽樣（`7.5K`） | **`19,486`** Unified（`16,753` tr / `1,098` dev / `1,633` test） |
| **Tier-1 與長尾補強包** | 補齊 Tier-1；補強 AI Builder/Integrator、16 個長尾 L2、5 弱勢產業與明確技能否定 | `Pack 1` (`2,391`) + `Pack 2` (`2,422`) + `Pack v2` (`3,453`) | **`27,820`** 總計（`25,019` tr + `50`/`20` 異常列） |
| **50K 神經主動學習** | 以 `384d` MPS 評分 `74,521` 候選集擴容至 `75K`（`30,698` 家未見公司） | 8 桶定向：Weak CJK `12K`、Hybrid `9.8K`、Tail Ind `9K`、Tail L2/OOT `6K` 等 | **`77,820`** 總計（`74,917` tr + `152`/`20` 異常列） |
| **20K 多來源補洞** | 鎖定非 104 英文超長文（`4.2K`）、弱域技能（`11.5K`）、QF 異常（`1.2K`）、AI Integrator（`2K`） | `10,965` 家公司（`17,507` 104、`1,456` LinkedIn、`961` Cake） | **`97,820`** 總計（`94,760` tr + `309`/`20` 異常列） |
| **10K ACL 困難樣本挖掘** | Zero-Gemini ACL 困難樣本挖掘（自 `40,072` 候選挑出 `8,181` 家公司，每公司 `≤ 3`） | Conformal/MV `3K`、OSR/QF `1.5K`、Mgr/Sen `1.8K`、Ind `1.5K`、AI `987`、Grey Skills `1.2K` | **`107,820`** 總計（`104,700` tr + `369`/`20` 異常列，`0` 洩漏） |
| **55K Wave 5（`V5` 體系擴展）** | V9.9 全庫審計發現 `70,850`（`8.46%`）OOT 中包含 12 類台灣高頻缺失職位 | `54,464` 筆原生 CSV；KG 實體／集團零重疊 + 648 筆 `v5_new12_test` 盲測 | **`149,126`** 統一集（`139,425` KG 潔淨 tr + `648` V5 test + `620`/`20` 異常列） |

<details>
<summary>展開人工標註三大鐵則、16 L1 / 81→93 L2 職類表（V4→V5）與 17 類技能定義</summary>

#### 人工標註三大鐵則
1. **內文職責優先於標題（Body Beats Title）**：以 `body` 日常工作佔比 `> 50%` 決定核心職類。
2. **最精準單一 L2（Most Specific L2）**：可歸入 `backend_engineer`／`frontend_engineer`／`fullstack_engineer`／`mobile_engineer` 時不退回泛稱 `software_engineer`。
3. **技能原文逐字一致（Verbatim Only）**：直接複製原文最小名詞片語，剝除「熟悉／能力／經驗／佳」等修飾語（例如僅標 `"財務報表分析"` 而非 `"熟悉財務報表分析能力"`），並列詞拆開、不標學歷／福利；明確否定（如「不需具備 React」）標為 `assertion="negated"` 以強制測試 `0%` 洩漏。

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

#### V5 體系擴展新增（`+12` 個 L2 職類 → `job-role-v5`：`16` L1 / `93` L2 + `unknown` OOT）
- `commercial_customer` (`+2`): `aesthetic_fitness_consultant`, `sales_assistant_trade`
- `construction_mep_ehs` (`+2`): `real_estate_land_developer`（正規化歸入 `construction_mep_ehs` 以維持 16 個 L1 家族）, `skilled_trades_technician`
- `corporate` (`+3`): `general_affairs_secretary`, `insurance_underwriting_claims`, `part_time_general_intern`
- `hardware_semiconductor` (`+1`): `electrical_control_rd_engineer`
- `healthcare` (`+4`): `allied_health_specialist`, `dental_clinic_assistant`, `optometrist`, `rehab_therapist`

#### 17 大技能類別（`skill_category`）與 4 語氣（`assertion`）
- **類別**：`programming_language`, `framework`, `database`, `cloud`, `devops`, `data`, `security`, `hardware`, `design`, `office`, `natural_language`, `business`, `finance_legal`, `healthcare_clinical`, `construction_mep`, `soft_skill`, `other`。
- **語氣**：`required`（必要）、`preferred`（加分）、`mentioned`（工具環境提及）、`negated`（明確不需要）。

</details>

---

## 6. 檔案結構、ONNX I/O 契約、CLI 指令、CI 與參考文獻

| 類別 | 檔案與職責 |
|---|---|
| **模型與分窗前處理** | • [`model.py`](model.py)：早期 `multilingual-e5-small` + `DualZoneRoleHead` + `FactorizedSpanHead`。<br>• [`model_v7.py`](model_v7.py)：多視窗（`4 × 384`）`CrossChunkContextFusion`、`LatentZoneSalienceHead`、`BandedSpanHeadV7`。<br>• [`model_v8.py`](model_v8.py)：`job-role-v4`（`16` L1 / `81` L2）、`17` 類技能、`24` Spherical OOT 原型與 PCGrad。<br>• [`model_v9.py`](model_v9.py)：`SP-DyChunk` + `1D ChunkRoPE`（`RotaryCrossChunkFusionV9`）+ `ZoneGatedRoleHeadV9`（`K ≤ 8`）。<br>• [`model_v95_tier1.py`](model_v95_tier1.py)：`XDataUnifiedModelV95`（`m4_attn_routed` `384d` / `m5_base_native` `768d`）9 頭統一架構。<br>• [`condenser.py`](condenser.py)、[`raw_chunker.py`](raw_chunker.py)、[`raw_chunker_v9.py`](raw_chunker_v9.py)、[`v8_taxonomy_v4.py`](v8_taxonomy_v4.py)、[`domain_rules.py`](domain_rules.py)、[`infer.py`](infer.py)。 |
| **ONNX 匯出與 ACL 校準** | • [`export_onnx_v97.py`](export_onnx_v97.py)：Per-Channel Mixed INT8 ONNX 匯出（`QuantizedWordEmbedding`、`reduce_range=True`、`lzone_negated_idx=1`、雙字集門檻與內嵌 `acl_calibration.npz`）。<br>• [`build_v97_acl_calibration.py`](build_v97_acl_calibration.py)：Split Conformal (LAC)、4D/7D OOF Hybrid OSR（`_COLLAPSED_OOT_L2_COS_MAX = 0.75`）與 `P(L1 ∣ Industry)`。<br>• [`active_learning/flywheel_sampler.py`](active_learning/flywheel_sampler.py)：`KgCompanyResolver`、5 訊號 AL、SimHash + `z_doc` 去重、Silver-Poison 防毒、Experience Replay 與 8 道閘門。<br>• [`paths.py`](paths.py)：雙模式根目錄與 `XDATA_PIPELINES_ROOT` 路徑解析器。 |
| **訓練與舊版匯出** | [`train_mac.py`](train_mac.py)、[`train_v5.py`](train_v5.py)–[`train_v8.py`](train_v8.py)；[`export_onnx.py`](export_onnx.py)、[`export_onnx_v6.py`](export_onnx_v6.py)–[`export_onnx_v8.py`](export_onnx_v8.py)、[`qat_quantize.py`](qat_quantize.py)、[`role_calibration.py`](role_calibration.py)。 |
| **契約、基準與圖表腳本** | [`config/onnx_io_contract.json`](config/onnx_io_contract.json)（16 個 ONNX 輸出張量、`collapsed_oot_l2_cos_max=0.75`、`max_span_width=14`）、[`benchmark_study/`](benchmark_study/)、[`golden_eval/`](golden_eval/)、[`tests/`](tests/)、[`tools/generate_readme_assets.py`](tools/generate_readme_assets.py)、[`.github/workflows/checks.yml`](.github/workflows/checks.yml)、[`cloudbuild-pr.yaml`](cloudbuild-pr.yaml)、[`tools/pr_test_receipt.py`](tools/pr_test_receipt.py)。 |

```bash
# 1. 匯出 Per-Channel Mixed INT8 ONNX + 擬合 Conformal / OOF Hybrid OSR / Multi-View ACL 校準包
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

# 2. 重新生成 README 效能長條圖與公式圖卡 PNG
python3 tools/generate_readme_assets.py

# 3. 本機靜態檢查與單元／契約測試
python3 -m compileall -q *.py tools/*.py
ruff check --select F821 *.py tools/*.py
python3 -m unittest discover -s tests -v
python3 -m unittest tests/test_onnx_io_contract.py -v
```

<details>
<summary>核心參考文獻（18 篇）</summary>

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
