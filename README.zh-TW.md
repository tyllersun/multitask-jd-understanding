# multitask-jd-understanding

[English](./README.md) | **繁體中文**

**XData 雙語多任務職缺理解統一模型** 的完整端對端訓練、統計校準、Zero-Gemini 主動持續學習（ACL）、消融基準套件與 Per-Channel Mixed INT8 ONNX 匯出管線（涵蓋 `job-role-v4/v5`、`17` 類技能 × `4` 語氣與 Tier-1 屬性）。

> **儲存庫定位與檔案追蹤政策**：本個人儲存庫（[`tyllersun/multitask-jd-understanding`](https://github.com/tyllersun/multitask-jd-understanding)）自 `Xchange-Taiwan/xdata-model-training` 鏡像複製並作為主要研究迭代、文件與 PR 開發基地。大型模型權重（`*.pt`、`*.onnx`、`*.safetensors`）、`.npz` 校準包與原始／標註資料集（`data/`、`*.jsonl`）均透過 [`.gitignore`](.gitignore) 嚴格排除；Git 僅追蹤程式碼、測試、ONNX I/O 契約、評測 JSON 與論文圖表資產。

---

## 閱讀導覽地圖（從這裡開始）

| 閱讀目標 | 推薦專章 | 內容亮點 |
|---|---|---|
| **系統架構與數學推導** | [`docs/architecture.zh-TW.md`](docs/architecture.zh-TW.md) ([EN](docs/architecture.md)) | 9 頭聯合輸出空間、`384d`/`768d` 張量維度追蹤、`SP-DyChunk` + `1D ChunkRoPE`、球面 `e-means`、PU GlobalPointer、`PCGrad`、Mixed INT8 |
| **Zero-Gemini ACL 與 OSR** | [`docs/acl_and_osr.zh-TW.md`](docs/acl_and_osr.zh-TW.md) ([EN](docs/acl_and_osr.md)) | Split Conformal (LAC) + 同 L1 保底、4D/7D OOF Hybrid OSR + KG Skill-PMI、Multi-View `P(L1 ∣ Industry)`、`KgCompanyResolver` 與 8 道閘門 |
| **實證基準與 837K 審計** | [`docs/benchmarks.zh-TW.md`](docs/benchmarks.zh-TW.md) ([EN](docs/benchmarks.md)) | 跨範式與 5 臂消融、CJK 五桶診斷、量化帕累托、8 法 OSR、Tier-1 擴容總表、V5 93 類與 837K 全庫正式重標記審計 |
| **資料演進與職類體系** | [`docs/data_and_taxonomy.zh-TW.md`](docs/data_and_taxonomy.zh-TW.md) ([EN](docs/data_and_taxonomy.md)) | `銀標起步 → 149.1K V5 潔淨語料`、五層零洩漏防線、人工標註三大鐵則、完整 `16` L1 / `81→93` L2 職類表與 `17` 類技能 |
| **核心模型與匯出程式碼** | [`src/README.md`](src/README.md) | 主力 V11.0 Fast（`src/model_v11_fast.py`、`src/export_onnx_v11.py`、`src/build_v110_prod_bundle.py`）與 V9.5–V10.0（`src/model_v95_tier1.py`、`src/export_onnx_v97.py`） |
| **基準實驗與評測腳本** | [`experiments/README.md`](experiments/README.md) | 零洩漏消融實驗（`experiments/benchmark_study/`）、Golden 300 評分（`experiments/golden_eval/`）、Kaggle 腳本與 v1–v8 歷史報告 |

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
| **V11.3 P2 正式 INT8 套件（`wsp-surgery` + Wave 9）** | `8L + FFN 2048` 選擇性 FP32 (`5/43`) + `2L/256d` Meta (`16.23 MB`) + 凍結骨幹 P2 + **4D OSR**（[`v11.3-arm7-wsp-opt-p2`](https://github.com/tyllersun/multitask-jd-understanding/releases/tag/v11.3-arm7-wsp-opt-p2)） | **`183.03 MB`**（gzip `161.58 MiB`）；`tier1` Manager **`0.6893`**（`+8.21 pp`）、OSR AUROC **`0.9480`**、Conf70 L2 **`0.9495`**；`qf_eval` R@2%FPR **`0.65`**（`+20 pp`）；`sea_eval` 全項創高（L2 **`0.6957`**、Skill Strict **`0.5872`**）；`golden_300` L2 MF1 **`0.7883`**、`ex_all_983_fp` **`125`**（`-32%` vs V11.0） |
| **V11.0 Fast 正式 INT8 套件（Exp 15）** | `6L + FFN 2048 Outlier-QAT + 50K 詞表 + HybridSpanRefinerV11`（[`v11.0-arm3-v9`](https://github.com/tyllersun/multitask-jd-understanding/releases/tag/v11.0-arm3-v9)） | **`135.19 MB`**（較 V10.0 縮小 **`4.6×`**）；CPU **`68.26 ms/doc`** 混合 / **`230.35 ms/doc`** 長文（快 **`3.52×–3.73×`**）；`Tier-1 L2 0.8356`、`Golden L2 0.7904`、`Skill Strict/Rel 0.5947/0.6810`、`neg_leak=0`、`QF AUROC 0.9661`、`dev OSR AUROC 0.9467` |
| **V11.0 53.8K 線上補跑品質審計** | `53,866` 筆 pending 職缺（`52,277` 去重文本，T4 FP16 `600.5s`、`87.1 scopes/s`） | **`100.0%`** verbatim、**`98.41%`** 全文技能覆蓋（平均 `11.82` 個）、**`97.10%`** `local_accept`、**`2.75%`** OOT、**`0.15%`** quarantine、**`0`** 驗證錯誤 |

---

## 系統架構一覽

![XData 端對端多任務系統架構圖](docs/figures/fig1_v96_architecture.svg)

`XDataUnifiedModelV95`（[`src/model_v95_tier1.py`](src/model_v95_tier1.py)）僅需對原始職缺進行一次前向編碼（支援 `384d` `multilingual-e5-small` 或 `768d` `multilingual-e5-base`），透過 `SP-DyChunk` 與 `1D ChunkRoPE` 融合後，聯合輸出 **9 個結構化頭部**（區域顯著性、主職類 L1/L2/OOT、原文技能 Span、產業、資歷、管理職、AI 應用度、次要職類與混合閘門、梯度隔離異常偵測）。完整張量維度與數學推導請見 [`docs/architecture.zh-TW.md`](docs/architecture.zh-TW.md)。

---

## 問題對方法總覽對照表（Problem → Method → Theory → Impact）

在大型繁體中文與跨語系招聘資料平台上，若依賴前沿 LLM API 掃描 820k 筆職缺，單輪成本高達 `USD 428–960` 且延遲達 `350–900 ms`。為將單一輕量本地編碼器推進至高精度與零幻覺推論，本專案針對診斷出的 14 個具體痛點逐一設計對應解法：

| # | 實務痛點 / 失敗模式 | 提出的方法 | 核心機制與理論 | 量化實證影響 |
|---:|---|---|---|---|
| **1** | **512-token 截斷懸崖**：超長 JD 尾端技能大量遺漏（固定 4 窗打包英文截斷遺漏 `4.07%`） | **`SP-DyChunk` 顯著性動態分窗**（[`src/raw_chunker_v9.py`](src/raw_chunker_v9.py)） | 顯著性打分保留核心段落（`K_train ≤ 6`, `K_infer ≤ 8`, `L ≤ 384`, `96` 字元重疊），精確維護原文偏移 | 截斷遺漏大降 **`-98.9%`**（`62 → 0`）；T4 延遲降 **`-39.6%`**（`13.14 → 7.94 ms/doc`） |
| **2** | **無位置跨窗注意力置換對稱盲點**：把福利宣傳混入主職責 | **`1D ChunkRoPE` + 零初始化閘門**（[`src/model_v9.py`](src/model_v9.py)） | 2 層 Pre-LN Cross-Chunk Transformer 沿視窗軸套用無參數 `1D SinusoidalRoPE` + `tanh(g_ctx)` | Role Macro-F1 **`+0.56 pp`**（`87.74% → 88.30%`）、超長技能召回 **`58.57%`**（`+3.25 pp`） |
| **3** | **公司簡介／福利與否定句污染池化與技能分數** | **`LatentZoneSalienceHead` + `ZoneGatedRoleHeadV9`** | 5 類 token 語意區（`NOISE, NEGATED, REQ, DUTIES, SOFT`）、`1 − p_NOISE` 對數門控與夾限 `invalid_zone_pen` | 控制消融 OOT 召回拉回 **`60.98%`**；否定詞洩漏壓至 **`1/11`–`2/11`** |
| **4** | **81 類長尾不平衡、兄弟職類混淆與 OOT 原型坍縮** | **球面原型空間 + `OnlineSphericalEMeansOOT`** | Logit Adjustment + Sibling/Top-3 邊際損失 + 餘弦退火球面 EMA + 僵死原型正交切分（`dead_frac=0.18`） | 防止原型坍縮，推動長尾 / New-18 準確率達 **`94.96%`** |
| **5** | **BIO 標註在中文技能完全崩潰**（CJK R `0.0005`）、`O(L²)` 記憶體爆炸與 **`36.2%` 銀標漏標毒害** | **兩階段帶狀 PU GlobalPointer**（[`src/model_v7.py`](src/model_v7.py)） | 線性記憶體 `O(K · L · W)`（`W=12/14`）RoPE 雙線性提案 + ZLPR/Circle Loss 搭配 PU 詞典忽略遮罩與否定邊際 `0.45` | Golden 技能 F1 由 **`31.46% → 64.47%`**，維持 **`0.00%`** 原文幻覺 |
| **6** | **雜訊銀標多任務梯度衝突** vs **乾淨 8 任務微調可塑性鎖死** | **體制感知最佳化：`PCGrad` vs 高可塑性 Warm-Start** | 雜訊銀標用 Encoder-Only 對稱 `PCGrad`；潔淨 9 頭改用 Head Warmup + `enc_lr=2.2e-5` + EMA `0.996` | 銀標移除 PCGrad 使 CJK R 暴跌 `-8.04 pp`；高可塑性微調創 Golden 技能 **`0.6090`** |
| **7** | **線性頭學不動 Tier-1**、反向回饋傷主職類與 **`384d` 容量上限** | **只讀多查詢注意力（`384d`/`768d`）+ 雙欄 Meta**（[`src/model_v95_tier1.py`](src/model_v95_tier1.py)） | 任務專用 `_MultiQueryAttnPool`、CORAL 資歷、Focal+序數 AI、次要職類+Hybrid Gate、`e5-base 768d`、雙欄遮罩（`0.40/0.45/0.20`） | `768d` 擴容推動 Ind MF1 **`0.6724`（`+13.68 pp`）**、Sen **`0.7297`**、Mgr **`0.7164`**、純文字 Ind **`+3.20 pp`** |
| **8** | **爬蟲職稱內文錯配（`77.1%`）**、畸形文（`22.9%`）與 **標註密度漂移** | **`QualityFlagHead` + 外科式分頭損失遮罩**（[`src/model_v95_tier1.py`](src/model_v95_tier1.py)） | `zone_logits.detach()` 零梯度防火牆 + 每步 6 筆動態損壞合成 + `sen/mgr/skill_pos` 獨立 0/1 遮罩 | Real QF AUROC **`0.9617`**（`384d`） / **`0.9528`**（`75K 768d`）；Synth **`0.9684`** |
| **9** | **FP32 L-BFGS-B 下溢凍結**導致機率嚴重失校（`ECE=0.0401`） | **Float64 雙層溫度校準**（[`src/role_calibration.py`](src/role_calibration.py)） | 於 `dev` 以 Float64 最佳化 `(T1, T2, α)`，徹底消除 softmax 梯度下溢 | ECE 大降 **`-45.9%`**（`0.0401 → 0.0217`），完全不需重訓 |
| **10** | **`39.4%` 中文測試技能為零樣本**且 `31.0%` 落在次門檻區間 `[-1.50, -0.45)` | **雙字集門檻解碼（Script-Aware Dual Threshold）** | 於 `dev` 分別校準英文與中文門檻 `(thr_ascii, thr_cjk)`，補償 CJK 低頻分數偏保守問題 | 不重訓直接提升 Golden CJK F1 **`+3.75 pp`**（CJK R `+4.98 pp`、機電 `+10.80 pp`） |
| **11** | **12 層 `FFN output.dense` 逐通道離群值**導致傳統 INT8 崩潰（`3.973` 漂移、`-9.37 pp` CJK R） | **Per-Channel Mixed INT8 + `QuantizedWordEmbedding`**（[`src/export_onnx_v97.py`](src/export_onnx_v97.py)） | `per_channel=True` + x86 `reduce_range=True`、保留 `FFN output.dense` 與任務頭為 FP32、250k 詞表壓至 `~97 MB` | Max L2 漂移大降 **`-78.0%`**（`3.973 → 0.873`）、Role MF1 **`88.87%`**（反超 FP32）、CPU 加速 `1.245x` |
| **12** | **無 Gemini API 配額下仍需有限樣本誤差保證之本地直出路由** | **Split Conformal Prediction (LAC) + 同 L1 保底**（[`src/build_v97_acl_calibration.py`](src/build_v97_acl_calibration.py)） | 依融合聯合機率之 LAC 不符合度分數估計有限樣本分位數 `q̂_{1−α}`，區分 Singleton 直出與同 L1 保底 | **`76.6%`–`77.46%`** Singleton 覆蓋達 **`94.52%`–`94.96%`** 準確率；同 L1 保底達 **`98.0%`–`98.58%`** |
| **13** | **原生 `p_oot` 過度自信**、OOT 原型坍縮與樣本內馬氏距離洩漏 | **OOF Hybrid OSR（4D / 7D KG Skill-PMI）**（[`src/build_v97_acl_calibration.py`](src/build_v97_acl_calibration.py)） | `0.75` 坍縮原型過濾 + 分層 5 折 OOF Ledoit-Wolf 馬氏距離 + Free Energy + 球面邊際 + `p_oot`（+ 選配 7D Skill-PMI）非負融合 | Golden OOT `Rec@95%Ret` **3.0 倍**（`22.2% → 66.7%`）；7D Skill-PMI 再降 `@98%` 誤報 **`-4.33 pp`** |
| **14** | **跨平台公司／集團別名洩漏（`13.26%`/`17.16%`）**、銀標毒害與災難遺忘 | **KG 防洩漏主動學習飛輪**（[`src/active_learning/flywheel_sampler.py`](src/active_learning/flywheel_sampler.py)） | 5 訊號 AL 評分 + 64-bit SimHash + `KgCompanyResolver` 實體／集團封鎖 + Silver-Poison Guard + 70/30 Replay + 8 道閘門 | `15%` 預算即達全量 `99%` Macro-F1；`50%` 預算（`0.9116`）反超 `100%` 雜訊全池（`0.9097`） |
| **15** | **12 層 CPU 延遲與 627 MB 套件體積瓶頸**（Zero-Gemini Cloud Run 每日推論） | **V11 Fast 分離圖壓縮 + 凍結骨幹 Span 精煉器**（[`src/model_v11_fast.py`](src/model_v11_fast.py)、[`src/export_onnx_v11.py`](src/export_onnx_v11.py)） | `6L FFN-2048` + `OutlierClippedQAT` + `50K` 裁剪詞表 + 獨立 `2L` meta 編碼器（LRU 快取）+ `overlap=0` 2D 有效視窗打包 + `HybridSpanRefinerV11`（膨脹捲積 `d=1,2,4` + `256d` MHSA）與獨立 `span_zone_head` | **`135.19 MB`**（縮小 **`4.6×`**）、CPU 快 **`3.52×–3.73×`**（混合 `68.26 ms`）、Role/Tier-1/QF 零退化、`dev OSR AUROC 0.9467` |

---

## 資料夾結構一覽

```text
multitask-jd-understanding/
├── README.md / README.zh-TW.md      # 精簡雙語首頁導覽與核心成果總表
├── docs/                            # 技術專章（中／英）、論文圖表與公式圖卡
│   ├── architecture(.zh-TW).md      #   9 頭架構、張量維度與數學推導
│   ├── acl_and_osr(.zh-TW).md       #   Split Conformal、4D/7D Hybrid OSR 與 8 道飛輪閘門
│   ├── benchmarks(.zh-TW).md        #   消融實驗、瓶頸診斷、V5 93 類與 837K 全庫審計
│   ├── data_and_taxonomy(.zh-TW).md #   149.1K 資料演進史、零洩漏防線與 V4→V5 職類體系
│   ├── figures/ & equations/        #   架構圖 SVG/PNG 與手機友善渲染數學公式圖卡
├── src/                             # 核心模型、分窗前處理、ACL 校準與 ONNX 匯出主程式
│   ├── model_v11_fast.py            #   ★ 主力 V11.0 6L FFN-2048 + HybridSpanRefinerV11
│   ├── raw_chunker_v11.py           #   ★ 句界對齊（overlap=0）2D 有效視窗打包器
│   ├── vocab_pruner_v11.py          #   ★ 250K → 50K 頻率／領域詞表裁剪工具
│   ├── export_onnx_v11.py           #   ★ 分離式 meta + main INT8 ONNX 匯出（零重複編碼器）
│   ├── build_v110_prod_bundle.py    #   ★ 可重現 V110 span_heads + dev ACL 校準打包器
│   ├── model_v95_tier1.py           #   V9.5–V10.0 九頭統一教師模型（384d / 768d）
│   ├── raw_chunker_v9.py / model_v9.py # SP-DyChunk + 1D ChunkRoPE + ZoneGatedRoleHeadV9
│   ├── export_onnx_v97.py           #   Per-Channel Mixed INT8 + V5 CLI + 內嵌 ACL 校準
│   ├── build_v97_acl_calibration.py #   Conformal LAC + OOF Hybrid OSR + Multi-View ACL
│   ├── active_learning/             #   KgCompanyResolver + 5 訊號 AL + 8 道閘門驗證
│   └── ...                          #   基礎 V7/V8 模型、訓練器、推論封裝與 QAT
├── experiments/                     # 基準研究、Golden 300 評分、Kaggle 腳本與歷史報表
│   ├── benchmark_study/             #   消融腳本與實證 JSON 報表（Exp 1–15）
│   ├── golden_eval/                 #   Golden 300 盲測抽樣、IAA 與評分工具
│   ├── kaggle/                      #   獨立封裝之 Kaggle T4 訓練／消融執行器
│   └── checkpoints_history/         #   歷史 v1–v8 校準與指標 JSON 報表歸檔
├── scripts/                         # 資料策展、資料集切分、Shadow 探勘與 GCS/BQ 回填
├── legacy/                          # 舊版 v2–v8 訓練／匯出／Colab 腳本（保留供復現）
├── config/                          # config/onnx_io_contract.json（16 個 ONNX 輸出契約）
├── tests/                           # 單元測試、KG ACL 與 ONNX I/O 契約測試
├── tools/                           # README 圖表產生器與 CI 測試收據工具
└── .github/ & cloudbuild-pr.yaml    # CI 自動化檢查（compileall, ruff F821, unittest）
```

---

## 預訓練模型發布（GitHub Release）

- **V11.3 P2 INT8 ONNX 套件（`v11.3-arm7-wsp-opt-p2`，現行線上，`183.03 MB`）**：請至 [GitHub Releases (`v11.3-arm7-wsp-opt-p2`)](https://github.com/tyllersun/multitask-jd-understanding/releases/tag/v11.3-arm7-wsp-opt-p2) 下載 `xdata-unified-v113-onnx-bundle.tar.gz` 與 `SHA256SUMS.txt`；完整升級說明與跨版本對照表見 [`docs/releases/v11.3-arm7-wsp-opt-p2.md`](docs/releases/v11.3-arm7-wsp-opt-p2.md)。
- **V11.0 Fast INT8 ONNX 套件（`v11.0-arm3-v9`，前版線上，`135.19 MB`）**：請至 [GitHub Releases (`v11.0-arm3-v9`)](https://github.com/tyllersun/multitask-jd-understanding/releases/tag/v11.0-arm3-v9) 下載 `xdata-unified-v110-onnx-bundle.tar.gz` 與 `SHA256SUMS.txt`。內容包含 `xdata_v11_main_int8.onnx`、`xdata_v11_meta_encoder_int8.onnx`、`span_heads.npz`、`tokenizer.json`（50K 裁剪詞表）、`acl_calibration.npz`、`model_manifest.json` 與 `acl_calibration_summary.json`。

---

## 快速開始與本地驗證指令

```bash
# 1a. 建置並校準 V11.0 Fast 正式 INT8 ONNX 套件
python3 src/build_v110_prod_bundle.py \
  --arm3-dir path/to/arm3_6l_ffn2048_qat \
  --v100-manifest path/to/v100_model_manifest.json \
  --dev-jsonl path/to/v101_wave6_full_splits.jsonl \
  --out-dir v110_onnx_bundle \
  --threads 4

# 1b. 匯出舊版 V9.7–V10.0 12 層 Per-Channel Mixed INT8 ONNX + ACL 校準包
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

# 2. 重新產出 README 效能長條圖與公式 PNG 圖卡
python3 tools/generate_readme_assets.py

# 3. 本地靜態語法、未定義變數、單元測試與 ONNX I/O 契約驗證
python3 -m compileall -q src scripts legacy experiments tools tests
ruff check --select F821 src scripts legacy experiments tools tests
PYTHONPATH=src:experiments python3 -m unittest discover -s tests -v
python3 -m unittest discover -s tests -p "test_onnx_io_contract.py" -v
```

CI 與契約驗證規則詳見 [`.github/workflows/checks.yml`](.github/workflows/checks.yml)、[`cloudbuild-pr.yaml`](cloudbuild-pr.yaml)、[`config/onnx_io_contract.json`](config/onnx_io_contract.json) 與 [`tools/pr_test_receipt.py`](tools/pr_test_receipt.py)。

<details>
<summary>核心學術參考文獻（18 篇完整對應實作）</summary>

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
