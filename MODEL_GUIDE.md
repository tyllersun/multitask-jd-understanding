# XChange 本地職缺分類與技能擷取模型完整說明書

這份文件用**白話文 + 具體例子**說明這個模型在做什麼、資料怎麼進來、訓練時怎麼學、以及上線後怎麼推論與幫我們省錢。

---

## 1. 先講白話：這個模型到底在做什麼？

當我們爬到一筆職缺（例如標題是「資深後端工程師」，內文有工作內容與條件要求），我們需要模型同時完成兩件事：

1. **任務 A：職類分類（Role Classification）**
   - 判斷這份工作屬於哪個**細項職類（L2，共 63 種）**，以及哪個**大類（L1，共 12 種）**。
   - **例子**：`後端工程師 (backend_engineer)` → 屬於 `軟體工程 (software)` 大類。
   - **特別能力（拒答機制 OOT, Out-of-Taxonomy）**：如果遇到我們體系裡沒有的工作（例如「工地水泥工」、「社區保全」、「清潔員」），模型不能硬猜一個錯的類別，而要主動回答「超出分類體系（`unknown`）」。

2. **任務 B：技能擷取（Skill Extraction）**
   - 從內文中把**真正的技能字詞**抓出來，標記每個技能的**分類（13 種）**與**語氣（3 種）**。
   - **例子**：內文寫「熟悉 Python 與 PostgreSQL，具 Kubernetes 經驗尤佳」
     - `Python` → 類別：`language`（程式語言）、語氣：`required`（必備）
     - `PostgreSQL` → 類別：`database`（資料庫）、語氣：`required`（必備）
     - `Kubernetes` → 類別：`devops`（維運工具）、語氣：`preferred`（加分條件）
   - **抗雜訊能力**：像「享勞健保、團保、三節禮金、週休二日」這種福利廢話，模型要能直接忽略、不亂抓。

> **為什麼不訓練兩個分開的模型？**
> 因為「讀懂職缺這段文字」是最花時間的。我們讓**同一個輕量語言模型當「共同大腦（Backbone）」**，文字只讀一次，後面同時接兩個專用輸出頭（一個判職類、一個抓技能），速度直接快兩倍，模型打包後只有 **~115 MB**，在普通 CPU 就能跑。

---

## 2. 資料進入模型前怎麼處理？（資料前處理）

原始職缺的內文動輒 2,000～5,000 字，裡面有很多公司介紹、福利制度、聯絡方式，塞進模型會又慢又干擾判斷。因此我們先用 **文字濃縮器**（[condenser.py](file:///Users/tyllersun/Desktop/xhange/xdata-local-distill/condenser.py) / [local_unified_onnx.py](file:///Users/tyllersun/Desktop/xhange/xdata-pipelines/xdata_pipeline/cleaning/local_unified_onnx.py)）整理成固定格式：

```text
query: [title] 資深後端工程師 [duties] 設計高併發微服務 API... [req] 精通 Python, Go, PostgreSQL...
```

同時，我們會給每個字（token）貼上一個「區域標籤（Zone ID）」：
- `[title]` 區（`ZONE_TITLE = 1`）：讓模型知道這是**職稱**
- `[duties]` 區（`ZONE_DUTIES = 2`）：讓模型知道這是**工作內容**
- `[req]` 區（`ZONE_REQ = 3`）：讓模型知道這是**條件要求**

這樣模型就能學會：「出現在 `[req]` 的技能通常是 `required`（必備），出現在 `[duties]` 裡的往往只是 `mentioned`（提及）」。最大長度限制為 `256` tokens。

---

## 3. 模型內部構造拆解（[model.py](file:///Users/tyllersun/Desktop/xhange/xdata-local-distill/model.py)）

```mermaid
flowchart TB
  IN["輸入文字<br/>[title] ... [duties] ... [req] ..."] --> ENC["共同大腦 (Encoder)<br/>multilingual-e5-small<br/>將每個字轉成 384 維語意向量"]

  ENC --> RH["輸出頭 1：職類分類 (DualZoneRoleHead)"]
  ENC --> SH["輸出頭 2：技能擷取 (FactorizedSpanHead)"]

  subgraph RH_BOX["職類分類怎麼判斷"]
    direction TB
    R1["1. 分別抓出 標題向量 + 內文重點向量(2-head注意力) + 整句向量"]
    R2["2. 融合成一個 384 維職缺代表向量 z"]
    R3["3. 跟預設的『職類標準原型』算語意相似度：<br/>- 63 個細項職類 (w_l2)<br/>- 12 個大類 (w_l1)<br/>- 24 個體系外拒答點 (w_oot, v6)"]
    R1 --> R2 --> R3
  end

  subgraph SH_BOX["技能擷取怎麼找字詞"]
    direction TB
    S1["Stage 1 找候選片段：<br/>把相鄰 1~14 個字兩兩配對打分，找出哪裡像技能"]
    S2["Stage 2 細部分類：<br/>對挑出的詞 + 左右各 6 個字上下文，判斷：<br/>- 屬於哪 1 類技能 (13 類)<br/>- 屬於哪 1 種語氣 (必備/加分/提及)"]
    S1 --> S2
  end

  RH --- RH_BOX
  SH --- SH_BOX
```

### 兩個設計亮點（為什麼這樣設計比較準？）

1. **職類分類用「語意原型比對」而不是死記編號**
   - 傳統分類器只是硬背「類別 0、類別 1…」，冷門職缺資料少時很容易認錯。
   - 我們的做法是先用大語言模型幫每個職類寫一段中英文介紹（例如「`backend_engineer`：後端工程師、API 開發、資料庫架構…」），算出標準向量當作「靶心（Prototype）」。訓練時就是讓職缺向量盡量靠近正確的靶心，冷門職類也能學得穩。

2. **技能擷取分兩階段（先框字、再分類）**
   - 如果把「找出字詞位置」和「分成 13 類」混在一起做（傳統做法需要 `13 × L × L` 的矩陣），記憶體和計算量會暴增 13 倍。
   - 我們拆成 **Stage 1（先不管類別，只問這段詞是不是技能）** ＋ **Stage 2（只對分數高的那幾個候選詞做 13 類與 3 語氣判斷）**，速度大幅提升、幾乎不耗記憶體。

---

## 4. 訓練資料從哪裡來？（與 Active Learning 閉環）

模型不是一次訓練完就結束，而是靠**「本地模型 + Gemini Decision API（`gemini-decision-1`）」**形成持續進化的飛輪：

1. **基礎資料（v4 以前）**
   - `title_rule` 明確命中的職缺、人工審核清單、以及早期 LLM 標註的內文技能片段。
   - 切分規則：**依職缺範圍做確定性雜湊切分（70% 訓練 / 10% 驗證 / 20% 獨立測試集 Lockbox）**，確保訓練集與測試集絕對不會看到同一份職缺（無資料洩漏）。

2. **v5 Active Learning 第一波（補跑 3,500 筆）**
   - 從 BigQuery 撈出過去未分類的職缺送給 `gemini-decision-1` 標註，回收 **1,204 筆**高信心黃金標註（944 筆加入訓練/驗證、260 筆做獨立 holdout 測試）。
   - 結果：在沒看過的難題上，v5 把細項分類準確率從 **87.78% → 94.12%**。

3. **v6 Active Learning 第二波（本次 36,312 筆黃區全量回流）**
   - 上線實測時，v5 對「明確職缺（綠區）」很有把握，但對**模稜兩可的黃區職缺**我們全部送給了 `gemini-decision-1`，產生了 **36,312 筆真實世界的邊界難例**。
   - 我們從中過濾出 **8,712 筆**全新不重複的高價值樣本：
     - **6,146 筆**加入訓練集、**898 筆**加入驗證集
     - **1,668 筆**獨立保留為「黃區硬題測試集（[decisions_yellow_hard_test_v6.jsonl](file:///Users/tyllersun/Desktop/xhange/xdata-local-distill/data/decisions_yellow_hard_test_v6.jsonl)）」

---

## 5. 訓練時模型實際怎麼學？（Loss 與 v6 關鍵升級）

在訓練的每一個 Step（批次更新），模型會同時算兩組考卷的誤差（Loss）並修正權重：

### A. 技能擷取考卷（`loss_span`）
1. **邊界配對誤差（GlobalPointer Circle Loss）**：要求真正的技能起點與終點分數高於所有非技能片段。
2. **詞性標籤輔助誤差（BIO Loss）**：輔助判斷每個字是技能開頭（B）、中間（I）還是無關字（O）。
3. **類別與語氣誤差**：判斷該技能是哪 1 類（13 類）與哪種語氣（3 類），加上技能字典（Lexicon）重播避免忘記標準技能名稱。

### B. 職類分類考卷（`loss_role`）
1. **大小類雙層分類誤差（L2 + 0.5 × L1）**：細項猜錯要扣分、連大類都猜錯要扣更重；同時用 $1/\sqrt{N_c}$ 做抽樣平衡，避免「業務/行政」這種大類霸佔訓練。
2. **同大類兄弟對比誤差（Sibling Margin Loss）**：針對同一大類下容易搞混的職缺（例如「前端 vs 後端」），強制拉開正確答案與最像錯誤選項的距離。
3. **v6 針對「黃區難例」新增的三大強化**：
   - **品質分級加權**：`gemini-decision-1` 信心 `>= 0.90` 的金標樣本權重 `1.0`；`0.85–0.90` 的銀標樣本權重 `0.65` 且平滑係數較高，避免模型死背雜訊。
   - **全域 Top-3 跨大類混淆懲罰（Hard-Confusion Margin Loss）**：原本只罰「同大類」混淆，但實測發現黃區常錯在**跨大類**（例如「業務助理 vs 業務」、「行銷小編 vs 美編設計師」）。現在直接抓出全域分數最高的前 3 個錯誤職類，強制拉開安全距離。
   - **OOT 拒答點擴充與 Spherical `e-means` 動態維護**：
     - v5 只有 `8` 個體系外拒答點，遇到各種不在分類表上的藍領／兼職工作時抓不住（黃區 OOT 攔截率僅 `3.1%`）。
     - v6 擴充為 **`24` 個拒答點**，先用 **Spherical `e-means`**（cosine 衰減指數移動平均分群）從真實 OOT 樣本分群初始化，並在訓練過程中**每步追蹤 EMA、每 50 步自動把「搶走太多樣本的大群」分裂去復活「沒人理的死群」**，搭配雙向 OOT 邊界損失，確保 24 個拒答點各自鎮守不同類型的體系外職缺。

### C. 訓練硬體與遠端加速（Colab T4）
- 本機 Mac 跑訓練需時較長；透過 [submit_colab_train.py](file:///Users/tyllersun/Desktop/xhange/xdata-local-distill/submit_colab_train.py) 可直接免付費、免 SSH 透過官方 `colab` CLI 借用 **Google Colab Tesla T4 GPU**：
  1. 自動排除不會動的詞向量表（`word_embeddings.weight`，省掉 384 MB 傳輸），只打包 ~121 MB 程式碼與訓練資料分塊上傳。
  2. 遠端用 CUDA FP16 跑完訓練、匯出 INT8 ONNX、做完測試集評測。
  3. 下載輕量權重回本機自動合併重組，並關閉 Colab VM。

---

## 6. 模型怎麼轉成上線用的小檔案？（匯出與量化）

PyTorch 訓練出來的模型（`.pt`）約 **476 MB**，直接放進線上容器太重也太慢。執行 [export_onnx.py](file:///Users/tyllersun/Desktop/xhange/xdata-local-distill/export_onnx.py) / [export_onnx_v6.py](file:///Users/tyllersun/Desktop/xhange/xdata-local-distill/export_onnx_v6.py) 後會轉成 **4 個小檔案（合計 ~133 MB）**：

1. **`xdata_unified_v5_int8.onnx`（~114.6 MB）**：
   - 把最大的詞嵌入表壓縮成 `int8` 整數 + `float16` 縮放係數（從 ~384 MB 縮成 ~97 MB）。
   - 其餘矩陣乘法做動態 INT8 量化，讓純 CPU 推論速度翻倍。
2. **`span_heads.npz`（~2 MB）**：技能 Stage-2 分類頭的權重，上線時直接用純 NumPy 算，連 PyTorch 都不用裝。
3. **`tokenizer.json`（~17 MB）**：分詞器。
4. **`model_manifest.json`（~0.4 MB）**：記錄了驗證集調校出來的**溫度校準係數**（`t1, t2, alpha`）、保守串聯門檻、以及完整詞彙與職類對照表。

---

## 7. 上線時如何 Inference？（保守三色串聯架構）

在生產環境（[local_unified_onnx.py](file:///Users/tyllersun/Desktop/xhange/xdata-pipelines/xdata_pipeline/cleaning/local_unified_onnx.py) & [worker.py](file:///Users/tyllersun/Desktop/xhange/xdata-pipelines/xdata_pipeline/cleaning/worker.py)），我們採用 **方案 A（保守高精度串聯）**——**本地模型只做「有十足把握」或「確定不在體系內」的題目，只要有絲毫猶豫就交給 `gemini-decision-1`**：

```mermaid
flowchart LR
  JOB["一筆職缺進來"] --> RULE{"標題規則能否<br/>直接命中？"}
  RULE -- "可以" --> OUT1["title_rule 直接結案<br/>(零成本)"]
  RULE -- "不行" --> ONNX["跑本地 INT8 ONNX 模型"]

  ONNX --> GATE{"信心度落點判斷"}
  GATE -- "綠區：很有把握<br/>(l2 >= 0.78 或強階層確認<br/>且 oot < 0.20)" --> OUT2["local_model 直接寫入 DB<br/>(省下約 57% API 成本)"]
  GATE -- "紅區：確定不在分類表內<br/>(oot >= 0.85 或 oot >= 0.72 且 l2 < 0.25)" --> OUT3["直接拒答為 unknown<br/>(省下約 8.5% API 成本)"]
  GATE -- "黃區：模稜兩可" --> GEMINI["送交 Gemini Decision API<br/>(只花 ~34% 的錢，同時回收當新訓練資料)"]
```

### 技能片段過濾也是一樣的邏輯（`filter_and_extract_body_items`）
1. **明顯沒技能的廢話句**（`bio_prob < 0.08` 且 `span_prob < 0.22`，如福利條款）→ 直接剪枝刪除，不浪費 Gemini token。
2. **把握極高的簡單技能句**（片段內所有候選技能信心皆 `>= 0.82` 且通過詞邊界與否定句正則保護）→ 本地直接結案。
3. **介於中間的灰區句（`0.32 ~ 0.82`）** → 原封不動保留送給 Gemini 抽。

### 單機測試 Inference 的方式
如果你想在本機自己丟一筆職缺看模型怎麼判，只要執行這 3 行 Python（不需 GPU、不需 PyTorch）：

```python
from xdata_pipeline.cleaning.local_unified_onnx import UnifiedOnnxCascade

cascade = UnifiedOnnxCascade('/Users/tyllersun/Desktop/xhange/xdata-local-distill/onnx_bundle_v5')
print(cascade.predict_role_cascade('資深後端工程師', '負責設計 Go 與 Python 微服務 API，熟悉 PostgreSQL 與 Docker'))
```
回傳結果會包含：`route`（走了綠區 `local_accept`、紅區 `local_abstain_unknown` 還是黃區 `fallback_gemini`）、`role_id`、`confidence` 與 `oot_prob`。

---

## 8. v6 / v7 完整實測成果與 v8 全面升級（已於 Apple Silicon M2 Pro MPS 完成訓練與匯出）

### A. v6 → v7 實測演進（[metrics_report_v6_onnx.json](file:///Users/tyllersun/Desktop/xhange/xdata-local-distill/checkpoints/metrics_report_v6_onnx.json)、[metrics_report_v7_onnx.json](file:///Users/tyllersun/Desktop/xhange/xdata-local-distill/checkpoints/metrics_report_v7_onnx.json)）
- **`v7` 解決的三大瓶頸**：以零 Regex 原文多視窗（`4 × 384 = 1,536` tokens）＋ `CrossChunkContextFusion` ＋ `LatentZoneSalienceHead` ＋ `BandedSpanHeadV7` 取代手寫濃縮規則，並加入 Apple Silicon MPS 原生 FP32 長度分桶與微批次梯度累積（單步 `~2.3s/it`、記憶體 `< 4.5 GB`）。
- **關鍵躍升（`115.26 MB` INT8 ONNX）**：
  - 黃區長文本（`>256 tokens`）Top-1 準確率：**`79.14%`（v6）→ `84.11%`（v7，+4.97 pp）**，幾乎抹平與短文本（`84.83%`）的落差。
  - 黃區 `gold90` Top-1 **`89.38%`**、綠區精準率 **`97.92%`**；全黃區本地自主解決率從 **`42.81%` → `62.17%`**，誤拒識（`pos_false_red`）從 `38` 筆腰斬至 **`18` 筆**。
  - 零幻覺與否定句稽核（`2,484` 篇、`9,992` 筆技能）：**`0` 筆幻覺（`0.0%`）**、**`0` 筆否定句洩漏（`0.0%`）**。

---

## 9. v8 最終版架構、資料治理、偏誤修正與 Risk-Coverage 最佳化

詳見完整報告：[metrics_report_v8_onnx.json](file:///Users/tyllersun/Desktop/xhange/xdata-local-distill/checkpoints/metrics_report_v8_onnx.json)（模型大小 `115.27 MB` INT8 ONNX，已上傳至 `gs://xdata-pipeline-control-x-data-510511/cleaning/models/xdata-unified-v8/`）。

### A. 四大結構性問題全面處理
1. **職類體系升級 `job-role-v4`（`12 L1 / 63 L2 → 16 L1 / 81 L2`）**：
   - 針對過去超過 `95%` 的 `full_description unknown` 實為「類別缺口」而非「資訊不足」，補齊 18 個高頻職類（營造土木／室內設計／水電空調／工安環安衛／汽修、保全／清潔房務／司機／物業管理、攝影剪輯／文字編輯翻譯／直播創作者、美容美髮／健身救生／獸醫寵物、金融房仲／專利智財／社工教保），並於 BigQuery `job_role_classifications.sql` 區分 **`資訊不足`**（非完整內文）與 **`其他非目標職類`**（完整內文但屬體系外）。
2. **技能 Schema 升級為 `17` 類並清洗偏誤**：
   - 拆開混裝的 `language` → **`programming_language`** ＋ **`natural_language`**，新增 **`construction_mep`**、**`finance_legal`**、**`healthcare_clinical`**。
   - 用 Gemini（僅花費 `\$0.0655` USD）清洗 `4,748` 個標準詞與 `207` 個多類漂移詞，將字典 `other` 黑洞從 **`28.1%` 壓縮至 `1.4%`**；並補標 `1,906` 篇全新台灣 104 中文職缺（`19,807` 筆逐字技能，花費 `\$2.22` USD），將中文／混合技能佔比從 `21.2%` 拉升至 **`34.5%`**。
3. **防 Data Leakage（零跨公司外洩）＋ PCGrad 多任務梯度衝突修正**：
   - 以 SimHash 近重複去重搭配**嚴格公司名稱分群切分**（`train ∩ test = 0`），並於 `train_v8.py` 實測約 `48%` 訓練步存在 Role vs Skill 梯度衝突，透過 PCGrad 動態投影化解。
4. **Risk-Coverage 最佳化與全維度偏誤稽核**：
   - 在 Unseen-Company 驗證集上以有界錯誤風險最大化覆蓋率，於完全未見過公司的測試集（`n = 1,773`）達成：
     - **整體 L1 / L2**：**`95.09%`** / **`92.29%`**（Macro F1 **`91.66%`**）
     - **18 個全新職類 L2**：**`92.27%`**（與舊 63 類 `92.29%` 持平）
     - **長文本多視窗 L2**：**`93.46%`**（高於短文本 `91.71%`）
     - **Risk-Coverage 操作點**：自主覆蓋率 **`62.89%`**、錯誤風險 **`2.42%`**、**綠區精準率 `98.01%`**、誤拒識僅 **`1 / 1,712`（`0.06%`）**
     - **零幻覺 & 否定句洩漏**：`1,530` 篇未見公司測試集、`6,279` 筆技能中均為 **`0` 筆（`0.0%`）**

### B. 本機一鍵執行 V8 訓練、匯出與 GCS 回補指令
```bash
export PYTHONPATH=/Users/tyllersun/Desktop/xhange/xdata-pipelines:/Users/tyllersun/Desktop/xhange/xdata-local-distill
python3 -u train_v8.py && python3 -u export_onnx_v8.py
python3 -u backfill_v8_roles_to_gcs.py --max-total-usd 9.50 --max-yellow-usd 3.50 --max-yellow-scopes 40000
```
