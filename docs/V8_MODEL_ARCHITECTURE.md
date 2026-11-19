# XData V8 職類分類與技能擷取

模型架構、訓練方法與 INT8 評測  
實作版本 `4e54d325532e77da8b17a23aae6383a639fbe582` · 2026 年 11 月 19 日

## 摘要

XData Unified Model V8 用同一個多語文字編碼器處理原始職缺標題與內文，輸出階層式職類和附有原文位置的技能。主幹沿用 V7 的多視窗編碼、跨窗融合和兩階段技能擷取。V8 將職類擴至 16 個 L1 大類與 81 個 L2 細類，將技能擴至 17 類，並加入共享 encoder 的 PCGrad 與職類三路分流門檻搜尋。

已存檔的 INT8 評測中，體系內 L2 Top‑1 為 **92.29%**。職類三路分流對 **62.89%** 的樣本做本地決策，其中 **2.42%** 出錯。技能詞條 F1 在神經候選模式為 **62.32%**，啟用字典補抓後為 **64.25%**。中文／混合文字的召回仍明顯低於 ASCII。資料稽核也發現 V8 測試列與 V7 訓練輸入有精確重合，因此這些結果應解讀為該版切分上的離線表現。第 6 節列出分母與限制。

| 規格 | V8 實作 |
| --- | --- |
| 輸入 | 原始標題與內文，最多 4 個視窗，每窗最多 384 tokens |
| 職類輸出 | `job-role-v4` 的 L2 職類、L1 父類與 OOT（體系外）分數 |
| 技能輸出 | 原文詞條、17 類技能、3 種語氣與字元區間 `[start, end)` |
| 推論組件 | ONNX Runtime CPU 執行共享圖，NumPy 執行技能第二階段 |
| 發布套件 | INT8 ONNX、Stage‑2 權重、tokenizer、模型 manifest |

## 1 完整架構圖

![XData Unified Model V8 的共享多視窗 encoder、職類與技能兩條分支、ONNX 外解碼與訓練流程](v8-architecture.svg)

**圖 1**　A 是共享編碼。B 將整份職缺壓成一個向量後做 L1、L2 與 OOT 比對，並交給三路門檻。C 先找技能邊界，再對候選片段判技能類別與語氣。D 是訓練流程，PCGrad 只修改共享 encoder 的梯度。虛線框表示推論時在 ONNX 圖外執行的模組。技能第二階段仍是可訓練的神經分類器。

## 2 模型與張量

### 2.1 原文視窗與共享編碼

視窗以 `query: [title] <標題>` 加上連續內文片段建構，每窗重複標題。分段依據含換行與句界，並保留每個有效內文 token 的原始字元偏移。長內文可用最後一窗覆蓋尾段，超出預算時中間可能被跳過。最大 1,536 個 token slot 包含重複標題與特殊 token。模型輸入含 `input_ids`、`attention_mask`、`is_title_mask`、`is_body_mask`、`chunk_mask` 和 `has_title`，偏移由外部解碼器保留。

以 B 為批次、K 為視窗數、L 為每窗 token 數、D 為 384。E5-small encoder 將各窗獨立編碼，堆疊成 B × K × L × D。E5 原始模型有 12 層，V8 取最後一層的逐 token 表徵。[1]

`CrossChunkContextFusion` 先把每窗的第一個 token 和有效 token 平均各取 0.5，得到 K 個摘要。6 頭自注意力只在這 K 個摘要之間運算，並遮掉填充窗。摘要經殘差與 LayerNorm，再乘逐維 `tanh` gate 後加回窗內各 token。這一層交換的是窗級訊息，注意力矩陣大小隨 K² 成長。

`LatentZoneSalienceHead` 以 384 → 128 → 5 的 MLP 為每個 token 預測區域。五類為 `NOISE`、`NEGATED`、`DUTY`、`REQ_REQUIRED`、`REQ_PREFERRED`。職類分支用 NOISE 機率調整池化權重。技能分支以 NOISE 與 NEGATED 抑制候選，並把區域機率送進第二階段。

### 2.2 職類分類與體系外原型

職類頭合併標題 token 平均、兩個跨窗非標題 attention pool、各窗的首 token 平均，以及 `has_title`。非標題注意力分數加入可學習係數乘上 `log(1 − P(NOISE))`。串接後共 1,537 維，經 MLP 投影並 L2 正規化成 384 維文件向量 z。

z 與 81 個 L2、16 個 L1 及 24 個 OOT 可學習原型計算 cosine similarity。24 個 OOT 相似度取最大值，對 L2 和 L1 各加一個 OOT logit。兩個 head 以各自尺度輸出 82 與 17 維 logits。這種向量比對與原型分類的研究相關，V8 的原型是可訓練參數。[2]

### 2.3 技能候選與細分類

Stage 1 對每個窗內的內文起點 i 只計算終點 i 至 i + 13。64 維 Q/K 經 RoPE 後內積，加入 BIO 的起點與終點分數，再扣除由 NOISE／NEGATED logits 得到的懲罰。候選分數為 B × K × L × 14，計分的起訖組合數為 O(BKLW)，W = 14。片段需落在同一視窗並通過內文 mask。[3][4]

Stage 2 將候選的起點、終點、片段平均、左右各最多 6 tokens 的平均、跨度 embedding 和區域特徵串接成 1,984 維。區域特徵由片段與鄰近上下文的區域機率投影而來。MLP 得到 256 維向量，接 17 個 cosine 類別原型和 3 類線性語氣頭。`required` 是必備，`preferred` 是加分，`mentioned` 是提及。否定由區域預測及解碼規則排除。

實作入口為 [model_v8.py](../model_v8.py)、[model_v7.py](../model_v7.py) 與 [raw_chunker.py](../raw_chunker.py)。

## 3 標註與資料治理

### 3.1 職類體系與技能標籤

沿用 V7 的 63 個 L2、12 個 L1，V8 新增 18 個 L2，其中 15 個分布在四個新 L1，另外 3 個加入既有 L1。既有類別保留，同步調整部分標題別名和判斷線索。

| L1 家族 | 新增 L2 |
| --- | --- |
| 營造建築與環安衛 | 營造土木、建築室內設計、水電空調、工安環安衛、汽修 |
| 物業保全清潔與運輸 | 保全、清潔房務、司機配送、物業管理 |
| 影視媒體與文字創作 | 影音攝影製作、文字編輯翻譯、主持表演與創作者 |
| 美容健身與生活服務 | 美容美髮、健身運動教練、寵物美容與獸醫 |
| 企業職能及醫療照護（既有） | 金融服務與房仲、專利智財、社工諮商與教保 |

技能將舊 `language` 拆成 `programming_language` 和 `natural_language`，再加入 `construction_mep`、`finance_legal`、`healthcare_clinical`。其餘 12 類為 `business`、`cloud`、`data`、`database`、`design`、`devops`、`framework`、`hardware`、`office`、`other`、`security`、`soft_skill`。類別順序以 manifest 和 `SKILL_CATEGORIES_V8` 為準。

### 3.2 教師標註與弱監督

V8 將 V6 既有職類資料與依新體系整理的樣本合併。新體系標註優先，舊 `unknown` 會依新體系重新檢查。明確命中新類則改標，有新類候選且難以定案則移除，以免將目標職類當成 OOT 訓練。新增資料透過題名規則與 Gemini Decision API 標註。

技能資料合併既有職缺內文標註和 104 中文補標。本機補標產物有 1,906 篇與 19,807 個技能標籤。映射流程用 Gemini Flash-Lite 清理詞表類別，並以原文子字串和否定規則驗證補標。正向詞表的 `other` 從舊詞表 1,214／4,320（28.10%）變為 68／4,748（1.43%）。合併後非 ASCII 正向技能標籤占 34.47%，原資料為 21.24%。

技能詞以原文匹配對齊 token 邊界。規則產生區域銀標，有明確技能標籤時可修正原本被標為 NOISE 的區塊。詞表命中但沒有正標的有效候選會進入 positive–unlabeled（PU）遮罩，降低弱標漏標造成的懲罰。訓練時另外遮蔽部分標題及節標題，以減少模型依賴固定版型。[5]

### 3.3 去重與切分

建立資料集時先合併並去重。角色以 job ID 與正規化標題／內文鍵去重，技能另用 body hash。兩者各自使用 64-bit 字元 4-gram SimHash，再透過四個 16-bit bucket 找 Hamming distance ≤ 4 的近重複候選。這個近似搜尋只能檢查命中 bucket 的配對。[6]

按正規化公司名稱做約 80／10／10 的確定性分桶。職類缺公司時按文件鍵分桶，極少量類別另有評估配額。下表為本機資料檔的列數。V8 各任務三組切分間的非空公司名稱交集為 0。職類 test 只有 301／1,773 列有可用公司鍵。跨任務和 V7 warm start 的重合另見第 6 節。

| 本機資料 | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| 職類 | 14,409 | 1,802 | 1,773 |
| 技能 | 11,227 | 1,388 | 1,530 |

實作入口為 [v8_taxonomy_v4.py](../v8_taxonomy_v4.py)、[curate_v8_data.py](../curate_v8_data.py) 與 [build_v8_datasets.py](../build_v8_datasets.py)。

## 4 訓練方法

### 4.1 初始化與抽樣

V8 優先從 V7 checkpoint 延續可對應的張量，V7 檔案缺席時程式回退讀取 V6。舊職類原型按 ID 複製，技能原型按名稱遷移。程式／自然語言都從舊 `language` 出發。金融法務初始向量以 `business` 和 `other` 混合，營造機電以 `hardware` 和 `other` 混合，臨床醫療沿用 `other` 初始向量。18 個新 L2 將職稱別名、線索和描述組成文字，用文件向量初始化。4 個新增 L1 以其子類原型平均後正規化。

職類抽樣以類別頻數的平方根倒數為基礎，對難例、新類、多視窗和高混淆職類乘上權重。技能抽樣增加多視窗、含非 ASCII 技能或指定台灣平台，以及稀有類別的文件比重。銀標樣本的職類權重為 0.70。L1、L2 和技能類別交叉熵使用不同強度的訓練集 log prior 調整。[7]

### 4.2 兩個任務的目標

| 職類 loss 項目 | 係數或設定 |
| --- | --- |
| L2 與 L1 加權交叉熵 | L2 1.00，L1 0.50 |
| 區域交叉熵 | 0.30 |
| 同父類 margin | 0.35，margin 0.18 |
| 全域 Top‑3 易混淆類別 margin | 0.50，margin 0.20 |
| 雙向 OOT margin | 0.55，體系內外 margin 均為 0.16 |
| 原型正則 | 舊 L2 原型按頻數加錨定，新 L2 可自由調整。OOT 正交損失 0.08 |

| 技能 loss 項目 | 係數或設定 |
| --- | --- |
| Banded PU pointer | 1.35，正例 margin 0.40，噪音／否定負例額外加 0.35 到負例 logit |
| BIO 與區域交叉熵 | BIO 0.50，區域 0.70 |
| Stage‑2 類別與語氣交叉熵 | 類別 1.00，語氣 1.40，有對齊正例時啟用 |
| 詞表重播 | 0.25，奇數 step 至多取 48 個詞，用於技能類別 |
| 技能任務整體 | 反傳前乘 0.90 |

Pointer loss 對正樣本的 `margin − score` 和負樣本的 `score + noise_penalty` 分別做含零基準的 log-sum-exp。未標註的詞表命中會從負例列表排除。這是專案採用的 PU 遮罩目標，文獻的 nnPU 風險估計器提供背景。[3][5]

### 4.3 PCGrad 與最佳化

每步各取 20 篇職類與 10 篇技能文件。先反傳技能並保存 encoder 梯度 gₛ，再反傳職類得到 gᵣ。若內積 d = gₛ · gᵣ < 0，對雙方向分別扣掉 `(d / ‖g_other‖²) × g_other` 再加總。其餘情況直接相加。CrossChunk、LatentZone 和兩個任務頭沿一般反傳規則累積梯度。PCGrad 可關閉，XLA 路徑跳過這一步。[8]

凍結詞嵌入表，AdamW 分組學習率為 encoder 1.8 × 10⁻⁵、其餘模組 1.2 × 10⁻⁴。預設 1,800 步、warm-up 100 步、cosine 衰減、梯度裁切 1.0，每 450 步驗證。MPS 使用長度分桶和 microbatch。模型選擇依驗證集的 L2、新類、多窗、OOT、技能 F1、非 ASCII recall 與語氣正確率加權。保存 FP32 權重以及省略凍結詞嵌入的精簡權重。

OOT 原型同時受梯度更新與線上球面 EMA 影響。每步將 OOT 文件分配到 cosine 最近的原型，混合近期估計與模型參數。前 85% 的訓練每 50 步檢查低使用量原型，可分裂使用量高的原型以復活低使用量原型。

實作入口為 [train_v8.py](../train_v8.py)、[train_v7.py](../train_v7.py) 與 [train_v6.py](../train_v6.py)。

## 5 校準與交付

### 5.1 職類階層分數與三路分流

驗證集用於選擇雙層溫度與 L1 融合權重。計算 `p₁ = softmax(logits₁ / T₁)` 與 `p₂ = softmax(logits₂ / T₂)` 後，以 `log p₂(r) + α × log p₁(parent(r))` 排序。L1 取選中 L2 的父類，OOT 對應 L1 的 OOT。部署套件保存 T₁ = T₂ = 1.00、α = 0.45。[9]

| 路由 | V8 離線評測與角色回補腳本的操作點 |
| --- | --- |
| 綠區 `local_accept` | 聯合首選在體系內且 P(OOT) < 0.12。另須滿足 L2 ≥ 0.92，或同時滿足 L1 ≥ 0.90、L2 ≥ 0.78、margin ≥ 0.15 |
| 紅區 `local_abstain_unknown` | 綠區未成立。另須滿足 P(OOT) ≥ 0.88，或同時滿足聯合首選為 OOT、P(OOT) ≥ 0.78、L2 < 0.18 |
| 黃區 `fallback_gemini` | 餘下案例可交由 Gemini Decision API |

L2、L1 信心取各自 softmax 中的值。Margin 是聯合排序選中的 L2 機率減去體系內 L2 機率的第二高值。覆蓋率以綠區加紅區除以總數。自主錯誤風險以綠區錯分（含 OOT 誤收）與體系內誤入紅區之和除以自主決策數。

驗證集上掃描門檻時，程式同時限制自主風險、OOT 誤收率與體系內誤拒率。若無可行組合，選風險最低、同風險下覆蓋率最高的組合。採用名目 ε = 3% 的設定時，驗證集覆蓋率 61.88%、自主風險 1.52%，但 OOT 誤入綠區率為 10.14%（7／69），超過 4.50% 的限制。依程式的候選條件，已存檔操作點走最低風險回退，ε 是搜尋目標。[10]

### 5.2 技能解碼與包裝

技能門檻用驗證集前 350 篇掃描，本版採 span score ≥ −0.30、無效區域機率 < 0.45、否定機率 < 0.30。按分數排序並消除重疊，再以字元偏移回切原文。詞邊界、非技能／聯絡資訊、否定範圍與重複詞都有額外過濾。神經候選模式仍可由詞表覆寫已知詞類別。混合模式會額外從原文以字典找漏掉的候選，並用區域機率或子句規則判斷語氣，兩者共享原文與否定護欄。

ONNX 使用 opset 17，B、K、L 為動態維度。詞嵌入採每列 INT8 加 FP16 scale，查表後轉回 FP32。MatMul／Gemm 交給 ONNX Runtime 做動態 QInt8 量化。ONNX 回傳角色 logits、區域 logits、BIO logits、banded span scores 和 hidden states。Stage 2 在 NumPy 中用 `span_heads.npz` 執行。[11]

| 檔案 | 用途 |
| --- | --- |
| `xdata_unified_v8_int8.onnx` | 共享 encoder、職類 logits、區域與技能候選。115.27 MiB |
| `span_heads.npz` | 技能 Stage‑2 權重。約 1.97 MiB |
| `tokenizer.json` | Tokenizer 與偏移資訊。約 16.29 MiB |
| `model_manifest.json` | 版本、taxonomy fingerprint、父子映射、技能索引、字典與門檻。約 0.40 MiB |

模型 repo 已保存 V8 匯出與回補實作。角色回補腳本批次處理完整內文，將綠區驗證後寫成 V8 lookup，對高頻黃區 scope 按預算送 Gemini，再發布清洗快照。dbt 要求 lookup 的 taxonomy fingerprint 相符才採用。未能解析的職缺依內文完整度顯示「其他非目標職類」或「資訊不足」。日常清洗的本機 checkout 仍將 ONNX 載入器指向 V5 名稱與輸入格式。V8 離線技能結果或角色 lookup 可用性各自對應不同執行路徑，日常 worker 的版本以部署設定與載入日誌為準。

實作入口為 [export_onnx_v8.py](../export_onnx_v8.py)、[calibration_v8.json](../checkpoints/calibration_v8.json)、[backfill_v8_roles_to_gcs.py](../backfill_v8_roles_to_gcs.py) 與 [管線載入器版本 54e9f7f](https://github.com/Xchange-Taiwan/xdata-pipelines/blob/54e9f7f/xdata_pipeline/cleaning/local_unified_onnx.py)。

## 6 評測結果與解讀

### 6.1 職類分類與分流

| 測試指標 | V8 INT8 | 分母或定義 |
| --- | ---: | --- |
| L1／L2 Top‑1 | 95.09%／92.29% | 體系內 1,712 筆 |
| L2 Macro F1 | 91.66% | 體系內職類等權 |
| 新 18 類／舊 63 類 L2 | 92.27%／92.29% | n = 194／1,518 |
| 單窗／多窗 L2 | 91.71%／93.46% | n = 1,146／566，依實際窗數 |
| 自主覆蓋率／錯誤風險 | 62.89%／2.42% | 1,115／1,773，27／1,115 |
| 綠區精準率 | 97.66% | 1,086／1,112，含 OOT 誤收 |
| 體系內綠區精準率 | 98.01% | 1,086／1,108 |
| 體系內誤入紅區 | 0.06% | 1／1,712 |
| OOT 進紅區／誤入綠區 | 3.28%／6.56% | 2／61、4／61 |

報告另有一組預設拒答判定，OOT recall 42.62%，體系內保留率 96.73%。它使用 `default_abstain_l2`、`default_abstain_l1` 與 `hard_floor_l2` 等閾值，和三路門檻的紅區召回是不同指標。

### 6.2 技能擷取與資料切片

詞條 P／R／F1 按文件比對小寫且去頭尾空白的詞集合，語氣準確率在命中詞上計算。技能 span 的位移及否定另有稽核。以下兩種解碼均用相同的 1,530 篇。

| 指標 | 神經候選 | 神經加字典補抓 |
| --- | ---: | ---: |
| 詞條 Precision／Recall | 80.15%／50.97% | 80.48%／53.47% |
| 詞條 F1 | 62.32% | 64.25% |
| 詞條加類別 F1 | 60.96% | 62.89% |
| 命中詞語氣準確率 | 72.07% | 63.71% |
| ASCII／非 ASCII 詞條 Recall | 68.05%／23.76% | 71.97%／24.00% |
| 104 詞條 Recall | 40.20% | 40.75% |
| 原文偏移不符 | 0／5,475 | 0／6,279 |
| 規則辨識的否定子句洩漏 | 0／426 | 0／426 |

非 ASCII 包含純中文、混合文字，也包含其他非 ASCII 詞。神經模式依參考標籤的類別統計詞條命中，`finance_legal` recall 為 7.27%（support 55），`healthcare_clinical` 為 5.67%（support 247）。原文一致與否定稽核反映字串切片和規則覆蓋，詞條的語意正確性應看 Precision 與 F1。

### 6.3 切分與 warm start 稽核

對本機 JSONL 以「正規化標題＋去頭尾空白後的完整內文 SHA‑256」做精確去重交集。V8 同任務 train/test 交集為 0，但 V8 職類 test 與技能 train 有 **112** 個唯一鍵重合，技能 test 與職類 train 有 **135** 個重合。兩任務共享 encoder，因此單任務的公司分桶無法代表聯合訓練隔離。

與 V7 訓練程式讀取的舊資料比對，V8 職類 test 與舊職類 train 有 **1,263** 個唯一鍵重合，V8 技能 test 與舊技能 train 有 **911** 個。這是對輸入檔的交集稽核。重合列是否在舊訓練的有放回抽樣實際入批，現有資料無法逐列確定。報告中的 `unseen_company` 應依此限制解讀。V7 和 V8 的 taxonomy、切分與標註均不同，現有報告也沒有同一資料上的 PCGrad 或架構消融。

數據來源為 [metrics_report_v8_onnx.json](../checkpoints/metrics_report_v8_onnx.json) 和本機 `data/` 切分產物。

## 7 參考文獻與實作對照

[1] Wang et al. (2024). *Multilingual E5 Text Embeddings: A Technical Report*. arXiv:2402.05672. V8 使用其多語 E5-small backbone 的 token 表徵。[原文](https://arxiv.org/abs/2402.05672) · [模型設定](https://huggingface.co/intfloat/multilingual-e5-small/blob/main/config.json)

[2] Snell, Swersky & Zemel (2017). *Prototypical Networks for Few-shot Learning*. NeurIPS. 類別原型的研究背景。V8 採 cosine 與可訓練原型。[原文](https://papers.neurips.cc/paper_files/paper/2017/hash/cb8da6767461f2812ae4290eac7cbc42-Abstract.html)

[3] Su et al. (2022). *Global Pointer: Novel Efficient Span-based Approach for Named Entity Recognition*. arXiv:2208.03054. V8 將邊界配對限於固定帶寬，並將類別和語氣判斷放到第二階段。[原文](https://arxiv.org/abs/2208.03054)

[4] Su et al. (2021). *RoFormer: Enhanced Transformer with Rotary Position Embedding*. arXiv:2104.09864. RoPE 用於技能指標頭的 Q/K。[原文](https://arxiv.org/abs/2104.09864)

[5] Kiryo et al. (2017). *Positive-Unlabeled Learning with Non-Negative Risk Estimator*. NeurIPS. PU 問題背景。V8 以詞表遮罩未標註候選，使用自有 span loss。[原文](https://papers.nips.cc/paper/2017/hash/7cce53cf90577442771720a370c3c723-Abstract.html)

[6] Charikar (2002). *Similarity Estimation Techniques from Rounding Algorithms*. STOC. 近似相似度雜湊的研究背景。V8 使用字元 4-gram 與自訂 bucket 比對。[原文](https://courses.compute.dtu.dk/02289/2022/approxds/charikar.pdf)

[7] Menon et al. (2021). *Long-tail learning via logit adjustment*. ICLR. 職類與技能類別交叉熵的頻率先驗調整。[原文](https://arxiv.org/abs/2007.07314)

[8] Yu et al. (2020). *Gradient Surgery for Multi-Task Learning*. NeurIPS. V8 對角色與技能的共享 encoder 梯度做雙向投影。[原文](https://papers.neurips.cc/paper/2020/hash/3fe78a8acf5fda99de95303940a2420c-Abstract.html)

[9] Guo et al. (2017). *On Calibration of Modern Neural Networks*. ICML. 溫度校準背景。V8 另最佳化階層融合權重。[原文](https://proceedings.mlr.press/v70/guo17a.html)

[10] Geifman & El-Yaniv (2017). *Selective Classification for Deep Neural Networks*. NeurIPS. V8 使用 risk–coverage 的評估方式，另實作三路經驗門檻搜尋。[原文](https://papers.neurips.cc/paper_files/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html)

[11] ONNX Runtime. *Quantize ONNX models*. 動態量化的工具與規格。[官方文件](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)
