# 模型 D（TrOCR-small 微調）結果整理

最後更新：2026-12-24。負責：joe20051119。
規格以 `CLAUDE.md` 為準；本檔只整理實驗、結果與決策，供審查。實作說明見 `src/models/model_d.py`。文中的「指南」是開發時的內部文件，不在本 repo。

## 1. 結論

- **最終版 D：`d_crohme_ep16_exp74.43.pt`（`image_mode: resize`，ep16）+ beam 5。**
  CROHME 2014 test：ExpRate **41.28%**、≤1 59.94%、≤2 67.14%、SER 17.75%。
  - `CLAUDE.md`「評估」的目標：ExpRate ≥35% ✅、≤2 ≥55% ✅、SER <15% ❌、推論 <500 ms ❌（i5-10210U 平均 1,613 ms，見第 4.4 節）。
- 影像處理 resize（直接縮放成 384×384）優於 pad（白邊補成正方形再縮放）：
  test +3.65 pp（37.63% → 41.28%，beam 5，McNemar p = 0.011）；進步集中在 11–20 token 的式子（+10.45 pp，p = 0.0003），
  ≤10 token 兩者相同。val 也是 resize 較高（74.43% vs 70.59%），選擇依據是 val。
- beam 5 對 greedy：+0.41 pp（只有 beam 對 8 筆、只有 greedy 對 4 筆，p = 0.39），量不出差異；
  greedy 的推論時間只有 beam 5 的約 37%（Ryzen 7 8845HS）。
- int8 dynamic quantization（CPU，Ryzen 7 8845HS）：beam 5 推論時間 1,151 → 536 ms（−53%），ExpRate −1.12 pp（41.28% → 40.16%）。
- 與只用 CROHME 訓練的 C baseline（42.60%）接近，低於 B、C 的預訓練 + 微調版（59.13%、64.81%）：
  大型的一般手寫文字預訓練（6,160 萬參數）沒有比 MathWriting 數學式預訓練的小模型（C：638 萬參數）有效（第 5.4 節）。

## 2. 評估方式與注意事項

- 指標一律用凍結的 `src/eval/metrics.py`；D 的輸出先 `" ".join(tokenize(normalize(s)))` 再比較，與 A–C 相同。
- **CROHME val（442 筆）只拿來挑 best epoch 與選 pad / resize**：約 45% 的標註在 train 出現過，會高估。
  最終版 val 74.43% 對上 test 41.28%，高估 33 pp（C baseline 是 34 pp）；表中另列 `unseen`（val 中標註沒出現在 train 的 245 筆，±6 pp）。
- **沒有跑開發集**（CROHME 2016 + 2019 test）：D 只比較了 pad / resize 兩個設定，依指南用 val 決定；
  D 只列一組（`CLAUDE.md`「評估」），之後也不再調整設定。要補的話見第 7 節。
- **test 的使用紀錄（如實揭露）**：
  1. 12/13 pad 版訓練完，跑 test（beam 5、greedy）。
  2. 同日訓練 resize 版（pad 與 resize 都要做是指南第 3 節的要求，不是看了 test 才決定），訓練完跑 test。
     以 val 選 resize；test 的結果方向相同。
  3. 同日對 resize 版跑 int8 的 test（只量速度與準確率的取捨，沒有拿來選模型）。
  4. 12/21 在本機 CPU 對兩個版本重跑 test（同樣的 checkpoint，沒有任何修改），取得逐筆預測做第 5 節的分析。
- **本檔的分數是 12/21 在 CPU（fp32）重跑的結果**，與 12/13 在 Colab GPU 上的分數只有浮點誤差：
  最終版 beam 5 的 ExpRate 相同（41.28%），各指標差距 ≤0.21 pp（≤2 筆）。

  | 版本 | 解碼 | Colab GPU（12/13）ExpRate / ≤1 / ≤2 / SER | CPU（12/21，本檔） |
  |---|---|---|---|
  | resize | beam 5 | 41.28 / 59.94 / 67.24 / 17.82 | 41.28 / 59.94 / 67.14 / 17.75 |
  | resize | greedy | 40.87 / 59.13 / 66.43 / 18.58 | 40.87 / 59.13 / 66.43 / 18.57 |
  | pad | beam 5 | 37.63 / 55.88 / 62.07 / 22.27 | 37.63 / 55.78 / 61.97 / 22.35 |
  | pad | greedy | 36.92 / 54.56 / 61.05 / 22.69 | 36.71 / 54.56 / 61.16 / 22.76 |

## 3. 模型與訓練設定

| 項目 | 設定 |
|---|---|
| 預訓練模型 | `microsoft/trocr-small-handwritten`（`VisionEncoderDecoderModel`）：DeiT encoder 12 層、hidden 384；TrOCR decoder 6 層、d_model 256；共 61.6 M 參數，全部微調 |
| 輸出 vocab | 沿用 TrOCR tokenizer（XLM-R sentencepiece，64,044 個 token；指南的方案 (a)），直接學 LaTeX 字串；train 標註最長 90 個 TrOCR token |
| tokenizer 載入 | `requirements.txt` 沒有 `sentencepiece`，以 `XLMRobertaConverter` 由 protobuf 建出 fast tokenizer（`src/models/model_d.py`） |
| 影像 | 黑底白字反相成白底黑字 → RGB → 384×384；`pad`：白邊補成正方形再縮放；`resize`：直接縮放（processor 預設） |
| 解碼 | HF `generate`（`num_beams`、`max_length=200`）；輸出 `" ".join(tokenize(normalize(s)))` |
| 訓練程式 | `src/train/train_d.py`：沿用共用框架的慣例（AdamW、線性 warmup + cosine、fp16 autocast + GradScaler、grad clip 1.0、seed 42、每個 epoch 用 CROHME val greedy ExpRate 挑 best、`best_name` 命名） |
| 資料增強 | A–C 共用（rotation ±3°、scale 0.9–1.1、shear ±0.1、筆畫 2–4 px），線上即時渲染 |
| 硬體 | Colab Pro（NVIDIA L4），batch 16；pad 版約 70 s／epoch（含 val） |

| 設定檔 | 影像 | 資料 | epoch | lr | 其他 |
|---|---|---|---|---|---|
| `model_d.yaml` | pad | CROHME train 8,392 筆 | 20 | 5e-5 | weight decay 0.01、warmup 500、`min_lr_ratio` 0.01 |
| `model_d_resize.yaml`（**最終版**） | resize | 同上 | 20 | 5e-5 | 同上 |

- 兩個設定檔只差 `image_mode`（`tests/test_model_d.py` 檢查）；`model_d_resize.yaml` 補上預設值後與最終版 checkpoint 內存的 `config` 完全相同。
- D 的訓練預算（20 epoch）是依指南的微調起點設定；`CLAUDE.md` 的公平比較預算只規範 A–C。

## 4. 結果

### 4.1 CROHME 2014 test（986 筆，主表）

| 版本 | checkpoint | 解碼 | ExpRate | ≤1 | ≤2 | SER |
|---|---|---|---|---|---|---|
| pad | `d_crohme_ep19_exp70.59.pt` | greedy | 36.71% | 54.56% | 61.16% | 22.76% |
| pad | 同上 | beam 5 | 37.63% | 55.78% | 61.97% | 22.35% |
| resize | `d_crohme_ep16_exp74.43.pt` | greedy | 40.87% | 59.13% | 66.43% | 18.57% |
| resize（**最終版**） | 同上 | **beam 5** | **41.28%** | **59.94%** | **67.14%** | **17.75%** |
| 目標 | | | ≥35% | | ≥55% | <15% |

依標註長度（ExpRate）：

| 版本 | 解碼 | 1–10（401） | 11–20（287） | 21–30（191） | ≥31（107） |
|---|---|---|---|---|---|
| pad | greedy | 55.11% | 32.06% | 21.47% | 7.48% |
| pad | beam 5 | 56.11% | 32.75% | 23.04% | 7.48% |
| resize | greedy | 55.61% | 42.51% | 23.56% | 12.15% |
| resize | beam 5 | 55.86% | 43.21% | 24.08% | 12.15% |

- 分母固定 986；204 token 的 `505_em_51` 照算（必然算錯）。
- 標註沒出現在 CROHME train 的 958 筆：最終版 40.40%、pad 36.64%（beam 5）。

### 4.2 CROHME val（挑 best 用，僅供參考）

| 版本 | best epoch（共 20） | val ExpRate | ≤1 | ≤2 | SER | val unseen（245） |
|---|---|---|---|---|---|---|
| pad | 19 | 70.59% | 82.35% | 88.24% | 6.81% | 55.92% |
| **resize（最終版）** | **16** | **74.43%** | **86.88%** | **89.82%** | **5.48%** | **60.82%** |

### 4.3 int8 dynamic quantization（CPU）

`python -m src.train.score_d --checkpoint <pt> --device cpu --int8`：`torch.ao.quantization.quantize_dynamic` 把所有 `nn.Linear` 轉成 int8（只限 CPU）。

| 最終版 | 解碼 | ExpRate | ≤1 | ≤2 | SER | 平均推論時間 |
|---|---|---|---|---|---|---|
| fp32 | beam 5 | 41.28% | 59.94% | 67.24% | 17.82% | 1,151 ms |
| int8 | beam 5 | 40.16% | 56.90% | 64.50% | 20.20% | 536 ms |
| fp32 | greedy | 40.87% | 59.13% | 66.43% | 18.58% | 430 ms |
| int8 | greedy | 39.25% | 54.97% | 63.49% | 21.13% | 247 ms |

（本表為 12/13 的數字：fp32 的準確率是 Colab GPU 的結果，int8 與所有時間是本機 CPU。）

### 4.4 推論時間

**規格量測（12/24，pegasus31197 的 i5-10210U 筆電）**：最終版 resize fp32、batch 1、beam 5、4 threads、warm-up 10、只計 `generate()`、test 全部 986 筆。
**平均 1,613 ms**（中位數 1,338、最慢 13,784 ms），未達 <500 ms 的目標。量測指令：
`python -m src.train.score_d --checkpoint <pt> --split test --device cpu --beam 5 --threads 4 --time`。

以下是 AMD Ryzen 7 8845HS（筆電）的數字，不是規格機器，只用來比較設定：

| 條件 | beam 5 平均（中位數） | greedy 平均（中位數） |
|---|---|---|
| resize fp32 | 1,151 ms（922） | 430 ms（373） |
| resize int8 | 536 ms（446） | 247 ms（217） |
| pad fp32 | 1,142 ms（930） | 424 ms（371） |

- 第 4.3 節與上表沿用舊版計時結果。當時以測試集前 10 筆暖機，只計其餘 **976 筆** 的 `generate()` 時間（batch 1、4 threads、torch 2.11.0）。
- greedy、int8 與 pad 沒有在 i5-10210U 上量。
- 同一台 i5-10210U 上 C 平均 341.3 ms，D 約為 4.7 倍。原因：encoder 輸入固定 384×384（576 個 patch，與式子大小無關），decoder 每一步都要 attend 全部 patch；參數量是 C 的 9.7 倍。

## 5. 分析

### 5.1 resize vs pad（test +3.65 pp）

test 逐筆比較（beam 5）：只有 resize 對 112 筆、只有 pad 對 76 筆，McNemar p = 0.011（greedy：113 vs 72，p = 0.0032）。

| 長度 | pad → resize | 只有 pad 對 | 只有 resize 對 | p |
|---|---|---|---|---|
| 1–10 | 56.11% → 55.86%（−0.25） | 42 | 41 | 1 |
| 11–20 | 32.75% → 43.21%（+10.45） | 18 | 48 | 0.0003 |
| 21–30 | 23.04% → 24.08%（+1.05） | 15 | 17 | 0.86 |
| ≥31 | 7.48% → 12.15%（+4.67） | 1 | 6 | 0.13 |

依影像寬高比（test 影像高 116 px；寬高比中位數 2.77、最大 11.4）：

| 寬高比 | 筆數 | pad → resize | 只有 pad 對 | 只有 resize 對 | p |
|---|---|---|---|---|---|
| <2 | 313 | 47.28% → 46.65%（−0.64） | 29 | 27 | 0.89 |
| 2–4 | 404 | 33.66% → 40.84%（+7.18） | 24 | 53 | 0.0013 |
| 4–6 | 176 | 35.23% → 34.66%（−0.57） | 16 | 15 | 1 |
| ≥6 | 93 | 26.88% → 37.63%（+10.75） | 7 | 17 | 0.064 |

- 預期：pad 把寬的式子整個縮進 384 px 寬，筆跡只剩約 384 ÷ 寬高比 px 高（中位數約 139 px，寬高比 6 時只剩 64 px），字太小；
  resize 保持筆跡高度、只壓扁寬度。
- 實際：寬高比 <2（兩者幾乎一樣）符合預期，2–4 與 ≥6 有進步，但 4–6 沒有差異，不是單純「越寬越有利」。**原因未確認**；
  兩個版本是各自獨立的訓練（best epoch 19 vs 16），差異也可能部分來自訓練的隨機性。只有一次訓練，無法分開這兩個因素。

### 5.2 beam 5

- 最終版：greedy 40.87% → beam 5 41.28%（+0.41 pp），只有 beam 對 8 筆、只有 greedy 對 4 筆，p = 0.39；四個長度組都在 ±1 筆左右。
- pad 版：+0.91 pp（13 vs 4，p = 0.049），邊緣顯著。
- 主表照規格用 beam 5；但實際使用（Demo）時 greedy 的準確率幾乎相同、時間只有 37%，Demo 預設 greedy。

### 5.3 最終版的錯誤（beam 5、test）

`python -m scripts.analyze_errors runs/d_eval/d_crohme_ep16_exp74.43_test_beam5.tsv`

- 錯 579 筆：edit distance 1 占 31.8%、2 占 12.3%、3–5 占 28.8%、≥6 占 27.1%（C 最終版在開發集是 39.9% / 20.1% / 21.3% / 18.6%：D 的錯比較嚴重）。
- 「只有符號錯（結構對）」35.1%、「結構錯」64.9%；結尾多寫 3 筆、太早結束 3 筆。預測長度超過標註 2 倍的有 14 筆（重複輸出同一段）。
- 依結構：分數 25.94%、上標 28.14%、下標 29.30% 最低；沒有分數、根號、上下標等結構的式子 54.44%。
  最常漏掉與多出的都是 `{` `}`、`_`、`^`：**二維結構（分數、上下標）是 D 最弱的地方**。
- 最常見的替換是大小寫與形近字：`x → X` 17、`C → c` 15、`X → x` 13、`2 → z` 11、`P → p` 9、`m → n` 9、`9 → q` 7、`\times → x` 7、`o → 0` 7；
  另有 `^ → _` 9（上下標位置判斷錯）。
- 錯誤率最高的 token：`C`（25/31）、`!`（16/21）、`.`（14/20）、`r`（27/40）、`X`（20/30）。
- **D 特有的錯誤：指令黏在一起**。D 直接產生 LaTeX 字串，偶爾漏掉指令後面的空白，`\beta x` 變成 `\betax`、`\infty x` 變成 `\inftyx`，
  normalize 後成為不存在的指令。test 有 8 筆預測含 `vocab.txt` 以外的 token（`\betax`、`\inftyx`、`\sinfty`、`\ldot`、`\E` 等），都是這類錯誤。
  A–C 直接輸出 vocab 的 token，不會有這個問題。

### 5.4 與 A–C 的比較

| 模型 | 參數 | 預訓練 | test ExpRate（beam 5） | 出處 |
|---|---|---|---|---|
| B baseline | — | 無 | 35.60% | `docs/model-b-results.md` |
| C baseline | 6.38 M | 無 | 42.60% | `docs/model-c-results.md` |
| **D** | **61.6 M** | **一般手寫文字行（TrOCR）** | **41.28%** | 本檔 |
| B 預訓練 + 微調 | — | MathWriting | 59.13% | `docs/model-b-results.md` |
| C 預訓練 + 微調 | 6.38 M | MathWriting | 64.81% | `docs/model-c-results.md` |

- D 和只用 CROHME 從頭訓練的 C baseline 差不多（−1.32 pp；沒有逐筆預測可做檢定），預訓練 + 微調的 B、C 高出 18–24 pp。
  預訓練資料是不是**數學式**比模型大小重要：TrOCR 的預訓練是一行一行的文字，沒有分數、上下標這類二維結構，而這正是 D 錯最多的地方（第 5.3 節）。
- 依長度（beam 5）：D 在 11–20 token（43.21%）與 ≥31（12.15%）比 C baseline（36.93%、8.41%）好，在 ≤10 token（55.86%）比 C baseline（62.34%）差。
- MathWriting 論文報告的 TrOCR 微調 exact match 約 25%（指南第 3 節），D 在 CROHME 上的 41% 在合理範圍。
- 沒有做的實驗：用 MathWriting 對 D 預訓練、改用 `vocab.txt` 作為輸出（指南方案 (b)）。

### 5.5 vocab 的限制

- D 的輸出不受 `vocab.txt` 限制（TrOCR tokenizer 可以拼出任何字串），但 CROHME train 沒有出現的符號（例如 `\Gamma`、`\Omega`、大寫 `D`）D 也學不到。
- Demo 的符號編輯器把英文與希臘字母全部列出，`vocab.txt` 以外的標成虛線框，讓使用者手動修正（`src/demo/README.md`）。

## 6. 決策紀錄

| 日期 | 決策 | 依據 |
|---|---|---|
| 12/13 | 輸出用 TrOCR tokenizer（方案 (a)） | 改動最少、保留預訓練 decoder（指南建議先做 (a)） |
| 12/13 | tokenizer 用 `XLMRobertaConverter` 由 protobuf 建立 | `requirements.txt` 沒有 `sentencepiece`，不改共用需求 |
| 12/13 | lr 5e-5、batch 16、20 epoch | 指南第 3 節的微調起點；best 在 ep16（resize）、ep19（pad）。pad 的 best 接近最後一個 epoch，多訓練可能還會進步（未驗證） |
| 12/13 | 加入 int8 選項（`score_d --int8`） | fp32 beam 5 在 CPU 上 1.1 s，int8 減半，準確率只掉約 1 pp |
| 12/13 | **最終版 D = resize ep16 + beam 5** | val 74.43% > pad 70.59%；test 同方向（p = 0.011） |
| 12/21 | 新增 `configs/model_d_resize.yaml` | repo 原本只有 pad 版設定，無法重現最終版 |

## 7. 待辦

1. ~~在 i5-10210U 上量 D 的推論時間~~（12/24 完成，見第 4.4 節）。
2. （選擇性）開發集評分：本機 CPU 約需數小時，建議用 Colab；`--data data/crohme_dev --split val`。
3. （選擇性）第 5.1 節 resize 進步的原因：用不同 seed 各重訓一次，分開影像處理與訓練隨機性的影響。
4. （選擇性）pad 的 best 在 ep19，訓練更多 epoch 是否還會進步。

## 8. 審查重點

| 範圍 | 檔案 | 要看的 |
|---|---|---|
| 模型 | `src/models/model_d.py`、`tests/test_model_d.py` | 反相與 pad / resize；label 的 `-100` 與 decoder start token；`generate` 的輸出格式 |
| 訓練 | `src/train/train_d.py` | 與共用框架的慣例一致（排程、AMP、挑 best、checkpoint 格式、續訓） |
| 評分與時間 | `src/train/score_d.py` | test 不剔除（986）；時間只計 `generate()`、warm-up 10；`--int8` 只限 CPU |
| 設定 | `configs/model_d.yaml`、`configs/model_d_resize.yaml` | 兩者只差 `image_mode`；與 checkpoint 內的 `config` 一致 |
| 結論 | 本檔第 4、5 節 | 數字與第 2 節的評估方式是否支持第 1 節的結論；有沒有拿 test 調參 |

載入模型時 transformers 會提示 `encoder.pooler.dense` 的權重 MISSING：`VisionEncoderDecoderModel` 不使用 pooler，不影響結果。

逐筆預測（重現第 5 節）：`runs/d_eval/*.tsv`（不進 git）由
`python -m src.train.score_d --checkpoint <pt> --split test --device cpu --beam {5,1} --batch-size 1 --out <tsv>` 產生。
