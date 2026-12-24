# 模型 C（DenseNet-B + Transformer decoder）結果整理

最後更新：2026-12-24。負責：pegasus31197。
規格以 `CLAUDE.md` 為準；本檔只整理實驗、結果與決策，供審查。

## 1. 結論

- **最終版 C：`c_crohme-pt_ep35_exp81.90.pt`（乾淨版預訓練 + 微調，ep35）+ beam 5。**
  CROHME 2014 test：ExpRate **64.81%**、≤1 77.18%、≤2 85.70%、SER 8.52%；
  i5-10210U 平均推論 **341.3 ms**。`CLAUDE.md`「評估」的四個目標全部達成。
- 預訓練 + 微調對只用 CROHME 的 baseline：test +22.21 pp（42.60% → 64.81%，beam 5，McNemar p = 4.2e-41），
  開發集 +21.82 pp（最終版 beam 5 對 baseline greedy；baseline 在開發集沒跑 beam）；11 token 以上的式子進步最多（+24～30 pp）。
- beam 5 對 greedy：最終版 +1.02 pp（test）、+0.85 pp（開發集，p = 0.0012）；對 baseline 沒有幫助（test −0.10 pp）。
- 乾淨版預訓練剔除了與開發集、test 同標註的式子。相較舊版，開發集 ExpRate 低 0.94 pp（McNemar p = 0.19）。
  只有舊版見過標註的 42 筆中，兩版答對的筆數最多相差 1 筆。現有比較無法排除資料重疊造成的影響（第 5.2 節）。
- 正則化組合（label smoothing、weight decay、EMA）量不出效果（+0.55 pp，在誤差內）；
  擴充預訓練資料（mwpt2）總分持平，但長式子變好、短式子變差（第 5.5 節）。

## 2. 評估方式與注意事項

- 指標一律用凍結的 `src/eval/metrics.py`（normalize → tokenize → 比較）。
- **用來比較設定的是開發集**：CROHME 2016 test（1,147）+ 2019 test（1,199）= 2,346 筆，
  ExpRate 95% 信賴區間約 ±2 pp；標註出現在 CROHME train 的只有 21 筆（0.9%）。
  見 `CLAUDE.md`「資料」的開發集段落。兩個模型的差異一律用逐筆 McNemar 精確檢定（`scripts/seen_overlap.py`）。
- **CROHME val（442 筆）只拿來挑 best epoch，不拿來比較設定**：約 45% 的標註在 train 出現過，
  baseline 的 val 76.47% 對上開發集 42.63%，高估 34 pp。表中另列 `unseen`（val 中標註沒出現在
  train 的 245 筆，±6 pp）。
- **test 的使用紀錄（如實揭露）**：
  1. 12/10 對 baseline 的 best 與 last.pt 跑過一次 test greedy（42.70% / 42.90%），用來確認 val 高估、決定改用開發集。
  2. 12/15 建立乾淨版預訓練資料時，用 test 的**標註**剔除相同的式子（`--exclude-tsv data/processed/test.tsv`；
     test 有 40 筆的式子出現在 MathWriting）。只刪資料、沒有拿 test 調參，但確實讀了 test 標註。
  3. 12/16 最終版定案後，對 baseline 與最終版各跑一次 test（greedy、beam 5）。之後不再看 test。
- 開發集與 test 的分數接近：baseline 42.63% vs 42.70%（greedy）、最終版 64.45% vs 64.81%（beam 5）。
- **12/15 前的 beam 數字作廢**：舊版 beam search 在更好的長序列走完前就停止，12/15 修正
  （`src/models/beam_search.py`，停止條件同 HF `early_stopping=False`）。本檔的 beam 數字全部是修正後重跑的。

## 3. 模型與訓練設定

| 項目 | 設定 |
|---|---|
| encoder | `src/models/encoder.py` 的 DenseNet-B（WAP），684 ch、1/16 解析度、2.98 M 參數，從頭訓練 |
| decoder | `src/models/model_c.py`：1×1 conv 684→256 + 2D sine 位置編碼 + LayerNorm；token embedding → LayerNorm + 1D sine；pre-LN `nn.TransformerDecoder` 3 層、d_model 256、8 heads、FFN 1024、dropout 0.3；全模型 6.38 M 參數 |
| 解碼 | greedy 或 `src/models/beam_search.py`（分數 = log-prob 總和 ÷ 長度；停止條件同 HF `early_stopping=False`） |
| 訓練框架 | `src/train/train.py`：AdamW、線性 warmup + cosine、fp16 autocast + GradScaler、grad clip 1.0、seed 42；每個 epoch 用 CROHME val greedy ExpRate 挑 best |
| 資料增強 | A–C 共用（rotation ±3°、scale 0.9–1.1、shear ±0.1、筆畫 2–4 px），線上即時渲染 |
| 硬體 | RTX 5070（12 GB），batch 16 |

主表用的兩組（`CLAUDE.md`「訓練」的公平比較預算）：

| 設定檔 | 內容 | 資料 | epoch | lr |
|---|---|---|---|---|
| `model_c.yaml` | 第 1 組：只用 CROHME | CROHME train 8,392 筆 | 200 | 3e-4 |
| `model_c_pt.yaml` | 第 2 組：預訓練 | `data/mathwriting_clean` 101,851 筆（23,712 種式子），warmup 2000 | 20 | 3e-4 |
| `model_c_ft.yaml` | 第 2 組：微調 | CROHME，`init_from` pt 的 `last.pt`；label smoothing 0.1、weight decay 0.05（norm/bias/embedding 不衰減）、EMA 0.999、warmup 500 | 100 | 1e-4 |

12/15 以前的實驗（預訓練資料未剔除開發集／test 的式子；只作對照）：

| 設定檔 | 內容 | 資料 | epoch | lr |
|---|---|---|---|---|
| `model_c_mwpt.yaml` | 預訓練 | MathWriting 人寫 train 102,349 筆（23,787 種式子） | 20 | 3e-4 |
| `model_c_mwft.yaml` | 微調（無正則化） | CROHME，`init_from` mwpt | 100 | 1e-4 |
| `model_c_mwft_reg.yaml` | 微調 + 正則化 | 同上，加上與 `model_c_ft.yaml` 相同的正則化 | 100 | 1e-4 |
| `model_c_mwpt2.yaml` | 擴充預訓練 | MathWriting 全部 split + 救回的標註，303,072 筆（213,910 種式子） | 10 | 3e-4 |
| `model_c_mwft2.yaml` | 微調 | 除 `init_from`、`data.name` 外與 mwft_reg 相同 | 100 | 1e-4 |

## 4. 結果

### 4.1 CROHME 2014 test（986 筆，主表）

| 組別 | checkpoint | 解碼 | ExpRate | ≤1 | ≤2 | SER |
|---|---|---|---|---|---|---|
| 只用 CROHME | `c_crohme_ep171_exp76.47.pt` | greedy | 42.70% | 58.01% | 66.94% | 20.62% |
| 只用 CROHME | 同上 | **beam 5** | **42.60%** | **57.30%** | **66.43%** | **20.47%** |
| 預訓練 + 微調 | `c_crohme-pt_ep35_exp81.90.pt` | greedy | 63.79% | 75.96% | 84.79% | 9.07% |
| 預訓練 + 微調（**最終版**） | 同上 | **beam 5** | **64.81%** | **77.18%** | **85.70%** | **8.52%** |
| 目標 | | | ≥35% | | ≥55% | <15% |

依標註長度（ExpRate）：

| 組別 | 解碼 | 1–10（401） | 11–20（287） | 21–30（191） | ≥31（107） |
|---|---|---|---|---|---|
| 只用 CROHME | greedy | 62.59% | 36.93% | 28.80% | 8.41% |
| 只用 CROHME | beam 5 | 62.34% | 36.93% | 28.80% | 8.41% |
| 預訓練 + 微調 | greedy | 75.56% | 64.81% | 54.45% | 33.64% |
| 預訓練 + 微調 | beam 5 | 76.31% | 66.90% | 55.50% | 32.71% |

- 分母固定 986；204 token 的 `505_em_51` 照算（必然算錯）。
- 標註沒出現在 CROHME train 的 958 筆：最終版 63.99%、baseline 41.54%（beam 5）。

### 4.2 開發集（2,346 筆）

| 模型 | 解碼 | ExpRate | ≤1 | ≤2 | SER |
|---|---|---|---|---|---|
| baseline ep171 | greedy | 42.63% | 58.48% | 66.28% | 19.12% |
| **ft ep35（最終版）** | greedy | 63.60% | 78.26% | 85.25% | 7.86% |
| **ft ep35（最終版）** | **beam 5** | **64.45%** | **78.64%** | **85.81%** | **7.68%** |
| mwft ep59 | greedy | 63.77% | 76.68% | 84.10% | 8.46% |
| mwft_reg ep38 | greedy | 64.32% | 77.83% | 84.74% | 7.92% |
| mwft_reg ep38 | beam 5 | 65.39% | 78.52% | 85.17% | 7.55% |
| mwft_reg ep100（last.pt，EMA） | greedy | 59.68% | — | — | 10.80% |
| mwft2 ep49 | greedy | 64.54% | 77.79% | 84.53% | 8.65% |
| mwft2 ep49 | beam 5 | 65.09% | 78.30% | 84.83% | 7.37% |

依標註長度（ExpRate）：

| 模型 | 解碼 | 1–10（862） | 11–20（734） | 21–30（432） | ≥31（318） |
|---|---|---|---|---|---|
| baseline | greedy | 63.0% | 43.6% | 26.6% | 6.9% |
| ft ep35 | greedy | 77.15% | 67.85% | 55.09% | 28.62% |
| ft ep35 | beam 5 | 77.84% | 68.94% | 55.79% | 29.56% |
| mwft ep59 | greedy | 79.7% | 65.1% | 53.9% | 30.8% |
| mwft_reg ep38 | greedy | 78.5% | 68.8% | 54.9% | 28.3% |
| mwft_reg ep38 | beam 5 | 78.54% | 69.75% | 57.64% | 30.19% |
| mwft2 ep49 | greedy | 70.1% | 69.3% | 61.1% | 43.1% |
| mwft2 ep49 | beam 5 | 69.37% | 70.03% | 62.73% | 45.28% |

（一位小數的是 12/15 前整理的數字；mwft2 greedy 11–20 原寫 69.4%，以筆數重算為 69.3%。）

### 4.3 CROHME val（挑 best 用，僅供參考）

| 模型 | best epoch | val ExpRate | val unseen（245） | 最後一個 epoch |
|---|---|---|---|---|
| baseline | 171 | 76.47% | — | ep200 約同分 |
| **ft（最終版）** | **35** | **81.90%** | **71.43%** | ep100 78.73%（unseen 66.12%） |
| mwft | 59 | 83.48% | — | — |
| mwft_reg | 38 | 82.13% | 74.29% | ep100 77.38%（unseen 65.31%） |
| mwft2 | 49 | 80.09% | 71.84% | ep100 60.63%（unseen 49.39%） |

mwpt2 只剔除開發集與 test 的式子，沒有剔除 CROHME val：val 有 89 筆（20.14%）的標註出現在
mwpt2，mwft2 的 val 分數可能偏高，不能和其他模型的 val 直接比；開發集的比較不受影響。

### 4.4 推論時間

**規格量測（12/24）**：i5-10210U、batch 1、beam 5、4 threads、warm-up 10、只計 `generate()`、test 986 筆。兩組都達標（以平均計）。

| 組別 | 平均 | 中位數 | P90 | 最慢 | <500 ms |
|---|---:|---:|---:|---:|---|
| 只用 CROHME（ep171） | 363.0 ms | 294.6 ms | 736.7 ms | 1,577.8 ms | ✅ |
| **預訓練 + 微調（ep35，最終版）** | **341.3 ms** | 270.9 ms | 663.0 ms | 1,570.0 ms | ✅ |

- 評分時的速度（RTX 5070、batch 32，非規格）：最終版 beam 5 為 64.8 ms/筆（test）。
- 量測指令：`python -m src.train.time_inference --checkpoint runs/c_ft/c_crohme-pt_ep35_exp81.90.pt --data data/processed`
  （筆電、插電、torch 2.11.0）。時間隨式子長度增加，長式子會超過 500 ms；規格看平均。
- 最終版在同一台筆電量過兩次：12/16 平均 352.2 ms（中位數 280.8、P90 702.8、最慢 1,773.9 ms）、12/24 平均 341.3 ms，相差 3%。
  主表用 12/24 的數字，因為 A、B、D 也是同一天量的。

## 5. 分析

### 5.1 預訓練 + 微調（test +22.2 pp）

- baseline 的問題是過擬合：train 97%、開發集 43%；CROHME train 8,392 筆只有 4,588 種式子。
- test 逐筆比較（beam 5）：只有 baseline 對 38 筆、只有最終版對 257 筆，McNemar p = 4.2e-41。

  | 長度 | baseline → 最終版 | 只有 baseline 對 | 只有最終版對 | p |
  |---|---|---|---|---|
  | 1–10 | 62.34% → 76.31%（+13.97） | 21 | 77 | 1.1e-8 |
  | 11–20 | 36.93% → 66.90%（+29.97） | 9 | 95 | 3.0e-19 |
  | 21–30 | 28.80% → 55.50%（+26.70） | 8 | 59 | 1.0e-10 |
  | ≥31 | 8.41% → 32.71%（+24.30） | 0 | 26 | 3.0e-8 |

- 開發集上，單純預訓練的效果（mwft vs baseline，都沒有正則化、greedy）是 +21.1 pp；
  最終版（含正則化）greedy +21.0 pp。

### 5.2 乾淨版 vs 舊版預訓練（資料洩漏的影響）

- 舊版預訓練資料（mwpt）有開發集 47 筆（2.0%）、test 40 筆（4.1%）的式子；乾淨版剔除後重跑。
- 開發集逐筆比較（beam 5，A = mwft_reg ep38、B = ft ep35；「看過」= 標註出現在舊版 MathWriting 或 CROHME train）：

  | 組別 | 筆數 | A → B | 只有 A 對 | 只有 B 對 | p |
  |---|---|---|---|---|---|
  | 全部 | 2,346 | 65.39% → 64.45%（−0.94） | 139 | 117 | 0.19 |
  | 舊版見過（含兩版都見過） | 63 | 92.06% → 92.06%（±0） | 1 | 1 | 1 |
  | 兩版都沒見過 | 2,283 | 64.65% → 63.69%（−0.96） | 138 | 116 | 0.19 |

**分開看預訓練和微調的重疊。** 上表按開發集樣本計數，同一個標註可以對應多張影像。
兩版都用 CROHME train 微調，因此 63 筆中有 21 筆兩版都見過。舊版 MathWriting 包含的 47 筆中，
有 5 筆也出現在 CROHME train（47 + 21 − 63）。只有舊版見過的共 **42 筆**（47 − 5）。

在 63 筆中，A、B 各答對 58 筆，只有 A 答對和只有 B 答對的各 1 筆。因此在 42 筆子集內，
兩版答對數最多相差 1 筆（約 2.38 pp）。彙總表無法還原這兩筆分屬哪一組，也無法給出子集各自的 ExpRate。
要取得精確值，可用原本的開發集逐筆預測重算，無須動用 test。在 repo 根目錄執行以下程式，
將兩個檔名換成 A、B 的開發集 beam 5 預測檔。查看輸出中「標註看過」的「全部」列。

```python
from scripts.analyze_errors import read_predictions
from scripts.seen_overlap import format_report, load_seen, seen_report

a = read_predictions("mwft_reg_ep38_dev_beam5.tsv")
b = read_predictions("ft_ep35_dev_beam5.tsv")
old_only = load_seen(["data/mathwriting/train.tsv"]) - load_seen(["data/processed/train.tsv"])
assert sum(s.ref in old_only for s in a) == 42
print(format_report(seen_report(a, b, old_only)))
```

整體少答對的 22 筆來自兩版都沒見過的組別（138 − 116）。全開發集的差異未達統計顯著
（p = 0.19，四個長度組的 p 都 > 0.38）。這次比較無法區分訓練隨機性和更換預訓練資料的影響。

### 5.3 beam 5

- 最終版開發集：greedy 63.60% → beam 5 64.45%（+0.85 pp），只有 greedy 對 8 筆、只有 beam 對 28 筆，p = 0.0012；
  主要在 11–20 token（+1.09 pp，p = 0.021）。mwft_reg 是 +1.07 pp（p = 0.00025）。
- baseline 在 test 上 beam 5 反而 −0.10 pp（1 筆）。原因未確認（觀察：過擬合的模型對自己的輸出很有把握，
  beam 內的候選差異小）。

### 5.4 正則化與微調長度

- mwft_reg（64.32%）vs mwft（63.77%）：+0.55 pp，在 ±2 pp 內，量不出效果。
- 微調後期會退步：mwft_reg ep100 開發集 59.68%，比 ep38 低 4.6 pp；最終版 val 也從 ep35 81.90% 降到
  ep100 78.73%。以 val 挑 best 有擋住這個問題。

### 5.5 mwpt2：總分持平，錯誤分布改變

- 開發集逐筆比較（beam 5，mwft_reg vs mwft2）：只有 mwft_reg 對 226、只有 mwft2 對 219；McNemar p = 0.78。
- 長式子：≥31 token 30.19% → 45.28%（+15.09 pp，p = 9e-8）、21–30 +5.09 pp（p = 0.010）。
- 短式子：≤10 token 78.54% → 69.37%（−9.16 pp，p = 3.8e-9）；只看沒看過的式子也是 −9.39 pp（p = 1.1e-8），
  不是資料重疊造成。常見錯誤是答案後面重複一段：`y>x` → `y>x>x`。
- 原因未確認。檢查過：synthetic 每個 token 的寬度中位數 31.5 px（CROHME 27.3、MathWriting 人寫 13.6），
  ≤10 token 的比例 37%（CROHME 43%），都看不出明顯原因。另外 `--recover-label` 救回的標註裡有 6,327 筆
  含有第 2 步要剔除的寫法（`...` 2,860、`\cdot\cdot\cdot` 259、不帶反斜線的函數名 3,246），可能有關，未驗證。
- mwpt2 不屬於主表的兩組，test 不跑。

### 5.6 最終版的錯誤（ft ep35、beam 5、開發集）

- 錯 834 筆：edit distance 1 占 39.9%、2 占 20.1%、3–5 占 21.3%、≥6 占 18.6%。
- 「只有符號錯（結構對）」44.8%、「結構錯」55.2%；結尾多寫 8 筆、太早結束 7 筆（長度控制沒有問題）。
- 最常見的替換是大小寫：`C → c` 45、`X → x` 27、`P → p` 22、`S → s` 20、`V → v` 11；
  另有 `\ldots → \cdots` 29、`o → 0` 11、`9 → g` 11。手寫的大小寫常只差在尺寸。
- 最常漏掉的是括號與上下標：`}` 229、`{` 175、`_` 107、`^` 65。
- 依結構：下標 50.66%、上標 54.33% 最低；沒有分數、根號、上下標等結構的式子 69.68%。
- 錯誤率最高的 token：`P`（24/31）、`S`（33/47）、`C`（49/74）、`o`（19/29）、`\ldots`（39/68）。

## 6. 決策紀錄

| 日期 | 決策 | 依據 |
|---|---|---|
| 12/9 | batch 16 | 5070 上 batch ≥32 會用到 Windows 共用記憶體，每步 1.4–8.8 s |
| 12/10 | 用開發集比較設定 | val 高估 34 pp；開發集 ±2 pp、與 test 分數接近 |
| 12/10 | 使用 MathWriting 預訓練（不用 synthetic） | baseline 式子種類太少 |
| 12/13 | A–C 只用 CROHME 的訓練預算一律 200 epoch（組內決定，見 `CLAUDE.md`「訓練」） | 相同 epoch 數；baseline best ep171、ep200 同分 |
| 12/14 | mwpt2 不擴充 vocab（∂、∇ 之後再議） | 開發集與 test 沒有 ∂、∇，不影響分數；擴 vocab 要組內同意 |
| 12/15 | beam search 停止條件改成 HF `early_stopping=False`，beam 數字全部重跑 | 舊版會在更好的長序列走完前停止 |
| 12/15 | A–C 第 2 組統一用乾淨版 MathWriting + 同一套微調（組內決定） | 舊版預訓練資料含開發集／test 的式子 |
| 12/16 | **最終版 C = ft ep35（乾淨版）+ beam 5** | 與舊版 mwft_reg 開發集無顯著差異（p = 0.19），且已從預訓練資料排除開發集及 test 的標註 |

## 7. 待辦

1. ~~Demo 改用最終版 checkpoint~~（已用最終版 ep35、beam 5 實測手寫輸入，辨識正確）。
2. （選擇性）mwft2 短式子退步的原因：`--recover-label` 帶回衝突寫法的影響。改規則會動到 `CLAUDE.md`「資料」【凍結】，需先組內確認。

## 8. 審查重點

| 範圍 | 檔案 | 要看的 |
|---|---|---|
| beam search | `src/models/beam_search.py`、`tests/test_beam_search.py` | 停止條件與 HF 參考實作一致（隨機模型比對）；`beam_size=1` 與 greedy 一致；`max_len` 含 `<eos>` |
| 評分 | `src/train/score_checkpoint.py` | 有 EMA 時用 EMA 權重；unseen 的參考 train.tsv；test 不剔除（986） |
| 推論時間 | `src/train/time_inference.py` | 是否照 `CLAUDE.md`「評估」的規格；只計 `generate()` |
| 逐筆比較 | `scripts/seen_overlap.py`、`scripts/analyze_errors.py` | 對齊的操作數 = 凍結的 edit distance；McNemar 精確檢定；看過／沒看過的分組 |
| 預訓練資料 | `scripts/prepare_mathwriting.py`、`CLAUDE.md`「資料」 | `--exclude-tsv` 是否擋住開發集與 test 的式子；預設行為不變 |
| 結論 | 本檔第 4、5 節 | 數字與第 2 節的評估方式是否支持第 1 節的結論；有沒有拿 test 調參 |

測試：`ruff format . && ruff check . && pytest`（406 passed）。
