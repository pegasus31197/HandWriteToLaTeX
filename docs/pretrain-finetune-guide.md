# MathWriting 預訓練 + CROHME 微調 + beam search（A–C 共用做法）

12/15 決定：A、B、C 都用同一套做法，主表的比較才公平。規格以 `CLAUDE.md` 為準，本檔是操作步驟。
做法與數字來自模型 C 的實驗（`docs/model-c-results.md`）。

## 1. 為什麼要做

只用 CROHME 訓練時，模型 C 在開發集只有 42.63%（train 97%）：CROHME train 8,392 筆只有 4,588 種式子，
模型會把式子背起來。先用 MathWriting 約 10 萬筆手寫練基本功，再用 CROHME 微調：

| 模型 C（開發集 2,346 筆） | ExpRate | SER |
|---|---|---|
| 只用 CROHME，200 epoch，greedy | 42.63% | 19.12% |
| 乾淨版預訓練 20 epoch + 微調，greedy | 63.60% | 7.86% |
| 同上，beam 5 | **64.45%** | **7.68%** |

主表 A–C 各列兩組（12/15 決定）：

1. **只用 CROHME，200 epoch**：你已經訓練好的結果，不用重跑。
2. **MathWriting 預訓練 20 epoch + CROHME 微調 100 epoch**：本檔的做法。

兩組都用 beam 5 評分，另附 greedy。

## 2. 做法（三個模型完全相同）

| 階段 | 資料 | epoch | 設定 |
|---|---|---|---|
| 預訓練 | `data/mathwriting_clean`（MathWriting 人寫 train，剔除與開發集、test 相同的式子） | 20 | 你原本的 `lr`；`warmup_steps: 2000`；其餘同你原本的設定；`data.val_root: data/processed`（用 CROHME val 挑 best） |
| 微調 | `data/processed`（CROHME） | 100 | `lr` = 預訓練的 1/3；`warmup_steps: 500`；`label_smoothing: 0.1`；`weight_decay: 0.05`；`decay_norm_bias_embedding: false`；`ema_decay: 0.999`；`init_from` 指向預訓練的 `last.pt` |

- `model` 區段在兩個設定檔裡都必須和你的 `configs/model_{a,b}.yaml` 完全相同，權重才接得上。
- batch size 16，與 C 相同。
- 挑 best 照舊用 CROHME val；微調後期會退步（C 在 ep38 最好、ep100 掉了 4.6 pp），框架只留 best，不用另外處理。
- 模型 C 的範例：`configs/model_c_pt.yaml`、`configs/model_c_ft.yaml`。

### 設定檔範本（以 A 為例；B 把 `a` 換成 `b`）

```yaml
# configs/model_a_pt.yaml：MathWriting 預訓練
model:            # ← 整段複製自 configs/model_a.yaml，不要改
  name: a
  ...

train:
  epochs: 20
  batch_size: 16
  lr: 3.0e-4             # ← 你原本的 lr
  weight_decay: 1.0e-4
  warmup_steps: 2000
  min_lr_ratio: 0.01

data:
  root: data/mathwriting_clean
  name: mathwriting-clean
  val_root: data/processed
```

```yaml
# configs/model_a_ft.yaml：CROHME 微調
model:            # ← 與 model_a_pt.yaml 完全相同
  name: a
  ...

train:
  epochs: 100
  batch_size: 16
  lr: 1.0e-4             # ← 預訓練 lr 的 1/3
  warmup_steps: 500
  min_lr_ratio: 0.01
  init_from: /content/drive/MyDrive/hw2latex/runs/a_pt/last.pt   # ← 預訓練的輸出資料夾
  label_smoothing: 0.1
  weight_decay: 0.05
  decay_norm_bias_embedding: false
  ema_decay: 0.999

data:
  root: data/processed
  name: crohme-pt        # best 檔名：a_crohme-pt_ep{N}_exp{val}.pt
```

## 3. 接上共用 beam search

`src/models/beam_search.py` 已經寫好（A–C 共用，模型 C 已接上）。模型只要有兩個單步方法
`encode`、`next_token_logprobs`，`generate` 改成這樣就好：

```python
from src.models.beam_search import beam_search


def generate(self, img, img_mask, beam_size=5, max_len=200):
    if beam_size > 1:
        return beam_search(self, img, img_mask, beam_size=beam_size, max_len=max_len)
    if beam_size != 1:
        raise ValueError(f"beam_size 須 ≥ 1，收到 {beam_size}")
    ...  # 原本的 greedy
```

- 做法：每張圖各自保留 5 個候選；分數 = log-prob 總和 ÷ 長度（含 `<eos>`）；停止條件同 HuggingFace 的
  `early_stopping=False`。細節見檔案開頭的 docstring。12/15 修正過停止條件（舊版會太早停），
  本 repo 已是修正後的版本。
- 測試：刪掉 `test_beam_search_not_yet_available`，改成「`beam_size=1` 與 greedy 相同」和「`beam_size=5`
  能通過 overfit 測試」，寫法參考 `tests/test_beam_search.py` 的 `test_model_c_*` 與 `tests/test_model_c.py`。
- 評分加 `--beam 5`（見第 5 節）。GPU 上 2,346 筆約 2–3 分鐘。

## 4. 在 Colab 上跑

先 clone repo、裝套件、準備 CROHME（見 `README.md`），再加這幾步。**MathWriting 資料只要做一次**，
做好放到 Drive，之後每次開 Colab 從 Drive 複製（約 1 分鐘），不用重新下載。

**第一次：準備資料（約 15 分鐘）**

```python
!python -m scripts.fetch_crohme_dev && python -m scripts.prepare_crohme_dev
!python -m scripts.fetch_mathwriting
!python -m scripts.prepare_mathwriting --out data/mathwriting_clean --no-png --exclude-tsv data/crohme_dev/val.tsv data/processed/test.tsv
!mkdir -p /content/drive/MyDrive/hw2latex/data && cp -r data/mathwriting_clean data/crohme_dev /content/drive/MyDrive/hw2latex/data/
```

- `fetch_mathwriting` 下載 2.9 GB（Colab 約 1–2 分鐘），中斷可以重跑續傳。
- `prepare_mathwriting` 約 4–10 分鐘，最後一行要是「保留：101,851 筆，23,712 種式子」，不同表示資料有問題。

**之後每次開 Colab**

```python
!mkdir -p data && cp -r /content/drive/MyDrive/hw2latex/data/mathwriting_clean /content/drive/MyDrive/hw2latex/data/crohme_dev data/
```

**預訓練（T4 約 10–11 h，分段跑）**

```python
!python -m src.train.train --config configs/model_a_pt.yaml --out /content/drive/MyDrive/hw2latex/runs/a_pt --stop-after 5
```

- 每次跑 5 個 epoch（約 2.7 h）後存檔結束；下次同一行加 `--resume` 接著跑，總共 4 次。
  分段跑和一次跑完的結果相同。
- 開訓後約 1 分鐘才會印出第一個 step（要先讀 MathWriting 的筆跡檔）。
- Colab 只有 2 個 CPU 核心：`train` 區段加 `num_workers: 2`。

**微調（T4 約 4.4 h）**

```python
!python -m src.train.train --config configs/model_a_ft.yaml --out /content/drive/MyDrive/hw2latex/runs/a_ft --stop-after 25
```

同樣分段，加 `--resume` 接著跑。

時間是用 T4 跑模型 C 的實測估的（每步約 0.3 s）；A、B 的 decoder 不同，請以 preflight
（`python -m src.train.preflight --config configs/model_a_pt.yaml`）的數字為準。

## 5. 評分

```python
# 開發集：比較設定用（可以隨時跑）
!python -m src.train.score_checkpoint --checkpoint <best.pt> --data data/crohme_dev --split val --beam 5
# 錯誤分析
!python -m scripts.analyze_errors <上一步輸出的 tsv>
```

**CROHME 2014 test 只在最後跑一次**（`--split test`，greedy 與 `--beam 5` 各一次），不要拿 test 調參數。

## 6. 參考數字

- `data/mathwriting_clean`：101,851 筆、23,712 種式子（MathWriting 人寫 train 通過 vocab 與寫法過濾 102,349 筆，再剔除與開發集／test 相同的 498 筆）。
- 模型 C：預訓練 + 微調在 RTX 5070 約 4.5 h；開發集 beam 5 為 64.45%、CROHME 2014 test 為 64.81%（乾淨版，12/16；細節見 `docs/model-c-results.md`）。
