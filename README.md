# HandWrite2LaTeX

手寫數學式辨識（Handwritten Math → LaTeX）：把手寫算式轉成 LaTeX。NCUE 深度學習期末專題。

在 CROHME 2014 上比較四種模型，附 Gradio Demo（手寫、照片、並排比較、attention 熱力圖）與書寫板 Demo。
完整規格見 [CLAUDE.md](CLAUDE.md)。

## 結果

CROHME 2014 test 986 筆、beam 5。推論時間在 i5-10210U（batch 1、4 threads）上量測，只計 `generate()`。

| 模型 | 訓練方式 | ExpRate | ≤1 | ≤2 | SER | 推論 |
|---|---|---:|---:|---:|---:|---:|
| A：DenseNet + GRU（無 attention） | 只用 CROHME | 11.46% | 23.02% | 30.12% | 63.46% | 230.7 ms |
| | 預訓練 + 微調 | 25.76% | 37.93% | 47.67% | 39.52% | 193.5 ms |
| B：DenseNet + GRU + attention | 只用 CROHME | 35.60% | 49.39% | 59.43% | 25.73% | 144.8 ms |
| | 預訓練 + 微調 | 59.13% | 72.72% | 81.14% | 9.85% | **142.9 ms** |
| C：DenseNet + Transformer | 只用 CROHME | 42.60% | 57.30% | 66.43% | 20.47% | 363.0 ms |
| | 預訓練 + 微調 | **64.81%** | **77.18%** | **85.70%** | **8.52%** | 341.3 ms |
| D：TrOCR-small 微調 | 只用 CROHME | 41.28% | 59.94% | 67.14% | 17.75% | 1,613 ms |

- ExpRate：整條算式完全正確的比例；≤1、≤2：最多錯 1、2 個 token 的比例；SER：符號錯誤率（越低越好）。
- 預訓練用 MathWriting，已剔除與開發集、test 標註相同的式子。
- 詳細分析：[A](docs/model-a-results.md)、[B](docs/model-b-results.md)、[C](docs/model-c-results.md)、[D](docs/model-d-results.md)。

## 分工

| 組員 | 項目 | 內容 |
|---|---|---|
| [billy0621](https://github.com/billy0621) | **模型 A** | GRU decoder（無 attention）的實作與測試；只用 CROHME、預訓練 + 微調兩組訓練 |
| | 結果分析 | test 與開發集評分、McNemar 檢定、錯誤分析 |
| | Code review | attention 熱力圖、推論時間量測 |
| | PR 合併 | 合併 14 個 PR（資料管線、共用框架、模型 D、Gradio Demo 等） |
| [Loui-14](https://github.com/Loui-14) | **模型 B** | GRU + coverage attention 的實作與測試；兩組訓練與結果分析；attention 熱力圖輸出工具 |
| | 評估流程修正 | 統一驗證集路徑、保留可評分樣本、指標的輸入檢查 |
| | Demo 與書寫板修正 | 取消過期的辨識、限制模型存取範圍、方程式解集與雙階乘 |
| | 模型 C、D 修正 | D 的續訓重現與計時方式、C 的資料重疊分析 |
| | Code review | 模型 B 解碼加速、attention 熱力圖、書寫板、並排比較 |
| [pegasus31197](https://github.com/pegasus31197) | **模型 C** | Transformer decoder 的實作與測試；兩組訓練、額外的預訓練實驗與結果分析 |
| | 專案架構 | 規格、LaTeX 正規化與 tokenizer、評估指標 |
| | 資料管線 | CROHME 標註清理與渲染、資料增強、vocab、MathWriting 預訓練資料 |
| | A–C 共用元件 | DenseNet encoder、訓練框架、beam search、評分與計時工具 |
| | Demo | 雙螢幕書寫板、attention 熱力圖、A–D 並排比較、介面設計 |
| | 量測與整合 | A–D 在 i5-10210U 的推論時間、模型 B 解碼加速、分支整合與公開版整理 |
| [joe20051119](https://github.com/joe20051119) | **模型 D** | TrOCR 微調與評分；pad／resize 兩種影像縮放比較、int8 量化、結果分析 |
| | Gradio Demo | 手寫與照片辨識、照片前處理、拖曳修正符號、SymPy 計算 |
| | Code review | attention 熱力圖、模型下載說明、並排比較 |

## 模型權重

最終版 `.pt` 放在 [Releases](https://github.com/pegasus31197/HandWriteToLaTeX/releases)。下載後放進 `demo_models/`，再啟動 Demo：

```bash
python -m src.demo.app
```

使用方式見 [src/demo/README.md](src/demo/README.md)。

## 安裝

Python 3.11。torch 從 PyTorch 的 cu128 index 安裝（`requirements.txt` 第一行已設定）：

```bash
python3.11 -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

只跑測試的話，裝 `pytest` 與 `ruff` 即可；normalize、metrics、vocab 與腳本都不需要 torch，`tests/test_base.py` 在沒有 torch 時會 skip。

## 開發

commit 前：

```bash
ruff format . && ruff check . && pytest
```

import 一律寫 `from src.data.normalize import normalize, tokenize`；腳本用 `python -m` 從 repo 根目錄執行。

## 腳本

下載原始 CROHME 2014 InkML（從 Zenodo 只抓需要的約 30 MB，放到 `data/raw/crohme2014/`）：

```bash
python -m scripts.fetch_crohme
```

盤點原始 CROHME InkML 的標註（可一次給多個目錄，各自輸出一份報告；有 `vocab.txt` 之後可加 `--vocab vocab.txt` 列出 vocab 以外的 token）：

```bash
python -m scripts.inventory_labels path/to/crohme/train path/to/crohme/test
```

把原始 CROHME 2014 InkML 轉成 `data/processed/`（PNG、tsv、筆跡檔；會套用 `scripts/crohme2014/fixes.tsv` 修正標註；約 1–2 分鐘）：

```bash
python -m scripts.prepare_crohme --train data/raw/crohme2014/train --test data/raw/crohme2014/test
```

下載並產生開發集 `data/crohme_dev/`（CROHME 2016 + 2019 test，共 2,346 筆；只用來比較設定，不進訓練；下載約 30 秒、轉換約 20 秒）：

```bash
python -m scripts.fetch_crohme_dev
```

```bash
python -m scripts.prepare_crohme_dev
```

從 `data/processed/train.tsv` 產生 `vocab.txt`（已凍結，repo 內已有；已存在時要加 `--force`）：

```bash
python -m scripts.build_vocab --input data/processed/train.tsv --output vocab.txt
```

## 訓練（A–C 共用框架）

開訓前先在要訓練的機器上跑一次檢查（環境、資料筆數、各 batch size 的顯存與速度、推估總時數），依摘要決定 batch size 與 epoch 數：

```bash
python -m src.train.preflight --config configs/model_c.yaml
```

```bash
python -m src.train.train --config configs/model_c.yaml --out runs/c_crohme
```

- 中斷後（例如 Colab 斷線）重跑同一行加 `--resume`，從 `runs/c_crohme/last.pt` 接著訓練，結果與一次跑完相同。
- `--stop-after N`：這次只跑 N 個 epoch 就存檔結束，之後用 `--resume` 接著跑。
- 試跑：`--subset 64 --epochs 2`（只用前 64 筆）。
- 輸出：`last.pt`（續訓用）、`{model}_{data}_ep{N}_exp{val}.pt`（val ExpRate 最佳，只留一份）、`metrics.jsonl`、`tb/`（`tensorboard --logdir runs`）。
- 在 Colab 上把 `--out` 指到 Google Drive（例如 `/content/drive/MyDrive/hw2latex/runs/c_crohme`）。
- 接上新模型：在 `src/train/registry.py` 的 `MODEL_BUILDERS` 加一行，設定檔寫 `model.name`。
- 每個 epoch 的 val 另外印出 `unseen`：只算標註沒出現在 train 的 val 樣本，比整體 val 更接近 test。

訓練完用 test 評分（greedy；依長度分組，並輸出每筆預測的 tsv）：

```bash
python -m src.train.score_checkpoint --checkpoint runs/c_crohme/c_crohme_ep171_exp76.47.pt
```

比較不同設定時用開發集（不要用 test 調參）：

```bash
python -m src.train.score_checkpoint --checkpoint runs/c_crohme/last.pt --data data/crohme_dev --split val
```

正則化選項（設定檔的 `train` 區段，預設全部關閉）：

- `label_smoothing: 0.1`
- `weight_decay: 0.05` 搭配 `decay_norm_bias_embedding: false`：LayerNorm / BatchNorm、bias、embedding 不做 weight decay。
- `ema_decay: 0.999`：val 與 best 檔改用權重的指數移動平均；`last.pt` 另存 `ema`，`score_checkpoint` 與 `init_from` 遇到時會改用它。

### MathWriting 預訓練（模型 C 的實驗）

下載 MathWriting 官方資料集（2.9 GB，中斷可續傳；不用解壓）：

```bash
python -m scripts.fetch_mathwriting
```

轉成與 CROHME 相同格式的 `data/mathwriting/`（照 CLAUDE.md 的兩步過濾，保留 102,349 筆；4 核心約 4 分鐘）：

```bash
python -m scripts.prepare_mathwriting
```

預訓練（約 10 萬筆 × 20 epoch），再用 CROHME 微調（從 `runs/c_mwpt/last.pt` 開始）：

```bash
python -m src.train.train --config configs/model_c_mwpt.yaml --out runs/c_mwpt
```

```bash
python -m src.train.train --config configs/model_c_mwft.yaml --out runs/c_mwft
```

同樣的微調加上正則化組合（與上一行比較）：

```bash
python -m src.train.train --config configs/model_c_mwft_reg.yaml --out runs/c_mwft_reg
```

Windows 上每個 DataLoader worker 會各複製一份約 500 MB 的筆跡資料（4 個 worker 共約 2.5 GB 記憶體）。

Windows 上長時間訓練：

- 插電，並把「設定 → 系統 → 電源 → 睡眠」設成「永不」，電腦睡著訓練就會中斷（中斷了就加 `--resume` 接著跑）。
- 同時把輸出存成檔案：`python -m src.train.train --config configs/model_c.yaml --out runs/c_crohme 2>&1 | Tee-Object -FilePath runs/c_crohme.log`
- 另開一個終端機看曲線：`tensorboard --logdir runs`，瀏覽器開 http://localhost:6006

## Demo：Zenbook Duo 書寫板

> 這是 Demo 的附加功能。一般電腦（單螢幕、滑鼠或觸控筆）也能用：書寫板和結果頁開成兩個視窗或分頁，用滑鼠寫字即可；不需要 GPU。

在 C 面（ScreenPad Plus）手寫、按「揭曉」後在主螢幕顯示結果（KaTeX 渲染、LaTeX、SymPy 計算、模型看到的影像）。
兩頁在同一個瀏覽器內同步，建議用 Edge 或 Chrome；不需要網路（KaTeX 已放在 `src/demo/static/vendor/`）。

```bash
python -m src.demo.board --checkpoint path/to/model_c.pt
```

預設用 beam search（`--beam 5`，與主表相同）；要更快可以加 `--beam 1`（greedy）。

模型還沒訓練好時，可以用示範模式先測 UI（不跑模型，輪流回傳示範結果，結果頁會標示「結果是假的」）：

```bash
python -m src.demo.board --stub
```

1. 啟動後瀏覽器會開書寫板 `http://127.0.0.1:8000/board`：把視窗拖到 C 面，按「全螢幕」。
2. 在書寫板按「主螢幕」開結果頁（第一次會詢問「視窗管理」權限，允許後會直接開在主螢幕），按「全螢幕」。
3. 寫完按「揭曉」（或 Enter）。偵測到觸控筆後會忽略手指（防手掌誤觸）；筆的橡皮擦端或側鍵可以擦掉整條筆畫。

## 資料來源與授權

本專案的程式碼採用 [MIT 授權](LICENSE)。**標註修正表與模型權重不在 MIT 範圍內**，僅供非商業用途（見下方說明）。
資料集不在 repo 內，由 `scripts/` 從官方來源下載。

| 項目 | 用途 | 來源 | 授權 |
|---|---|---|---|
| CROHME 2014 / 2016 / 2019 | 訓練、開發集、test | [ICDAR 2023 CROHME 套件](https://zenodo.org/records/8428035)（Xie 等人，2023，DOI 10.5281/zenodo.8428035） | CC BY-NC-SA 3.0 |
| MathWriting | A–C 的預訓練 | [google-research/mathwriting](https://github.com/google-research/google-research/tree/master/mathwriting)（Gervais 等人，2024，[arXiv:2404.10690](https://arxiv.org/abs/2404.10690)） | CC BY-NC-SA 4.0 |
| TrOCR-small-handwritten | 模型 D 的預訓練權重 | [microsoft/trocr-small-handwritten](https://huggingface.co/microsoft/trocr-small-handwritten) | 模型頁未標示，以 Microsoft 公布的為準 |
| KaTeX 0.19.1 | 書寫板顯示公式（`src/demo/static/vendor/katex/`） | [KaTeX](https://github.com/KaTeX/KaTeX) | MIT（見該資料夾的 `LICENSE`） |

- `scripts/crohme2014/` 的 id 清單與標註修正表整理自 CROHME，其中 73 筆標註經過修正，沿用 CC BY-NC-SA 3.0。
- 訓練好的模型權重（`.pt`）使用了上述資料，僅供非商業用途；轉載時請標示上述來源。
