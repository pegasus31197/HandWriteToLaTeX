# CLAUDE.md — 手寫數學式辨識（Handwritten Math → LaTeX）

NCUE 深度學習期末專題，4 人。
里程碑：12/10 資料管線凍結、12/24 模型訓練完成、12/31 報告 + Demo。
模型負責人：A billy0621、B Loui-14、C pegasus31197、D joe20051119。

> 本檔是規格的唯一來源（single source of truth）。這是公開版，內部協作規則已移除。

## 開發規則
- 標記為【凍結】的規格與檔案，修改前必須先列出影響範圍並停下來等確認，不可自行更動。
- 標記為【TBD】的項目，不要自行假設，先提醒待決定。
- commit 前執行：`ruff format . && ruff check .` 與 `pytest`。
- 專案不打包成 package：一律 `from src.data.normalize import ...`；腳本用 `python -m scripts.xxx` 執行；pytest 已設定 `pythonpath = ["."]`。
- `src/data/normalize.py`、`src/data/labels.py`、`src/data/vocab.py`、`src/eval/metrics.py`、`scripts/` 與它們的 test 必須是純 Python，不可 import torch（`tests/test_pure_python.py` 會檢查）。

### 凍結檔案（未經確認不可修改）
- `src/data/normalize.py`、`tests/test_normalize.py`
- `src/eval/metrics.py`
- `vocab.txt`（12/7 凍結）、`scripts/crohme2014/`（id 清單與修正表；改了 vocab 可能跟著變）
- `src/models/base.py` 的 `Recognizer` 介面

## 資料【凍結】
- 主資料集：CROHME 2014。train 8,834 筆 → 95% train / 5% val（seed=42）；test = CROHME 2014 test（986 筆）。
  - 來源：TC-11 已無法連線，改從 [Zenodo 的 ICDAR 2023 CROHME 套件](https://zenodo.org/records/8428035)（CC BY-NC-SA 3.0）的 `INKML/train/CROHME2019/` 取出。`python -m scripts.fetch_crohme` 只下載需要的約 30 MB，放到 `data/raw/crohme2014/{train,test}/`。
  - 取哪些檔由 `scripts/crohme2014/{train,test}_ids.txt` 決定：test 為套件內 `listTestInkml.txt` 的 986 筆；train 8,834 筆（官方 8,836，套件缺 `MfrDB0104` 等 2 筆）。
  - 切法：train 依 id 排序後用 `random.Random(42)` 打亂，前 `round(N × 0.05)` 筆為 val（val 442、train 8,392）。
- 輔助資料：MathWriting 官方 InkML（CC BY-NC-SA 4.0），只用於預訓練（A–C 的第二組結果，見「訓練」）；使用 normalizedLabel。依序過濾：
  1. 只保留 `tokenize(normalize(normalizedLabel))`（之後同樣移除冗餘括號）的 token 全部在 vocab.txt 內的樣本。
  2. 剔除與 CROHME 寫法衝突的樣本（normalizedLabel 把 `\sin` 寫成 `sin`、把省略號展開），符合任一條就剔除：
     - 原始 `label` 經 normalize 後含有任一函數指令（`FUNCTION_NAMES` 的 32 個，例如 `\sin`）
     - normalizedLabel 含有前後不接字母的函數名純字母（例如 `sin x`）
     - normalizedLabel 含有 `...` 或 `\cdot\cdot\cdot`
  - 參考數字（以 WAP 版 CROHME 標註估計的 vocab；與凍結的 vocab.txt token 集合相同）：train 通過第 1 步 112,203 筆，第 2 步剔除 9,854 筆，剩 102,349 筆。
  - 乾淨版（12/15 加入，A–C 共用的預訓練資料）：上述兩步之後，再剔除標註與開發集（`data/crohme_dev/val.tsv`）或 CROHME 2014 test 任一筆相同的樣本，輸出 `data/mathwriting_clean/`。
    - 產生方式：`python -m scripts.prepare_mathwriting --out data/mathwriting_clean --no-png --exclude-tsv data/crohme_dev/val.tsv data/processed/test.tsv`。
    - 參考數字：剔除 498 筆（75 種式子），剩 101,851 筆、23,712 種式子。
    - 原因：未剔除的版本（`data/mathwriting/`）有開發集 47 筆（2.0%）、test 40 筆（4.1%）的式子出現在預訓練資料，會高估分數。
  - 不使用 HF `deepcopy/MathWriting-human`：它的 `latex` 欄就是 normalizedLabel，影像是已加過擾動的 JPEG。
  - mwpt2（12/14 加入，只用於模型 C 的預訓練實驗；vocab 不變）：上述規則另外改三處，輸出 `data/mathwriting2/`。
    - 使用 train、valid、test、synthetic 四個 split（synthetic 是官方用人寫符號拼成的合成筆跡）。
    - 第 2 步剔除的樣本改用原始 `label`（保有 `\sin`、`\ldots`），strict normalize + 移除冗餘括號後 token 全部在 vocab.txt 內、且不超過 199 個就保留。
    - 標註與開發集（`data/crohme_dev/val.tsv`）或 CROHME 2014 test 任一筆相同的樣本剔除。
    - 參考數字：649,196 筆 InkML，通過第 1 步 314,446 筆；第 2 步衝突 39,632 筆，救回 29,132 筆；與開發集／test 相同剔除 874 筆；剩 303,072 筆（train 109,690、valid 6,145、test 3,646、synthetic 183,591），213,910 種式子。
- 開發集（12/10 加入）：CROHME 2016 test（1,147 筆）+ CROHME 2019 test（1,199 筆），取自同一個 Zenodo 套件的 `INKML/val/CROHME2016_test/`、`INKML/test/CROHME2019_test/`。只用來比較設定（超參數、訓練方式），不進訓練；主表的 test 仍是 CROHME 2014 test。
  - 原因：CROHME val 只有 442 筆、約 45% 的標註在 train 出現過；開發集是新的書寫者與式子（標註出現在 train 的只有 0.9%），合計 2,346 筆，ExpRate 的 95% 信賴區間約 ±2 pp（val 未見過的式子 245 筆約 ±6 pp）。
  - 處理規則與 CROHME 2014 test 相同（不套修正表、不剔除）；實測 0 筆不合法、0 OOV、最長 108 token。
  - 產生方式：`python -m scripts.fetch_crohme_dev` → `python -m scripts.prepare_crohme_dev`，輸出 `data/crohme_dev/`（與 `data/processed` 同格式，split 名稱為 `val`）。
  - 每個 epoch 用開發集挑 best（`data.val_root: data/crohme_dev`）【TBD】：要 A–C 一致，待組內決定；在此之前挑 best 仍用 CROHME val。
- 長度：train / val 樣本的 token 數 > 199（加上 `<eos>` 超過 `max_len`）時剔除；CROHME train 實測 0 筆（最長 96）。test 一律不剔除（見「評估」）。
- 渲染（唯一實作：`src/data/render.py`）：InkML → 灰階 PNG，黑底白字（0 = 背景），筆畫寬 3 px，等比例縮放至高 ≤128、寬 ≤1024，四周 padding 8 px。
  - 固定高度：筆跡內容縮放到高 100 px；太寬時改以內容寬 1008 px 為上限。未增強時影像高 116。
  - 以 4 倍超取樣後縮小做反鋸齒（邊緣是灰階）；筆畫圓頭圓角，只有一個點的筆畫畫成圓點。
  - Demo 的 `src/data/preprocess.py` 也要縮放到同樣的內容高度。
- 儲存：`data/processed/{split}/{id}.png` + `data/processed/{split}.tsv`（`id\tlatex`，無 header；`latex` 欄存 `normalize` 過的字串，依 id 排序）+ `data/processed/{split}_ink.jsonl.gz`（縮放到影像座標的筆跡，PNG 就是由它渲染）。`data/` 不進 git。
  - 產生方式：`python -m scripts.prepare_crohme --train data/raw/crohme2014/train --test data/raw/crohme2014/test`。id 為 InkML 檔名。
- 標註處理（依序）：去掉外層 `$` → 套用修正表 → `normalize` → 移除冗餘括號。後兩步的結果仍是 normalize 的固定點，評估流程不變。
  - 修正表 `scripts/crohme2014/fixes.tsv`（73 筆：train 47、test 26）：原始標註有錯、依筆跡判定的正確標註，多數與 WAP 版相同（內部殘留 `$`、`l o g` 應為 `\log`、`\lbrack`、`\parallel`、`ABOVE`/`BELOW` 等）。每行 `id\t原始標註\t修正後`；原始標註不符時不套用並警告。
  - 移除冗餘括號（`src/data/labels.py` 的 `strip_redundant_braces`）：normalize 已把所有參數包成 `{}`，其餘的 `{...}` 手寫看不出來，一律拿掉（`{-{lT}}` → `-lT`、`{v_{1}}^{2}` → `v_{1}^{2}`）；拿掉後不合法的保留（`{x^{2}}^{3}`）。影響 train 2,117 筆、test 44 筆。
  - 結果：與 WAP 版標註相比，train 只有 20 筆不同（WAP 弄丟數字的 0，如 `1.0` → `1`；以及 `3,1415`），test 只有修正表手寫的 5 筆不同（RIT_2014_191、216、217、225、51，WAP 也錯）。
  - train / val 剔除：XML 或座標壞掉、缺標註、沒有筆跡、`normalize(strict=True)` 失敗、token 數 > 199。test 只要讀得到標註就保留（不合法的標註用 lenient normalize，沒有筆跡就存空白影像）。
- 資料增強（A–C 共用，只用於 train）：rotation ±3°、scale 0.9–1.1、shear ±0.1、筆畫寬 2–4 px（在 ink 層做）。
  - 線上即時渲染：`CrohmeDataset(..., augment=True)` 每次取樣都從筆跡檔重新增強再渲染；四個參數每次都在範圍內均勻取樣。scale 乘在目標高度 100 px 上，增強後仍受 128 × 1024 上限限制。
- Dataset 回傳原始影像；各模型的 transform 自行處理尺寸（TrOCR 用自己的 processor，384×384）。
  - `src/data/dataset.py`：`CrohmeDataset(root, split, vocab, augment=False, transform=None)`；`collate` 把影像以 0 補到 batch 最大尺寸再補到 16 的倍數，產生 `img`、`img_mask`（True = padding）、`tgt_in`（`<sos>` + tokens）、`tgt_out`（tokens + `<eos>`，以 `<pad>` 補齊）。
- 盤點：`python -m scripts.inventory_labels <train 目錄> <test 目錄>`（筆數、`$` 與 `\lt` 等寫法、strict 失敗、token 清單、長度分布）。12/7 已對原始 CROHME InkML 跑過，問題由修正表與移除冗餘括號處理，normalize 不變。

## LaTeX 正規化與 Tokenizer【凍結】
- 唯一實作：`src/data/normalize.py`（附 `tests/test_normalize.py`）。API：`normalize(latex, *, strict=False) -> str`、`tokenize(latex) -> list[str]`。評估與建 vocab 一律用 `tokenize(normalize(s))`。
- 規則（依序套用）：

| 規則 | 例子 |
|---|---|
| 刪除 `\left` `\right` `\middle` 與 `\big` `\Big` `\bigg` `\Bigg`（含 `l`/`r`/`m` 版本）；後面緊接的 `.` 一併刪除 | `\left.\frac{a}{b}\right]` → `\frac{a}{b}]` |
| 刪除 `\limits` `\nolimits` `\displaystyle` `\textstyle` `\scriptstyle` `\scriptscriptstyle` | `\int\limits_0^1` → `\int_{0}^{1}` |
| 刪除間距 `\,` `\;` `\!` `\:` `\>` `\ ` `~` `\quad` `\qquad`、字型開關 `\rm` `\bf` `\it` `\sf` `\tt` `\cal` | `{\rm d}x` → `{d}x` |
| 同義指令統一（清單見表格下方） | `\dfrac12` → `\frac{1}{2}`；`a \not= b` → `a\neq b` |
| `^`、`_` 照 TeX 語意只吃下一個 token 或一個指令（連同參數），參數一律加 `{}` | `x^23` → `x^{2}3`；`e^\frac12` → `e^{\frac{1}{2}}` |
| 指令的必要參數一律加 `{}`：`\frac` `\binom` `\overset` `\underset` `\stackrel`（2 個）；`\sqrt` `\mathbb` `\hat` `\widehat` `\tilde` `\widetilde` `\bar` `\overline` `\underline` `\vec` `\dot` `\ddot` `\check` `\breve` `\acute` `\grave` `\mathring` `\overrightarrow` `\overleftarrow` `\overbrace` `\underbrace` `\boxed`（1 個） | `\frac12` → `\frac{1}{2}`；`\sqrt[3]x` → `\sqrt[3]{x}` |
| 上下標順序統一為 `_` 在前 | `x^2_i` → `x_{i}^{2}` |
| prime：`'` 與接在 atom 後的 `\prime` 一律寫成 `^{\prime}`；連續 prime 合併；`'` 後緊接的 `^` 照 TeX 併入同一個上標 | `f''` → `f^{\prime\prime}`；`y \prime` → `y^{\prime}`；`f'^2` → `f^{\prime2}` |
| `\mathrm` `\operatorname` `\text` `\textrm` 的內容剛好是 32 個函數名之一時 → 函數指令 | `\mathrm{sin}` → `\sin`；`\text{max}` → `\max` |
| 其餘字型外殼一律剝掉（手寫分不出字型），只保留 `\mathbb`：`\mathrm` `\operatorname` `\text` `\textrm` `\mathit` `\mathbf` `\mathsf` `\mathtt` `\mathcal` `\mathfrak` `\mathscr` `\boldsymbol` `\bm` `\textit` `\textbf` `\textsf` `\texttt` `\mbox` | `\mathrm{d}x` → `dx`；`\mathcal{O}` → `O` |
| 移除所有空白；只有「控制字後面接 ASCII 字母」時保留 1 個空白，避免黏成另一個指令 | `\alpha b`、`\sin x` 保留空白；`x ^ 2` → `x^{2}` |

- 同義指令：
  - `\dfrac` `\tfrac` → `\frac`
  - `\le` `\leqslant` → `\leq`；`\ge` `\geqslant` → `\geq`；`\ne`、`\not=` → `\neq`
  - `\to` → `\rightarrow`；`\lt` → `<`；`\gt` → `>`
  - `\lbrace` → `\{`；`\rbrace` → `\}`；`\vert` `\lvert` `\rvert` `\mid` → `|`
  - `\dots` → `\ldots`
- 函數名（`FUNCTION_NAMES`，LaTeX 內建的 32 個）：`arccos arcsin arctan arg cos cosh cot coth csc deg det dim exp gcd hom inf ker lg lim liminf limsup ln log max min Pr sec sin sinh sup tan tanh`。沒有反斜線的 `sin x` 不轉換（可能是 s·i·n 相乘）。
- 不處理、原樣保留：多餘的括號（`{x}`、`x^{{2}}`）、`\over`、矩陣與其他環境。意思不同的符號不合併：`\ldots` 與 `\cdots`、`\cdot` 與 `\times` 各自是不同的 token。
- 不合法的輸入（括號不成對、上下標或指令缺參數、重複上下標、結尾孤立的 `\`）：
  - 預設 `strict=False`，永不拋例外，供評估使用；不合法的部分原樣保留。若樹狀正規化的結果不穩定，整條只套用 token 層的規則（刪除、同義指令），不補 `{}`。
  - `strict=True` 時拋 `ValueError`，供資料管線檢查標註。strict 沒有拋例外時，兩種模式的結果相同。
  - 保證冪等：`normalize(normalize(s)) == normalize(s)`。
- Tokenizer（`tokenize` 只負責切分，不呼叫 normalize）：
  - 控制字（`\frac`、`\alpha`）、控制符號（`\{`、`\\`、`\,`）各為一個 token。
  - `\begin{name}`、`\end{name}` 整串為一個 token；`&`、`\\` 各為一個 token。
  - `\sqrt[n]{x}` 切成 `\sqrt [ n ] { x }`，`[`、`]` 與一般方括號共用 token。
  - 其餘每個字元一個 token：數字逐位切開，非 ASCII 字元（如 `×`）不轉換。空白只當分隔。
  - vocab 以外的 token 保留原字串，不轉成 `<unk>`；轉 id 用 `src/data/vocab.py`（OOV → `<unk>`）。
- vocab.txt：每行 1 個 token，行號（從 0 起算）即 id，LF 換行。0–3 固定為 `<pad> <sos> <eos> <unk>`，其餘依 train 出現次數由高到低、同次數依字典序；`min_freq=1`。由 `python -m scripts.build_vocab` 從 `data/processed/train.tsv` 產生，檔案已存在時要加 `--force` 才會覆寫。12/7 凍結：112 個 token（含 4 個特殊 token），val / test 沒有 OOV。
- 特殊 token：`<pad>=0`、`<sos>=1`、`<eos>=2`、`<unk>=3`。
- `max_len = 200`（含 `<eos>`）。

## 模型
- A–C 共用 encoder：DenseNet-B（WAP 設定），輸出 1/16 解析度的 feature map 與 mask。唯一實作：`src/models/encoder.py` 的 `DenseNetEncoder`（負責：pegasus31197）。
  - 介面：`forward(img, img_mask) -> (feat, mask)`；`feat` 為 `(B, 684, ceil(H/16), ceil(W/16))`，`mask` 為 `(B, ceil(H/16), ceil(W/16))` bool、True = padding；16×16 區塊內有任一有效像素即算有效。H、W 不是 16 的倍數時 encoder 自己在右、下補 0。
  - 架構：7×7 conv（48 ch、stride 2）+ 2×2 max pool → 3 個 dense block（bottleneck、每個 16 層、growth rate 24）、之間 2 個 transition（channel × 0.5、2×2 avg pool）→ BatchNorm；dropout 0.2；約 2.98 M 參數。
  - A–C 各自建立一份、從頭訓練（不用 ImageNet 權重），程式與超參數相同，不在各模型 config 裡改；位置編碼、降維、pooling 由各 decoder 處理。A–C 開訓後視同凍結。
  - 量顯存與速度：`python -m src.models.encoder`（GPU 上量 128 × 1024 各 batch size 的峰值顯存；CPU 上量推論時間）。
- A：GRU decoder（無 attention）；B：GRU + attention（需能輸出熱力圖）；C：Transformer decoder；D：`microsoft/trocr-small-handwritten` 微調。
- 共用 beam search（A–C，12/15 公開）：`src/models/beam_search.py` 的 `beam_search(model, img, img_mask, beam_size, max_len)`，只透過模型的 `encode(img, img_mask) -> (memory, memory_mask)` 與 `next_token_logprobs(prefix, memory, memory_mask) -> (N, V)` 使用模型。A–C 的 `generate` 在 `beam_size > 1` 時呼叫它。
  - 分數 = log-prob 總和 ÷ 長度（含 `<eos>`）；每步 `<eos>` 只收前 `beam_size` 名；已完成的候選只留分數最高的 `beam_size` 條，湊滿且其中最差的 ≥ 這一步最高的 log-prob 總和 ÷ 目前長度時停止（同 HuggingFace `early_stopping=False`；12/15 修正：舊版只比最好的一條，會在更好的長序列走完前就停）。
- 統一介面（`src/models/base.py`）：

```python
class Recognizer(nn.Module):
    def forward(self, img, img_mask, tgt_in) -> Tensor  # teacher forcing，回傳 logits
    def generate(self, img, img_mask, beam_size=5, max_len=200) -> list[str]  # 回傳 LaTeX 字串
```

- 張量慣例（A–C；細節見 `base.py` docstring）：
  - `img`：`(B, 1, H, W)`、float32、[0, 1]，0 = 背景；batch 內以 0 補齊。
  - `img_mask`：`(B, H, W)`、bool，**True = padding**（與 PyTorch `key_padding_mask` 相同）；encoder 輸出的 1/16 mask 同義。
  - `tgt_in`：`(B, T)`、int64，以 `<sos>` 開頭、`<pad>` 補齊。
  - `forward` 回傳 `(B, T, V)`；V 由各模型自訂：A–C 為 `len(vocab.txt)`，D 可沿用 TrOCR tokenizer 或改用 vocab.txt（由 D 的負責人用實驗決定）。
  - `generate` 回傳 B 個字串，token 以單一空白串接，不含特殊 token；`beam_size=1` 即 greedy。
  - 模型 D 例外：`img` 由自己的 processor 產生（`(B, 3, 384, 384)`），`img_mask` 可忽略。
- decoder 的內部超參數由各負責人自行決定，寫在 `configs/model_{a,b,c,d}.yaml`。

## 訓練
- Python 3.11、PyTorch 2.11.0（cu128 wheel 的最後一版）；套件版本鎖在 `requirements.txt`。
- seed=42、AMP、YAML config、TensorBoard 紀錄。
- 以 val ExpRate 選 best checkpoint；命名格式 `{model}_{data}_ep{N}_exp{val}.pt`。
- 共用訓練框架（負責：pegasus31197）：`python -m src.train.train --config configs/model_{a,b,c}.yaml --out <輸出資料夾>`，中斷後加 `--resume` 續訓。
  - 設定檔三個區段：`model`（`name` 對應 `src/train/registry.py` 的 `MODEL_BUILDERS`）、`train`、`data`；沒寫的鍵用 `src/train/train.py` 的預設值，打錯的鍵會報錯。
  - AdamW；線性 warmup 後 cosine 降到 `lr × min_lr_ratio`；CUDA 上 fp16 autocast + GradScaler，loss 以 float32 計算；grad clip 1.0。
  - 每個 epoch 用 val 跑 greedy `generate`、以 `src/eval/metrics.py` 算 ExpRate 挑 best（同分看 SER）。`{exp}` 為 val ExpRate 的百分比、小數兩位（如 `c_crohme_ep37_exp43.21.pt`）。
  - checkpoint 只含 tensor 與基本型別，可用 `torch.load(weights_only=True)` 載入；best 檔只有 `model`（state_dict）、`config`、`epoch`、`val`。
  - val 另外記錄 `unseen_*`：只算標註沒出現在這次 train 的樣本（CROHME val 約 45% 的標註在 train 出現過，整體 val 會高估）。只供參考，不影響挑 best。
  - 預訓練 → 微調：`train.init_from`（先載入另一個 checkpoint 的權重）、`data.val_root`（val 從另一個資料夾讀）。
  - 快速評分：`python -m src.train.score_checkpoint --checkpoint <pt> --split test`（greedy；輸出 `id\tref\tpred` 的 tsv、依長度分組與 unseen 指標）。開發集：`--data data/crohme_dev --split val`。
  - 正則化選項（預設關閉）：`train.label_smoothing`、`train.decay_norm_bias_embedding: false`（norm、bias、embedding 不做 weight decay）、`train.ema_decay`（val、best 檔用權重的指數移動平均；`last.pt` 另存 `ema`）。
- MathWriting 預訓練（模型 C 的早期實驗；`data/mathwriting/` 未剔除開發集／test 的式子，正式結果改用乾淨版）：`python -m scripts.fetch_mathwriting` → `python -m scripts.prepare_mathwriting`（輸出 `data/mathwriting/`，與 `data/processed` 同格式）→ `configs/model_c_mwpt.yaml` 預訓練 → `configs/model_c_mwft.yaml` 在 CROHME 微調；`configs/model_c_mwft_reg.yaml` 是同樣的微調加上正則化組合（label smoothing 0.1、weight decay 0.05、EMA 0.999），用開發集比較。
  - mwpt2：`python -m scripts.prepare_mathwriting --out data/mathwriting2 --no-png --splits train valid test synthetic --recover-label --exclude-tsv data/crohme_dev/val.tsv data/processed/test.tsv` → `configs/model_c_mwpt2.yaml`（10 epoch）→ `configs/model_c_mwft2.yaml`（除了 `init_from`、`data.name` 與 mwft_reg 相同），用開發集與 mwft_reg 比較。
- 公平比較的訓練預算（12/13 決定，12/15 加第二組）：A–C 都做以下兩組，各自以 val ExpRate 挑 best。相同 epoch 數，不用相同 GPU 時數（同設定下 Colab T4 每步約為 RTX 5070 的 2.7 倍時間）。
  1. 只用 CROHME：200 個 epoch。
  2. 預訓練 + 微調（12/15 決定，步驟見 `docs/pretrain-finetune-guide.md`）：
     - 預訓練：`data/mathwriting_clean` 20 個 epoch，`warmup_steps` 2000，其餘同第 1 組；`data.val_root: data/processed`。
     - 微調：CROHME 100 個 epoch，`init_from` 預訓練的 `last.pt`；lr = 預訓練的 1/3、`warmup_steps` 500、`label_smoothing` 0.1、`weight_decay` 0.05、`decay_norm_bias_embedding: false`、`ema_decay` 0.999。
     - `model` 區段兩階段相同，與第 1 組也相同。模型 C：`configs/model_c_pt.yaml` → `configs/model_c_ft.yaml`。

## 評估【凍結】（唯一實作：`src/eval/metrics.py`）
- 流程：預測與標註都先 normalize（`strict=False`），再 tokenize，再比較；模型 D 的輸出也走同一流程。
- ExpRate：整條完全相同的比例。
- ≤1 / ≤2：token edit distance ≤1 / ≤2 的比例（含完全正確）。
- SER：Σ edit distance / Σ 標註 token 數（corpus-level；不含特殊 token）。
- edit distance：標準 Levenshtein，插入、刪除、替換各算 1。
- 指標一律回傳 0–1 的小數，顯示時再乘 100。preds 與 refs 長度不同、為空，或標註 token 總數為 0 時拋 `ValueError`。
- test 一律不剔除樣本，分母固定 986。超過 `max_len` 的樣本（test 有 1 筆 204 token：`505_em_51`）照算，必然算錯。
- 推論時間：i5-10210U、batch=1、beam=5、`torch.set_num_threads(4)`；先 warm-up 10 筆，只計 `generate()`，取 test set 平均。
- 主表用 beam=5；另附 greedy。A–C 各列兩組（只用 CROHME／預訓練 + 微調，見「訓練」），D 列一組。
- 目標：ExpRate ≥35%、≤2 ≥55%、SER <15%、推論 <500 ms。

## Repo 結構
`src/{data,models,train,eval,demo}/`、`configs/`、`scripts/`、`tests/`
- 用 ruff 做 format 與 lint（`pyproject.toml`：line-length 100，規則 `E F I UP B`）。

## Demo
- Gradio：Sketchpad 畫布 + 圖片上傳；模型下拉選單；輸出 LaTeX 文字框與 KaTeX 渲染。
- 所有輸入都必須經過 `src/data/preprocess.py`（裁切 bounding box、轉成黑底白字、縮放），與訓練一致。
- SymPy 能解析時才顯示計算或化簡結果；解析失敗就不顯示，不報錯。
- Zenbook Duo 書寫板（`src/demo/board.py`，FastAPI）：C 面手寫、主螢幕顯示結果，與 Gradio Demo 並存。筆跡座標直接用訓練的 `render` 渲染（`src/data/preprocess.py`），不經過點陣裁切。
