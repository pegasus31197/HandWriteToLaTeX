# 手寫數學式辨識 Demo 使用指南

在瀏覽器手寫或上傳照片 → 模型辨識成 LaTeX → 可以用拖曳的方式修正符號，並即時看到渲染與 SymPy 計算結果。
也可以把同一張輸入一次交給 A–D 多個模型**並排比較**（見第 4 節之後的「並排比較」）。
（負責：joe20051119；並排比較：pegasus31197）

> 同一個資料夾裡還有 pegasus31197 的 **Zenbook Duo 書寫板** Demo（`python -m src.demo.board`，說明見 repo 根目錄的 `README.md`）。兩者共用 `src/data/preprocess.py`：書寫板用筆跡輸入（`ink_to_image`），本 Demo 用點陣影像（`image_from_raster`）。

---

## 1. 快速開始

```powershell
# 1. 安裝套件（第一次才需要；在 repo 根目錄執行）
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt

# 2. 把模型檔（.pt）放進 demo_models/ 資料夾（見第 2 節）

# 3. 啟動
python -m src.demo.app
```

啟動後用瀏覽器打開 <http://127.0.0.1:7860>。

> 第一次載入模型 D 時，transformers 會從 Hugging Face 下載 `microsoft/trocr-small-handwritten` 的設定檔，需要網路；之後會使用快取。

---

## 2. 模型（訓練成果）放哪裡

**模型不在 git 裡。** `.pt` 檔很大（模型 D 約 235 MB），已被 `.gitignore` 排除，放在本 repo 的 [Releases](https://github.com/pegasus31197/HandWriteToLaTeX/releases)。

1. 從 Releases 下載要用的模型：
   | 模型 | 檔案 | 大小 | test ExpRate（beam 5） |
   |---|---|---|---|
   | A：GRU（預訓練 + 微調） | `a_crohme-pt_ep90_exp61.99.pt` | 16 MB | 25.76% |
   | B：GRU + attention（預訓練 + 微調） | `b_crohme-pt_ep68_exp79.19.pt` | 17 MB | 59.13% |
   | C：Transformer（預訓練 + 微調） | `c_crohme-pt_ep35_exp81.90.pt` | 25 MB | **64.81%** |
   | D：TrOCR-small（resize） | `d_crohme_ep16_exp74.43.pt` | 235 MB | 41.28% |

2. 放進 repo 根目錄的 `demo_models/`（不存在就自己建，或啟動一次會自動建立）。子資料夾也會被掃到。
3. 在畫面上按「🔄 重新掃描」，下拉選單就會出現。

**換模型 = 換檔案。** 把資料夾裡的 `.pt` 換掉、加入或刪除，按「重新掃描」即可；同名檔案被覆蓋時，下次辨識會自動重新載入，不用重開程式。

「模型子資料夾」填 `.` 可顯示全部模型，填 `run1` 再按 Enter 可篩選該子資料夾下的模型。
選單和辨識都只接受啟動時指定的模型目錄內的檔案，會略過符號連結。
分享 Demo 前，請只在該目錄放入允許訪客使用的模型。要更換根目錄，請重新啟動並指定 `--models`。

```powershell
python -m src.demo.app --models runs/d_crohme_resize
```

### 支援哪些模型

| 模型 | 狀態 |
|---|---|
| D：TrOCR | ✅ 已實測 |
| A / B / C | 透過 `src/train/registry.py` 建立模型；三個都已註冊，可以載入 |

`.pt` 需為共用訓練框架存出的 best 檔（含 `model` 與 `config`）。
檔名照規格 `{model}_{data}_ep{N}_exp{val}.pt` 時，下拉選單會顯示「D：TrOCR｜crohme｜ep16｜val 74.43%」並依 val ExpRate 排序；不照格式也能載入，只是顯示檔名。
A–C 的 checkpoint 若有 EMA 權重會優先使用。

---

## 3. 畫面說明

### 左邊：輸入與設定

| 項目 | 說明 |
|---|---|
| 模型子資料夾 / 🔄 重新掃描 | 見第 2 節 |
| 模型 | 要用哪一個 `.pt` |
| beam size | 預設 5 = 報告主表的設定（較準、較慢）；1 = greedy（最快） |
| int8 加速 | 只限模型 D、CPU。速度約快 2 倍，ExpRate 約掉 1 pp |
| ✍️ 現場手寫 | 先點畫布左邊的 🖌 畫筆，寫完按「辨識手寫」 |
| 📷 照片 | 上傳、拍照或貼上圖片後按「辨識照片」。白紙黑字、光線均勻、字跡填滿畫面效果最好 |
| 模型實際看到的影像 | 前處理後的結果（黑底白字、高 116 px），辨識怪怪的時候先看這裡 |

所有輸入都會經過 `src/data/preprocess.py` 的 `image_from_raster`：轉灰階 → 判斷背景並轉成黑底白字 → （照片）去除陰影與雜點 → 裁切 → 縮放到與訓練資料相同的內容高度 100 px → 調整筆畫粗細到 2–4.5 px（單獨的減號、點這類放大後會變成色塊的輸入，改抽中心線、照訓練的方式重畫）。

### 右邊：結果

- **渲染**：KaTeX 顯示的數學式。
- **LaTeX 文字框**：可以直接修改，按 **Enter** 套用到下方方塊；右上角可複製。
- **計算**：SymPy 能解析時顯示結果（計算、解方程、因式分解、化簡、驗算）；解析不了或超過 2 秒算不完（例如 `9^{9^{9}}`）就不顯示。
- **beam search 的候選**：beam size 為 5 時列出 5 個答案，由好到壞；第 1 名就是上面的辨識結果。
  % 是平均每個符號的機率（排名依據），不是整條算式答對的機率。beam size 為 1 時沒有候選。
- **符號方塊與元件庫**：見下一節；點標題可以收合。

#### 熱力圖（模型 B、C、D）

辨識結果先出現，熱力圖隨後算好（要多跑一次模型，不計入「辨識 ms」）。
點選符號會固定顯示它，滑過其他符號可暫時預覽，點選後也能按 ← → 切換；橘色越亮代表注意力越高，被注意到的筆跡也比較亮。

| 模型 | 熱力圖 |
|---|---|
| A：GRU | 沒有。整張圖壓成一個向量，沒有「看哪裡」的資訊 |
| B：GRU + attention | 每個符號一張，就是模型實際使用的 attention |
| C：Transformer | 最後一層 decoder、所有 head 的平均 |
| D：TrOCR | 最後一層 decoder、所有 head 的平均；一個符號由多個 token 組成時再取平均 |

- 熱力圖沿著畫面上的答案重新計算，所以 beam 5 的結果也對得上。模型 D 用正規化前的原始輸出計算；
  正規化改了順序或寫法（例如 `x^2_i` → `x_{i}^{2}`）而對不回去時，改用正規化後的答案，並在圖下方註明。
- 顏色以每張圖自己的最大值為準，不能拿兩張圖的亮度互相比較。
- 只看得出大概位置：B、C 每格 16 × 16 px；D 固定 24 × 24 格，`resize` 版在寬 1024 px 的式子上約
  43 × 5 px 一格。`{`、`}` 沒有筆跡，不列出；
  `^`、`_`、`\frac` 這類結構符號的熱力圖不一定落在單一筆畫上。
- 用符號方塊修改答案後，熱力圖仍是模型原本的辨識結果。

---

## 4. 拖曳修正符號

辨識結果會變成一排方塊，每個方塊是一個 token。下方的元件庫依分類列出所有符號。

| 操作 | 效果 |
|---|---|
| 元件 → 拖到方塊上 | 替換 |
| 元件 → 拖到方塊之間的縫 | 插入 |
| 方塊 → 拖到另一個方塊上 | 互換位置 |
| 方塊 → 拖到方塊之間的縫 | 移動 |
| 方塊 → 拖到 🗑 | 刪除 |
| 點選方塊後按 Delete / Backspace | 刪除 |
| 點選方塊 → 再點元件 | 替換（觸控螢幕用） |
| 點元件 → 再點方塊或縫 | 替換 / 插入（觸控螢幕用），Esc 取消 |
| ↶ 復原 / ↷ 重做 / ⟲ 回到辨識結果 / ✕ 清空 | — |

- **結構**元件會一次放入多個 token，例如分數是 `\frac { } { }`；虛線的 `{` `}` 方塊是括號，把內容拖進兩個括號之間即可。
- **英文字母、希臘字母**標題旁的「小寫 ⇄ 大寫」按鈕可切換大小寫。
- **虛線框、淡色的元件不在模型詞彙（`vocab.txt`）裡**，例如 Γ、Ω、大寫 D：模型不可能輸出這些符號（CROHME 沒有），只能手動放入。
- 大寫 Alpha、Beta 等在 LaTeX 沒有專用指令（與拉丁字母同形），放入的是 `A`、`B`。

---

## 4.5 並排比較

同一張手寫或照片一次交給多個模型，方便報告或 Demo 時比較 A–D 的輸出。

1. 「並排比較的模型」預設勾選 **A–D 各自 val ExpRate 最高的一個**（依檔名判斷），可以自己增減，一次最多 4 個。
   下方會列出模型資料夾裡 A–D 各有幾個 checkpoint，例如 `A ✗ 沒有 checkpoint｜B ✓ 1 個｜…`。
2. 寫完或選好照片後按「**並排比較手寫**」或「**並排比較照片**」（在「辨識手寫」「辨識照片」旁邊）。
3. 頁面下方「並排比較結果」依序列出每個模型的渲染、LaTeX、辨識時間（第一次另外顯示載入時間），
   與前面某個模型輸出相同時會註明「與 C 相同」；最上面一行統計幾個模型完成、共幾種不同的輸出。
4. 某個模型不能用時（例如沒裝 transformers、檔案不是訓練框架存的），
   那一列顯示「⚠️ 略過：原因」，其他模型照常比較，不會讓整個 Demo 出錯。

beam size 與 int8 設定和單一模型辨識共用；辨識時間只算 `generate()`，不含載入與前處理，
和報告主表的推論時間（i5-10210U、beam 5、4 執行緒、先 warm-up）量法不同，只供現場比較。

---

## 5. 啟動參數

```text
python -m src.demo.app [--models 資料夾] [--device cpu|cuda] [--host 127.0.0.1] [--port 7860] [--share]
```

| 參數 | 預設 | 說明 |
|---|---|---|
| `--models` | `demo_models` | 放 `.pt` 的資料夾 |
| `--device` | `cpu` | 有 CUDA 版 PyTorch 時可用 `cuda`（int8 只支援 CPU） |
| `--host` | `127.0.0.1` | 只有本機能連。改成 `0.0.0.0` 時同一個網路的人可用 `http://你的IP:7860` 連線（防火牆會詢問） |
| `--port` | `7860` | |
| `--share` | 關 | 產生 72 小時有效的公開網址（`*.gradio.live`），拿到網址的任何人都能使用；電腦要保持開機 |

---

## 6. 常見問題

| 狀況 | 處理 |
|---|---|
| 下拉選單是空的 | 確認 `.pt` 在模型資料夾裡，按「🔄 重新掃描」；看畫面上的路徑是否正確 |
| 第一次辨識很慢 | 正常：要載入模型（數秒）。之後同一個模型會留在記憶體（最多同時 2 個） |
| 「看不到筆跡」 | 字太小或照片對比太低；寫大一點，或換一張白紙黑字、光線均勻的照片 |
| 某個符號一直認錯 | 先確認它在元件庫裡是不是虛線框（模型詞彙外，認不出來是正常的）；用拖曳修正 |
| 載入 A–C 模型失敗 | 該模型要先在 `src/train/registry.py` 的 `MODEL_BUILDERS` 註冊 |
| 並排比較某個模型顯示「⚠️ 略過」 | 原因寫在後面：缺 checkpoint、還沒註冊、缺套件、不是訓練框架存的檔、權重與程式版本對不上等；其他模型照常比較 |
| 沒有網路時模型 D 載入失敗 | 模型 D 第一次載入要從 Hugging Face 下載設定與 tokenizer。先在有網路時用模型 D 辨識一次（會存進快取），之後要離線時設定環境變數 `HF_HUB_OFFLINE=1` 再啟動 |
| Windows 匯入 gradio 時出現 DLL 被封鎖 | Smart App Control 擋下 pandas 3.x 的 DLL；只在自己的 venv 執行 `pip install pandas==2.3.3` 即可（不必改 requirements.txt） |

---

## 7. 程式結構

| 檔案 | 內容 |
|---|---|
| `src/demo/app.py` | Gradio 介面與事件 |
| `src/demo/models.py` | 掃描模型資料夾、載入 A–D、快取（檔案換掉自動重載）、單張推論 |
| `src/demo/compare.py` | 並排比較：預設勾選、checkpoint 盤點、逐一辨識（出錯只略過該模型）、結果排版 |
| `src/demo/editor.js`、`editor.css` | 拖曳符號編輯器（`gr.HTML` 自訂元件） |
| `src/demo/heatmap.py`、`heatmap.js`、`heatmap.css` | 熱力圖的資料格式與前端 |
| `src/eval/attention_maps.py` | 從模型 B、C、D 取出 attention、疊在影像上（測試：`tests/test_attention_maps.py`） |
| `src/demo/palette.py` | 元件庫分類、符號顯示文字 |
| `src/demo/sympy_eval.py` | LaTeX token → SymPy 的小型 parser 與計算 |
| `src/demo/sympy_worker.py` | 在子行程跑 SymPy，超過 2 秒就結束子行程（大整數運算不釋放 GIL，用執行緒會卡住整個伺服器） |
| `src/data/preprocess.py` | 手寫 / 照片 → 與訓練一致的影像格式 |
| `tests/test_demo.py`、`tests/test_demo_compare.py` | 以上模組的測試 |
