"""手寫數學式辨識 Demo（Gradio；負責：joe20051119）。

    python -m src.demo.app                         # 模型資料夾預設 demo_models/
    python -m src.demo.app --models runs/d_crohme  # 直接指向訓練輸出資料夾

- 模型資料夾：放進（或換掉）訓練輸出的 ``*.pt``，按「重新掃描」就會出現在下拉選單；
  同名檔案被覆蓋時，下次辨識會自動重新載入。畫面上可篩選模型根目錄內的子資料夾。
- 輸入：現場手寫（畫布）或照片（上傳、相機、剪貼簿），都經過 ``src/data/preprocess.py``。
- 熱力圖（模型 B、C、D）：辨識後選一個符號，顯示模型寫出它時注意影像的哪裡。
- 輸出：LaTeX、KaTeX 渲染、SymPy 計算 / 化簡（能解析才顯示），
  以及旁邊的符號方塊編輯器：從元件庫拖曳替換、插入、刪除、調換符號，結果即時更新。
- 並排比較：同一張輸入一次交給多個模型（預設 A–D 各取 val 最高的一個），列出各自的
  LaTeX、渲染與推論時間；缺 checkpoint 或還不能載入的模型會寫出原因並略過。
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any, NamedTuple

import gradio as gr
from PIL import Image

from src.data.normalize import normalize, tokenize
from src.data.preprocess import image_from_raster
from src.demo.compare import MAX_COMPARE, coverage, default_selection, format_rows, run_compare
from src.demo.heatmap import NO_ATTENTION, heatmap_error, heatmap_note, heatmap_value
from src.demo.models import (
    REPO_ROOT,
    Candidate,
    ModelStore,
    model_index,
    recognize,
    recognize_beams,
)
from src.demo.palette import LABELS, build_palette
from src.demo.sympy_worker import SympyWorker
from src.eval.attention_maps import has_attention

HERE = Path(__file__).resolve().parent
DEFAULT_MODELS = REPO_ROOT / "demo_models"
KATEX = [{"left": "$$", "right": "$$", "display": True}]
KATEX_INLINE = [{"left": "$", "right": "$", "display": False}]
SYMPY_TIMEOUT = 2.0  # 秒；與書寫板（src/demo/sympy_view.py）相同
# SymPy 可能算很久（例如 9^{9^{9}}），而且大整數運算不釋放 GIL，用執行緒會卡住整個伺服器，
# 所以放在子行程跑，逾時就結束子行程、不顯示計算結果（見 sympy_worker.py）
_sympy_worker = SympyWorker("src.demo.sympy_eval:evaluate", warm_up="1+1")


def evaluate_with_timeout(latex: str, timeout: float = SYMPY_TIMEOUT):
    """``sympy_eval.evaluate`` 加上逾時：逾時或出錯都回傳 None（規格：算不出來就不顯示）。"""
    return _sympy_worker.evaluate(latex, timeout)


class Recognition(NamedTuple):
    """一次辨識的內容，給熱力圖用。"""

    path: Path
    version: tuple[int, int]  # ModelStore.version：權重檔被換掉就不能再解釋這個答案
    int8: bool
    img: Image.Image
    tokens: list[str]
    ids: list[int] | None  # 模型 D 正規化前的輸出
    seq: int  # 越晚完成的辨識越大，前端用來丟掉晚到的舊熱力圖


def editor_value(tokens: list[str], origin: str) -> str:
    return json.dumps({"tokens": tokens, "origin": origin, "seq": time.time_ns()})


def tokens_to_latex(tokens: list[str]) -> str:
    return normalize(" ".join(tokens)) if tokens else ""


def show_results(tokens: list[str]) -> tuple[str, str, str]:
    """token → （LaTeX 文字、渲染、SymPy 結果）。"""
    latex = tokens_to_latex(tokens)
    if not latex:
        return "", "", ""
    rendered = f"$${latex}$$"
    r = evaluate_with_timeout(latex)
    calc = f"**{r.text}**\n\n$${r.latex}$$" if r else ""
    return latex, rendered, calc


def _complete(latex: str) -> bool:
    """括號成對、指令不缺參數；不完整的交給 KaTeX 只會露出原始碼。"""
    try:
        normalize(latex, strict=True)
    except ValueError:
        return False
    return True


def format_beams(beams: list[Candidate]) -> str:
    """beam search 的候選 → Markdown，一個一行：名次、渲染、LaTeX、信心。"""
    if beams[0].prob is None:
        return "beam size 為 1 時只有一個結果，調到 5 才會列出 5 個候選。"
    lines = []
    seen: dict[str, int] = {}  # 正規化後的寫法 → 第一次出現的名次
    for rank, beam in enumerate(beams, 1):
        latex = normalize(beam.latex)
        if not latex:
            shown = "（沒有輸出任何 token）"
        elif _complete(latex):
            shown = f"$\\displaystyle {latex}$　`{latex}`"
        else:
            shown = f"`{latex}`（LaTeX 不完整，無法渲染）"
        first = seen.setdefault(latex, rank)
        note = f"（與第 {first} 名相同）" if first != rank else ""
        lines.append(f"**{rank}.**　{shown}　{100 * beam.prob:.1f}%{note}")
    return "\n\n".join(lines)


def build_app(models_dir: Path, device: str = "cpu") -> gr.Blocks:
    root = models_dir.resolve()
    store = ModelStore(device, capacity=MAX_COMPARE)
    palette = build_palette(REPO_ROOT / "vocab.txt")
    editor_js = (HERE / "editor.js").read_text(encoding="utf-8")
    editor_css = (HERE / "editor.css").read_text(encoding="utf-8")
    heat_js = (HERE / "heatmap.js").read_text(encoding="utf-8")
    heat_css = (HERE / "heatmap.css").read_text(encoding="utf-8")
    # 從目前時間（毫秒）開始：伺服器重開後，還開著的網頁也不會把新結果當成舊的
    sequence = itertools.count(int(time.time() * 1000))

    def choices(folder: str) -> list[tuple[str, str]]:
        return [(entry.label, key) for key, entry in model_index(root, folder).items()]

    def refresh(folder: str, current: str | None, picked: list[str] | None = None):
        items = choices(folder)
        paths = [p for _, p in items]
        value = current if current in paths else (paths[0] if paths else None)
        if items:
            msg = f"找到 {len(items)} 個模型。"
        else:
            msg = "找不到模型。請填入模型根目錄內的子資料夾名稱，或填 . 顯示全部模型。"
        index = model_index(root, folder)
        keep = [k for k in (picked or []) if k in index]
        compare_update = gr.update(choices=items, value=keep or default_selection(index))
        return gr.update(choices=items, value=value), msg, compare_update, coverage(index)

    def prepare(image: Any, photo: bool) -> Image.Image:
        """畫布 / 照片 → 前處理後的影像（黑底白字），沒有筆跡時丟出 gr.Error。"""
        if image is None:
            raise gr.Error("沒有輸入：請先手寫或選一張照片。")
        if isinstance(image, dict):  # Sketchpad：{"background", "layers", "composite"}
            image = image.get("composite")
            if image is None:
                raise gr.Error("畫布是空的。")
        img = image_from_raster(
            image if isinstance(image, Image.Image) else Image.fromarray(image), photo=photo
        )
        if img.getbbox() is None:
            raise gr.Error("看不到筆跡：請寫大一點、或換一張對比更清楚的照片。")
        return img

    def run(
        image: Any, folder: str, model_key: str | None, beam: int, int8: bool, photo: bool
    ) -> tuple[Any, ...]:
        img = prepare(image, photo)
        # 載入前重新核對伺服器清單，不將下拉選單送來的值當作檔案路徑。
        entry = model_index(root, folder).get(model_key) if model_key else None
        if entry is None:
            raise gr.Error("請重新掃描並選擇清單內的模型。")
        version = store.version(entry.path)
        t0 = time.perf_counter()
        model = store.get(entry.path, int8=int8)
        t1 = time.perf_counter()
        beams = recognize_beams(model, img, beam_size=int(beam))
        t2 = time.perf_counter()
        tokens = tokenize(beams[0].latex)
        latex, rendered, calc = show_results(tokens)
        load = f"載入 {1000 * (t1 - t0):.0f} ms，" if t1 - t0 > 0.05 else ""
        info = f"{load}辨識 {1000 * (t2 - t1):.0f} ms（{store.device}，beam {int(beam)}" + (
            "，int8）" if int8 else "）"
        )
        last = Recognition(entry.path, version, int8, img, tokens, beams[0].ids, next(sequence))
        # 先清掉上一筆的熱力圖
        waiting = heatmap_note("計算熱力圖中…" if has_attention(model) else NO_ATTENTION, last.seq)
        return (
            editor_value(tokens, "model"),
            img,
            latex,
            rendered,
            calc,
            info,
            format_beams(beams),
            last,
            waiting,
        )

    def show_heatmap(last: Recognition) -> str:
        """辨識結果先顯示，再算熱力圖；要多跑一次 encoder 與 decoder，不計入辨識時間。"""
        try:
            changed = store.version(last.path) != last.version
        except OSError:  # 檔案不在了
            changed = True
        if changed:
            return heatmap_note("模型檔已被更換或移除，請重新辨識。", last.seq)
        try:
            model = store.get(last.path, int8=last.int8)
        except Exception as exc:  # 例如模型已被擠出快取、重新載入時連不到 Hugging Face
            return heatmap_error(exc, last.seq)
        return heatmap_value(model, last.img, last.tokens, last.ids, last.seq)

    def compare(
        image: Any, folder: str, keys: list[str] | None, beam: int, int8: bool, photo: bool
    ) -> tuple[Any, str]:
        img = prepare(image, photo)
        index = model_index(root, folder)  # 同 run：只用伺服器端重新掃描的清單
        entries = [(k, index[k]) for k in (keys or []) if k in index]
        if not entries:
            raise gr.Error("請先在「並排比較的模型」勾選至少一個模型（必要時按重新掃描）。")
        if len(entries) > MAX_COMPARE:
            raise gr.Error(f"一次最多比較 {MAX_COMPARE} 個模型。")
        rows = run_compare(
            store, entries, img, beam_size=int(beam), recognize_fn=recognize, int8=int8
        )
        return img, format_rows(rows, beam_size=int(beam), device=str(store.device))

    def on_edit(value: str) -> tuple[str, str, str]:
        try:
            tokens = json.loads(value or "{}").get("tokens", [])
        except json.JSONDecodeError:
            tokens = []
        return show_results([str(t) for t in tokens])

    def on_latex(text: str) -> tuple[str, str, str, str]:
        tokens = tokenize(normalize(text or ""))
        latex, rendered, calc = show_results(tokens)
        return editor_value(tokens, "text"), latex, rendered, calc

    with gr.Blocks(title="手寫數學式辨識 Demo") as demo:
        gr.Markdown("## ✍️ 手寫數學式辨識 → LaTeX")
        with gr.Row(equal_height=False):
            with gr.Column(scale=5):
                with gr.Group():
                    with gr.Row():
                        folder = gr.Textbox(
                            ".",
                            label="模型子資料夾（. 顯示全部）",
                            scale=4,
                        )
                        rescan = gr.Button("🔄 重新掃描", scale=1, min_width=100)
                    model = gr.Dropdown(label="模型", choices=choices("."))
                    status = gr.Markdown()
                    with gr.Row():
                        beam = gr.Slider(
                            1, 5, value=5, step=1, label="beam size（5 = 報告設定；1 最快）"
                        )
                        int8 = gr.Checkbox(False, label="int8 加速（CPU，只限模型 D）")
                    compare_models = gr.CheckboxGroup(
                        label=f"並排比較的模型（A–D 各取 val 最高的一個，最多 {MAX_COMPARE} 個）",
                        choices=choices("."),
                    )
                    coverage_md = gr.Markdown()
                with gr.Tabs():
                    with gr.Tab("✍️ 現場手寫"):
                        sketch = gr.Sketchpad(
                            label="在這裡寫算式（先點左邊的 🖌 畫筆）",
                            type="pil",
                            canvas_size=(1000, 360),
                            brush=gr.Brush(default_size=6, colors=["#000000"], color_mode="fixed"),
                            layers=False,
                        )
                        with gr.Row():
                            go_sketch = gr.Button("辨識手寫", variant="primary")
                            cmp_sketch = gr.Button("並排比較手寫")
                    with gr.Tab("📷 照片"):
                        photo = gr.Image(
                            label="上傳或拍一張手寫算式",
                            type="pil",
                            sources=["upload", "webcam", "clipboard"],
                        )
                        with gr.Row():
                            go_photo = gr.Button("辨識照片", variant="primary")
                            cmp_photo = gr.Button("並排比較照片")
                pre = gr.Image(
                    label="模型實際看到的影像（前處理後）", height=120, interactive=False
                )
                info = gr.Markdown()
            with gr.Column(scale=6):
                rendered = gr.Markdown(latex_delimiters=KATEX, min_height=70)
                latex = gr.Textbox(
                    label="LaTeX（可直接修改，按 Enter 套用到下方方塊）",
                    lines=1,
                    buttons=["copy"],
                )
                calc = gr.Markdown(latex_delimiters=KATEX)
                gr.Markdown("**beam search 的候選**（依分數排序；% 是平均每個符號的機率）")
                beams_md = gr.Markdown("辨識後顯示。", latex_delimiters=KATEX_INLINE)
                gr.Markdown("**熱力圖**：模型寫出每個符號時在看哪裡（模型 B、C、D）")
                heat = gr.HTML(
                    heatmap_note("辨識後顯示。"),
                    html_template='<div class="hme-heat"></div>',
                    css_template=heat_css,
                    js_on_load=heat_js,
                )
                with gr.Accordion("符號方塊：拖曳元件庫的符號到方塊上即可替換", open=True):
                    editor = gr.HTML(
                        editor_value([], "model"),
                        html_template='<div class="hme-editor"></div>',
                        css_template=editor_css,
                        js_on_load=editor_js,
                        palette=json.dumps(palette, ensure_ascii=False),
                        labels=json.dumps(LABELS, ensure_ascii=False),
                    )
        with gr.Accordion("並排比較結果", open=True):
            compare_out = gr.Markdown(
                "勾選上方「並排比較的模型」，再按「並排比較手寫」或「並排比較照片」。",
                latex_delimiters=KATEX,
            )

        last = gr.State()
        outputs = [editor, pre, latex, rendered, calc, info, beams_md, last, heat]
        by_sketch = go_sketch.click(
            lambda im, f, m, b, q: run(im, f, m, b, q, photo=False),
            [sketch, folder, model, beam, int8],
            outputs,
            concurrency_id="recognize",  # 手寫與照片排同一個隊伍：先按的先完成，畫面留下最後按的
        )
        by_photo = go_photo.click(
            lambda im, f, m, b, q: run(im, f, m, b, q, photo=True),
            [photo, folder, model, beam, int8],
            outputs,
            concurrency_id="recognize",
        )
        cmp_sketch.click(
            lambda im, f, k, b, q: compare(im, f, k, b, q, photo=False),
            [sketch, folder, compare_models, beam, int8],
            [pre, compare_out],
            concurrency_id="recognize",  # 與辨識排隊：同時跑會互搶 CPU，辨識時間就不準
        )
        cmp_photo.click(
            lambda im, f, k, b, q: compare(im, f, k, b, q, photo=True),
            [photo, folder, compare_models, beam, int8],
            [pre, compare_out],
            concurrency_id="recognize",
        )
        editor.change(on_edit, editor, [latex, rendered, calc])
        for done in (by_sketch, by_photo):
            # 預設的 "once" 會略過「上一張還在算」時的新觸發，畫面就停在上一筆的熱力圖
            done.success(show_heatmap, last, heat, trigger_mode="always_last")
        latex.submit(on_latex, latex, [editor, latex, rendered, calc])
        scan_in = [folder, model, compare_models]
        scan_out = [model, status, compare_models, coverage_md]
        rescan.click(refresh, scan_in, scan_out)
        folder.submit(refresh, scan_in, scan_out)
        demo.load(refresh, scan_in, scan_out)
    return demo


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="手寫數學式辨識 Demo")
    parser.add_argument("--models", default=str(DEFAULT_MODELS), help="放 .pt 的資料夾")
    parser.add_argument("--device", default="cpu", help="cpu / cuda")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="產生公開網址（Gradio share）")
    args = parser.parse_args(argv)
    models_dir = Path(args.models)
    models_dir.mkdir(parents=True, exist_ok=True)
    print(f"模型資料夾：{models_dir.resolve()}（把 .pt 放進去，或用 --models 指定）")
    demo = build_app(models_dir, args.device)
    # 子行程會重新載入整個 app（數秒）：先在背景準備好，第一次辨識就不用等
    threading.Thread(target=evaluate_with_timeout, args=("1+1",), daemon=True).start()
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
