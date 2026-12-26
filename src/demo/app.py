"""手寫數學式辨識 Demo（Gradio；負責：joe20051119）。

    python -m src.demo.app                         # 模型資料夾預設 demo_models/
    python -m src.demo.app --models runs/d_crohme  # 直接指向訓練輸出資料夾

- 模型資料夾：放進（或換掉）訓練輸出的 ``*.pt``，按「重新掃描」就會出現在下拉選單；
  同名檔案被覆蓋時，下次辨識會自動重新載入。畫面上可篩選模型根目錄內的子資料夾。
- 輸入：現場手寫（畫布）或照片（上傳、相機、剪貼簿），都經過 ``src/data/preprocess.py``。
- 熱力圖（模型 B、C、D）：辨識後選一個符號，顯示模型寫出它時注意影像的哪裡。
- 輸出：LaTeX、KaTeX 渲染、SymPy 計算 / 化簡（能解析才顯示），
  以及旁邊的符號方塊編輯器：從元件庫拖曳替換、插入、刪除、調換符號，結果即時更新。
- 比較模型：同一張輸入依序交給 A–D（預設各取 val 最高的一個），一個模型一列，標出與多數
  不同的符號；缺 checkpoint 或還不能載入的模型會寫出原因並略過。
- 版面：第一個畫面只有手寫、比較結果、熱力圖（1440 × 810 以上放得下，方便截圖與錄影），
  其餘功能收在下方可展開的區塊。配色在 ``theme.py`` 與 ``app.css``。
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any, NamedTuple

import gradio as gr
from PIL import Image

from src.data.normalize import normalize, tokenize
from src.data.preprocess import image_from_raster
from src.demo.compare import (
    MAX_COMPARE,
    CompareRow,
    best_model,
    coverage,
    default_selection,
    run_compare,
)
from src.demo.compare_view import compare_view, short_names, waiting_view
from src.demo.heatmap import NO_ATTENTION, heatmap_error, heatmap_note, heatmap_value
from src.demo.models import (
    REPO_ROOT,
    Candidate,
    ModelStore,
    model_index,
    recognize_beams,
)
from src.demo.palette import LABELS, build_palette
from src.demo.sympy_worker import SympyWorker
from src.demo.theme import CSS_PATH, FORCE_DARK, PICK_BRUSH, build_theme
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


class Answer(NamedTuple):
    """一個模型的答案：切換模型時不用重新辨識。"""

    last: Recognition
    beams: list[Candidate]
    info: str


class Session(NamedTuple):
    """畫面上這一輪的結果：``rows`` 是比較表的每一列，``answers`` 只有成功的模型。"""

    rows: list[CompareRow]
    answers: dict[str, Answer]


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
    # 編輯器在收合的區塊裡，展開時才建立；那時 gr.HTML 的自訂 props 可能已被辨識結果的更新蓋掉，
    # 所以元件庫直接寫進程式開頭，不用 props 傳
    editor_js = (
        f"const PALETTE = {json.dumps(palette, ensure_ascii=False)};\n"
        f"const LABELS = {json.dumps(LABELS, ensure_ascii=False)};\n"
    ) + (HERE / "editor.js").read_text(encoding="utf-8")
    editor_css = (HERE / "editor.css").read_text(encoding="utf-8")
    heat_js = (HERE / "heatmap.js").read_text(encoding="utf-8")
    heat_css = (HERE / "heatmap.css").read_text(encoding="utf-8")
    # 從目前時間（毫秒）開始：伺服器重開後，還開著的網頁也不會把新結果當成舊的
    sequence = itertools.count(int(time.time() * 1000))

    def choices(folder: str) -> list[tuple[str, str]]:
        return [(entry.label, key) for key, entry in model_index(root, folder).items()]

    def refresh(folder: str, current: str | None, picked: list[str] | None = None):
        index = model_index(root, folder)
        items = choices(folder)
        value = current if current in index else best_model(index)
        if items:
            msg = f"找到 {len(items)} 個模型。{coverage(index)}"
        else:
            msg = "找不到模型。請填入模型根目錄內的子資料夾名稱，或填 . 顯示全部模型。"
        keep = [k for k in (picked or []) if k in index] or default_selection(index)
        return (
            gr.update(choices=items, value=value),
            msg,
            gr.update(choices=items, value=keep),
        )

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

    def answer(entry, version, int8: bool, img, beams: list[Candidate], row, beam: int) -> Answer:
        load = f"載入 {row.load_ms:.0f} ms，" if row.load_ms > 50 else ""
        info = f"{load}辨識 {row.infer_ms:.0f} ms（{store.device}，beam {int(beam)}" + (
            "，int8）" if int8 else "）"
        )
        last = Recognition(
            entry.path, version, int8, img, tokenize(beams[0].latex), beams[0].ids, 0
        )
        return Answer(last, beams, info)

    def drawable(last: Recognition) -> bool:
        try:
            return has_attention(store.get(last.path, int8=last.int8))
        except Exception:  # 檔案剛好被換掉或移除：交給 show_heatmap 說明原因
            return True

    def show(session: Session, key: str | None) -> tuple[Any, ...]:
        """把畫面切到某個模型的答案；順序與下面的 ``outputs`` 相同。"""
        table = compare_view(session.rows, key)
        names = short_names([r.key for r in session.rows])
        options = [(names[k], k) for k in session.answers]
        picker = gr.update(choices=options, value=key, interactive=True)
        if key not in session.answers:
            empty = heatmap_note("沒有模型成功辨識，原因寫在右邊。", next(sequence))
            return (
                editor_value([], "model"),
                "",
                "",
                "",
                "",
                "",
                None,
                picker,
                table,
                session,
                empty,
            )
        last, beams, info = session.answers[key]
        last = last._replace(seq=next(sequence))
        latex, rendered, calc = show_results(last.tokens)
        # 先清掉上一筆的熱力圖
        waiting = heatmap_note("計算熱力圖中…" if drawable(last) else NO_ATTENTION, last.seq)
        return (
            editor_value(last.tokens, "model"),
            latex,
            rendered,
            calc,
            f"模型 {names[key]}：{info}",
            format_beams(beams),
            last,
            picker,
            table,
            session,
            waiting,
        )

    def run(
        image: Any, folder: str, model_key: str | None, beam: int, int8: bool, photo: bool
    ) -> tuple[Any, ...]:
        img = prepare(image, photo)
        # 載入前重新核對伺服器清單，不將下拉選單送來的值當作檔案路徑。
        entry = model_index(root, folder).get(model_key) if model_key else None
        if entry is None:
            raise gr.Error("請重新掃描並選擇清單內的模型。")
        try:
            version = store.version(entry.path)
        except OSError as exc:  # 掃描之後檔案剛好被移除
            raise gr.Error("模型檔已不在資料夾裡，請按「重新掃描」。") from exc
        t0 = time.perf_counter()
        model = store.get(entry.path, int8=int8)
        t1 = time.perf_counter()
        beams = recognize_beams(model, img, beam_size=int(beam))
        t2 = time.perf_counter()
        row = CompareRow(
            model_key, entry.label, normalize(beams[0].latex), 1000 * (t1 - t0), 1000 * (t2 - t1)
        )
        answers = {model_key: answer(entry, version, int8, img, beams, row, beam)}
        return img, *show(Session([row], answers), model_key)

    def show_heatmap(last: Recognition | None) -> Any:
        """辨識結果先顯示，再算熱力圖；要多跑一次 encoder 與 decoder，不計入辨識時間。"""
        if last is None:  # 沒有任何模型成功
            return gr.skip()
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
    ) -> Iterator[tuple[Any, ...]]:
        """依 A→D 的順序辨識，做完一個就先顯示一個。"""
        img = prepare(image, photo)
        index = model_index(root, folder)  # 同 run：只用伺服器端重新掃描的清單
        picked = [k for k in index if k in (keys or [])]  # index 已依 A→D 排好，不看勾選的先後
        if not picked:
            raise gr.Error("請先在「模型與設定」勾選至少一個要比較的模型。")
        if len(picked) > MAX_COMPARE:
            raise gr.Error(f"一次最多比較 {MAX_COMPARE} 個模型。")
        rows: list[CompareRow] = []
        answers: dict[str, Answer] = {}

        def partial() -> tuple[Any, ...]:
            values = [gr.skip()] * len(outputs)
            values[0] = img
            values[outputs.index(compare_out)] = waiting_view(picked, rows, busy=True)
            if not rows:  # 新的一輪：上一張的熱力圖和新的筆跡對不上，先清掉，也先不能切回去看
                values[outputs.index(heat)] = heatmap_note("辨識中…", next(sequence))
                values[outputs.index(picker)] = gr.update(interactive=False)
            return tuple(values)

        yield partial()
        for key in picked:
            entry, found = index[key], []

            def recognize_fn(model, img, *, beam_size, found=found):
                found += recognize_beams(model, img, beam_size=beam_size)
                return found[0].latex

            try:
                version = store.version(entry.path)
            except OSError:  # 檔案不在了：run_compare 會寫出原因
                version = (0, 0)
            rows += run_compare(
                store,
                [(key, entry)],
                img,
                beam_size=int(beam),
                recognize_fn=recognize_fn,
                int8=int8,
            )
            if not rows[-1].error:
                answers[key] = answer(entry, version, int8, img, found, rows[-1], beam)
            yield partial()
        # 先看第一個有熱力圖的模型（A 沒有 attention）
        first = next((k for k, a in answers.items() if drawable(a.last)), next(iter(answers), None))
        yield img, *show(Session(rows, answers), first)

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

    index = model_index(root, ".")
    with gr.Blocks(title="手寫數學式辨識", fill_width=True) as demo:
        gr.HTML(
            '<header class="hw-top"><h1>HandWrite2LaTeX</h1><p>手寫數學式辨識</p></header>',
            elem_id="hw-head",
        )
        with gr.Row(elem_id="hw-stage", equal_height=True):
            with gr.Column(scale=9, elem_id="hw-left", min_width=480):
                sketch = gr.Sketchpad(
                    show_label=False,
                    type="pil",
                    canvas_size=(1000, 420),
                    height=300,
                    brush=gr.Brush(default_size=6, colors=["#000000"], color_mode="fixed"),
                    layers=False,
                    elem_id="hw-sketch",
                )
                cmp_sketch = gr.Button("比較模型", variant="primary", elem_id="hw-compare")
                with gr.Row(elem_id="hw-heat-head"):
                    gr.Markdown("### 模型寫出每個符號時在看哪裡")
                    picker = gr.Radio([], show_label=False, container=False, elem_id="hw-picker")
                heat = gr.HTML(
                    heatmap_note("辨識後顯示熱力圖。"),
                    html_template='<div class="hme-heat"></div>',
                    css_template=heat_css,
                    js_on_load=heat_js,
                )
            with gr.Column(scale=10, elem_id="hw-right", min_width=480):
                compare_out = gr.Markdown(
                    waiting_view(default_selection(index)),
                    latex_delimiters=KATEX,
                    elem_id="hw-answers",
                )
                with gr.Column(elem_id="hw-more"):
                    with gr.Accordion("修改答案與計算", open=False):
                        with gr.Row():
                            with gr.Column():
                                latex = gr.Textbox(
                                    label="LaTeX（可直接修改，按 Enter 套用到下方方塊）",
                                    lines=1,
                                    buttons=["copy"],
                                )
                                info = gr.Markdown()
                            with gr.Column():
                                rendered = gr.Markdown(latex_delimiters=KATEX, min_height=70)
                                calc = gr.Markdown(latex_delimiters=KATEX)
                        editor = gr.HTML(
                            editor_value([], "model"),
                            html_template='<div class="hme-editor"></div>',
                            css_template=editor_css,
                            js_on_load=editor_js,
                        )
                    with gr.Accordion("beam search 的候選", open=False):
                        gr.Markdown("依分數排序；% 是平均每個符號的機率。")
                        beams_md = gr.Markdown("辨識後顯示。", latex_delimiters=KATEX_INLINE)
                    with gr.Accordion("用照片辨識", open=False):
                        with gr.Row():
                            photo = gr.Image(
                                label="上傳或拍一張手寫算式",
                                type="pil",
                                sources=["upload", "webcam", "clipboard"],
                            )
                            pre = gr.Image(
                                label="模型實際看到的影像（手寫也會顯示）", interactive=False
                            )
                        with gr.Row():
                            cmp_photo = gr.Button("比較模型（照片）", variant="primary")
                            go_photo = gr.Button("只用單一模型（照片）")
                    with gr.Accordion("模型與設定", open=False):
                        compare_models = gr.CheckboxGroup(
                            label=f"要比較的模型（預設各取 val 最高的一個，最多 {MAX_COMPARE} 個）",
                            choices=choices("."),
                            value=default_selection(index),
                        )
                        with gr.Row():
                            model = gr.Dropdown(
                                label="單一模型",
                                choices=choices("."),
                                value=best_model(index),
                                scale=4,
                            )
                            go_sketch = gr.Button("只用單一模型辨識手寫", scale=1)
                        with gr.Row():
                            beam = gr.Slider(
                                1, 5, value=5, step=1, label="beam size（5 = 報告設定；1 最快）"
                            )
                            int8 = gr.Checkbox(False, label="int8 加速（CPU，只限模型 D）")
                        with gr.Row():
                            folder = gr.Textbox(".", label="模型子資料夾（. 顯示全部）", scale=4)
                            rescan = gr.Button("重新掃描", scale=1)
                        status = gr.Markdown()

        last = gr.State()
        session = gr.State()
        # show() 回傳的順序；切換模型時不動 pre（同一張輸入）
        shown = [editor, latex, rendered, calc, info, beams_md, last]
        shown += [picker, compare_out, session, heat]
        outputs = [pre, *shown]
        # 四個入口排同一個隊伍：先按的先完成，而且同時跑會互搶 CPU，辨識時間就不準
        queue = {"concurrency_id": "recognize", "show_progress": "hidden"}
        settings = [beam, int8]

        def compare_sketch(im, f, k, b, q):
            yield from compare(im, f, k, b, q, photo=False)

        def compare_photo(im, f, k, b, q):
            yield from compare(im, f, k, b, q, photo=True)

        events = [
            go_sketch.click(
                lambda im, f, m, b, q: run(im, f, m, b, q, photo=False),
                [sketch, folder, model, *settings],
                outputs,
                **queue,
            ),
            go_photo.click(
                lambda im, f, m, b, q: run(im, f, m, b, q, photo=True),
                [photo, folder, model, *settings],
                outputs,
                **queue,
            ),
            cmp_sketch.click(
                compare_sketch, [sketch, folder, compare_models, *settings], outputs, **queue
            ),
            cmp_photo.click(
                compare_photo, [photo, folder, compare_models, *settings], outputs, **queue
            ),
            picker.input(show, [session, picker], shown, show_progress="hidden"),
        ]
        for done in events:
            # 預設的 "once" 會略過「上一張還在算」時的新觸發，畫面就停在上一筆的熱力圖
            done.success(
                show_heatmap, last, heat, trigger_mode="always_last", show_progress="hidden"
            )
        editor.change(on_edit, editor, [latex, rendered, calc])
        latex.submit(on_latex, latex, [editor, latex, rendered, calc])
        scan_in = [folder, model, compare_models]
        scan_out = [model, status, compare_models]
        rescan.click(refresh, scan_in, scan_out)
        folder.submit(refresh, scan_in, scan_out)
        demo.load(refresh, scan_in, scan_out)
        demo.load(None, js=PICK_BRUSH)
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
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        theme=build_theme(),
        css_paths=CSS_PATH,
        head=FORCE_DARK,
        footer_links=[],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
