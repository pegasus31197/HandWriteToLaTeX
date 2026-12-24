"""Demo：前處理、SymPy、元件庫、模型資料夾（src/data/preprocess.py、src/demo/）。"""

import json
import os
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageOps

from src.data.normalize import normalize, tokenize
from src.data.preprocess import (
    centerline,
    estimate_stroke_width,
    image_from_raster,
    otsu_threshold,
    to_gray,
)
from src.data.render import PADDING, TARGET_HEIGHT
from src.demo.palette import SPECIAL_TOKENS, build_palette, token_label

try:
    from src.demo.sympy_eval import evaluate, to_sympy
except ModuleNotFoundError:  # 沒裝 sympy 時只略過 SymPy 的測試，其他照跑
    evaluate = to_sympy = None
needs_sympy = pytest.mark.skipif(evaluate is None, reason="需要 sympy")

REPO = Path(__file__).resolve().parents[1]


# ---------------- preprocess ----------------
def white_paper(w=600, h=300, width=4):
    """白紙黑字：一個「+」和一條直線，四周大片留白。"""
    img = Image.new("L", (w, h), 255)
    d = ImageDraw.Draw(img)
    d.line([(150, 150), (250, 150)], fill=0, width=width)
    d.line([(200, 100), (200, 200)], fill=0, width=width)
    d.line([(350, 100), (350, 200)], fill=0, width=width)
    return img


def test_preprocess_matches_training_format():
    out = image_from_raster(white_paper())
    assert out.mode == "L"
    a = np.asarray(out)
    assert out.height == TARGET_HEIGHT + 2 * PADDING  # 內容高 100 + padding
    assert a[:PADDING].max() == 0 and a[-PADDING:].max() == 0  # 四周是黑色 padding
    assert a[:, :PADDING].max() == 0 and a[:, -PADDING:].max() == 0
    assert a.max() == 255 and np.median(a) == 0  # 黑底白字
    sw = estimate_stroke_width(a > 127)
    assert 2.0 <= sw <= 5.0


def test_preprocess_transparent_canvas_and_thick_brush():
    canvas = Image.new("RGBA", (900, 400), (0, 0, 0, 0))  # 畫布：透明背景、黑色粗筆
    ImageDraw.Draw(canvas).line([(100, 300), (300, 100)], fill=(0, 0, 0, 255), width=30)
    assert to_gray(canvas).getpixel((5, 5)) == 255  # 透明處當成白紙
    out = image_from_raster(canvas)
    assert out.height == TARGET_HEIGHT + 2 * PADDING
    assert estimate_stroke_width(np.asarray(out) > 127) <= 6.0  # 粗筆被調細


def test_preprocess_photo_with_uneven_lighting():
    ink = 255 - np.asarray(white_paper(), dtype=np.float64)
    grad = np.linspace(120, 230, ink.shape[1])[None, :]
    noise = np.random.default_rng(0).normal(0, 5, ink.shape)
    photo = Image.fromarray(np.clip(grad - 0.6 * ink + noise, 0, 255).astype(np.uint8))
    out = np.asarray(image_from_raster(photo, photo=True))
    clean = np.asarray(image_from_raster(white_paper()))
    assert out.shape[0] == clean.shape[0]
    assert abs(out.shape[1] - clean.shape[1]) <= 4  # 裁切範圍與乾淨的版本一致
    assert (out > 127).mean() < 0.2  # 背景沒有變成一片白


def test_preprocess_empty_and_black_background():
    blank = image_from_raster(Image.new("L", (300, 200), 255))
    assert blank.size == (1 + 2 * PADDING, 1 + 2 * PADDING) and blank.getbbox() is None
    dark = Image.new("L", (300, 200), 0)  # 已經是黑底白字（例如 data/processed 的圖）
    ImageDraw.Draw(dark).line([(50, 100), (250, 100)], fill=255, width=3)
    out = np.asarray(image_from_raster(dark))
    assert out.max() == 255 and np.median(out) == 0


@pytest.mark.parametrize("brush", [6, 12])
@pytest.mark.parametrize(
    "ink",
    [
        [[(400, 180), (520, 180)]],
        [[(400, 180), (520, 172)]],  # 稍微寫斜（約 3.8°）
        [[(400, 180), (520, 168)]],  # 約 5.7°
        [[(400, 180), (600, 170)]],
        [[(400, 180)]],
        [[(400, 180)], [(440, 180)], [(480, 180)]],
        [[(400, 170), (480, 170)], [(400, 195), (480, 195)]],
    ],
    ids=["minus", "slanted", "steeper", "long", "dot", "cdots", "equals"],
)
def test_preprocess_flat_input_matches_training(ink, brush):
    """減號、點這類很扁的輸入：不能把筆畫粗細當成內容高度，放大成大色塊。"""
    from src.data.render import render

    canvas = Image.new("L", (1000, 360), 255)
    draw = ImageDraw.Draw(canvas)
    for stroke in ink:
        draw.line(stroke, fill=0, width=brush)
        for x, y in stroke:
            draw.ellipse((x - brush / 2, y - brush / 2, x + brush / 2, y + brush / 2), fill=0)
    out, ref = image_from_raster(canvas), render(ink)
    assert out.size == pytest.approx(ref.size, abs=12)
    widths = [estimate_stroke_width(np.asarray(im) > 127) for im in (out, ref)]
    assert widths[0] == pytest.approx(widths[1], abs=0.5)


@pytest.mark.parametrize("brush", [6, 9, 12])
def test_centerline_keeps_every_dot(brush):
    """點剝到剩 2×2 像素時不能整個消失；會不會發生取決於點落在哪個小數位置。"""
    k = 4  # 放大畫再縮小：有反鋸齒，座標可以有小數，和瀏覽器的畫布一樣
    for step in range(16):
        dx, dy = step % 4 / 4, step // 4 / 4
        canvas = Image.new("L", (400 * k, 60 * k), 0)
        draw = ImageDraw.Draw(canvas)
        dots = [(20 + dx, 30 + dy), (60 + dy, 31 + dx), (100 + dx, 30)]
        for x, y in dots:
            box = (x - brush / 2, y - brush / 2, x + brush / 2, y + brush / 2)
            draw.ellipse([v * k for v in box], fill=255)
        ink = centerline(np.asarray(canvas.reduce(k)))
        assert [len(stroke) for stroke in ink] == [1, 1, 1], (dx, dy)
    assert centerline(np.full((2, 2), 255.0)) == [[(0.0, 0.0)]]


@pytest.mark.parametrize(
    "ink",
    [
        [[(0, 0), (10, 10)], [(10, 0), (0, 10)], [(16, 5), (26, 5)], [(21, 0), (21, 10)]],
        [[(0, 0), (10, 0)], [(5, -12), (5, -3)], [(-2, 2), (14, 2)], [(2, 5), (8, 5), (2, 14)]],
        [[(i * 6, 0), (i * 6 + 4, 8)] for i in range(40)],  # 很寬：受寬度上限限制
    ],
)
def test_image_from_raster_round_trip_matches_render(ink):
    """驗證方法：訓練影像反相成白底黑字、放大、加白邊，應該還原回來。"""
    from PIL import ImageFilter

    from src.data.render import render

    ref = render(ink)
    big = ImageOps.invert(ref).resize((ref.width * 3, ref.height * 3), Image.LANCZOS)
    paper = Image.new("L", (big.width + 300, big.height + 200), 255)
    paper.paste(big, (150, 100))
    out = image_from_raster(paper)
    assert out.height == pytest.approx(ref.height, abs=4)
    assert out.width == pytest.approx(ref.width, rel=0.05)

    a = np.asarray(ref) > 127
    b = np.asarray(out.resize(ref.size)) > 127

    def grow(m):  # 容許 1 px 的位移
        img = Image.fromarray(m.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(3))
        return np.asarray(img) > 0

    assert (a & grow(b)).sum() / a.sum() >= 0.9  # 原本的筆畫幾乎都還在
    assert (b & grow(a)).sum() / b.sum() >= 0.8  # 沒有多出雜訊
    assert 2.0 <= estimate_stroke_width(b) <= 4.5


def test_otsu_threshold_splits_two_levels():
    values = np.array([20] * 100 + [200] * 100, dtype=np.uint8)
    assert 20 <= otsu_threshold(values) < 200


# ---------------- SymPy ----------------
@needs_sympy
@pytest.mark.parametrize(
    ("latex", "text", "expected"),
    [
        ("1+2\\times3", "計算", "7"),
        ("\\frac{1}{2}+\\frac{1}{3}", "計算", "\\frac{5}{6} \\approx 0.83333333"),
        ("x^{2}-5x+6=0", "解 x", "x = 2,\\ x = 3"),
        ("2x+3=7", "解 x", "x = 2"),
        ("x^{2}-1", "因式分解", "\\left(x - 1\\right) \\left(x + 1\\right)"),
        ("\\sin^{2}x+\\cos^{2}x", "化簡", "1"),
        ("\\log_{2}8", "計算", "3"),
        ("x_{1}+x_{1}", "化簡", "2 x_{1}"),
        ("1+1=3", "驗算", "\\text{不成立}"),
        ("3!!", "計算", "3"),
        ("6!!", "計算", "48"),
        ("(3!)!", "計算", "720"),
        ("|-3|+5!", "計算", "123"),
        ("\\Gamma+\\Gamma", "化簡", "2 \\Gamma"),
    ],
)
def test_evaluate_supported(latex, text, expected):
    r = evaluate(latex)
    assert r is not None and r.text == text and r.latex == expected


@needs_sympy
@pytest.mark.parametrize(
    "latex", ["\\int_{0}^{1}xdx", "\\sum_{i=1}^{n}i", "x+", "x\\pm1", "\\frac{1}{0}", "x+1", ""]
)
def test_evaluate_unsupported_returns_none(latex):
    assert evaluate(latex) is None  # 規格：無法解析或沒有結果就不顯示、不報錯


@needs_sympy
def test_all_polynomial_roots_are_shown():
    result = evaluate("x(x-1)(x-2)(x-3)(x-4)(x-5)(x-6)=0")
    assert result is not None
    assert set(result.latex.split(r",\ ")) == {f"x = {n}" for n in range(7)}


@needs_sympy
def test_to_sympy_raises_on_bad_input():
    assert evaluate("3!!!") is None
    with pytest.raises(ValueError):
        to_sympy("\\lim_{x\\rightarrow0}x")


# ---------------- palette ----------------
def test_palette_covers_vocab_and_templates_tokenize():
    palette = build_palette(REPO / "vocab.txt")
    vocab = {
        t.strip() for t in (REPO / "vocab.txt").read_text(encoding="utf-8").splitlines()
    } - SPECIAL_TOKENS
    seen = {tok for g in palette for it in g["items"] for tok in it["tokens"]}
    assert vocab <= seen  # 每個模型輸出得了的 token 都拿得到
    oov = {tok for g in palette for it in g["items"] if it.get("oov") for tok in it["tokens"]}
    assert oov == seen - vocab  # vocab 以外的都有標記
    assert all(g.get("toggle") for g in palette for it in g["items"] if it.get("oov"))
    assert all(g["group"] != "未分類" for g in palette)

    groups = {g["group"]: g for g in palette}
    for name, n_lower, n_upper in [("英文字母", 26, 26), ("希臘字母", 30, 24)]:
        g = groups[name]
        assert g["toggle"]
        cases = [it["case"] for it in g["items"]]
        assert (cases.count("lower"), cases.count("upper")) == (n_lower, n_upper)
    greek = {it["label"]: it for it in groups["希臘字母"]["items"]}
    assert greek["Γ"]["tokens"] == ["\\Gamma"] and greek["Γ"]["oov"]
    assert greek["Δ"]["tokens"] == ["\\Delta"] and "oov" not in greek["Δ"]
    assert greek["Α"]["tokens"] == ["A"]  # 大寫 Alpha 在 LaTeX 就是 A
    assert token_label("\\Omega") == "Ω"
    frac = next(it for g in palette for it in g["items"] if it["title"] == "分數")
    assert frac["tokens"] == ["\\frac", "{", "}", "{", "}"]
    assert token_label("\\alpha") == "α" and token_label("x") == "x"


# ---------------- 模型資料夾 ----------------
def test_scan_models_sorts_and_labels(tmp_path):
    from src.demo.models import describe, scan_models

    (tmp_path / "sub").mkdir()
    for name in [
        "c_crohme_ep3_exp40.00.pt",
        "d_crohme_ep16_exp74.43.pt",
        "sub/d_x_ep1_exp80.10.pt",
    ]:
        (tmp_path / name).write_bytes(b"x")
    (tmp_path / "notes.txt").write_text("not a model")
    (tmp_path / "custom.pt").write_bytes(b"x")
    entries = scan_models(tmp_path)
    assert [e.path.name for e in entries] == [
        "c_crohme_ep3_exp40.00.pt",
        "d_x_ep1_exp80.10.pt",  # 同模型依 val ExpRate 高→低
        "d_crohme_ep16_exp74.43.pt",
        "custom.pt",  # 不是標準檔名的放最後
    ]
    assert describe(tmp_path / "d_crohme_ep16_exp74.43.pt", tmp_path).startswith("D：TrOCR｜crohme")
    assert "sub/d_x_ep1_exp80.10.pt" in entries[1].label
    assert scan_models(tmp_path / "missing") == []


def test_model_index_limits_selection_to_root_and_subfolder(tmp_path):
    from src.demo.models import model_index

    root = (tmp_path / "models").resolve()
    (root / "run").mkdir(parents=True)
    (tmp_path / "outside.pt").touch()
    (root / "run/b_crohme-pt_ep68_exp79.19.pt").touch()
    (root / "run/b_mathwriting-clean_ep3_exp23.00.pt").touch()
    (root / "c_crohme-pt_ep35_exp81.90.pt").touch()
    (root / "last.pt").touch()
    (root / "other.txt").touch()
    entries = model_index(root)
    assert list(entries) == [
        "run/b_crohme-pt_ep68_exp79.19.pt",
        "run/b_mathwriting-clean_ep3_exp23.00.pt",
        "c_crohme-pt_ep35_exp81.90.pt",
        "last.pt",
    ]
    assert "｜crohme-pt｜ep68｜val 79.19%" in next(iter(entries.values())).label
    assert list(model_index(root, "run")) == list(entries)[:2]
    assert not model_index(root, "..")
    assert not model_index(root, str(tmp_path))
    assert entries.get(str(tmp_path / "outside.pt")) is None
    assert entries.get("../outside.pt") is None


def test_model_index_rechecks_links_after_rescan(tmp_path):
    from src.demo.models import model_index

    root = (tmp_path / "models").resolve()
    root.mkdir()
    outside = tmp_path / "other"
    outside.mkdir()
    (outside / "private.pt").touch()
    selected = root / "public.pt"
    selected.touch()
    assert "public.pt" in model_index(root)
    selected.unlink()
    try:
        selected.symlink_to(outside / "private.pt")
        (root / "alias").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("此平台無法建立符號連結")
    assert not model_index(root)
    assert not model_index(root, "alias")


def test_model_store_reloads_when_file_replaced(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from src.demo import models

    loads = []

    def fake_load(path, device="cpu"):
        loads.append(Path(path).read_bytes())
        return torch.nn.Linear(1, 1)

    monkeypatch.setattr(models, "load_model", fake_load)
    store = models.ModelStore(capacity=2)
    p = tmp_path / "d_crohme_ep1_exp1.00.pt"
    p.write_bytes(b"v1")
    first = store.get(p)
    assert store.get(p) is first and loads == [b"v1"]  # 快取
    p.write_bytes(b"version-2")  # 換掉同名檔案（大小、時間都變）
    os.utime(p, (time.time() + 5, time.time() + 5))
    second = store.get(p)
    assert second is not first and loads == [b"v1", b"version-2"]
    assert len(store._cache) == 1  # 舊版本被丟掉


def test_recognize_with_tiny_models():
    pytest.importorskip("transformers")
    torch = pytest.importorskip("torch")
    from src.demo.models import recognize, recognize_beams
    from tests.test_model_d import IMAGE, tiny_model

    img = image_from_raster(white_paper())
    d = tiny_model().eval()
    pred = recognize(d, img, beam_size=1, max_len=8)
    assert pred == " ".join(tokenize(normalize(pred)))
    for beam in (1, 5):  # 熱力圖要用獲選序列的原始 id（不含起始與結尾）
        pred, _, ids = recognize_beams(d, img, beam_size=beam, max_len=8)[0]
        raw = d.tokenizer.decode(ids)
        assert pred == " ".join(tokenize(normalize(raw))) and 2 not in ids

    class FakeAC(torch.nn.Module):  # A–C 的介面：generate(img, img_mask)
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))
            self.seen = None

        def generate(self, img, img_mask, beam_size=1, max_len=200):
            self.seen = (img.shape, img_mask.shape, float(img.max()))
            return ["x ^ { 2 }"]

    m = FakeAC()
    assert recognize(m, img) == "x ^ { 2 }"
    assert recognize_beams(m, img, beam_size=1) == [("x ^ { 2 }", None, None)]
    (b, c, h, w), (mb, mh, mw), peak = m.seen
    assert (b, c) == (1, 1) and h % 16 == 0 and w % 16 == 0 and (mh, mw) == (h, w)
    assert peak == pytest.approx(1.0)  # [0, 1]、白字
    assert IMAGE > 0


@pytest.mark.parametrize("name", ["a", "b", "c", "d"])
def test_recognize_beams_lists_every_candidate_best_first(name):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from src.data.dataset import collate, image_to_tensor
    from src.demo.models import recognize_beams
    from tests import test_attention_maps as tiny

    img = image_from_raster(white_paper())
    model = tiny.tiny_d() if name == "d" else tiny.small(name)
    beams = recognize_beams(model, img, beam_size=5, max_len=12)
    assert len(beams) == 5
    probs = [b.prob for b in beams]
    assert probs == sorted(probs, reverse=True) and 0 < probs[-1] and probs[0] <= 1
    if name == "d":
        assert len({tuple(b.ids) for b in beams}) == 5
        x, mask = model.transform(img).unsqueeze(0), torch.zeros(1, 1, 1, dtype=torch.bool)
    else:
        batch = collate([{"id": "", "latex": "", "img": image_to_tensor(img)}])
        x, mask = batch["img"], batch["img_mask"]
    assert model.generate(x, mask, beam_size=5, max_len=12) == [beams[0].latex]


def test_format_beams():
    pytest.importorskip("gradio")
    from src.demo.app import format_beams
    from src.demo.models import Candidate

    text = format_beams(
        [
            Candidate("x ^ 2", 0.981),
            Candidate("x ^ { 2 }", 0.9),
            Candidate("", 0.5),
            Candidate(r"\frac { x", 0.4),
        ]
    )
    first, second, third, broken = text.split("\n\n")
    assert first == "**1.**　$\\displaystyle x^{2}$　`x^{2}`　98.1%"
    assert second.endswith("90.0%（與第 1 名相同）") and "沒有輸出" in third
    assert "$" not in broken and r"`\frac{x`" in broken and "不完整" in broken
    assert "beam size 為 1" in format_beams([Candidate("x")])


def test_load_model_dispatches_by_config(tmp_path, monkeypatch):
    pytest.importorskip("transformers")
    from src.demo import models
    from src.train import checkpoint
    from tests.test_model_d import tiny_model

    d = tiny_model()
    path = tmp_path / "d_crohme_ep1_exp1.00.pt"
    checkpoint.save(
        {"model": d.state_dict(), "config": {"model": {"name": "d", "image_mode": "resize"}},
         "epoch": 1, "val": {}},
        path,
    )  # fmt: skip
    from src.models import model_d

    monkeypatch.setattr(model_d.TrOCRRecognizer, "from_config", classmethod(lambda cls, c: d))
    loaded = models.load_model(path)
    assert loaded is d and not loaded.training


# ---------------- app ----------------
def test_app_helpers_and_build(tmp_path):
    pytest.importorskip("gradio")
    pytest.importorskip("sympy")
    from src.demo import app

    latex, rendered, calc = app.show_results(["x", "^", "{", "2", "}", "-", "1"])
    assert latex == "x^{2}-1" and rendered == "$$x^{2}-1$$" and "因式分解" in calc
    assert app.show_results([]) == ("", "", "")
    v = json.loads(app.editor_value(["1", "+", "1"], "model"))
    assert v["tokens"] == ["1", "+", "1"] and v["origin"] == "model"
    demo = app.build_app(tmp_path)  # 空的模型資料夾也要能建起來
    assert demo is not None


def test_app_defaults_to_report_beam_size(tmp_path):
    gr = pytest.importorskip("gradio")
    from src.demo.app import build_app

    sliders = [b for b in build_app(tmp_path).blocks.values() if isinstance(b, gr.Slider)]
    assert [s.value for s in sliders] == [5]  # 報告主表用 beam 5


def test_recognize_and_compare_wait_in_one_queue(tmp_path):
    """同時跑會互搶 CPU，並排比較顯示的辨識時間就不準。"""
    pytest.importorskip("gradio")
    from src.demo import app

    fns = app.build_app(tmp_path).fns.values()
    assert [f.concurrency_id for f in fns].count("recognize") == 4  # 手寫、照片 × 辨識、比較


def test_main_prepares_sympy_before_the_first_recognition(tmp_path, monkeypatch):
    pytest.importorskip("gradio")
    import threading

    from src.demo import app

    asked = threading.Event()
    monkeypatch.setattr(app, "evaluate_with_timeout", lambda latex: asked.set())
    monkeypatch.setattr(app.gr.Blocks, "launch", lambda self, **kwargs: None)
    assert app.main(["--models", str(tmp_path)]) == 0
    assert asked.wait(5)


def test_heatmap_is_reset_and_never_mixes_model_versions(tmp_path, monkeypatch):
    pytest.importorskip("gradio")
    from src.demo import app

    path = tmp_path / "c_crohme_ep1_exp1.00.pt"
    path.write_bytes(b"v1")
    monkeypatch.setattr(app.ModelStore, "get", lambda self, p, *, int8=False: p.read_bytes())
    beams = [app.Candidate("x + 1", 0.9, [7, 8]), app.Candidate("x - 1", 0.8, [7, 9])]
    monkeypatch.setattr(app, "recognize_beams", lambda *a, **k: beams)
    monkeypatch.setattr(app, "heatmap_value", lambda model, img, *rest: [model, *rest])
    monkeypatch.setattr(app, "has_attention", lambda model: True, raising=False)
    demo = app.build_app(tmp_path)
    fns = list(demo.fns.values())
    heat = next(f for f in fns if f.name == "show_heatmap")
    run, run_photo = (f for f in fns if len(f.outputs) > 6)

    result = run.fn(white_paper(), ".", path.name, 5, False)
    values = dict(zip([o._id for o in run.outputs], result, strict=True))
    assert app.format_beams(beams) in result
    note = json.loads(values[heat.outputs[0]._id])  # 新結果出現時，舊熱力圖要先清掉
    assert note["items"] == [] and "計算" in note["note"]

    # 上一張還在算時又辨識一次：預設的 "once" 會略過新的這次，永久停在舊熱力圖
    heat_fns = [f for f in fns if f.name == "show_heatmap"]
    assert [f.trigger_mode for f in heat_fns] == ["always_last"] * 2

    last = values[heat.inputs[0]._id]
    assert heat.fn(last) == [b"v1", ["x", "+", "1"], [7, 8], note["seq"]]
    # 手寫與照片共用遞增的序號，前端才能丟掉晚到的舊圖
    photo = run_photo.fn(white_paper(), ".", path.name, 5, False)
    assert json.loads(photo[-1])["seq"] > note["seq"]

    mtime = path.stat().st_mtime_ns
    path.write_bytes(b"version-2")  # 檔案被換掉（連修改時間都一樣）：不能用新權重解釋舊答案
    os.utime(path, ns=(mtime, mtime))
    v = json.loads(heat.fn(last))
    assert "重新辨識" in v["note"] and v["seq"] == note["seq"]
    path.unlink()
    assert "重新辨識" in json.loads(heat.fn(last))["note"]

    def vanished(path):  # 檔案剛好在檢查的途中被刪掉
        raise FileNotFoundError(path)

    path.write_bytes(b"v1")
    monkeypatch.setattr(app.ModelStore, "version", staticmethod(vanished))
    assert "重新辨識" in json.loads(heat.fn(last))["note"]


def test_model_without_attention_never_says_it_is_computing(tmp_path, monkeypatch):
    pytest.importorskip("gradio")
    from src.data.vocab import Vocab
    from src.demo import app
    from src.models.model_a import GRURecognizer

    path = tmp_path / "a_crohme_ep1_exp1.00.pt"
    path.write_bytes(b"v1")
    model = GRURecognizer(Vocab.from_file(REPO / "vocab.txt"))
    monkeypatch.setattr(app.ModelStore, "get", lambda self, p, *, int8=False: model)
    monkeypatch.setattr(app, "recognize", lambda *a, **k: ("x + 1", None))
    run = next(f for f in app.build_app(tmp_path).fns.values() if len(f.outputs) > 6)
    note = json.loads(run.fn(white_paper(), ".", path.name, 5, False)[-1])["note"]
    assert note == app.NO_ATTENTION


def test_heatmap_reports_why_the_model_cannot_be_reloaded(tmp_path, monkeypatch):
    pytest.importorskip("gradio")
    from src.demo import app

    path = tmp_path / "d_crohme_ep1_exp1.00.pt"
    path.write_bytes(b"v1")
    show = next(f.fn for f in app.build_app(tmp_path).fns.values() if f.name == "show_heatmap")
    version = app.ModelStore.version(path)
    last = app.Recognition(path, version, False, None, ["x"], None, 1)
    for error in (OSError("連不到 Hugging Face"), RuntimeError("權重對不上")):

        def fail(self, p, *, int8=False, error=error):
            raise error

        monkeypatch.setattr(app.ModelStore, "get", fail)
        note = json.loads(show(last))["note"]
        assert str(error) in note and "重新辨識" not in note
