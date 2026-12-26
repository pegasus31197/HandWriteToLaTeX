"""Demo 的並排比較（src/demo/compare.py）與 app 上的比較流程。"""

import json
from dataclasses import dataclass
from pathlib import Path

import pytest

from src.data.normalize import normalize, tokenize
from src.demo.compare import (
    MAX_COMPARE,
    CompareRow,
    best_model,
    coverage,
    default_selection,
    explain_error,
    model_letter,
    run_compare,
)
from src.demo.compare_view import (
    compare_view,
    highlight,
    mark_differences,
    short_names,
    waiting_view,
)


@dataclass(frozen=True)
class Entry:  # 與 src.demo.models.ModelEntry 相同的欄位，測試不必 import torch
    path: Path
    label: str


def make_index(names: list[str]) -> dict[str, Entry]:
    return {n: Entry(Path("/m") / n, n) for n in names}


def test_model_letter():
    assert model_letter("run/b_crohme-pt_ep68_exp79.19.pt") == "b"
    assert model_letter("d_crohme_ep16_exp74.43.pt") == "d"
    assert model_letter("last.pt") is None
    assert model_letter("c_crohme.pt") is None


def test_default_selection_takes_best_per_model_in_order():
    # model_index 已依模型代號、val 高→低排序
    index = make_index(
        [
            "run/b_crohme_ep68_exp79.19.pt",
            "b_crohme_ep3_exp20.00.pt",
            "c_crohme-pt_ep35_exp81.90.pt",
            "d_crohme_ep16_exp74.43.pt",
            "last.pt",
        ]
    )
    assert default_selection(index) == [
        "run/b_crohme_ep68_exp79.19.pt",
        "c_crohme-pt_ep35_exp81.90.pt",
        "d_crohme_ep16_exp74.43.pt",
    ]
    assert default_selection({}) == []


def test_coverage_marks_missing_models():
    text = coverage(make_index(["b_x_ep1_exp1.00.pt", "b_y_ep2_exp2.00.pt", "last.pt"]))
    assert (
        text
        == "A ✗ 沒有 checkpoint｜B ✓ 2 個｜C ✗ 沒有 checkpoint｜D ✗ 沒有 checkpoint｜其他檔名 1 個"
    )


def test_explain_error_messages():
    p = "a_crohme_ep1_exp1.00.pt"
    assert "模型 A 還沒在 `src/train/registry.py` 註冊" in explain_error(
        ValueError("未知的模型 'a'；目前有：b, c"), p
    )
    missing = ModuleNotFoundError("No module named 'transformers'", name="transformers")
    assert "`transformers`" in explain_error(missing, "d_x_ep1_exp1.00.pt")
    assert "共用訓練框架" in explain_error(
        ValueError("x.pt 不是這個訓練框架存的 checkpoint（format 1）"), "last.pt"
    )
    assert "重新掃描" in explain_error(FileNotFoundError("gone"), p)
    assert "結構對不上" in explain_error(RuntimeError("Error(s) in loading state_dict for X"), p)
    long = explain_error(OSError("x" * 500), p)
    assert long.startswith("載入或辨識失敗：OSError") and len(long) < 200


class FakeStore:
    def __init__(self, fail: dict[str, Exception]):
        self.fail = fail
        self.calls = []

    def get(self, path, *, int8=False):
        self.calls.append((Path(path).name, int8))
        if Path(path).name in self.fail:
            raise self.fail[Path(path).name]
        return Path(path).name


def test_run_compare_skips_broken_models_and_keeps_others():
    index = make_index(
        [
            "a_crohme_ep1_exp1.00.pt",
            "b_crohme_ep1_exp1.00.pt",
            "c_crohme_ep1_exp1.00.pt",
            "d_crohme_ep1_exp1.00.pt",
        ]
    )
    store = FakeStore({"a_crohme_ep1_exp1.00.pt": ValueError("未知的模型 'a'")})
    preds = {
        "b_crohme_ep1_exp1.00.pt": "x ^ 2",
        "c_crohme_ep1_exp1.00.pt": "x ^ { 2 }",
        "d_crohme_ep1_exp1.00.pt": "boom",
    }

    def recognize(model, img, *, beam_size):
        assert img == "IMG" and beam_size == 3
        if preds[model] == "boom":
            raise RuntimeError("CUDA out of memory")
        return preds[model]

    ticks = iter(range(100))
    rows = run_compare(
        store,
        index.items(),
        "IMG",
        beam_size=3,
        recognize_fn=recognize,
        int8=True,
        clock=lambda: next(ticks) / 10,  # 每次 +100 ms
    )
    assert [r.error == "" for r in rows] == [False, True, True, False]
    assert "註冊" in rows[0].error and "CUDA out of memory" in rows[3].error
    assert rows[1].latex == rows[2].latex == "x^{2}"  # 都經過 normalize
    assert rows[1].load_ms == pytest.approx(100) and rows[1].infer_ms == pytest.approx(100)
    assert all(int8 for _, int8 in store.calls)


def test_best_model_is_the_highest_val_not_the_first():
    names = ["a_x_ep1_exp61.99.pt", "c_x-pt_ep35_exp81.90.pt", "d_x_ep1_exp74.43.pt", "last.pt"]
    assert best_model(make_index(names)) == "c_x-pt_ep35_exp81.90.pt"
    assert best_model(make_index(["last.pt"])) == "last.pt"
    assert best_model({}) is None


def marks(*answers: str) -> list[str]:
    """每個答案裡被標出的 token：+ 是寫法不同，- 是少掉的。"""
    sign = {"extra": "+", "missing": "-"}
    diffs = mark_differences([tokenize(a) for a in answers])
    for diff, answer in zip(diffs, answers, strict=True):  # 去掉 missing 就是原本的答案
        assert [t for kind, t in diff if kind != "missing"] == tokenize(answer)
    return ["".join(sign[k] + t for k, t in d if k != "same") for d in diffs]


def test_mark_differences_votes_symbol_by_symbol():
    assert marks("x+1", "x+1", "x+7", "x+1") == ["", "", "+7-1", ""]
    # 四個答案都不一樣，仍然能標出 D 的 b；最後一個符號沒有多數，不標
    assert marks("x+6=5", "x+6=c", "x+6=C", "x+b=0") == ["", "", "", "+b-6"]
    assert marks("x+1", "x+1", "x") == ["", "", "-+-1"]
    assert marks("x", "x", "x+1") == ["", "", "+++1"]
    # 2 比 2、或只有兩個模型：沒有超過一半，不能說誰和多數不同
    assert marks("a", "a", "b", "b") == ["", "", "", ""]
    assert marks("a", "b") == ["", ""]
    assert marks("a") == [""]
    assert mark_differences([]) == []


def test_highlight_keeps_latex_valid():
    colored = highlight(
        [("extra", "\\frac"), ("same", "{"), ("extra", "7"), ("same", "}"), ("same", "{"),
         ("missing", "2"), ("extra", "\\sum"), ("same", "_"), ("same", "{"), ("same", "i"),
         ("same", "}"), ("same", "}")]
    )  # fmt: skip
    # 結構符號不上色；\sum 用 \mathop 包住，上下標才會留在正上、正下方
    assert colored == (
        "\\frac { \\textcolor{#f2b544}{7} } { \\mathop{\\textcolor{#f2b544}{\\sum}} _ { i } }"
    )
    normalize(colored, strict=True)


def test_compare_view():
    rows = [
        CompareRow("a_x_ep1_exp1.00.pt", "A：GRU", "x^{7}<y", 0, 120),
        CompareRow("b_x_ep1_exp1.00.pt", "B：GRU + attention", "x^{2}<y", 0, 80),
        CompareRow("c_x_ep1_exp1.00.pt", "C：Transformer", "x^{2}<y", 0, 90),
        CompareRow("d_x_ep1_exp1.00.pt", "D：TrOCR", error="缺少套件 <x>"),
    ]
    view = compare_view(rows, active="b_x_ep1_exp1.00.pt")
    a, b, c, d = view.split('<div class="cmp-row ')[1:]
    assert "與多數不同" in a and "<mark>7</mark><del>2</del>" in a and "120 ms" in a
    assert "$$x^{2}&lt;y$$" in b and b.startswith("is-active") and "與多數不同" not in b
    assert not c.startswith("is-active")
    assert "略過：缺少套件 &lt;x&gt;" in d
    assert "是與多數模型不同的符號" in view and "\n\n" not in view  # 空行會結束 HTML 區塊

    assert "2 個模型的答案都相同" in compare_view(rows[1:3])
    assert "沒有哪一種寫法占多數" in compare_view(rows[:2])
    empty = compare_view([CompareRow("a_x_ep1_exp1.00.pt", "A")])
    assert "沒有輸出任何符號" in empty
    silent = [rows[1], CompareRow("a_x_ep1_exp1.00.pt", "A"), rows[2]]
    assert "2 個模型的答案都相同，另外 1 個沒有輸出" in compare_view(silent)
    missing = explain_error(ModuleNotFoundError("x", name="transformers"), "d_x.pt")
    skipped = compare_view([CompareRow("d_x_ep1_exp1.00.pt", "D", error=missing)])
    assert "缺少套件 <code>transformers</code>" in skipped and "`" not in skipped
    broken = compare_view([CompareRow("a_x_ep1_exp1.00.pt", "A", "\\frac{1}")])
    assert "$$" not in broken and "\\frac{1}" in broken  # 不完整的 LaTeX 只顯示原始碼


def test_font_size_follows_the_longest_and_tallest_answer():
    def size(*answers: str) -> str:
        rows = [
            CompareRow(f"{k}_x_ep1_exp1.00.pt", k, a) for k, a in zip("abcd", answers, strict=False)
        ]
        return compare_view(rows).split('<div class="cmp ', 1)[1].split('"', 1)[0].strip()

    assert size("x+1", "x") == ""
    assert size("x+1", "x+1+2+3+4+5+6+7") == "is-medium"  # 每列同字級，由最長的決定
    assert size("x+1", "\\frac{1}{2}") == "is-tall"  # 分數、總和會讓整列變高
    assert size("x+" * 14 + "x", "\\sum_{i}i") == "is-long is-tall"


def test_waiting_view_fills_in_order():
    keys = ["a_x_ep1_exp1.00.pt", "b_x_ep1_exp1.00.pt"]
    assert waiting_view(keys).count("is-waiting") == 2
    half = waiting_view(keys, [CompareRow(keys[0], "A", "x")], busy=True)
    assert half.count("is-waiting") == 1 and half.index("$$x$$") < half.index("is-waiting")
    assert "辨識中" in half
    assert "找不到模型" in waiting_view([])


def test_short_names_tell_two_checkpoints_apart():
    keys = ["b_crohme_ep1_exp1.00.pt", "x/c_crohme-pt_ep1_exp2.00.pt", "c_crohme_ep1_exp1.00.pt"]
    assert list(short_names(keys).values()) == ["B", "C1", "C2"]
    view = waiting_view(keys)
    assert "Transformer crohme-pt ep1<" in view and "Transformer crohme ep1<" in view
    # 訓練方式相同時靠 epoch 分辨；不照規格命名時直接顯示檔名
    view = waiting_view(["c_crohme-pt_ep35_exp1.00.pt", "c_mwft_ep38_exp1.00.pt"])
    assert "crohme-pt ep35<" in view and "mwft ep38<" in view
    assert ">c_old<" in waiting_view(["c_old.pt", "c_crohme_ep1_exp1.00.pt"])


def test_compare_with_real_checkpoints(tmp_path):
    """真的存兩個 checkpoint：C 能跑；A 的名稱不在 registry 時只略過 A。"""
    torch = pytest.importorskip("torch")
    from src.data.preprocess import image_from_raster
    from src.data.vocab import Vocab
    from src.demo.models import ModelStore, model_index, recognize
    from src.models.model_c import TransformerRecognizer
    from src.train import checkpoint
    from src.train.registry import MODEL_BUILDERS
    from tests.test_demo import white_paper

    torch.manual_seed(0)
    small = {"d_model": 32, "nhead": 4, "num_layers": 1, "dim_feedforward": 64, "dropout": 0.0}
    vocab = Vocab.from_file(Path(__file__).resolve().parents[1] / "vocab.txt")
    c = TransformerRecognizer.from_config({"name": "c", **small}, vocab)
    cfg = {"model": {"name": "c", **small}}
    checkpoint.save({"model": c.state_dict(), "config": cfg, "epoch": 1, "val": {}},
                    tmp_path / "c_crohme_ep1_exp1.00.pt")  # fmt: skip
    if "a" not in MODEL_BUILDERS:
        checkpoint.save({"model": {}, "config": {"model": {"name": "a"}}, "epoch": 1, "val": {}},
                        tmp_path / "a_crohme_ep1_exp1.00.pt")  # fmt: skip
    (tmp_path / "broken.pt").write_bytes(b"not a checkpoint")

    index = model_index(tmp_path.resolve())
    keys = default_selection(index) + ["broken.pt"]
    img = image_from_raster(white_paper())
    store = ModelStore(capacity=MAX_COMPARE)
    rows = run_compare(
        store, [(k, index[k]) for k in keys], img, beam_size=1, recognize_fn=recognize
    )
    by_key = {r.key: r for r in rows}
    assert by_key["c_crohme_ep1_exp1.00.pt"].error == ""
    assert by_key["broken.pt"].error
    if "a" not in MODEL_BUILDERS:
        assert "註冊" in by_key["a_crohme_ep1_exp1.00.pt"].error


def test_app_compare_flow(tmp_path, monkeypatch):
    pytest.importorskip("gradio")
    from src.demo import app
    from tests.test_demo import white_paper

    assert app.build_app(tmp_path) is not None  # 空的模型資料夾也要能建起來（比較清單是空的）

    names = {k: f"{k}_crohme_ep1_exp1.00.pt" for k in "abcd"}
    for name in names.values():
        (tmp_path / name).write_bytes(b"x")
    answers = {"a": "x + 7", "b": "x + 1", "c": "x + 1"}

    def get(self, path, *, int8=False):
        if path.name == names["d"]:
            raise RuntimeError("壞掉的模型")
        return path.name[0]

    monkeypatch.setattr(app.ModelStore, "get", get)
    monkeypatch.setattr(app, "has_attention", lambda model: model != "a")
    monkeypatch.setattr(
        app, "recognize_beams", lambda model, *a, **k: [app.Candidate(answers[model], 0.9)]
    )
    fns = list(app.build_app(tmp_path).fns.values())
    compare = next(f for f in fns if f.name == "compare_sketch")
    show = next(f for f in fns if f.name == "show")
    at = {name: i for i, name in enumerate(["pre", "editor", "latex"])}

    # 勾選順序顛倒，結果仍然照 A → D 一個一個出現
    steps = list(compare.fn(white_paper(), ".", [names[k] for k in "dcba"], 5, False))
    assert len(steps) == 1 + 4 + 1
    tables = [next(v for v in s if isinstance(v, str) and 'class="cmp ' in v) for s in steps]
    assert [t.count("is-waiting") for t in tables] == [4, 3, 2, 1, 0, 0]
    # 新的一輪開始就清掉上一張的熱力圖，之後不再動它，直到全部做完
    assert json.loads(steps[0][-1]) == json.loads(steps[0][-1]) | {"note": "辨識中…", "items": []}
    assert not any(isinstance(s[-1], str) for s in steps[1:-1])
    # 辨識期間不能切回上一張的結果，做完才能選
    locks = [
        [v["interactive"] for v in s if isinstance(v, dict) and "interactive" in v] for s in steps
    ]
    assert locks == [[False], [], [], [], [], [True]]
    done = tables[-1]
    assert done.index("<b>A</b>") < done.index("<b>B</b>") < done.index("<b>D</b>")
    assert "壞掉的模型" in done and "<mark>7</mark>" in done
    # 先看第一個有熱力圖的 B；壞掉的 D 不能選
    assert steps[-1][at["latex"]] == "x+1"
    session = next(v for v in steps[-1] if isinstance(v, app.Session))
    assert list(session.answers) == [names[k] for k in "abc"]

    # 切到 A：整個畫面一起換，不用重新辨識
    monkeypatch.setattr(app, "recognize_beams", None)
    picked = show.fn(session, names["a"])
    assert picked[at["latex"] - 1] == "x+7"
    assert json.loads(picked[-1])["note"] == app.NO_ATTENTION


def test_single_model_file_removed_after_scan(tmp_path, monkeypatch):
    gr = pytest.importorskip("gradio")
    from src.demo import app
    from tests.test_demo import white_paper

    path = tmp_path / "c_crohme_ep1_exp1.00.pt"
    path.write_bytes(b"x")

    def gone(self, path):
        raise FileNotFoundError(path)

    monkeypatch.setattr(app.ModelStore, "version", gone)
    fns = list(app.build_app(tmp_path).fns.values())
    run = next(f for f in fns if len(f.outputs) > 6)
    with pytest.raises(gr.Error, match="重新掃描"):
        run.fn(white_paper(), ".", path.name, 5, False)


def test_sympy_worker_times_out_without_blocking():
    """9^{9^{9}} 的大整數運算不釋放 GIL：要在子行程跑，逾時後結束子行程，之後還能繼續用。"""
    pytest.importorskip("sympy")
    import time

    from src.demo.sympy_worker import SympyWorker

    worker = SympyWorker("src.demo.sympy_eval:evaluate")
    try:
        r = worker.evaluate("x^{2}-1", timeout=30)  # 第一次：等子行程啟動
        assert r is not None and r.text == "因式分解"
        t0 = time.perf_counter()
        assert worker.evaluate("9^{9^{9}}", timeout=0.5) is None
        assert time.perf_counter() - t0 < 5
        r = worker.evaluate("1+1", timeout=30)  # 子行程被結束後自動重新啟動
        assert r is not None and r.latex == "2"
    finally:
        worker.close()
