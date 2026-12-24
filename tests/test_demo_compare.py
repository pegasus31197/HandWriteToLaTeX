"""Demo 的並排比較（src/demo/compare.py）與 app 上的比較流程。"""

from dataclasses import dataclass
from pathlib import Path

import pytest

from src.demo.compare import (
    MAX_COMPARE,
    CompareRow,
    coverage,
    default_selection,
    explain_error,
    format_rows,
    model_letter,
    run_compare,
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


def test_format_rows():
    rows = [
        CompareRow("a_x_ep1_exp1.00.pt", "A：GRU", error="模型 A 還沒在 registry 註冊"),
        CompareRow("b_x_ep1_exp1.00.pt", "B：GRU + attention", "x^{2}", 2000, 120),
        CompareRow("c_x_ep1_exp1.00.pt", "C：Transformer", "x^{2}", 10, 80),
        CompareRow("d_x_ep1_exp1.00.pt", "D：TrOCR", "", 0, 300),
    ]
    md = format_rows(rows, beam_size=1, device="cpu")
    assert md.startswith("3 / 4 個模型完成（cpu，beam 1），共 2 種不同的輸出")
    assert "⚠️ 略過：模型 A 還沒在 registry 註冊" in md
    assert "辨識 120 ms，載入 2.0 s\n\n$$x^{2}$$\n\n`x^{2}`" in md
    assert "辨識 80 ms，與 B 相同" in md  # 載入時間 < 50 ms 不顯示
    assert "沒有輸出任何 token" in md
    assert format_rows([], beam_size=1, device="cpu") == "沒有選任何模型。"
    same = format_rows(rows[1:3], beam_size=5, device="cuda")
    assert same.startswith("2 / 2 個模型完成（cuda，beam 5），輸出全部相同")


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


def test_app_compare_flow(tmp_path):
    pytest.importorskip("gradio")
    from src.demo import app

    demo = app.build_app(tmp_path)  # 空的模型資料夾也要能建起來（比較清單是空的）
    assert demo is not None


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
