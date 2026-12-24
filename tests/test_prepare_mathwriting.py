"""MathWriting → 預訓練資料（scripts/prepare_mathwriting.py）。純 Python，不需要 torch。"""

import io
import tarfile
from pathlib import Path

import pytest

from scripts.prepare_mathwriting import (
    filter_label,
    iter_tgz,
    load_vocab_tokens,
    main,
    parse_mathwriting_inkml,
    recover_label,
)
from src.data.inkml import load_ink_file

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def vocab():
    return load_vocab_tokens(REPO_ROOT / "vocab.txt")


def mw_inkml(sample_id: str, label: str | None, normalized: str | None, with_ink=True) -> bytes:
    notes = []
    if label is not None:
        notes.append(f'<annotation type="label">{label}</annotation>')
    notes.append('<annotation type="splitTagOriginal">train</annotation>')
    notes.append(f'<annotation type="sampleId">{sample_id}</annotation>')
    if normalized is not None:
        notes.append(f'<annotation type="normalizedLabel">{normalized}</annotation>')
    traces = (
        '<trace id="0">10.5 20.0 0.0,30.0 40.0 12.0,50.0 20.0 20.0</trace>'
        '<trace id="1">60 20 30,80 40 40</trace>'
        if with_ink
        else ""
    )
    xml = (
        '<ink xmlns="http://www.w3.org/2003/InkML">'
        + "".join(notes)
        + '<traceFormat><channel name="X" type="decimal"/><channel name="Y" type="decimal"/>'
        + '<channel name="T" type="decimal" units="ms"/></traceFormat>'
        + traces
        + "</ink>"
    )
    return xml.encode("utf-8")


def test_parse_mathwriting_inkml():
    s = parse_mathwriting_inkml(mw_inkml("00ab", "x^2", "x^{2}"))
    assert s.id == "00ab" and s.label == "x^2" and s.normalized_label == "x^{2}"
    assert s.ink == [[(10.5, 20.0), (30.0, 40.0), (50.0, 20.0)], [(60.0, 20.0), (80.0, 40.0)]]
    assert parse_mathwriting_inkml(mw_inkml("", None, None), "fallback").id == "fallback"


@pytest.mark.parametrize(
    ("label", "normalized", "expected"),
    [
        ("x^2", "x^{2}", ("x^{2}", "kept")),
        ("{x}^2", "{x}^{2}", ("x^{2}", "kept")),  # 移除冗餘括號
        ("asin", "asin", ("asin", "kept")),  # 夾在字母中間的 sin 不算函數名
        (None, None, (None, "no_label")),
        ("\\frac{1}", "\\frac{1}", (None, "strict")),
        ("\\vartheta", "\\vartheta", (None, "vocab")),  # vocab 外的 token
        ("Q", "Q", (None, "vocab")),
        ("\\log x", "log x", (None, "func_command")),  # normalizedLabel 把 \log 寫成 log
        ("\\mathrm{lim}_{n}", "lim_{n}", (None, "func_command")),
        ("sin x", "sin x", (None, "func_bare")),
        ("2sin", "2sin", (None, "func_bare")),
        ("1+\\ldots+n", "1+...+n", (None, "ellipsis")),
        ("1+\\cdots+n", "1+\\cdot\\cdot\\cdot+n", (None, "ellipsis")),
        ("1" * 200, "1" * 200, (None, "long")),
    ],
)
def test_filter_label(vocab, label, normalized, expected):
    assert filter_label(label, normalized, vocab) == expected


def make_tgz(path: Path, files: dict[str, bytes]) -> Path:
    with tarfile.open(path, "w:gz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return path


def test_iter_tgz_only_reads_requested_split(tmp_path):
    tgz = make_tgz(
        tmp_path / "mw.tgz",
        {
            "mathwriting-2024/train/a.inkml": b"<a/>",
            "mathwriting-2024/valid/b.inkml": b"<b/>",
            "mathwriting-2024/train/readme.txt": b"x",
            "mathwriting-2024/train/c.inkml": b"<c/>",
        },
    )
    names = [n for n, _ in iter_tgz(tgz, "train")]
    assert names == ["mathwriting-2024/train/a.inkml", "mathwriting-2024/train/c.inkml"]
    assert len(list(iter_tgz(tgz, "train", limit=1))) == 1


def test_main_end_to_end(tmp_path, capsys):
    tgz = make_tgz(
        tmp_path / "mw.tgz",
        {
            "mw/train/bb.inkml": mw_inkml("bb", "x^2", "x^{2}"),
            "mw/train/aa.inkml": mw_inkml("aa", "\\frac{a}{b}", "\\frac{a}{b}"),
            "mw/train/cc.inkml": mw_inkml("cc", "\\log x", "log x"),  # 寫法衝突
            "mw/train/dd.inkml": mw_inkml("dd", "Q", "Q"),  # vocab 外
            "mw/train/ee.inkml": mw_inkml("ee", "y", "y", with_ink=False),  # 沒有筆跡
            "mw/train/ff.inkml": b"<ink",  # XML 壞掉
            "mw/valid/gg.inkml": mw_inkml("gg", "z", "z"),  # 不處理 valid
        },
    )
    out = tmp_path / "out"
    assert main(["--tgz", str(tgz), "--out", str(out), "--workers", "1"]) == 0
    rows = (out / "train.tsv").read_text("utf-8").splitlines()
    assert rows == ["aa\t\\frac{a}{b}", "bb\tx^{2}"]  # 依 id 排序
    inks = load_ink_file(out / "train_ink.jsonl.gz")
    assert list(inks) == ["aa", "bb"]
    assert (out / "train" / "aa.png").exists() and (out / "train" / "bb.png").exists()
    report = capsys.readouterr().out
    assert "InkML：6 筆" in report and "保留：2 筆" in report
    assert "函數指令 1" in report and "vocab 外 1" in report and "沒有筆跡 1" in report

    # 輸出已存在時拒絕覆寫；--no-png 不寫影像
    assert main(["--tgz", str(tgz), "--out", str(out), "--workers", "1"]) == 1
    out2 = tmp_path / "out2"
    assert main(["--tgz", str(tgz), "--out", str(out2), "--workers", "1", "--no-png"]) == 0
    assert not (out2 / "train").exists()


def test_recover_label(vocab):
    assert recover_label("\\log x", vocab) == "\\log x"
    assert recover_label("a_1+\\ldots+a_n", vocab) == "a_{1}+\\ldots+a_{n}"
    assert recover_label("{x}^2", vocab) == "x^{2}"  # 同樣移除冗餘括號
    assert recover_label(None, vocab) is None
    assert recover_label("\\frac{a}", vocab) is None  # strict 失敗
    assert recover_label("Q", vocab) is None  # vocab 外
    assert recover_label("x+" * 100 + "x", vocab) is None  # 超過 199 token


def test_main_mwpt2_options(tmp_path, capsys):
    tgz = make_tgz(
        tmp_path / "mw.tgz",
        {
            "mw/train/aa.inkml": mw_inkml("aa", "x^2", "x^{2}"),
            "mw/train/cc.inkml": mw_inkml("cc", "\\log x", "log x"),  # 寫法衝突 → 救回
            "mw/train/dd.inkml": mw_inkml("dd", "\\sin Q", "sin x"),  # 救回後仍在 vocab 外
            "mw/valid/gg.inkml": mw_inkml("gg", "z", "z"),
            "mw/synthetic/hh.inkml": mw_inkml("hh", "a+b", "a+b"),  # 與開發集相同 → 剔除
            "mw/symbols/ss.inkml": mw_inkml("ss", "y", "y"),  # 不在 SPLITS
        },
    )
    dev = tmp_path / "val.tsv"
    dev.write_text("d1\ta+b\n", encoding="utf-8")
    out = tmp_path / "out"
    args = ["--tgz", str(tgz), "--out", str(out), "--workers", "1", "--no-png"]
    extra = [
        "--splits",
        "train",
        "valid",
        "synthetic",
        "--recover-label",
        "--exclude-tsv",
        str(dev),
    ]
    assert main([*args, *extra]) == 0
    rows = (out / "train.tsv").read_text("utf-8").splitlines()
    assert rows == ["aa\tx^{2}", "cc\t\\log x", "gg\tz"]
    assert list(load_ink_file(out / "train_ink.jsonl.gz")) == ["aa", "cc", "gg"]
    report = capsys.readouterr().out
    assert "InkML：5 筆｜split：train、valid、synthetic" in report and "參考" not in report
    assert "用原始 label 救回：1 筆（其餘 1 筆剔除）" in report
    assert "剔除 1 筆" in report and "train 2、valid 1、synthetic 0" in report
    assert "保留：3 筆，3 種式子" in report

    # 沒有救回時，衝突樣本照舊剔除；找不到排除清單時報錯
    out2 = tmp_path / "out2"
    assert main([*args[:3], str(out2), *args[4:], "--splits", "train"]) == 0
    assert (out2 / "train.tsv").read_text("utf-8").splitlines() == ["aa\tx^{2}"]
    out3 = tmp_path / "out3"
    missing = ["--exclude-tsv", str(tmp_path / "nope.tsv")]
    assert main([*args[:3], str(out3), *args[4:], *missing]) == 1
