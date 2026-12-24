"""inventory_labels 用假的 InkML 測試。"""

from scripts.inventory_labels import (
    find_inkml,
    format_report,
    inventory,
    main,
    read_truth,
    strip_math_delimiters,
)
from src.data.vocab import SPECIAL_TOKENS, Vocab

# 仿 CROHME 2014 格式：有 namespace；traceGroup 內的單一符號標註也是 type="truth"，不可被讀到。
INKML = """<ink xmlns="http://www.w3.org/2003/InkML">
<annotation type="UI">sample</annotation>
<annotation type="truth">{truth}</annotation>
<annotationXML type="truth" encoding="Content-MathML"><math/></annotationXML>
<trace id="0">0 0, 1 1</trace>
<traceGroup xml:id="1">
  <annotation type="truth">From ITF</annotation>
  <traceGroup xml:id="2">
    <annotation type="truth">x</annotation><traceView traceDataRef="0"/>
  </traceGroup>
</traceGroup>
</ink>
"""


def make_dataset(root):
    root.mkdir()
    (root / "a.inkml").write_text(INKML.format(truth="$x^2$"), encoding="utf-8")
    (root / "b.inkml").write_text(INKML.format(truth=r"\frac{1}{2} \lt 1"), encoding="utf-8")
    sub = root / "sub"
    sub.mkdir()
    (sub / "c.inkml").write_text(INKML.format(truth=r"$\frac{1}{2$"), encoding="utf-8")
    (root / "broken.inkml").write_text("<ink><annotation", encoding="utf-8")
    (root / "empty.inkml").write_text("<ink><trace>0 0</trace></ink>", encoding="utf-8")
    (root / "notes.txt").write_text("not inkml", encoding="utf-8")
    return root


def test_read_truth_ignores_symbol_annotations(tmp_path):
    path = tmp_path / "a.inkml"
    path.write_text(INKML.format(truth="$a+b$"), encoding="utf-8")
    assert read_truth(path) == "$a+b$"


def test_strip_math_delimiters():
    assert strip_math_delimiters(" $x^2$ ") == ("x^2", True)
    assert strip_math_delimiters("$$x$$") == ("x", True)
    assert strip_math_delimiters("x^2") == ("x^2", False)
    assert strip_math_delimiters("$") == ("$", False)


def test_find_inkml_recurses(tmp_path):
    root = make_dataset(tmp_path / "train")
    names = [p.name for p in find_inkml(root)]
    assert names == ["a.inkml", "b.inkml", "broken.inkml", "empty.inkml", "c.inkml"]


def test_inventory_counts(tmp_path):
    root = make_dataset(tmp_path / "train")
    report = inventory("train", find_inkml(root))
    assert report.n_files == 5
    assert len(report.xml_errors) == 1
    assert report.missing_truth == ["empty.inkml"]
    assert report.n_dollar == 2
    assert report.raw_commands[r"\frac"] == 2 and report.raw_commands[r"\lt"] == 1
    assert [s for s, _, _ in report.strict_failures] == ["c"]
    assert report.token_counts["<"] == 1 and r"\lt" not in report.token_counts
    assert report.token_samples["{"] == 3
    assert report.lengths == {"a": 5, "b": 9, "c": 6}


def test_format_report_lists_oov_and_long_samples(tmp_path):
    root = make_dataset(tmp_path / "train")
    report = inventory("train", find_inkml(root))
    vocab = Vocab([*SPECIAL_TOKENS, "x", "^", "{", "}", "2", "1", r"\frac"])
    text = format_report(report, vocab=vocab, max_len=8)
    assert "XML 解析失敗 1" in text
    assert "<: 1 次，例如 b" in text
    assert "放不進 max_len=8（含 <eos>）：['b']" in text


def test_main(tmp_path, capsys):
    root = make_dataset(tmp_path / "train")
    vocab_path = tmp_path / "vocab.txt"
    Vocab([*SPECIAL_TOKENS, "x"]).save(vocab_path)
    assert main([str(root), "--vocab", str(vocab_path)]) == 0
    out = capsys.readouterr().out
    assert f"===== {root} =====" in out
    assert "vocab 以外的 token" in out


def test_main_missing_path(tmp_path, capsys):
    empty = tmp_path / "none"
    empty.mkdir()
    assert main([str(empty)]) == 1
    assert "找不到 InkML" in capsys.readouterr().err
