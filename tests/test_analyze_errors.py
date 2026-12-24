import random

import pytest

from scripts.analyze_errors import (
    Sample,
    align,
    analyze,
    compare,
    format_compare,
    format_report,
    main,
    mcnemar_p,
    read_predictions,
    skeleton,
)
from src.eval.metrics import edit_distance


def test_align_matches_edit_distance():
    rng = random.Random(0)
    alphabet = ["x", "y", "^", "{", "}", "2"]
    for _ in range(300):
        a = [rng.choice(alphabet) for _ in range(rng.randint(0, 8))]
        b = [rng.choice(alphabet) for _ in range(rng.randint(0, 8))]
        ops = align(a, b)
        assert sum(op != "=" for op, _, _ in ops) == edit_distance(a, b)
        assert [r for _, r, _ in ops if r is not None] == a
        assert [p for _, _, p in ops if p is not None] == b


def test_align_ops():
    assert align(["x", "^", "2"], ["x", "^", "z"]) == [
        ("=", "x", "x"),
        ("=", "^", "^"),
        ("s", "2", "z"),
    ]
    assert align(["a", "b"], ["a"]) == [("=", "a", "a"), ("d", "b", None)]
    assert align(["a"], ["a", "b"]) == [("=", "a", "a"), ("i", None, "b")]


def test_skeleton():
    assert skeleton(["x", "^", "{", "2", "}"]) == ["·", "^", "{", "·", "}"]
    assert skeleton(["\\begin{matrix}", "a", "&", "b", "\\end{matrix}"])[0] == "\\begin{matrix}"


def test_mcnemar_p():
    assert mcnemar_p(0, 0) == 1.0
    assert mcnemar_p(5, 5) == 1.0
    assert mcnemar_p(0, 10) == pytest.approx(2 / 1024)
    assert mcnemar_p(10, 0) == mcnemar_p(0, 10)


SAMPLES = [
    ("a", "x^{2}", "x^{2}"),
    ("b", "x^{2}", "x^{z}"),  # 只有符號錯
    ("c", "\\frac{1}{2}", "12"),  # 結構錯
    ("d", "\\sin x", "\\sin x"),
    ("e", "a+b", ""),
]


def write_tsv(path, rows):
    path.write_text("".join("\t".join(r) + "\n" for r in rows), encoding="utf-8")
    return path


def test_analyze_and_report(tmp_path):
    samples = read_predictions(write_tsv(tmp_path / "p.tsv", SAMPLES))
    assert [s.correct for s in samples] == [True, False, False, True, False]
    r = analyze(samples, min_count=1)
    assert r["n_wrong"] == 3 and r["symbol_only"] == 1
    assert r["ed_hist"]["1"] == 1 and r["ed_hist"]["3–5"] == 2
    assert r["extra_tail"] == 0 and r["early_stop"] == 1  # "a+b" → ""
    assert (("2", "z"), 1) in r["subs"]
    assert dict(r["dels"])["+"] == 1
    by = {b["name"]: b for b in r["by_structure"]}
    assert by["分數 \\frac"]["n"] == 1 and by["分數 \\frac"]["exp_rate"] == 0
    assert by["上標 ^"]["n"] == 2 and by["上標 ^"]["exp_rate"] == 0.5
    assert by["沒有上述結構"]["n"] == 1
    text = format_report(r)
    assert "ExpRate 40.00%" in text and "2 → z" in text and "  b\n" in text


def test_read_predictions_errors(tmp_path):
    (tmp_path / "bad.tsv").write_text("a\tb\tc\td\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_predictions(tmp_path / "bad.tsv")
    (tmp_path / "empty.tsv").write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        read_predictions(tmp_path / "empty.tsv")
    (tmp_path / "two.tsv").write_text("a\tx\n", encoding="utf-8")
    assert read_predictions(tmp_path / "two.tsv")[0].pred == ""


def test_compare(tmp_path, capsys):
    a = write_tsv(tmp_path / "a.tsv", SAMPLES)
    better = [(i, r, r) for i, r, _ in SAMPLES]
    b = write_tsv(tmp_path / "b.tsv", better)
    c = compare(read_predictions(a), read_predictions(b))
    assert (c["both"], c["only_a"], c["only_b"], c["neither"]) == (2, 0, 3, 0)
    assert c["p"] == pytest.approx(0.25)
    assert "只有 B 對" in format_compare(c, "a", "b")
    with pytest.raises(ValueError):
        compare(read_predictions(a), [Sample("zz", "x", "x")])
    assert main([str(a), "--compare", str(b), "--min-count", "1"]) == 0
    out = capsys.readouterr().out
    assert "McNemar" in out and "差異不顯著" in out


def test_compare_rejects_duplicate_ids_on_either_side():
    row = Sample("a", "x", "x")
    for a, b in [(2, 1), (1, 2), (2, 2)]:
        with pytest.raises(ValueError, match="id"):
            compare([row] * a, [row] * b)


def test_extra_tail():
    r = analyze([Sample("a", "y>x", "y>x>x"), Sample("b", "x^{2}", "x")])
    assert r["extra_tail"] == 1 and r["early_stop"] == 1
    assert "結尾多寫（該停沒停）：1 筆" in format_report(r)


def test_exclude_refs(tmp_path, capsys):
    a = write_tsv(tmp_path / "a.tsv", SAMPLES)
    b = write_tsv(tmp_path / "b.tsv", [(i, r, r) for i, r, _ in SAMPLES])
    pre = write_tsv(tmp_path / "pre.tsv", [("p1", "x^{2}"), ("p2", "a+b")])
    assert main([str(a), "--compare", str(b), "--exclude-refs", str(pre)]) == 0
    out = capsys.readouterr().out
    assert "的 3 筆，只分析其餘 2 筆" in out and "筆數 2｜ExpRate 50.00%" in out
    assert "都對 1｜只有 A 對 0｜只有 B 對 1｜都錯 0" in out
