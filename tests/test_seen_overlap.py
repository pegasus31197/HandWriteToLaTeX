"""scripts/seen_overlap.py：依標註是否看過分組評分（純 Python）。"""

import pytest

from scripts.analyze_errors import Sample
from scripts.seen_overlap import load_seen, main, seen_report


def write(path, rows):
    path.write_text("".join("\t".join(r) + "\n" for r in rows), encoding="utf-8")
    return path


A = [
    Sample("1", "x^{2}", "x^{2}"),
    Sample("2", "a+b", "a+b"),
    Sample("3", "\\frac{1}{2}", "\\frac{1}{3}"),
    Sample("4", "y", "x"),
]
B = [
    Sample("1", "x^{2}", "x^{3}"),
    Sample("2", "a+b", "a+b"),
    Sample("3", "\\frac{1}{2}", "\\frac{1}{2}"),
    Sample("4", "y", "y"),
]


def by_key(rows):
    return {(r["group"], r["bin"]): r for r in rows}


def test_groups_by_seen_and_length():
    rows = by_key(seen_report(A, seen=frozenset({"x^{2}", "y"})))
    assert rows[("全部", "全部")]["n"] == 4
    assert rows[("全部", "全部")]["a"]["exp_rate"] == pytest.approx(0.5)
    assert rows[("標註看過", "全部")]["n"] == 2
    assert rows[("標註看過", "全部")]["a"]["exp_rate"] == pytest.approx(0.5)
    assert rows[("標註沒看過", "全部")]["a"]["exp_rate"] == pytest.approx(0.5)
    assert rows[("全部", "1–10")]["n"] == 4  # 都不到 10 個 token
    assert ("全部", "11–20") not in rows  # 空的組不列


def test_compare_counts_and_mcnemar():
    rows = by_key(seen_report(A, B, seen=frozenset({"x^{2}"})))
    c = rows[("全部", "全部")]["cmp"]
    assert (c["both"], c["only_a"], c["only_b"], c["neither"]) == (1, 1, 2, 0)
    assert c["p"] == pytest.approx(1.0)
    seen_row = rows[("標註看過", "全部")]
    assert (seen_row["cmp"]["only_a"], seen_row["cmp"]["only_b"]) == (1, 0)
    assert seen_row["b"]["exp_rate"] == 0.0


def test_compare_rejects_different_ids():
    with pytest.raises(ValueError):
        seen_report(A, B[:3])


def test_load_seen_and_cli(tmp_path, capsys):
    seen = write(tmp_path / "train.tsv", [("m1", "x^{2}"), ("m2", "y")])
    assert load_seen([seen]) == {"x^{2}", "y"}
    a = write(tmp_path / "a.tsv", [(s.id, s.ref, s.pred) for s in A])
    b = write(tmp_path / "b.tsv", [(s.id, s.ref, s.pred) for s in B])
    assert main([str(a), "--compare", str(b), "--seen", str(seen)]) == 0
    out = capsys.readouterr().out
    assert "A 中 2 / 4 筆看過" in out and "McNemar" in out
    assert main([str(a)]) == 0  # 不給 --compare、--seen 也能跑
