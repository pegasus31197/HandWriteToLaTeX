"""InkML 解析與筆跡檔讀寫。"""

import xml.etree.ElementTree as ET

import pytest

from src.data.inkml import (
    find_inkml,
    load_ink_file,
    parse_ink_line,
    parse_trace,
    read_inkml,
    save_ink_file,
)


@pytest.mark.parametrize(
    ("text", "points"),
    [
        ("1 2, 3 4", [(1.0, 2.0), (3.0, 4.0)]),
        ("\n985 3317, 985 3317,\n984 3318\n", [(985.0, 3317.0), (985.0, 3317.0), (984.0, 3318.0)]),
        ("1.5 2.25 0, 3 4 17", [(1.5, 2.25), (3.0, 4.0)]),  # 第三個 channel（時間）忽略
        ("1 2,3 4,", [(1.0, 2.0), (3.0, 4.0)]),  # 結尾多一個逗號
        ("", []),
    ],
)
def test_parse_trace(text, points):
    assert parse_trace(text) == points


@pytest.mark.parametrize("text", ["1 2, 3", "1 2, a b"])
def test_parse_trace_malformed_raises(text):
    with pytest.raises(ValueError):
        parse_trace(text)


def test_read_inkml(tmp_path, inkml_writer):
    path = inkml_writer(tmp_path / "2009210-947-125.inkml", truth="$\\sqrt{x}$", time_channel=True)
    sample = read_inkml(path)
    assert sample.id == "2009210-947-125"
    assert sample.truth == "$\\sqrt{x}$"  # traceGroup 裡的單一符號標註不會被讀到
    assert sample.ink[0] == [(1000.0, 1000.0), (1300.0, 1500.0), (1600.0, 2000.0)]
    assert len(sample.ink) == 3


def test_read_inkml_without_truth_and_empty_trace(tmp_path, inkml_writer):
    path = inkml_writer(tmp_path / "a.inkml", truth=None, ink=[[(0, 0), (1, 1)], []])
    sample = read_inkml(path)
    assert sample.truth is None
    assert sample.ink == [[(0.0, 0.0), (1.0, 1.0)]]  # 空的筆畫略過


def test_read_inkml_broken_xml(tmp_path):
    path = tmp_path / "broken.inkml"
    path.write_text("<ink><trace>", encoding="utf-8")
    with pytest.raises(ET.ParseError):
        read_inkml(path)


def test_find_inkml_case_insensitive(tmp_path, inkml_writer):
    inkml_writer(tmp_path / "b" / "x.INKML")
    inkml_writer(tmp_path / "a.inkml")
    (tmp_path / "notes.txt").write_text("", encoding="utf-8")
    assert [p.name for p in find_inkml(tmp_path)] == ["a.inkml", "x.INKML"]


def test_ink_file_roundtrip(tmp_path):
    inks = {"a": [[(1.5, 2.0), (3.0, 4.25)], [(5.0, 6.0)]], "b": []}
    path = tmp_path / "train_ink.jsonl.gz"
    save_ink_file(path, inks)
    assert load_ink_file(path) == inks
    assert parse_ink_line('{"id":"c","ink":[[1,2,3,4]]}') == ("c", [[(1, 2), (3, 4)]])
