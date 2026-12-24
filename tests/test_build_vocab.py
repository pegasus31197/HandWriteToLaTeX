"""build_vocab 用假資料測試；不會產生 repo 根目錄的 vocab.txt。"""

import pytest

from scripts.build_vocab import build_vocab_tokens, count_tokens, main, read_tsv
from src.data.vocab import SPECIAL_TOKENS, Vocab

# normalize 後：x^{2}+x、x_{1}、\leq y
# 次數：x=3；{=2、}=2；其餘各 1
TSV = "a\tx^2+x\nb\tx_{1}\n\nc\t\\le y\n"
EXPECTED = [
    *SPECIAL_TOKENS,
    "x",  # 3 次
    "{",  # 2 次，同頻率依字典序：{ (U+007B) 在 } (U+007D) 前
    "}",
    "+",  # 以下各 1 次，依字典序
    "1",
    "2",
    r"\leq",
    "^",
    "_",
    "y",
]


@pytest.fixture
def train_tsv(tmp_path):
    path = tmp_path / "train.tsv"
    path.write_text(TSV, encoding="utf-8")
    return path


def test_read_tsv_skips_blank_lines(train_tsv):
    assert read_tsv(train_tsv) == [("a", "x^2+x"), ("b", "x_{1}"), ("c", r"\le y")]


def test_read_tsv_missing_tab_raises(tmp_path):
    path = tmp_path / "bad.tsv"
    path.write_text("a x^2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="bad.tsv:1"):
        read_tsv(path)


def test_count_tokens_normalizes_first():
    counter = count_tokens(["x^2", r"\le"])
    assert counter["{"] == 1 and counter[r"\leq"] == 1 and r"\le" not in counter


def test_build_vocab_order(train_tsv):
    counter = count_tokens(latex for _, latex in read_tsv(train_tsv))
    assert build_vocab_tokens(counter) == EXPECTED


def test_min_freq(train_tsv):
    counter = count_tokens(latex for _, latex in read_tsv(train_tsv))
    assert build_vocab_tokens(counter, min_freq=2) == [*SPECIAL_TOKENS, "x", "{", "}"]


def test_main_writes_vocab(train_tsv, tmp_path, capsys):
    output = tmp_path / "vocab.txt"
    assert main(["--input", str(train_tsv), "--output", str(output)]) == 0
    assert Vocab.from_file(output).tokens == EXPECTED
    assert "vocab 大小（含 4 個特殊 token）：14" in capsys.readouterr().out


def test_main_refuses_to_overwrite_without_force(train_tsv, tmp_path):
    output = tmp_path / "vocab.txt"
    output.write_text("frozen\n", encoding="utf-8")
    assert main(["--input", str(train_tsv), "--output", str(output)]) == 1
    assert output.read_text(encoding="utf-8") == "frozen\n"
    assert main(["--input", str(train_tsv), "--output", str(output), "--force"]) == 0
    assert Vocab.from_file(output).tokens == EXPECTED


def test_main_warns_on_invalid_labels(tmp_path, capsys):
    path = tmp_path / "train.tsv"
    path.write_text("a\t\\frac{1}{2\n", encoding="utf-8")
    assert main(["--input", str(path), "--output", str(tmp_path / "v.txt")]) == 0
    assert "警告：a 的標註不合法" in capsys.readouterr().err
