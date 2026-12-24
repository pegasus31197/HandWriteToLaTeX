"""從 train.tsv 建立 vocab.txt。

用法（在 repo 根目錄執行）：

    python -m scripts.build_vocab --input data/processed/train.tsv --output vocab.txt

train.tsv：無 header，每行 ``id<TAB>latex``。latex 一律先 normalize 再 tokenize。
輸出：特殊 token 固定在 0–3，其餘依頻率由高到低排序，同頻率依字典序（結果可重現）。
vocab.txt 於 12/7 凍結，檔案已存在時必須加 ``--force`` 才會覆寫。

本腳本是純 Python，不可 import torch。
"""

import argparse
import sys
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path

from src.data.normalize import normalize, tokenize
from src.data.vocab import SPECIAL_TOKENS, Vocab


def read_tsv(path: str | Path) -> list[tuple[str, str]]:
    """讀取 ``id<TAB>latex``，略過空行；缺少 tab 的行直接報錯。"""
    rows = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.rstrip("\r\n")
            if not line.strip():
                continue
            if "\t" not in line:
                raise ValueError(f"{path}:{lineno} 缺少 tab 分隔：{line!r}")
            sample_id, latex = line.split("\t", 1)
            rows.append((sample_id, latex))
    return rows


def count_tokens(latexes: Iterable[str]) -> Counter[str]:
    counter: Counter[str] = Counter()
    for latex in latexes:
        counter.update(tokenize(normalize(latex)))
    return counter


def build_vocab_tokens(counter: Counter[str], min_freq: int = 1) -> list[str]:
    """特殊 token 在前，其餘依 (頻率降冪, 字典序) 排序；頻率低於 min_freq 的捨去。"""
    kept = [t for t, c in counter.items() if c >= min_freq and t not in SPECIAL_TOKENS]
    kept.sort(key=lambda t: (-counter[t], t))
    return [*SPECIAL_TOKENS, *kept]


def _strict_failures(rows: Sequence[tuple[str, str]]) -> list[tuple[str, str]]:
    failures = []
    for sample_id, latex in rows:
        try:
            normalize(latex, strict=True)
        except ValueError as e:
            failures.append((sample_id, str(e)))
    return failures


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="從 train.tsv 建立 vocab.txt")
    parser.add_argument("--input", default="data/processed/train.tsv", help="train.tsv 路徑")
    parser.add_argument("--output", default="vocab.txt", help="輸出的 vocab.txt 路徑")
    parser.add_argument("--min-freq", type=int, default=1, help="出現次數低於此值的 token 捨去")
    parser.add_argument("--force", action="store_true", help="覆寫已存在的輸出檔")
    args = parser.parse_args(argv)

    output = Path(args.output)
    if output.exists() and not args.force:
        print(f"{output} 已存在（vocab.txt 已凍結）；確定要覆寫請加 --force", file=sys.stderr)
        return 1

    rows = read_tsv(args.input)
    failures = _strict_failures(rows)
    for sample_id, msg in failures[:10]:
        print(f"警告：{sample_id} 的標註不合法：{msg}", file=sys.stderr)
    if len(failures) > 10:
        print(f"警告：另有 {len(failures) - 10} 筆不合法的標註", file=sys.stderr)

    counter = count_tokens(latex for _, latex in rows)
    tokens = build_vocab_tokens(counter, args.min_freq)
    Vocab(tokens).save(output)

    dropped = len(counter) - (len(tokens) - len(SPECIAL_TOKENS))
    print(f"樣本數：{len(rows)}")
    print(f"不重複 token：{len(counter)}（min_freq={args.min_freq} 捨去 {dropped} 個）")
    print(f"vocab 大小（含 4 個特殊 token）：{len(tokens)}")
    print(f"已寫入 {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
