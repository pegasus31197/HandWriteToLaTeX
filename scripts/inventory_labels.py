"""盤點 CROHME 原始 InkML 的 LaTeX 標註，在凍結 vocab.txt 前確認 normalize 沒有漏掉的寫法。

用法（在 repo 根目錄執行；每個路徑各出一份報告，資料夾會遞迴尋找 *.inkml）：

    python -m scripts.inventory_labels data/raw/crohme2014/train data/raw/crohme2014/test
    python -m scripts.inventory_labels data/raw/crohme2014/train --vocab vocab.txt

報告內容：

1. 檔案數、XML 解析失敗、缺少 truth 標註的檔案
2. 外層有 ``$...$`` 的標註數
3. 原始標註裡出現的 LaTeX 指令（normalize 前），用來發現 ``\\lt``、``\\mbox`` 這類寫法
4. strict normalize 失敗的標註（括號不成對等）
5. normalize 後的 token 與次數；給 ``--vocab`` 時另列 vocab 以外的 token
6. 長度分布，以及放不進 max_len（含 ``<eos>``）的樣本

只讀取 ``<ink>`` 底下直接的 ``<annotation type="truth">``（整條式子的標註），
不讀 traceGroup 裡的單一符號標註。本腳本是純 Python，不可 import torch。
"""

import argparse
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from src.data.inkml import find_inkml, read_truth, strip_math_delimiters
from src.data.normalize import normalize, tokenize
from src.data.vocab import Vocab

_RAW_COMMAND_RE = re.compile(r"\\[A-Za-z]+|\\.")


@dataclass
class Report:
    name: str
    n_files: int = 0
    xml_errors: list[str] = field(default_factory=list)
    missing_truth: list[str] = field(default_factory=list)
    n_dollar: int = 0
    inner_dollar: list[str] = field(default_factory=list)
    raw_commands: Counter = field(default_factory=Counter)  # 指令 → 出現的樣本數
    strict_failures: list[tuple[str, str, str]] = field(default_factory=list)
    token_counts: Counter = field(default_factory=Counter)  # token → 出現次數
    token_samples: Counter = field(default_factory=Counter)  # token → 出現的樣本數
    token_example: dict = field(default_factory=dict)  # token → 第一個出現的樣本
    lengths: dict = field(default_factory=dict)  # 樣本 → normalize 後的 token 數


def inventory(name: str, files: Sequence[Path]) -> Report:
    report = Report(name=name, n_files=len(files))
    for path in files:
        sample = path.stem
        try:
            truth = read_truth(path)
        except ET.ParseError as e:
            report.xml_errors.append(f"{path.name}: {e}")
            continue
        if truth is None or not truth.strip():
            report.missing_truth.append(path.name)
            continue
        latex, had_dollar = strip_math_delimiters(truth)
        report.n_dollar += had_dollar
        if "$" in latex.replace(r"\$", ""):
            report.inner_dollar.append(sample)
        report.raw_commands.update(set(_RAW_COMMAND_RE.findall(latex)))
        try:
            normalize(latex, strict=True)
        except ValueError as e:
            report.strict_failures.append((sample, str(e), latex))
        tokens = tokenize(normalize(latex))
        report.token_counts.update(tokens)
        report.token_samples.update(set(tokens))
        for tok in tokens:
            report.token_example.setdefault(tok, sample)
        report.lengths[sample] = len(tokens)
    return report


def format_report(
    report: Report, vocab: Vocab | None = None, max_len: int = 200, examples: int = 5
) -> str:
    lines = [f"===== {report.name} ====="]
    n_ok = len(report.lengths)
    lines.append(
        f"[1] 檔案 {report.n_files}；成功讀到標註 {n_ok}；"
        f"XML 解析失敗 {len(report.xml_errors)}；缺少 truth 標註 {len(report.missing_truth)}"
    )
    lines += [f"    XML 失敗：{x}" for x in report.xml_errors[:examples]]
    lines += [f"    缺標註：{x}" for x in report.missing_truth[:examples]]

    lines.append(f"[2] 外層有 $...$ 的標註：{report.n_dollar}；去掉後內部仍有 $：")
    lines.append(f"    {len(report.inner_dollar)} 筆 {report.inner_dollar[:examples]}")

    lines.append(f"[3] 原始標註中的 LaTeX 指令（{len(report.raw_commands)} 種，指令: 樣本數）：")
    cmds = sorted(report.raw_commands.items(), key=lambda kv: (-kv[1], kv[0]))
    lines += _wrap([f"{c}: {n}" for c, n in cmds])

    lines.append(f"[4] strict normalize 失敗：{len(report.strict_failures)}")
    for sample, msg, latex in report.strict_failures[:examples]:
        lines.append(f"    {sample}: {msg} | {latex[:100]}")

    lines.append(f"[5] normalize 後的 token（{len(report.token_counts)} 種，token: 次數/樣本數）：")
    toks = sorted(report.token_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    lines += _wrap([f"{t}: {n}/{report.token_samples[t]}" for t, n in toks])
    if vocab is not None:
        oov = [(t, n) for t, n in toks if t not in vocab]
        lines.append(f"    vocab 以外的 token：{len(oov)} 種")
        for t, n in oov:
            lines.append(f"      {t}: {n} 次，例如 {report.token_example[t]}")

    lines.append("[6] 長度（normalize 後的 token 數）：")
    lengths = sorted(report.lengths.values())
    if lengths:
        too_long = sorted(
            ((n, s) for s, n in report.lengths.items() if n > max_len - 1), reverse=True
        )
        bins = [(0, 50), (51, 100), (101, 150), (151, max_len - 1)]
        counts = [f"{a}–{b}: {sum(a <= n <= b for n in lengths)}" for a, b in bins]
        lines.append(f"    {'、'.join(counts)}、≥{max_len}: {len(too_long)}")
        lines.append(f"    中位數 {lengths[len(lengths) // 2]}；最長 {lengths[-1]}")
        longest = sorted(((n, s) for s, n in report.lengths.items()), reverse=True)[:examples]
        lines.append(f"    最長的樣本：{[f'{s} ({n})' for n, s in longest]}")
        lines.append(f"    放不進 max_len={max_len}（含 <eos>）：{[s for _, s in too_long]}")
    return "\n".join(lines)


def _wrap(items: list[str], width: int = 96) -> list[str]:
    lines, cur = [], "   "
    for item in items:
        if len(cur) + len(item) + 2 > width and cur.strip():
            lines.append(cur)
            cur = "   "
        cur += f" {item};"
    if cur.strip():
        lines.append(cur)
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="盤點 CROHME 原始 InkML 的 LaTeX 標註")
    parser.add_argument("paths", nargs="+", help="InkML 檔案或資料夾（每個路徑各出一份報告）")
    parser.add_argument("--vocab", help="vocab.txt 路徑；給了就列出 vocab 以外的 token")
    parser.add_argument("--max-len", type=int, default=200, help="含 <eos> 的最大長度")
    parser.add_argument("--examples", type=int, default=5, help="每一類列出的範例數")
    args = parser.parse_args(argv)

    vocab = Vocab.from_file(args.vocab) if args.vocab else None
    for path in args.paths:
        files = find_inkml(path)
        if not files:
            print(f"找不到 InkML：{path}", file=sys.stderr)
            return 1
        print(format_report(inventory(str(path), files), vocab, args.max_len, args.examples))
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
