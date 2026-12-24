"""依「標註是否出現在訓練／預訓練資料」把預測分組評分，並可逐筆比較兩個設定（純 Python）。

    # mwft_reg（預訓練用 mwpt）與 mwft2 在開發集上：重疊與其餘分開看
    python -m scripts.seen_overlap <mwft_reg>_crohme_dev_val_beam5.tsv \\
        --compare <mwft2>_crohme_dev_val_beam5.tsv \\
        --seen data/mathwriting/train.tsv data/processed/train.tsv

    # 同一個模型的 greedy vs beam 5（不給 --seen 就只依長度分組）
    python -m scripts.seen_overlap <stem>_crohme_dev_val_greedy.tsv --compare <stem>_..._beam5.tsv

- 輸入是 ``score_checkpoint`` 輸出的 ``id\\tref\\tpred`` tsv；``--seen`` 是 ``id\\tlatex`` 的 tsv
  （可給多個），標註字串完全相同才算「看過」（與 ``score_checkpoint`` 的 unseen 相同）。
- 分組：全部／標註看過／標註沒看過，各自再依標註長度（token 數）分組。
- 指標一律用凍結的 ``src/eval/metrics.py``；``--compare`` 時每組附 McNemar 精確檢定
  （同一批樣本的成對比較，不要用單一比例的信賴區間判斷差異）。
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from scripts.analyze_errors import Sample, compare, read_predictions
from src.eval.metrics import compute_metrics

__all__ = ["LENGTH_BINS", "load_seen", "seen_report"]

# 與 src/train/score_checkpoint.py 的 LENGTH_BINS 相同（那邊會 import torch，這裡不能 import）
LENGTH_BINS = ((1, 10), (11, 20), (21, 30), (31, 10**9))


def load_seen(paths: Sequence[str | Path]) -> frozenset[str]:
    """``id\\tlatex`` tsv 的標註集合。"""
    labels: set[str] = set()
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) == 2:
                    labels.add(parts[1])
    return frozenset(labels)


def _bin_name(lo: int, hi: int) -> str:
    return f"{lo}–{hi}" if hi < 10**9 else f"≥{lo}"


def seen_report(
    a: Sequence[Sample], b: Sequence[Sample] | None = None, seen: frozenset[str] | None = None
) -> list[dict]:
    """回傳每一組的 ``{"group", "bin", "n", "a", "b", "cmp"}``（``b``、``cmp`` 只在比較時有）。"""
    bmap = None
    if b is not None:
        compare(a, b)  # 檢查兩邊的 id 與標註一致
        bmap = {s.id: s for s in b}
    groups: list[tuple[str, list[Sample]]] = [("全部", list(a))]
    if seen is not None:
        groups.append(("標註看過", [s for s in a if s.ref in seen]))
        groups.append(("標註沒看過", [s for s in a if s.ref not in seen]))
    rows = []
    for group, samples in groups:
        bins = [("全部", samples)] + [
            (_bin_name(lo, hi), [s for s in samples if lo <= len(s.ref_tokens) <= hi])
            for lo, hi in LENGTH_BINS
        ]
        for name, subset in bins:
            if not subset:
                continue
            row = {
                "group": group,
                "bin": name,
                "n": len(subset),
                "a": compute_metrics([s.pred for s in subset], [s.ref for s in subset]),
            }
            if bmap is not None:
                other = [bmap[s.id] for s in subset]
                row["b"] = compute_metrics([s.pred for s in other], [s.ref for s in other])
                row["cmp"] = compare(subset, other)
            rows.append(row)
    return rows


def format_report(rows: list[dict]) -> str:
    has_b = "b" in rows[0]
    head = "  組別        長度      筆數   A ExpRate"
    if has_b:
        head += "   B ExpRate   B−A(pp)   只有A對  只有B對   McNemar p"
    lines = [head]
    for r in rows:
        line = f"  {r['group']:<10}{r['bin']:>6}  {r['n']:6d}   {100 * r['a']['exp_rate']:8.2f}%"
        if has_b:
            diff = 100 * (r["b"]["exp_rate"] - r["a"]["exp_rate"])
            c = r["cmp"]
            line += (
                f"   {100 * r['b']['exp_rate']:8.2f}%   {diff:+7.2f}"
                f"   {c['only_a']:6d}  {c['only_b']:6d}   {c['p']:9.4g}"
            )
        lines.append(line)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="依標註是否看過分組評分，並可逐筆比較兩個設定")
    parser.add_argument("tsv", help="A：id\\tref\\tpred")
    parser.add_argument("--compare", help="B：同一個 split 的另一個 id\\tref\\tpred")
    parser.add_argument("--seen", nargs="+", type=Path, default=[], help="id\\tlatex 的 tsv")
    args = parser.parse_args(argv)

    a = read_predictions(args.tsv)
    b = read_predictions(args.compare) if args.compare else None
    seen = load_seen(args.seen) if args.seen else None
    print(f"A = {Path(args.tsv).name}")
    if b is not None:
        print(f"B = {Path(args.compare).name}")
    if seen is not None:
        names = "、".join(str(p) for p in args.seen)
        n_seen = sum(s.ref in seen for s in a)
        print(f"看過的標註：{names}（{len(seen):,} 種式子）；A 中 {n_seen} / {len(a)} 筆看過")
    print(format_report(seen_report(a, b, seen)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
