"""錯誤分析：讀 ``score_checkpoint`` 輸出的 ``id\\tref\\tpred`` tsv，統計錯在哪裡（純 Python）。

    python -m scripts.analyze_errors runs/c_mwft_reg/<stem>_crohme_dev_val_beam5.tsv
    python -m scripts.analyze_errors <A.tsv> --compare <B.tsv>     # 兩個設定逐筆比較

- 指標與比較方式同 ``src/eval/metrics.py``：預測與標註都先 ``tokenize(normalize(s))``。
- 用 Levenshtein 對齊（回溯出替換、刪除、插入）；每筆的操作數等於凍結的 edit distance。
- 輸出（都是文字表格，可以直接貼進報告草稿）：
  1. 錯誤的 edit distance 分布、「只有符號錯」與「結構錯」的比例；
  2. 依結構（分數、根號、上下標、大型運算子、矩陣、函數名）分組的 ExpRate；
  3. 最常見的替換（標註 → 預測）、漏掉的 token、多出的 token；
  4. 各 token 的錯誤率（出現至少 ``--min-count`` 次）；
  5. edit distance 1 的範例；
  6. ``--compare``：兩個 tsv 逐筆比較（都對、只有 A 對、只有 B 對、都錯）與 McNemar 精確檢定。
- ``--exclude-refs``：剔除標註出現在指定 tsv（例如預訓練資料 ``data/mathwriting/train.tsv``）的
  樣本，量資料重疊對分數的影響。
- 「只有符號錯」：把非結構 token 都換成同一個記號後，預測與標註相同（版面對、只認錯字）。
"""

import argparse
import math
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from src.data.normalize import FUNCTION_NAMES
from src.eval.metrics import compute_metrics, to_tokens

__all__ = [
    "STRUCTURES",
    "Sample",
    "align",
    "analyze",
    "compare",
    "load_refs",
    "mcnemar_p",
    "read_predictions",
    "skeleton",
]

STRUCTURE_TOKENS = frozenset(
    {"{", "}", "^", "_", "\\frac", "\\sqrt", "[", "]", "&", "\\\\", "\\overset", "\\underset"}
)
_FUNCTIONS = frozenset("\\" + name for name in FUNCTION_NAMES)
_BIG_OPS = frozenset({"\\sum", "\\int", "\\prod", "\\lim", "\\oint", "\\bigcup", "\\bigcap"})

# (名稱, 判斷標註 token 是否有這種結構)
STRUCTURES = (
    ("分數 \\frac", lambda t: "\\frac" in t),
    ("根號 \\sqrt", lambda t: "\\sqrt" in t),
    ("上標 ^", lambda t: "^" in t),
    ("下標 _", lambda t: "_" in t),
    ("大型運算子 \\sum \\int \\lim …", lambda t: any(x in _BIG_OPS for x in t)),
    ("矩陣／環境 \\begin", lambda t: any(x.startswith("\\begin") for x in t)),
    ("函數名 \\sin \\log …", lambda t: any(x in _FUNCTIONS for x in t)),
    ("沒有上述結構", None),
)


@dataclass
class Sample:
    id: str
    ref: str
    pred: str
    ref_tokens: list[str] = field(default_factory=list)
    pred_tokens: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.ref_tokens = to_tokens(self.ref)
        self.pred_tokens = to_tokens(self.pred)

    @property
    def correct(self) -> bool:
        return self.ref_tokens == self.pred_tokens


def read_predictions(path: str | Path) -> list[Sample]:
    """讀 ``id\\tref\\tpred``（無 header；pred 可為空字串）。"""
    samples = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.rstrip("\r\n")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) == 2:  # 預測是空字串且行尾的 tab 被編輯器刪掉
                parts.append("")
            if len(parts) != 3:
                raise ValueError(f"{path}:{lineno}：應為 id\\tref\\tpred，得到 {len(parts)} 欄")
            samples.append(Sample(*parts))
    if not samples:
        raise ValueError(f"{path} 沒有資料")
    return samples


def align(ref: Sequence[str], pred: Sequence[str]) -> list[tuple[str, str | None, str | None]]:
    """Levenshtein 對齊，回傳 ``(op, ref_token, pred_token)``；op 為 ``= s d i``。

    ``s`` 替換、``d`` 刪除（標註有、預測漏掉）、``i`` 插入（預測多出）；非 ``=`` 的數量等於
    edit distance。同分時依序偏好對角（相同／替換）、刪除、插入。
    """
    n, m = len(ref), len(pred)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i][j] = min(
                dp[i - 1][j - 1] + (ref[i - 1] != pred[j - 1]),
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
            )
    ops: list[tuple[str, str | None, str | None]] = []
    i, j = n, m
    while i or j:
        if i and j and dp[i][j] == dp[i - 1][j - 1] + (ref[i - 1] != pred[j - 1]):
            ops.append(("=" if ref[i - 1] == pred[j - 1] else "s", ref[i - 1], pred[j - 1]))
            i, j = i - 1, j - 1
        elif i and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(("d", ref[i - 1], None))
            i -= 1
        else:
            ops.append(("i", None, pred[j - 1]))
            j -= 1
    ops.reverse()
    return ops


def skeleton(tokens: Sequence[str]) -> list[str]:
    """結構 token 保留，其餘換成同一個記號 ``·``。"""
    return [
        t if t in STRUCTURE_TOKENS or t.startswith(("\\begin", "\\end")) else "·" for t in tokens
    ]


def load_refs(paths: Sequence[str | Path]) -> frozenset[str]:
    """``id\\tlatex`` tsv 的標註集合（``--exclude-refs``）。"""
    refs: set[str] = set()
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) >= 2:
                    refs.add(parts[1])
    return frozenset(refs)


def mcnemar_p(only_a: int, only_b: int) -> float:
    """McNemar 精確檢定（雙尾二項，p=0.5）的 p 值。"""
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def _pct(x: float) -> str:
    return f"{100 * x:.2f}%"


def analyze(samples: Sequence[Sample], *, min_count: int = 20, top: int = 15) -> dict:
    """回傳各項統計（dict），``format_report`` 把它印成文字。"""
    preds = [s.pred for s in samples]
    refs = [s.ref for s in samples]
    wrong = [s for s in samples if not s.correct]

    ed_hist: Counter[str] = Counter()
    subs: Counter[tuple[str, str]] = Counter()
    dels: Counter[str] = Counter()
    ins: Counter[str] = Counter()
    ref_count: Counter[str] = Counter()
    ref_err: Counter[str] = Counter()
    symbol_only = 0
    extra_tail = 0  # 預測 = 標註 + 多寫的結尾（該停沒停）
    early_stop = 0  # 預測 = 標註的前段（太早停）
    ed1_examples: list[Sample] = []
    for s in samples:
        ref_count.update(s.ref_tokens)
        if s.correct:
            continue
        ops = align(s.ref_tokens, s.pred_tokens)
        ed = sum(op != "=" for op, _, _ in ops)
        ed_hist["1" if ed == 1 else "2" if ed == 2 else "3–5" if ed <= 5 else "≥6"] += 1
        if ed == 1:
            ed1_examples.append(s)
        if skeleton(s.ref_tokens) == skeleton(s.pred_tokens):
            symbol_only += 1
        n_ref, n_pred = len(s.ref_tokens), len(s.pred_tokens)
        if n_pred > n_ref and s.pred_tokens[:n_ref] == s.ref_tokens:
            extra_tail += 1
        elif n_pred < n_ref and s.ref_tokens[:n_pred] == s.pred_tokens:
            early_stop += 1
        for op, r, p in ops:
            if op == "s":
                subs[(r, p)] += 1
                ref_err[r] += 1
            elif op == "d":
                dels[r] += 1
                ref_err[r] += 1
            elif op == "i":
                ins[p] += 1

    by_structure = []
    for name, has in STRUCTURES:
        if has is None:
            idx = [
                i
                for i, s in enumerate(samples)
                if not any(h(s.ref_tokens) for _, h in STRUCTURES if h)
            ]
        else:
            idx = [i for i, s in enumerate(samples) if has(s.ref_tokens)]
        if idx:
            m = compute_metrics([preds[i] for i in idx], [refs[i] for i in idx])
            by_structure.append({"name": name, "n": len(idx), **m})

    token_err = sorted(
        (
            (tok, ref_err[tok], ref_count[tok])
            for tok in ref_count
            if ref_count[tok] >= min_count and ref_err[tok]
        ),
        key=lambda x: (-x[1] / x[2], -x[2], x[0]),
    )[:top]
    return {
        "n": len(samples),
        "metrics": compute_metrics(preds, refs),
        "n_wrong": len(wrong),
        "ed_hist": ed_hist,
        "symbol_only": symbol_only,
        "extra_tail": extra_tail,
        "early_stop": early_stop,
        "by_structure": by_structure,
        "subs": subs.most_common(top),
        "dels": dels.most_common(top),
        "ins": ins.most_common(top),
        "token_err": token_err,
        "ed1_examples": ed1_examples,
    }


def compare(a: Sequence[Sample], b: Sequence[Sample]) -> dict:
    """兩組預測逐筆比較（以 id 對應；兩邊的 id 與標註必須一致）。"""
    bmap = {s.id: s for s in b}
    aids = {s.id for s in a}
    if len(aids) != len(a) or len(bmap) != len(b):
        raise ValueError("預測 tsv 有重複的 id")
    if aids != set(bmap):
        raise ValueError("兩個 tsv 的 id 不一致")
    counts = Counter()
    only_a: list[tuple[Sample, Sample]] = []
    only_b: list[tuple[Sample, Sample]] = []
    for sa in a:
        sb = bmap[sa.id]
        if sa.ref != sb.ref:
            raise ValueError(f"{sa.id} 的標註不一致")
        key = (sa.correct, sb.correct)
        counts[key] += 1
        if key == (True, False):
            only_a.append((sa, sb))
        elif key == (False, True):
            only_b.append((sa, sb))
    return {
        "both": counts[(True, True)],
        "only_a": len(only_a),
        "only_b": len(only_b),
        "neither": counts[(False, False)],
        "p": mcnemar_p(len(only_a), len(only_b)),
        "only_a_examples": only_a,
        "only_b_examples": only_b,
    }


def format_report(r: dict, *, examples: int = 10) -> str:
    m = r["metrics"]
    lines = [
        f"筆數 {r['n']}｜ExpRate {_pct(m['exp_rate'])}｜≤1 {_pct(m['within_1'])}"
        f"｜≤2 {_pct(m['within_2'])}｜SER {_pct(m['ser'])}",
        "",
        f"== 錯誤 {r['n_wrong']} 筆 ==",
    ]
    if r["n_wrong"]:
        for key in ("1", "2", "3–5", "≥6"):
            c = r["ed_hist"][key]
            lines.append(f"  edit distance {key:>4}：{c:5d} 筆（{_pct(c / r['n_wrong'])}）")
        so = r["symbol_only"]
        lines.append(
            f"  只有符號錯（結構對）：{so} 筆（{_pct(so / r['n_wrong'])}）"
            f"｜結構錯：{r['n_wrong'] - so} 筆（{_pct(1 - so / r['n_wrong'])}）"
        )
        lines.append(
            f"  前面全對、結尾多寫（該停沒停）：{r['extra_tail']} 筆"
            f"｜前面全對、太早結束：{r['early_stop']} 筆"
        )
    lines += ["", "== 依結構（標註含有該結構的樣本；可重複計入）=="]
    for b in r["by_structure"]:
        lines.append(
            f"  {b['name']:<22}{b['n']:5d} 筆｜ExpRate {_pct(b['exp_rate'])}"
            f"｜≤2 {_pct(b['within_2'])}｜SER {_pct(b['ser'])}"
        )
    lines += ["", "== 最常見的替換（標註 → 預測）=="]
    lines += [f"  {c:4d}  {r_} → {p}" for (r_, p), c in r["subs"]]
    lines += ["", "== 最常漏掉的 token（標註有、預測沒有）=="]
    lines += [f"  {c:4d}  {t}" for t, c in r["dels"]]
    lines += ["", "== 最常多出的 token（預測有、標註沒有）=="]
    lines += [f"  {c:4d}  {t}" for t, c in r["ins"]]
    lines += ["", "== 錯誤率最高的 token（替換＋漏掉 ÷ 標註出現次數）=="]
    lines += [f"  {e / n:7.2%}  {e:4d}/{n:<5d} {t}" for t, e, n in r["token_err"]]
    if examples and r["ed1_examples"]:
        lines += ["", f"== edit distance 1 的範例（前 {examples} 筆）=="]
        for s in r["ed1_examples"][:examples]:
            lines += [f"  {s.id}", f"    標註：{s.ref}", f"    預測：{s.pred}"]
    return "\n".join(lines)


def format_compare(c: dict, name_a: str, name_b: str, *, examples: int = 5) -> str:
    lines = [
        f"== 逐筆比較：A = {name_a}｜B = {name_b} ==",
        f"  都對 {c['both']}｜只有 A 對 {c['only_a']}"
        f"｜只有 B 對 {c['only_b']}｜都錯 {c['neither']}",
        f"  McNemar 精確檢定 p = {c['p']:.4g}"
        + ("（p < 0.05：差異顯著）" if c["p"] < 0.05 else "（p ≥ 0.05：差異不顯著）"),
    ]
    for label, key in (("只有 A 對", "only_a_examples"), ("只有 B 對", "only_b_examples")):
        if examples and c[key]:
            lines.append(f"  -- {label}（前 {examples} 筆）--")
            for sa, sb in c[key][:examples]:
                lines += [
                    f"  {sa.id}",
                    f"    標註：{sa.ref}",
                    f"    A：{sa.pred}",
                    f"    B：{sb.pred}",
                ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="錯誤分析（讀 id\\tref\\tpred 的 tsv）")
    parser.add_argument("tsv")
    parser.add_argument("--compare", help="另一個 tsv（同一個 split），逐筆比較與 McNemar 檢定")
    parser.add_argument("--min-count", type=int, default=20, help="token 錯誤率的最少出現次數")
    parser.add_argument("--top", type=int, default=15)
    parser.add_argument("--examples", type=int, default=10)
    parser.add_argument(
        "--exclude-refs",
        nargs="+",
        default=[],
        help="剔除標註出現在這些 id\\tlatex tsv（例如預訓練資料）的樣本，只分析其餘的",
    )
    args = parser.parse_args(argv)

    samples = read_predictions(args.tsv)
    print(f"===== {Path(args.tsv).name} =====")
    excluded = load_refs(args.exclude_refs)
    if excluded:
        n = len(samples)
        samples = [s for s in samples if s.ref not in excluded]
        print(
            f"剔除標註出現在 {'、'.join(args.exclude_refs)} 的 {n - len(samples)} 筆，"
            f"只分析其餘 {len(samples)} 筆"
        )
    print(
        format_report(
            analyze(samples, min_count=args.min_count, top=args.top), examples=args.examples
        )
    )
    if args.compare:
        other = [s for s in read_predictions(args.compare) if s.ref not in excluded]
        print()
        print(
            format_compare(
                compare(samples, other),
                Path(args.tsv).name,
                Path(args.compare).name,
                examples=min(args.examples, 5),
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
