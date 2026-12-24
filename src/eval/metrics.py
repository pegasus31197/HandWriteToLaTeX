"""評估指標。【凍結】唯一實作。

流程：預測與標註都先 ``normalize`` 再 ``tokenize``，然後在 token 層比較。
所有指標回傳 0–1 的小數（顯示時再乘 100）。

- ExpRate：token 序列完全相同的比例。
- within_k：token edit distance ≤ k 的比例（含完全正確）。
- SER：Σ edit distance / Σ 標註 token 數（corpus-level，不含特殊 token）。

test set 不剔除任何樣本（包含超過 max_len 的），分母固定為樣本總數。
本模組是純 Python，不可 import torch。
"""

from collections.abc import Sequence

from src.data.normalize import normalize, tokenize

__all__ = ["compute_metrics", "edit_distance", "exp_rate", "ser", "to_tokens", "within_k"]


def to_tokens(latex: str) -> list[str]:
    """評估用的 token 序列：``tokenize(normalize(latex))``。"""
    return tokenize(normalize(latex))


def edit_distance(a: Sequence[str], b: Sequence[str]) -> int:
    """Levenshtein 距離：插入、刪除、替換的 cost 皆為 1。"""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, start=1):
        cur = [i]
        for j, y in enumerate(b, start=1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def _distances(preds: Sequence[str], refs: Sequence[str]) -> tuple[list[int], int]:
    """回傳每筆的 edit distance 與標註 token 總數。"""
    if isinstance(preds, str) or isinstance(refs, str):
        raise TypeError("preds 與 refs 必須是字串的 list，不是單一字串")
    if len(preds) != len(refs):
        raise ValueError(f"preds 與 refs 長度不同：{len(preds)} vs {len(refs)}")
    if not refs:
        raise ValueError("preds 與 refs 不可為空")
    dists, total_ref = [], 0
    for pred, ref in zip(preds, refs, strict=True):
        ref_tokens = to_tokens(ref)
        dists.append(edit_distance(to_tokens(pred), ref_tokens))
        total_ref += len(ref_tokens)
    if total_ref == 0:
        raise ValueError("標註 token 總數為 0，無法計算指標")
    return dists, total_ref


def exp_rate(preds: Sequence[str], refs: Sequence[str]) -> float:
    """完全正確的比例。"""
    return within_k(preds, refs, 0)


def within_k(preds: Sequence[str], refs: Sequence[str], k: int) -> float:
    """edit distance ≤ k 的比例。"""
    if k < 0:
        raise ValueError(f"k 必須 ≥ 0，實際是 {k}")
    dists, _ = _distances(preds, refs)
    return sum(d <= k for d in dists) / len(dists)


def ser(preds: Sequence[str], refs: Sequence[str]) -> float:
    """Symbol error rate（corpus-level）：Σ edit distance / Σ 標註 token 數。"""
    dists, total_ref = _distances(preds, refs)
    return sum(dists) / total_ref


def compute_metrics(preds: Sequence[str], refs: Sequence[str]) -> dict[str, float]:
    """一次算完主表的所有指標（edit distance 只算一次）。"""
    dists, total_ref = _distances(preds, refs)
    n = len(dists)
    return {
        "exp_rate": sum(d == 0 for d in dists) / n,
        "within_1": sum(d <= 1 for d in dists) / n,
        "within_2": sum(d <= 2 for d in dists) / n,
        "ser": sum(dists) / total_ref,
    }
