"""標註清理：修正表與移除冗餘括號（CLAUDE.md「資料」）。

產生標註的順序：去掉外層 ``$`` → ``apply_fix``（修正表）→ ``normalize`` →
``strip_redundant_braces``。

- 修正表（``scripts/crohme2014_fixes.tsv``）：原始標註有錯的樣本，依筆跡判定的正確標註。
  每行 ``id\\t原始標註\\t修正後``；原始標註與實際讀到的不同時不套用，避免資料版本不同時改錯。
- 冗餘括號：``normalize`` 已把所有參數（``^``、``_``、``\\frac`` 等的參數）包成 ``{}``，
  其餘的 ``{...}`` 在手寫上看不出來，一律拿掉；拿掉後會變得不合法（例如
  ``{x^{2}}^{3}`` → ``x^{2}^{3}``）的那組保留。

``normalize.py`` 已凍結，所以這一步放在這裡，只用於產生標註，不在評估時套用。
本模組是純 Python，不可 import torch。
"""

from pathlib import Path

from src.data.normalize import _ARITY, normalize, tokenize

__all__ = ["Fix", "apply_fix", "load_fixes", "strip_redundant_braces"]

Fix = tuple[str, str]  # (原始標註, 修正後)


def load_fixes(path: str | Path) -> dict[str, Fix]:
    """讀修正表；``#`` 開頭的行與空行略過，id 重複時拋 ``ValueError``。"""
    fixes: dict[str, Fix] = {}
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.rstrip("\r\n")
            if not line.strip() or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) != 3:
                raise ValueError(f"{path}:{lineno} 應有 3 欄（id、原始標註、修正後）")
            sample_id, original, fixed = parts
            if sample_id in fixes:
                raise ValueError(f"{path}:{lineno} 重複的 id：{sample_id}")
            fixes[sample_id] = (original, fixed)
    return fixes


def apply_fix(sample_id: str, latex: str, fixes: dict[str, Fix]) -> tuple[str, bool | None]:
    """回傳 (標註, 狀態)：True = 已套用；False = 原始標註不符，未套用；None = 不在表內。"""
    if sample_id not in fixes:
        return latex, None
    original, fixed = fixes[sample_id]
    if latex.strip() != original.strip():
        return latex, False
    return fixed, True


def _matching_brace(tokens: list[str], start: int) -> int | None:
    depth = 0
    for j in range(start, len(tokens)):
        if tokens[j] == "{":
            depth += 1
        elif tokens[j] == "}":
            depth -= 1
            if depth == 0:
                return j
    return None


def _argument_braces(tokens: list[str]) -> set[int]:
    """參數的 ``{`` 的位置：``^``、``_`` 後面，以及 ``_ARITY`` 指令的必要參數。"""
    args: set[int] = set()
    n = len(tokens)
    for i, t in enumerate(tokens):
        if t in ("^", "_") and i + 1 < n and tokens[i + 1] == "{":
            args.add(i + 1)
        if t not in _ARITY:
            continue
        j = i + 1
        if t == r"\sqrt" and j < n and tokens[j] == "[":
            depth = 0
            while j < n:
                depth += tokens[j] == "["
                depth -= tokens[j] == "]"
                j += 1
                if depth == 0:
                    break
        for _ in range(_ARITY[t]):
            if j >= n or tokens[j] != "{":
                break
            args.add(j)
            end = _matching_brace(tokens, j)
            if end is None:
                break
            j = end + 1
    return args


def strip_redundant_braces(latex: str) -> str:
    """拿掉不是參數的 ``{...}``；輸入應為 ``normalize`` 過的字串，輸出也是。

    每拿掉一組就重新 ``normalize(strict=True)``；會拋例外的那組保留。
    輸入本身不合法（strict 會失敗）時原樣回傳。冪等。
    """
    tokens = tokenize(latex)
    result = latex
    changed = True
    while changed:
        changed = False
        args = _argument_braces(tokens)
        for i, t in enumerate(tokens):
            if t != "{" or i in args:
                continue
            end = _matching_brace(tokens, i)
            if end is None:
                continue
            candidate = tokens[:i] + tokens[i + 1 : end] + tokens[end + 1 :]
            try:
                result = normalize(" ".join(candidate), strict=True)
            except ValueError:
                continue
            tokens = tokenize(result)
            changed = True
            break
    return result
