"""把辨識結果交給 SymPy：能解析時給出計算或求解結果，否則回傳 None。

CLAUDE.md「Demo」：SymPy 能解析時才顯示計算或化簡結果；解析失敗就不顯示，不報錯。
解析用 SymPy 的 lark LaTeX parser（需要 ``lark`` 套件）。``simplify`` 可能很慢，
所以在子行程跑、超過 ``timeout`` 秒就結束子行程（``sympy_worker.py``）。不能用執行緒：
``9^{9^{9}}`` 這種大整數運算不釋放 GIL，背景執行緒算的時候整個書寫板伺服器都會卡住。
"""

import warnings

from src.data.normalize import normalize, tokenize
from src.demo.sympy_worker import SympyWorker

__all__ = ["evaluate"]

_worker = SympyWorker("src.demo.sympy_view:_evaluate", warm_up="1+1")


def _same(a: str, b: str) -> bool:
    return normalize(a).replace(" ", "") == normalize(b).replace(" ", "")


def _length(latex: str) -> int:
    return len(tokenize(normalize(latex)))


def _evaluate(latex: str) -> dict[str, str] | None:
    import sympy
    from sympy.parsing.latex import parse_latex

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        expr = parse_latex(latex, backend="lark")

    if isinstance(expr, sympy.Equality):
        free = sorted(expr.free_symbols, key=str)
        # 只解一個未知數；「k=1000」這種定義式解了也只是原式，不顯示
        if len(free) != 1 or (isinstance(expr.lhs, sympy.Symbol) and not expr.rhs.free_symbols):
            return None
        solutions = sympy.solve(expr, free[0])
        if not solutions:
            return None
        values = r",\ ".join(sympy.latex(s) for s in solutions)
        return {"kind": "solve", "latex": f"{sympy.latex(free[0])} = {values}"}
    if not isinstance(expr, sympy.Expr):  # 不等式、布林式等不顯示
        return None

    result = sympy.simplify(expr.doit())
    # 只在真的算出東西時列「= 結果」：
    # - 積分、級數、極限等求出來了；
    # - 算出有理數，且與輸入不同（parse 時已自動算完的 \sqrt{16} → 4 也算）；
    # - 其餘看運算數或 token 數有沒有變少（只重排成 \sqrt{2}+2 不算化簡；
    #   parse 時已化簡的 \sqrt{32}+\sqrt{32} → 8\sqrt{2} 要和輸入字串比）。
    pending = (sympy.Integral, sympy.Sum, sympy.Product, sympy.Limit, sympy.Derivative)
    if expr.has(*pending):
        changed = not result.has(*pending)
    elif result.is_Rational:
        changed = not _same(sympy.latex(result), latex)
    else:
        fewer_ops = sympy.count_ops(result) < sympy.count_ops(expr)
        changed = fewer_ops or _length(sympy.latex(result)) < _length(latex)
    parts = []
    if changed:
        parts.append(f"= {sympy.latex(result)}")
    # 非有理數的數值附上近似值（輸入本身就是小數時不必）
    if result.is_number and not result.is_Rational and not result.is_Float and result.is_finite:
        parts.append(rf"\approx {sympy.latex(result.evalf(6))}")
    if not parts:
        return None
    return {"kind": "value", "latex": r"\quad ".join(parts)}


def evaluate(latex: str, timeout: float = 2.0) -> dict[str, str] | None:
    """回傳 ``{"kind": "solve" | "value", "latex": ...}``；解析失敗、逾時或沒有新資訊時回傳 None。

    - ``solve``：只有一個未知數的等式，例如 ``x^{2}-5x+6=0`` → ``x = 2,\\ 3``。
    - ``value``：其餘式子算出化簡結果（與輸入相同就不列）；非有理數的數值另附近似值。
    """
    if not latex.strip():
        return None
    # 解析失敗、逾時、SymPy 內部錯誤都一樣回傳 None：不顯示
    return _worker.evaluate(latex, timeout)
