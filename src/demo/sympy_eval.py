"""把辨識出的 LaTeX 交給 SymPy 計算或化簡（負責：joe20051119）。

CLAUDE.md「Demo」：SymPy 能解析時才顯示結果；解析失敗就不顯示，不報錯。

``sympy.parsing.latex`` 需要 antlr4 或 lark，``requirements.txt`` 沒有，所以這裡對
``normalize`` 過的 token（vocab.txt 的符號集）寫一個小型遞迴下降 parser：

- 數字、字母（含下標 ``x_{1}`` → 符號 ``x_1``）、希臘字母、``\\pi``、``\\infty``、``e^{...}``
- ``+ - \\pm \\times \\cdot \\div /``、隱含乘法、``^``、``!``、``\\frac``、``\\sqrt[n]{}``
- ``( ) [ ] \\{ \\}``、``| |``（絕對值）、``\\sin \\cos \\tan \\log``（可接 ``^{n}``）
- 關係：``= < > \\leq \\geq \\neq``；只有 ``=`` 會解方程式

``\\int``、``\\sum``、``\\lim``、``\\ldots`` 等不支援的 token 一律視為無法解析（回傳 None）。
"""

from __future__ import annotations

from dataclasses import dataclass

import sympy as sp

from src.data.normalize import normalize, tokenize
from src.demo.palette import GREEK_COMMANDS

__all__ = ["SympyResult", "evaluate", "to_sympy"]

GREEK = set(GREEK_COMMANDS) - {"\\pi"}  # \pi 是常數，另外處理
FUNCS = {"\\sin": sp.sin, "\\cos": sp.cos, "\\tan": sp.tan, "\\log": sp.log, "\\ln": sp.log}
RELATIONS = {"=", "<", ">", "\\leq", "\\geq", "\\neq"}
MUL_OPS = {"\\times", "\\cdot", "\\div", "/"}
OPEN_CLOSE = {"(": ")", "[": "]", "\\{": "\\}"}
MAX_TOKENS = 80


class ParseError(ValueError):
    pass


class _Parser:
    def __init__(self, tokens: list[str]) -> None:
        self.t = tokens
        self.i = 0
        self.symbols: dict[str, sp.Symbol] = {}

    # ---- 基本操作 ----
    def peek(self, k: int = 0) -> str | None:
        j = self.i + k
        return self.t[j] if j < len(self.t) else None

    def take(self, expect: str | None = None) -> str:
        tok = self.peek()
        if tok is None or (expect is not None and tok != expect):
            raise ParseError(f"預期 {expect!r}，得到 {tok!r}")
        self.i += 1
        return tok

    def sym(self, name: str) -> sp.Symbol:
        if name not in self.symbols:
            self.symbols[name] = sp.Symbol(name)
        return self.symbols[name]

    # ---- 文法 ----
    def relation(self) -> sp.Basic:
        left = self.expr()
        tok = self.peek()
        if tok in RELATIONS:
            self.take()
            right = self.expr()
            if self.peek() in RELATIONS:
                raise ParseError("不支援連續的關係式")
            return {
                "=": sp.Eq,
                "<": sp.Lt,
                ">": sp.Gt,
                "\\leq": sp.Le,
                "\\geq": sp.Ge,
                "\\neq": sp.Ne,
            }[tok](left, right, evaluate=False)
        return left

    def expr(self) -> sp.Expr:
        if self.peek() == "\\pm":
            raise ParseError("不支援 ±")
        value = self.term()
        while self.peek() in ("+", "-"):
            op = self.take()
            rhs = self.term()
            value = value + rhs if op == "+" else value - rhs
        if self.peek() == "\\pm":
            raise ParseError("不支援 ±")
        return value

    def starts_atom(self, tok: str | None) -> bool:
        if tok is None:
            return False
        return (
            tok.isdigit()
            or (len(tok) == 1 and tok.isalpha())
            or tok in GREEK
            or tok in FUNCS
            or tok in OPEN_CLOSE
            or tok in ("\\frac", "\\sqrt", "\\pi", "\\infty", "|")
        )

    def term(self) -> sp.Expr:
        value = self.unary()
        while True:
            tok = self.peek()
            if tok in MUL_OPS:
                self.take()
                rhs = self.unary()
                value = value / rhs if tok in ("\\div", "/") else value * rhs
            elif self.starts_atom(tok) and not (tok == "|" and self.in_abs):
                value = value * self.postfix()  # 隱含乘法：2x、x(y+1)
            else:
                return value

    in_abs = False

    def unary(self) -> sp.Expr:
        if self.peek() == "-":
            self.take()
            return -self.unary()
        if self.peek() == "+":
            self.take()
            return self.unary()
        return self.postfix()

    def group(self) -> sp.Expr:
        """``{ ... }`` 或單一 atom（normalize 後參數都包了 ``{}``）。"""
        if self.peek() == "{":
            self.take("{")
            value = self.expr()
            self.take("}")
            return value
        return self.atom()

    def postfix(self) -> sp.Expr:
        start = self.peek()
        value = self.atom()
        if self.peek() == "_":
            self.take()
            sub = self.subscript_text()
            if not (isinstance(value, sp.Symbol) and start is not None):
                raise ParseError("下標只能接在變數後面")
            value = self.sym(f"{value.name}_{sub}")
        if self.peek() == "^":
            self.take()
            exponent = self.group()
            value = sp.E**exponent if value == self.symbols.get("e") else value**exponent
        if self.peek() == "!":
            self.take()
            if self.peek() == "!":
                self.take()
                value = sp.factorial2(value)
            else:
                value = sp.factorial(value)
        return value

    def subscript_text(self) -> str:
        if self.peek() != "{":
            return self.take()
        self.take("{")
        parts = []
        while self.peek() not in ("}", None):
            parts.append(self.take().lstrip("\\"))
        self.take("}")
        if not parts:
            raise ParseError("空的下標")
        return "".join(parts)

    def atom(self) -> sp.Expr:
        tok = self.peek()
        if tok is None:
            raise ParseError("算式不完整")
        if tok.isdigit():
            digits = self.take()
            while self.peek() is not None and self.peek().isdigit():
                digits += self.take()
            if self.peek() == "." and (self.peek(1) or "").isdigit():
                self.take()
                digits += "."
                while self.peek() is not None and self.peek().isdigit():
                    digits += self.take()
                return sp.Rational(digits)
            return sp.Integer(digits)
        if len(tok) == 1 and tok.isalpha():
            self.take()
            return self.sym(tok)
        if tok in GREEK:
            self.take()
            return self.sym(tok[1:])
        if tok == "\\pi":
            self.take()
            return sp.pi
        if tok == "\\infty":
            self.take()
            return sp.oo
        if tok in OPEN_CLOSE:
            self.take()
            value = self.expr()
            self.take(OPEN_CLOSE[tok])
            return value
        if tok == "|":
            self.take()
            outer, self.in_abs = self.in_abs, True
            value = self.expr()
            self.in_abs = outer
            self.take("|")
            return sp.Abs(value)
        if tok == "\\frac":
            self.take()
            num = self.group()
            den = self.group()
            return num / den
        if tok == "\\sqrt":
            self.take()
            index = None
            if self.peek() == "[":
                self.take("[")
                index = self.expr()
                self.take("]")
            radicand = self.group()
            return sp.sqrt(radicand) if index is None else sp.root(radicand, index)
        if tok in FUNCS:
            self.take()
            base = power = None
            if tok == "\\log" and self.peek() == "_":
                self.take()
                base = self.group()
            if self.peek() == "^":
                self.take()
                power = self.group()
            arg = self.postfix()
            value = sp.log(arg, base) if base is not None else FUNCS[tok](arg)
            return value**power if power is not None else value
        raise ParseError(f"不支援的 token：{tok}")


def to_sympy(latex: str) -> sp.Basic:
    """LaTeX（會先 normalize）→ SymPy 物件；不支援或不合法時拋 ``ValueError``。"""
    tokens = tokenize(normalize(latex))
    if not tokens:
        raise ParseError("空的算式")
    if len(tokens) > MAX_TOKENS:
        raise ParseError("算式太長")
    p = _Parser(tokens)
    with sp.evaluate(False):  # 保留原樣（x+x 不先合併），化簡留給 evaluate()
        value = p.relation()
    if p.peek() is not None:
        raise ParseError(f"多出來的 token：{p.peek()}")
    return value


@dataclass(frozen=True)
class SympyResult:
    kind: str  # "value"、"simplify"、"solve"、"check"、"relation"
    latex: str  # 結果的 LaTeX
    text: str  # 給人看的說明（中文）


def _numeric(expr: sp.Expr) -> str | None:
    """不是整數時的近似值（例如 √2 ≈ 1.4142136）；整數或算不出數值時回傳 None。"""
    if expr.is_Integer or expr in (sp.oo, -sp.oo, sp.zoo):
        return None
    try:
        value = sp.N(expr, 8)
    except (TypeError, ValueError):
        return None
    return sp.latex(value) if value.is_number else None


def evaluate(latex: str) -> SympyResult | None:
    """能解析就回傳計算 / 化簡 / 解方程式的結果，否則 None（不拋例外）。"""
    try:
        expr = to_sympy(latex)
        if isinstance(expr, sp.Eq):
            diff = sp.simplify(expr.lhs - expr.rhs)
            free = sorted(diff.free_symbols, key=lambda s: s.name)
            if not free:
                ok = diff == 0
                return SympyResult("check", "\\text{成立}" if ok else "\\text{不成立}", "驗算")
            target = free[0] if len(free) == 1 else None
            if target is None:
                for name in ("x", "y", "z", "t", "n"):
                    target = next((s for s in free if s.name == name), None)
                    if target:
                        break
            if target is None:
                return None
            sols = sp.solve(sp.Eq(expr.lhs, expr.rhs), target)
            if not sols:
                return SympyResult("solve", "\\varnothing", f"解 {target}：無解")
            body = ",\\ ".join(f"{sp.latex(target)} = {sp.latex(s)}" for s in sols)
            return SympyResult("solve", body, f"解 {target}")
        if isinstance(expr, sp.core.relational.Relational):
            simplified = sp.simplify(expr)
            if simplified in (sp.true, sp.false):
                text = "\\text{成立}" if simplified == sp.true else "\\text{不成立}"
                return SympyResult("check", text, "驗算")
            return SympyResult("relation", sp.latex(simplified), "化簡")
        if not expr.free_symbols:
            exact = sp.simplify(expr)
            if exact.has(sp.zoo, sp.nan):  # 例如 1/0：不顯示
                return None
            approx = _numeric(exact)
            body = sp.latex(exact) + (f" \\approx {approx}" if approx else "")
            return SympyResult("value", body, "計算")
        simplified = sp.simplify(expr)
        factored = sp.factor(simplified)
        shown = sp.latex(expr)
        if factored != simplified and sp.latex(factored) != shown:
            return SympyResult("factor", sp.latex(factored), "因式分解")
        if sp.latex(simplified) != shown:
            return SympyResult("simplify", sp.latex(simplified), "化簡")
        return None  # 沒有更簡單的寫法就不顯示
    except Exception:  # noqa: BLE001 — 規格：解析或計算失敗都不顯示、不報錯
        return None
