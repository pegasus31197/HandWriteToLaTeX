"""LaTeX 正規化與 tokenizer。【凍結】唯一實作，規則見 CLAUDE.md。

對外 API：

- ``normalize(latex, *, strict=False) -> str``：把 LaTeX 字串轉成正規形式。
- ``tokenize(latex) -> list[str]``：純切分，不做正規化，vocab 以外的 token 原樣保留。

評估與建 vocab 一律使用 ``tokenize(normalize(s))``。

本模組是純 Python（只用標準函式庫），不可 import torch。
"""

import re
from dataclasses import dataclass, field

__all__ = ["FUNCTION_NAMES", "normalize", "tokenize"]

# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------

_ENV_RE = re.compile(r"\\(begin|end)\s*\{([A-Za-z]+\*?)\}")
_CONTROL_WORD_RE = re.compile(r"\\[A-Za-z]+")
_IS_CONTROL_WORD = re.compile(r"\\[A-Za-z]+\Z")


def tokenize(latex: str) -> list[str]:
    """把 LaTeX 字串切成 token，不做任何正規化。

    - 控制字（``\\frac``、``\\alpha``）為一個 token。
    - 控制符號（``\\{``、``\\\\``、``\\,``）為一個 token；反斜線加空白記為 ``"\\ "``。
    - ``\\begin{name}``、``\\end{name}`` 整串為一個 token。
    - 其餘每個字元一個 token，因此數字逐位切開。
    - 空白只當分隔，不產生 token。
    - vocab 以外的 token 原樣保留，不轉成 ``<unk>``（轉 id 請用 ``src.data.vocab``）。
    """
    tokens: list[str] = []
    i, n = 0, len(latex)
    while i < n:
        c = latex[i]
        if c.isspace():
            i += 1
            continue
        if c != "\\":
            tokens.append(c)
            i += 1
            continue
        m = _ENV_RE.match(latex, i)
        if m:
            tokens.append(f"\\{m.group(1)}{{{m.group(2)}}}")
            i = m.end()
            continue
        m = _CONTROL_WORD_RE.match(latex, i)
        if m:
            tokens.append(m.group(0))
            i = m.end()
            continue
        if i + 1 < n:
            nxt = latex[i + 1]
            tokens.append("\\ " if nxt.isspace() else "\\" + nxt)
            i += 2
        else:
            tokens.append("\\")
            i += 1
    return tokens


# ---------------------------------------------------------------------------
# 規則表
# ---------------------------------------------------------------------------

PRIME = r"\prime"

# LaTeX 內建的 32 個 log-like 運算子。
FUNCTION_NAMES = frozenset(
    "arccos arcsin arctan arg cos cosh cot coth csc deg det dim exp gcd hom inf ker "
    "lg lim liminf limsup ln log max min Pr sec sin sinh sup tan tanh".split()
)

# 參數是函數名時轉成函數指令：\mathrm{sin} → \sin。
_FUNCTION_WRAPPERS = frozenset({r"\mathrm", r"\operatorname", r"\text", r"\textrm"})

# 字型外殼一律剝掉（只保留 \mathbb）：\mathbf{v} → v。
_STRIP_WRAPPERS = _FUNCTION_WRAPPERS | frozenset(
    {
        r"\mathit",
        r"\mathbf",
        r"\mathsf",
        r"\mathtt",
        r"\mathcal",
        r"\mathfrak",
        r"\mathscr",
        r"\boldsymbol",
        r"\bm",
        r"\textit",
        r"\textbf",
        r"\textsf",
        r"\texttt",
        r"\mbox",
    }
)

# 直接刪除的 token。
_DROP_TOKENS = frozenset(
    {
        # 間距
        r"\,",
        r"\;",
        r"\!",
        r"\:",
        r"\>",
        "\\ ",
        "~",
        r"\quad",
        r"\qquad",
        # 樣式與上下限位置
        r"\displaystyle",
        r"\textstyle",
        r"\scriptstyle",
        r"\scriptscriptstyle",
        r"\limits",
        r"\nolimits",
        # 字型開關（{\rm d} 這類寫法）
        r"\rm",
        r"\bf",
        r"\it",
        r"\sf",
        r"\tt",
        r"\cal",
    }
)

# 定界符大小修飾：刪除，若後面緊接 "." （如 \left.）一併刪除。
_DELIMITER_SIZERS = frozenset(
    {r"\left", r"\right", r"\middle"}
    | {f"\\{size}{side}" for size in ("big", "Big", "bigg", "Bigg") for side in ("", "l", "r", "m")}
)

_SYNONYMS = {
    r"\dfrac": r"\frac",
    r"\tfrac": r"\frac",
    r"\le": r"\leq",
    r"\leqslant": r"\leq",
    r"\ge": r"\geq",
    r"\geqslant": r"\geq",
    r"\ne": r"\neq",
    r"\to": r"\rightarrow",
    r"\lt": "<",
    r"\gt": ">",
    r"\lbrace": r"\{",
    r"\rbrace": r"\}",
    r"\vert": "|",
    r"\lvert": "|",
    r"\rvert": "|",
    r"\mid": "|",
    r"\dots": r"\ldots",
}

# 參數一律加 {} 的指令及其必要參數個數。
_ARITY = {
    r"\frac": 2,
    r"\binom": 2,
    r"\overset": 2,
    r"\underset": 2,
    r"\stackrel": 2,
    r"\sqrt": 1,
    r"\mathbb": 1,
    r"\hat": 1,
    r"\widehat": 1,
    r"\tilde": 1,
    r"\widetilde": 1,
    r"\bar": 1,
    r"\overline": 1,
    r"\underline": 1,
    r"\vec": 1,
    r"\dot": 1,
    r"\ddot": 1,
    r"\check": 1,
    r"\breve": 1,
    r"\acute": 1,
    r"\grave": 1,
    r"\mathring": 1,
    r"\overrightarrow": 1,
    r"\overleftarrow": 1,
    r"\overbrace": 1,
    r"\underbrace": 1,
    r"\boxed": 1,
}


# ---------------------------------------------------------------------------
# 語法樹
# ---------------------------------------------------------------------------


@dataclass
class _Group:
    """``{...}``。

    ``closed=False``：輸入缺少 ``}``，輸出時照樣不補。
    ``bare=True``：輸入沒有 ``{}`` 且內容不合法，輸出時不補 ``{}``
    （補上的 ``}`` 會在下次解析時閉合內部未閉合的群組，使結果不冪等）。
    """

    children: list
    closed: bool = True
    bare: bool = False


@dataclass
class _Command:
    """帶必要參數的指令，例如 ``\\frac{a}{b}``、``\\sqrt[n]{x}``。"""

    name: str
    args: list[_Group]
    opt: _Group | None = None


@dataclass
class _Scripted:
    """帶上下標的 atom。``prime_tail`` 表示最後一個上標由 prime 產生，可與後續 ``^`` 合併。"""

    base: object | None
    scripts: list[tuple[str, _Group]] = field(default_factory=list)
    prime_tail: bool = False


class _Parser:
    def __init__(self, tokens: list[str], strict: bool) -> None:
        self.toks = tokens
        self.i = 0
        self.strict = strict
        self.n_errors = 0

    def error(self, msg: str) -> None:
        if self.strict:
            raise ValueError(f"{msg}（第 {self.i} 個 token）")
        self.n_errors += 1

    def peek(self) -> str | None:
        return self.toks[self.i] if self.i < len(self.toks) else None

    def parse(self) -> list:
        nodes, _ = self.parse_seq(in_group=False)
        return nodes

    def parse_seq(self, in_group: bool) -> tuple[list, bool]:
        nodes: list = []
        while self.i < len(self.toks):
            t = self.toks[self.i]
            if t == "}":
                self.i += 1
                if in_group:
                    return nodes, True
                self.error("多出的 '}'")
                nodes.append(t)
                continue
            if t in ("^", "_"):
                self.i += 1
                arg = self.parse_arg()
                if arg is None:
                    self.error(f"'{t}' 缺少參數")
                    nodes.append(t)
                else:
                    self.attach(nodes, t, arg)
                continue
            for node in self.parse_atom():
                self.push(nodes, node)
        if in_group:
            self.error("缺少 '}'")
        return nodes, not in_group

    def parse_arg(self) -> _Group | None:
        """讀取一個參數：``{...}`` 或下一個 atom（TeX 語意，只吃一個 token 或一個指令）。"""
        t = self.peek()
        if t is None or t in ("}", "^", "_", "\\"):
            return None
        if t == "{":
            self.i += 1
            children, closed = self.parse_seq(in_group=True)
            return _Group(children, closed)
        errors_before = self.n_errors
        nodes = self.parse_atom()
        return _Group(list(nodes), bare=self.n_errors > errors_before)

    def parse_atom(self) -> list:
        t = self.toks[self.i]
        self.i += 1
        if t == "{":
            children, closed = self.parse_seq(in_group=True)
            return [_Group(children, closed)]
        if t == "'":
            return [PRIME]
        if t == "\\":  # 只會出現在輸入結尾
            self.error("孤立的 '\\'")
            return [t]
        if t in _STRIP_WRAPPERS:
            return self.parse_wrapper(t)
        if t in _ARITY:
            return self.parse_command(t)
        return [t]

    def parse_wrapper(self, name: str) -> list:
        if name == r"\operatorname" and self.peek() == "*":
            self.i += 1
        errors_before = self.n_errors
        arg = self.parse_arg()
        if arg is None:
            self.error(f"{name} 缺少參數")
            return [name]
        if self.n_errors > errors_before:
            # 內容不合法時保留外殼：剝掉 {} 會改變相鄰關係，使結果不冪等。
            return [_Command(name, [arg])]
        letters = _letters(arg.children)
        if name in _FUNCTION_WRAPPERS and letters in FUNCTION_NAMES:
            return ["\\" + letters]
        return arg.children

    def parse_command(self, name: str) -> list:
        opt = None
        if name == r"\sqrt" and self.peek() == "[":
            end = self.find_bracket_end()
            if end is None:
                self.error(r"\sqrt 的 '[' 缺少 ']'")
                return [name]
            sub = _Parser(self.toks[self.i + 1 : end], self.strict)
            opt = _Group(sub.parse())
            self.n_errors += sub.n_errors
            self.i = end + 1
        args = []
        for _ in range(_ARITY[name]):
            arg = self.parse_arg()
            if arg is None:
                self.error(f"{name} 缺少參數")
                break
            args.append(arg)
        return [_Command(name, args, opt)]

    def find_bracket_end(self) -> int | None:
        """從目前的 '[' 找到同層的 ']'；遇到所在群組的 '}' 則視為找不到。"""
        brace = bracket = 0
        for j in range(self.i + 1, len(self.toks)):
            t = self.toks[j]
            if t == "{":
                brace += 1
            elif t == "}":
                if brace == 0:
                    return None
                brace -= 1
            elif brace == 0 and t == "[":
                bracket += 1
            elif brace == 0 and t == "]":
                if bracket == 0:
                    return j
                bracket -= 1
        return None

    def push(self, nodes: list, node: object) -> None:
        """把 atom 加到序列尾端，處理 prime 與（字型外殼剝掉後）base 為空或 prime 的上下標。"""
        if node == PRIME:
            last = nodes[-1] if nodes else None
            if isinstance(last, _Scripted) and last.prime_tail:
                last.scripts[-1][1].children.append(PRIME)
            elif last is None or last == PRIME:
                nodes.append(PRIME)
            else:
                self.attach(nodes, "^", _Group([PRIME]), from_prime=True)
            return
        if isinstance(node, _Scripted) and node.base in (None, PRIME) and nodes:
            # 剝掉外殼後換了相鄰的 atom：依輸出順序重新掛上去，結果才會與重新解析輸出相同。
            if node.base == PRIME:
                self.push(nodes, PRIME)
            for kind in ("_", "^"):
                for k, group in node.scripts:
                    if k == kind:
                        self.attach(nodes, k, group)
            return
        nodes.append(node)

    def attach(self, nodes: list, kind: str, group: _Group, from_prime: bool = False) -> None:
        last = nodes[-1] if nodes else None
        if isinstance(last, _Scripted):
            target = last
        else:
            target = _Scripted(base=nodes.pop() if nodes else None)
            nodes.append(target)
        if kind == "^" and target.prime_tail and not from_prime:
            # TeX：f'^{2} 等於 f^{\prime 2}
            prime_group = target.scripts[-1][1]
            prime_group.children.extend(group.children)
            prime_group.closed = group.closed
            target.prime_tail = False
            return
        if any(k == kind for k, _ in target.scripts):
            self.error("重複的上標" if kind == "^" else "重複的下標")
        target.scripts.append((kind, group))
        target.prime_tail = from_prime


def _letters(children: list) -> str | None:
    if children and all(
        isinstance(c, str) and len(c) == 1 and c.isascii() and c.isalpha() for c in children
    ):
        return "".join(children)
    return None


def _emit(node: object, out: list[str]) -> None:
    if isinstance(node, str):
        out.append(node)
    elif isinstance(node, _Group):
        if not node.bare:
            out.append("{")
        for child in node.children:
            _emit(child, out)
        if node.closed and not node.bare:
            out.append("}")
    elif isinstance(node, _Command):
        out.append(node.name)
        if node.opt is not None:
            out.append("[")
            for child in node.opt.children:
                _emit(child, out)
            out.append("]")
        for arg in node.args:
            _emit(arg, out)
    elif isinstance(node, _Scripted):
        if node.base is not None:
            _emit(node.base, out)
        for kind in ("_", "^"):  # 下標一律在上標前
            for k, group in node.scripts:
                if k == kind:
                    out.append(kind)
                    _emit(group, out)
    else:  # pragma: no cover
        raise TypeError(f"未知的節點型別：{type(node)!r}")


def _preprocess(tokens: list[str]) -> list[str]:
    """token 層的規則：刪除修飾與間距、同義指令統一。"""
    out: list[str] = []
    i, n = 0, len(tokens)
    while i < n:
        t = tokens[i]
        i += 1
        if t in _DELIMITER_SIZERS:
            if i < n and tokens[i] == ".":
                i += 1
            continue
        if t in _DROP_TOKENS:
            continue
        out.append(_SYNONYMS.get(t, t))
    return _merge_not_equal(out)


def _merge_not_equal(tokens: list[str]) -> list[str]:
    """``\\not =`` → ``\\neq``。剝掉字型外殼後可能產生新的相鄰，所以輸出前會再做一次。"""
    out: list[str] = []
    for t in tokens:
        if t == "=" and out and out[-1] == r"\not":
            out[-1] = r"\neq"
        else:
            out.append(t)
    return out


def _join(tokens: list[str]) -> str:
    """接回字串；只在「控制字後接英文字母」時留一個空白（\\alpha b ≠ \\alphab）。"""
    parts: list[str] = []
    prev = ""
    for t in tokens:
        if parts and _IS_CONTROL_WORD.match(prev) and t[0].isascii() and t[0].isalpha():
            parts.append(" ")
        parts.append(t)
        prev = t
    return "".join(parts)


def _normalize_tokens(tokens: list[str], strict: bool) -> str | None:
    """樹狀正規化。結果只取決於前處理後的 token 序列。lenient 時巢狀過深回傳 None。"""
    try:
        nodes = _Parser(tokens, strict).parse()
    except RecursionError:
        if strict:
            raise ValueError("巢狀層數過深") from None
        return None
    out: list[str] = []
    for node in nodes:
        _emit(node, out)
    return _join(_merge_not_equal(out))


def normalize(latex: str, *, strict: bool = False) -> str:
    """把 LaTeX 字串轉成正規形式（規則見 CLAUDE.md「LaTeX 正規化」）。

    Args:
        latex: 原始 LaTeX，可為標註或模型輸出。
        strict: True 時遇到括號不成對、上下標或指令缺參數、重複上下標、孤立的 ``\\``，
            或正規化結果再正規化會改變，就拋 ``ValueError``，供資料管線檢查標註。
            False（預設）時永不拋例外，供評估使用：不合法的部分原樣保留；若樹狀正規化的
            結果不穩定，整條只套用 token 層的規則（刪修飾與間距、同義指令）。
            strict 沒有拋例外時，兩種模式的結果相同。

    Returns:
        正規化後的字串；``tokenize`` 它即得到評估用的 token 序列。保證
        ``normalize(normalize(s)) == normalize(s)``：樹狀正規化只取決於前處理後的
        token 序列，而 token 層的輸出前處理後仍是同一個序列，所以第二次一定走同一條路。
    """
    tokens = _preprocess(tokenize(latex))
    out = _normalize_tokens(tokens, strict=strict)
    if out is not None and _normalize_tokens(_preprocess(tokenize(out)), strict=False) == out:
        return out
    if strict:
        raise ValueError("正規化結果不穩定（再正規化一次會改變）")
    return _join(tokens)
