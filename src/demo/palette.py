"""符號編輯器的元件庫：由 vocab.txt 產生，分類後給前端拖曳（負責：joe20051119）。

每個元件是 ``{"label": 顯示文字, "tokens": [...], "title": LaTeX}``；
結構類（分數、根號、上下標、括號）一次插入多個 token，例如 ``\\frac { } { }``。
vocab 以外的 token（例如 TrOCR 輸出的符號）在方塊上照樣能顯示與刪除。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.data.normalize import tokenize

__all__ = ["GREEK_COMMANDS", "SPECIAL_TOKENS", "build_palette", "token_label"]

SPECIAL_TOKENS = {"<pad>", "<sos>", "<eos>", "<unk>"}

# 希臘字母：(名稱, 小寫 token, 小寫顯示, 大寫 token, 大寫顯示)。
# LaTeX 沒有 \Alpha、\omicron 等指令，這些字母和拉丁字母長得一樣，就用拉丁字母的 token。
GREEK_LETTERS: list[tuple[str, str, str, str, str]] = [
    ("alpha", "\\alpha", "α", "A", "Α"), ("beta", "\\beta", "β", "B", "Β"),
    ("gamma", "\\gamma", "γ", "\\Gamma", "Γ"), ("delta", "\\delta", "δ", "\\Delta", "Δ"),
    ("epsilon", "\\epsilon", "ϵ", "E", "Ε"), ("zeta", "\\zeta", "ζ", "Z", "Ζ"),
    ("eta", "\\eta", "η", "H", "Η"), ("theta", "\\theta", "θ", "\\Theta", "Θ"),
    ("iota", "\\iota", "ι", "I", "Ι"), ("kappa", "\\kappa", "κ", "K", "Κ"),
    ("lambda", "\\lambda", "λ", "\\Lambda", "Λ"), ("mu", "\\mu", "μ", "M", "Μ"),
    ("nu", "\\nu", "ν", "N", "Ν"), ("xi", "\\xi", "ξ", "\\Xi", "Ξ"),
    ("omicron", "o", "ο", "O", "Ο"), ("pi", "\\pi", "π", "\\Pi", "Π"),
    ("rho", "\\rho", "ρ", "P", "Ρ"), ("sigma", "\\sigma", "σ", "\\Sigma", "Σ"),
    ("tau", "\\tau", "τ", "T", "Τ"), ("upsilon", "\\upsilon", "υ", "\\Upsilon", "Υ"),
    ("phi", "\\phi", "ϕ", "\\Phi", "Φ"), ("chi", "\\chi", "χ", "X", "Χ"),
    ("psi", "\\psi", "ψ", "\\Psi", "Ψ"), ("omega", "\\omega", "ω", "\\Omega", "Ω"),
]  # fmt: skip
GREEK_VARIANTS: list[tuple[str, str]] = [
    ("\\varepsilon", "ε"), ("\\vartheta", "ϑ"), ("\\varphi", "φ"), ("\\varpi", "ϖ"),
    ("\\varrho", "ϱ"), ("\\varsigma", "ς"),
]  # fmt: skip
# 所有希臘字母指令（SymPy 解析也用這份）
GREEK_COMMANDS: list[str] = [
    t for _, lo, _, up, _ in GREEK_LETTERS for t in (lo, up) if t.startswith("\\")
] + [t for t, _ in GREEK_VARIANTS]

LABELS = {
    **{lo: lo_l for _, lo, lo_l, _, _ in GREEK_LETTERS if lo.startswith("\\")},
    **{up: up_l for _, _, _, up, up_l in GREEK_LETTERS if up.startswith("\\")},
    **dict(GREEK_VARIANTS),
    "\\times": "×", "\\div": "÷", "\\cdot": "·", "\\pm": "±", "\\prime": "′",
    "\\leq": "≤", "\\geq": "≥", "\\neq": "≠", "\\in": "∈", "\\rightarrow": "→",
    "\\infty": "∞", "\\forall": "∀", "\\exists": "∃", "\\ldots": "…", "\\cdots": "⋯",
    "\\sum": "∑", "\\int": "∫", "\\sqrt": "√", "\\frac": "frac", "\\{": "{", "\\}": "}",
    "\\lim": "lim", "\\sin": "sin", "\\cos": "cos", "\\tan": "tan", "\\log": "log",
}  # fmt: skip

GROUPS: list[tuple[str, list[str]]] = [
    ("數字", list("0123456789") + ["."]),
    ("運算", ["+", "-", "\\times", "\\div", "\\cdot", "/", "\\pm", "!", "\\prime"]),
    ("關係", ["=", "<", ">", "\\leq", "\\geq", "\\neq", "\\in", "\\rightarrow"]),
    ("函數與大型運算", ["\\sin", "\\cos", "\\tan", "\\log", "\\lim", "\\sum", "\\int",
                       "\\infty"]),
    ("其他", [",", "\\ldots", "\\cdots", "\\forall", "\\exists"]),
]  # fmt: skip

# 結構元件：一次插入多個 token（空的 {} 是待填的位置）
TEMPLATES: list[tuple[str, str, str]] = [
    ("a/b 分數", "\\frac{}{}", "分數"),
    ("√ 根號", "\\sqrt{}", "根號"),
    ("ⁿ√ n 次根", "\\sqrt[]{}", "n 次方根"),
    ("x² 上標", "^{}", "上標"),
    ("x₂ 下標", "_{}", "下標"),
    ("( )", "()", "小括號"),
    ("[ ]", "[]", "中括號"),
    ("{ }", "\\{\\}", "大括號"),
    ("| |", "||", "絕對值"),
    ("{ } 群組", "{}", "群組（上下標、分數的參數）"),
    ("∑ᵢⁿ", "\\sum_{}^{}", "加總（含上下限）"),
    ("∫ₐᵇ", "\\int_{}^{}", "積分（含上下限）"),
    ("lim", "\\lim_{\\rightarrow}", "極限"),
]


def token_label(tok: str) -> str:
    return LABELS.get(tok, tok)


OOV_NOTE = "（模型詞彙外：模型不會輸出這個符號，只能手動放入）"


def _item(
    tok: str,
    have: set[str],
    *,
    label: str | None = None,
    title: str | None = None,
    case: str | None = None,
) -> dict[str, Any]:
    item: dict[str, Any] = {
        "label": label or token_label(tok),
        "tokens": [tok],
        "title": title or tok,
    }
    if tok not in have:
        item["oov"] = True
        item["title"] += OOV_NOTE
    if case:
        item["case"] = case
    return item


def _letters(have: set[str]) -> dict[str, Any]:
    lower = [_item(c, have, case="lower") for c in "abcdefghijklmnopqrstuvwxyz"]
    upper = [_item(c, have, case="upper") for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"]
    return {"group": "英文字母", "toggle": True, "items": lower + upper}


def _greek(have: set[str]) -> dict[str, Any]:
    lower, upper = [], []
    for name, lo, lo_label, up, up_label in GREEK_LETTERS:
        lo_title = lo if lo.startswith("\\") else f"{lo}（{name}，LaTeX 用拉丁字母 {lo}）"
        up_title = up if up.startswith("\\") else f"{up}（大寫 {name}，LaTeX 用拉丁字母 {up}）"
        lower.append(_item(lo, have, label=lo_label, title=lo_title, case="lower"))
        upper.append(_item(up, have, label=up_label, title=up_title, case="upper"))
    lower += [_item(t, have, case="lower") for t, _ in GREEK_VARIANTS]
    return {"group": "希臘字母", "toggle": True, "items": lower + upper}


def build_palette(vocab_file: str | Path) -> list[dict[str, Any]]:
    """``[{"group", "items", "toggle"?}, ...]``。

    字母類（``toggle``）每個元件帶 ``case``（lower / upper），前端用按鈕切換大小寫；
    英文與希臘字母全部列出，vocab 以外的標 ``oov``（模型不會輸出，只能手動放入）。
    其餘分類只收 vocab 裡有的 token。
    """
    vocab = [
        line.strip()
        for line in Path(vocab_file).read_text(encoding="utf-8").splitlines()
        if line.strip() and line.strip() not in SPECIAL_TOKENS
    ]
    have = set(vocab)
    used: set[str] = set()
    groups: list[dict[str, Any]] = [
        {
            "group": "結構",
            "items": [
                {"label": label, "tokens": tokenize(latex), "title": title}
                for label, latex, title in TEMPLATES
                if set(tokenize(latex)) <= have
            ],
        }
    ]
    used |= {"{", "}", "^", "_", "(", ")", "[", "]", "|", "\\frac", "\\sqrt", "\\{", "\\}"}
    groups.append(_letters(have))
    groups.append(_greek(have))
    for name, toks in GROUPS:
        items = [_item(t, have) for t in toks if t in have]
        used |= {t for t in toks if t in have}
        if items:
            groups.append({"group": name, "items": items})
    for g in groups:
        used |= {t for it in g["items"] for t in it["tokens"]}
    rest = [t for t in vocab if t not in used]
    if rest:
        groups.append({"group": "未分類", "items": [_item(t, have) for t in rest]})
    return groups
