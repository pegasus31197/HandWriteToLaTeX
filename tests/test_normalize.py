"""normalize / tokenize 的規則測試。【凍結】每條規則至少 2 個 case。"""

import random

import pytest

from src.data.normalize import FUNCTION_NAMES, normalize, tokenize


def check(raw: str, expected: str) -> None:
    out = normalize(raw)
    assert out == expected
    assert normalize(out) == out, "normalize 必須冪等"


# ---------------------------------------------------------------------------
# tokenize：純切分
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("latex", "tokens"),
    [
        ("123", ["1", "2", "3"]),
        ("3.14", ["3", ".", "1", "4"]),
        (r"\frac{12}{345}", [r"\frac", "{", "1", "2", "}", "{", "3", "4", "5", "}"]),
        ("x^{10}", ["x", "^", "{", "1", "0", "}"]),
    ],
)
def test_tokenize_digits_split(latex, tokens):
    assert tokenize(latex) == tokens


@pytest.mark.parametrize(
    ("latex", "tokens"),
    [
        (r"\frac{x}{y}", [r"\frac", "{", "x", "}", "{", "y", "}"]),
        (r"\alpha b", [r"\alpha", "b"]),
        (r"\alphab", [r"\alphab"]),
        (r"\alpha2", [r"\alpha", "2"]),
        (r"\{ \} \\ \,", [r"\{", r"\}", "\\\\", r"\,"]),
        (r"a \ b", ["a", "\\ ", "b"]),
        ("ab", ["a", "b"]),
    ],
)
def test_tokenize_commands_and_symbols(latex, tokens):
    assert tokenize(latex) == tokens


@pytest.mark.parametrize(
    ("latex", "tokens"),
    [
        (r"\sqrt[3]{x}", [r"\sqrt", "[", "3", "]", "{", "x", "}"]),
        (r"\sqrt[n]{1}", [r"\sqrt", "[", "n", "]", "{", "1", "}"]),
    ],
)
def test_tokenize_sqrt_index_shares_brackets(latex, tokens):
    assert tokenize(latex) == tokens


@pytest.mark.parametrize(
    ("latex", "tokens"),
    [
        (
            r"\begin{matrix}a&b\\c&d\end{matrix}",
            [r"\begin{matrix}", "a", "&", "b", "\\\\", "c", "&", "d", r"\end{matrix}"],
        ),
        (r"\begin {array}{cc}", [r"\begin{array}", "{", "c", "c", "}"]),
    ],
)
def test_tokenize_environments(latex, tokens):
    assert tokenize(latex) == tokens


def test_tokenize_whitespace_ignored():
    assert tokenize(" x  ^ {\t2 }\n") == ["x", "^", "{", "2", "}"]
    assert tokenize("") == []


def test_tokenize_keeps_oov_strings():
    # 不同的 OOV token 必須保持不同，否則評估時會被判成相同。
    assert tokenize(r"\foo + \bar") == [r"\foo", "+", r"\bar"]
    assert tokenize("€ × é") == ["€", "×", "é"]
    assert "<unk>" not in tokenize(r"\foo")


def test_tokenize_trailing_backslash():
    assert tokenize("x\\") == ["x", "\\"]


# ---------------------------------------------------------------------------
# 規則 1：^ 與 _ 的參數一律加 {}（TeX 語意：只吃下一個 token 或一個指令）
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("x^2", "x^{2}"),
        ("a_i", "a_{i}"),
        ("x^23", "x^{2}3"),
        (r"x^\alpha", r"x^{\alpha}"),
        (r"e^\frac{1}{2}", r"e^{\frac{1}{2}}"),
        (r"e^\sqrt{x}", r"e^{\sqrt{x}}"),
        ("x^{2}", "x^{2}"),
        ("x^{10}", "x^{10}"),
    ],
)
def test_script_arguments_braced(raw, expected):
    check(raw, expected)


# ---------------------------------------------------------------------------
# 規則 2：\frac、\sqrt 等指令的參數一律加 {}
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (r"\frac12", r"\frac{1}{2}"),
        (r"\frac{1}2", r"\frac{1}{2}"),
        (r"\frac a b", r"\frac{a}{b}"),
        (r"\sqrt2", r"\sqrt{2}"),
        (r"\sqrt\frac{1}{2}", r"\sqrt{\frac{1}{2}}"),
        (r"\hat x", r"\hat{x}"),
    ],
)
def test_command_arguments_braced(raw, expected):
    check(raw, expected)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (r"\sqrt[3]{x}", r"\sqrt[3]{x}"),
        (r"\sqrt[n]x", r"\sqrt[n]{x}"),
        (r"\sqrt[\sqrt[3]{2}]{y}", r"\sqrt[\sqrt[3]{2}]{y}"),
    ],
)
def test_sqrt_index(raw, expected):
    check(raw, expected)


# ---------------------------------------------------------------------------
# 規則 3：上下標順序統一為 _ 在前
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("x^{2}_{i}", "x_{i}^{2}"),
        (r"\int^{b}_{a}", r"\int_{a}^{b}"),
        ("T^\\mu_\\mu", r"T_{\mu}^{\mu}"),
        ("x_{i}^{2}", "x_{i}^{2}"),
    ],
)
def test_subscript_before_superscript(raw, expected):
    check(raw, expected)


# ---------------------------------------------------------------------------
# 規則 4：移除 \left、\right、\limits、\displaystyle、間距與所有空白
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (r"\left(\frac{1}{2}\right)", r"(\frac{1}{2})"),
        (r"\left[ x \right]", "[x]"),
        (r"\left\{ x \right\}", r"\{x\}"),
        (r"\left.\frac{df}{dx}\right|_{x=0}", r"\frac{df}{dx}|_{x=0}"),
        (r"\bigl( x \bigr)", "(x)"),
    ],
)
def test_remove_left_right(raw, expected):
    check(raw, expected)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (r"\sum\limits_{i=1}^{n}", r"\sum_{i=1}^{n}"),
        (r"\int \limits_{0}^{1}", r"\int_{0}^{1}"),
        (r"\lim\nolimits_{x}", r"\lim_{x}"),
    ],
)
def test_remove_limits(raw, expected):
    check(raw, expected)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (r"\displaystyle\frac{1}{2}", r"\frac{1}{2}"),
        (r"\displaystyle \sum_{i} x", r"\sum_{i}x"),
        (r"\textstyle x", "x"),
    ],
)
def test_remove_displaystyle(raw, expected):
    check(raw, expected)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (r"a\,b\;c\!d", "abcd"),
        (r"\int f(x) \, dx", r"\int f(x)dx"),
        (r"a\quad b \qquad c", "abc"),
        (r"a\ b~c\:d", "abcd"),
    ],
)
def test_remove_spacing_commands(raw, expected):
    check(raw, expected)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("x + y = 1", "x+y=1"),
        ("  a  ", "a"),
        ("\tx\n^ 2", "x^{2}"),
        ("1 2 3", "123"),
    ],
)
def test_remove_whitespace(raw, expected):
    check(raw, expected)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        # 控制字後接英文字母時必須保留一個空白，否則 \alpha b 會變成 \alphab。
        (r"\alpha b", r"\alpha b"),
        (r"\sin   x", r"\sin x"),
        (r"\alpha + b", r"\alpha+b"),
        (r"\alpha 2", r"\alpha2"),
        (r"\pi r^2", r"\pi r^{2}"),
    ],
)
def test_space_only_where_needed(raw, expected):
    check(raw, expected)
    assert tokenize(normalize(raw)) == tokenize(expected)


# ---------------------------------------------------------------------------
# 規則 5：同義指令統一
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (r"\dfrac{1}{2}", r"\frac{1}{2}"),
        (r"\tfrac{a}{b}", r"\frac{a}{b}"),
        (r"a\le b", r"a\leq b"),
        (r"a \leqslant b", r"a\leq b"),
        (r"a\ge b", r"a\geq b"),
        (r"a \geqslant b", r"a\geq b"),
        (r"a\ne b", r"a\neq b"),
        (r"a \not= b", r"a\neq b"),
        (r"x\to 0", r"x\rightarrow0"),
        (r"a\lt b", "a<b"),
        (r"a\gt b", "a>b"),
        (r"\lbrace x \rbrace", r"\{x\}"),
        (r"\vert x \vert", "|x|"),
        (r"\lvert x \rvert", "|x|"),
        (r"\{x \mid x>0\}", r"\{x|x>0\}"),
        (r"1,\dots,n", r"1,\ldots,n"),
    ],
)
def test_synonyms(raw, expected):
    check(raw, expected)


@pytest.mark.parametrize(
    "latex",
    [
        r"\leq",
        r"\geq",
        r"\neq",
        r"\rightarrow",
        r"\ldots",
        r"\cdots",
        r"\top",
        r"\lefteqn",
        r"\neg",
        r"\geqq",
        r"\cdot",
        r"\times",
    ],
)
def test_synonyms_do_not_touch_other_commands(latex):
    # token 層比對：\le 不可誤傷 \left、\to 不可誤傷 \top；\cdots 與 \ldots 保持不同。
    check(latex, latex)


# ---------------------------------------------------------------------------
# 規則 6：\mathrm{sin} 等函數名 → \sin；字型外殼剝掉（只保留 \mathbb）
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (r"\mathrm{sin} x", r"\sin x"),
        (r"\mathrm{s i n}x", r"\sin x"),
        (r"\operatorname{log}_{2}", r"\log_{2}"),
        (r"\operatorname*{lim}_{x\to0}", r"\lim_{x\rightarrow0}"),
        (r"\text{max}(a,b)", r"\max(a,b)"),
        (r"\textrm{Pr}", r"\Pr"),
        (r"\mathrm{sin}^{2}\theta", r"\sin^{2}\theta"),
    ],
)
def test_function_name_wrappers(raw, expected):
    check(raw, expected)


@pytest.mark.parametrize("name", sorted(FUNCTION_NAMES))
def test_all_function_names(name):
    check(rf"\mathrm{{{name}}}", "\\" + name)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (r"\mathrm{d}x", "dx"),
        (r"\mathrm{cm}", "cm"),
        (r"\mathbf{v}_i", "v_{i}"),
        (r"\boldsymbol\alpha", r"\alpha"),
        (r"\mathcal{O}(n)", "O(n)"),
        (r"\mathfrak{g}", "g"),
        (r"\mathit{if}", "if"),
        (r"\operatorname{End}(M)", "End(M)"),
        (r"\mathrm{W=\frac{V^{2}}{\Omega}}", r"W=\frac{V^{2}}{\Omega}"),
        (r"{\rm d}x", "{d}x"),
    ],
)
def test_font_wrappers_stripped(raw, expected):
    check(raw, expected)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (r"\mathbb{R}", r"\mathbb{R}"),
        (r"x\in\mathbb R", r"x\in\mathbb{R}"),
    ],
)
def test_mathbb_kept(raw, expected):
    check(raw, expected)


@pytest.mark.parametrize("latex", ["sin x", "a_{tan}", "lim", "log"])
def test_plain_letters_not_converted(latex):
    # 沒有反斜線的 sin 可能是三個變數，不轉成 \sin。
    assert "\\" not in normalize(latex)


# ---------------------------------------------------------------------------
# 規則 7：prime 一律寫成 ^{\prime}
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("f'(x)", r"f^{\prime}(x)"),
        ("f''", r"f^{\prime\prime}"),
        ("f'^2", r"f^{\prime2}"),
        ("f^{'}(x)", r"f^{\prime}(x)"),
        ("x_{1}'", r"x_{1}^{\prime}"),
        (r"y \prime", r"y^{\prime}"),
        (r"f \prime ( x )", r"f^{\prime}(x)"),
        (r"x \prime \sin \theta", r"x^{\prime}\sin\theta"),
        (r"x^{\prime}", r"x^{\prime}"),
        (r"x^{\prime\prime}", r"x^{\prime\prime}"),
        # 剝掉字型外殼後 prime 換了相鄰的 atom，要和直接寫在外面一樣
        (r"a\mathbf{'}", r"a^{\prime}"),
        (r"a\mathrm{\prime_{1}}", r"a_{1}^{\prime}"),
        (r"f\mathbf{'}^{2}", r"f^{\prime2}"),
    ],
)
def test_prime(raw, expected):
    check(raw, expected)


# ---------------------------------------------------------------------------
# 未處理的寫法：多餘括號、\over、矩陣環境照原樣保留
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "latex",
    [
        "{x}",
        "x^{{2}}",
        r"a\over b",
        r"\begin{matrix}a&b\\c&d\end{matrix}",
        r"\begin{array}{cc}1&2\end{array}",
    ],
)
def test_not_handled_kept(latex):
    check(latex, latex)


# ---------------------------------------------------------------------------
# 不合法輸入：預設不拋例外、原樣保留；strict=True 時拋 ValueError
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (r"\frac{1}{2", r"\frac{1}{2"),
        ("x^", "x^"),
        ("x^}", "x^}"),
        ("a}b", "a}b"),
        ("x_1_2", "x_{1}_{2}"),
        ("x^{a}^{b}", "x^{a}^{b}"),
        (r"\frac{1}", r"\frac{1}"),
        (r"\sqrt[3", r"\sqrt[3"),
        (r"\mathrm", r"\mathrm"),
        ("{", "{"),
        ("a\\", "a\\"),  # 結尾孤立的反斜線
        ("x^\\", "x^\\"),
        # 樹狀結果不穩定（會變成 \frac\sqrt{[}）→ 整條只套用 token 層規則，不補 {}
        (r"\dfrac\sqrt[ \le", r"\frac\sqrt[\leq"),
    ],
)
def test_malformed_lenient(raw, expected):
    check(raw, expected)
    with pytest.raises(ValueError):
        normalize(raw, strict=True)


@pytest.mark.parametrize("latex", [r"\frac{1}{2}", "x_{i}^{2}", "", r"f'(x)", r"\left(x\right)"])
def test_strict_accepts_valid(latex):
    assert normalize(latex, strict=True) == normalize(latex)


def test_deep_nesting_does_not_raise():
    latex = "{" * 3000 + "x" + "}" * 3000
    assert isinstance(normalize(latex), str)
    with pytest.raises(ValueError):
        normalize(latex, strict=True)


# ---------------------------------------------------------------------------
# CLAUDE.md 的範例與完整式子
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("x^2", "x^{2}"),
        (
            r"\lim\limits_{x \to 0} \dfrac{\mathrm{sin} x}{x} = 1",
            r"\lim_{x\rightarrow0}\frac{\sin x}{x}=1",
        ),
        (
            r"\left| \sum_{i=1}^n a_i \right| \le \sum_{i=1}^n |a_i|",
            r"|\sum_{i=1}^{n}a_{i}|\leq\sum_{i=1}^{n}|a_{i}|",
        ),
        (r"\int^{b}_{a} f'(x)\,dx", r"\int_{a}^{b}f^{\prime}(x)dx"),
    ],
)
def test_full_expressions(raw, expected):
    check(raw, expected)


def test_idempotent_on_random_inputs():
    # 隨機 token 序列（含不合法的）不可拋例外，且 normalize 必須冪等；
    # strict 接受的輸入，兩種模式結果必須相同。
    alphabet = [
        "x", "y", "2", "+", "=", "(", ")", "[", "]", "{", "}", "^", "_", "'", ".", "|", "*",
        r"\frac", r"\sqrt", r"\mathrm", r"\mathbf", r"\mathbb", r"\operatorname", r"\left",
        r"\right", r"\limits", r"\prime", r"\sin", r"\le", r"\alpha", r"\,", r"\hat",
        r"\text", r"\not", "s", "i", "n", r"\begin{matrix}", "&", "\\\\", r"\mathcal",
        r"\rm", r"\binom", r"\big", r"\overline", "~", "\\ ", r"\dots", r"\lbrace", "\\",
    ]  # fmt: skip
    rng = random.Random(42)
    for _ in range(3000):
        latex = " ".join(rng.choice(alphabet) for _ in range(rng.randint(0, 25)))
        out = normalize(latex)
        assert normalize(out) == out, latex
        try:
            strict_out = normalize(latex, strict=True)
        except ValueError:
            continue
        assert strict_out == out, latex
