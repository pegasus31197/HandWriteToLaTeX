"""標註清理：修正表與移除冗餘括號。"""

from pathlib import Path

import pytest

from src.data.labels import apply_fix, load_fixes, strip_redundant_braces
from src.data.normalize import normalize

REPO_ROOT = Path(__file__).resolve().parents[1]
CROHME_DIR = REPO_ROOT / "scripts" / "crohme2014"


@pytest.mark.parametrize(
    ("latex", "expected"),
    [
        ("{-{lT}}", "-lT"),
        ("{({B}_{E})}^{j}", "(B_{E})^{j}"),
        ("{i}_{{e}_{V}}", "i_{e_{V}}"),
        ("{v_{1}}^{2}", "v_{1}^{2}"),
        (r"\frac{94.7}{{Yh}}", r"\frac{94.7}{Yh}"),
        (r"\sqrt[{3}]{x}", r"\sqrt[3]{x}"),
        (r"\alpha{b}", r"\alpha b"),  # 拿掉括號後補回控制字與字母之間的空白
        ("a{}b", "ab"),
        (r"{d}x", "dx"),
    ],
)
def test_strips_braces_that_are_not_arguments(latex, expected):
    assert strip_redundant_braces(latex) == expected


@pytest.mark.parametrize(
    "latex",
    [
        r"\frac{a}{b}",
        r"\sqrt[n]{x}",
        "x_{i}^{2}",
        "x_{}",  # 參數本身是空的：保留
        r"\{a\}",  # \{ 不是群組
        "{x^{2}}^{3}",  # 拿掉會變成重複上標
        "{x_{1}}_{2}",
        r"\frac{1}{2",  # 不合法的輸入原樣回傳
        "",
    ],
)
def test_keeps_needed_braces(latex):
    assert strip_redundant_braces(latex) == latex


@pytest.mark.parametrize(
    "latex",
    ["{-{lT}}", "{{-F}-{F}^{x}}", r"\frac{{a}}{{{b}}}", "{x^{2}}^{3}+{y}", r"{\sin}{x}"],
)
def test_idempotent_and_normalized(latex):
    once = strip_redundant_braces(normalize(latex))
    assert strip_redundant_braces(once) == once
    assert normalize(once) == once


def test_load_fixes(tmp_path):
    path = tmp_path / "fixes.tsv"
    path.write_text("# 註解\n\na\t$x$\tx\nb\tl o g\t\\log\n", encoding="utf-8")
    assert load_fixes(path) == {"a": ("$x$", "x"), "b": ("l o g", r"\log")}


@pytest.mark.parametrize("content", ["a\tx\n", "a\tx\ty\na\tx\tz\n"])
def test_load_fixes_rejects_bad_rows(tmp_path, content):
    path = tmp_path / "fixes.tsv"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        load_fixes(path)


def test_apply_fix():
    fixes = {"a": ("M\\ltN", "M<N")}
    assert apply_fix("a", " M\\ltN ", fixes) == ("M<N", True)
    assert apply_fix("a", "M<N", fixes) == ("M<N", False)  # 原始標註不符：不套用
    assert apply_fix("b", "x", fixes) == ("x", None)


def test_committed_fixes_are_valid():
    fixes = load_fixes(CROHME_DIR / "fixes.tsv")
    ids = set()
    for split in ("train", "test"):
        ids |= set((CROHME_DIR / f"{split}_ids.txt").read_text(encoding="utf-8").split())
    assert len(fixes) == 73
    assert set(fixes) <= ids
    for original, fixed in fixes.values():
        assert original != fixed
        normalize(fixed, strict=True)  # 修正後一定是合法標註
