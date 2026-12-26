"""並排比較的畫面：每個模型一列、公式靠左對齊，標出與多數模型不同的符號。

輸出是交給 ``gr.Markdown`` 的 HTML（數學式用 ``$$…$$``，由 KaTeX 渲染），樣式在 ``app.css``。
現場手寫沒有標準答案，所以只說「與多數不同」，不說對錯：
把答案逐個符號對齊後投票，同一個位置有超過一半的模型寫法相同，其他寫法就標出來。
"""

from __future__ import annotations

import html
import re
from collections import Counter
from collections.abc import Sequence
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from src.data.normalize import normalize, tokenize
from src.demo.compare import CompareRow, model_letter
from src.eval.metrics import edit_distance

__all__ = [
    "compare_view",
    "highlight",
    "mark_differences",
    "short_names",
    "waiting_view",
]

Diff = list[tuple[str, str]]
ACCENT = "#f2b544"  # 與 app.css 的 --hw-accent 相同
NAMES = {"a": "GRU", "b": "GRU + attention", "c": "Transformer", "d": "TrOCR"}
# 這些 token 不是單獨的筆跡，上色會破壞 LaTeX 結構；差異改在下方的 LaTeX 原始碼標出
STRUCTURE = {"{", "}", "[", "]", "^", "_", "&", "\\\\", "\\over"}
TAKES_ARGUMENT = {
    "\\" + name
    for name in (
        "frac binom overset underset stackrel sqrt mathbb hat widehat tilde widetilde bar overline "
        "underline vec dot ddot check breve acute grave mathring overrightarrow overleftarrow "
        "overbrace underbrace boxed"
    ).split()
}
# 上下標要放在正上、正下方的運算子：上色後要用 \mathop 包回去，位置才不會跑到右邊
LIMITS = {
    "\\" + name
    for name in (
        "sum prod coprod bigcup bigcap bigoplus bigotimes lim liminf limsup max min sup inf "
        "det gcd Pr"
    ).split()
}
TALL = LIMITS | {"\\frac", "\\binom", "\\int", "\\iint", "\\oint"}  # 會讓整列變高


def _align(pivot: list[str], tokens: list[str]) -> tuple[list[str | None], dict[int, list[str]]]:
    """把 ``tokens`` 對齊到 ``pivot``：每個位置對到的 token（或 None）、多插進來的 token。"""
    paired: list[str | None] = [None] * len(pivot)
    inserted: dict[int, list[str]] = {}
    for _, i1, i2, j1, j2 in SequenceMatcher(None, pivot, tokens, autojunk=False).get_opcodes():
        n = min(i2 - i1, j2 - j1)
        paired[i1 : i1 + n] = tokens[j1 : j1 + n]
        if j2 - j1 > n:
            inserted[i1 + n] = tokens[j1 + n : j2]
    return paired, inserted


def mark_differences(answers: Sequence[list[str]]) -> list[Diff]:
    """逐個符號投票，每個答案回傳 ``[("same" | "extra" | "missing", token)]``。

    extra：這個答案的寫法與多數不同；missing：多數有、這個答案沒有的 token。
    """
    if len(answers) < 2:
        return [[("same", t) for t in a] for a in answers]
    # 以和其他答案最接近的一個當對齊的基準
    pivot = min(answers, key=lambda a: sum(edit_distance(a, b) for b in answers))
    aligned = [_align(pivot, a) for a in answers]

    def majority(votes: list) -> tuple[bool, Any]:
        value, count = Counter(votes).most_common(1)[0]
        return 2 * count > len(answers), value

    out: list[Diff] = [[] for _ in answers]
    for i in range(len(pivot) + 1):
        slots = [tuple(inserted.get(i, ())) for _, inserted in aligned]
        decided, usual = majority(slots)
        for diff, slot in zip(out, slots, strict=True):
            kind = "extra" if decided and slot != usual else "same"
            diff += [(kind, t) for t in slot]
        if i == len(pivot):
            break
        column = [paired[i] for paired, _ in aligned]
        decided, usual = majority(column)
        for diff, token in zip(out, column, strict=True):
            differs = decided and token != usual
            if token is not None:
                diff.append(("extra" if differs else "same", token))
            if differs and usual is not None:
                diff.append(("missing", usual))
    return out


def highlight(diff: Diff) -> str:
    """diff → 上色的 LaTeX，只替有筆跡的符號上色。"""
    out = []
    for kind, token in diff:
        if kind == "missing":
            continue
        plain = (
            token in STRUCTURE or token in TAKES_ARGUMENT or token.startswith(("\\begin", "\\end"))
        )
        if kind == "same" or plain:
            out.append(token)
        elif token in LIMITS:
            out.append(f"\\mathop{{\\textcolor{{{ACCENT}}}{{{token}}}}}")
        else:
            out.append(f"\\textcolor{{{ACCENT}}}{{{token}}}")
    return " ".join(out)


def _source(diff: Diff) -> str:
    """diff → LaTeX 原始碼的 HTML：多出或不同的用 <mark>，少掉的用 <del>。"""
    tags = {"same": "{}", "extra": "<mark>{}</mark>", "missing": "<del>{}</del>"}
    parts = []
    for i, (kind, token) in enumerate(diff):
        follows = diff[i + 1][1] if i + 1 < len(diff) else ""
        # 控制字後面接字母要留空白，否則會黏成另一個指令（與 normalize 相同）
        gap = " " if token[1:].isalpha() and token[0] == "\\" and follows[:1].isalpha() else ""
        parts.append(tags[kind].format(html.escape(token)) + gap)
    return "".join(parts)


def _renderable(latex: str) -> bool:
    try:
        normalize(latex, strict=True)
    except ValueError:
        return False
    return True


def short_names(keys: Sequence[str]) -> dict[str, str]:
    """每個模型的短名稱：A、B、C、D；同一個模型選了兩個 checkpoint 時寫成 C1、C2。"""
    letters = {k: (model_letter(k) or "?").upper() for k in keys}
    count = Counter(letters.values())
    seen: Counter[str] = Counter()
    names = {}
    for key, letter in letters.items():
        seen[letter] += 1
        names[key] = f"{letter}{seen[letter]}" if count[letter] > 1 else letter
    return names


def _who(key: str, names: dict[str, str]) -> str:
    kind = NAMES.get(model_letter(key) or "")
    stem = Path(key).stem
    if kind is None:
        kind = stem
    elif len(names[key]) > 1:  # 同一個模型的兩個 checkpoint：靠訓練資料與 epoch 分辨
        m = re.fullmatch(r"[a-z]_(?P<data>[\w-]+?)_ep(?P<ep>\d+)_exp[\d.]+", stem)
        kind = f"{kind} {m['data']} ep{m['ep']}" if m else stem
    return f'<div class="cmp-who"><b>{names[key]}</b><span>{html.escape(kind)}</span></div>'


def _row(who: str, answer: str, meta: str = "", cls: str = "") -> str:
    return (
        f'<div class="cmp-row {cls}">{who}<div class="cmp-ans">{answer}</div>'
        f'<div class="cmp-meta">{meta}</div></div>'
    )


def _summary(rows: Sequence[CompareRow], marked: bool) -> str:
    answers = [r.latex for r in rows if not r.error]
    voters = [a for a in answers if a]  # 沒有輸出的不參加投票
    if len(voters) < 2:
        return ""
    if len(set(voters)) == 1:
        silent = len(answers) - len(voters)
        note = f"，另外 {silent} 個沒有輸出" if silent else ""
        return f"{len(voters)} 個模型的答案都相同{note}"
    if marked:
        return '<span class="cmp-key">琥珀色</span>是與多數模型不同的符號'
    return "模型的答案不同，但沒有哪一種寫法占多數"


def _wrap(rows: list[str], summary: str, size: str = "") -> str:
    # 開頭是 HTML 區塊、中間沒有空行：Markdown 不會改動裡面的 _ 與 *
    return f'<div class="cmp {size}">{"".join(rows)}<p class="cmp-sum">{summary}</p></div>'


def waiting_view(
    keys: Sequence[str], done: Sequence[CompareRow] = (), *, busy: bool = False
) -> str:
    """還沒辨識、或辨識到一半：做完的（``keys`` 的前幾個）先顯示結果，其餘留空行。"""
    names = short_names(keys)
    ready = [_answer(r, names) for r in done]
    todo = [
        _row(_who(k, names), '<div class="cmp-line"></div>', cls="is-waiting")
        for k in keys[len(ready) :]
    ]
    if busy:
        note = "辨識中…"
    elif keys:
        note = "寫好算式後按「比較模型」，每個模型的答案會依序排在這裡"
    else:
        note = "找不到模型：請到下方「模型與設定」檢查模型資料夾"
    return _wrap(ready + todo, note, _size(done))


def _size(rows: Sequence[CompareRow]) -> str:
    """每一列用相同字級才對得齊，所以由最長的答案決定。"""
    longest = max(
        (sum(t not in STRUCTURE for t in tokenize(r.latex)) for r in rows if not r.error), default=0
    )
    size = "is-long" if longest > 26 else "is-medium" if longest > 14 else ""
    tall = any(t in TALL for r in rows if not r.error for t in tokenize(r.latex))
    return f"{size} is-tall".strip() if tall else size


def _answer(
    row: CompareRow, names: dict[str, str], diff: Diff | None = None, active: bool = False
) -> str:
    who = _who(row.key, names)
    on = "is-active" if active else ""
    if row.error:
        # 這裡是 HTML 區塊，Markdown 不會處理反引號，要自己轉成 <code>
        why = re.sub(r"`([^`]+)`", r"<code>\1</code>", html.escape(row.error))
        return _row(who, f'<p class="cmp-skip">略過：{why}</p>')
    time = f"<span>{row.infer_ms:.0f} ms</span>"
    if not row.latex:
        return _row(who, '<p class="cmp-skip">沒有輸出任何符號</p>', time, on)
    differs = _marked(diff)
    shown = highlight(diff) if differs else row.latex
    math = f'<div class="cmp-tex">$${html.escape(shown)}$$</div>' if _renderable(row.latex) else ""
    code = _source(diff) if differs else html.escape(row.latex)
    tag = "<em>與多數不同</em>" if differs else ""
    return _row(who, f"{math}<code>{code}</code>", tag + time, on)


def _marked(diff: Diff | None) -> bool:
    return any(kind != "same" for kind, _ in diff or ())


def compare_view(rows: Sequence[CompareRow], active: str | None = None) -> str:
    """全部辨識完：標出與多數不同的符號；``active`` 是正在看熱力圖的模型。"""
    names = short_names([r.key for r in rows])
    voters = [r for r in rows if not r.error and r.latex]
    diffs = mark_differences([tokenize(r.latex) for r in voters])
    by_key = {r.key: d for r, d in zip(voters, diffs, strict=True)}
    cells = [_answer(r, names, by_key.get(r.key), r.key == active) for r in rows]
    return _wrap(cells, _summary(rows, any(map(_marked, diffs))), _size(rows))
