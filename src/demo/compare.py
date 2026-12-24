"""Demo 的「並排比較」：同一張輸入交給多個模型，列出各自的 LaTeX、渲染與推論時間。

缺 checkpoint、模型還沒註冊（分支未合進 main）、缺套件、檔案格式不對時不讓整個 Demo 出錯，
而是在該模型那一列寫出略過的原因，其他模型照常比較。

本模組 import 時不載入 torch：模型的載入與推論由呼叫端傳入的 ``store`` 與 ``recognize_fn``
負責（app 用 ``src.demo.models`` 的 ``ModelStore`` 與 ``recognize``）。
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.data.normalize import normalize

if TYPE_CHECKING:
    from src.demo.models import ModelEntry

__all__ = [
    "MAX_COMPARE",
    "MODEL_LETTERS",
    "CompareRow",
    "coverage",
    "default_selection",
    "explain_error",
    "format_rows",
    "model_letter",
    "run_compare",
]

MODEL_LETTERS = ("a", "b", "c", "d")
MAX_COMPARE = 4  # 一次最多比較幾個模型；ModelStore 的容量設成一樣，避免比較時反覆重新載入
# 與 src/demo/models.py 的 _BEST 相同的檔名格式：{model}_{data}_ep{N}_exp{val}.pt
_BEST = re.compile(r"^(?P<model>[a-z])_[\w-]+?_ep\d+_exp\d+(?:\.\d+)?$")


@dataclass(frozen=True)
class CompareRow:
    key: str  # 模型資料夾內的相對路徑（model_index 的 key）
    label: str  # 下拉選單顯示的文字
    latex: str = ""  # normalize 過的預測；error 不為空時沒有意義
    load_ms: float = 0.0
    infer_ms: float = 0.0
    error: str = ""  # 略過的原因；空字串 = 成功


def model_letter(path: str | Path) -> str | None:
    """``b_crohme-pt_ep68_exp79.19.pt`` → ``"b"``；不是標準檔名時回傳 None。"""
    m = _BEST.match(Path(path).stem)
    return m["model"] if m else None


def default_selection(index: dict[str, ModelEntry]) -> list[str]:
    """每個模型代號各取一個（``index`` 已依 val ExpRate 高→低排序，取第一個），依 A→D 排列。"""
    picked: dict[str, str] = {}
    for key, entry in index.items():
        letter = model_letter(entry.path)
        if letter in MODEL_LETTERS and letter not in picked:
            picked[letter] = key
    return [picked[k] for k in MODEL_LETTERS if k in picked][:MAX_COMPARE]


def coverage(index: dict[str, ModelEntry]) -> str:
    """模型資料夾裡 A–D 各有幾個 checkpoint，例如 ``A ✗ 沒有 checkpoint｜B ✓ 2 個｜…``。"""
    counts = {k: 0 for k in MODEL_LETTERS}
    others = 0
    for entry in index.values():
        letter = model_letter(entry.path)
        if letter in counts:
            counts[letter] += 1
        else:
            others += 1
    parts = [
        f"{k.upper()} ✓ {n} 個" if n else f"{k.upper()} ✗ 沒有 checkpoint"
        for k, n in counts.items()
    ]
    if others:
        parts.append(f"其他檔名 {others} 個")
    return "｜".join(parts)


def explain_error(exc: BaseException, path: str | Path) -> str:
    """把載入或推論時的例外轉成給人看的略過原因。"""
    letter = model_letter(path)
    name = f"模型 {letter.upper()}" if letter else "這個模型"
    msg = str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
    if isinstance(exc, ModuleNotFoundError):
        return f"缺少套件 `{exc.name or msg}`（`pip install -r requirements.txt`）"
    if isinstance(exc, FileNotFoundError):
        return "檔案已不在模型資料夾，請按「重新掃描」"
    if isinstance(exc, ValueError) and "未知的模型" in msg:
        return f"{name} 還沒在 `src/train/registry.py` 註冊（分支可能尚未合進目前的程式）"
    if isinstance(exc, ValueError) and "不是這個訓練框架存的 checkpoint" in msg:
        return "不是共用訓練框架存的 checkpoint（需含 `model` 與 `config`）"
    if isinstance(exc, KeyError):
        return f"checkpoint 缺少欄位 {msg}"
    if isinstance(exc, RuntimeError) and "state_dict" in msg:
        return "權重和目前程式的模型結構對不上（checkpoint 與程式版本不同）"
    if len(msg) > 160:
        msg = msg[:157] + "…"
    return f"載入或辨識失敗：{type(exc).__name__}: {msg}"


def run_compare(
    store: Any,
    entries: Iterable[tuple[str, ModelEntry]],
    img: Any,
    *,
    beam_size: int,
    recognize_fn: Callable[..., str],
    int8: bool = False,
    clock: Callable[[], float] = time.perf_counter,
) -> list[CompareRow]:
    """依序用每個模型辨識同一張（已前處理的）影像；單一模型出錯只影響那一列。"""
    rows = []
    for key, entry in entries:
        t0 = clock()
        try:
            model = store.get(entry.path, int8=int8)
            t1 = clock()
            pred = recognize_fn(model, img, beam_size=beam_size)
            t2 = clock()
        except Exception as exc:  # 任何錯誤都只略過這個模型
            rows.append(CompareRow(key, entry.label, error=explain_error(exc, entry.path)))
            continue
        latex = normalize(pred)
        rows.append(CompareRow(key, entry.label, latex, 1000 * (t1 - t0), 1000 * (t2 - t1)))
    return rows


def _short_name(row: CompareRow) -> str:
    letter = model_letter(row.key)
    return letter.upper() if letter else Path(row.key).name


def format_rows(rows: list[CompareRow], *, beam_size: int, device: str) -> str:
    """比較結果 → Markdown（數學式用 ``$$…$$``，交給 gr.Markdown 的 KaTeX 渲染）。"""
    if not rows:
        return "沒有選任何模型。"
    blocks = []
    seen: dict[str, str] = {}  # latex → 第一個輸出它的模型
    for row in rows:
        head = f"**{row.label}**"
        if row.error:
            blocks.append(f"{head}\n\n⚠️ 略過：{row.error}")
            continue
        load = f"，載入 {row.load_ms / 1000:.1f} s" if row.load_ms >= 50 else ""
        same = seen.get(row.latex)
        note = f"，與 {same} 相同" if same and row.latex else ""
        seen.setdefault(row.latex, _short_name(row))
        timing = f"辨識 {row.infer_ms:.0f} ms{load}{note}"
        if not row.latex:
            blocks.append(f"{head}　{timing}\n\n（模型沒有輸出任何 token）")
            continue
        blocks.append(f"{head}　{timing}\n\n$${row.latex}$$\n\n`{row.latex}`")
    ok = [r for r in rows if not r.error]
    distinct = len({r.latex for r in ok})
    summary = f"{len(ok)} / {len(rows)} 個模型完成（{device}，beam {beam_size}）"
    if len(ok) > 1:
        summary += "，輸出全部相同" if distinct == 1 else f"，共 {distinct} 種不同的輸出"
    return "\n\n---\n\n".join([summary, *blocks])
