"""讀取 CROHME InkML：筆跡座標與整條式子的 truth 標註。

只用標準函式庫，不可 import torch。

座標慣例：x 向右、y 向下（螢幕座標），與 CROHME 的 InkML 相同。
每個點只取前兩個 channel（X、Y），其餘（如 T）忽略。
"""

import gzip
import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

# 一條筆畫是一串 (x, y)；一個樣本是多條筆畫，依 InkML 中出現的順序。
Point = tuple[float, float]
Ink = list[list[Point]]

__all__ = [
    "Ink",
    "InkmlSample",
    "Point",
    "find_inkml",
    "load_ink_file",
    "parse_ink_line",
    "parse_trace",
    "read_inkml",
    "read_truth",
    "save_ink_file",
    "strip_math_delimiters",
]


@dataclass
class InkmlSample:
    id: str
    ink: Ink
    truth: str | None  # 沒有 truth 標註時為 None


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def find_inkml(path: str | Path) -> list[Path]:
    """資料夾遞迴找出所有 ``*.inkml``（依路徑排序）；給檔案則回傳它本身。"""
    path = Path(path)
    if path.is_dir():
        return sorted(p for p in path.rglob("*") if p.suffix.lower() == ".inkml")
    return [path]


def _truth_of(root: ET.Element) -> str | None:
    # 只看 <ink> 底下直接的 annotation；traceGroup 裡的是單一符號的標註。
    for child in root:
        if _local(child.tag) == "annotation" and child.get("type") == "truth":
            return child.text or ""
    return None


def read_truth(path: str | Path) -> str | None:
    """回傳整條式子的 truth 標註；沒有時回傳 None。XML 壞掉時拋 ``ET.ParseError``。"""
    return _truth_of(ET.parse(path).getroot())


def strip_math_delimiters(latex: str) -> tuple[str, bool]:
    """去掉外層的 ``$...$`` 或 ``$$...$$``，回傳 (內容, 是否有去掉)。"""
    s = latex.strip()
    for d in ("$$", "$"):
        if len(s) >= 2 * len(d) and s.startswith(d) and s.endswith(d):
            return s[len(d) : -len(d)].strip(), True
    return s, False


def parse_trace(text: str) -> list[Point]:
    """``"x y, x y t, ..."`` → ``[(x, y), ...]``。空的點略過；數字格式不對時拋 ``ValueError``。"""
    points: list[Point] = []
    for chunk in text.split(","):
        values = chunk.split()
        if not values:
            continue
        if len(values) < 2:
            raise ValueError(f"點的座標少於 2 個：{chunk.strip()!r}")
        points.append((float(values[0]), float(values[1])))
    return points


def read_inkml(path: str | Path) -> InkmlSample:
    """讀取一個 InkML 檔。id 為檔名（不含副檔名）；空的筆畫會被略過。

    XML 壞掉時拋 ``ET.ParseError``，座標格式不對時拋 ``ValueError``。
    """
    path = Path(path)
    root = ET.parse(path).getroot()
    ink: Ink = []
    for elem in root.iter():
        if _local(elem.tag) == "trace":
            points = parse_trace(elem.text or "")
            if points:
                ink.append(points)
    return InkmlSample(id=path.stem, ink=ink, truth=_truth_of(root))


def save_ink_file(path: str | Path, inks: dict[str, Ink]) -> None:
    """存成 gzip 的 JSON Lines：每行 ``{"id": ..., "ink": [[x, y, x, y, ...], ...]}``。"""
    with gzip.open(path, "wt", encoding="utf-8", newline="\n") as f:
        for sample_id, ink in inks.items():
            flat = [[c for point in stroke for c in point] for stroke in ink]
            f.write(json.dumps({"id": sample_id, "ink": flat}, separators=(",", ":")) + "\n")


def parse_ink_line(line: str) -> tuple[str, Ink]:
    """解析 ``save_ink_file`` 的一行，回傳 (id, 筆跡)。"""
    rec = json.loads(line)
    return rec["id"], [list(zip(st[::2], st[1::2], strict=True)) for st in rec["ink"]]


def load_ink_file(path: str | Path) -> dict[str, Ink]:
    """讀 ``save_ink_file`` 的輸出，回傳 id → 筆跡。"""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return dict(parse_ink_line(line) for line in f if line.strip())
