"""筆跡 → 灰階影像，以及在 ink 層做的資料增強。

規則（CLAUDE.md「資料」）：

- 黑底白字：背景 0，筆畫 255；以 4 倍超取樣後縮小做反鋸齒，邊緣是灰階。
- 固定高度：筆跡內容等比例縮放到高 ``TARGET_HEIGHT`` = 100 px；
  太寬時改以內容寬 ``MAX_WIDTH - 2 * PADDING`` = 1008 px 為上限。
- 四周 padding 8 px，所以影像高 ≤ 128、寬 ≤ 1024（未增強時高 116）。
- 筆畫寬 3 px（增強時 2–4 px），圓頭圓角；只有一個點的筆畫畫成圓點。

資料增強（只用於 train）在縮放前對座標做：rotation ±3°、shear ±0.1、scale 0.9–1.1
（scale 乘在目標高度上），之後同樣受 128 × 1024 的上限限制。

本模組只依賴 Pillow，不可 import torch。
"""

import math
import random
from dataclasses import dataclass

from PIL import Image, ImageDraw

from src.data.inkml import Ink

__all__ = [
    "MAX_HEIGHT",
    "MAX_WIDTH",
    "PADDING",
    "STROKE_WIDTH",
    "TARGET_HEIGHT",
    "Augment",
    "fit_ink",
    "random_augment",
    "render",
    "simplify_ink",
    "transform_ink",
]

TARGET_HEIGHT = 100
MAX_HEIGHT = 128
MAX_WIDTH = 1024
PADDING = 8
STROKE_WIDTH = 3.0
_SUPERSAMPLE = 4

# 資料增強的範圍（CLAUDE.md「資料增強」）
ROTATION_RANGE = 3.0  # 度
SHEAR_RANGE = 0.1
SCALE_RANGE = (0.9, 1.1)
STROKE_WIDTH_RANGE = (2.0, 4.0)


@dataclass(frozen=True)
class Augment:
    """一次資料增強的參數。預設值即不增強。"""

    rotation: float = 0.0  # 度，正值為逆時針（畫面上）
    shear: float = 0.0  # x += shear * (y - 中心)
    scale: float = 1.0  # 乘在目標高度上
    stroke_width: float = STROKE_WIDTH


def random_augment(rng: random.Random | None = None) -> Augment:
    """在 CLAUDE.md 規定的範圍內均勻取樣。

    預設用 ``random`` 模組的全域狀態：DataLoader 會替每個 worker 設不同的 seed，
    所以不同 worker 的增強不會重複。
    """
    r = rng if rng is not None else random
    return Augment(
        rotation=r.uniform(-ROTATION_RANGE, ROTATION_RANGE),
        shear=r.uniform(-SHEAR_RANGE, SHEAR_RANGE),
        scale=r.uniform(*SCALE_RANGE),
        stroke_width=r.uniform(*STROKE_WIDTH_RANGE),
    )


def _bbox(ink: Ink) -> tuple[float, float, float, float] | None:
    xs = [x for stroke in ink for x, _ in stroke]
    ys = [y for stroke in ink for _, y in stroke]
    if not xs:
        return None
    return min(xs), min(ys), max(xs), max(ys)


def transform_ink(ink: Ink, aug: Augment) -> Ink:
    """以筆跡外框中心為原點做 shear 與 rotation（不含 scale，scale 在 ``fit_ink`` 處理）。"""
    box = _bbox(ink)
    if box is None or (aug.rotation == 0.0 and aug.shear == 0.0):
        return ink
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    # y 向下，所以畫面上的逆時針對應數學上的順時針
    t = math.radians(-aug.rotation)
    cos_t, sin_t = math.cos(t), math.sin(t)
    out: Ink = []
    for stroke in ink:
        new = []
        for x, y in stroke:
            dx, dy = x - cx, y - cy
            dx += aug.shear * dy
            new.append((cx + dx * cos_t - dy * sin_t, cy + dx * sin_t + dy * cos_t))
        out.append(new)
    return out


def fit_ink(ink: Ink, scale: float = 1.0) -> tuple[Ink, int, int]:
    """把筆跡縮放、平移到影像座標，回傳 (筆跡, 影像寬, 影像高)。

    內容高縮放到 ``TARGET_HEIGHT * scale``；再依序受內容寬 ≤ ``MAX_WIDTH - 2 * PADDING``、
    內容高 ≤ ``MAX_HEIGHT - 2 * PADDING`` 限制。高度為 0 的筆跡（如一條橫線）只受寬度限制；
    只有一個點時不縮放。空的筆跡回傳最小的空白影像。
    """
    box = _bbox(ink)
    if box is None:
        return [], 1 + 2 * PADDING, 1 + 2 * PADDING
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    max_w, max_h = MAX_WIDTH - 2 * PADDING, MAX_HEIGHT - 2 * PADDING
    candidates = []
    if h > 0:
        candidates += [TARGET_HEIGHT * scale / h, max_h / h]
    if w > 0:
        candidates.append(max_w / w)
    s = min(candidates) if candidates else 1.0
    fitted = [[((x - x0) * s + PADDING, (y - y0) * s + PADDING) for x, y in st] for st in ink]
    # 減掉 1e-6 再取 ceil：避免 110.00000000000001 這種浮點誤差多出 1 px
    width = min(MAX_WIDTH, math.ceil(w * s - 1e-6) + 2 * PADDING)
    height = min(MAX_HEIGHT, math.ceil(h * s - 1e-6) + 2 * PADDING)
    return fitted, max(width, 1 + 2 * PADDING), max(height, 1 + 2 * PADDING)


def render(ink: Ink, aug: Augment | None = None) -> Image.Image:
    """把筆跡畫成灰階影像（Pillow ``"L"`` 模式，背景 0、筆畫 255）。"""
    aug = aug or Augment()
    fitted, width, height = fit_ink(transform_ink(ink, aug), aug.scale)
    k = _SUPERSAMPLE
    canvas = Image.new("L", (width * k, height * k), 0)
    draw = ImageDraw.Draw(canvas)
    line_width = max(1, round(aug.stroke_width * k))
    r = line_width / 2
    for stroke in fitted:
        pts = [(x * k, y * k) for x, y in stroke]
        if len(pts) > 1:
            draw.line(pts, fill=255, width=line_width, joint="curve")
        # 圓頭：在端點（只有一個點時就是那個點）補圓
        for x, y in {pts[0], pts[-1]}:
            draw.ellipse((x - r, y - r, x + r, y + r), fill=255)
    return canvas.reduce(k)


def simplify_ink(ink: Ink, min_dist: float) -> Ink:
    """刪掉與前一個保留點距離小於 ``min_dist`` 的點（保留每條筆畫的首尾），減少儲存量。"""
    out: Ink = []
    for stroke in ink:
        kept = [stroke[0]]
        for p in stroke[1:-1]:
            if math.dist(p, kept[-1]) >= min_dist:
                kept.append(p)
        if len(stroke) > 1:
            kept.append(stroke[-1])
        out.append(kept)
    return out
