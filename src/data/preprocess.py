"""Demo 的輸入前處理：所有 Demo 輸入都經過這裡，與訓練一致（CLAUDE.md「Demo」）。

兩種輸入：

- 筆跡（Zenbook Duo 書寫板，``src/demo/board.py``；負責：pegasus31197）：``ink_from_json`` →
  ``ink_to_image``。筆跡座標直接用訓練資料的 ``render`` 渲染，所以內容高 100 px、
  padding 8 px、黑底白字、反鋸齒都與 ``data/processed`` 的影像相同，不經過點陣影像的裁切與縮放。
- 點陣影像（Gradio Sketchpad、照片，``src/demo/app.py``；負責：joe20051119）：
  ``image_from_raster``，步驟如下，結果同樣是黑底白字（0 = 背景）、
  筆跡內容高 ``TARGET_HEIGHT``（100 px）、內容寬 ≤ ``MAX_WIDTH - 2 * PADDING``、
  高 ≤ ``MAX_HEIGHT - 2 * PADDING``、四周 padding 8 px：

  1. 轉灰階（透明背景先疊在白底上）。
  2. 判斷底色：背景亮（白紙、白畫布）就反相，讓筆畫是亮的。
  3. 照片：除以大範圍模糊後的背景估計，消除光線不均；再用 Otsu 門檻分出筆跡，
     把背景壓成 0、筆畫拉到接近 255（保留邊緣的灰階，類似渲染的反鋸齒）。
  4. 去掉零星雜點後，依筆跡的外框裁切，縮放到訓練用的大小（與 ``render.fit_ink`` 相同規則）。
  5. 調整筆畫粗細：訓練影像的筆畫約 3 px（增強時 2–4 px），估計縮放後的粗細，
     太粗就侵蝕、太細就膨脹，讓畫布上用粗筆寫的字也接近訓練分布。
     粗到侵蝕救不回來時（單獨的減號、點、寫得很小的字），改抽出中心線、直接用 ``render`` 畫。

torch 只在 ``to_batch`` 內 import；點陣影像的部分另外用到 numpy（gradio 的相依套件）。
"""

import math
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from src.data.inkml import Ink
from src.data.render import MAX_HEIGHT, MAX_WIDTH, PADDING, TARGET_HEIGHT, render

if TYPE_CHECKING:
    from torch import Tensor

__all__ = [
    "MAX_POINTS",
    "MAX_STROKES",
    "estimate_stroke_width",
    "image_from_raster",
    "ink_from_json",
    "ink_to_image",
    "otsu_threshold",
    "to_batch",
    "to_gray",
]

# 擋掉異常大的請求；CROHME 最長的樣本約 100 條筆畫、幾千個點
MAX_STROKES = 500
MAX_POINTS = 50_000


def _number(v: object) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v)


def ink_from_json(strokes: object) -> Ink:
    """驗證並轉換 JSON 筆跡 ``[[[x, y], ...], ...]``（x 向右、y 向下，單位不拘）。

    每個點可以多帶欄位（時間、筆壓），只取前兩個；空的筆畫略過。
    不合法（型別錯、非有限數值、超過 ``MAX_STROKES`` / ``MAX_POINTS``）時拋 ``ValueError``。
    """
    if not isinstance(strokes, list):
        raise ValueError("筆跡必須是筆畫的 list")
    if len(strokes) > MAX_STROKES:
        raise ValueError(f"筆畫超過 {MAX_STROKES} 條")
    ink: Ink = []
    total = 0
    for i, stroke in enumerate(strokes):
        if not isinstance(stroke, list):
            raise ValueError(f"第 {i} 條筆畫不是 list")
        points = []
        for p in stroke:
            if not isinstance(p, list | tuple) or len(p) < 2 or not all(map(_number, p[:2])):
                raise ValueError(f"第 {i} 條筆畫有不合法的點：{p!r}")
            points.append((float(p[0]), float(p[1])))
        total += len(points)
        if total > MAX_POINTS:
            raise ValueError(f"點數超過 {MAX_POINTS}")
        if points:
            ink.append(points)
    return ink


def ink_to_image(ink: Ink) -> Image.Image:
    """筆跡 → 模型輸入影像：與訓練相同的 ``render``，不做資料增強。"""
    return render(ink)


def to_batch(image: Image.Image) -> tuple["Tensor", "Tensor"]:
    """單張影像 → ``img (1, 1, H, W)`` float32 [0, 1] 與 ``img_mask (1, H, W)``（全 False）。"""
    import torch

    from src.data.dataset import image_to_tensor

    img = image_to_tensor(image).unsqueeze(0)
    mask = torch.zeros(1, img.shape[2], img.shape[3], dtype=torch.bool)
    return img, mask


# ---------------- 點陣影像（Sketchpad、照片） ----------------
# 筆畫粗細（px）超出這個範圍才調整；訓練時增強範圍是 2–4 px
STROKE_RANGE = (2.0, 4.5)
# 照內容高度放大後筆畫會粗過這個值（單獨的減號、點、寫得很小的字）時，侵蝕救不回來，改抽中心線
MAX_SCALED_STROKE = 12.0


def to_gray(img: Image.Image | np.ndarray) -> Image.Image:
    """任何模式的影像 → ``"L"``；有透明度時先疊在白底上（畫布的空白處是透明的）。"""
    if isinstance(img, np.ndarray):
        img = Image.fromarray(img)
    if img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        img = Image.alpha_composite(white, rgba)
    return img.convert("L")


def otsu_threshold(values: np.ndarray) -> float:
    """``uint8`` 陣列的 Otsu 門檻（類間變異最大）。"""
    hist = np.bincount(values.ravel().astype(np.uint8), minlength=256).astype(np.float64)
    total = hist.sum()
    if total == 0:
        return 128.0
    levels = np.arange(256)
    w0 = np.cumsum(hist)
    w1 = total - w0
    m0 = np.cumsum(hist * levels)
    mean_all = m0[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (mean_all * w0 / total - m0) ** 2 / (w0 * w1)
    between[~np.isfinite(between)] = 0
    return float(np.argmax(between))


def estimate_stroke_width(ink: np.ndarray) -> float | None:
    """二值筆跡的平均筆畫寬 ≈ 2 × 面積 / 周長（細長筆畫的近似）。沒有筆跡時回傳 None。"""
    area = float(ink.sum())
    if area == 0:
        return None
    padded = np.pad(ink, 1)
    edges = (
        (padded[1:-1, 1:-1] & ~padded[:-2, 1:-1]).sum()
        + (padded[1:-1, 1:-1] & ~padded[2:, 1:-1]).sum()
        + (padded[1:-1, 1:-1] & ~padded[1:-1, :-2]).sum()
        + (padded[1:-1, 1:-1] & ~padded[1:-1, 2:]).sum()
    )
    return 2.0 * area / max(float(edges), 1.0)


def _normalize_ink(gray: np.ndarray, photo: bool) -> np.ndarray:
    """亮筆畫、暗背景的灰階 → 背景 0、筆畫 ~255 的 float 陣列。"""
    g = gray.astype(np.float64)
    if photo:
        # 背景估計：大半徑模糊（筆畫被抹掉），相減後消除陰影與光線不均
        radius = max(8, min(gray.shape) // 12)
        bg = np.asarray(
            Image.fromarray(gray).filter(ImageFilter.GaussianBlur(radius)), dtype=np.float64
        )
        g = np.clip(g - bg, 0, None)
        if g.max() > 0:
            g = g * (255.0 / g.max())
    thr = otsu_threshold(np.clip(g, 0, 255).astype(np.uint8))
    ink = g[g > thr]
    if ink.size == 0:
        return np.zeros_like(g)
    lo = thr * 0.5
    hi = max(float(np.percentile(ink, 90)), lo + 1.0)
    return np.clip((g - lo) / (hi - lo), 0, 1) * 255.0


def _despeckle(mask: np.ndarray) -> np.ndarray:
    """去掉孤立的雜點（3×3 開運算），只用來決定裁切外框。"""
    img = Image.fromarray((mask * 255).astype(np.uint8))
    opened = img.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3))
    out = np.asarray(opened) > 0
    return out if out.any() else mask


def _peel(ink: np.ndarray, step: int) -> np.ndarray:
    """Zhang–Suen 細線化的半步：可以拿掉、又不會弄斷筆畫的邊緣像素。"""
    p = np.pad(ink, 1).astype(np.int8)
    n, s, w, e = p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]
    ring = [n, p[:-2, 2:], e, p[2:, 2:], s, p[2:, :-2], w, p[:-2, :-2]]  # 順時針
    count = sum(ring)
    turns = sum((a == 0) & (b == 1) for a, b in zip(ring, ring[1:] + ring[:1], strict=True))
    sides = (n * e * s, e * s * w) if step == 0 else (n * e * w, n * s * w)
    return ink & (count >= 2) & (count <= 6) & (turns == 1) & (sides[0] == 0) & (sides[1] == 0)


def centerline(gray: np.ndarray) -> Ink:
    """黑底白字的筆畫 → 中心線，格式與訓練筆跡相同，可以直接交給 ``render``。"""
    width = estimate_stroke_width(gray > 127)
    if width is None:
        return []
    if width > 8:  # 照片的筆畫可能有幾十 px 粗：先縮小，細線化才不會太久
        size = [max(1, round(n * 8 / width)) for n in gray.shape[::-1]]
        gray = np.asarray(Image.fromarray(gray.astype(np.uint8)).resize(size, Image.BOX))
    ink = gray > 127
    radius = 0  # 剝幾層才變成一條線 ≈ 筆畫的半徑
    while True:
        before = ink
        for step in (0, 1):
            kept = ink & ~_peel(ink, step)
            # 點剝到剩 2×2 時四個像素會同時被拿掉：整塊會消失的，留下左上角那個像素
            near = (
                np.asarray(Image.fromarray(kept).convert("L").filter(ImageFilter.MaxFilter(3))) > 0
            )
            gone = np.pad(ink & ~near, 1)
            ink = kept | (gone & ~np.roll(gone, 1, 0) & ~np.roll(gone, 1, 1))[1:-1, 1:-1]
        if (ink == before).all():
            break
        radius += 1

    pixels = {(int(x), int(y)) for y, x in np.argwhere(ink)}
    around = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy]
    links = {
        (x, y): [q for dx, dy in around if (q := (x + dx, y + dy)) in pixels] for x, y in pixels
    }
    spots = {p: (float(p[0]), float(p[1])) for p in pixels}
    for _ in range(4 * radius):  # 磨掉像素的階梯；端點不動，線才不會縮短
        spots = {
            p: tuple(
                sum(c) / (len(near) + 1) for c in zip(spots[p], *map(spots.get, near), strict=True)
            )
            if len(near) > 1
            else spots[p]
            for p, near in links.items()
        }

    strokes: Ink = []
    left = set(pixels)
    while left:
        part, todo = [], [left.pop()]
        while todo:
            p = todo.pop()
            part.append(p)
            fresh = [q for q in links[p] if q in left]
            left.difference_update(fresh)
            todo += fresh
        xs, ys = zip(*(spots[p] for p in part), strict=True)
        if max(max(xs) - min(xs), max(ys) - min(ys)) <= radius:  # 點：細線化後剩下的短線沒有意義
            strokes.append([(sum(xs) / len(xs), sum(ys) / len(ys))])
        else:
            strokes += [[spots[p], spots[q]] for p in part for q in links[p] if p < q]
    return strokes


def image_from_raster(img: Image.Image | np.ndarray, *, photo: bool | None = None) -> Image.Image:
    """Sketchpad／照片 → 與 ``data/processed`` 相同格式的灰階影像（黑底白字）。

    Args:
        img: 畫布或照片（Pillow 影像或 ``(H, W[, C])`` 陣列）。
        photo: 是否為照片（做光線校正與去雜點）。None 時自動判斷：
            灰階值種類很多（不是乾淨的畫布）就當照片。

    沒有筆跡時回傳 ``(1 + 2 * PADDING)`` 見方的全黑影像。
    """
    gray = to_gray(img)
    arr = np.asarray(gray)
    if float(np.median(arr)) > 127:  # 亮背景 → 反相成黑底白字
        arr = 255 - arr
    if photo is None:
        photo = len(np.unique(arr)) > 64 and float(np.std(arr)) > 2.0
    norm = _normalize_ink(arr.astype(np.uint8), photo)
    mask = norm > 64
    if photo:
        mask = _despeckle(mask)
    empty = Image.new("L", (1 + 2 * PADDING, 1 + 2 * PADDING), 0)
    if not mask.any():
        return empty
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    y0, y1, x0, x1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    crop = norm[y0:y1, x0:x1]
    h, w = crop.shape

    # 與 render.fit_ink 相同的縮放規則
    max_w, max_h = MAX_WIDTH - 2 * PADDING, MAX_HEIGHT - 2 * PADDING
    scale = min(TARGET_HEIGHT / h, max_h / h, max_w / w)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    if (estimate_stroke_width(crop > 127) or 0.0) * scale > MAX_SCALED_STROKE:
        ink = centerline(crop)
        if ink:
            return render(ink)
    content = Image.fromarray(crop.astype(np.uint8)).resize((new_w, new_h), Image.LANCZOS)

    width = estimate_stroke_width(np.asarray(content) > 127)
    if width is not None:
        lo, hi = STROKE_RANGE
        if width > hi:  # 太粗：侵蝕（每次約少 2 px）
            for _ in range(min(4, round((width - 3.0) / 2))):
                content = content.filter(ImageFilter.MinFilter(3))
        elif width < lo:  # 太細：膨脹
            content = content.filter(ImageFilter.MaxFilter(3))

    out = Image.new("L", (new_w + 2 * PADDING, new_h + 2 * PADDING), 0)
    out.paste(content, (PADDING, PADDING))
    return ImageOps.autocontrast(out) if np.asarray(out).max() > 0 else out
