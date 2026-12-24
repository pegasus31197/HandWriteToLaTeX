"""渲染與 ink 層資料增強：尺寸上限、黑底白字、增強範圍。"""

import random

import pytest

from src.data.render import (
    MAX_HEIGHT,
    MAX_WIDTH,
    PADDING,
    TARGET_HEIGHT,
    Augment,
    fit_ink,
    random_augment,
    render,
    simplify_ink,
    transform_ink,
)

X_INK = [[(0, 0), (10, 10)], [(10, 0), (0, 10)]]  # 正方形的 x
WIDE_INK = [[(0, 0), (500, 0), (1000, 10)], [(0, 10), (1000, 0)]]  # 寬高比 100:1
TALL_FRACTION = [[(0, 0), (40, 0)], [(0, 20), (40, 20)], [(0, 40), (40, 40)]]


def test_fixed_height_without_augmentation():
    img = render(X_INK)
    assert img.mode == "L"
    assert img.height == TARGET_HEIGHT + 2 * PADDING == 116
    assert img.width == TARGET_HEIGHT + 2 * PADDING  # 正方形
    assert img.getextrema() == (0, 255)


def test_scale_invariant_to_coordinate_units():
    big = [[(x * 37.5 + 1000, y * 37.5 - 500) for x, y in st] for st in X_INK]
    assert render(big).tobytes() == render(X_INK).tobytes()


def test_wide_expression_limited_by_width():
    img = render(WIDE_INK)
    assert img.width == MAX_WIDTH
    assert img.height < TARGET_HEIGHT + 2 * PADDING


def test_padding_is_background():
    img = render(TALL_FRACTION)
    w, h = img.size
    px = img.load()
    border = [px[x, y] for x in range(w) for y in range(h) if min(x, y, w - 1 - x, h - 1 - y) < 5]
    assert max(border) == 0


@pytest.mark.parametrize("ink", [X_INK, WIDE_INK, TALL_FRACTION])
def test_augmented_size_within_limits(ink):
    rng = random.Random(0)
    for _ in range(200):
        img = render(ink, random_augment(rng))
        assert img.height <= MAX_HEIGHT and img.width <= MAX_WIDTH


def test_random_augment_ranges():
    rng = random.Random(1)
    for _ in range(500):
        a = random_augment(rng)
        assert -3 <= a.rotation <= 3
        assert -0.1 <= a.shear <= 0.1
        assert 0.9 <= a.scale <= 1.1
        assert 2 <= a.stroke_width <= 4


def test_scale_changes_target_height():
    assert render(X_INK, Augment(scale=1.1)).height == 110 + 2 * PADDING
    assert render(X_INK, Augment(scale=0.9)).height == 90 + 2 * PADDING


def test_stroke_width_changes_ink_amount():
    def ink_sum(width):
        return sum(render(X_INK, Augment(stroke_width=width)).tobytes())

    assert ink_sum(2) < ink_sum(3) < ink_sum(4)


def test_rotation_direction_counter_clockwise_on_screen():
    # 中心右邊的點逆時針轉 90° 會跑到中心上方（y 較小）
    (p,) = transform_ink([[(1.0, 0.0)], [(-1.0, 0.0)]], Augment(rotation=90))[0]
    assert p == pytest.approx((0.0, -1.0), abs=1e-9)


def test_shear_moves_x_with_y():
    out = transform_ink([[(0.0, -1.0), (0.0, 1.0)]], Augment(shear=0.1))
    assert out[0][0] == pytest.approx((-0.1, -1.0))
    assert out[0][1] == pytest.approx((0.1, 1.0))


def test_degenerate_inks():
    line = render([[(0, 5), (100, 5)]])  # 高度為 0：只受寬度限制
    assert line.width == MAX_WIDTH and line.height == 1 + 2 * PADDING
    dot = render([[(3, 3)]])  # 單點畫成圓點
    assert dot.size == (1 + 2 * PADDING, 1 + 2 * PADDING)
    assert dot.getpixel((PADDING, PADDING)) == 255
    empty = render([])
    assert empty.getextrema() == (0, 0)


def test_fit_ink_maps_to_padding_origin():
    fitted, w, h = fit_ink([[(10, 20), (30, 70)]])
    assert fitted[0][0] == (PADDING, PADDING)
    assert fitted[0][1] == pytest.approx((PADDING + 40, PADDING + 100))
    assert (w, h) == (40 + 2 * PADDING, 100 + 2 * PADDING)


def test_simplify_ink_keeps_endpoints():
    stroke = [(0.0, 0.0), (0.1, 0.0), (0.2, 0.0), (1.0, 0.0), (1.1, 0.0)]
    assert simplify_ink([stroke, [(5.0, 5.0)]], 0.5) == [
        [(0.0, 0.0), (1.0, 0.0), (1.1, 0.0)],
        [(5.0, 5.0)],
    ]


def test_render_is_deterministic():
    aug = Augment(rotation=2.5, shear=-0.05, scale=0.95, stroke_width=2.7)
    assert render(X_INK, aug).tobytes() == render(X_INK, aug).tobytes()
