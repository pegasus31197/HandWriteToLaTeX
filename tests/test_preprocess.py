"""Demo 輸入前處理（src/data/preprocess.py）。"""

import math

import pytest

from src.data.preprocess import MAX_POINTS, MAX_STROKES, ink_from_json, ink_to_image, to_batch
from src.data.render import PADDING, TARGET_HEIGHT, render


def test_ink_from_json_converts_and_skips_empty_strokes():
    ink = ink_from_json([[[0, 0], [10.5, 20, 0.7, 123]], [], [[3, 4]]])
    assert ink == [[(0.0, 0.0), (10.5, 20.0)], [(3.0, 4.0)]]


@pytest.mark.parametrize(
    "bad",
    [
        "not a list",
        [[[0, 0]], "stroke"],
        [[[0]]],
        [[["a", 1]]],
        [[[True, 1]]],
        [[[math.nan, 1]]],
        [[[1, math.inf]]],
        [[None]],
    ],
)
def test_ink_from_json_rejects_bad_input(bad):
    with pytest.raises(ValueError):
        ink_from_json(bad)


def test_ink_from_json_limits():
    with pytest.raises(ValueError):
        ink_from_json([[[0, 0]]] * (MAX_STROKES + 1))
    with pytest.raises(ValueError):
        ink_from_json([[[i, i] for i in range(MAX_POINTS + 1)]])


def test_ink_to_image_matches_training_render():
    ink = ink_from_json([[[0, 0], [300, 150]], [[50, 140], [60, 10]]])
    image = ink_to_image(ink)
    assert image.tobytes() == render(ink).tobytes()
    assert image.height == TARGET_HEIGHT + 2 * PADDING


def test_to_batch():
    torch = pytest.importorskip("torch")
    image = ink_to_image([[(0.0, 0.0), (200.0, 80.0)]])
    img, mask = to_batch(image)
    assert img.shape == (1, 1, image.height, image.width)
    assert img.dtype == torch.float32
    assert 0.0 <= img.min() and img.max() <= 1.0 and img.max() > 0.9
    assert mask.shape == (1, image.height, image.width)
    assert mask.dtype == torch.bool and not mask.any()
