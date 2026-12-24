"""Recognizer 介面測試；沒有安裝 torch 的環境會 skip。"""

import inspect

import pytest

torch = pytest.importorskip("torch")

from src.models.base import Recognizer  # noqa: E402


class Dummy(Recognizer):
    def __init__(self, vocab_size: int = 7) -> None:
        super().__init__()
        self.vocab_size = vocab_size

    def forward(self, img, img_mask, tgt_in):
        return torch.zeros(*tgt_in.shape, self.vocab_size)

    def generate(self, img, img_mask, beam_size=5, max_len=200):
        return ["x ^ { 2 }"] * img.shape[0]


def test_recognizer_is_abstract():
    with pytest.raises(TypeError):
        Recognizer()


def test_subclass_must_implement_generate():
    class ForwardOnly(Recognizer):
        def forward(self, img, img_mask, tgt_in):
            return tgt_in

    with pytest.raises(TypeError):
        ForwardOnly()


def test_minimal_subclass_runs():
    model = Dummy()
    img = torch.zeros(2, 1, 32, 64)
    img_mask = torch.zeros(2, 32, 64, dtype=torch.bool)
    tgt_in = torch.ones(2, 5, dtype=torch.long)
    assert model(img, img_mask, tgt_in).shape == (2, 5, 7)
    assert model.generate(img, img_mask) == ["x ^ { 2 }", "x ^ { 2 }"]
    assert isinstance(model, torch.nn.Module)


def test_generate_signature_defaults():
    params = inspect.signature(Recognizer.generate).parameters
    assert list(params) == ["self", "img", "img_mask", "beam_size", "max_len"]
    assert params["beam_size"].default == 5
    assert params["max_len"].default == 200


def test_forward_signature():
    assert list(inspect.signature(Recognizer.forward).parameters) == [
        "self",
        "img",
        "img_mask",
        "tgt_in",
    ]
