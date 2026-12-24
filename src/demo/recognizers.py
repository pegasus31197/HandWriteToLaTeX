"""Demo 用的辨識器：載入訓練好的模型，或用示範模式先測 UI。

目前只支援模型 C；A、B、D 等各自的 checkpoint 格式確定後再加進 ``load_recognizer``。
接受純 ``state_dict`` 或含 ``"model"`` 鍵的 checkpoint，與評分器一樣優先用 EMA。
"""

import time
from pathlib import Path

import torch
import yaml
from torch import Tensor

from src.data.vocab import Vocab
from src.train.checkpoint import inference_key

__all__ = ["DEMO_EXPRESSIONS", "StubRecognizer", "load_recognizer"]

REPO_ROOT = Path(__file__).resolve().parents[2]

# 示範模式輪流回傳的結果（token 以空白分隔，與 Recognizer.generate 的輸出格式相同）
DEMO_EXPRESSIONS = [
    "x ^ { 2 } - 5 x + 6 = 0",
    "\\frac { 1 } { 2 } + \\frac { 1 } { 3 }",
    "\\int _ { 0 } ^ { 1 } x ^ { 2 } d x",
    "\\sum _ { i = 1 } ^ { n } i",
    "\\sqrt { 2 }",
    "\\lim _ { x \\rightarrow 0 } \\frac { \\sin x } { x }",
]


class StubRecognizer:
    """示範模式：不跑模型，依序回傳 ``DEMO_EXPRESSIONS``，並等 ``delay`` 秒模擬推論。"""

    def __init__(self, delay: float = 0.3) -> None:
        self.delay = delay
        self._count = 0

    def generate(
        self, img: Tensor, img_mask: Tensor, beam_size: int = 5, max_len: int = 200
    ) -> list[str]:
        time.sleep(self.delay)
        out = []
        for _ in range(img.shape[0]):
            out.append(DEMO_EXPRESSIONS[self._count % len(DEMO_EXPRESSIONS)])
            self._count += 1
        return out


def load_recognizer(
    model: str,
    checkpoint: str | Path | None,
    config: str | Path | None = None,
    vocab_path: str | Path = REPO_ROOT / "vocab.txt",
) -> torch.nn.Module:
    """建立模型並載入權重，回傳 eval 模式的 ``Recognizer``。

    ``checkpoint`` 為 None 時保留隨機初始化的權重（只能用來測流程，輸出沒有意義）。
    """
    if model != "c":
        raise ValueError(f"Demo 目前只支援模型 C，收到 {model!r}")
    from src.models.model_c import TransformerRecognizer

    vocab = Vocab.from_file(vocab_path)
    config_path = Path(config) if config else REPO_ROOT / "configs" / "model_c.yaml"
    with open(config_path, encoding="utf-8") as f:
        recognizer = TransformerRecognizer.from_config(yaml.safe_load(f)["model"], vocab)
    if checkpoint is not None:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "model" in state:
            state = state[inference_key(state)]
        recognizer.load_state_dict(state)
    return recognizer.eval()
