"""模型登錄表：config 的 ``model.name`` → 建立 ``Recognizer`` 的函式。

各模型負責人寫好模型後，在 ``MODEL_BUILDERS`` 加一行即可接上訓練框架：
函式收 ``(model_config, vocab)``，``model_config`` 是 YAML 的 ``model`` 區段（含 ``name``）。
"""

from collections.abc import Callable
from typing import Any

from torch import nn

from src.data.vocab import Vocab

__all__ = ["MODEL_BUILDERS", "build_model"]


def _build_a(config: dict[str, Any], vocab: Vocab) -> nn.Module:
    from src.models.model_a import GRURecognizer

    return GRURecognizer.from_config(config, vocab)


def _build_b(config: dict[str, Any], vocab: Vocab) -> nn.Module:
    from src.models.model_b import AttentionGRURecognizer

    return AttentionGRURecognizer.from_config(config, vocab)


def _build_c(config: dict[str, Any], vocab: Vocab) -> nn.Module:
    from src.models.model_c import TransformerRecognizer

    return TransformerRecognizer.from_config(config, vocab)


MODEL_BUILDERS: dict[str, Callable[[dict[str, Any], Vocab], nn.Module]] = {
    "a": _build_a,
    "b": _build_b,
    "c": _build_c,
}


def build_model(config: dict[str, Any], vocab: Vocab) -> nn.Module:
    name = config.get("name")
    if name not in MODEL_BUILDERS:
        raise ValueError(f"未知的模型 {name!r}；目前有：{', '.join(sorted(MODEL_BUILDERS))}")
    return MODEL_BUILDERS[name](config, vocab)
