"""模型權重的指數移動平均（EMA）。

``EMA.update`` 在每次 optimizer step 之後呼叫：浮點數的參數與 buffer（含 BatchNorm 的
running mean / var）做 ``ema ← ema + (1 − d) · (model − ema)``，其餘（``num_batches_tracked``）
直接複製。做法同 timm 的 ``ModelEmaV2``。

訓練初期平均窗太長會讓 EMA 落後很多，所以實際的 ``d = min(decay, (1 + step) / (10 + step))``：
decay 0.999 時約第 9,000 步才用到 0.999。``step`` 由呼叫端傳入（訓練框架的全域步數），
續訓時不需要另外存。
"""

import copy

import torch
from torch import nn

__all__ = ["EMA"]


class EMA:
    def __init__(self, model: nn.Module, decay: float) -> None:
        if not 0.0 < decay < 1.0:
            raise ValueError(f"ema_decay 必須介於 0 與 1 之間（收到 {decay}）")
        self.decay = decay
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)

    def current_decay(self, step: int) -> float:
        return min(self.decay, (1 + step) / (10 + step))

    @torch.no_grad()
    def update(self, model: nn.Module, step: int) -> None:
        weight = 1.0 - self.current_decay(step)
        ema_float: list[torch.Tensor] = []
        model_float: list[torch.Tensor] = []
        for e, m in zip(
            self.module.state_dict().values(), model.state_dict().values(), strict=True
        ):
            if e.is_floating_point():
                ema_float.append(e)
                model_float.append(m.to(e.dtype))
            else:
                e.copy_(m)
        if ema_float:
            torch._foreach_lerp_(ema_float, model_float, weight)

    def state_dict(self) -> dict[str, torch.Tensor]:
        return self.module.state_dict()

    def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        self.module.load_state_dict(state)
