"""Checkpoint 讀寫。

兩種檔案，內容都只有 tensor 與 Python 基本型別，可以用 ``torch.load(weights_only=True)`` 安全載入：

- ``last.pt``：每個 epoch 結束覆寫，用來續訓。含 model、optimizer、scheduler、GradScaler、
  已完成的 epoch 數、step、目前最佳結果、RNG 狀態、config。
- 最佳模型 ``{model}_{data}_ep{N}_exp{val}.pt``（CLAUDE.md「訓練」的命名）：只含 ``model``
  （state_dict）、``config``、``epoch``、``val``（val 指標）。Demo 與評估只需要這個檔。

寫入時先寫暫存檔再改名，Colab 在寫到一半時斷線也不會留下壞掉的 checkpoint。
"""

import os
import random
from pathlib import Path
from typing import Any

import torch

__all__ = ["FORMAT", "best_name", "capture_rng", "inference_key", "load", "restore_rng", "save"]

FORMAT = 1


def save(obj: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save({"format": FORMAT, **obj}, tmp)
    os.replace(tmp, path)


def load(path: str | Path) -> dict[str, Any]:
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(obj, dict) or obj.get("format") != FORMAT:
        raise ValueError(f"{path} 不是這個訓練框架存的 checkpoint（format {FORMAT}）")
    return obj


def inference_key(state: dict[str, Any]) -> str:
    """驗證、評分與展示採用相同權重。best 檔已把選定的權重存入 model。"""
    return "ema" if state.get("ema") is not None else "model"


def best_name(model: str, data: str, epoch: int, exp_rate: float) -> str:
    """``c_crohme_ep37_exp43.21.pt``：val ExpRate 以百分比、小數兩位表示。"""
    return f"{model}_{data}_ep{epoch}_exp{exp_rate * 100:.2f}.pt"


def capture_rng() -> dict[str, Any]:
    state: dict[str, Any] = {"python": random.getstate(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng(state: dict[str, Any]) -> None:
    py = state["python"]
    # weights_only 載入後 tuple 可能變成 list，random.setstate 只吃 tuple
    random.setstate((py[0], tuple(py[1]), py[2]))
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])
