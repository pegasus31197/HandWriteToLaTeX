"""所有模型（A–D）共用的 Recognizer 介面。【凍結】

張量慣例（A–C 共用；模型 D 的例外寫在各方法的 docstring）：

- ``img``：``(B, 1, H, W)``、float32、值域 [0, 1]，0 = 背景（黑底白字）。
  batch 內以 0 補到相同的 H、W。
- ``img_mask``：``(B, H, W)``、bool，**True = padding**，False = 有效像素。
  與 PyTorch ``key_padding_mask`` / ``masked_fill`` 的慣例相同。
  encoder 輸出的 1/16 解析度 mask 也用同樣的語意。
- ``tgt_in``：``(B, T)``、int64，以 ``<sos>`` 開頭，以 ``<pad>`` (= 0) 補齊。
  teacher forcing 的目標序列是 ``tgt_in`` 左移一格並以 ``<eos>`` 結尾。
"""

from abc import ABC, abstractmethod

from torch import Tensor, nn


class Recognizer(nn.Module, ABC):
    """手寫數學式 → LaTeX 的統一介面。子類別必須實作 ``forward`` 與 ``generate``。"""

    @abstractmethod
    def forward(self, img: Tensor, img_mask: Tensor, tgt_in: Tensor) -> Tensor:
        """Teacher forcing，回傳 logits。

        Args:
            img: ``(B, 1, H, W)`` float32，見模組 docstring。
            img_mask: ``(B, H, W)`` bool，True = padding。
            tgt_in: ``(B, T)`` int64，以 ``<sos>`` 開頭、``<pad>`` 補齊。

        Returns:
            ``(B, T, V)`` 的 logits。V 是模型自己的輸出 vocab 大小：
            A–C 為 ``len(vocab.txt)``；模型 D 可以沿用 TrOCR 的 tokenizer
            （此時 ``tgt_in`` 也是 TrOCR 的 token id），或改用 vocab.txt。

        模型 D 例外：``img`` 的格式由 D 自己的 transform 決定
        （TrOCR processor，``(B, 3, 384, 384)``），``img_mask`` 可以忽略。
        """

    @abstractmethod
    def generate(
        self, img: Tensor, img_mask: Tensor, beam_size: int = 5, max_len: int = 200
    ) -> list[str]:
        """推論，回傳 B 個 LaTeX 字串。

        Args:
            img: 同 ``forward``。
            img_mask: 同 ``forward``。
            beam_size: beam search 寬度；``beam_size=1`` 等同 greedy decoding。
            max_len: 最多產生的 token 數，含 ``<eos>``。

        Returns:
            長度為 B 的 list。每個字串是預測的 token 以單一空白串接
            （例如 ``"x ^ { 2 }"``），不含 ``<sos>``、``<eos>``、``<pad>``。
            評估時會再經過 ``normalize``，所以空白格式不影響分數。
        """
