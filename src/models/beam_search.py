"""A–C 共用的 beam search。

    from src.models.beam_search import beam_search
    preds = beam_search(model, img, img_mask, beam_size=5, max_len=200)

只透過單步介面使用模型，不依賴任何模型的內部細節：

- S 表示序列長度或空間維度 (H, W)。只沿 batch 維度展開，保留模型的空間資訊。
- ``model.encode(img, img_mask) -> (memory (B, S, D), memory_mask (B, S))``，True = padding。
- ``model.next_token_logprobs(prefix (N, t), memory (N, S, D), memory_mask (N, S)) -> (N, V)``：
  ``prefix`` 以 ``<sos>`` 開頭，回傳下一個 token 的 log-prob；不可能產生的 token 為 -inf。
- ``model.vocab.decode(ids)``：id 轉回 token（去掉特殊 token）。

規則（搜尋與停止條件同 HF transformers 的 beam search，``early_stopping=False``、
``length_penalty=1``）：

- 整個 batch 只 encode 一次（與 greedy 相同），之後每張圖各自做 beam。
- 每一步從所有「候選 × 下一個 token」裡依 log-prob 總和由大到小取前 ``2 × beam_size`` 個：
  產生 ``<eos>`` 的移到「已完成」（只收排名在前 ``beam_size`` 的；排名更後面的多半是模型很
  有把握時混進來的雜訊），其餘依序補滿 ``beam_size`` 條未完成的候選。
- **長度正規化**：分數 = log-prob 總和 ÷ 產生的 token 數（含 ``<eos>``），用來在已完成的候選
  之間挑最好的；同一步的候選長度相同，所以搜尋過程只比總和。已完成的候選只保留分數最高的
  ``beam_size`` 條（同 HF 的 ``BeamHypotheses``）。
- 停止（同 HF 的 ``is_done``）：已完成的候選湊滿 ``beam_size`` 條，**而且**其中最差的分數
  ≥ 這一步最高的總和 ÷ 目前長度；或產生的 token 數到 ``max_len``（含 ``<eos>``）。
  兩個條件都不能省：
  - 只看「湊滿 ``beam_size`` 條」：模型很有把握時，雜訊候選會先湊滿，正確的長序列還沒走完
    就被丟掉。
  - 只看「最好的已完成 ≥ 未完成的平均」：平均分數接上有把握的 token 後會**上升**，會在
    更好的長序列走完之前就停（``tests/test_beam_search.py`` 的
    ``test_does_not_stop_before_longer_sequence_overtakes``）。
- 到 ``max_len`` 時有已完成的候選就回傳其中最好的；都沒有完成才回傳未完成候選中分數（同樣
  正規化）最高的那條。（HF 會讓未完成的候選也一起比，這點不同。）
- ``beam_size=1`` 與 greedy 的結果相同（同分時的取捨可能不同）。
"""

from typing import Protocol

import torch
from torch import Tensor

from src.data.vocab import EOS_ID, SOS_ID, Vocab

__all__ = ["StepModel", "beam_search", "beam_search_ids", "beam_search_nbest"]


class StepModel(Protocol):
    """beam search 需要的單步介面（A–C 都要提供）。"""

    vocab: Vocab

    def encode(self, img: Tensor, img_mask: Tensor) -> tuple[Tensor, Tensor]: ...

    def next_token_logprobs(
        self, prefix: Tensor, memory: Tensor, memory_mask: Tensor
    ) -> Tensor: ...


def beam_search_ids(
    model: StepModel,
    memory: Tensor,
    memory_mask: Tensor,
    beam_size: int = 5,
    max_len: int = 200,
) -> tuple[list[int], float]:
    """單張圖的 beam search，只回傳最好的一條（見 ``beam_search_nbest``）。"""
    return beam_search_nbest(model, memory, memory_mask, beam_size, max_len)[0]


@torch.no_grad()
def beam_search_nbest(
    model: StepModel,
    memory: Tensor,
    memory_mask: Tensor,
    beam_size: int = 5,
    max_len: int = 200,
) -> list[tuple[list[int], float]]:
    """單張圖的 beam search。``memory (1, S, D)``、``memory_mask (1, S)``。

    回傳 ``[(token ids, 分數), …]``，分數由高到低，至少 1 條、最多 ``beam_size`` 條（到
    ``max_len`` 還沒湊滿時較少）。ids 不含 ``<sos>``，有完成時以 ``<eos>`` 結尾；
    分數是 log-prob 總和 ÷ ids 的長度。
    """
    if beam_size < 1:
        raise ValueError(f"beam_size 須 ≥ 1，收到 {beam_size}")
    if max_len < 1:
        raise ValueError(f"max_len 須 ≥ 1，收到 {max_len}")
    if memory.shape[0] != 1 or memory_mask.shape[0] != 1:
        raise ValueError("beam search 一次只處理一張圖（memory 的第 0 維須為 1）")
    device = memory.device
    seqs = torch.full((1, 1), SOS_ID, dtype=torch.long, device=device)  # (n, t)
    scores = torch.zeros(1, device=device)  # (n,) log-prob 總和
    finished: list[tuple[float, list[int]]] = []  # (正規化分數, ids)，由高到低、最多 beam_size 條

    for step in range(1, max_len + 1):  # step = 這一步之後產生的 token 數
        n = seqs.shape[0]
        logp = model.next_token_logprobs(
            seqs, memory.expand(n, *memory.shape[1:]), memory_mask.expand(n, *memory_mask.shape[1:])
        ).float()
        vocab_size = logp.shape[1]
        total = (scores[:, None] + logp).flatten()  # (n·V,)
        k = min(2 * beam_size, total.numel())
        top_scores, top_idx = total.topk(k)

        keep_rows: list[int] = []
        keep_tokens: list[int] = []
        keep_scores: list[float] = []
        for rank, (s, idx) in enumerate(zip(top_scores.tolist(), top_idx.tolist(), strict=True)):
            if s == float("-inf") or len(keep_rows) == beam_size:
                break  # 之後都是不可能的 token，或未完成的候選已補滿
            row, token = divmod(idx, vocab_size)
            if token == EOS_ID:
                if rank < beam_size:
                    finished.append((s / step, seqs[row, 1:].tolist() + [EOS_ID]))
            else:
                keep_rows.append(row)
                keep_tokens.append(token)
                keep_scores.append(s)

        finished.sort(key=lambda f: -f[0])  # 穩定排序：同分時先完成的在前
        del finished[beam_size:]
        if not keep_rows:
            break
        if len(finished) == beam_size and finished[-1][0] >= top_scores[0].item() / step:
            break
        rows = torch.tensor(keep_rows, device=device)
        tokens = torch.tensor(keep_tokens, device=device)
        seqs = torch.cat([seqs[rows], tokens[:, None]], dim=1)
        scores = torch.tensor(keep_scores, device=device)
    else:  # 到 max_len 仍有未完成的候選
        if not finished:
            length = seqs.shape[1] - 1
            order = scores.argsort(descending=True, stable=True).tolist()
            return [(seqs[i, 1:].tolist(), float(scores[i]) / length) for i in order]

    if not finished:  # 所有 token 都是 -inf（只會發生在假模型）
        return [([], float("-inf"))]
    return [(ids, score) for score, ids in finished]


@torch.no_grad()
def beam_search(
    model: StepModel,
    img: Tensor,
    img_mask: Tensor,
    beam_size: int = 5,
    max_len: int = 200,
) -> list[str]:
    """``Recognizer.generate`` 的 beam 版本：回傳 B 個以空白串接的 token 字串（不含特殊 token）。"""
    memory, memory_mask = model.encode(img, img_mask)
    out = []
    for i in range(memory.shape[0]):
        ids, _ = beam_search_ids(
            model, memory[i : i + 1], memory_mask[i : i + 1], beam_size=beam_size, max_len=max_len
        )
        out.append(" ".join(model.vocab.decode(ids)))
    return out
