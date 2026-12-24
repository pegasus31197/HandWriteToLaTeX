"""模型 A：DenseNet-B encoder + GRU decoder（無 attention）（負責：billy0621）。

架構：

1. ``DenseNetEncoder``（A–C 共用）→ ``feat (B, 684, h, w)``、``mask (B, h, w)``。
2. masked mean pooling：只對有效格子（``mask == False``）取平均，得到固定長度的影像向量
   ``context (B, 684)``。
3. ``h0 = tanh(Linear(context))`` 作為 GRU 初始 hidden state。
4. 每一步輸入 ``[embedding(y_{t-1}); context]``，經 GRU 後接 ``Linear(dropout([h_t; context]))``
   輸出 logits（不做 softmax）。

推論：``generate(beam_size=1)`` 是 batch 版的 greedy；``beam_size > 1`` 交給 A–C 共用的
``src/models/beam_search.py``，透過 ``encode`` + ``next_token_logprobs`` 這組單步介面接入。
"""

from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from src.data.vocab import EOS_ID, PAD_ID, SOS_ID, UNK_ID, Vocab
from src.models.base import Recognizer
from src.models.beam_search import beam_search
from src.models.encoder import DenseNetEncoder

__all__ = ["GRURecognizer"]

# 生成時不可能產生的 token：<pad>、<sos>、<unk>（<eos> 用來結束）
_NEVER_GENERATED = (PAD_ID, SOS_ID, UNK_ID)


class GRURecognizer(Recognizer):
    """模型 A（無 attention 基準線）。

    Args:
        vocab: ``vocab.txt`` 的 ``Vocab``；輸出維度 V = ``len(vocab)``，``generate`` 用它轉回字串。
        embed_dim、hidden_dim、num_layers、dropout: decoder 超參數
            （``configs/model_a.yaml``）。encoder 一律用共用的預設設定。
    """

    def __init__(
        self,
        vocab: Vocab,
        embed_dim: int = 256,
        hidden_dim: int = 256,
        num_layers: int = 1,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        if embed_dim <= 0:
            raise ValueError(f"embed_dim 須為正整數，收到 {embed_dim}")
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim 須為正整數，收到 {hidden_dim}")
        if num_layers <= 0:
            raise ValueError(f"num_layers 須為正整數，收到 {num_layers}")

        self.vocab = vocab
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.encoder = DenseNetEncoder()
        enc_dim = self.encoder.out_channels

        self.embedding = nn.Embedding(len(vocab), embed_dim, padding_idx=PAD_ID)
        self.embed_dropout = nn.Dropout(dropout)
        self.init_hidden = nn.Linear(enc_dim, num_layers * hidden_dim)
        self.gru = nn.GRU(
            embed_dim + enc_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.out_dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_dim + enc_dim, len(vocab))

    @classmethod
    def from_config(cls, config: dict[str, Any], vocab: Vocab) -> "GRURecognizer":
        """從 ``configs/model_a.yaml`` 的 ``model`` 區段建立（``name`` 以外的鍵都是建構參數）。"""
        kwargs = {k: v for k, v in config.items() if k != "name"}
        return cls(vocab, **kwargs)

    # ------------------------------------------------------------------
    # encoder → memory
    # ------------------------------------------------------------------

    def encode(self, img: Tensor, img_mask: Tensor) -> tuple[Tensor, Tensor]:
        """回傳 ``memory (B, S, 684)`` 與 ``memory_mask (B, S)``（True = padding），S = h·w。"""
        feat, mask = self.encoder(img, img_mask)
        b, _, h, w = feat.shape
        memory = feat.flatten(2).transpose(1, 2)  # (B, h·w, 684)
        return memory, mask.reshape(b, h * w)

    # ------------------------------------------------------------------
    # decoder
    # ------------------------------------------------------------------

    def _pool_context(self, memory: Tensor, memory_mask: Tensor) -> Tensor:
        """對有效格子做 masked mean pooling，回傳 ``context (B, 684)``。"""
        valid = ~memory_mask
        masked = memory.float().masked_fill(memory_mask.unsqueeze(-1), 0.0)
        denom = valid.sum(dim=1, keepdim=True).float().clamp(min=1.0)
        return (masked.sum(dim=1) / denom).to(memory.dtype)

    def decode(self, tgt_in: Tensor, memory: Tensor, memory_mask: Tensor) -> Tensor:
        """Teacher forcing：``tgt_in (B, T)`` → logits ``(B, T, V)``。"""
        b, t = tgt_in.shape
        context = self._pool_context(memory, memory_mask)
        h0 = (
            torch.tanh(self.init_hidden(context))
            .view(b, self.num_layers, self.hidden_dim)
            .transpose(0, 1)
            .contiguous()
        )
        emb = self.embed_dropout(self.embedding(tgt_in))
        ctx_seq = context.unsqueeze(1).expand(-1, t, -1)
        gru_in = torch.cat([emb, ctx_seq], dim=-1)
        gru_out, _ = self.gru(gru_in, h0.to(gru_in.dtype))
        out = self.out_dropout(torch.cat([gru_out, ctx_seq.to(gru_out.dtype)], dim=-1))
        return self.output(out)

    def forward(self, img: Tensor, img_mask: Tensor, tgt_in: Tensor) -> Tensor:
        memory, memory_mask = self.encode(img, img_mask)
        return self.decode(tgt_in, memory, memory_mask)

    def next_token_logprobs(self, prefix: Tensor, memory: Tensor, memory_mask: Tensor) -> Tensor:
        """單步介面（給 beam search）：``prefix (N, t)``（以 ``<sos>`` 開頭）→ ``(N, V)`` log-prob。

        ``memory``、``memory_mask`` 的第 0 維要與 ``prefix`` 對齊（beam 展開時自行
        ``index_select``）。``<pad>``、``<sos>``、``<unk>`` 的 log-prob 設為 -inf，不會被產生。
        """
        logits = self.decode(prefix, memory, memory_mask)[:, -1].float()
        banned = torch.tensor(_NEVER_GENERATED, device=logits.device)
        logits = logits.index_fill(1, banned, float("-inf"))
        return F.log_softmax(logits, dim=-1)

    @torch.no_grad()
    def generate(
        self, img: Tensor, img_mask: Tensor, beam_size: int = 5, max_len: int = 200
    ) -> list[str]:
        """推論（呼叫前請先 ``model.eval()``）。

        ``beam_size=1`` 為 batch 版 greedy，``beam_size > 1`` 用 A–C 共用的 beam search。
        """
        if beam_size > 1:
            return beam_search(self, img, img_mask, beam_size=beam_size, max_len=max_len)
        if beam_size != 1:
            raise ValueError(f"beam_size 須 ≥ 1，收到 {beam_size}")
        memory, memory_mask = self.encode(img, img_mask)
        b = img.shape[0]
        seq = torch.full((b, 1), SOS_ID, dtype=torch.long, device=img.device)
        finished = torch.zeros(b, dtype=torch.bool, device=img.device)
        for _ in range(max_len):
            nxt = self.next_token_logprobs(seq, memory, memory_mask).argmax(dim=-1)
            nxt = nxt.masked_fill(finished, PAD_ID)
            seq = torch.cat([seq, nxt[:, None]], dim=1)
            finished |= nxt == EOS_ID
            if finished.all():
                break
        return [" ".join(self.vocab.decode(row[1:].tolist())) for row in seq]
