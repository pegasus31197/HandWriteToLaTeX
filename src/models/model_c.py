"""模型 C：DenseNet-B encoder + Transformer decoder（負責：pegasus31197）。

架構：

1. ``DenseNetEncoder``（A–C 共用）→ ``feat (B, 684, h, w)``、``mask (B, h, w)``。
2. 1×1 conv 把 684 維投影到 ``d_model``，加上 2D sine 位置編碼（前一半維度編 y、後一半編 x，
   用格子的絕對座標，不依影像大小正規化），再做 LayerNorm，攤平成 ``memory (B, h·w, d_model)``。
3. token embedding → LayerNorm，加上 1D sine 位置編碼 → ``nn.TransformerDecoder``
   （pre-LN、causal mask；``<pad>`` 與影像 padding 都用 key padding mask 擋掉）
   → Linear 輸出 logits。
   embedding 後接 LayerNorm（同 BTTR），不用「× sqrt(d_model)」：``nn.Embedding`` 預設以 N(0, 1)
   初始化，再乘 sqrt(256) = 16 會讓 token 佔滿 residual stream（初始化時 cross-attention 的
   影像訊號只佔約 2%），decoder 會先學成只看前文的語言模型，很久才開始看影像。

推論：``generate(beam_size=1)`` 是 batch 版的 greedy；``beam_size > 1`` 交給 A–C 共用的
``src/models/beam_search.py``，它只用 ``encode`` + ``next_token_logprobs`` 這組單步介面。
每一步都重算整段前綴，序列最長 200 個 token，3 層 decoder，成本可以接受，也不用維護 KV cache。
"""

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from src.data.vocab import EOS_ID, PAD_ID, SOS_ID, UNK_ID, Vocab
from src.models.base import Recognizer
from src.models.beam_search import beam_search
from src.models.encoder import DenseNetEncoder

__all__ = ["TransformerRecognizer", "sine_encoding_1d", "sine_encoding_2d"]

# 生成時不可能產生的 token：<pad>、<sos>、<unk>（<eos> 用來結束）
_NEVER_GENERATED = (PAD_ID, SOS_ID, UNK_ID)


def sine_encoding_1d(positions: Tensor, dim: int) -> Tensor:
    """``(N,)`` 的位置 → ``(N, dim)`` 的 sine 位置編碼（Vaswani et al.）。``dim`` 須為偶數。"""
    if dim % 2:
        raise ValueError(f"dim 須為偶數，收到 {dim}")
    freq = torch.exp(
        torch.arange(0, dim, 2, device=positions.device, dtype=torch.float32)
        * (-math.log(10000.0) / dim)
    )
    angles = positions.float()[:, None] * freq[None, :]
    pe = torch.empty(len(positions), dim, device=positions.device)
    pe[:, 0::2] = torch.sin(angles)
    pe[:, 1::2] = torch.cos(angles)
    return pe


def sine_encoding_2d(height: int, width: int, dim: int, device: Any = None) -> Tensor:
    """``(height·width, dim)``，依列優先攤平；前一半維度編 y，後一半編 x。``dim`` 須為 4 的倍數。"""
    if dim % 4:
        raise ValueError(f"dim 須為 4 的倍數，收到 {dim}")
    half = dim // 2
    pe_y = sine_encoding_1d(torch.arange(height, device=device), half)
    pe_x = sine_encoding_1d(torch.arange(width, device=device), half)
    pe = torch.cat(
        [
            pe_y[:, None, :].expand(height, width, half),
            pe_x[None, :, :].expand(height, width, half),
        ],
        dim=-1,
    )
    return pe.reshape(height * width, dim)


class TransformerRecognizer(Recognizer):
    """模型 C。

    Args:
        vocab: ``vocab.txt`` 的 ``Vocab``；輸出維度 V = ``len(vocab)``，``generate`` 用它轉回字串。
        d_model、nhead、num_layers、dim_feedforward、dropout: decoder 超參數
            （``configs/model_c.yaml``）。encoder 一律用共用的預設設定。
    """

    def __init__(
        self,
        vocab: Vocab,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 3,
        dim_feedforward: int = 1024,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        if d_model % 4:
            raise ValueError(f"d_model 須為 4 的倍數，收到 {d_model}")
        self.vocab = vocab
        self.d_model = d_model

        self.encoder = DenseNetEncoder()
        self.feature_proj = nn.Conv2d(self.encoder.out_channels, d_model, kernel_size=1)
        self.feature_norm = nn.LayerNorm(d_model)

        self.embedding = nn.Embedding(len(vocab), d_model, padding_idx=PAD_ID)
        self.embed_norm = nn.LayerNorm(d_model)
        self.embed_dropout = nn.Dropout(dropout)
        layer = nn.TransformerDecoderLayer(
            d_model,
            nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers, norm=nn.LayerNorm(d_model))
        self.output = nn.Linear(d_model, len(vocab))

    @classmethod
    def from_config(cls, config: dict[str, Any], vocab: Vocab) -> "TransformerRecognizer":
        """從 ``configs/model_c.yaml`` 的 ``model`` 區段建立（``name`` 以外的鍵都是建構參數）。"""
        kwargs = {k: v for k, v in config.items() if k != "name"}
        return cls(vocab, **kwargs)

    # ------------------------------------------------------------------
    # encoder → memory
    # ------------------------------------------------------------------

    def encode(self, img: Tensor, img_mask: Tensor) -> tuple[Tensor, Tensor]:
        """回傳 ``memory (B, S, d_model)`` 與 ``memory_mask (B, S)``（True = padding），S = h·w。"""
        feat, mask = self.encoder(img, img_mask)
        feat = self.feature_proj(feat)  # (B, d, h, w)
        b, d, h, w = feat.shape
        memory = feat.flatten(2).transpose(1, 2)  # (B, h·w, d)
        memory = memory + sine_encoding_2d(h, w, d, device=memory.device).to(memory.dtype)
        return self.feature_norm(memory), mask.reshape(b, h * w)

    # ------------------------------------------------------------------
    # decoder
    # ------------------------------------------------------------------

    def decode(self, tgt_in: Tensor, memory: Tensor, memory_mask: Tensor) -> Tensor:
        """Teacher forcing：``tgt_in (B, T)`` → logits ``(B, T, V)``。"""
        t = tgt_in.shape[1]
        x = self.embed_norm(self.embedding(tgt_in))
        x = x + sine_encoding_1d(torch.arange(t, device=x.device), self.d_model).to(x.dtype)
        x = self.embed_dropout(x)
        causal = torch.triu(torch.ones(t, t, dtype=torch.bool, device=x.device), diagonal=1)
        out = self.decoder(
            x,
            memory,
            tgt_mask=causal,
            tgt_key_padding_mask=tgt_in == PAD_ID,
            memory_key_padding_mask=memory_mask,
            tgt_is_causal=True,
        )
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
