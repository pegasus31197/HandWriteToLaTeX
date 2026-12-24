"""模型 B、C、D 的 attention 熱力圖：輸出每個 token 時，模型在看影像的哪裡。

``attention_maps(model, img, tokens, ids)`` 沿著已經辨識好的答案重走一次 decoder
（teacher forcing），取出 decoder → 影像的 attention。所以不論答案來自 greedy 或
beam search，熱力圖都和畫面上的答案一致；不需要重新訓練，也不影響 ``generate`` 的時間。
模型 D 的答案是正規化過的，要另外給原始輸出 ``ids`` 才能重現模型當時讀到的前綴。

- B（GRU + attention）：每一步本來就只有一張 attention。
- C（Transformer decoder）、D（TrOCR）：有多層、多個 head，取**最後一層、所有 head 的平均**。
- A 沒有 attention（整張圖壓成一個平均向量），回傳 None。

熱力圖的解析度是 B、C 每格 16 px，D 為 24 × 24 格（``image_mode="resize"`` 時橫向跟著式子
拉寬），所以只能看出大概位置，不是逐像素的判斷依據。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import accumulate

import numpy as np
import torch
from PIL import Image
from torch import Tensor

from src.data.dataset import collate, image_to_tensor
from src.data.normalize import normalize, tokenize
from src.data.vocab import SOS_ID

__all__ = ["AttentionMaps", "attention_maps", "has_attention", "overlay", "token_spans"]

GLOW = np.array([255.0, 120.0, 0.0])  # 注意力最高處的底色（橘）
DIM_INK = 0.45  # 沒被注意到的筆跡亮度；被注意到的筆跡是全白


@dataclass(frozen=True)
class AttentionMaps:
    weights: Tensor  # (T, h, w)，第 t 張對應第 t 個 token，每張總和為 1
    extent: tuple[int, int, int, int]  # h × w 格子涵蓋的影像範圍 (x0, y0, x1, y1)，單位 px
    replayed: bool = False  # True = 沒有（或對不上）模型 D 的原始輸出，改用正規化後的答案重算


def has_attention(model: torch.nn.Module) -> bool:
    """模型 B、C、D 有 decoder → 影像的 attention；A 沒有。"""
    from src.models.model_b import AttentionGRURecognizer
    from src.models.model_c import TransformerRecognizer
    from src.models.model_d import TrOCRRecognizer

    return isinstance(model, (AttentionGRURecognizer, TransformerRecognizer, TrOCRRecognizer))


@torch.no_grad()
def attention_maps(
    model: torch.nn.Module,
    img: Image.Image,
    tokens: Sequence[str],
    ids: Sequence[int] | None = None,
) -> AttentionMaps | None:
    """``img`` 是前處理後的影像（黑底白字）；模型沒有 attention 時回傳 None。

    ``ids``：模型 D 正規化前輸出的 TrOCR id（不含起始與結尾），其他模型不需要。
    和 ``generate`` 一樣，呼叫前請先 ``model.eval()``。
    """
    from src.models.model_b import AttentionGRURecognizer
    from src.models.model_d import TrOCRRecognizer

    if not has_attention(model):
        return None
    if isinstance(model, TrOCRRecognizer):
        return _maps_d(model, img, tokens, ids)
    weights_of = _weights_b if isinstance(model, AttentionGRURecognizer) else _weights_c

    device = next(model.parameters()).device
    batch = collate([{"id": "", "latex": "", "img": image_to_tensor(img)}])
    x, mask = batch["img"].to(device), batch["img_mask"].to(device)
    h, w = x.shape[-2] // 16, x.shape[-1] // 16  # collate 已補到 16 的倍數
    if not tokens:
        return AttentionMaps(torch.zeros(0, h, w), (0, 0, 16 * w, 16 * h))
    # 第 t 個 token 是讀入 <sos> 與前 t 個 token 之後產生的
    ids = torch.tensor([[SOS_ID, *model.vocab.encode(list(tokens[:-1]))]], device=device)
    weights = weights_of(model, x, mask, ids).float().cpu().reshape(len(tokens), h, w)
    return AttentionMaps(weights, (0, 0, 16 * w, 16 * h))


def _weights_b(model, x: Tensor, mask: Tensor, ids: Tensor) -> Tensor:
    memory, pad, key, state = model._start(*model.encode(x, mask))
    maps = []
    for token in ids.unbind(1):
        _, state, att = model._step(token, memory, pad, key, state)
        maps.append(att[0])
    return torch.stack(maps)


def _weights_c(model, x: Tensor, mask: Tensor, ids: Tensor) -> Tensor:
    from src.models.model_c import sine_encoding_1d

    # nn.TransformerDecoderLayer 寫死 need_weights=False。這裡照 norm_first 的順序自己走一遍，
    # 不掛 hook：Demo 的多個請求共用同一個模型，hook 會攔到別人的推論。
    memory, pad = model.encode(x, mask)
    t = ids.shape[1]
    h = model.embed_norm(model.embedding(ids))
    h = h + sine_encoding_1d(torch.arange(t, device=h.device), model.d_model).to(h.dtype)
    causal = torch.triu(torch.ones(t, t, dtype=torch.bool, device=h.device), diagonal=1)
    weights = None
    for layer in model.decoder.layers:
        q = layer.norm1(h)
        h = h + layer.self_attn(q, q, q, attn_mask=causal, need_weights=False)[0]
        out, weights = layer.multihead_attn(
            layer.norm2(h), memory, memory, key_padding_mask=pad, need_weights=True
        )
        h = h + out
        h = h + layer.linear2(layer.activation(layer.linear1(layer.norm3(h))))
    return weights[0]


def token_spans(text: str, tokens: Sequence[str]) -> list[tuple[int, int]]:
    """每個 token 在 ``text`` 裡的字元範圍；``text`` 必須是 ``tokens`` 依序接起來（可含空白）。"""
    spans, pos = [], 0
    for token in tokens:
        start = text.find(token, pos)
        if start < 0 or text[pos:start].strip():
            raise ValueError(f"{text!r} 的第 {pos} 個字元起對不上 token {token!r}")
        pos = start + len(token)
        spans.append((start, pos))
    return spans


def _align(tokenizer, ids: Sequence[int], tokens: Sequence[str]) -> tuple[list, list] | None:
    """原始輸出 ``ids`` 的每個 piece、畫面上的每個 token 在原始文字裡的範圍（空白不計）。

    normalize 只補上或拿掉大括號時對得上，補上的括號範圍是空的；順序或寫法有改就回傳 None。
    """

    def spans(parts: Sequence[str]) -> list[tuple[int, int]]:
        ends = list(accumulate(len("".join(p.split())) for p in parts))
        return list(zip([0, *ends], ends, strict=False))

    def solid(seq: Sequence[str]) -> list[int]:
        return [i for i, t in enumerate(seq) if t not in ("{", "}")]

    raw = tokenize(tokenizer.decode(ids, skip_special_tokens=True))
    pieces = [tokenizer.decode([i], skip_special_tokens=True) for i in ids]
    if "".join("".join(pieces).split()) != "".join("".join(raw).split()):
        return None
    if raw == list(tokens):
        return spans(pieces), spans(raw)
    if [raw[i] for i in solid(raw)] != [tokens[i] for i in solid(tokens)]:
        return None
    found = [(0, 0)] * len(tokens)
    raw_spans = spans(raw)
    for i, j in zip(solid(tokens), solid(raw), strict=True):
        found[i] = raw_spans[j]
    return spans(pieces), found


def _maps_d(
    model, img: Image.Image, tokens: Sequence[str], ids: Sequence[int] | None
) -> AttentionMaps:
    from src.models.model_d import DECODER_START_ID, to_pixels

    enc_cfg = model.model.config.encoder
    grid = int(enc_cfg.image_size) // int(enc_cfg.patch_size)
    if model.image_mode == "pad":  # to_pixels 先補成正方形、內容置中
        side = max(img.size)
        x0, y0 = -((side - img.width) // 2), -((side - img.height) // 2)
        extent = (x0, y0, x0 + side, y0 + side)
    else:
        extent = (0, 0, img.width, img.height)
    if not tokens:
        return AttentionMaps(torch.zeros(0, grid, grid), extent)

    # TrOCR 的 token（sentencepiece）和 LaTeX token 切法不同：用字元位置對應，
    # 一個 LaTeX token 由多個 piece 組成時取平均。
    aligned = _align(model.tokenizer, ids, tokens) if ids else None
    if aligned:
        offsets, spans = aligned
    else:
        text = normalize(" ".join(tokens))  # 與訓練標註相同的寫法
        if tokenize(text) != list(tokens):
            raise ValueError("tokens 不是 normalize 過的結果")
        spans = token_spans(text, tokens)
        enc = model.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        ids, offsets = enc["input_ids"], enc["offset_mapping"]
    param = next(model.parameters(), None)  # int8 模型的 Linear 權重不算 parameter
    device = param.device if param is not None else torch.device("cpu")
    pixels = to_pixels(img, model.image_mode, model.image_size).unsqueeze(0).to(device)
    prefix = torch.tensor([[DECODER_START_ID, *ids[:-1]]], device=device)
    # encoder 分開跑：只有 decoder 需要輸出 attention
    encoded = model.model.encoder(pixel_values=pixels).last_hidden_state
    out = model.model(
        encoder_outputs=(encoded,),
        decoder_input_ids=prefix,
        output_attentions=True,
        use_cache=False,
    )
    pieces = out.cross_attentions[-1][0].float().mean(0).cpu()  # (P, 特殊 token + grid²)
    pieces = pieces[:, -grid * grid :]  # 去掉 encoder 開頭的 [CLS]（DeiT 另有 distillation token）
    pieces = pieces / pieces.sum(1, keepdim=True).clamp_min(1e-12)

    rows = []
    for start, end in spans:
        # a < b：<unk> 這類沒有文字的 piece 夾在中間時不算
        hit = [i for i, (a, b) in enumerate(offsets) if a < b and a < end and b > start]
        rows.append(pieces[hit].mean(0) if hit else torch.zeros(grid * grid))
    return AttentionMaps(torch.stack(rows).reshape(-1, grid, grid), extent, replayed=not aligned)


def overlay(img: Image.Image, maps: AttentionMaps, index: int) -> Image.Image:
    """第 ``index`` 個 token 的熱力圖疊在影像上（以該張的最大值為 1）。"""
    a = maps.weights[index].numpy()
    heat = Image.fromarray((a / max(float(a.max()), 1e-12) * 255).astype(np.uint8))
    x0, y0, x1, y1 = maps.extent
    heat = heat.resize((x1 - x0, y1 - y0), Image.Resampling.BILINEAR)
    heat = heat.crop((-x0, -y0, img.width - x0, img.height - y0))
    hot = np.asarray(heat, dtype=np.float32)[..., None] / 255
    ink = np.asarray(img.convert("L"), dtype=np.float32)[..., None] / 255
    glow = hot * GLOW
    lit = 255 * (DIM_INK + (1 - DIM_INK) * hot)
    return Image.fromarray((glow * (1 - ink) + lit * ink).astype(np.uint8))
