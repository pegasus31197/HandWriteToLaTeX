"""模型 D：微調預訓練 TrOCR（``microsoft/trocr-small-handwritten``）。負責：joe20051119。

和 A–C 的差異（``src/models/base.py`` 允許的例外）：

- ``img``：``(B, 3, 384, 384)``，由 ``to_pixels`` 產生；``img_mask`` 忽略。
- 輸出 vocab 沿用 TrOCR 的 tokenizer（XLM-R sentencepiece，方案 (a)），直接訓練 LaTeX 字串，
  保留預訓練 decoder 的知識。``generate`` 解碼後經 ``normalize`` → ``tokenize``，以單一空白
  串接，格式與 A–C 相同。
- ``tgt_in``：TrOCR 的 token id，以 ``DECODER_START_ID``（``</s>`` = 2）開頭、
  ``TROCR_PAD_ID``（1）補齊；``tgt_out`` 以 -100 補齊（loss 的 ``ignore_index``）。

TrOCR 設定（漏掉會靜悄悄地出錯）：

- 解碼起始 token 是 2（``</s>``），不是 ``<s>``（0）：預訓練權重 ``generate`` 的結果就是
  ``[2, 內容..., 2]``，中間不會先產生 ``<s>``，所以 label 去掉 tokenizer 加的開頭 ``<s>``。
- label 的 padding 一律 -100，不能用 1，否則 loss 會去學 padding。

tokenizer：一律用 ``XLMRobertaConverter`` 把 ``sentencepiece.bpe.model`` 轉成 fast tokenizer
（只需要 ``protobuf``）。transformers 5 的 ``AutoTokenizer`` 要 ``sentencepiece``（不在
``requirements.txt``），沒有時會錯誤地改走 tiktoken 而失敗；在開啟「智慧型應用程式控制」的
Windows 上 ``sentencepiece`` 的 DLL 也會被擋。統一走轉換器，Colab 訓練與本機推論結果一致。
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageOps
from torch import Tensor

from src.data.dataset import image_to_tensor
from src.data.normalize import normalize, tokenize
from src.models.base import Recognizer

__all__ = [
    "DECODER_START_ID",
    "IMAGE_MODES",
    "IMAGE_SIZE",
    "LABEL_PAD_ID",
    "PRETRAINED",
    "TROCR_EOS_ID",
    "TROCR_PAD_ID",
    "TrOCRRecognizer",
    "collate_d",
    "encode_targets",
    "load_tokenizer",
    "to_pixels",
]

PRETRAINED = "microsoft/trocr-small-handwritten"
IMAGE_SIZE = 384
IMAGE_MODES = ("pad", "resize")
DECODER_START_ID = 2  # </s>：TrOCR 預訓練時的解碼起始 token
TROCR_PAD_ID = 1
TROCR_EOS_ID = 2
LABEL_PAD_ID = -100

_XLMR_SPECIALS = {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3}


class _SpmFile:
    """``XLMRobertaConverter`` 只需要 ``vocab_file`` 與 4 個特殊 token 的 id。"""

    handle_byte_fallback = False

    def __init__(self, vocab_file: str | Path) -> None:
        self.vocab_file = str(vocab_file)

    def convert_tokens_to_ids(self, token: str) -> int:
        return _XLMR_SPECIALS[token]


def load_tokenizer(pretrained: str = PRETRAINED):
    """TrOCR（XLM-R sentencepiece）的 fast tokenizer，不需要 ``sentencepiece`` 套件。"""
    from transformers import PreTrainedTokenizerFast
    from transformers.convert_slow_tokenizer import XLMRobertaConverter

    local = Path(pretrained) / "sentencepiece.bpe.model"
    if local.exists():
        spm = local
    else:
        from huggingface_hub import hf_hub_download

        spm = hf_hub_download(pretrained, "sentencepiece.bpe.model")
    return PreTrainedTokenizerFast(
        tokenizer_object=XLMRobertaConverter(_SpmFile(spm)).converted(),
        bos_token="<s>",
        eos_token="</s>",
        unk_token="<unk>",
        pad_token="<pad>",
        cls_token="<s>",
        sep_token="</s>",
        mask_token="<mask>",
    )


def to_pixels(img: Image.Image, mode: str = "pad", size: int = IMAGE_SIZE) -> Tensor:
    """``data/processed`` 的黑底白字灰階影像 → TrOCR 的 ``(3, size, size)`` 輸入。

    1. 反相成白底黑字（TrOCR 用白底黑字的手寫文字行預訓練）。
    2. ``mode="pad"``：先以白色補成正方形（內容置中、保持長寬比）再縮放；
       ``mode="resize"``：直接縮放成正方形（processor 的預設，寬式子會被壓扁）。
    3. 雙三次插值縮放到 ``size``，正規化到 [-1, 1]（mean = std = 0.5，與 TrOCR 的
       image processor 設定相同），複製成 3 個 channel。
    """
    if mode not in IMAGE_MODES:
        raise ValueError(f"image_mode 必須是 {IMAGE_MODES} 之一，收到 {mode!r}")
    gray = ImageOps.invert(img.convert("L"))
    if mode == "pad":
        side = max(gray.width, gray.height)
        canvas = Image.new("L", (side, side), 255)
        canvas.paste(gray, ((side - gray.width) // 2, (side - gray.height) // 2))
        gray = canvas
    gray = gray.resize((size, size), Image.Resampling.BICUBIC)
    t = image_to_tensor(gray).sub_(0.5).div_(0.5)
    return t.expand(3, -1, -1).contiguous()


def encode_targets(
    tokenizer, latexes: Sequence[str], max_len: int | None = None
) -> list[list[int]]:
    """LaTeX → TrOCR token id（去掉開頭的 ``<s>``，保留結尾的 ``</s>``）。

    ``max_len`` 含 ``</s>``；超過時截斷並保留 ``</s>``（只應用於 train）。
    """
    out = []
    for ids in tokenizer(list(latexes)).input_ids:
        ids = ids[1:] if ids and ids[0] == _XLMR_SPECIALS["<s>"] else ids
        if max_len is not None and len(ids) > max_len:
            ids = ids[: max_len - 1] + [TROCR_EOS_ID]
        out.append(ids)
    return out


def collate_d(batch: Sequence[dict[str, Any]], tokenizer, max_len: int | None = None) -> dict:
    """``CrohmeDataset(transform=to_pixels)`` 的樣本 → batch。

    回傳 ``img`` ``(B, 3, S, S)``、``img_mask``（全 False，D 不使用，只為了和共用的
    ``evaluate`` 相容）、``tgt_in``（2 開頭、1 補齊）、``tgt_out``（-100 補齊）、
    ``ids``、``latex``。
    """
    img = torch.stack([b["img"] for b in batch])
    latex = [b["latex"] for b in batch]
    targets = encode_targets(tokenizer, latex, max_len)
    length = max(len(t) for t in targets)
    tgt_in = torch.full((len(batch), length), TROCR_PAD_ID, dtype=torch.long)
    tgt_out = torch.full((len(batch), length), LABEL_PAD_ID, dtype=torch.long)
    for i, t in enumerate(targets):
        tgt_in[i, 0] = DECODER_START_ID
        tgt_in[i, 1 : len(t)] = torch.tensor(t[:-1], dtype=torch.long)
        tgt_out[i, : len(t)] = torch.tensor(t, dtype=torch.long)
    return {
        "img": img,
        "img_mask": torch.zeros(img.shape[0], img.shape[-2], img.shape[-1], dtype=torch.bool),
        "tgt_in": tgt_in,
        "tgt_out": tgt_out,
        "ids": [b["id"] for b in batch],
        "latex": latex,
    }


class TrOCRRecognizer(Recognizer):
    """包住 ``VisionEncoderDecoderModel`` 與 tokenizer 的 ``Recognizer``。"""

    def __init__(self, model, tokenizer, image_mode: str = "pad") -> None:
        super().__init__()
        if image_mode not in IMAGE_MODES:
            raise ValueError(f"image_mode 必須是 {IMAGE_MODES} 之一，收到 {image_mode!r}")
        self.model = model
        self.tokenizer = tokenizer
        self.image_mode = image_mode
        for cfg in (model.config, model.generation_config):
            cfg.decoder_start_token_id = DECODER_START_ID
            cfg.pad_token_id = TROCR_PAD_ID
            cfg.eos_token_id = TROCR_EOS_ID
        model.generation_config.max_length = None  # 由 generate 的 max_len 控制

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "TrOCRRecognizer":
        """``config`` 是 YAML 的 ``model`` 區段：``pretrained``、``image_mode``。"""
        from transformers import VisionEncoderDecoderModel

        pretrained = config.get("pretrained", PRETRAINED)
        model = VisionEncoderDecoderModel.from_pretrained(pretrained)
        return cls(model, load_tokenizer(pretrained), config.get("image_mode", "pad"))

    @property
    def image_size(self) -> int:
        return int(self.model.config.encoder.image_size)

    def transform(self, img: Image.Image) -> Tensor:
        """單張推論用（例如 Demo）；DataLoader 請用 ``partial(to_pixels, ...)``。"""
        return to_pixels(img, self.image_mode, self.image_size)

    def forward(self, img: Tensor, img_mask: Tensor, tgt_in: Tensor) -> Tensor:
        """Teacher forcing，回傳 ``(B, T, V)`` 的 logits（V 為 TrOCR 的 vocab 大小）。"""
        return self.model(pixel_values=img, decoder_input_ids=tgt_in).logits

    @torch.no_grad()
    def generate(
        self, img: Tensor, img_mask: Tensor, beam_size: int = 5, max_len: int = 200
    ) -> list[str]:
        return self.decode(self.generate_ids(img, beam_size, max_len))

    @torch.no_grad()
    def generate_ids(self, img: Tensor, beam_size: int = 5, max_len: int = 200) -> Tensor:
        """``generate`` 解碼前的 TrOCR id（以 ``DECODER_START_ID`` 開頭）。"""
        return self._search(img, beam_size, max_len)

    @torch.no_grad()
    def generate_beams(
        self, img: Tensor, beam_size: int = 5, max_len: int = 200
    ) -> tuple[Tensor, list[float]]:
        """``beam_size`` ≥ 2 時的全部候選，由好到壞：（id，log-prob 總和 ÷ 長度）。第 1 條就是
        ``generate_ids`` 的結果。``img`` 只能有一張圖。"""
        out = self._search(
            img,
            beam_size,
            max_len,
            num_return_sequences=beam_size,
            return_dict_in_generate=True,
            output_scores=True,
        )
        return out.sequences, out.sequences_scores.tolist()

    def _search(self, img: Tensor, beam_size: int, max_len: int, **kwargs):
        return self.model.generate(
            pixel_values=img,
            num_beams=beam_size,
            max_new_tokens=max_len,
            do_sample=False,
            decoder_start_token_id=DECODER_START_ID,
            eos_token_id=TROCR_EOS_ID,
            pad_token_id=TROCR_PAD_ID,
            **kwargs,
        )

    def decode(self, ids: Tensor) -> list[str]:
        texts = self.tokenizer.batch_decode(ids, skip_special_tokens=True)
        return [" ".join(tokenize(normalize(t))) for t in texts]
