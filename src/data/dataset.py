"""CROHME Dataset 與 collate（A–C 共用；模型 D 可傳自己的 transform）。

讀 ``scripts/prepare_crohme.py`` 的輸出（預設 ``data/processed``）：

- ``augment=False``：讀 ``{split}/{id}.png``。
- ``augment=True``（只用於 train）：從 ``{split}_ink.jsonl.gz`` 讀筆跡，每次取樣都重新做
  ink 層的資料增強再渲染，所以每個 epoch 看到的影像都不同。

``collate`` 產生 ``Recognizer`` 需要的張量（慣例見 ``src/models/base.py``）。
"""

import gzip
import json
import zlib
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

from src.data.inkml import parse_ink_line
from src.data.normalize import tokenize
from src.data.render import random_augment, render
from src.data.vocab import EOS_ID, PAD_ID, SOS_ID, Vocab

__all__ = ["CrohmeDataset", "collate", "image_to_tensor", "read_tsv"]


def read_tsv(path: str | Path) -> list[tuple[str, str]]:
    """讀 ``id\\tlatex``（無 header），空行略過。"""
    rows = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.rstrip("\n").removesuffix("\r")
            if not line.strip():
                continue
            if "\t" not in line:
                raise ValueError(f"{path}:{lineno} 缺少 tab 分隔")
            sample_id, latex = line.split("\t", 1)
            rows.append((sample_id, latex))
    return rows


def image_to_tensor(img: Image.Image) -> Tensor:
    """Pillow 灰階影像 → ``(1, H, W)`` float32，值域 [0, 1]。"""
    img = img.convert("L")
    data = torch.frombuffer(bytearray(img.tobytes()), dtype=torch.uint8)
    return data.view(1, img.height, img.width).float().div_(255.0)


def _line_id(line: str) -> str:
    """筆跡檔一行的 id；本專案寫出的行以 ``{"id":"...`` 開頭，不用解析整行 JSON。"""
    prefix = '{"id":"'
    if line.startswith(prefix):
        end = line.find('"', len(prefix))
        if end > 0 and "\\" not in line[len(prefix) : end]:
            return line[len(prefix) : end]
    return json.loads(line)["id"]


class CrohmeDataset(Dataset):
    """一個 split 的樣本。

    Args:
        root: ``prepare_crohme`` 的輸出資料夾。
        split: ``"train"``、``"val"`` 或 ``"test"``。
        vocab: 用來把標註轉成 id；給 None 時不產生 ``tokens``（例如只做評估）。
        augment: True 時從筆跡即時做資料增強再渲染；只應用於 train。
        transform: 套用在 Pillow 影像上、取代預設 ``image_to_tensor`` 的函式
            （例如模型 D 的 TrOCR processor）。給了 transform 時，``collate`` 不一定適用。

    每個樣本是 dict：``id``、``latex``（normalize 過的標註）、``img``、
    ``tokens``（``(L,)`` int64，不含 ``<sos>``、``<eos>``；vocab 為 None 時沒有這個鍵）。
    """

    def __init__(
        self,
        root: str | Path = "data/processed",
        split: str = "train",
        vocab: Vocab | None = None,
        *,
        augment: bool = False,
        transform: Callable[[Image.Image], Any] | None = None,
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.vocab = vocab
        self.augment = augment
        self.transform = transform
        self.rows = read_tsv(self.root / f"{split}.tsv")
        # 每行筆跡以 zlib 壓縮存放：mwpt2 的筆跡展開後約 1.7 GB，Windows 的每個 DataLoader
        # worker 都會複製一份；壓縮後約為 1/3，取樣時解壓每筆只要幾十 µs。
        self._ink_lines: dict[str, bytes] = {}
        if augment:
            # 只存每行的原始字串，取樣時才解析，避免把整份筆跡展開成 Python 物件。
            with gzip.open(self.root / f"{split}_ink.jsonl.gz", "rt", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        self._ink_lines[_line_id(line)] = zlib.compress(line.encode("utf-8"), 1)
            missing = [i for i, _ in self.rows if i not in self._ink_lines]
            if missing:
                raise ValueError(f"{split}_ink.jsonl.gz 缺少 {len(missing)} 筆，例如 {missing[0]}")

    def __len__(self) -> int:
        return len(self.rows)

    def load_image(self, index: int) -> Image.Image:
        sample_id, _ = self.rows[index]
        if self.augment:
            _, ink = parse_ink_line(zlib.decompress(self._ink_lines[sample_id]).decode("utf-8"))
            return render(ink, random_augment())
        with Image.open(self.root / self.split / f"{sample_id}.png") as img:
            return img.convert("L")

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample_id, latex = self.rows[index]
        img = self.load_image(index)
        item: dict[str, Any] = {
            "id": sample_id,
            "latex": latex,
            "img": self.transform(img) if self.transform else image_to_tensor(img),
        }
        if self.vocab is not None:
            item["tokens"] = torch.tensor(self.vocab.encode(tokenize(latex)), dtype=torch.long)
        return item


def _round_up(n: int, multiple: int) -> int:
    return -(-n // multiple) * multiple


def collate(batch: Sequence[dict[str, Any]], pad_multiple: int = 16) -> dict[str, Any]:
    """把樣本補齊成 batch。

    回傳 dict：

    - ``img``：``(B, 1, H, W)`` float32，以 0 補到 batch 內最大的 H、W，
      再補到 ``pad_multiple`` 的倍數（預設 16，對齊 encoder 的 1/16 解析度）。
    - ``img_mask``：``(B, H, W)`` bool，**True = padding**。
    - ``tgt_in``：``(B, T)`` int64，``<sos>`` + tokens，以 ``<pad>`` 補齊。
    - ``tgt_out``：``(B, T)`` int64，tokens + ``<eos>``，以 ``<pad>`` 補齊
      （loss 用 ``ignore_index=0``）。
    - ``ids``、``latex``：list[str]。

    樣本沒有 ``tokens`` 時不產生 ``tgt_in``、``tgt_out``。
    """
    imgs = [b["img"] for b in batch]
    height = _round_up(max(im.shape[-2] for im in imgs), pad_multiple)
    width = _round_up(max(im.shape[-1] for im in imgs), pad_multiple)
    img = torch.zeros(len(batch), 1, height, width)
    img_mask = torch.ones(len(batch), height, width, dtype=torch.bool)
    for i, im in enumerate(imgs):
        h, w = im.shape[-2:]
        img[i, :, :h, :w] = im
        img_mask[i, :h, :w] = False
    out: dict[str, Any] = {
        "img": img,
        "img_mask": img_mask,
        "ids": [b["id"] for b in batch],
        "latex": [b["latex"] for b in batch],
    }
    if all("tokens" in b for b in batch):
        length = max(len(b["tokens"]) for b in batch) + 1
        tgt_in = torch.full((len(batch), length), PAD_ID, dtype=torch.long)
        tgt_out = torch.full((len(batch), length), PAD_ID, dtype=torch.long)
        for i, b in enumerate(batch):
            n = len(b["tokens"])
            tgt_in[i, 0] = SOS_ID
            tgt_in[i, 1 : n + 1] = b["tokens"]
            tgt_out[i, :n] = b["tokens"]
            tgt_out[i, n] = EOS_ID
        out["tgt_in"] = tgt_in
        out["tgt_out"] = tgt_out
    return out
