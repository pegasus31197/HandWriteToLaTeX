"""token ↔ id 轉換。vocab.txt 的格式：每行一個 token，行號（0 起算）即 id。

特殊 token 固定在 0–3：``<pad>=0``、``<sos>=1``、``<eos>=2``、``<unk>=3``。
本模組是純 Python，不可 import torch。
"""

from collections.abc import Iterable, Sequence
from pathlib import Path

__all__ = [
    "EOS",
    "EOS_ID",
    "PAD",
    "PAD_ID",
    "SOS",
    "SOS_ID",
    "SPECIAL_TOKENS",
    "UNK",
    "UNK_ID",
    "Vocab",
]

PAD, SOS, EOS, UNK = "<pad>", "<sos>", "<eos>", "<unk>"
SPECIAL_TOKENS = (PAD, SOS, EOS, UNK)
PAD_ID, SOS_ID, EOS_ID, UNK_ID = range(4)


class Vocab:
    """固定順序的 token 表。``encode`` 把 vocab 以外的 token 轉成 ``<unk>``。"""

    def __init__(self, tokens: Sequence[str]) -> None:
        tokens = list(tokens)
        if tuple(tokens[:4]) != SPECIAL_TOKENS:
            raise ValueError(f"前 4 個 token 必須是 {SPECIAL_TOKENS}，實際是 {tuple(tokens[:4])}")
        seen: set[str] = set()
        for i, tok in enumerate(tokens):
            if not tok or "\n" in tok or "\r" in tok:
                raise ValueError(f"第 {i} 個 token 不合法：{tok!r}")
            if tok in seen:
                raise ValueError(f"token 重複：{tok!r}")
            seen.add(tok)
        self._itos = tokens
        self._stoi = {tok: i for i, tok in enumerate(tokens)}

    @classmethod
    def from_file(cls, path: str | Path) -> "Vocab":
        lines = Path(path).read_text(encoding="utf-8").split("\n")
        if lines and lines[-1] == "":
            lines.pop()  # 檔尾換行
        return cls([line.removesuffix("\r") for line in lines])

    def save(self, path: str | Path) -> None:
        Path(path).write_text("\n".join(self._itos) + "\n", encoding="utf-8", newline="\n")

    @property
    def tokens(self) -> list[str]:
        return list(self._itos)

    def __len__(self) -> int:
        return len(self._itos)

    def __contains__(self, token: object) -> bool:
        return token in self._stoi

    def encode(self, tokens: Iterable[str]) -> list[int]:
        """token → id，vocab 以外的轉成 ``UNK_ID``。不自動加 ``<sos>``/``<eos>``。"""
        return [self._stoi.get(tok, UNK_ID) for tok in tokens]

    def decode(self, ids: Iterable[int], *, strip_special: bool = True) -> list[str]:
        """id → token。

        ``strip_special=True`` 時遇到 ``<eos>`` 即停止，並略過 ``<pad>``、``<sos>``；
        ``<unk>`` 保留。
        """
        out: list[str] = []
        for i in ids:
            i = int(i)
            if not 0 <= i < len(self._itos):
                raise ValueError(f"id 超出範圍：{i}（vocab 大小 {len(self._itos)}）")
            if strip_special:
                if i == EOS_ID:
                    break
                if i in (PAD_ID, SOS_ID):
                    continue
            out.append(self._itos[i])
        return out
