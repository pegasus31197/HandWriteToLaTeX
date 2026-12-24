"""fetch_crohme：用本機的 zip 模擬 range request，不連網。"""

import io
import zipfile
from pathlib import Path

import pytest

from scripts.fetch_crohme import IDS_DIR, MEMBER_DIR, RangeReader, fetch_crohme, read_ids


def make_zip(names):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("TC11_CROHME23/README.txt", "x" * 5000)
        for name in names:
            zf.writestr(MEMBER_DIR + f"{name}.inkml", f"<ink>{name}</ink>" * 50)
        zf.writestr("TC11_CROHME23/INKML/val/other.inkml", "y" * 5000)
    return buf.getvalue()


class LocalFetch:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.calls: list[tuple[int, int]] = []

    def __call__(self, start: int, end: int) -> bytes:
        self.calls.append((start, end))
        return self.data[start:end]


def test_extracts_requested_files(tmp_path):
    data = make_zip(["a1", "a2", "b1", "extra"])
    fetch = LocalFetch(data)
    ids = {"train": ["a1", "a2"], "test": ["b1"]}
    assert fetch_crohme(fetch, len(data), ids, tmp_path) == 0
    assert sorted(p.name for p in (tmp_path / "train").iterdir()) == ["a1.inkml", "a2.inkml"]
    assert (tmp_path / "test" / "b1.inkml").read_text() == "<ink>b1</ink>" * 50
    assert not (tmp_path / "train" / "extra.inkml").exists()


def test_missing_id_fails(tmp_path, capsys):
    data = make_zip(["a1"])
    ids = {"train": ["a1", "nope"], "test": []}
    assert fetch_crohme(LocalFetch(data), len(data), ids, tmp_path) == 1
    assert "nope" in capsys.readouterr().err


def test_range_reader_uses_prefetched_bytes():
    data = bytes(range(256)) * 10
    fetch = LocalFetch(data)
    reader = RangeReader(fetch, len(data))
    reader.prefetch(100, 600)
    n_calls = len(fetch.calls)
    reader.seek(200)
    assert reader.read(50) == data[200:250]
    assert len(fetch.calls) == n_calls  # 從快取讀
    reader.seek(-10, io.SEEK_END)
    assert reader.read(100) == data[-10:]
    assert reader.read(1) == b""


def test_committed_id_lists():
    ids = {split: read_ids(IDS_DIR / f"{split}_ids.txt") for split in ("train", "test")}
    assert len(ids["train"]) == 8834 and len(ids["test"]) == 986
    for split_ids in ids.values():
        assert split_ids == sorted(set(split_ids))
    assert not set(ids["train"]) & set(ids["test"])


def test_read_ids_rejects_paths(tmp_path):
    path = Path(tmp_path / "ids.txt")
    path.write_text("ok_1\n../evil\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_ids(path)
