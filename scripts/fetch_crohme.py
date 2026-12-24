"""下載 CROHME 2014 的原始 InkML（CLAUDE.md「資料」）。

TC-11 的 CROHME 2014 頁面已無法連線，改從 Zenodo 上官方的 ICDAR 2023 CROHME 套件
（CC BY-NC-SA 3.0）取出：套件的 ``TC11_CROHME23/INKML/train/CROHME2019/`` 同時含有
2014 的 train 與 test。用 HTTP range request 只下載需要的約 30 MB，不用抓整包 1.8 GB。

用法（在 repo 根目錄執行）：

    python -m scripts.fetch_crohme            # → data/raw/crohme2014/{train,test}/*.inkml
    python -m scripts.prepare_crohme --train data/raw/crohme2014/train \\
        --test data/raw/crohme2014/test

要取哪些檔由 ``scripts/crohme2014/{train,test}_ids.txt`` 決定：
test 是套件內 ``listTestInkml.txt`` 的 986 筆；train 是 8,834 筆（官方 8,836，套件缺 2 筆）。
每個檔都經過 zip 的 CRC 檢查。

本腳本只用標準函式庫，不可 import torch。
"""

import argparse
import io
import re
import sys
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable, Sequence
from pathlib import Path

ZIP_URL = "https://zenodo.org/records/8428035/files/CROHME23.zip"
MEMBER_DIR = "TC11_CROHME23/INKML/train/CROHME2019/"
IDS_DIR = Path(__file__).parent / "crohme2014"
SPLITS = ("train", "test")
_ID_RE = re.compile(r"[A-Za-z0-9_-]+\Z")
_SLACK = 1 << 16  # local header 的 extra 欄可能比 central directory 記載的長

Fetch = Callable[[int, int], bytes]  # (start, end) → 檔案的 [start, end) 位元組


class RangeReader(io.RawIOBase):
    """用 ``fetch`` 隨機讀取遠端檔案；``prefetch`` 過的範圍從記憶體讀。"""

    def __init__(self, fetch: Fetch, size: int) -> None:
        self._fetch = fetch
        self.size = size
        self.pos = 0
        self._cache_start = 0
        self._cache = b""

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = base + offset
        return self.pos

    def prefetch(self, start: int, end: int) -> None:
        end = min(end, self.size)
        self._cache_start, self._cache = start, self._fetch(start, end)

    def readinto(self, buffer) -> int:  # type: ignore[override]
        n = min(len(buffer), self.size - self.pos)
        if n <= 0:
            return 0
        offset = self.pos - self._cache_start
        if 0 <= offset and offset + n <= len(self._cache):
            data = self._cache[offset : offset + n]
        else:
            data = self._fetch(self.pos, self.pos + n)
        buffer[: len(data)] = data
        self.pos += len(data)
        return len(data)


def http_fetcher(url: str, retries: int = 4) -> tuple[Fetch, int]:
    """回傳 (fetch, 檔案大小)。大範圍下載時在 stderr 顯示進度。"""

    def get(start: int, end: int) -> tuple[bytes, str | None]:
        req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end - 1}"})
        for attempt in range(retries + 1):
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    if resp.status != 206:
                        raise OSError(f"伺服器不支援 range request（HTTP {resp.status}）")
                    chunks, got = [], 0
                    while chunk := resp.read(1 << 20):
                        chunks.append(chunk)
                        got += len(chunk)
                        if end - start > 1 << 22:
                            print(
                                f"\r  下載 {got / 1e6:.1f} / {(end - start) / 1e6:.1f} MB",
                                end="",
                                file=sys.stderr,
                            )
                    if end - start > 1 << 22:
                        print(file=sys.stderr)
                    data = b"".join(chunks)
                    if len(data) != end - start:
                        raise OSError(f"收到 {len(data)} bytes，應為 {end - start}")
                    return data, resp.headers.get("Content-Range")
            except (urllib.error.URLError, OSError) as e:
                if attempt == retries:
                    raise
                wait = 2 ** (attempt + 1)
                print(f"  連線失敗（{e}），{wait} 秒後重試", file=sys.stderr)
                time.sleep(wait)
        raise AssertionError("unreachable")

    _, content_range = get(0, 1)
    if not content_range or "/" not in content_range:
        raise OSError("無法取得檔案大小（缺少 Content-Range）")
    size = int(content_range.rsplit("/", 1)[1])
    return (lambda start, end: get(start, end)[0]), size


def read_ids(path: Path) -> list[str]:
    ids = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    bad = [i for i in ids if not _ID_RE.match(i)]
    if bad:
        raise ValueError(f"{path} 有不合法的 id：{bad[:5]}")
    return ids


def fetch_crohme(fetch: Fetch, size: int, ids: dict[str, list[str]], out: Path) -> int:
    """從 zip 取出 ``ids`` 指定的 InkML 寫到 ``out/{split}/{id}.inkml``；回傳 exit code。"""
    reader = RangeReader(fetch, size)
    with zipfile.ZipFile(io.BufferedReader(reader, buffer_size=1 << 16)) as zf:
        members = {
            info.filename[len(MEMBER_DIR) : -len(".inkml")]: info
            for info in zf.infolist()
            if info.filename.startswith(MEMBER_DIR) and info.filename.endswith(".inkml")
        }
        wanted = [i for split in SPLITS for i in ids[split]]
        missing = [i for i in wanted if i not in members]
        if missing:
            print(f"套件裡找不到 {len(missing)} 筆：{missing[:10]}", file=sys.stderr)
            return 1
        infos = [members[i] for i in wanted]
        start = min(info.header_offset for info in infos)
        end = max(
            info.header_offset + 30 + len(info.filename.encode()) + info.compress_size + _SLACK
            for info in infos
        )
        reader.prefetch(start, end)
        for split in SPLITS:
            split_dir = out / split
            split_dir.mkdir(parents=True, exist_ok=True)
            for sample_id in ids[split]:
                (split_dir / f"{sample_id}.inkml").write_bytes(zf.read(members[sample_id]))
            print(f"{split}: {len(ids[split])} 筆 → {split_dir}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="從 Zenodo 下載 CROHME 2014 的 InkML")
    parser.add_argument("--out", default="data/raw/crohme2014", help="輸出資料夾")
    parser.add_argument("--url", default=ZIP_URL, help="CROHME 2023 套件的網址")
    args = parser.parse_args(argv)

    ids = {split: read_ids(IDS_DIR / f"{split}_ids.txt") for split in SPLITS}
    overlap = set(ids["train"]) & set(ids["test"])
    if overlap:
        print(f"train 與 test 的 id 清單重疊：{sorted(overlap)[:5]}", file=sys.stderr)
        return 1
    fetch, size = http_fetcher(args.url)
    print(f"{args.url}（{size / 1e9:.2f} GB，只下載需要的部分）", file=sys.stderr)
    return fetch_crohme(fetch, size, ids, Path(args.out))


if __name__ == "__main__":
    raise SystemExit(main())
