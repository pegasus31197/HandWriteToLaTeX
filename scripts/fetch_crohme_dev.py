"""下載開發集的原始 InkML：CROHME 2016 test 與 2019 test（CLAUDE.md「資料」）。

開發集只用來比較設定（超參數、訓練方式），不進訓練。CROHME 2014 的 val 有 45% 的標註在 train
出現過，而且只有 442 筆；這兩份是新的書寫者、新的式子（標註出現在 CROHME 2014 train 的只有
1.7% / 0.3%），合計 2,346 筆，比 val 更能代表 test。

來源與 ``scripts.fetch_crohme`` 相同（Zenodo 的 ICDAR 2023 CROHME 套件，CC BY-NC-SA 3.0），
用 HTTP range request 每個資料夾只下載一次（各約 3 MB）。

用法（在 repo 根目錄執行）：

    python -m scripts.fetch_crohme_dev       # → data/raw/crohme_dev/{crohme2016,crohme2019}/
    python -m scripts.prepare_crohme_dev     # → data/crohme_dev/

本腳本只用標準函式庫，不可 import torch。
"""

import argparse
import io
import sys
import zipfile
from collections.abc import Sequence
from pathlib import Path

from scripts.fetch_crohme import _ID_RE, _SLACK, ZIP_URL, Fetch, RangeReader, http_fetcher

# 名稱 → (套件內的資料夾, 檔案數)
SOURCES: dict[str, tuple[str, int]] = {
    "crohme2016": ("TC11_CROHME23/INKML/val/CROHME2016_test/", 1147),
    "crohme2019": ("TC11_CROHME23/INKML/test/CROHME2019_test/", 1199),
}


def fetch_dev(
    fetch: Fetch, size: int, out: Path, sources: dict[str, tuple[str, int]] = SOURCES
) -> int:
    """把每個來源資料夾的 InkML 寫到 ``out/{名稱}/{id}.inkml``；回傳 exit code。"""
    reader = RangeReader(fetch, size)
    with zipfile.ZipFile(io.BufferedReader(reader, buffer_size=1 << 16)) as zf:
        infos = zf.infolist()
        for name, (prefix, expected) in sources.items():
            members = [
                info
                for info in infos
                if info.filename.startswith(prefix)
                and info.filename.endswith(".inkml")
                and "/" not in info.filename[len(prefix) :]
            ]
            if len(members) != expected:
                print(f"{prefix} 有 {len(members)} 個 InkML，應為 {expected}", file=sys.stderr)
                return 1
            ids = [info.filename[len(prefix) : -len(".inkml")] for info in members]
            bad = [i for i in ids if not _ID_RE.match(i)]
            if bad:
                print(f"{prefix} 有不合法的檔名：{bad[:5]}", file=sys.stderr)
                return 1
            start = min(info.header_offset for info in members)
            end = max(
                info.header_offset + 30 + len(info.filename.encode()) + info.compress_size + _SLACK
                for info in members
            )
            reader.prefetch(start, min(end, size))
            target = out / name
            target.mkdir(parents=True, exist_ok=True)
            for sample_id, info in zip(ids, members, strict=True):
                (target / f"{sample_id}.inkml").write_bytes(zf.read(info))  # 讀取時檢查 CRC
            print(f"{name}: {len(members)} 筆 → {target}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="下載開發集（CROHME 2016 / 2019 test）")
    parser.add_argument("--out", default="data/raw/crohme_dev", help="輸出資料夾")
    parser.add_argument("--url", default=ZIP_URL, help="CROHME 2023 套件的網址")
    args = parser.parse_args(argv)
    fetch, size = http_fetcher(args.url)
    print(f"{args.url}（{size / 1e9:.2f} GB，只下載需要的部分）", file=sys.stderr)
    return fetch_dev(fetch, size, Path(args.out))


if __name__ == "__main__":
    raise SystemExit(main())
