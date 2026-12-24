"""下載 MathWriting 官方資料集（CC BY-NC-SA 4.0；CLAUDE.md「資料」的輔助資料）。

    python -m scripts.fetch_mathwriting   # → data/raw/mathwriting/mathwriting-2024.tgz（2.9 GB）

來源：https://github.com/google-research/google-research/tree/master/mathwriting
下載中斷時重跑同一行，會從中斷處續傳（HTTP range request）；完成後檢查檔案大小。
不需要解壓：``scripts.prepare_mathwriting`` 直接以串流方式讀 tgz。

本腳本只用標準函式庫，不可 import torch。
"""

import argparse
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from pathlib import Path

URL = "https://storage.googleapis.com/mathwriting_data/mathwriting-2024.tgz"
EXPECTED_SIZE = 3_096_141_721  # 2026-12 下載的檔案大小
DEFAULT_OUT = Path("data/raw/mathwriting/mathwriting-2024.tgz")
_CHUNK = 1 << 20


def remote_size(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as resp:
        return int(resp.headers["Content-Length"])


def download(url: str, out: Path, size: int, retries: int = 8) -> None:
    """下載到 ``out.part``，中斷就從已下載的位置續傳；完成後改名成 ``out``。"""
    part = out.with_suffix(out.suffix + ".part")
    for attempt in range(retries + 1):
        have = part.stat().st_size if part.exists() else 0
        if have >= size:
            break
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"})
        try:
            with urllib.request.urlopen(req, timeout=120) as resp, open(part, "ab") as f:
                if have and resp.status != 206:
                    raise OSError(f"伺服器不支援續傳（HTTP {resp.status}）")
                t0, got, n = time.perf_counter(), 0, 0
                while chunk := resp.read(_CHUNK):
                    f.write(chunk)
                    got += len(chunk)
                    n += 1
                    if n % 64 == 0:
                        rate = got / max(time.perf_counter() - t0, 1e-6) / 1e6
                        done = (have + got) / 1e9
                        print(f"\r  {done:.2f} / {size / 1e9:.2f} GB（{rate:.1f} MB/s）", end="")
            print()
        except (urllib.error.URLError, OSError) as e:
            if attempt == retries:
                raise
            wait = min(60, 2 ** (attempt + 1))
            print(f"\n  連線中斷（{e}），{wait} 秒後續傳", file=sys.stderr)
            time.sleep(wait)
    if part.stat().st_size != size:
        raise OSError(f"大小不符：{part.stat().st_size}，應為 {size}")
    part.replace(out)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="下載 MathWriting（2.9 GB）")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    size = remote_size(URL)
    if size != EXPECTED_SIZE:
        print(f"注意：遠端檔案大小 {size:,} 與預期 {EXPECTED_SIZE:,} 不同", file=sys.stderr)
    if args.out.exists() and args.out.stat().st_size == size:
        print(f"{args.out} 已下載完成")
        return 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    print(f"下載 {URL}\n  → {args.out}（{size / 1e9:.2f} GB）")
    download(URL, args.out, size)
    print("完成。下一步：python -m scripts.prepare_mathwriting")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
