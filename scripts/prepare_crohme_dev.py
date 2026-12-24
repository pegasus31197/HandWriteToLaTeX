"""把開發集（CROHME 2016 test + 2019 test）的 InkML 轉成 ``data/crohme_dev/``（CLAUDE.md「資料」）。

原始 InkML 用 ``python -m scripts.fetch_crohme_dev`` 下載。用法（在 repo 根目錄執行）：

    python -m scripts.prepare_crohme_dev

輸出格式與 ``data/processed`` 相同，split 名稱用 ``val``（``val.tsv``、``val/``、
``val_ink.jsonl.gz``），所以可以直接：

- 評分：``python -m src.train.score_checkpoint --checkpoint <pt> --data data/crohme_dev``
  ``--split val``
- 訓練時每個 epoch 用它挑 best：設定檔 ``data.val_root: data/crohme_dev``（要不要這樣做待組內決定）

處理規則與 CROHME 2014 test 相同（``scripts/prepare_crohme.py`` 的 ``load_samples``，
``is_test=True``）：去掉外層 ``$`` → ``normalize`` → 移除冗餘括號；不套用修正表、不剔除樣本
（不合法的標註用 lenient normalize，沒有筆跡就存空白影像）。

另外檢查：id 不重複、與 CROHME 2014（``--crohme``）的 id 不重疊；列出 vocab 以外的 token、
標註出現在 CROHME 2014 train 的比例。

本腳本只依賴 Pillow，不可 import torch。
"""

import argparse
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from scripts.fetch_crohme_dev import SOURCES
from scripts.prepare_crohme import _report_problems, check_unique, load_samples, write_split
from src.data.inkml import find_inkml
from src.data.normalize import tokenize

SPLIT = "val"


def _read_tsv(path: Path) -> list[tuple[str, str]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        sample_id, latex = line.split("\t", 1)
        rows.append((sample_id, latex))
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="開發集 InkML → data/crohme_dev")
    parser.add_argument("--raw", default="data/raw/crohme_dev", help="fetch_crohme_dev 的輸出")
    parser.add_argument("--out", default="data/crohme_dev", help="輸出資料夾")
    parser.add_argument("--crohme", default="data/processed", help="CROHME 2014（檢查重疊用）")
    parser.add_argument("--vocab", default="vocab.txt")
    parser.add_argument("--force", action="store_true", help="輸出已存在時覆寫")
    parser.add_argument("--examples", type=int, default=10, help="每類問題列出幾筆")
    args = parser.parse_args(argv)

    out = Path(args.out)
    if (out / f"{SPLIT}.tsv").exists() and not args.force:
        print(f"{out / f'{SPLIT}.tsv'} 已存在；確定要重新產生請加 --force。", file=sys.stderr)
        return 1

    raw = Path(args.raw)
    files_by_source = {name: find_inkml(raw / name) for name in SOURCES if (raw / name).is_dir()}
    if not any(files_by_source.values()):
        print(
            f"{raw} 底下找不到 InkML：請先執行 python -m scripts.fetch_crohme_dev", file=sys.stderr
        )
        return 1

    samples = []
    for name, files in files_by_source.items():
        expected = SOURCES[name][1]
        if len(files) != expected:
            print(f"警告：{name} 找到 {len(files)} 個 InkML，應為 {expected}", file=sys.stderr)
        kept, problems = load_samples(files, is_test=True)
        _report_problems(name, problems, args.examples)
        print(f"{name}: {len(kept)} 筆", file=sys.stderr)
        samples += kept
    missing = sorted(set(SOURCES) - set(files_by_source))
    if missing:
        print(f"警告：沒有 {', '.join(missing)}（{raw} 底下找不到）", file=sys.stderr)

    if not samples:
        print("沒有可用的樣本。", file=sys.stderr)
        return 1
    dup = check_unique(samples)
    if dup:
        print(f"開發集有重複的 id：{dup[: args.examples]}", file=sys.stderr)
        return 1

    crohme = Path(args.crohme)
    crohme_rows = {
        split: _read_tsv(crohme / f"{split}.tsv")
        for split in ("train", "val", "test")
        if (crohme / f"{split}.tsv").exists()
    }
    crohme_ids = {i for rows in crohme_rows.values() for i, _ in rows}
    overlap = sorted({s.id for s in samples} & crohme_ids)
    if overlap:
        print(f"開發集與 CROHME 2014 有相同的 id：{overlap[: args.examples]}", file=sys.stderr)
        return 1

    vocab = {line for line in Path(args.vocab).read_text(encoding="utf-8").splitlines() if line}
    oov: Counter[str] = Counter()
    n_oov = 0
    for s in samples:
        bad = [t for t in tokenize(s.latex) if t not in vocab]
        n_oov += bool(bad)
        oov.update(bad)
    print(
        f"含 vocab 以外 token 的樣本：{n_oov} 筆 {oov.most_common(args.examples)}", file=sys.stderr
    )
    if "train" in crohme_rows:
        seen = {latex for _, latex in crohme_rows["train"]}
        n_seen = sum(s.latex in seen for s in samples)
        print(
            f"標註出現在 CROHME 2014 train 的樣本：{n_seen} 筆（{n_seen / len(samples):.1%}）",
            file=sys.stderr,
        )

    write_split(out, SPLIT, samples)
    print(f"{SPLIT}: {len(samples)} 筆 → {out / SPLIT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
