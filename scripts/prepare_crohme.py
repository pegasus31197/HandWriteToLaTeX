"""把原始 CROHME 2014 InkML 轉成 ``data/processed/``（CLAUDE.md「資料」）。

用法（在 repo 根目錄執行；每個參數可給多個資料夾，會遞迴尋找 *.inkml）：

    python -m scripts.prepare_crohme --train <train 資料夾> --test <test 資料夾>

原始 InkML 用 ``python -m scripts.fetch_crohme`` 下載（預設放在 ``data/raw/crohme2014``）。

輸出（``--out``，預設 ``data/processed``）：

- ``{split}/{id}.png``：灰階 PNG，黑底白字，規則見 ``src/data/render.py``。
- ``{split}.tsv``：``id\\tlatex``，無 header，``latex`` 是 normalize 過的字串，依 id 排序。
- ``{split}_ink.jsonl.gz``：每行 ``{"id": ..., "ink": [[x, y, x, y, ...], ...]}``，
  座標已縮放到影像座標並刪掉過密的點；train 的線上資料增強從這裡重新渲染。
  PNG 就是用這份筆跡渲染的，兩者一致。

處理規則：

- id 為檔名（不含副檔名），重複時直接報錯。
- 標註：去掉外層 ``$`` → 套用修正表 ``scripts/crohme2014/fixes.tsv`` →
  ``normalize(strict=True)`` 檢查 → 移除冗餘括號（``src/data/labels.py``）。
- train 的 8,834 筆依 id 排序後以 ``random.Random(42)`` 打亂，前 5%（四捨五入）為 val。
- train / val：XML 或座標壞掉、缺標註、沒有筆跡、標註不合法、token 數 > 199 的樣本剔除。
- test：一律不剔除能讀到標註的樣本（不合法的標註改用 lenient normalize，沒有筆跡就存空白影像）；
  讀不到標註的樣本無法評估，會列出警告。

本腳本只依賴 Pillow，不可 import torch。
"""

import argparse
import random
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from src.data.inkml import (
    Ink,
    InkmlSample,
    find_inkml,
    read_inkml,
    read_truth,
    save_ink_file,
    strip_math_delimiters,
)
from src.data.labels import Fix, apply_fix, load_fixes, strip_redundant_braces
from src.data.normalize import normalize, tokenize
from src.data.render import fit_ink, render, simplify_ink

SEED = 42
VAL_RATIO = 0.05
MAX_TOKENS = 199  # 加上 <eos> 不超過 max_len = 200
INK_MIN_DIST = 0.5  # 影像座標下，與前一點距離小於 0.5 px 的點刪掉
EXPECTED_COUNTS = {"train": 8836, "test": 986}  # 官方筆數；train 為切出 val 之前
# Zenodo 的 CROHME 2023 套件缺 2 筆 train（scripts/crohme2014/train_ids.txt 有 8,834 筆）
FIXES_PATH = Path(__file__).parent / "crohme2014" / "fixes.tsv"

SPLITS = ("train", "val", "test")


@dataclass
class Sample:
    id: str
    latex: str
    ink: Ink


def prepare_ink(ink: Ink) -> Ink:
    """縮放到影像座標、刪掉過密的點、座標取到小數第 2 位。"""
    fitted, _, _ = fit_ink(ink)
    simplified = simplify_ink(fitted, INK_MIN_DIST)
    return [[(round(x, 2), round(y, 2)) for x, y in stroke] for stroke in simplified]


def load_samples(
    files: Sequence[Path], *, is_test: bool, fixes: dict[str, Fix] | None = None
) -> tuple[list[Sample], dict[str, list[str]]]:
    """讀取並檢查樣本，回傳 (保留的樣本, 問題 → 樣本 id 列表)。

    ``problems`` 也記錄修正表的套用情形（「套用修正表」不是問題，只是報告）。
    """
    fixes = fixes or {}
    samples: list[Sample] = []
    problems: dict[str, list[str]] = defaultdict(list)
    for path in files:
        try:
            raw = read_inkml(path)
        except (ET.ParseError, ValueError) as e:
            problems["XML 或座標格式錯誤"].append(f"{path}: {e}")
            if not is_test or isinstance(e, ET.ParseError):
                continue
            # 座標解析失敗，但 XML 可讀。沿用空白測試影像與標註修正流程。
            raw = InkmlSample(id=path.stem, ink=[], truth=read_truth(path))
        if raw.truth is None or not raw.truth.strip():
            problems["缺少 truth 標註"].append(raw.id)
            continue
        if not raw.ink:
            problems["沒有筆跡" + ("（保留，存空白影像）" if is_test else "")].append(raw.id)
            if not is_test:
                continue
        latex, _ = strip_math_delimiters(raw.truth)
        latex, fixed = apply_fix(raw.id, latex, fixes)
        if fixed:
            problems["套用修正表"].append(raw.id)
        elif fixed is False:
            problems["修正表的原始標註不符（未套用）"].append(f"{raw.id} | {latex}")
        try:
            normalized = strip_redundant_braces(normalize(latex, strict=True))
        except ValueError as e:
            if not is_test:
                problems["標註不合法（剔除）"].append(f"{raw.id}: {e} | {latex}")
                continue
            problems["標註不合法（保留，lenient normalize）"].append(f"{raw.id}: {e} | {latex}")
            normalized = normalize(latex)
        samples.append(Sample(raw.id, normalized, prepare_ink(raw.ink)))
    return samples, problems


def check_unique(samples: Sequence[Sample]) -> list[str]:
    seen: set[str] = set()
    dup: set[str] = set()
    for s in samples:
        if s.id in seen:
            dup.add(s.id)
        seen.add(s.id)
    return sorted(dup)


def split_train_val(samples: Sequence[Sample]) -> tuple[list[Sample], list[Sample]]:
    """依 id 排序後用 ``random.Random(SEED)`` 打亂，前 ``round(N * VAL_RATIO)`` 筆為 val。"""
    ordered = sorted(samples, key=lambda s: s.id)
    random.Random(SEED).shuffle(ordered)
    n_val = round(len(ordered) * VAL_RATIO)
    return ordered[n_val:], ordered[:n_val]


def drop_long(samples: Sequence[Sample]) -> tuple[list[Sample], list[str]]:
    kept: list[Sample] = []
    dropped: list[str] = []
    for s in samples:
        if len(tokenize(s.latex)) > MAX_TOKENS:
            dropped.append(s.id)
        else:
            kept.append(s)
    return kept, dropped


def write_split(out: Path, split: str, samples: Sequence[Sample]) -> None:
    img_dir = out / split
    img_dir.mkdir(parents=True, exist_ok=True)
    ordered = sorted(samples, key=lambda s: s.id)
    with open(out / f"{split}.tsv", "w", encoding="utf-8", newline="\n") as tsv:
        for s in ordered:
            tsv.write(f"{s.id}\t{s.latex}\n")
    save_ink_file(out / f"{split}_ink.jsonl.gz", {s.id: s.ink for s in ordered})
    for s in ordered:
        render(s.ink).save(img_dir / f"{s.id}.png")


def _report_problems(name: str, problems: dict[str, list[str]], examples: int) -> None:
    for reason, items in problems.items():
        label = "資訊" if reason == "套用修正表" else "警告"
        print(f"{label}：{name} {reason}：{len(items)} 筆", file=sys.stderr)
        for item in items[:examples]:
            print(f"    {item}", file=sys.stderr)


def _collect(dirs: Sequence[str]) -> list[Path]:
    return [p for d in dirs for p in find_inkml(d)]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CROHME 2014 InkML → data/processed")
    parser.add_argument("--train", nargs="+", required=True, help="train 的 InkML 資料夾")
    parser.add_argument("--test", nargs="+", required=True, help="test 的 InkML 資料夾")
    parser.add_argument("--out", default="data/processed", help="輸出資料夾")
    parser.add_argument("--force", action="store_true", help="輸出已存在時覆寫")
    parser.add_argument("--fixes", default=str(FIXES_PATH), help="標註修正表；給空字串表示不套用")
    parser.add_argument("--examples", type=int, default=10, help="每類問題列出幾筆")
    args = parser.parse_args(argv)

    out = Path(args.out)
    existing = [out / f"{s}.tsv" for s in SPLITS if (out / f"{s}.tsv").exists()]
    if existing and not args.force:
        print(f"{existing[0]} 已存在；確定要重新產生請加 --force。", file=sys.stderr)
        return 1

    train_files, test_files = _collect(args.train), _collect(args.test)
    if not train_files or not test_files:
        print("找不到 InkML：請確認 --train 與 --test 的路徑。", file=sys.stderr)
        return 1

    fixes = load_fixes(args.fixes) if args.fixes else {}
    train_all, train_problems = load_samples(train_files, is_test=False, fixes=fixes)
    test, test_problems = load_samples(test_files, is_test=True, fixes=fixes)
    for name, samples in (("train", train_all), ("test", test)):
        dup = check_unique(samples)
        if dup:
            print(f"{name} 有重複的 id：{dup[: args.examples]}", file=sys.stderr)
            return 1
    overlap = sorted({s.id for s in train_all} & {s.id for s in test})
    if overlap:
        print(f"train 與 test 有相同的 id：{overlap[: args.examples]}", file=sys.stderr)
        return 1

    train, val = split_train_val(train_all)
    train, long_train = drop_long(train)
    val, long_val = drop_long(val)
    if long_train or long_val:
        train_problems[f"token 數 > {MAX_TOKENS}（剔除）"] = long_train + long_val

    _report_problems("train", train_problems, args.examples)
    _report_problems("test", test_problems, args.examples)
    applied = set(train_problems.get("套用修正表", [])) | set(test_problems.get("套用修正表", []))
    if fixes:
        print(f"修正表：{len(fixes)} 筆，套用 {len(applied)} 筆", file=sys.stderr)
    for name, n_files in (("train", len(train_files)), ("test", len(test_files))):
        if n_files != EXPECTED_COUNTS[name]:
            print(
                f"警告：{name} 找到 {n_files} 個 InkML，CROHME 2014 應為 {EXPECTED_COUNTS[name]}",
                file=sys.stderr,
            )

    for split, samples in (("train", train), ("val", val), ("test", test)):
        write_split(out, split, samples)
        print(f"{split}: {len(samples)} 筆 → {out / split}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
