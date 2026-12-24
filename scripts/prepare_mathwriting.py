"""把 MathWriting 官方 InkML 轉成與 CROHME 相同格式的預訓練資料（CLAUDE.md「資料」的輔助資料）。

用法（在 repo 根目錄執行）：

    python -m scripts.fetch_mathwriting      # → data/raw/mathwriting/mathwriting-2024.tgz（2.9 GB）
    python -m scripts.prepare_mathwriting    # → data/mathwriting/

直接以串流方式讀 tgz，預設只處理 ``train/``（人寫的 229,864 筆；mwpt2 見下方），不需要先解壓
（整包有 60 多萬個小檔，解壓在 Windows 上很慢）。預設不使用 synthetic，symbols 一律不使用。

輸出（``--out``，預設 ``data/mathwriting``），格式與 ``data/processed`` 相同，
``CrohmeDataset(root="data/mathwriting", split="train")`` 可以直接讀：

- ``train.tsv``：``id\\tlatex``，依 id 排序；``latex`` 是 normalize + 移除冗餘括號後的字串。
- ``train_ink.jsonl.gz``：縮放到影像座標的筆跡（線上資料增強從這裡重新渲染）。
- ``train/{id}.png``：未增強的影像（``--no-png`` 可略過；訓練時開資料增強用不到）。

標註處理（CLAUDE.md「資料」）：用 ``normalizedLabel``，依序

1. ``strip_redundant_braces(normalize(normalizedLabel, strict=True))`` 的 token 必須全部在
   ``vocab.txt`` 內（strict 失敗也剔除）。
2. 剔除與 CROHME 寫法衝突的樣本，符合任一條就剔除：
   - 原始 ``label`` 經 normalize 後含有函數指令（``FUNCTION_NAMES``，例如 ``\\sin``）
     ——normalizedLabel 會把它寫成沒有反斜線的 ``sin``；
   - normalizedLabel 含有前後不接字母的函數名純字母（例如 ``sin x``）；
   - normalizedLabel 含有 ``...`` 或 ``\\cdot\\cdot\\cdot``（省略號被展開）。
3. 與 CROHME 相同：沒有筆跡、token 數 > 199 的樣本剔除。

參考數字：第 1 步通過 112,203 筆，第 2 步剔除 9,854 筆，剩 102,349 筆。

mwpt2（CLAUDE.md「資料」的擴充版，只用於模型 C 的預訓練實驗）加三個選項：

- ``--splits train valid test synthetic``：一併使用其他 split（一次讀完 tgz）；輸出仍是單一
  ``train`` split。
- ``--recover-label``：第 2 步剔除的樣本改用原始 ``label``（``\\sin``、``\\ldots`` 都還在），
  ``strip_redundant_braces(normalize(label, strict=True))`` 通過 vocab 與長度檢查就保留。
- ``--exclude-tsv data/crohme_dev/val.tsv data/processed/test.tsv``：標註與這些 tsv 的任一筆相同的
  樣本剔除（開發集、test 的式子不進預訓練）。

    python -m scripts.prepare_mathwriting --out data/mathwriting2 --no-png \\
        --splits train valid test synthetic --recover-label \\
        --exclude-tsv data/crohme_dev/val.tsv data/processed/test.tsv

本腳本只依賴 Pillow，不可 import torch。
"""

import argparse
import gzip
import json
import re
import sys
import tarfile
import xml.etree.ElementTree as ET
import zlib
from collections import Counter
from collections.abc import Collection, Iterator, Sequence
from dataclasses import dataclass
from itertools import islice
from multiprocessing import Pool
from pathlib import Path

from scripts.prepare_crohme import MAX_TOKENS, prepare_ink
from src.data.inkml import Ink, parse_trace
from src.data.labels import strip_redundant_braces
from src.data.normalize import FUNCTION_NAMES, normalize, tokenize
from src.data.render import render

__all__ = [
    "REFERENCE_COUNTS",
    "SPLITS",
    "MwSample",
    "filter_label",
    "recover_label",
    "parse_mathwriting_inkml",
    "process",
]

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TGZ = Path("data/raw/mathwriting/mathwriting-2024.tgz")
BATCH = 2048
REFERENCE_COUNTS = {"inks": 229_864, "pass_vocab": 112_203, "conflict": 9_854, "kept": 102_349}
SPLITS = ("train", "valid", "test", "synthetic")
CONFLICT_REASONS = ("func_command", "func_bare", "ellipsis")

_FUNCTION_COMMANDS = frozenset("\\" + name for name in FUNCTION_NAMES)
# 前後都不接字母、前面也不是反斜線的函數名（最長的先比對，sinh 不會被當成 sin）
_BARE_FUNCTION = re.compile(
    r"(?<![A-Za-z\\])(?:"
    + "|".join(sorted(FUNCTION_NAMES, key=len, reverse=True))
    + r")(?![A-Za-z])"
)


@dataclass
class MwSample:
    id: str
    label: str | None
    normalized_label: str | None
    ink: Ink


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def parse_mathwriting_inkml(data: bytes, fallback_id: str = "") -> MwSample:
    """解析一個 MathWriting InkML（``<ink>`` 底下的 annotation 與 trace）。

    XML 壞掉時拋 ``ET.ParseError``，座標格式不對時拋 ``ValueError``。
    """
    root = ET.fromstring(data)
    notes: dict[str, str] = {}
    ink: Ink = []
    for child in root:
        tag = _local(child.tag)
        if tag == "annotation":
            notes[child.get("type", "")] = child.text or ""
        elif tag == "trace":
            points = parse_trace(child.text or "")
            if points:
                ink.append(points)
    return MwSample(
        id=notes.get("sampleId") or fallback_id,
        label=notes.get("label"),
        normalized_label=notes.get("normalizedLabel"),
        ink=ink,
    )


def filter_label(
    label: str | None, normalized_label: str | None, vocab: frozenset[str]
) -> tuple[str | None, str]:
    """回傳 (處理後的標註, 原因)。通過時原因為 ``"kept"``，否則標註為 None。

    原因依檢查順序：``no_label``、``strict``、``vocab``（第 1 步）；
    ``func_command``、``func_bare``、``ellipsis``（第 2 步）；``long``。
    """
    if not normalized_label:
        return None, "no_label"
    try:
        latex = strip_redundant_braces(normalize(normalized_label, strict=True))
    except ValueError:
        return None, "strict"
    tokens = tokenize(latex)
    if not tokens or any(t not in vocab for t in tokens):
        return None, "vocab"
    if label is not None and _FUNCTION_COMMANDS.intersection(tokenize(normalize(label))):
        return None, "func_command"
    if _BARE_FUNCTION.search(normalized_label):
        return None, "func_bare"
    if "..." in normalized_label or "\\cdot\\cdot\\cdot" in normalized_label.replace(" ", ""):
        return None, "ellipsis"
    if len(tokens) > MAX_TOKENS:
        return None, "long"
    return latex, "kept"


def recover_label(label: str | None, vocab: frozenset[str]) -> str | None:
    """寫法衝突的樣本改用原始 ``label``；通過 strict normalize、vocab、長度檢查才回傳。"""
    if not label:
        return None
    try:
        latex = strip_redundant_braces(normalize(label, strict=True))
    except ValueError:
        return None
    tokens = tokenize(latex)
    if not tokens or len(tokens) > MAX_TOKENS or any(t not in vocab for t in tokens):
        return None
    return latex


# ---------------------------------------------------------------------------
# 平行處理：worker 解析、過濾、縮放筆跡、（可選）寫 PNG，回傳精簡的結果
# ---------------------------------------------------------------------------

_VOCAB: frozenset[str] = frozenset()
_PNG_DIR: Path | None = None
_RECOVER = False


def _init_worker(vocab: frozenset[str], png_dir: Path | None, recover: bool = False) -> None:
    global _VOCAB, _PNG_DIR, _RECOVER
    _VOCAB, _PNG_DIR, _RECOVER = vocab, png_dir, recover


def process(item: tuple[str, bytes]) -> tuple[str, str, str | None, str | None]:
    """(檔名, InkML bytes) → (id, 原因, 標註, 筆跡 JSON 行)。

    ``--recover-label`` 救回的樣本，原因是 ``recovered_{原本的原因}``。
    """
    name, data = item
    fallback = Path(name).stem
    try:
        sample = parse_mathwriting_inkml(data, fallback)
    except (ET.ParseError, ValueError):
        return fallback, "bad_xml", None, None
    latex, reason = filter_label(sample.label, sample.normalized_label, _VOCAB)
    if latex is None and _RECOVER and reason in CONFLICT_REASONS:
        latex = recover_label(sample.label, _VOCAB)
        if latex is not None:
            reason = f"recovered_{reason}"
    if latex is None:
        return sample.id, reason, None, None
    if not sample.ink:
        return sample.id, "no_ink", None, None
    ink = prepare_ink(sample.ink)
    if _PNG_DIR is not None:
        render(ink).save(_PNG_DIR / f"{sample.id}.png")
    flat = [[c for point in stroke for c in point] for stroke in ink]
    line = json.dumps({"id": sample.id, "ink": flat}, separators=(",", ":")) + "\n"
    return sample.id, reason, latex, line


def iter_tgz(
    path: Path, split: str | Collection[str], limit: int | None = None
) -> Iterator[tuple[str, bytes]]:
    """串流讀 tgz，依序產生 ``*/{split}/*.inkml`` 的 (檔名, bytes)；``split`` 可給多個。"""
    splits = {split} if isinstance(split, str) else set(split)
    count = 0
    with tarfile.open(path, "r|gz") as tar:
        for member in tar:
            parts = member.name.split("/")
            if not member.isfile() or len(parts) < 2 or parts[-2] not in splits:
                continue
            if not parts[-1].endswith(".inkml"):
                continue
            f = tar.extractfile(member)
            if f is None:
                continue
            yield member.name, f.read()
            count += 1
            if limit is not None and count >= limit:
                return


def load_vocab_tokens(path: Path) -> frozenset[str]:
    tokens = path.read_text(encoding="utf-8").split("\n")
    return frozenset(t for t in tokens[4:] if t)  # 0–3 是特殊 token


def load_tsv_labels(paths: Sequence[Path]) -> frozenset[str]:
    """``id\\tlatex`` 的 tsv 的標註集合（``--exclude-tsv``）。"""
    labels: set[str] = set()
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) == 2:
                    labels.add(parts[1])
    return frozenset(labels)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MathWriting → 預訓練資料（與 CROHME 同格式）")
    parser.add_argument("--tgz", type=Path, default=DEFAULT_TGZ)
    parser.add_argument("--out", type=Path, default=Path("data/mathwriting"))
    parser.add_argument("--vocab", type=Path, default=REPO_ROOT / "vocab.txt")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--no-png", action="store_true", help="不寫 PNG（訓練時開資料增強用不到）")
    parser.add_argument("--limit", type=int, help="只處理前 N 個 InkML（試跑用）")
    parser.add_argument(
        "--splits", nargs="+", default=["train"], choices=SPLITS, help="要用的 split（預設 train）"
    )
    parser.add_argument(
        "--recover-label", action="store_true", help="寫法衝突的樣本改用原始 label（mwpt2）"
    )
    parser.add_argument(
        "--exclude-tsv", nargs="+", type=Path, default=[], help="標註與這些 tsv 相同的樣本剔除"
    )
    args = parser.parse_args(argv)

    if not args.tgz.exists():
        print(f"找不到 {args.tgz}：先跑 python -m scripts.fetch_mathwriting", file=sys.stderr)
        return 1
    missing = [p for p in args.exclude_tsv if not p.exists()]
    if missing:
        print(f"找不到 {missing[0]}", file=sys.stderr)
        return 1
    if (args.out / "train.tsv").exists():
        print(f"{args.out / 'train.tsv'} 已存在；要重做請先刪掉 {args.out}", file=sys.stderr)
        return 1
    png_dir = None if args.no_png else args.out / "train"
    args.out.mkdir(parents=True, exist_ok=True)
    if png_dir is not None:
        png_dir.mkdir(exist_ok=True)
    vocab = load_vocab_tokens(args.vocab)
    excluded = load_tsv_labels(args.exclude_tsv)
    splits = [s for s in SPLITS if s in args.splits]

    reasons: Counter[str] = Counter()
    per_split: dict[str, Counter[str]] = {s: Counter() for s in splits}
    # 筆跡行先壓縮再放記憶體：mwpt2 約 30 萬筆，未壓縮要好幾 GB
    kept: dict[str, tuple[str, bytes]] = {}
    duplicates: list[str] = []
    items = iter_tgz(args.tgz, splits, args.limit)
    done = 0
    init = (vocab, png_dir, args.recover_label)
    with Pool(args.workers, initializer=_init_worker, initargs=init) as pool:
        # 分批送出：Pool.imap 會把整個 generator 讀進記憶體排隊，23 萬個檔案會吃掉好幾 GB
        while batch := list(islice(items, BATCH)):
            results = pool.imap(process, batch, chunksize=32)
            for (name, _), (sample_id, reason, latex, line) in zip(batch, results, strict=True):
                if latex is not None and latex in excluded:
                    reason, latex = "excluded", None
                reasons[reason] += 1
                split = name.split("/")[-2]
                per_split[split]["kept" if latex is not None else "dropped"] += 1
                if latex is not None and line is not None:
                    if sample_id in kept:
                        duplicates.append(sample_id)
                    kept[sample_id] = (latex, zlib.compress(line.encode("utf-8"), 1))
            done += len(batch)
            if done % (BATCH * 5) == 0:
                print(f"已處理 {done:,} 筆，保留 {len(kept):,}", flush=True)
    if duplicates:
        print(f"錯誤：id 重複 {len(duplicates)} 筆，例如 {duplicates[0]}", file=sys.stderr)
        return 1

    ids = sorted(kept)
    with open(args.out / "train.tsv", "w", encoding="utf-8", newline="\n") as tsv:
        for sample_id in ids:
            tsv.write(f"{sample_id}\t{kept[sample_id][0]}\n")
    with gzip.open(args.out / "train_ink.jsonl.gz", "wt", encoding="utf-8", newline="\n") as f:
        for sample_id in ids:
            f.write(zlib.decompress(kept[sample_id][1]).decode("utf-8"))

    # 參考數字只對預設設定（只用 train、不救回、不剔除）有意義
    default = splits == ["train"] and not args.recover_label and not excluded and not args.limit

    def ref(key: str) -> str:
        return f"（參考 {REFERENCE_COUNTS[key]:,}）" if default else ""

    total = sum(reasons.values())
    step1_fail = reasons["no_label"] + reasons["strict"] + reasons["vocab"] + reasons["bad_xml"]
    conflict = sum(reasons[r] + reasons[f"recovered_{r}"] for r in CONFLICT_REASONS)
    recovered = sum(reasons[f"recovered_{r}"] for r in CONFLICT_REASONS)
    print(f"InkML：{total:,} 筆{ref('inks')}｜split：{'、'.join(splits)}")
    print(
        f"第 1 步通過 vocab：{total - step1_fail:,} 筆{ref('pass_vocab')}"
        f"｜XML 壞掉 {reasons['bad_xml']}、缺標註 {reasons['no_label']}、"
        f"strict 失敗 {reasons['strict']}、vocab 外 {reasons['vocab']:,}"
    )
    print(
        f"第 2 步寫法衝突：{conflict:,} 筆{ref('conflict')}"
        f"｜函數指令 {reasons['func_command'] + reasons['recovered_func_command']:,}、"
        f"函數純字母 {reasons['func_bare'] + reasons['recovered_func_bare']:,}、"
        f"省略號 {reasons['ellipsis'] + reasons['recovered_ellipsis']:,}"
    )
    if args.recover_label:
        print(f"  用原始 label 救回：{recovered:,} 筆（其餘 {conflict - recovered:,} 筆剔除）")
    print(f"其他剔除：沒有筆跡 {reasons['no_ink']}、超過 {MAX_TOKENS} token {reasons['long']}")
    if excluded:
        print(
            f"與 --exclude-tsv 相同的式子：剔除 {reasons['excluded']:,} 筆"
            f"（排除清單 {len(excluded):,} 種式子）"
        )
    if len(splits) > 1:
        print("各 split 保留：" + "、".join(f"{s} {per_split[s]['kept']:,}" for s in splits))
    n_unique = len({kept[i][0] for i in ids})
    print(f"保留：{len(ids):,} 筆{ref('kept')}，{n_unique:,} 種式子 → {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
