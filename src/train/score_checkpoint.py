"""用訓練好的 checkpoint 在某個 split 上推論，算凍結的評估指標（A–C 共用）。

    python -m src.train.score_checkpoint --checkpoint runs/c_crohme/c_crohme_ep171_exp76.47.pt
    python -m src.train.score_checkpoint --checkpoint ... --beam 5   # 共用 beam search

- 讀 best 檔（或 ``last.pt``）裡的 ``model`` 與 ``config``，用 ``src/train/registry.py`` 建模型；
  ``last.pt`` 有 ``ema`` 時改用 EMA 權重（與訓練時的 val、best 檔一致）。
- 預設 ``--split test``：test 一律不剔除，分母 986（CLAUDE.md「評估」）。
- 開發集（CROHME 2016 + 2019 test，``scripts/prepare_crohme_dev.py``）：
  ``--data data/crohme_dev --split val``。
- 指標一律由 ``src/eval/metrics.py`` 計算；另依標註長度分組列出 ExpRate，方便寫報告。
- 輸出 ``id\\tref\\tpred`` 的 tsv（預設放在 checkpoint 旁邊），之後的評估腳本可以直接打分數。

- 預設 greedy（``--beam 1``）；``--beam 5`` 用 ``src/models/beam_search.py``，tsv 檔名的
  ``greedy`` 換成 ``beam5``。CPU 推論時間（i5-10210U、batch 1）用 ``src/train/time_inference.py``。
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from src.data.dataset import CrohmeDataset, collate, read_tsv
from src.data.normalize import normalize, tokenize
from src.data.vocab import Vocab
from src.eval.metrics import compute_metrics
from src.train import checkpoint
from src.train.registry import build_model

__all__ = ["LENGTH_BINS", "load_model", "resolve_data_root", "score_checkpoint"]

REPO_ROOT = Path(__file__).resolve().parents[2]

# 依標註 token 數分組（含上限）
LENGTH_BINS = ((1, 10), (11, 20), (21, 30), (31, 10**9))


def _bin_name(lo: int, hi: int) -> str:
    return f"{lo}–{hi}" if hi < 10**9 else f"≥{lo}"


def resolve_data_root(
    data: dict[str, Any], split: str, data_root: str | Path | None = None
) -> Path:
    """手動指定的路徑優先。預訓練另設的 val_root 只適用於驗證集。"""
    if data_root is not None:
        return Path(data_root)
    if split == "val" and data.get("val_root"):
        return Path(data["val_root"])
    return Path(data["root"])


def load_model(
    checkpoint_path: str | Path, device: torch.device
) -> tuple[torch.nn.Module, dict[str, Any], str]:
    """讀 checkpoint、建模型、載入權重（有 ``ema`` 就用 EMA），回傳 ``(model, state, weights)``。

    ``model`` 已在 ``device`` 上並設為 eval 模式；``weights`` 是 ``"ema"`` 或 ``"model"``。
    """
    state = checkpoint.load(checkpoint_path)
    vocab = Vocab.from_file(REPO_ROOT / "vocab.txt")
    model = build_model(state["config"]["model"], vocab).to(device)
    weights = checkpoint.inference_key(state)
    model.load_state_dict(state[weights])
    model.eval()
    return model, state, weights


def score_checkpoint(
    checkpoint_path: str | Path,
    *,
    split: str = "test",
    data_root: str | Path | None = None,
    device: str | None = None,
    batch_size: int = 32,
    max_len: int = 200,
    out_tsv: str | Path | None = None,
    num_workers: int = 2,
    beam_size: int = 1,
) -> dict[str, Any]:
    """回傳 ``{"metrics", "by_length", "unseen", "unseen_ref", "n", "seconds", "tsv", "weights"}``。

    ``unseen``：只算標註沒有出現在訓練資料 ``train.tsv`` 的樣本（split 為 train 時是 None）。
    ``train.tsv`` 依序找 checkpoint 設定的 ``data.root``、``data_root``，用第一個存在的
    （``unseen_ref``）；所以在開發集這種沒有 train 的資料夾上，仍以模型的訓練資料為準。
    """
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, state, weights = load_model(checkpoint_path, dev)
    cfg = state["config"]

    cfg_root = Path(cfg["data"]["root"])
    root = resolve_data_root(cfg["data"], split, data_root)
    ds = CrohmeDataset(root, split, vocab=None)
    loader = DataLoader(
        ds, batch_size=batch_size, num_workers=num_workers, collate_fn=collate, shuffle=False
    )
    amp = bool(cfg["train"].get("amp", True)) and dev.type == "cuda"
    ids: list[str] = []
    refs: list[str] = []
    preds: list[str] = []
    start = time.perf_counter()
    with (
        torch.no_grad(),
        torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp),
    ):
        for batch in loader:
            img = batch["img"].to(dev)
            mask = batch["img_mask"].to(dev)
            preds += model.generate(img, mask, beam_size=beam_size, max_len=max_len)
            refs += batch["latex"]
            ids += batch["ids"]
    seconds = time.perf_counter() - start

    metrics = compute_metrics(preds, refs)
    unseen = None
    candidates = [cfg_root / "train.tsv", root / "train.tsv"]
    train_tsv = next((p for p in candidates if p.exists()), None)
    if split != "train" and train_tsv is not None:
        seen = {latex for _, latex in read_tsv(train_tsv)}
        idx = [i for i, r in enumerate(refs) if r not in seen]
        unseen = {"n": len(idx)}
        if idx:
            unseen.update(compute_metrics([preds[i] for i in idx], [refs[i] for i in idx]))
    by_length = []
    lengths = [len(tokenize(normalize(r))) for r in refs]
    for lo, hi in LENGTH_BINS:
        idx = [i for i, n in enumerate(lengths) if lo <= n <= hi]
        if idx:
            m = compute_metrics([preds[i] for i in idx], [refs[i] for i in idx])
            by_length.append({"bin": _bin_name(lo, hi), "n": len(idx), **m})

    if out_tsv:
        tsv = Path(out_tsv)
    else:  # 換了資料夾（例如開發集）時檔名加上資料夾名稱，免得和原本的 val 互相覆蓋
        tag = "" if root.resolve() == cfg_root.resolve() else f"{root.name}_"
        stem = Path(checkpoint_path).stem
        mode = "greedy" if beam_size == 1 else f"beam{beam_size}"
        tsv = Path(checkpoint_path).with_name(f"{stem}_{tag}{split}_{mode}.tsv")
    tsv.parent.mkdir(parents=True, exist_ok=True)
    with open(tsv, "w", encoding="utf-8", newline="\n") as f:
        for row in zip(ids, refs, preds, strict=True):
            f.write("\t".join(row) + "\n")
    return {
        "metrics": metrics,
        "by_length": by_length,
        "unseen": unseen,
        "unseen_ref": str(train_tsv) if unseen is not None else None,
        "n": len(refs),
        "seconds": seconds,
        "tsv": str(tsv),
        "epoch": state.get("epoch"),
        "weights": weights,
    }


def _pct(x: float) -> str:
    return f"{100 * x:.2f}%"


def main(argv: list[str] | None = None) -> int:
    # Windows 主控台或 Tee-Object 用 cp950 時，印不出的字改成 ? 而不是中斷程式
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="checkpoint 在某個 split 上的評估指標")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--data", help="覆寫資料路徑（val 預設優先用 data.val_root）")
    parser.add_argument("--device", help="預設有 GPU 就用 GPU")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-len", type=int, default=200)
    parser.add_argument("--out", help="預測 tsv 的路徑（預設放在 checkpoint 旁邊）")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--beam", type=int, default=1, help="beam size（1 = greedy）")
    args = parser.parse_args(argv)

    r = score_checkpoint(
        args.checkpoint,
        split=args.split,
        data_root=args.data,
        device=args.device,
        batch_size=args.batch_size,
        max_len=args.max_len,
        out_tsv=args.out,
        num_workers=args.num_workers,
        beam_size=args.beam,
    )
    m = r["metrics"]
    where = f"{args.data} 的 {args.split}" if args.data else args.split
    ema = "，EMA 權重" if r["weights"] == "ema" else ""
    mode = "greedy" if args.beam == 1 else f"beam {args.beam}"
    print(
        f"===== {Path(args.checkpoint).name}（epoch {r['epoch']}{ema}）在 {where} 上（{mode}）====="
    )
    print(
        f"筆數 {r['n']}｜ExpRate {_pct(m['exp_rate'])}｜≤1 {_pct(m['within_1'])}"
        f"｜≤2 {_pct(m['within_2'])}｜SER {_pct(m['ser'])}"
        f"｜{r['seconds']:.0f} s（每筆 {1000 * r['seconds'] / r['n']:.1f} ms）"
    )
    u = r["unseen"]
    if u and u["n"]:
        print(
            f"標註沒出現在 train（{r['unseen_ref']}）的 {u['n']} 筆："
            f"ExpRate {_pct(u['exp_rate'])}｜≤2 {_pct(u['within_2'])}｜SER {_pct(u['ser'])}"
        )
    print("依標註長度（token 數）：")
    for b in r["by_length"]:
        print(
            f"  {b['bin']:>6}：{b['n']:4d} 筆｜ExpRate {_pct(b['exp_rate'])}"
            f"｜≤2 {_pct(b['within_2'])}｜SER {_pct(b['ser'])}"
        )
    print(f"預測已寫入 {r['tsv']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
