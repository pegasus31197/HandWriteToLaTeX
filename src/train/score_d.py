"""模型 D 的評分與 CPU 推論時間（負責：joe20051119）。

    # 評分：輸出 id\\tref\\tpred 的 tsv（與 score_checkpoint 同格式），指標用凍結的 metrics
    python -m src.train.score_d --checkpoint runs/d_crohme/d_crohme_ep12_exp20.36.pt --beam 5

    # 推論時間（CLAUDE.md「評估」：batch=1、beam=5、4 threads、先 warm-up 10 筆、只計 generate）
    python -m src.train.score_d --checkpoint <pt> --time --device cpu
    python -m src.train.score_d --pretrained --time --limit 50   # 還沒訓練時先用預訓練權重量

    # int8 dynamic quantization（只限 CPU；評分與量時間都可加）
    python -m src.train.score_d --checkpoint <pt> --int8 --device cpu --beam 5
    python -m src.train.score_d --checkpoint <pt> --int8 --device cpu --time

``score_checkpoint`` 透過 ``registry`` 建 A–C 的模型，D 的 checkpoint 格式不同，所以另外寫。
"""

import argparse
import statistics
import sys
import time
from functools import partial
from itertools import cycle, islice
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from src.data.dataset import CrohmeDataset, read_tsv
from src.eval.metrics import compute_metrics
from src.models.model_d import TrOCRRecognizer, collate_d, to_pixels
from src.train.train_d import MODEL_DEFAULTS, load_recognizer

__all__ = ["quantize_int8", "score", "time_generate"]


def quantize_int8(model: TrOCRRecognizer) -> TrOCRRecognizer:
    """把 encoder、decoder 的 ``nn.Linear`` 換成 int8 dynamic quantization（只能在 CPU 跑）。

    權重存成 int8、activation 執行時才量化；不需要校正資料，也不必重新訓練。
    """
    model.model = torch.ao.quantization.quantize_dynamic(
        model.model.cpu(), {torch.nn.Linear}, dtype=torch.qint8
    )
    return model.eval()


def _loader(model: TrOCRRecognizer, root: Path, split: str, batch_size: int, limit: int | None):
    tf = partial(to_pixels, mode=model.image_mode, size=model.image_size)
    ds = CrohmeDataset(root, split, transform=tf)
    if limit:
        ds = torch.utils.data.Subset(ds, range(min(limit, len(ds))))
    return DataLoader(
        ds, batch_size=batch_size, collate_fn=partial(collate_d, tokenizer=model.tokenizer)
    )


def score(
    model: TrOCRRecognizer,
    root: Path,
    split: str,
    *,
    beam_size: int,
    max_len: int,
    batch_size: int,
    out_tsv: Path,
    device: torch.device,
    limit: int | None = None,
) -> dict[str, Any]:
    ids: list[str] = []
    refs: list[str] = []
    preds: list[str] = []
    amp = device.type == "cuda"
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
        for batch in _loader(model, root, split, batch_size, limit):
            img = batch["img"].to(device)
            preds += model.generate(img, None, beam_size=beam_size, max_len=max_len)
            refs += batch["latex"]
            ids += batch["ids"]
    metrics = compute_metrics(preds, refs)
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_tsv, "w", encoding="utf-8", newline="\n") as f:
        for row in zip(ids, refs, preds, strict=True):
            f.write("\t".join(row) + "\n")
    unseen = None
    train_tsv = root / "train.tsv"
    if split != "train" and train_tsv.exists():
        seen = {latex for _, latex in read_tsv(train_tsv)}
        idx = [i for i, r in enumerate(refs) if r not in seen]
        unseen = {"n": len(idx)}
        if idx:
            unseen.update(compute_metrics([preds[i] for i in idx], [refs[i] for i in idx]))
    return {"metrics": metrics, "unseen": unseen, "n": len(refs)}


def time_generate(
    model: TrOCRRecognizer,
    root: Path,
    split: str,
    *,
    beam_size: int,
    max_len: int,
    warmup: int = 10,
    limit: int | None = None,
    device: torch.device,
) -> dict[str, float]:
    """batch=1，先暖機，再從第 1 筆開始只計 ``generate()`` 的時間（毫秒）。"""
    if warmup < 0 or (limit is not None and limit < 1):
        raise ValueError("warmup 不可為負，limit 必須為正數")
    times: list[float] = []
    loader = _loader(model, root, split, 1, None)
    if not len(loader):
        raise ValueError(f"{root / split} 沒有樣本")
    # 與 A–C 一樣，短 split 重複取樣暖機，limit 只限制正式量測。
    for batch in islice(cycle(loader), warmup):
        model.generate(batch["img"].to(device), None, beam_size=beam_size, max_len=max_len)
    for batch in islice(loader, limit):
        img = batch["img"].to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        model.generate(img, None, beam_size=beam_size, max_len=max_len)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    return {
        "n": len(times),
        "mean_ms": statistics.fmean(times),
        "median_ms": statistics.median(times),
        "max_ms": max(times),
    }


def _pct(x: float) -> str:
    return f"{100 * x:.2f}%"


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="模型 D 的評分與推論時間")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--checkpoint", help="train_d 存的 best 檔或 last.pt")
    src.add_argument("--pretrained", action="store_true", help="用未微調的預訓練權重（量時間用）")
    parser.add_argument("--image-mode", default=MODEL_DEFAULTS["image_mode"])
    parser.add_argument("--data", default="data/processed")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--device", help="預設有 GPU 就用 GPU；量規格的推論時間請用 cpu")
    parser.add_argument("--beam", type=int, default=5)
    parser.add_argument("--max-len", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, help="只用前 N 筆（試跑用）")
    parser.add_argument("--out", help="預測 tsv 的路徑（預設放在 checkpoint 旁邊）")
    parser.add_argument("--time", action="store_true", help="量推論時間，不評分")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads（規格為 4）")
    parser.add_argument(
        "--int8", action="store_true", help="int8 dynamic quantization（只限 --device cpu）"
    )
    args = parser.parse_args(argv)

    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if args.int8 and dev.type != "cpu":
        parser.error("--int8 只能用在 CPU：請加 --device cpu")
    if dev.type == "cpu":
        torch.set_num_threads(args.threads)
    if args.checkpoint:
        model = load_recognizer(args.checkpoint, dev)
        name = Path(args.checkpoint).stem
    else:
        cfg = {**MODEL_DEFAULTS, "image_mode": args.image_mode}
        model = TrOCRRecognizer.from_config(cfg).to(dev).eval()
        name = "d_pretrained"
    if args.int8:
        model = quantize_int8(model)
        name += "_int8"
    root = Path(args.data)

    if args.time:
        r = time_generate(
            model,
            root,
            args.split,
            beam_size=args.beam,
            max_len=args.max_len,
            limit=args.limit,
            device=dev,
        )
        threads = f"，{torch.get_num_threads()} threads" if dev.type == "cpu" else ""
        print(
            f"===== {name} 推論時間（{dev}{threads}，batch 1，beam {args.beam}，"
            f"warm-up 10 筆後 {r['n']} 筆）====="
        )
        print(
            f"平均 {r['mean_ms']:.0f} ms｜中位數 {r['median_ms']:.0f} ms｜最慢 {r['max_ms']:.0f} ms"
        )
        return 0

    mode = "greedy" if args.beam == 1 else f"beam{args.beam}"
    base = Path(args.checkpoint).parent if args.checkpoint else Path("results")
    out = Path(args.out) if args.out else base / f"{name}_{args.split}_{mode}.tsv"
    r = score(
        model,
        root,
        args.split,
        beam_size=args.beam,
        max_len=args.max_len,
        batch_size=args.batch_size,
        out_tsv=out,
        device=dev,
        limit=args.limit,
    )
    m = r["metrics"]
    print(f"===== {name} 在 {args.split} 上（{mode}）=====")
    print(
        f"筆數 {r['n']}｜ExpRate {_pct(m['exp_rate'])}｜≤1 {_pct(m['within_1'])}"
        f"｜≤2 {_pct(m['within_2'])}｜SER {_pct(m['ser'])}"
    )
    u = r["unseen"]
    if u and u["n"]:
        print(
            f"標註沒出現在 train 的 {u['n']} 筆："
            f"ExpRate {_pct(u['exp_rate'])}｜SER {_pct(u['ser'])}"
        )
    print(f"預測已寫入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
