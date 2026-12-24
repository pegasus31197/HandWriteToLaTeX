"""量 CPU 推論時間（A–C 共用），照 CLAUDE.md「評估」的規格。

    python -m src.train.time_inference --checkpoint runs/c_mwft_reg/<best>.pt --data data/processed

- 規格：CPU、batch=1、beam=5、``torch.set_num_threads(4)``；先 warm-up 10 筆（取 split 最前面
  10 筆，不計時），再對整個 split（test 986 筆）每筆只計 ``generate()``，取平均。
- 讀圖、轉 tensor、補到 16 的倍數都不計時（與訓練、評分相同的 ``collate``）。
- 只輸出時間，不算 ExpRate 等指標（test 分數用 ``score_checkpoint`` 在最後跑一次）。
- 另外輸出 ``id\\tpred_tokens\\tms`` 的 tsv（預設放在 checkpoint 旁邊，檔名
  ``{stem}_{split}_time_beam5.tsv``），可畫「時間 vs 輸出長度」。
- 報告要的是 i5-10210U 的數字：在那台筆電上跑。輸出開頭會印 CPU 型號、執行緒數與 torch 版本，
  貼進報告前先確認。
"""

import argparse
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import torch

from src.data.dataset import CrohmeDataset, collate
from src.train.score_checkpoint import load_model, resolve_data_root

__all__ = ["cpu_name", "time_inference"]


def cpu_name() -> str:
    """盡量取得 CPU 型號字串（Windows 讀登錄檔、Linux 讀 /proc/cpuinfo）。"""
    try:
        if sys.platform == "win32":
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            )
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.exists():
            for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine() or "unknown"


def _percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))
    return ordered[idx]


def time_inference(
    checkpoint_path: str | Path,
    *,
    split: str = "test",
    data_root: str | Path | None = None,
    beam_size: int = 5,
    max_len: int = 200,
    threads: int = 4,
    warmup: int = 10,
    limit: int | None = None,
    out_tsv: str | Path | None = None,
) -> dict[str, Any]:
    """回傳 ``{"mean_ms", "median_ms", "p90_ms", "max_ms", "n", "tsv", "cpu", "threads", ...}``。

    ``limit``：只量前 N 筆（試跑用）；正式數字一律用整個 split。
    """
    torch.set_num_threads(threads)
    dev = torch.device("cpu")
    model, state, weights = load_model(checkpoint_path, dev)
    root = resolve_data_root(state["config"]["data"], split, data_root)
    ds = CrohmeDataset(root, split, vocab=None)
    n = len(ds) if limit is None else min(limit, len(ds))
    if n == 0:
        raise ValueError(f"{root / split} 沒有樣本")

    def batch_of(i: int) -> dict[str, Any]:
        return collate([ds[i]])

    rows: list[tuple[str, int, float]] = []
    with torch.inference_mode():
        for i in range(warmup):  # split 比 warm-up 筆數少時重複使用
            b = batch_of(i % len(ds))
            model.generate(b["img"], b["img_mask"], beam_size=beam_size, max_len=max_len)
        for i in range(n):
            b = batch_of(i)
            start = time.perf_counter()
            pred = model.generate(b["img"], b["img_mask"], beam_size=beam_size, max_len=max_len)
            ms = 1000 * (time.perf_counter() - start)
            rows.append((b["ids"][0], len(pred[0].split()), ms))

    if out_tsv:
        tsv = Path(out_tsv)
    else:
        stem = Path(checkpoint_path).stem
        suffix = "" if limit is None else f"_first{n}"
        tsv = Path(checkpoint_path).with_name(f"{stem}_{split}_time_beam{beam_size}{suffix}.tsv")
    tsv.parent.mkdir(parents=True, exist_ok=True)
    with open(tsv, "w", encoding="utf-8", newline="\n") as f:
        for sample_id, n_tokens, ms in rows:
            f.write(f"{sample_id}\t{n_tokens}\t{ms:.1f}\n")

    times = [ms for _, _, ms in rows]
    return {
        "n": n,
        "mean_ms": statistics.fmean(times),
        "median_ms": statistics.median(times),
        "p90_ms": _percentile(times, 0.9),
        "max_ms": max(times),
        "tsv": str(tsv),
        "cpu": cpu_name(),
        "threads": torch.get_num_threads(),
        "torch": torch.__version__,
        "epoch": state.get("epoch"),
        "weights": weights,
        "params": sum(p.numel() for p in model.parameters()),
    }


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="CPU 推論時間（batch 1、只計 generate）")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--data", help="覆寫資料路徑（val 預設優先用 data.val_root）")
    parser.add_argument("--beam", type=int, default=5, help="beam size（規格 5；1 = greedy）")
    parser.add_argument("--max-len", type=int, default=200)
    parser.add_argument("--threads", type=int, default=4, help="torch.set_num_threads（規格 4）")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--limit", type=int, help="只量前 N 筆（試跑用）")
    parser.add_argument("--out", help="每筆時間 tsv 的路徑（預設放在 checkpoint 旁邊）")
    args = parser.parse_args(argv)

    r = time_inference(
        args.checkpoint,
        split=args.split,
        data_root=args.data,
        beam_size=args.beam,
        max_len=args.max_len,
        threads=args.threads,
        warmup=args.warmup,
        limit=args.limit,
        out_tsv=args.out,
    )
    mode = "greedy" if args.beam == 1 else f"beam {args.beam}"
    ema = "，EMA 權重" if r["weights"] == "ema" else ""
    print(f"===== {Path(args.checkpoint).name}（epoch {r['epoch']}{ema}）推論時間 =====")
    print(
        f"CPU：{r['cpu']}｜執行緒 {r['threads']}｜torch {r['torch']}"
        f"｜參數 {r['params'] / 1e6:.2f} M"
    )
    print(f"{args.split} {r['n']} 筆｜batch 1｜{mode}｜warm-up {args.warmup} 筆")
    print(
        f"平均 {r['mean_ms']:.1f} ms｜中位數 {r['median_ms']:.1f} ms"
        f"｜P90 {r['p90_ms']:.1f} ms｜最慢 {r['max_ms']:.1f} ms"
    )
    if args.limit is not None:
        print("！只量了前面幾筆，報告要用整個 split 的數字")
    print(f"每筆時間已寫入 {r['tsv']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
