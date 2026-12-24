"""開訓前檢查：在要訓練的機器上跑一次，最後印出的摘要貼給負責人決定 batch size 與 epoch 數。

    python -m src.train.preflight --config configs/model_c.yaml

依序檢查：

1. 環境：Python、torch、GPU 型號與顯存、torch 是否支援這張卡的架構（5070 是 sm_120，要 cu128）。
2. 資料：``data/processed`` 的筆數（應為 train 8,392、val 442、test 986）、筆跡檔、vocab。
3. 資料讀取速度：train 開線上增強時 DataLoader 每秒能產生幾筆（CPU 可能是瓶頸）。
4. 各 batch size 一步訓練（AMP、forward + backward + optimizer）的峰值顯存與時間：
   最壞情況（影像 128×1024、序列 100 token）與真實資料各量一次；OOM 就停。
5. val 一輪（442 筆、greedy）要多久（用前 ``--val-samples`` 筆推估）。
6. 推估每個 batch size 一個 epoch 的時間，以及跑完設定檔 epochs 的總時數。
"""

import argparse
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from src.data.dataset import CrohmeDataset, collate, read_tsv
from src.data.render import MAX_HEIGHT, MAX_WIDTH
from src.data.vocab import PAD_ID, Vocab
from src.train.registry import build_model
from src.train.train import REPO_ROOT, evaluate, load_config

EXPECTED_COUNTS = {"train": 8392, "val": 442, "test": 986}
WORST_LEN = 100  # CROHME train 最長 96 token，加 <sos> / <eos>


def _gb(n: float) -> str:
    return f"{n / 1024**3:.2f} GB"


def check_env(dev: torch.device) -> list[str]:
    lines = [f"Python {sys.version.split()[0]}｜torch {torch.__version__}"]
    if sys.version_info[:2] != (3, 11):
        lines.append("  ！規格是 Python 3.11")
    if dev.type != "cuda":
        lines.append("裝置：CPU（沒有用 GPU，數字只供參考）")
        return lines
    props = torch.cuda.get_device_properties(dev)
    arch = f"sm_{props.major}{props.minor}"
    lines.append(f"GPU {props.name}｜{arch}｜顯存 {_gb(props.total_memory)}")
    if arch not in torch.cuda.get_arch_list():
        lines.append(f"  ！這個 torch 不支援 {arch}，請照 requirements 裝 cu128")
    torch.ones(8, device=dev).sum().item()  # 架構不支援時這裡會直接報錯
    return lines


def check_data(
    root: Path, val_root: Path | None = None, *, crohme: bool = True
) -> tuple[list[str], dict[str, int]]:
    """各 split 的筆數；``crohme=False``（例如 MathWriting 預訓練）時只檢查 train 與 val。"""
    lines, counts = [], {}
    splits = EXPECTED_COUNTS if crohme else {"train": None, "val": None}
    for split, expected in splits.items():
        base = val_root if (split == "val" and val_root) else root
        tsv = base / f"{split}.tsv"
        if not tsv.exists():
            lines.append(f"  ！找不到 {tsv}：先準備資料（見 README）")
            continue
        counts[split] = len(read_tsv(tsv))
        ink = base / f"{split}_ink.jsonl.gz"
        mark = "" if expected in (None, counts[split]) else f"  ！應為 {expected:,}"
        lines.append(f"{split}: {counts[split]:,} 筆{mark}{'' if ink.exists() else '  ！缺筆跡檔'}")
    return lines, counts


def data_throughput(ds: CrohmeDataset, workers: int, n: int, batch_size: int = 16) -> float:
    """線上增強的 DataLoader 每秒幾筆（不含 worker 啟動時間）。"""
    idx = random.Random(0).sample(range(len(ds)), min(n, len(ds)))
    loader = DataLoader(
        Subset(ds, idx), batch_size=batch_size, num_workers=workers, collate_fn=collate
    )
    it = iter(loader)
    first = next(it)  # 等 worker 啟動
    t0 = time.perf_counter()
    seen = 0
    for batch in it:
        seen += batch["img"].shape[0]
    elapsed = time.perf_counter() - t0
    del first
    return seen / elapsed if seen else float("nan")


def _sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def train_step(model, optimizer, scaler, batch: dict[str, Any], dev: torch.device, amp: bool):
    img = batch["img"].to(dev)
    mask = batch["img_mask"].to(dev)
    tgt_in = batch["tgt_in"].to(dev)
    tgt_out = batch["tgt_out"].to(dev)
    with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
        logits = model(img, mask, tgt_in)
    loss = F.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]), tgt_out.reshape(-1), ignore_index=PAD_ID
    )
    optimizer.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()


def worst_batch(batch_size: int, vocab_size: int) -> dict[str, torch.Tensor]:
    tgt = torch.randint(4, vocab_size, (batch_size, WORST_LEN))
    return {
        "img": (torch.rand(batch_size, 1, MAX_HEIGHT, MAX_WIDTH) > 0.9).float(),
        "img_mask": torch.zeros(batch_size, MAX_HEIGHT, MAX_WIDTH, dtype=torch.bool),
        "tgt_in": tgt,
        "tgt_out": tgt,
    }


def measure(model, optimizer, scaler, batches, dev, amp, repeat: int) -> tuple[float, float]:
    """回傳 (每步秒數, 峰值顯存 bytes)；先暖身一步。"""
    train_step(model, optimizer, scaler, batches[0], dev, amp)
    _sync(dev)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    t0 = time.perf_counter()
    for i in range(repeat):
        train_step(model, optimizer, scaler, batches[i % len(batches)], dev, amp)
    _sync(dev)
    peak = torch.cuda.max_memory_allocated(dev) if dev.type == "cuda" else float("nan")
    return (time.perf_counter() - t0) / repeat, peak


def _fmt_time(sec: float) -> str:
    if math.isnan(sec):
        return "—"
    return f"{sec / 3600:.1f} h" if sec >= 3600 else f"{sec / 60:.1f} min"


def main(argv: list[str] | None = None) -> int:
    # Windows 主控台或 Tee-Object 用 cp950 時，印不出的字改成 ? 而不是中斷程式
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="開訓前檢查")
    parser.add_argument("--config", default="configs/model_c.yaml")
    parser.add_argument("--data", help="覆寫設定檔的 data.root")
    parser.add_argument("--device", help="預設有 GPU 就用 GPU")
    parser.add_argument("--batch-sizes", default="8,16,24,32,48,64")
    parser.add_argument("--steps", type=int, default=10, help="每個 batch size 量幾步")
    parser.add_argument("--throughput-samples", type=int, default=512)
    parser.add_argument("--val-samples", type=int, default=64)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    tcfg = cfg["train"]
    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp = bool(tcfg["amp"]) and dev.type == "cuda"
    torch.manual_seed(int(tcfg["seed"]))
    summary: list[str] = ["===== 開訓前檢查摘要（整段貼回來） ====="]

    print("== 1. 環境", flush=True)
    env = check_env(dev)
    print("\n".join(env))
    summary += env

    print("== 2. 資料", flush=True)
    root = Path(args.data or cfg["data"]["root"])
    vocab = Vocab.from_file(REPO_ROOT / "vocab.txt")
    val_root = Path(cfg["data"]["val_root"]) if cfg["data"]["val_root"] else root
    crohme = str(cfg["data"]["name"]).startswith("crohme") and val_root == root
    data_lines, counts = check_data(root, val_root, crohme=crohme)
    data_lines.append(f"vocab: {len(vocab)} 個 token")
    print("\n".join(data_lines))
    summary += data_lines
    if "train" not in counts or "val" not in counts:
        print("資料不齊，停止。")
        return 1
    train_ds = CrohmeDataset(root, "train", vocab, augment=tcfg["augment"])
    val_ds = CrohmeDataset(val_root, "val", vocab)

    print("== 3. 資料讀取速度（線上增強）", flush=True)
    workers = int(tcfg["num_workers"])
    rate = data_throughput(train_ds, workers, args.throughput_samples)
    line = f"DataLoader：{rate:.0f} 筆/秒（num_workers {workers}）"
    print(line)
    summary.append(line)

    print("== 4. 各 batch size 的顯存與速度", flush=True)
    model = build_model(cfg["model"], vocab).to(dev).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler(dev.type, enabled=amp)
    total_mem = torch.cuda.get_device_properties(dev).total_memory if dev.type == "cuda" else 0
    header = "batch | 最壞顯存 | 真實顯存 | 真實每步 | 一個 epoch（不含 val）"
    print(header)
    summary.append(header)
    rows: dict[int, float] = {}
    for bs in [int(b) for b in args.batch_sizes.split(",")]:
        try:
            _, worst_peak = measure(
                model, optimizer, scaler, [worst_batch(bs, len(vocab))], dev, amp, 1
            )
            loader = DataLoader(
                train_ds, batch_size=bs, shuffle=True, num_workers=0, collate_fn=collate
            )
            it = iter(loader)
            real = [next(it) for _ in range(min(args.steps, len(loader)))]
            sec, real_peak = measure(model, optimizer, scaler, real, dev, amp, len(real))
        except torch.OutOfMemoryError:
            line = f"{bs:5d} | OOM"
            print(line)
            summary.append(line)
            optimizer.zero_grad(set_to_none=True)
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            break
        steps = math.ceil(counts["train"] / bs)
        epoch_sec = max(steps * sec, counts["train"] / rate)  # GPU 或資料讀取，取慢的
        rows[bs] = epoch_sec
        mem = f"{_gb(worst_peak)} | {_gb(real_peak)}" if dev.type == "cuda" else "— | —"
        flag = "" if not total_mem or worst_peak < 0.85 * total_mem else "  ！接近上限"
        line = f"{bs:5d} | {mem} | {sec * 1000:.0f} ms | {_fmt_time(epoch_sec)}{flag}"
        print(line, flush=True)
        summary.append(line)

    print("== 5. val 一輪（greedy）", flush=True)
    n_val = min(args.val_samples, len(val_ds))
    val_loader = DataLoader(
        Subset(val_ds, range(n_val)),
        batch_size=tcfg["val_batch_size"],
        num_workers=0,
        collate_fn=collate,
    )
    t0 = time.perf_counter()
    evaluate(model, val_loader, dev, amp=amp, max_len=tcfg["val_max_len"])
    val_sec = (time.perf_counter() - t0) * counts["val"] / n_val
    line = (
        f"val {counts['val']} 筆約 {_fmt_time(val_sec)}（未訓練的模型會一路生成到 max_len，是上限）"
    )
    print(line)
    summary.append(line)

    epochs = int(tcfg["epochs"])
    summary.append(f"推估 {epochs} 個 epoch（每個 epoch 都跑 val）：")
    for bs, sec in rows.items():
        summary.append(f"  batch {bs}: {_fmt_time(epochs * (sec + val_sec))}")
    print("\n" + "\n".join(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
