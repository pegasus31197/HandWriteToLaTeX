"""模型 D（TrOCR 微調）的訓練程式（負責：joe20051119）。慣例與 ``src/train/train.py`` 相同。

    python -m src.train.train_d --config configs/model_d.yaml --out runs/d_crohme
    python -m src.train.train_d --config configs/model_d.yaml --out runs/d_crohme --resume

共用框架的 collate 與 loss 是照 ``vocab.txt`` 設計的，D 用 TrOCR 自己的 tokenizer 與影像格式，
所以另外寫；其餘慣例相同，結果才能放進同一張表比較：

- seed 42；DataLoader 的 shuffle 用每個 epoch 固定 seed 的 generator，續訓可重現。
- AdamW；線性 warmup 後 cosine 降到 ``lr × min_lr_ratio``（共用 ``lr_factor``）；grad clip 1.0。
- CUDA 上 fp16 autocast + GradScaler（Colab T4 不支援 bf16）；loss 以 float32 計算，
  ``ignore_index=-100``。
- 每個 epoch 用 val 跑 greedy ``generate``，以 ``src/eval/metrics.py`` 算 ExpRate 挑 best
  （同分看 SER；共用 ``evaluate``，含 ``unseen_*``）。
- ``--out`` 底下：``last.pt``（續訓用）、``d_crohme_ep{N}_exp{val}.pt``（best，只留一份）、
  ``metrics.jsonl``、``tb/``（TensorBoard）、``config.yaml``。

best 檔的 ``model`` 是整個 ``TrOCRRecognizer`` 的 state_dict；載入用 ``load_recognizer``。
"""

import argparse
import json
import random
import sys
import time
from functools import partial
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import yaml
from torch import nn
from torch.utils.data import DataLoader

from src.data.dataset import CrohmeDataset
from src.models.model_d import LABEL_PAD_ID, PRETRAINED, TrOCRRecognizer, collate_d, to_pixels
from src.train import checkpoint
from src.train.train import _autocast, _better, _labels, _subset, evaluate, lr_factor

__all__ = ["DATA_DEFAULTS", "MODEL_DEFAULTS", "TRAIN_DEFAULTS", "load_config", "load_recognizer"]

MODEL_DEFAULTS: dict[str, Any] = {
    "name": "d",
    "pretrained": PRETRAINED,
    "image_mode": "pad",  # pad：白邊補成正方形再縮放；resize：直接縮放（processor 預設）
}
TRAIN_DEFAULTS: dict[str, Any] = {
    "seed": 42,
    "epochs": 20,  # 【TBD】D 的訓練預算待組內決定
    "batch_size": 16,
    "val_batch_size": 32,
    "num_workers": 4,
    "lr": 5.0e-5,
    "weight_decay": 0.01,
    "warmup_steps": 500,
    "min_lr_ratio": 0.01,
    "grad_clip": 1.0,
    "label_smoothing": 0.0,
    "amp": True,
    "augment": True,
    "log_every": 50,
    "val_every": 1,
    "max_target_len": 200,  # train label 的 TrOCR token 上限（含 </s>）；train 實測最長 90
    "val_max_len": 200,
}
DATA_DEFAULTS: dict[str, Any] = {"root": "data/processed", "name": "crohme", "val_root": None}


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    sections = [("model", MODEL_DEFAULTS), ("train", TRAIN_DEFAULTS), ("data", DATA_DEFAULTS)]
    for section, defaults in sections:
        unknown = set(raw.get(section) or {}) - set(defaults)
        if unknown:  # 擋掉打錯字的鍵，否則會默默用預設值
            raise ValueError(f"{path} 的 {section} 有未知的鍵：{', '.join(sorted(unknown))}")
    cfg = {s: {**d, **(raw.get(s) or {})} for s, d in sections}
    if cfg["model"]["name"] != "d":
        raise ValueError(f"{path} 的 model.name 必須是 d")
    return cfg


def load_recognizer(path: str | Path, device: str | torch.device = "cpu") -> TrOCRRecognizer:
    """載入 ``train_d`` 存的 best 檔或 ``last.pt``。"""
    state = checkpoint.load(path)
    model = TrOCRRecognizer.from_config(state["config"]["model"])
    model.load_state_dict(state["model"])
    return model.to(device).eval()


def train(
    config_path: str | Path,
    out_dir: str | Path,
    *,
    resume: bool = False,
    data_root: str | Path | None = None,
    device: str | None = None,
    subset: int | None = None,
    epochs: int | None = None,
    stop_after: int | None = None,
    model: TrOCRRecognizer | None = None,
) -> dict[str, Any]:
    """參數與 ``src.train.train.train`` 相同；``model`` 給測試用（不下載預訓練權重）。"""
    cfg = load_config(config_path)
    if epochs is not None:
        cfg["train"]["epochs"] = epochs
    tcfg = cfg["train"]
    out = Path(out_dir)
    last_path = out / "last.pt"
    if last_path.exists() and not resume:
        raise FileExistsError(f"{last_path} 已存在：要接著訓練請加 --resume，或換一個 --out")
    if resume and not last_path.exists():
        raise FileNotFoundError(f"找不到 {last_path}，無法續訓")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_amp = bool(tcfg["amp"]) and dev.type == "cuda"
    seed = int(tcfg["seed"])
    random.seed(seed)
    torch.manual_seed(seed)

    model = (model or TrOCRRecognizer.from_config(cfg["model"])).to(dev)
    root = Path(data_root or cfg["data"]["root"])
    # 用 partial 而不是 model.transform：DataLoader worker 會 pickle transform，不能帶著整個模型
    tf = partial(to_pixels, mode=model.image_mode, size=model.image_size)
    train_ds = _subset(CrohmeDataset(root, "train", augment=tcfg["augment"], transform=tf), subset)
    val_root = Path(cfg["data"]["val_root"]) if cfg["data"]["val_root"] else root
    val_ds = _subset(CrohmeDataset(val_root, "val", transform=tf), subset)
    train_labels = _labels(train_ds)
    workers = int(tcfg["num_workers"])
    sampler_gen = torch.Generator()
    train_loader = DataLoader(
        train_ds,
        batch_size=tcfg["batch_size"],
        shuffle=True,
        generator=sampler_gen,
        num_workers=workers,
        # 每輪重建 worker，讓抽樣與線上增強都從該輪的 seed 開始，與續訓一致。
        persistent_workers=False,
        pin_memory=dev.type == "cuda",
        collate_fn=partial(collate_d, tokenizer=model.tokenizer, max_len=tcfg["max_target_len"]),
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=tcfg["val_batch_size"],
        num_workers=workers,
        pin_memory=dev.type == "cuda",
        collate_fn=partial(collate_d, tokenizer=model.tokenizer),
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"]
    )
    total_steps = int(tcfg["epochs"]) * len(train_loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: lr_factor(s, int(tcfg["warmup_steps"]), total_steps, tcfg["min_lr_ratio"]),
    )
    scaler = torch.amp.GradScaler(dev.type, enabled=use_amp)

    start_epoch, step, best = 0, 0, None
    if resume:
        state = checkpoint.load(last_path)
        if state["config"]["model"] != cfg["model"]:
            raise ValueError("設定檔的 model 區段與 last.pt 不同，不能續訓")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        if state["scaler"]:  # CPU 上存的是空 dict（沒有用 AMP）
            scaler.load_state_dict(state["scaler"])
        start_epoch, step, best = state["epoch"], state["step"], state["best"]
        checkpoint.restore_rng(state["rng"])
        print(f"從 epoch {start_epoch}（step {step}）續訓；目前最佳：{best}", flush=True)

    from torch.utils.tensorboard import SummaryWriter

    writer = SummaryWriter(out / "tb", purge_step=step if resume else None)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(
        f"模型 d（{n_params:.2f} M 參數，{cfg['model']['pretrained']}，"
        f"image_mode={cfg['model']['image_mode']}）｜裝置 {dev}｜AMP {use_amp}｜"
        f"train {len(train_ds)}、val {len(val_ds)}｜每個 epoch {len(train_loader)} 步",
        flush=True,
    )

    end_epoch = int(tcfg["epochs"])
    if stop_after is not None:
        end_epoch = min(end_epoch, start_epoch + stop_after)
    for epoch in range(start_epoch, end_epoch):
        model.train()
        sampler_gen.manual_seed(seed + epoch)  # 每個 epoch 的順序固定，續訓時可重現
        t0 = time.perf_counter()
        loss_sum, loss_n, seen = 0.0, 0, 0
        for batch in train_loader:
            img = batch["img"].to(dev, non_blocking=True)
            tgt_in = batch["tgt_in"].to(dev, non_blocking=True)
            tgt_out = batch["tgt_out"].to(dev, non_blocking=True)
            with _autocast(dev, use_amp):
                logits = model(img, None, tgt_in)
            loss = F.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]),
                tgt_out.reshape(-1),
                ignore_index=LABEL_PAD_ID,
                label_smoothing=tcfg["label_smoothing"],
            )
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            step += 1
            loss_sum += loss.item()
            loss_n += 1
            seen += img.shape[0]
            if step % tcfg["log_every"] == 0:
                lr = scheduler.get_last_lr()[0]
                writer.add_scalar("train/loss", loss.item(), step)
                writer.add_scalar("train/lr", lr, step)
                writer.add_scalar("train/grad_norm", float(grad_norm), step)
                rate = seen / (time.perf_counter() - t0)
                print(
                    f"epoch {epoch + 1} step {step} loss {loss.item():.4f} "
                    f"lr {lr:.2e} {rate:.0f} 筆/秒",
                    flush=True,
                )
        train_time = time.perf_counter() - t0
        record: dict[str, Any] = {
            "epoch": epoch + 1,
            "step": step,
            "loss": loss_sum / max(1, loss_n),
            "lr": scheduler.get_last_lr()[0],
            "train_sec": round(train_time, 1),
        }
        writer.add_scalar("epoch/loss", record["loss"], epoch + 1)

        if (epoch + 1) % tcfg["val_every"] == 0 or epoch + 1 == tcfg["epochs"]:
            t1 = time.perf_counter()
            metrics = evaluate(
                model, val_loader, dev, amp=use_amp, max_len=tcfg["val_max_len"], seen=train_labels
            )
            record["val"] = metrics
            record["val_sec"] = round(time.perf_counter() - t1, 1)
            for k, v in metrics.items():
                writer.add_scalar(f"val/{k}", v, epoch + 1)
            if _better(metrics, best):
                name = checkpoint.best_name(
                    "d", cfg["data"]["name"], epoch + 1, metrics["exp_rate"]
                )
                checkpoint.save(
                    {
                        "model": model.state_dict(),
                        "config": cfg,
                        "epoch": epoch + 1,
                        "val": metrics,
                    },
                    out / name,
                )
                if best is not None and best["file"] != name:
                    (out / best["file"]).unlink(missing_ok=True)
                best = {"epoch": epoch + 1, "file": name, **metrics}
                record["new_best"] = True

        checkpoint.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "epoch": epoch + 1,
                "step": step,
                "best": best,
                "rng": checkpoint.capture_rng(),
                "config": cfg,
            },
            last_path,
        )
        with open(out / "metrics.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        val_text = ""
        if "val" in record:
            m = record["val"]
            val_text = (
                f"｜val ExpRate {m['exp_rate']:.2%} ≤1 {m['within_1']:.2%} "
                f"≤2 {m['within_2']:.2%} SER {m['ser']:.2%}"
                + ("（新最佳）" if record.get("new_best") else "")
            )
            if m.get("unseen_n"):
                val_text += (
                    f"｜unseen {m['unseen_n']} 筆 ExpRate {m['unseen_exp_rate']:.2%} "
                    f"SER {m['unseen_ser']:.2%}"
                )
        print(
            f"== epoch {epoch + 1}/{tcfg['epochs']} loss {record['loss']:.4f} "
            f"{train_time:.0f}s{val_text}",
            flush=True,
        )

    writer.close()
    return {"epoch": max(start_epoch, end_epoch), "best": best}


def main(argv: list[str] | None = None) -> None:
    # Windows 主控台或 Tee-Object 用 cp950 時，印不出的字改成 ? 而不是中斷程式
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="模型 D（TrOCR 微調）訓練")
    parser.add_argument("--config", required=True, help="例如 configs/model_d.yaml")
    parser.add_argument("--out", required=True, help="輸出資料夾（Colab 請指到 Google Drive）")
    parser.add_argument("--resume", action="store_true", help="從 --out/last.pt 接著訓練")
    parser.add_argument("--data", help="覆寫設定檔的 data.root")
    parser.add_argument("--device", help="cuda / cpu（預設有 GPU 就用 GPU）")
    parser.add_argument("--subset", type=int, help="只用 train / val 前 N 筆（試跑用）")
    parser.add_argument("--epochs", type=int, help="覆寫設定檔的 train.epochs")
    parser.add_argument(
        "--stop-after", type=int, help="這次最多跑 N 個 epoch 就存檔結束（之後用 --resume 接著跑）"
    )
    args = parser.parse_args(argv)
    result = train(
        args.config,
        args.out,
        resume=args.resume,
        data_root=args.data,
        device=args.device,
        subset=args.subset,
        epochs=args.epochs,
        stop_after=args.stop_after,
    )
    print(f"已完成 {result['epoch']} 個 epoch；最佳：{result['best']}")


if __name__ == "__main__":
    main()
