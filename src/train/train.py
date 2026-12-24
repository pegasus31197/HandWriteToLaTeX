"""A–C 共用的訓練框架（負責：pegasus31197）。

    python -m src.train.train --config configs/model_c.yaml --out runs/c_crohme
    python -m src.train.train --config configs/model_c.yaml --out runs/c_crohme --resume

``--out`` 底下會有：

- ``last.pt``：每個 epoch 覆寫，``--resume`` 從這裡接著訓練
  （Colab 斷線後重跑同一行加 ``--resume``）。
- ``{model}_{data}_ep{N}_exp{val}.pt``：目前 val ExpRate 最好的模型（只留一份）。
- ``metrics.jsonl``：每個 epoch 一行（loss、lr、val 指標、耗時），寫報告畫圖用。
- ``tb/``：TensorBoard（``tensorboard --logdir runs``）。
- ``config.yaml``：實際使用的設定（含預設值）。

在 Colab 上把 ``--out`` 指到 Google Drive，斷線時 checkpoint 才不會消失。

設定檔（YAML）三個區段：``model``（交給 ``src/train/registry.py`` 建模型）、``train``、``data``；
``train`` 與 ``data`` 沒寫的鍵用 ``TRAIN_DEFAULTS``、``DATA_DEFAULTS``。

訓練細節：

- seed 42；AdamW；學習率先線性 warmup ``warmup_steps`` 步，再 cosine 降到 ``lr × min_lr_ratio``。
- CUDA 上用 fp16 autocast + GradScaler（T4 與 5070 同一套）；loss 一律以 float32 計算。
- train 用線上資料增強（``CrohmeDataset(augment=True)``）；每個 epoch 結束用 val 跑 greedy
  ``generate``，以 ``src/eval/metrics.py`` 計算 ExpRate，依此挑 best（同分時看 SER）。
- 另外記錄 ``unseen_*``：只算「標註沒有出現在這次 train」的 val 樣本。CROHME 的 train 有大量
  重複的式子，val 約 45% 的標註在 train 出現過，整體 val 會高估對新式子的能力；
  ``unseen_*`` 只供參考，不影響挑 best。

正則化選項（預設關閉，與先前的訓練結果完全相同）：

- ``label_smoothing``：cross entropy 的 label smoothing（例如 0.1）。
- ``decay_norm_bias_embedding: false``：LayerNorm / BatchNorm 的參數、bias 與 embedding 不做
  weight decay，只有 conv / linear 的權重做（``weight_decay`` 要調大時用，例如 0.05）。
- ``ema_decay``（例如 0.999）：另外維護權重的指數移動平均（``src/train/ema.py``）。val 與挑 best
  都用平均後的權重，best 檔的 ``model`` 就是平均後的權重；``last.pt`` 另存 ``ema``。

預訓練 → 微調：

- ``data.val_root``：val 改從另一個資料夾讀（例如用 MathWriting 預訓練時，仍用 CROHME val 監控）。
- ``train.init_from``：開訓前先載入另一個 checkpoint 的模型權重（optimizer、排程從頭開始）；
  ``--resume`` 時忽略（權重從 ``last.pt`` 來）。
"""

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import yaml
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset

from src.data.dataset import CrohmeDataset, collate
from src.data.vocab import PAD_ID, Vocab
from src.eval.metrics import compute_metrics
from src.train import checkpoint
from src.train.ema import EMA
from src.train.registry import build_model

__all__ = [
    "DATA_DEFAULTS",
    "TRAIN_DEFAULTS",
    "evaluate",
    "load_config",
    "lr_factor",
    "param_groups",
    "train",
]

REPO_ROOT = Path(__file__).resolve().parents[2]

TRAIN_DEFAULTS: dict[str, Any] = {
    "seed": 42,
    "epochs": 200,  # 【TBD】A–C 的訓練預算（相同 epoch 數或相同 GPU 時數）尚未決定
    "batch_size": 16,  # 待 5070 上量完 encoder 顯存後統一
    "val_batch_size": 32,
    "num_workers": 4,
    "lr": 3.0e-4,
    "weight_decay": 1.0e-4,
    "warmup_steps": 1000,
    "min_lr_ratio": 0.01,
    "grad_clip": 1.0,
    "label_smoothing": 0.0,
    "decay_norm_bias_embedding": True,  # False：norm、bias、embedding 不做 weight decay
    "ema_decay": None,  # 例如 0.999：val 與 best 檔改用權重的指數移動平均
    "amp": True,
    "augment": True,
    "log_every": 50,
    "val_every": 1,
    "val_max_len": 200,
    "init_from": None,  # 預訓練的 checkpoint 路徑（只載入模型權重）
}
DATA_DEFAULTS: dict[str, Any] = {"root": "data/processed", "name": "crohme", "val_root": None}


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    if "model" not in raw or "name" not in raw["model"]:
        raise ValueError(f"{path} 缺少 model.name")
    for section, defaults in [("train", TRAIN_DEFAULTS), ("data", DATA_DEFAULTS)]:
        unknown = set(raw.get(section) or {}) - set(defaults)
        if unknown:  # 擋掉打錯字的鍵，否則會默默用預設值
            raise ValueError(f"{path} 的 {section} 有未知的鍵：{', '.join(sorted(unknown))}")
    return {
        "model": dict(raw["model"]),
        "train": {**TRAIN_DEFAULTS, **(raw.get("train") or {})},
        "data": {**DATA_DEFAULTS, **(raw.get("data") or {})},
    }


def lr_factor(step: int, warmup: int, total: int, min_ratio: float) -> float:
    """第 ``step`` 步（從 0 起算）的學習率倍數：線性 warmup，再 cosine 降到 ``min_ratio``。"""
    if step < warmup:
        return (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))


def param_groups(model: nn.Module, weight_decay: float) -> list[dict[str, Any]]:
    """AdamW 的參數分組：只有維度 ≥ 2 的權重（conv、linear）做 weight decay；
    LayerNorm / BatchNorm 的參數、bias（都是 1 維）與 ``nn.Embedding`` 的權重不做。"""
    embedding = {id(m.weight) for m in model.modules() if isinstance(m, nn.Embedding)}
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for p in model.parameters():
        (no_decay if p.ndim <= 1 or id(p) in embedding else decay).append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def _autocast(device: torch.device, enabled: bool) -> torch.autocast:
    return torch.autocast(device_type=device.type, dtype=torch.float16, enabled=enabled)


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    amp: bool,
    max_len: int,
    seen: set[str] | None = None,
) -> dict[str, float]:
    """greedy ``generate`` + 凍結的評估指標。

    給了 ``seen``（train 的標註集合）時，另外回傳 ``unseen_n`` 與
    ``unseen_{exp_rate,within_1,within_2,ser}``：只算標註不在 ``seen`` 裡的樣本。
    """
    model.eval()
    preds: list[str] = []
    refs: list[str] = []
    with torch.no_grad(), _autocast(device, amp):
        for batch in loader:
            img = batch["img"].to(device, non_blocking=True)
            mask = batch["img_mask"].to(device, non_blocking=True)
            preds += model.generate(img, mask, beam_size=1, max_len=max_len)
            refs += batch["latex"]
    metrics = compute_metrics(preds, refs)
    if seen is not None:
        idx = [i for i, r in enumerate(refs) if r not in seen]
        metrics["unseen_n"] = len(idx)
        if idx:
            unseen = compute_metrics([preds[i] for i in idx], [refs[i] for i in idx])
            metrics.update({f"unseen_{k}": v for k, v in unseen.items()})
    return metrics


def _labels(ds: Dataset) -> set[str]:
    """Dataset（或它的 Subset）裡所有標註的集合。"""
    if isinstance(ds, Subset):
        return {ds.dataset.rows[i][1] for i in ds.indices}
    return {latex for _, latex in ds.rows}


def _subset(ds: Dataset, n: int | None) -> Dataset:
    return Subset(ds, range(min(n, len(ds)))) if n else ds


def _better(new: dict[str, float], best: dict[str, Any] | None) -> bool:
    if best is None:
        return True
    return (new["exp_rate"], -new["ser"]) > (best["exp_rate"], -best["ser"])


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
) -> dict[str, Any]:
    """訓練到 ``train.epochs`` 為止，回傳 ``{"epoch": 已完成 epoch 數, "best": 最佳結果}``。

    ``subset`` 只取 train / val 的前 N 筆（快速試跑用）；``epochs`` 覆寫設定檔的 epoch 數
    （會改變學習率排程）；``stop_after`` 是這次最多跑幾個 epoch，跑完存檔後結束，之後用
    ``resume=True`` 接著跑，結果與一次跑完相同（``num_workers > 0`` 時也是；Colab 單次時數
    有限時用）。
    """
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

    vocab = Vocab.from_file(REPO_ROOT / "vocab.txt")
    root = Path(data_root or cfg["data"]["root"])
    train_ds = _subset(CrohmeDataset(root, "train", vocab, augment=tcfg["augment"]), subset)
    val_root = Path(cfg["data"]["val_root"]) if cfg["data"]["val_root"] else root
    val_ds = _subset(CrohmeDataset(val_root, "val", vocab), subset)
    train_labels = _labels(train_ds)
    workers = int(tcfg["num_workers"])
    sampler_gen = torch.Generator()
    train_loader = DataLoader(
        train_ds,
        batch_size=tcfg["batch_size"],
        shuffle=True,
        generator=sampler_gen,
        num_workers=workers,
        # 不沿用 worker：每個 epoch 重開，worker 的 seed 與打亂順序都由 seed + epoch 決定，
        # 續訓才會與一次跑完相同。沿用的話 worker 的增強亂數會一路接著上個 epoch，
        # 續訓重建 worker 後就對不上（代價：每個 epoch 多花重開 worker 的時間）。
        persistent_workers=False,
        pin_memory=dev.type == "cuda",
        collate_fn=collate,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=tcfg["val_batch_size"],
        num_workers=workers,
        pin_memory=dev.type == "cuda",
        collate_fn=collate,
    )

    model = build_model(cfg["model"], vocab).to(dev)
    if tcfg["decay_norm_bias_embedding"]:
        params: Any = model.parameters()
    else:
        params = param_groups(model, tcfg["weight_decay"])
    optimizer = torch.optim.AdamW(params, lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    total_steps = int(tcfg["epochs"]) * len(train_loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: lr_factor(s, int(tcfg["warmup_steps"]), total_steps, tcfg["min_lr_ratio"]),
    )
    scaler = torch.amp.GradScaler(dev.type, enabled=use_amp)

    start_epoch, step, best = 0, 0, None
    if tcfg["init_from"] and not resume:
        init = checkpoint.load(tcfg["init_from"])
        # last.pt 有 EMA 時用平均後的權重（與那次訓練的 val、best 檔一致）
        key = "ema" if init.get("ema") is not None else "model"
        model.load_state_dict(init[key])
        print(
            f"從 {tcfg['init_from']}（epoch {init.get('epoch')}）載入模型權重"
            + ("（EMA）" if key == "ema" else ""),
            flush=True,
        )
    ema = EMA(model, float(tcfg["ema_decay"])) if tcfg["ema_decay"] else None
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
        if ema is not None:
            if state.get("ema") is None:
                print("！last.pt 沒有 EMA 權重，EMA 從目前的權重開始", flush=True)
                ema = EMA(model, float(tcfg["ema_decay"]))
            else:
                ema.load_state_dict(state["ema"])
        checkpoint.restore_rng(state["rng"])
        print(f"從 epoch {start_epoch}（step {step}）續訓；目前最佳：{best}", flush=True)

    from torch.utils.tensorboard import SummaryWriter

    writer = SummaryWriter(out / "tb", purge_step=step if resume else None)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(
        f"模型 {cfg['model']['name']}（{n_params:.2f} M 參數）｜裝置 {dev}｜AMP {use_amp}｜"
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
            mask = batch["img_mask"].to(dev, non_blocking=True)
            tgt_in = batch["tgt_in"].to(dev, non_blocking=True)
            tgt_out = batch["tgt_out"].to(dev, non_blocking=True)
            with _autocast(dev, use_amp):
                logits = model(img, mask, tgt_in)
            loss = F.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]),
                tgt_out.reshape(-1),
                ignore_index=PAD_ID,
                label_smoothing=tcfg["label_smoothing"],
            )
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            if ema is not None:
                ema.update(model, step)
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
                ema.module if ema is not None else model,
                val_loader,
                dev,
                amp=use_amp,
                max_len=tcfg["val_max_len"],
                seen=train_labels,
            )
            record["val"] = metrics
            record["val_sec"] = round(time.perf_counter() - t1, 1)
            for k, v in metrics.items():
                writer.add_scalar(f"val/{k}", v, epoch + 1)
            if _better(metrics, best):
                name = checkpoint.best_name(
                    cfg["model"]["name"], cfg["data"]["name"], epoch + 1, metrics["exp_rate"]
                )
                checkpoint.save(
                    {
                        "model": (ema.module if ema is not None else model).state_dict(),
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
                **({"ema": ema.state_dict()} if ema is not None else {}),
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
    parser = argparse.ArgumentParser(description="A–C 共用的訓練框架")
    parser.add_argument("--config", required=True, help="例如 configs/model_c.yaml")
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
