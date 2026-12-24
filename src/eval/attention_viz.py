"""Save a greedy prediction and its per-token heatmaps."""

import torch
from PIL import Image, ImageChops, ImageDraw

from src.data.dataset import CrohmeDataset, collate
from src.train.score_checkpoint import load_model, resolve_data_root


def render(path, output, index=0, data_root=None, split="val"):
    # load_model: last.pt 有 ema 時用 EMA 權重（與 val、best 檔一致），vocab 用 repo 根目錄的。
    model, state, _ = load_model(path, torch.device("cpu"))
    root = resolve_data_root(state["config"]["data"], split, data_root)
    ds = CrohmeDataset(root, split, model.vocab)
    batch = collate([ds[index]])
    img = batch["img"]
    texts, maps = model.generate_with_attention(img, batch["img_mask"])
    labels = texts[0].split() + ["<eos>"]
    h, w = img.shape[-2:]
    gray = Image.frombytes("L", (w, h), bytes((img[0, 0] * 255).byte().flatten().tolist()))
    canvas = Image.new("RGB", (w + 100, (h + 4) * (1 + len(maps[0]))))
    canvas.paste(gray, (100, 0))
    draw = ImageDraw.Draw(canvas)
    for i, a in enumerate(maps[0], 1):
        heat = Image.frombytes(
            "L", (a.size(1), a.size(0)), bytes((a / a.max() * 210).byte().flatten().tolist())
        ).resize((w, h), Image.Resampling.BILINEAR)
        y = i * (h + 4)
        canvas.paste(Image.merge("RGB", (ImageChops.lighter(gray, heat), gray, gray)), (100, y))
        draw.text((3, y + h // 2), labels[i - 1])
    canvas.save(output)
    print("Greedy", texts[0])
