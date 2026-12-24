"""DenseNet-B encoder（A–C 共用）。

架構照 WAP 的 DenseNet-B 設定（BTTR、CoMER 也沿用）：

- 開頭：7×7 conv、48 channel、stride 2 → BatchNorm → ReLU → 2×2 max pool（1/4 解析度）。
- 3 個 dense block，每個 16 層 bottleneck（1×1 conv 輸出 4k channel → 3×3 conv 輸出 k），
  growth rate k = 24；每層是 conv → BatchNorm → ReLU → dropout，輸出接在輸入後面。
- 兩個 dense block 之間是 transition：1×1 conv（channel × 0.5）→ BatchNorm → ReLU →
  dropout → 2×2 avg pool。
- 最後接一個 BatchNorm。channel 數：48 → 432 → 216 → 600 → 300 → 684。
- 總共縮小 16 倍（stride 2 conv、max pool、2 次 avg pool）。

介面（CLAUDE.md「模型」）：``forward(img, img_mask) -> (feat, mask)``

- ``img``：``(B, 1, H, W)`` float32，[0, 1]，0 = 背景；``img_mask``：``(B, H, W)`` bool，
  True = padding。H、W 不是 16 的倍數時，encoder 先在右邊與下面補 0（標成 padding）。
- ``feat``：``(B, 684, ceil(H/16), ceil(W/16))``。
- ``mask``：``(B, ceil(H/16), ceil(W/16))`` bool，True = padding；16×16 區塊內只要有一個
  有效像素，該格就算有效。

A–C 各自建立一份、從頭訓練；程式與超參數相同，模型之間的差異只在 decoder。
位置編碼、降維、pooling 由各 decoder 自己處理。

已知限制：卷積會看到鄰近的 padding，所以有效區最右、最下幾格的特徵會隨 padding 多寡
略為不同（所有 CNN encoder 都如此；影像本身四周有 8 px 背景，影響很小）。
decoder 只要用 ``mask`` 擋掉 padding 的格子即可。
"""

import argparse
import time

import torch
import torch.nn.functional as F
from torch import Tensor, nn

__all__ = ["DOWNSAMPLE", "DenseNetEncoder", "downsample_mask"]

DOWNSAMPLE = 16


def downsample_mask(img_mask: Tensor, factor: int = DOWNSAMPLE) -> Tensor:
    """``(B, H, W)`` 的 padding mask 縮小 ``factor`` 倍（不足的部分視為 padding）。

    區塊內只要有一個有效像素（False），輸出就是有效；True = padding。
    """
    valid = (~img_mask).unsqueeze(1).float()
    pooled = F.max_pool2d(valid, kernel_size=factor, stride=factor, ceil_mode=True)
    return pooled.squeeze(1) <= 0


class _Bottleneck(nn.Module):
    def __init__(self, in_channels: int, growth_rate: int, dropout: float) -> None:
        super().__init__()
        inter = 4 * growth_rate
        self.conv1 = nn.Conv2d(in_channels, inter, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(inter)
        self.conv2 = nn.Conv2d(inter, growth_rate, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(growth_rate)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        out = self.dropout(F.relu(self.bn1(self.conv1(x)), inplace=True))
        out = self.dropout(F.relu(self.bn2(self.conv2(out)), inplace=True))
        return torch.cat([x, out], dim=1)


class _Transition(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dropout: float) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        out = self.dropout(F.relu(self.bn(self.conv(x)), inplace=True))
        return F.avg_pool2d(out, kernel_size=2, ceil_mode=True)


def _dense_block(in_channels: int, n: int, growth_rate: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        *(_Bottleneck(in_channels + i * growth_rate, growth_rate, dropout) for i in range(n))
    )


class DenseNetEncoder(nn.Module):
    """DenseNet-B encoder。預設值就是 A–C 共用的設定，不要在各模型的 config 裡改。

    Attributes:
        out_channels: ``feat`` 的 channel 數（預設 684）。
    """

    def __init__(
        self,
        growth_rate: int = 24,
        num_layers: int = 16,
        reduction: float = 0.5,
        dropout: float = 0.2,
        init_channels: int = 48,
    ) -> None:
        super().__init__()
        self.conv0 = nn.Conv2d(1, init_channels, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn0 = nn.BatchNorm2d(init_channels)

        stages: list[nn.Module] = []
        channels = init_channels
        for i in range(3):
            stages.append(_dense_block(channels, num_layers, growth_rate, dropout))
            channels += num_layers * growth_rate
            if i < 2:
                reduced = int(channels * reduction)
                stages.append(_Transition(channels, reduced, dropout))
                channels = reduced
        self.stages = nn.Sequential(*stages)
        self.post_norm = nn.BatchNorm2d(channels)
        self.out_channels = channels

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")

    def forward(self, img: Tensor, img_mask: Tensor) -> tuple[Tensor, Tensor]:
        if img.ndim != 4 or img.shape[1] != 1:
            raise ValueError(f"img 應為 (B, 1, H, W)，收到 {tuple(img.shape)}")
        if img_mask.shape != (img.shape[0], *img.shape[2:]) or img_mask.dtype != torch.bool:
            raise ValueError(
                f"img_mask 應為 (B, H, W) 的 bool，收到 {tuple(img_mask.shape)} {img_mask.dtype}"
            )
        pad_h = -img.shape[-2] % DOWNSAMPLE
        pad_w = -img.shape[-1] % DOWNSAMPLE
        if pad_h or pad_w:
            img = F.pad(img, (0, pad_w, 0, pad_h), value=0.0)
            img_mask = F.pad(img_mask, (0, pad_w, 0, pad_h), value=True)

        x = F.relu(self.bn0(self.conv0(img)), inplace=True)
        x = F.max_pool2d(x, kernel_size=2, ceil_mode=True)
        feat = self.post_norm(self.stages(x))
        mask = downsample_mask(img_mask)
        assert feat.shape[-2:] == mask.shape[-2:], (feat.shape, mask.shape)
        return feat, mask


def _bench(args: argparse.Namespace) -> None:
    """在 GPU 上量最大影像（128 × 1024）時各 batch size 的峰值顯存；在 CPU 上量推論時間。"""
    torch.manual_seed(0)
    enc = DenseNetEncoder()
    n_params = sum(p.numel() for p in enc.parameters())
    print(f"參數量：{n_params / 1e6:.2f} M，輸出 channel {enc.out_channels}")

    if torch.cuda.is_available():
        dev = torch.device("cuda")
        enc = enc.to(dev).train()
        print(
            f"GPU：{torch.cuda.get_device_name(dev)}；影像 128 × 1024，AMP fp16，forward + backward"
        )
        for bs in args.batch_sizes:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
            img = torch.rand(bs, 1, 128, 1024, device=dev)
            mask = torch.zeros(bs, 128, 1024, dtype=torch.bool, device=dev)
            try:
                with torch.autocast("cuda", dtype=torch.float16):
                    feat, _ = enc(img, mask)
                    loss = feat.float().mean()
                loss.backward()
                torch.cuda.synchronize(dev)
            except torch.OutOfMemoryError:
                print(f"  batch {bs:3d}：顯存不足")
                break
            peak = torch.cuda.max_memory_allocated(dev) / 2**30
            print(f"  batch {bs:3d}：峰值 {peak:.2f} GiB")
            enc.zero_grad(set_to_none=True)
            del img, mask, feat, loss
        enc = enc.cpu()
    else:
        print("沒有 GPU，略過顯存測試")

    torch.set_num_threads(args.threads)
    enc.eval()
    h, w = args.cpu_size
    img = torch.rand(1, 1, h, w)
    mask = torch.zeros(1, h, w, dtype=torch.bool)
    with torch.inference_mode():
        for _ in range(3):
            enc(img, mask)
        start = time.perf_counter()
        for _ in range(args.repeat):
            enc(img, mask)
        ms = (time.perf_counter() - start) / args.repeat * 1000
    print(f"CPU（{args.threads} threads）batch 1、{h} × {w}：encoder 每張 {ms:.0f} ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DenseNet-B encoder 的顯存與速度測試")
    parser.add_argument(
        "--batch-sizes", type=int, nargs="+", default=[4, 8, 16, 24, 32, 48, 64, 96]
    )
    parser.add_argument("--cpu-size", type=int, nargs=2, default=[128, 512], metavar=("H", "W"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repeat", type=int, default=10)
    _bench(parser.parse_args())
