"""DenseNet-B encoder；沒有安裝 torch 的環境會 skip。"""

import pytest

torch = pytest.importorskip("torch")

from src.models.encoder import DenseNetEncoder, downsample_mask  # noqa: E402


@pytest.fixture(scope="module")
def encoder():
    torch.manual_seed(0)
    return DenseNetEncoder().eval()


def make_batch(sizes, canvas):
    """依 (h, w) 產生影像與 mask，補到 canvas 大小；有效區放隨機筆畫。"""
    h_max, w_max = canvas
    img = torch.zeros(len(sizes), 1, h_max, w_max)
    mask = torch.ones(len(sizes), h_max, w_max, dtype=torch.bool)
    for i, (h, w) in enumerate(sizes):
        img[i, 0, :h, :w] = (torch.rand(h, w) > 0.8).float()
        mask[i, :h, :w] = False
    return img, mask


def test_default_channels_follow_wap():
    assert DenseNetEncoder().out_channels == 684  # 48 → 432 → 216 → 600 → 300 → 684


def test_custom_channels():
    enc = DenseNetEncoder(growth_rate=12, num_layers=4, init_channels=16)
    # 16 + 48 = 64 → 32 → 80 → 40 → 88
    assert enc.out_channels == 88


def test_output_shape(encoder):
    img, mask = make_batch([(32, 64), (32, 48)], (32, 64))
    with torch.no_grad():
        feat, out_mask = encoder(img, mask)
    assert feat.shape == (2, 684, 2, 4)
    assert feat.dtype == torch.float32
    assert out_mask.shape == (2, 2, 4) and out_mask.dtype == torch.bool


def test_pads_sizes_that_are_not_multiples_of_16(encoder):
    img, mask = make_batch([(116, 200)], (116, 200))
    with torch.no_grad():
        feat, out_mask = encoder(img, mask)
    assert feat.shape[-2:] == out_mask.shape[-2:] == (8, 13)  # ceil(116/16), ceil(200/16)
    assert not out_mask[0, :, :13].any()  # 原影像涵蓋的格子都有效


def test_mask_rule_any_valid_pixel_counts():
    mask = torch.ones(2, 32, 64, dtype=torch.bool)
    mask[0, :20, :40] = False  # 高 20 → 2 格；寬 40 → 3 格
    mask[1, :1, :1] = False  # 只有一個有效像素
    out = downsample_mask(mask)
    expected0 = torch.ones(2, 4, dtype=torch.bool)
    expected0[:2, :3] = False
    assert torch.equal(out[0], expected0)
    assert out[1].sum() == 2 * 4 - 1 and not out[1, 0, 0]


def test_mask_all_valid():
    assert not downsample_mask(torch.zeros(1, 48, 80, dtype=torch.bool)).any()


def test_batch_independent_in_eval(encoder):
    img, mask = make_batch([(32, 64), (32, 40), (16, 32)], (32, 64))
    with torch.no_grad():
        feat, out_mask = encoder(img, mask)
        for i in range(3):
            alone, alone_mask = encoder(img[i : i + 1], mask[i : i + 1])
            assert torch.allclose(feat[i], alone[0], atol=1e-5)
            assert torch.equal(out_mask[i], alone_mask[0])


def test_eval_is_deterministic_and_train_uses_dropout():
    torch.manual_seed(0)
    enc = DenseNetEncoder()
    img, mask = make_batch([(32, 64)] * 2, (32, 64))
    enc.eval()
    with torch.no_grad():
        assert torch.equal(enc(img, mask)[0], enc(img, mask)[0])
    enc.train()
    with torch.no_grad():
        assert not torch.equal(enc(img, mask)[0], enc(img, mask)[0])


def test_gradients_reach_first_layer():
    enc = DenseNetEncoder(growth_rate=12, num_layers=2)
    img, mask = make_batch([(32, 32)] * 2, (32, 32))
    feat, _ = enc(img, mask)
    feat.mean().backward()
    assert enc.conv0.weight.grad is not None and enc.conv0.weight.grad.abs().sum() > 0


@pytest.mark.parametrize(
    ("img_shape", "mask_shape", "dtype"),
    [
        ((2, 3, 32, 32), (2, 32, 32), torch.bool),  # 不是單 channel
        ((2, 1, 32, 32), (2, 32, 16), torch.bool),  # mask 形狀不符
        ((2, 1, 32, 32), (2, 32, 32), torch.float32),  # mask 不是 bool
    ],
)
def test_rejects_bad_inputs(encoder, img_shape, mask_shape, dtype):
    with pytest.raises(ValueError):
        encoder(torch.zeros(img_shape), torch.zeros(mask_shape, dtype=dtype))


def test_works_with_collate_output(encoder):
    from src.data.dataset import collate

    batch = [
        {"id": "a", "latex": "x", "img": torch.rand(1, 116, 300)},
        {"id": "b", "latex": "y", "img": torch.rand(1, 100, 1024)},
    ]
    out = collate(batch)
    with torch.no_grad():
        feat, mask = encoder(out["img"], out["img_mask"])
    assert feat.shape == (2, 684, 8, 64)
    assert not mask[0, :, : -(-300 // 16)].any() and mask[0, :, -(-300 // 16) :].all()
    assert not mask[1, :7].any() and mask[1, 7].all()
