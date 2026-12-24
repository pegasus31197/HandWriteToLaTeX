"""模型 C（Transformer decoder）；沒有安裝 torch 的環境會 skip。"""

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from src.data.normalize import tokenize  # noqa: E402
from src.data.vocab import EOS_ID, PAD_ID, SOS_ID, UNK_ID, Vocab  # noqa: E402
from src.models.base import Recognizer  # noqa: E402
from src.models.model_c import (  # noqa: E402
    TransformerRecognizer,
    sine_encoding_1d,
    sine_encoding_2d,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SMALL = {"d_model": 32, "nhead": 4, "num_layers": 1, "dim_feedforward": 64, "dropout": 0.0}


@pytest.fixture(scope="module")
def vocab():
    return Vocab.from_file(REPO_ROOT / "vocab.txt")


@pytest.fixture
def model(vocab):
    torch.manual_seed(0)
    return TransformerRecognizer(vocab, **SMALL).eval()


def make_images(widths, height=32):
    w_max = -(-max(widths) // 16) * 16
    img = torch.zeros(len(widths), 1, height, w_max)
    mask = torch.ones(len(widths), height, w_max, dtype=torch.bool)
    for i, w in enumerate(widths):
        img[i, 0, :, :w] = (torch.rand(height, w) > 0.8).float()
        mask[i, :, :w] = False
    return img, mask


def test_is_recognizer(model):
    assert isinstance(model, Recognizer)


def test_forward_shape(model, vocab):
    img, mask = make_images([64, 40])
    tgt = torch.tensor([[SOS_ID, 5, 6, 7], [SOS_ID, 8, PAD_ID, PAD_ID]])
    logits = model(img, mask, tgt)
    assert logits.shape == (2, 4, len(vocab))
    assert torch.isfinite(logits).all()


def test_causal_future_tokens_do_not_leak(model):
    img, mask = make_images([64])
    a = torch.tensor([[SOS_ID, 5, 6, 7, 8]])
    b = a.clone()
    b[0, 3:] = torch.tensor([20, 21])
    with torch.no_grad():
        la, lb = model(img, mask, a), model(img, mask, b)
    assert torch.allclose(la[:, :3], lb[:, :3], atol=1e-5)
    assert not torch.allclose(la[:, 3:], lb[:, 3:])


def test_target_padding_does_not_change_real_positions(model):
    img, mask = make_images([64])
    short = torch.tensor([[SOS_ID, 5, 6]])
    padded = torch.tensor([[SOS_ID, 5, 6, PAD_ID, PAD_ID]])
    with torch.no_grad():
        assert torch.allclose(model(img, mask, short), model(img, mask, padded)[:, :3], atol=1e-5)


def test_memory_padding_is_ignored(model):
    img, mask = make_images([64, 32])
    tgt = torch.tensor([[SOS_ID, 5, 6]] * 2)
    with torch.no_grad():
        memory, memory_mask = model.encode(img, mask)
        assert memory_mask[1].any() and not memory_mask[0].any()
        noisy = memory.clone()
        noisy[memory_mask] = torch.randn_like(noisy[memory_mask]) * 100
        assert torch.allclose(
            model.decode(tgt, memory, memory_mask), model.decode(tgt, noisy, memory_mask), atol=1e-5
        )


def test_next_token_logprobs(model, vocab):
    img, mask = make_images([64, 48])
    with torch.no_grad():
        memory, memory_mask = model.encode(img, mask)
        lp = model.next_token_logprobs(
            torch.tensor([[SOS_ID, 5], [SOS_ID, 9]]), memory, memory_mask
        )
    assert lp.shape == (2, len(vocab))
    assert torch.allclose(lp.exp().sum(-1), torch.ones(2), atol=1e-5)
    for banned in (PAD_ID, SOS_ID, UNK_ID):
        assert torch.isinf(lp[:, banned]).all()
    assert torch.isfinite(lp[:, EOS_ID]).all()


def test_generate_greedy_respects_max_len(model, vocab):
    img, mask = make_images([64, 48, 32])
    out = model.generate(img, mask, beam_size=1, max_len=7)
    assert len(out) == 3
    for s in out:
        tokens = s.split()
        assert len(tokens) <= 7
        assert all(t in vocab and not t.startswith("<") for t in tokens)


def test_from_config(vocab):
    model = TransformerRecognizer.from_config({"name": "c", **SMALL}, vocab)
    assert model.d_model == 32 and len(model.decoder.layers) == 1


def test_default_config_matches_yaml(vocab):
    yaml = pytest.importorskip("yaml")
    cfg = yaml.safe_load((REPO_ROOT / "configs" / "model_c.yaml").read_text(encoding="utf-8"))
    model = TransformerRecognizer.from_config(cfg["model"], vocab)
    assert model.d_model == 256 and len(model.decoder.layers) == 3


def test_sine_encodings():
    pe = sine_encoding_1d(torch.arange(5), 8)
    assert pe.shape == (5, 8)
    assert torch.allclose(pe[0, 0::2], torch.zeros(4)) and torch.allclose(
        pe[0, 1::2], torch.ones(4)
    )
    pe2 = sine_encoding_2d(2, 3, 8)
    assert pe2.shape == (6, 8)
    # 同一列的 y 部分相同，同一行的 x 部分相同
    assert torch.equal(pe2[0, :4], pe2[2, :4]) and torch.equal(pe2[0, 4:], pe2[3, 4:])
    with pytest.raises(ValueError):
        sine_encoding_2d(2, 2, 6)


def test_image_signal_not_drowned_at_init(vocab):
    """預設設定（d_model 256）剛初始化時，換一張影像就要明顯改變輸出。

    防止 token embedding 蓋過影像訊號：舊版「embedding × sqrt(d_model)」在這裡只有約 0.002，
    64 筆真資料 240 步都還在當語言模型；改成 embedding → LayerNorm 後約 0.015–0.02。
    """
    torch.manual_seed(0)
    model = TransformerRecognizer(vocab).eval()
    img = (torch.rand(2, 1, 32, 64) > 0.8).float()
    mask = torch.zeros(2, 32, 64, dtype=torch.bool)
    tgt = torch.cat([torch.tensor([[SOS_ID]]), torch.randint(4, len(vocab), (1, 9))], 1)
    with torch.no_grad():
        logits = model(img, mask, tgt.expand(2, -1))
    assert (logits[0] - logits[1]).std() / logits[0].std() > 0.007


def test_overfits_two_samples(vocab):
    """整條管線（encoder → decoder → loss → generate）能學會兩筆不同的標註。"""
    torch.manual_seed(0)
    model = TransformerRecognizer(vocab, **SMALL)
    img, mask = make_images([64, 48])
    labels = ["x ^ { 2 }", "\\frac { a } { b }"]
    seqs = [vocab.encode(tokenize(s.replace(" ", ""))) for s in labels]
    t = max(len(s) for s in seqs) + 1
    tgt_in = torch.full((2, t), PAD_ID)
    tgt_out = torch.full((2, t), PAD_ID)
    for i, s in enumerate(seqs):
        tgt_in[i, : len(s) + 1] = torch.tensor([SOS_ID, *s])
        tgt_out[i, : len(s) + 1] = torch.tensor([*s, EOS_ID])
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    model.train()
    for _ in range(100):  # 實測 30–50 步就全對
        logits = model(img, mask, tgt_in)
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), tgt_out.reshape(-1), ignore_index=PAD_ID
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    assert model.generate(img, mask, beam_size=1, max_len=20) == labels
    assert model.generate(img, mask, beam_size=5, max_len=20) == labels
