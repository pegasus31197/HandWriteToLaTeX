"""模型 A（GRU decoder，無 attention）；沒有安裝 torch 的環境會 skip。"""

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402

from src.data.normalize import tokenize  # noqa: E402
from src.data.vocab import EOS_ID, PAD_ID, SOS_ID, UNK_ID, Vocab  # noqa: E402
from src.models.base import Recognizer  # noqa: E402
from src.models.beam_search import beam_search  # noqa: E402
from src.models.model_a import GRURecognizer  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
SMALL = {"embed_dim": 32, "hidden_dim": 32, "num_layers": 1, "dropout": 0.0}


@pytest.fixture(scope="module")
def vocab():
    return Vocab.from_file(REPO_ROOT / "vocab.txt")


@pytest.fixture
def model(vocab):
    torch.manual_seed(0)
    return GRURecognizer(vocab, **SMALL).eval()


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
    assert len(vocab) == 112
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
        base = model.decode(tgt, memory, memory_mask)

        noisy = memory.clone()
        noisy[memory_mask] = torch.randn_like(noisy[memory_mask]) * 100
        assert torch.allclose(base, model.decode(tgt, noisy, memory_mask), atol=1e-5)

        extra_mem = torch.cat([memory, torch.randn(2, 5, memory.shape[-1]) * 100], dim=1)
        extra_mask = torch.cat([memory_mask, torch.ones(2, 5, dtype=torch.bool)], dim=1)
        assert torch.allclose(base, model.decode(tgt, extra_mem, extra_mask), atol=1e-5)


def test_next_token_logprobs(model, vocab):
    img, mask = make_images([64, 48])
    prefix = torch.tensor([[SOS_ID, 5], [SOS_ID, 9]])
    with torch.no_grad():
        memory, memory_mask = model.encode(img, mask)
        lp = model.next_token_logprobs(prefix, memory, memory_mask)
        raw = model(img, mask, prefix)[:, -1].float()
        raw[:, [PAD_ID, SOS_ID, UNK_ID]] = float("-inf")
        expected = F.log_softmax(raw, dim=-1)
    assert lp.shape == (2, len(vocab))
    assert torch.allclose(lp.exp().sum(-1), torch.ones(2), atol=1e-5)
    for banned in (PAD_ID, SOS_ID, UNK_ID):
        assert torch.isneginf(lp[:, banned]).all()
    assert torch.isfinite(lp[:, EOS_ID]).all()
    assert torch.allclose(lp, expected, atol=1e-5)


def test_generate_greedy_respects_max_len(model, vocab):
    img, mask = make_images([64, 48, 32])
    out = model.generate(img, mask, beam_size=1, max_len=7)
    assert len(out) == 3
    for s in out:
        tokens = s.split()
        assert len(tokens) <= 7
        assert all(t in vocab and not t.startswith("<") for t in tokens)


def test_beam1_matches_greedy(model):
    img, mask = make_images([64, 48, 32])
    greedy_out = model.generate(img, mask, beam_size=1, max_len=12)
    assert beam_search(model, img, mask, beam_size=1, max_len=12) == greedy_out


def test_generate_uses_beam_search(model, vocab):
    img, mask = make_images([64, 40])
    out = model.generate(img, mask, beam_size=4, max_len=10)
    assert out == beam_search(model, img, mask, beam_size=4, max_len=10)
    assert len(out) == 2
    for s in out:
        tokens = s.split()
        assert len(tokens) <= 10
        assert all(t in vocab and not t.startswith("<") for t in tokens)
    with pytest.raises(ValueError):
        model.generate(img, mask, beam_size=0)


def test_from_config(vocab):
    m1 = GRURecognizer.from_config({"name": "a", **SMALL}, vocab)
    assert m1.embed_dim == 32 and m1.hidden_dim == 32 and m1.num_layers == 1

    m2 = GRURecognizer.from_config(
        {"name": "a", "embed_dim": 32, "hidden_dim": 48, "num_layers": 2, "dropout": 0.1},
        vocab,
    ).eval()
    img, mask = make_images([64, 48])
    tgt = torch.tensor([[SOS_ID, 5, 6], [SOS_ID, 7, PAD_ID]])
    with torch.no_grad():
        logits = m2(img, mask, tgt)
        out = m2.generate(img, mask, beam_size=1, max_len=5)
    assert logits.shape == (2, 3, len(vocab))
    assert len(out) == 2


def test_default_config_matches_yaml(vocab):
    pytest.importorskip("yaml")
    from src.train.registry import build_model
    from src.train.train import load_config

    base_cfg = load_config(REPO_ROOT / "configs" / "model_a.yaml")
    model = build_model(base_cfg["model"], vocab)
    assert isinstance(model, GRURecognizer)
    assert model.embed_dim == 256 and model.hidden_dim == 256 and model.num_layers == 1

    for name in ("model_a_pt.yaml", "model_a_ft.yaml"):
        cfg = load_config(REPO_ROOT / "configs" / name)
        assert cfg["model"] == base_cfg["model"]


def test_overfits_two_samples(vocab):
    """整條管線（encoder → decoder → loss → generate）能學會兩筆不同的標註。"""
    torch.manual_seed(0)
    model = GRURecognizer(vocab, **SMALL)
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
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
    for _ in range(150):
        logits = model(img, mask, tgt_in)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), tgt_out.reshape(-1), ignore_index=PAD_ID
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    assert model.generate(img, mask, beam_size=1, max_len=20) == labels
    assert model.generate(img, mask, beam_size=5, max_len=20) == labels
