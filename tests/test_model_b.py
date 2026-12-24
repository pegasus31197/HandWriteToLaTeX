"""模型 B 的訓練、attention 與共用 beam search。"""

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from src.data.vocab import EOS_ID, PAD_ID, SOS_ID, UNK_ID, Vocab  # noqa: E402
from src.models.base import Recognizer  # noqa: E402
from src.models.beam_search import beam_search, beam_search_ids  # noqa: E402
from src.models.model_b import _BeamSession  # noqa: E402
from src.train.registry import build_model  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SMALL = {"name": "b", "embed_dim": 32, "hidden_dim": 64, "attn_dim": 32, "dropout": 0.0}


@pytest.fixture
def vocab():
    return Vocab.from_file(ROOT / "vocab.txt")


def samples():
    x = (torch.rand(2, 1, 32, 64) > 0.8).float()
    mask = torch.zeros_like(x[:, 0], dtype=torch.bool)
    mask[1, :, 48:] = True
    x[1, :, :, 48:] = 0
    return x, mask


def test_model_b_configs(vocab):
    yaml = pytest.importorskip("yaml")
    configs = [
        yaml.safe_load((ROOT / f"configs/model_b{s}.yaml").read_text(encoding="utf-8"))
        for s in ("", "_pt", "_ft")
    ]
    base, pt, ft = configs
    assert base["model"] == pt["model"] == ft["model"]
    assert [cfg["train"]["epochs"] for cfg in configs] == [200, 20, 100]
    assert ft["train"]["init_from"] == "runs/b_pt/last.pt"
    model = build_model(base["model"], vocab)
    assert isinstance(model, Recognizer)
    assert model.gru.hidden_size == model.embedding.embedding_dim == 256


def test_model_b_forward_and_attention(vocab):
    torch.manual_seed(0)
    model = build_model(SMALL, vocab)
    x, mask = samples()
    t = torch.tensor([[SOS_ID, 4, 5], [SOS_ID, 6, 7]])
    y = model(x, mask, t)
    assert y.shape == (2, 3, len(vocab))
    y.square().mean().backward()
    assert model.cover.weight.grad.abs().sum() > 0
    model.eval()
    with torch.no_grad():
        mem, pad = model.encode(x, mask)
        logits = model(x, mask, t)
        extra = torch.full((2, 2), PAD_ID)
        torch.testing.assert_close(logits, model(x, mask, torch.cat((t, extra), 1))[:, :3])
        changed = mem.clone()
        changed[pad] = 100
        torch.testing.assert_close(model.decode(t, changed, pad), logits)
        lp = model.next_token_logprobs(t, mem, pad)
        expected = logits[:, -1].clone()
        expected[:, [PAD_ID, SOS_ID, UNK_ID]] = -torch.inf
        torch.testing.assert_close(lp, expected.log_softmax(1))
        text, maps = model.generate_with_attention(x, mask, 4)
        assert text == model.generate(x, mask, 1, 4)
        assert text == beam_search(model, x, mask, beam_size=1, max_len=4)
        assert all(len(s.split()) <= 4 for s in text)
        assert maps[1].shape[1:] == (2, 4) and maps[1][:, :, 3:].count_nonzero() == 0
        for a in maps:
            torch.testing.assert_close(a.sum((1, 2)), torch.ones(len(a)))


def test_model_b_overfits_with_greedy_and_beam(vocab):
    torch.manual_seed(42)
    model = build_model(SMALL, vocab)
    # 僅在兩筆的測試內關閉 dropout，包含 encoder，讓 BatchNorm 統計量穩定。
    for layer in model.modules():
        if isinstance(layer, torch.nn.Dropout):
            layer.p = 0.0
    x, mask = samples()
    labels = ["x + 2", "y - 3"]
    seq = torch.tensor([[SOS_ID, *vocab.encode(s.split()), EOS_ID] for s in labels])
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    for _ in range(120):
        logits = model(x, mask, seq[:, :-1])
        loss = torch.nn.functional.cross_entropy(logits.transpose(1, 2), seq[:, 1:])
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    for beam in (1, 5):
        assert model.generate(x, mask, beam_size=beam, max_len=8) == labels


@torch.no_grad()
def test_model_b_decode_keeps_original_grid(vocab):
    torch.manual_seed(0)
    model = build_model(SMALL, vocab).eval()
    x, mask = samples()
    t = torch.tensor([[SOS_ID, 4, 5], [SOS_ID, 6, 7]])
    mem, pad = model.encode(x, mask)
    expected = model.decode(t, mem, pad)
    # 2×4 和 4×2 的格數相同，但 coverage 的鄰居不同。
    model.encode(x.transpose(-1, -2), mask.transpose(-1, -2))
    torch.testing.assert_close(model.decode(t, mem, pad), expected, rtol=0, atol=0)
    model.encode(x[..., :32], mask[..., :32])
    torch.testing.assert_close(model.decode(t, mem, pad), expected, rtol=0, atol=0)


def test_attention_viz_uses_ema_and_val_root(vocab, tmp_path):
    from scripts.prepare_crohme import main as prepare
    from src.eval.attention_viz import render
    from src.train import checkpoint
    from tests.conftest import make_inkml

    for i in range(20):
        make_inkml(tmp_path / "raw" / "train" / f"t{i:02d}.inkml", truth=f"x^{i}")
    make_inkml(tmp_path / "raw" / "test" / "e0.inkml", truth="x")
    processed = tmp_path / "processed"
    raw = ["--train", str(tmp_path / "raw" / "train"), "--test", str(tmp_path / "raw" / "test")]
    assert prepare([*raw, "--out", str(processed)]) == 0
    # 預訓練的 last.pt：data.root 沒有 val、val 在 val_root；"model" 故意放空，載入它就會失敗。
    data = {"root": str(tmp_path / "no_val_here"), "val_root": str(processed)}
    state = build_model(SMALL, vocab).state_dict()
    ckpt = tmp_path / "last.pt"
    checkpoint.save(
        {"model": {}, "ema": state, "config": {"model": SMALL, "data": data}, "epoch": 1}, ckpt
    )
    out = tmp_path / "attention.png"
    render(ckpt, out)
    assert out.stat().st_size > 0
    render(ckpt, out, split="train", data_root=processed)
    data = {"root": str(processed), "val_root": str(tmp_path / "missing")}
    checkpoint.save(
        {"model": {}, "ema": state, "config": {"model": SMALL, "data": data}, "epoch": 1}, ckpt
    )
    render(ckpt, out, split="train")
    render(ckpt, out, split="val", data_root=processed)


@torch.no_grad()
def test_model_b_cached_beam_steps_match_full_decode(vocab):
    torch.manual_seed(0)
    model = build_model(SMALL, vocab).eval()
    x, mask = samples()
    session = _BeamSession(model)
    for i in range(2):  # 同一個 session 換下一張圖
        mem, pad = model.encode(x[i : i + 1], mask[i : i + 1])
        seqs = torch.full((3, 1), SOS_ID)
        for _ in range(6):
            n = len(seqs)
            args = (mem.expand(n, *mem.shape[1:]), pad.expand(n, *pad.shape[1:]))
            full = model._allowed(model.decode(seqs, *args)[:, -1]).log_softmax(1)
            torch.testing.assert_close(session.next_token_logprobs(seqs, *args), full)
            # 像 beam search 一樣重排、複製父節點，再接 1 個 token
            seqs = torch.cat([seqs[torch.tensor([2, 0, 0])], torch.randint(4, 20, (3, 1))], 1)


def test_model_b_generate_is_incremental_and_leaves_no_state(vocab, monkeypatch):
    torch.manual_seed(1)
    model = build_model(SMALL, vocab).eval()
    x, mask = samples()
    expected = beam_search(model, x, mask, beam_size=3, max_len=8)  # 不快取的完整 decode
    before, step, calls = set(vars(model)), model._step, []
    monkeypatch.setattr(model, "_step", lambda *a: calls.append(1) or step(*a))
    assert model.generate(x, mask, beam_size=3, max_len=8) == expected
    assert len(calls) <= 2 * 8  # 2 張圖、每張最多 8 步，每步只算 1 次
    monkeypatch.undo()
    assert set(vars(model)) == before


def test_model_b_beam_search_ids_with_reused_buffer(vocab):
    # 同一塊記憶體換成下一張圖（位址、形狀、dtype 都不變），不能沿用上一張圖的狀態
    torch.manual_seed(1)
    model = build_model(SMALL, vocab).eval()
    with torch.no_grad():
        mem, pad = model.encode(*samples())
        for target in (model, _BeamSession(model)):
            m, p = mem[:1].clone(), pad[:1].clone()
            beam_search_ids(target, m, p, beam_size=5, max_len=8)
            m.copy_(mem[1:2])
            p.copy_(pad[1:2])
            actual, score = beam_search_ids(target, m, p, beam_size=5, max_len=8)
            expected, ref = beam_search_ids(model, m.clone(), p.clone(), beam_size=5, max_len=8)
            assert actual == expected
            assert score == pytest.approx(ref, abs=1e-5)
