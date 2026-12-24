"""A–C 共用的 beam search；沒有安裝 torch 的環境會 skip。"""

import math
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from src.data.vocab import EOS_ID, SOS_ID, Vocab  # noqa: E402
from src.models.beam_search import beam_search, beam_search_ids  # noqa: E402
from src.models.model_c import TransformerRecognizer  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
SMALL = {"d_model": 32, "nhead": 4, "num_layers": 1, "dim_feedforward": 64, "dropout": 0.0}


@pytest.fixture(scope="module")
def vocab():
    return Vocab.from_file(REPO_ROOT / "vocab.txt")


class TableModel:
    """假模型：依「第幾張圖 + 前綴」查寫死的機率表。

    表裡沒有的前綴用 ``default``（預設產生 ``<eos>``）。

    ``tables[i]`` 是第 i 張圖的表：``{前綴 token tuple: {token: 機率}}``，token 用字串寫。
    encode 把圖的編號放進 memory，用來確認 beam 展開後 memory 仍對應到正確的圖。
    """

    def __init__(self, vocab, tables, default=None):
        self.vocab = vocab
        default = default or {"<eos>": 1.0}
        self.default = {vocab.encode([t])[0]: p for t, p in default.items()}
        self.tables = [
            {
                tuple(vocab.encode(prefix)): {vocab.encode([t])[0]: p for t, p in dist.items()}
                for prefix, dist in table.items()
            }
            for table in tables
        ]
        self.calls = 0

    def encode(self, img, img_mask):
        b = img.shape[0]
        memory = torch.arange(b, dtype=torch.float32).reshape(b, 1, 1)
        return memory, torch.zeros(b, 1, dtype=torch.bool)

    def next_token_logprobs(self, prefix, memory, memory_mask):
        self.calls += 1
        assert prefix.shape[0] == memory.shape[0] == memory_mask.shape[0]
        assert (prefix[:, 0] == SOS_ID).all()
        out = torch.full((prefix.shape[0], len(self.vocab)), float("-inf"))
        for n, row in enumerate(prefix.tolist()):
            table = self.tables[int(memory[n, 0, 0])]
            for token, p in table.get(tuple(row[1:]), self.default).items():
                out[n, token] = math.log(p)
        return out


def greedy(model, img, mask, max_len=200):
    memory, memory_mask = model.encode(img, mask)
    out = []
    for i in range(img.shape[0]):
        seq = torch.tensor([[SOS_ID]])
        for _ in range(max_len):
            nxt = int(
                model.next_token_logprobs(seq, memory[i : i + 1], memory_mask[i : i + 1])[
                    0
                ].argmax()
            )
            seq = torch.cat([seq, torch.tensor([[nxt]])], dim=1)
            if nxt == EOS_ID:
                break
        out.append(" ".join(model.vocab.decode(seq[0, 1:].tolist())))
    return out


# 手寫的是「\times 2」，但 \times 寫得像 x：greedy 第一步選 x 之後就回不去了。
#   greedy：x ^ y <eos>，機率 0.55 × 0.4 × 0.4 = 0.088
#   最佳：  \times 2 <eos>，機率 0.45 × 0.9 = 0.405
TIMES = {
    (): {"x": 0.55, "\\times": 0.45},
    ("x",): {"^": 0.4, "2": 0.35, "y": 0.25},
    ("x", "^"): {"y": 0.4, "2": 0.3, "3": 0.3},
    ("\\times",): {"2": 0.9, "3": 0.1},
}


def one_image():
    return torch.zeros(1, 1, 16, 16), torch.zeros(1, 16, 16, dtype=torch.bool)


def test_beam_finds_sequence_greedy_misses(vocab):
    model = TableModel(vocab, [TIMES])
    img, mask = one_image()
    assert greedy(model, img, mask) == ["x ^ y"]
    assert beam_search(model, img, mask, beam_size=1) == ["x ^ y"]
    for k in (2, 5):
        assert beam_search(model, img, mask, beam_size=k) == ["\\times 2"]


def test_score_is_length_normalized(vocab):
    # 直接結束：log 0.45 ≈ -0.80，總和較高；
    # 「a b」：log(0.55 × 0.7) ≈ -0.95，但 ÷ 3 ≈ -0.32 → 正規化後選「a b」
    table = {(): {"a": 0.55, "<eos>": 0.45}, ("a",): {"b": 0.7, "<eos>": 0.3}}
    model = TableModel(vocab, [table])
    img, mask = one_image()
    memory, memory_mask = model.encode(img, mask)
    ids, score = beam_search_ids(model, memory, memory_mask, beam_size=2)
    assert vocab.decode(ids) == ["a", "b"] and ids[-1] == EOS_ID
    assert score == pytest.approx(math.log(0.55 * 0.7) / 3)
    assert math.log(0.45) > math.log(0.55 * 0.7)


def test_stops_only_when_unfinished_cannot_catch_up(vocab):
    """模型很有把握時，前幾步就會有雜訊候選產生 <eos>；不能因為湊滿 beam_size 條就停。"""
    confident = {
        (): {"x": 0.9, "<eos>": 0.04, "1": 0.03, "2": 0.03},
        ("x",): {"^": 0.9, "<eos>": 0.04, "1": 0.03, "2": 0.03},
        ("x", "^"): {"{": 0.9, "<eos>": 0.04, "1": 0.03, "2": 0.03},
        ("x", "^", "{"): {"2": 0.9, "<eos>": 0.04, "1": 0.03, "}": 0.03},
        ("x", "^", "{", "2"): {"}": 0.9, "<eos>": 0.04, "1": 0.03, "2": 0.03},
    }
    model = TableModel(vocab, [confident])
    img, mask = one_image()
    for k in (1, 3, 5):
        assert beam_search(model, img, mask, beam_size=k) == ["x ^ { 2 }"]


def test_does_not_stop_before_longer_sequence_overtakes(vocab):
    """長度正規化後，平均分數接上有把握的 token 會上升：不能在已完成的候選暫時領先時就停。

    第 2 步：「a <eos>」平均 ln 0.5 ≈ -0.693，「a c」平均 ≈ -0.746（暫時落後）；
    「a c d <eos>」平均 ≈ -0.378，比「a」好。舊版的停止條件在第 2 步就停、回傳「a」。
    """
    table = {
        (): {"a": 0.5, "<eos>": 0.3, "b": 0.2},
        ("a",): {"<eos>": 0.5, "c": 0.45, "2": 0.05},
        ("a", "c"): {"d": 0.99, "<eos>": 0.01},
        ("a", "c", "d"): {"<eos>": 0.99, "e": 0.01},
    }
    model = TableModel(vocab, [table])
    img, mask = one_image()
    memory, memory_mask = model.encode(img, mask)
    for k in (2, 3, 5):
        ids, score = beam_search_ids(model, memory, memory_mask, beam_size=k)
        assert vocab.decode(ids) == ["a", "c", "d"]
        assert score == pytest.approx(math.log(0.5 * 0.45 * 0.99 * 0.99) / 4)
        assert score > math.log(0.5)  # 確實比「a」好


class RandomModel:
    """假模型：每個前綴的下一個 token 分布由前綴決定（固定 seed），只有少數 token 可能出現。"""

    def __init__(self, vocab, seed, n_tokens=4, eos_bias=0.0):
        self.vocab = vocab
        self.seed = seed
        self.n_tokens = n_tokens
        self.eos_bias = eos_bias

    def encode(self, img, img_mask):
        return torch.zeros(img.shape[0], 1, 1), torch.zeros(img.shape[0], 1, dtype=torch.bool)

    def next_token_logprobs(self, prefix, memory, memory_mask):
        out = torch.full((prefix.shape[0], len(self.vocab)), float("-inf"))
        for n, row in enumerate(prefix.tolist()):
            g = torch.Generator().manual_seed(hash((self.seed, *row)) % 2**31)
            tokens = [EOS_ID, *range(4, 4 + self.n_tokens)]
            logits = torch.randn(len(tokens), generator=g) * 2
            logits[0] += self.eos_bias
            out[n, tokens] = torch.log_softmax(logits, dim=0)
        return out


def reference_beam(model, memory, memory_mask, beam_size, max_len):
    """照 HF ``BeamHypotheses``（early_stopping=False、length_penalty=1）逐行改寫的參考實作。"""
    seqs, sums = [[SOS_ID]], [0.0]
    hyps: list[tuple[float, list[int]]] = []
    for step in range(1, max_len + 1):
        logp = model.next_token_logprobs(
            torch.tensor(seqs), memory.expand(len(seqs), -1, -1), memory_mask.expand(len(seqs), -1)
        )
        total = (torch.tensor(sums)[:, None] + logp).flatten()
        top_s, top_i = total.topk(min(2 * beam_size, total.numel()))
        new_seqs, new_sums = [], []
        for rank, (s, idx) in enumerate(zip(top_s.tolist(), top_i.tolist(), strict=True)):
            if s == float("-inf") or len(new_seqs) == beam_size:
                break
            row, tok = divmod(idx, logp.shape[1])
            if tok == EOS_ID:
                if rank < beam_size:  # BeamHypotheses.add：滿了就淘汰最差的
                    hyps.append((s / step, seqs[row][1:] + [EOS_ID]))
                    hyps.sort(key=lambda h: -h[0])
                    del hyps[beam_size:]
            else:
                new_seqs.append(seqs[row] + [tok])
                new_sums.append(s)
        if not new_seqs:
            break
        # BeamHypotheses.is_done
        if len(hyps) >= beam_size and hyps[-1][0] >= top_s.max().item() / step:
            break
        seqs, sums = new_seqs, new_sums
    else:
        if not hyps:
            best = max(range(len(seqs)), key=lambda i: sums[i])
            return seqs[best][1:], sums[best] / (len(seqs[best]) - 1)
    return hyps[0][1], hyps[0][0]


@pytest.mark.parametrize("eos_bias", [-1.0, 0.0, 1.0])
def test_matches_hf_reference_on_random_models(vocab, eos_bias):
    img, mask = one_image()
    for seed in range(60):
        model = RandomModel(vocab, seed, eos_bias=eos_bias)
        memory, memory_mask = model.encode(img, mask)
        for k in (1, 2, 3, 5):
            ids, score = beam_search_ids(model, memory, memory_mask, beam_size=k, max_len=8)
            ref_ids, ref_score = reference_beam(model, memory, memory_mask, k, 8)
            assert (ids, score) == (ref_ids, pytest.approx(ref_score)), (seed, k)


def test_max_len_without_eos_returns_best_unfinished(vocab):
    # 永遠不產生 <eos>：到 max_len 時回傳目前最好的未完成候選
    model = TableModel(vocab, [{}], default={"x": 0.7, "y": 0.3})
    img, mask = one_image()
    memory, memory_mask = model.encode(img, mask)
    ids, score = beam_search_ids(model, memory, memory_mask, beam_size=3, max_len=4)
    assert vocab.decode(ids) == ["x"] * 4 and EOS_ID not in ids
    assert score == pytest.approx(math.log(0.7))
    assert model.calls == 4  # 每一步只呼叫一次（所有候選一起算）


def test_max_len_counts_eos(vocab):
    # 「a b <eos>」需要 3 個 token；max_len=2 時只能回傳未完成的「a b」
    table = {(): {"a": 1.0}, ("a",): {"b": 1.0}}
    model = TableModel(vocab, [table])
    img, mask = one_image()
    assert beam_search(model, img, mask, beam_size=2, max_len=3) == ["a b"]
    memory, memory_mask = model.encode(img, mask)
    ids, _ = beam_search_ids(model, memory, memory_mask, beam_size=2, max_len=3)
    assert ids[-1] == EOS_ID
    ids, _ = beam_search_ids(model, memory, memory_mask, beam_size=2, max_len=2)
    assert ids == vocab.encode(["a", "b"])


def test_batch_keeps_each_image_separate(vocab):
    other = {(): {"1": 0.6, "7": 0.4}, ("1",): {"<eos>": 0.2, "1": 0.8}}
    model = TableModel(vocab, [TIMES, other, TIMES])
    img = torch.zeros(3, 1, 16, 16)
    mask = torch.zeros(3, 16, 16, dtype=torch.bool)
    out = beam_search(model, img, mask, beam_size=3)
    assert out == ["\\times 2", "1 1", "\\times 2"]


def test_invalid_arguments(vocab):
    model = TableModel(vocab, [TIMES])
    img, mask = one_image()
    memory, memory_mask = model.encode(img, mask)
    with pytest.raises(ValueError):
        beam_search_ids(model, memory, memory_mask, beam_size=0)
    with pytest.raises(ValueError):
        beam_search_ids(model, memory, memory_mask, max_len=0)
    with pytest.raises(ValueError):
        beam_search_ids(model, memory.expand(2, -1, -1), memory_mask.expand(2, -1))


# ----------------------------------------------------------------------
# 模型 C 的小模型
# ----------------------------------------------------------------------


@pytest.fixture
def model_c(vocab):
    torch.manual_seed(0)
    return TransformerRecognizer(vocab, **SMALL).eval()


def make_images(widths, height=32):
    torch.manual_seed(1)
    w_max = -(-max(widths) // 16) * 16
    img = torch.zeros(len(widths), 1, height, w_max)
    mask = torch.ones(len(widths), height, w_max, dtype=torch.bool)
    for i, w in enumerate(widths):
        img[i, 0, :, :w] = (torch.rand(height, w) > 0.8).float()
        mask[i, :, :w] = False
    return img, mask


def test_model_c_beam_size_1_matches_greedy(model_c):
    img, mask = make_images([64, 48, 32])
    greedy_out = model_c.generate(img, mask, beam_size=1, max_len=12)
    assert beam_search(model_c, img, mask, beam_size=1, max_len=12) == greedy_out


def test_model_c_generate_uses_beam_search(model_c, vocab):
    img, mask = make_images([64, 40])
    out = model_c.generate(img, mask, beam_size=4, max_len=10)
    assert out == beam_search(model_c, img, mask, beam_size=4, max_len=10)  # 可重現
    assert len(out) == 2
    for s in out:
        tokens = s.split()
        assert len(tokens) <= 10
        assert all(t in vocab and not t.startswith("<") for t in tokens)
    with pytest.raises(ValueError):
        model_c.generate(img, mask, beam_size=0)


@torch.no_grad()
def test_model_c_beam_score_matches_logprobs(model_c):
    """回傳的分數 = 逐步 log-prob 總和 ÷ 長度；這張圖上 beam 找到的序列不比 greedy 差。"""
    img, mask = make_images([64])
    memory, memory_mask = model_c.encode(img, mask)

    def normalized_score(ids):
        seq = torch.tensor([[SOS_ID, *ids]])
        total = 0.0
        for t in range(len(ids)):
            lp = model_c.next_token_logprobs(seq[:, : t + 1], memory, memory_mask)
            total += float(lp[0, ids[t]])
        return total / len(ids)

    greedy_ids, _ = beam_search_ids(model_c, memory, memory_mask, beam_size=1, max_len=15)
    beam_ids, beam_score = beam_search_ids(model_c, memory, memory_mask, beam_size=5, max_len=15)
    assert beam_score == pytest.approx(normalized_score(beam_ids), abs=1e-4)
    assert beam_score >= normalized_score(greedy_ids) - 1e-4
