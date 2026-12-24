"""attention 熱力圖（src/eval/attention_maps.py、src/demo/heatmap.py）。"""

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from src.data.dataset import collate, image_to_tensor  # noqa: E402
from src.data.normalize import tokenize  # noqa: E402
from src.data.vocab import Vocab  # noqa: E402
from src.demo.heatmap import NO_ATTENTION, NO_SYMBOLS, REPLAYED, heatmap_value  # noqa: E402
from src.eval.attention_maps import (  # noqa: E402
    AttentionMaps,
    attention_maps,
    overlay,
    token_spans,
)
from src.train.registry import build_model  # noqa: E402

VOCAB = Vocab.from_file(Path(__file__).resolve().parents[1] / "vocab.txt")
SMALL = {
    "a": {"embed_dim": 16, "hidden_dim": 16},
    "b": {"embed_dim": 16, "hidden_dim": 16, "attn_dim": 16},
    "c": {"d_model": 16, "nhead": 2, "num_layers": 2, "dim_feedforward": 32},
}
TOKENS = tokenize(r"\frac { x } { 2 } + y")


@pytest.fixture
def img() -> Image.Image:
    im = Image.new("L", (150, 50))  # 寬、高都不是 16 的倍數
    ImageDraw.Draw(im).line([(10, 25), (140, 25)], fill=255, width=3)
    return im


def small(name: str):
    torch.manual_seed(0)
    return build_model({"name": name, **SMALL[name]}, VOCAB).eval()


def tiny_d(image_mode: str = "pad"):
    pytest.importorskip("transformers")  # 只有模型 D 需要
    from tests.test_model_d import tiny_model

    return tiny_model(image_mode=image_mode).eval()


def batch_of(img):
    b = collate([{"id": "", "latex": "", "img": image_to_tensor(img)}])
    return b["img"], b["img_mask"]


@pytest.mark.parametrize("name", ["b", "c"])
def test_one_normalized_map_per_token_on_the_padded_grid(name, img):
    maps = attention_maps(small(name), img, TOKENS)
    assert maps.weights.shape == (len(TOKENS), 4, 10)  # 50 × 150 → 補到 64 × 160
    assert maps.extent == (0, 0, 160, 64)
    torch.testing.assert_close(maps.weights.sum((1, 2)), torch.ones(len(TOKENS)))


def test_model_b_matches_its_own_greedy_attention(img):
    model = small("b")
    (text,), (expected,) = model.generate_with_attention(*batch_of(img), max_len=6)
    tokens = text.split()
    maps = attention_maps(model, img, tokens)
    torch.testing.assert_close(maps.weights, expected[: len(tokens)])


def test_model_c_matches_the_attention_used_by_decode(img):
    """自己走的 decoder 要和模型真正用的 decode 一致。"""
    model = small("c")
    seen = []
    attn = model.decoder.layers[-1].multihead_attn
    attn.register_forward_pre_hook(
        lambda m, args, kw: (args, {**kw, "need_weights": True}), with_kwargs=True
    )
    attn.register_forward_hook(lambda m, args, out: seen.append(out[1]))
    x, mask = batch_of(img)
    with torch.no_grad():
        model(x, mask, torch.tensor([[1, *VOCAB.encode(TOKENS[:-1])]]))
    expected = seen.pop()[0].reshape(len(TOKENS), 4, 10)
    torch.testing.assert_close(attention_maps(model, img, TOKENS).weights, expected)


def test_model_a_has_no_attention(img):
    model = small("a")
    assert attention_maps(model, img, TOKENS) is None
    v = json.loads(heatmap_value(model, img, TOKENS, seq=3))
    assert v == {"note": NO_ATTENTION, "items": [], "seq": 3}


@pytest.mark.parametrize("mode, extent", [("resize", (0, 0, 150, 50)), ("pad", (0, -50, 150, 100))])
def test_model_d_maps(mode, extent, img):
    maps = attention_maps(tiny_d(mode), img, TOKENS)
    assert maps.weights.shape == (len(TOKENS), 4, 4)  # 32 px 影像、8 px patch，已去掉 [CLS]
    assert maps.extent == extent
    torch.testing.assert_close(maps.weights.sum((1, 2)), torch.ones(len(TOKENS)))


def d_attention(model, img, tgt_in):
    """直接問模型：讀入 ``tgt_in`` 時每個 piece 的 attention（最後一個是 </s>，去掉）。"""
    pixels = model.transform(img).unsqueeze(0)
    with torch.no_grad():
        out = model.model(
            encoder_outputs=(model.model.encoder(pixel_values=pixels).last_hidden_state,),
            decoder_input_ids=tgt_in,
            output_attentions=True,
        )
    pieces = out.cross_attentions[-1][0].mean(0)[:, 1:]  # 去掉 [CLS]
    pieces = pieces / pieces.sum(1, keepdim=True)
    return pieces[:-1].reshape(-1, 4, 4)


def d_pieces(model, img, text: str):
    """用訓練時的 ``tgt_in`` 算參考值；測試用 tokenizer 一個字元一個 piece。"""
    from src.models.model_d import collate_d

    batch = collate_d([{"id": "", "latex": text, "img": model.transform(img)}], model.tokenizer)
    pieces = d_attention(model, img, batch["tgt_in"])
    assert len(pieces) == len(text)
    return pieces


def d_ids(model, text: str) -> list[int]:
    return model.tokenizer(text, add_special_tokens=False)["input_ids"]


def test_model_d_matches_the_attention_of_its_training_input(img):
    model = tiny_d()
    latex = r"\frac{x}{2}+y"
    pieces = d_pieces(model, img, latex)
    expected = torch.cat([pieces[:5].mean(0, keepdim=True), pieces[5:]])  # \frac 是 5 個 piece
    replayed = attention_maps(model, img, TOKENS)
    exact = attention_maps(model, img, TOKENS, d_ids(model, latex))
    assert replayed.replayed and not exact.replayed
    torch.testing.assert_close(replayed.weights, expected)
    torch.testing.assert_close(exact.weights, expected)


def test_model_d_uses_the_generated_ids_when_normalize_adds_braces(img):
    """模型生成 ``x^2+y``、畫面顯示 ``x^{2}+y``：要用原始序列，補上的括號沒有熱力圖。"""
    model = tiny_d()
    tokens = tokenize("x^{2}+y")
    maps = attention_maps(model, img, tokens, d_ids(model, "x^2+y"))
    assert not maps.replayed
    shown = [i for i, t in enumerate(tokens) if t not in "{}"]
    torch.testing.assert_close(maps.weights[shown], d_pieces(model, img, "x^2+y"))
    assert maps.weights[[2, 4]].count_nonzero() == 0
    note = json.loads(heatmap_value(model, img, tokens, d_ids(model, "x^2+y")))["note"]
    assert REPLAYED not in note


def test_model_d_ignores_special_tokens_inside_a_symbol(img):
    """``<unk>`` 解碼後沒有文字：夾在 ``\\frac`` 中間時不能算進平均。"""
    model = tiny_d()
    ids = d_ids(model, r"\frac{x}{2}")
    ids.insert(3, 3)  # \fr <unk> ac
    maps = attention_maps(model, img, tokenize(r"\frac{x}{2}"), ids)
    assert not maps.replayed
    pieces = d_attention(model, img, torch.tensor([[2, *ids]]))
    torch.testing.assert_close(maps.weights[0], pieces[[0, 1, 2, 4, 5]].mean(0))


def test_model_d_says_so_when_the_answer_cannot_be_aligned(img):
    """``x^2_i`` 正規化後上下標對調，對不回原始序列：改用答案重播，並在畫面註明。"""
    model = tiny_d()
    tokens = tokenize("x_{i}^{2}")
    maps = attention_maps(model, img, tokens, d_ids(model, "x^2_i"))
    assert maps.replayed
    torch.testing.assert_close(maps.weights, d_pieces(model, img, "x_{i}^{2}"))
    note = json.loads(heatmap_value(model, img, tokens, d_ids(model, "x^2_i")))["note"]
    assert REPLAYED in note


def test_model_d_rejects_tokens_in_another_order(img):
    """normalize 會把 ``_`` 排到 ``^`` 前面：數量相同但順序不同，不能靜靜地對錯符號。"""
    with pytest.raises(ValueError):
        attention_maps(tiny_d(), img, tokenize("x^{2}_{i}"))


def test_model_d_offsets_with_sentencepiece_style_tokenizer(img):
    """真正的 TrOCR tokenizer 會加 ``▁``，一個 piece 可能橫跨多個 LaTeX token。"""
    model = tiny_d()
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    pieces = ["▁\\", "alpha", "▁x", "^{", "2}", "▁", "x", "2", "+", "▁<", "^", "{", "}"]
    vocab = [("<s>", 0.0), ("<pad>", 0.0), ("</s>", 0.0), ("<unk>", 0.0)]
    tok = Tokenizer(models.Unigram(vocab + [(p, -1.0) for p in pieces], unk_id=3))
    tok.pre_tokenizer, tok.decoder = pre_tokenizers.Metaspace(), decoders.Metaspace()
    model.tokenizer = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>")
    tokens = tokenize(r"\alpha x ^ { 2 } + x")
    enc = model.tokenizer(r"\alpha x^{2}+x", return_offsets_mapping=True)
    assert len(enc["input_ids"]) == 7  # ▁\ alpha ▁x ^{ 2} + x
    maps = attention_maps(model, img, tokens)
    w = maps.weights
    torch.testing.assert_close(w.sum((1, 2)), torch.ones(len(tokens)))
    torch.testing.assert_close(w[2], w[3])  # ^ 和 { 來自同一個 piece
    torch.testing.assert_close(w[4], w[5])  # 2 和 }
    assert not torch.allclose(w[3], w[4])
    ids = enc["input_ids"]  # 由 id 還原的 piece 位置要和 tokenizer 的 offset 一致
    exact = attention_maps(model, img, tokens, ids)
    assert not exact.replayed
    torch.testing.assert_close(exact.weights, w)


@pytest.mark.parametrize("make", [lambda: small("b"), lambda: small("c"), tiny_d])
def test_empty_prediction(make, img):
    model = make()
    assert len(attention_maps(model, img, []).weights) == 0
    for tokens in ([], ["{", "}"]):
        v = json.loads(heatmap_value(model, img, tokens))
        assert v["note"] == NO_SYMBOLS and v["items"] == []


def test_token_spans():
    assert token_spans(r"\alpha b^{2}", ["\\alpha", "b", "^", "{", "2", "}"])[:3] == [
        (0, 6),
        (7, 8),
        (8, 9),
    ]
    with pytest.raises(ValueError):
        token_spans("xyz", ["x", "z"])


def hottest(maps: AttentionMaps, size: tuple[int, int]) -> tuple[int, int]:
    red = np.asarray(overlay(Image.new("L", size), maps, 0))[..., 0]
    ys, xs = np.nonzero(red == red.max())
    return round(xs.mean()), round(ys.mean())


def test_overlay_puts_the_heat_where_the_cell_is():
    w = torch.zeros(1, 4, 10)
    w[0, 1, 6] = 1.0  # 第 6 欄、第 1 列：中心在 (104, 24)
    x, y = hottest(AttentionMaps(w, (0, 0, 160, 64)), (150, 50))
    assert abs(x - 104) <= 1 and abs(y - 24) <= 1
    w = torch.zeros(1, 3, 3)
    w[0, 1, 2] = 1.0  # pad 模式：150 × 150 的正方形，影像在中間 50 列
    x, y = hottest(AttentionMaps(w, (0, -50, 150, 100)), (150, 50))
    assert x >= 124 and abs(y - 25) <= 1


def test_heatmap_value_skips_braces(img):
    v = json.loads(heatmap_value(small("c"), img, TOKENS))
    assert [i["title"] for i in v["items"]] == ["\\frac", "x", "2", "+", "y"]
    assert all(i["src"].startswith("data:image/jpeg;base64,") for i in v["items"])


def test_heatmap_value_reports_errors(img):
    v = json.loads(heatmap_value(tiny_d(), img, ["x", "^", "2"]))  # 沒 normalize
    assert v["items"] == [] and "熱力圖產生失敗" in v["note"]
