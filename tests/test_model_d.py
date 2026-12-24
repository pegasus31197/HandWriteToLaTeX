"""模型 D（src/models/model_d.py、src/train/train_d.py）。

用極小的隨機 VisionEncoderDecoderModel 與字元級 tokenizer，不必下載預訓練權重。
"""

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("yaml")
pytest.importorskip("tensorboard")

import yaml  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from scripts.prepare_crohme import main as prepare  # noqa: E402
from src.data.normalize import normalize, tokenize  # noqa: E402
from src.models.model_d import (  # noqa: E402
    DECODER_START_ID,
    LABEL_PAD_ID,
    TROCR_EOS_ID,
    TROCR_PAD_ID,
    TrOCRRecognizer,
    collate_d,
    encode_targets,
    to_pixels,
)
from src.train import checkpoint  # noqa: E402
from src.train.train_d import load_config, load_recognizer, train  # noqa: E402
from tests.conftest import make_inkml  # noqa: E402

IMAGE = 32
CHARS = list("0123456789abcdefghijklmnopqrstuvwxyz+-=^_{}()\\")


def tiny_tokenizer():
    """id 0–3 與 XLM-R 相同（<s> <pad> </s> <unk>），其餘每個字元一個 token。"""
    from tokenizers import Tokenizer, decoders, models, processors
    from transformers import PreTrainedTokenizerFast

    vocab = {"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3}
    for c in CHARS:
        vocab[c] = len(vocab)
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token="<unk>"))
    tok.decoder = decoders.Fuse()
    tok.post_processor = processors.TemplateProcessing(
        single="<s> $A </s>", special_tokens=[("<s>", 0), ("</s>", 2)]
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=tok,
        bos_token="<s>",
        eos_token="</s>",
        pad_token="<pad>",
        unk_token="<unk>",
    )


def tiny_model(dropout: float = 0.0, image_mode: str = "pad") -> TrOCRRecognizer:
    from transformers import (
        TrOCRConfig,
        VisionEncoderDecoderConfig,
        VisionEncoderDecoderModel,
        ViTConfig,
    )

    tok = tiny_tokenizer()
    enc = ViTConfig(
        image_size=IMAGE,
        patch_size=8,
        num_channels=3,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
        hidden_dropout_prob=dropout,
        attention_probs_dropout_prob=dropout,
    )
    dec = TrOCRConfig(
        vocab_size=len(tok),
        d_model=32,
        decoder_layers=1,
        decoder_attention_heads=2,
        decoder_ffn_dim=64,
        max_position_embeddings=64,
        dropout=dropout,
        attention_dropout=dropout,
        activation_dropout=dropout,
        decoder_layerdrop=0.0,
        pad_token_id=TROCR_PAD_ID,
        bos_token_id=0,
        eos_token_id=TROCR_EOS_ID,
        decoder_start_token_id=DECODER_START_ID,
    )
    cfg = VisionEncoderDecoderConfig.from_encoder_decoder_configs(enc, dec)
    torch.manual_seed(0)
    return TrOCRRecognizer(VisionEncoderDecoderModel(cfg), tok, image_mode)


def black_bg_image(width: int, height: int) -> Image.Image:
    """data/processed 格式：黑底白字。"""
    img = Image.new("L", (width, height), 0)
    ImageDraw.Draw(img).line([(2, height // 2), (width - 3, height // 2)], fill=255, width=3)
    return img


def test_to_pixels_inverts_and_normalizes():
    t = to_pixels(black_bg_image(40, 40), "resize", size=IMAGE)
    assert t.shape == (3, IMAGE, IMAGE)
    assert torch.equal(t[0], t[1]) and torch.equal(t[1], t[2])
    assert t[0, 0, 0].item() == pytest.approx(1.0)  # 背景反相成白色 → 正規化後 +1
    assert t[0, IMAGE // 2, IMAGE // 2].item() < -0.9  # 白色筆畫反相成黑色 → 接近 -1


def test_to_pixels_pad_keeps_aspect_ratio():
    wide = black_bg_image(200, 20)
    padded = to_pixels(wide, "pad", size=IMAGE)
    resized = to_pixels(wide, "resize", size=IMAGE)
    assert padded[0, :8].min().item() == pytest.approx(1.0)  # 上方是補的白邊

    def ink_rows(t):  # 含筆畫（< 0）的列數
        return int((t[0].min(dim=1).values < 0).sum())

    # 寬 10:1 的式子：pad 保持比例，筆畫很細；直接 resize 會把 3 px 高的筆畫拉成好幾列
    assert ink_rows(padded) <= 2 < 4 <= ink_rows(resized)
    with pytest.raises(ValueError):
        to_pixels(wide, "stretch")


def test_encode_targets_drops_bos_and_truncates():
    tok = tiny_tokenizer()
    (ids,) = encode_targets(tok, ["x^{2}"])
    assert ids[0] != 0 and ids[-1] == TROCR_EOS_ID and len(ids) == 6
    (short,) = encode_targets(tok, ["abcdefgh"], max_len=4)
    assert len(short) == 4 and short[-1] == TROCR_EOS_ID


def test_collate_labels_padding():
    tok = tiny_tokenizer()
    batch = [
        {"id": "a", "latex": "x", "img": torch.zeros(3, IMAGE, IMAGE)},
        {"id": "b", "latex": "\\frac{a}{b}", "img": torch.ones(3, IMAGE, IMAGE)},
    ]
    out = collate_d(batch, tok)
    assert out["img"].shape == (2, 3, IMAGE, IMAGE)
    assert out["img_mask"].shape == (2, IMAGE, IMAGE) and not out["img_mask"].any()
    assert (out["tgt_in"][:, 0] == DECODER_START_ID).all()
    n = 2  # "x" + </s>
    assert out["tgt_out"][0, n:].eq(LABEL_PAD_ID).all()  # padding 是 -100，不是 1
    assert out["tgt_in"][0, n:].eq(TROCR_PAD_ID).all()
    assert torch.equal(out["tgt_in"][1, 1:], out["tgt_out"][1, :-1])  # teacher forcing 左移一格
    assert out["tgt_out"][1, -1].item() == TROCR_EOS_ID
    assert 0 not in out["tgt_out"].tolist()[1]  # 沒有 <s>


def test_forward_and_generate_format():
    model = tiny_model().eval()
    img = torch.randn(2, 3, IMAGE, IMAGE)
    tgt_in = torch.full((2, 5), DECODER_START_ID)
    assert model(img, None, tgt_in).shape == (2, 5, len(model.tokenizer))
    for beam in (1, 3):
        preds = model.generate(img, None, beam_size=beam, max_len=10)
        assert len(preds) == 2 and all(isinstance(p, str) for p in preds)
        for p in preds:  # 單一空白串接、已正規化
            assert p == " ".join(tokenize(normalize(p)))


def test_quantize_int8_keeps_outputs():
    from src.train.score_d import quantize_int8

    model = tiny_model().eval()
    img = torch.randn(2, 3, IMAGE, IMAGE)
    tgt_in = torch.full((2, 5), DECODER_START_ID)
    with torch.no_grad():
        ref = model(img, None, tgt_in)
    q = quantize_int8(model)
    assert not any(type(m) is torch.nn.Linear for m in q.model.modules())  # 全部換掉
    with torch.no_grad():
        out = q(img, None, tgt_in)
    assert out.shape == ref.shape
    assert (out - ref).abs().max().item() < 0.1 * ref.abs().max().item()  # 只有量化誤差
    preds = q.generate(img, None, beam_size=2, max_len=10)
    assert len(preds) == 2 and all(p == " ".join(tokenize(normalize(p))) for p in preds)


def test_overfit_two_samples():
    model = tiny_model(dropout=0.0)
    tok = model.tokenizer
    refs = ["x^{2}", "\\frac{a}{b}"]
    gen = torch.Generator().manual_seed(0)
    batch = collate_d(
        [
            {"id": str(i), "latex": r, "img": torch.rand(3, IMAGE, IMAGE, generator=gen) * 2 - 1}
            for i, r in enumerate(refs)
        ],
        tok,
    )
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    model.train()
    for _ in range(300):
        logits = model(batch["img"], None, batch["tgt_in"])
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), batch["tgt_out"].reshape(-1), ignore_index=-100
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    preds = model.generate(batch["img"], None, beam_size=1, max_len=20)
    assert preds == [" ".join(tokenize(normalize(r))) for r in refs]


@pytest.fixture(scope="module")
def processed(tmp_path_factory):
    root = tmp_path_factory.mktemp("crohme_d")
    for i in range(20):
        make_inkml(root / "raw" / "train" / f"t{i:02d}.inkml", truth=f"x^{i}+\\frac{{a}}{{b}}")
    make_inkml(root / "raw" / "test" / "e0.inkml", truth="x")
    out = root / "processed"
    args = ["--train", str(root / "raw" / "train"), "--test", str(root / "raw" / "test")]
    assert prepare([*args, "--out", str(out)]) == 0
    return out


def write_config(path, processed, **train_overrides):
    train_cfg = {
        "epochs": 2,
        "batch_size": 4,
        "val_batch_size": 4,
        "num_workers": 0,
        "warmup_steps": 2,
        "log_every": 1,
        "val_max_len": 20,
        **train_overrides,
    }
    config = {"model": {"name": "d"}, "train": train_cfg, "data": {"root": str(processed)}}
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def test_load_config_defaults_and_typos(tmp_path):
    path = tmp_path / "d.yaml"
    path.write_text("model: {name: d}\ntrain: {lr: 0.001}\n", encoding="utf-8")
    cfg = load_config(path)
    assert cfg["train"]["lr"] == 0.001 and cfg["train"]["seed"] == 42
    assert cfg["model"]["pretrained"] == "microsoft/trocr-small-handwritten"
    assert cfg["model"]["image_mode"] == "pad"
    path.write_text("model: {name: d}\ntrain: {learning_rate: 0.001}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="learning_rate"):
        load_config(path)
    path.write_text("model: {name: c}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="model.name"):
        load_config(path)


def test_repo_configs_differ_only_in_image_mode():
    """model_d.yaml（pad）與最終版 model_d_resize.yaml 只差影像處理，兩者才能直接比較。"""
    root = Path(__file__).resolve().parents[1] / "configs"
    pad = load_config(root / "model_d.yaml")
    resize = load_config(root / "model_d_resize.yaml")
    assert pad["model"]["image_mode"] == "pad" and resize["model"]["image_mode"] == "resize"
    resize["model"]["image_mode"] = "pad"
    assert pad == resize


def test_train_d_end_to_end_and_resume(tmp_path, processed, monkeypatch):
    cfg = write_config(tmp_path / "d.yaml", processed)
    out = tmp_path / "run"
    r = train(cfg, out, device="cpu", stop_after=1, model=tiny_model())
    assert r["epoch"] == 1 and r["best"]["file"].startswith("d_crohme_ep1_exp")
    with pytest.raises(FileExistsError):
        train(cfg, out, device="cpu", model=tiny_model())
    r = train(cfg, out, device="cpu", resume=True, model=tiny_model())
    assert r["epoch"] == 2
    records = [json.loads(line) for line in (out / "metrics.jsonl").read_text("utf-8").splitlines()]
    assert [x["epoch"] for x in records] == [1, 2]
    assert {"exp_rate", "within_1", "within_2", "ser"} <= set(records[0]["val"])
    best = out / r["best"]["file"]
    assert best.exists() and set(checkpoint.load(best)) >= {"model", "config", "epoch", "val"}

    # load_recognizer：從 checkpoint 的 config 建模型（這裡換成同結構的小模型，不下載）
    monkeypatch.setattr(TrOCRRecognizer, "from_config", classmethod(lambda cls, c: tiny_model()))
    loaded = load_recognizer(best)
    assert not loaded.training
    preds = loaded.generate(torch.zeros(1, 3, IMAGE, IMAGE), None, beam_size=1, max_len=5)
    assert len(preds) == 1


def test_resume_matches_uninterrupted_with_workers(tmp_path, processed):
    cfg = write_config(tmp_path / "d.yaml", processed, num_workers=2, augment=True)
    full, split = tmp_path / "full", tmp_path / "split"
    torch.manual_seed(123)
    train(cfg, full, device="cpu", model=tiny_model())
    torch.manual_seed(123)
    train(cfg, split, device="cpu", stop_after=1, model=tiny_model())
    train(cfg, split, device="cpu", resume=True, model=tiny_model())
    expected = checkpoint.load(full / "last.pt")["model"]
    resumed = checkpoint.load(split / "last.pt")["model"]
    torch.testing.assert_close(resumed, expected, rtol=0, atol=0)


@pytest.mark.parametrize("size,limit", [(986, None), (986, 986), (12, 3), (1, None)])
def test_time_generate_restarts_after_warmup(tmp_path, monkeypatch, size, limit):
    from src.train import score_d

    seen = []

    class Recorder:
        def generate(self, img, mask, **kwargs):
            seen.append(img.item())

    def batches(model, root, split, batch_size, limit):
        n = min(size, limit) if limit is not None else size
        return [{"img": torch.tensor(i)} for i in range(n)]

    monkeypatch.setattr(score_d, "_loader", batches)
    result = score_d.time_generate(
        Recorder(),
        tmp_path,
        "test",
        beam_size=5,
        max_len=200,
        limit=limit,
        device=torch.device("cpu"),
    )
    assert result["n"] == (limit or size)
    assert seen == [i % size for i in range(10)] + list(range(limit or size))
