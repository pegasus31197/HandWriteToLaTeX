"""CrohmeDataset 與 collate；沒有安裝 torch 的環境會 skip。"""

import pytest

torch = pytest.importorskip("torch")

from PIL import Image  # noqa: E402

from scripts.prepare_crohme import main as prepare  # noqa: E402
from src.data.dataset import CrohmeDataset, collate, image_to_tensor  # noqa: E402
from src.data.normalize import tokenize  # noqa: E402
from src.data.vocab import EOS_ID, PAD_ID, SOS_ID, SPECIAL_TOKENS, Vocab  # noqa: E402
from tests.conftest import make_inkml  # noqa: E402

WIDE_INK = [[(0, 0), (3000, 40)], [(0, 40), (3000, 0)]]


@pytest.fixture(scope="module")
def processed(tmp_path_factory):
    root = tmp_path_factory.mktemp("crohme")
    for i in range(20):
        make_inkml(root / "raw" / "train" / f"t{i:02d}.inkml", truth=f"x^{i}+\\frac{{a}}{{b}}")
    make_inkml(root / "raw" / "train" / "wide.inkml", truth="a+b", ink=WIDE_INK)
    make_inkml(root / "raw" / "test" / "e0.inkml", truth="x")
    out = root / "processed"
    args = ["--train", str(root / "raw" / "train"), "--test", str(root / "raw" / "test")]
    assert prepare([*args, "--out", str(out)]) == 0
    return out


@pytest.fixture(scope="module")
def vocab(processed):
    tokens = {t for line in (processed / "train.tsv").read_text(encoding="utf-8").splitlines()
              for t in tokenize(line.split("\t")[1])}  # fmt: skip
    return Vocab([*SPECIAL_TOKENS, *sorted(tokens)])


def test_item_fields(processed, vocab):
    ds = CrohmeDataset(processed, "train", vocab)
    item = ds[0]
    assert set(item) == {"id", "latex", "img", "tokens"}
    img = item["img"]
    assert img.dtype == torch.float32 and img.ndim == 3 and img.shape[0] == 1
    assert 0.0 <= img.min() and img.max() <= 1.0
    assert item["tokens"].tolist() == vocab.encode(tokenize(item["latex"]))
    with Image.open(processed / "train" / f"{item['id']}.png") as png:
        assert torch.equal(img, image_to_tensor(png))


def test_augment_renders_fresh_images(processed, vocab):
    ds = CrohmeDataset(processed, "train", vocab, augment=True)
    torch.manual_seed(0)
    imgs = [ds[0]["img"] for _ in range(5)]
    assert any(a.shape != b.shape or not torch.equal(a, b) for a in imgs for b in imgs)
    for img in imgs:
        assert img.shape[-2] <= 128 and img.shape[-1] <= 1024


def test_without_vocab_and_with_transform(processed):
    ds = CrohmeDataset(processed, "test", transform=lambda im: im.size)
    item = ds[0]
    assert "tokens" not in item
    assert item["img"][1] == 116  # transform 拿到 Pillow 影像


def test_collate(processed, vocab):
    ds = CrohmeDataset(processed, "train", vocab)
    items = [ds[i] for i in range(len(ds))]
    batch = collate(items)
    b = len(items)
    img, mask = batch["img"], batch["img_mask"]
    assert img.shape[0] == b and img.shape[1] == 1
    assert img.shape[2] % 16 == 0 and img.shape[3] % 16 == 0
    assert mask.shape == (b, img.shape[2], img.shape[3]) and mask.dtype == torch.bool
    for i, item in enumerate(items):
        h, w = item["img"].shape[-2:]
        assert not mask[i, :h, :w].any()  # 有效像素
        assert mask[i, h:, :].all() and mask[i, :, w:].all()  # True = padding
        assert torch.equal(img[i, 0, :h, :w], item["img"][0])
        assert img[i, 0][mask[i]].abs().sum() == 0

        n = len(item["tokens"])
        tgt_in, tgt_out = batch["tgt_in"][i], batch["tgt_out"][i]
        assert tgt_in[0] == SOS_ID and torch.equal(tgt_in[1 : n + 1], item["tokens"])
        assert torch.equal(tgt_out[:n], item["tokens"]) and tgt_out[n] == EOS_ID
        assert (tgt_in[n + 1 :] == PAD_ID).all() and (tgt_out[n + 1 :] == PAD_ID).all()
    assert batch["tgt_in"].shape == batch["tgt_out"].shape
    assert batch["ids"] == [it["id"] for it in items]


def test_collate_without_tokens(processed):
    batch = collate([CrohmeDataset(processed, "test")[0]])
    assert "tgt_in" not in batch and batch["latex"] == ["x"]


def test_dataloader_with_workers(processed, vocab):
    ds = CrohmeDataset(processed, "train", vocab, augment=True)
    loader = torch.utils.data.DataLoader(ds, batch_size=8, collate_fn=collate, num_workers=2)
    batches = list(loader)
    assert sum(len(bt["ids"]) for bt in batches) == len(ds)


def test_line_id():
    from src.data.dataset import _line_id

    assert _line_id('{"id":"ab_1","ink":[[1,2]]}\n') == "ab_1"
    assert _line_id('{"ink":[[1,2]],"id":"x"}') == "x"  # 順序不同時解析整行
    assert _line_id('{"id":"a\\"b","ink":[]}') == 'a"b'
