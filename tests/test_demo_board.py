"""Zenbook Duo 書寫板的伺服器（src/demo/board.py）；沒有 torch 或 fastapi 時 skip。"""

import base64
import io

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from src.data.normalize import normalize  # noqa: E402
from src.data.render import PADDING, TARGET_HEIGHT  # noqa: E402
from src.demo.board import create_app  # noqa: E402
from src.demo.recognizers import DEMO_EXPRESSIONS, StubRecognizer, load_recognizer  # noqa: E402

STROKES = [[[10, 10], [120, 60], [200, 15]], [[60, 80], [62, 120]]]


@pytest.fixture
def client():
    app = create_app(StubRecognizer(delay=0), name="示範模式", demo=True)
    return TestClient(app)


def test_pages_and_static_files(client):
    assert client.get("/", follow_redirects=False).headers["location"] == "/board"
    for path, text in [("/board", "揭曉"), ("/display", "辨識結果")]:
        res = client.get(path)
        assert res.status_code == 200 and text in res.text
    for path in ["/static/board.js", "/static/display.js", "/static/channel.js"]:
        assert client.get(path).status_code == 200
    assert client.get("/static/vendor/katex/katex.min.js").status_code == 200
    assert client.get("/static/vendor/katex/fonts/KaTeX_Main-Regular.woff2").status_code == 200


def test_info(client):
    assert client.get("/api/info").json() == {"model": "示範模式", "beam_size": 1, "demo": True}


def test_recognize(client):
    res = client.post("/api/recognize", json={"strokes": STROKES})
    assert res.status_code == 200
    data = res.json()
    assert data["latex"] == DEMO_EXPRESSIONS[0]
    assert data["latex_compact"] == normalize(DEMO_EXPRESSIONS[0])
    assert data["demo"] is True and data["beam_size"] == 1
    assert set(data["ms"]) == {"preprocess", "model", "sympy"}
    header, payload = data["image"].split(",", 1)
    assert header == "data:image/png;base64"
    image = Image.open(io.BytesIO(base64.b64decode(payload)))
    assert image.height == TARGET_HEIGHT + 2 * PADDING
    assert data["image_size"] == [image.width, image.height]


@pytest.mark.parametrize(
    ("body", "status"),
    [
        ({"strokes": []}, 400),
        ({"strokes": [[]]}, 400),
        ({"strokes": [[["x", 1]]]}, 400),
        ({}, 422),
    ],
)
def test_recognize_rejects_bad_input(client, body, status):
    assert client.post("/api/recognize", json=body).status_code == status


def test_beam_not_implemented_returns_501():
    class NoBeam:
        def generate(self, img, img_mask, beam_size=5, max_len=200):
            raise NotImplementedError("還沒有 beam search")

    client = TestClient(create_app(NoBeam(), name="x", beam_size=5))
    res = client.post("/api/recognize", json={"strokes": STROKES})
    assert res.status_code == 501 and "beam" in res.json()["detail"]


def test_load_recognizer_and_full_path(tmp_path):
    torch.manual_seed(0)
    model = load_recognizer("c", None)
    # 兩種 checkpoint 格式：純 state_dict、含 "model" 鍵的 dict
    torch.save(model.state_dict(), tmp_path / "plain.pt")
    torch.save({"model": model.state_dict(), "epoch": 3}, tmp_path / "wrapped.pt")
    torch.save({"model": {}, "ema": model.state_dict()}, tmp_path / "ema.pt")
    torch.save({"model": model.state_dict(), "ema": None}, tmp_path / "no_ema.pt")
    for name in ["plain.pt", "wrapped.pt", "ema.pt", "no_ema.pt"]:
        loaded = load_recognizer("c", tmp_path / name)
        assert not loaded.training
        for (k, a), b in zip(model.state_dict().items(), loaded.state_dict().values(), strict=True):
            assert torch.equal(a, b), k

    # 隨機權重的模型 C 走完整條 API：輸出沒有意義，但型別與格式要對
    client = TestClient(create_app(model, name="模型 C"))
    data = client.post("/api/recognize", json={"strokes": STROKES}).json()
    assert isinstance(data["latex"], str)
    assert data["latex_compact"] == normalize(data["latex"])


def test_load_recognizer_rejects_other_models():
    with pytest.raises(ValueError):
        load_recognizer("a", None)
