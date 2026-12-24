"""Zenbook Duo 書寫板 Demo：在 C 面（ScreenPad Plus）手寫，按「揭曉」後在主螢幕顯示結果。

    python -m src.demo.board --checkpoint path/to/model_c.pt
    python -m src.demo.board --stub        # 示範模式：不跑模型，先測 UI

啟動後會開瀏覽器到書寫板（建議用 Edge 或 Chrome）：

- 書寫板 ``/board``：拖到 C 面，按「全螢幕」。只放畫布與按鈕；偵測到觸控筆後忽略手指（防手掌誤觸），
  筆的橡皮擦端或側鍵可以擦掉整條筆畫。
- 結果頁 ``/display``：書寫板上按「主螢幕」會開在主螢幕（Window Management API；不支援時開新視窗，
  自己拖過去）。即時鏡像筆跡；揭曉時顯示 KaTeX 渲染、LaTeX、SymPy 結果、模型看到的影像與耗時。

兩頁在同一個瀏覽器內用 BroadcastChannel 同步，不經過伺服器。

API：``POST /api/recognize``，body ``{"strokes": [[[x, y], ...], ...]}``（畫布座標，y 向下）。
筆跡經 ``src.data.preprocess`` 用訓練資料的 ``render`` 渲染，與訓練完全一致。
"""

import argparse
import base64
import io
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any, Protocol

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.data.normalize import normalize
from src.data.preprocess import ink_from_json, ink_to_image, to_batch
from src.demo.recognizers import StubRecognizer, load_recognizer
from src.demo.sympy_view import evaluate

__all__ = ["create_app", "main"]

STATIC_DIR = Path(__file__).parent / "static"


class _Generator(Protocol):
    def generate(
        self, img: torch.Tensor, img_mask: torch.Tensor, beam_size: int = 5, max_len: int = 200
    ) -> list[str]: ...


class RecognizeRequest(BaseModel):
    strokes: list[Any]


def _png_data_url(image: Any) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def create_app(
    recognizer: _Generator, *, name: str, beam_size: int = 1, demo: bool = False
) -> FastAPI:
    """建立 FastAPI app。``demo=True`` 時結果頁會標示「示範模式」。"""
    app = FastAPI(title="HandWrite2LaTeX 書寫板", docs_url=None, redoc_url=None)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    lock = threading.Lock()  # 一次只跑一筆推論，避免搶 CPU 執行緒

    @app.get("/", include_in_schema=False)
    def index() -> RedirectResponse:
        return RedirectResponse("/board")

    @app.get("/board", include_in_schema=False)
    def board() -> FileResponse:
        return FileResponse(STATIC_DIR / "board.html")

    @app.get("/display", include_in_schema=False)
    def display() -> FileResponse:
        return FileResponse(STATIC_DIR / "display.html")

    @app.get("/api/info")
    def info() -> dict[str, Any]:
        return {"model": name, "beam_size": beam_size, "demo": demo}

    @app.post("/api/recognize")
    def recognize(req: RecognizeRequest) -> dict[str, Any]:
        try:
            ink = ink_from_json(req.strokes)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        if not ink:
            raise HTTPException(status_code=400, detail="沒有筆跡")

        t0 = time.perf_counter()
        image = ink_to_image(ink)
        img, mask = to_batch(image)
        t1 = time.perf_counter()
        try:
            with lock, torch.inference_mode():
                latex = recognizer.generate(img, mask, beam_size=beam_size)[0]
        except NotImplementedError as e:
            raise HTTPException(status_code=501, detail=str(e)) from e
        t2 = time.perf_counter()
        compact = normalize(latex)
        sympy_result = evaluate(compact)
        t3 = time.perf_counter()
        return {
            "latex": latex,
            "latex_compact": compact,
            "sympy": sympy_result,
            "image": _png_data_url(image),
            "image_size": [image.width, image.height],
            "ms": {
                "preprocess": round((t1 - t0) * 1000, 1),
                "model": round((t2 - t1) * 1000, 1),
                "sympy": round((t3 - t2) * 1000, 1),
            },
            "model": name,
            "beam_size": beam_size,
            "demo": demo,
        }

    return app


def _warm_up(recognizer: _Generator, beam_size: int) -> None:
    """第一次推論與 SymPy 的 import 比較慢，啟動時先跑一次，Demo 時第一筆才不會卡。"""
    img, mask = to_batch(ink_to_image([[(0.0, 0.0), (10.0, 10.0)]]))
    with torch.inference_mode():
        recognizer.generate(img, mask, beam_size=beam_size)
    evaluate("1+1")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", default="c", help="模型代號（目前只支援 c）")
    parser.add_argument("--checkpoint", help="訓練好的權重檔")
    parser.add_argument("--config", help="模型設定檔（預設 configs/model_{model}.yaml）")
    parser.add_argument("--stub", action="store_true", help="示範模式：不跑模型，輪流回傳示範結果")
    parser.add_argument(
        "--beam",
        type=int,
        default=5,
        help="beam size（A–C 共用的 beam search；1 = greedy，較快）",
    )
    parser.add_argument("--threads", type=int, default=4, help="torch CPU 執行緒數")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true", help="不要自動開瀏覽器")
    args = parser.parse_args(argv)

    torch.set_num_threads(args.threads)
    if args.stub:
        recognizer: _Generator = StubRecognizer()
        name = "示範模式"
    elif args.checkpoint:
        recognizer = load_recognizer(args.model, args.checkpoint, args.config)
        name = f"模型 {args.model.upper()}（{Path(args.checkpoint).name}）"
    else:
        parser.error("請給 --checkpoint，或用 --stub 進入示範模式")

    print("預熱中…", flush=True)
    try:
        _warm_up(recognizer, args.beam)
    except (NotImplementedError, ValueError) as e:
        parser.error(str(e))

    app = create_app(recognizer, name=name, beam_size=args.beam, demo=args.stub)
    url = f"http://{args.host}:{args.port}"
    print(f"書寫板：{url}/board  （拖到 C 面，按「全螢幕」）")
    print(f"結果頁：{url}/display（在書寫板按「主螢幕」開啟）")
    if not args.no_browser:
        threading.Timer(1.0, webbrowser.open, [f"{url}/board"]).start()

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
