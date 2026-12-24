"""Demo 的 SymPy 計算（src/demo/sympy_view.py）；沒有安裝 sympy 或 lark 時 skip。"""

import pytest

pytest.importorskip("sympy")
pytest.importorskip("lark")

from src.demo.sympy_view import evaluate  # noqa: E402


@pytest.mark.parametrize(
    ("latex", "expected"),
    [
        ("x^{2}-5x+6=0", {"kind": "solve", "latex": "x = 2,\\ 3"}),
        ("\\frac{1}{2}+\\frac{1}{3}", {"kind": "value", "latex": "= \\frac{5}{6}"}),
        ("\\sqrt{16}", {"kind": "value", "latex": "= 4"}),
        ("\\sqrt{2}", {"kind": "value", "latex": "\\approx 1.41421"}),
        ("\\int_{0}^{1}x^{2}dx", {"kind": "value", "latex": "= \\frac{1}{3}"}),
        ("(a-2x)(a+2x)", {"kind": "value", "latex": "= a^{2} - 4 x^{2}"}),
        (
            "\\sqrt{32}+\\sqrt{32}",
            {"kind": "value", "latex": "= 8 \\sqrt{2}\\quad \\approx 11.3137"},
        ),
        # 只重排成 \sqrt{2}+2，不算化簡，只列近似值
        ("\\frac{2}{\\sqrt{2+\\sqrt{2}}}", {"kind": "value", "latex": "\\approx 1.08239"}),
    ],
)
def test_evaluate(latex, expected):
    assert evaluate(latex, timeout=10) == expected


@pytest.mark.parametrize(
    "latex",
    [
        "",
        "x^{2}",  # 沒有新資訊
        "\\sin x",  # 只是換寫法
        "a\\leq b",  # 不等式不顯示
        "x+y=3",  # 兩個未知數不解
        "k=1000000000",  # 定義式
        "\\beta_{0}=1000",
        "1.379194171",  # 本身就是數字
        "\\frac{((}",  # 解析失敗
    ],
)
def test_evaluate_returns_none(latex):
    assert evaluate(latex, timeout=10) is None


def test_huge_power_times_out_without_freezing_server():
    """9^{9^{9}} 的大整數運算不釋放 GIL：在子行程跑，逾時就結束，主行程（伺服器）照常回應。"""
    import threading
    import time

    evaluate("1+1", timeout=30)  # 先等子行程啟動（不算在下面的時限內）
    ticks = []
    stop = threading.Event()

    def heartbeat():  # 模擬伺服器的其他請求：主行程要能一直執行
        while not stop.is_set():
            ticks.append(time.perf_counter())
            time.sleep(0.05)

    t = threading.Thread(target=heartbeat)
    t.start()
    t0 = time.perf_counter()
    try:
        assert evaluate("9^{9^{9}}", timeout=0.5) is None
        elapsed = time.perf_counter() - t0
    finally:
        stop.set()
        t.join()
    assert elapsed < 5
    gaps = [b - a for a, b in zip(ticks, ticks[1:], strict=False)]
    assert gaps and max(gaps) < 1.0  # 計算期間主行程沒有被卡住
    # 子行程被結束後，下次呼叫自動重新啟動；載入 SymPy 不占用這筆的時限
    assert evaluate("\\sqrt{16}", timeout=0.5) == {"kind": "value", "latex": "= 4"}
