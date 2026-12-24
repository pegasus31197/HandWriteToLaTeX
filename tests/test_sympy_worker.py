"""src/demo/sympy_worker.py：子行程計算、逾時結束、失敗時回傳 None。不需要 sympy。"""

import os
import sys
import threading
import time
from pathlib import Path

import pytest

from src.demo.sympy_worker import SympyWorker


def nap(seconds: str) -> str:  # 在子行程執行
    time.sleep(float(seconds))
    return seconds


_loaded = False


def slow_first_time(text: str) -> str:  # 在子行程執行：第一次呼叫才載入套件，像 SymPy 那樣
    global _loaded
    if not _loaded:
        time.sleep(1.0)
        _loaded = True
    if text == "hang":
        time.sleep(60)
    return text


def timed(worker: SympyWorker, text: str, timeout: float) -> tuple[str | None, float]:
    t0 = time.perf_counter()
    return worker.evaluate(text, timeout), time.perf_counter() - t0


def test_worker_runs_target_in_subprocess():
    worker = SympyWorker("src.data.normalize:normalize")
    try:
        assert worker.evaluate("x ^ 2", timeout=30) == "x^{2}"
        assert worker.evaluate("\\frac12", timeout=30) == "\\frac{1}{2}"
    finally:
        worker.close()


def test_worker_returns_none_on_exception_and_bad_target():
    worker = SympyWorker("src.data.normalize:tokenize")
    try:
        assert worker.evaluate(None, timeout=30) is None  # 函式拋例外 → None，子行程繼續用
        assert worker.evaluate("x", timeout=30) == ["x"]
    finally:
        worker.close()
    broken = SympyWorker("src.data.no_such_module:fn", startup_timeout=30)
    assert broken.evaluate("x", timeout=1) is None
    broken.close()


def test_waiting_for_the_previous_request_counts_towards_the_timeout():
    worker = SympyWorker("tests.test_sympy_worker:nap")
    try:
        assert worker.evaluate("0", timeout=30) == "0"  # 先等子行程啟動
        pid = worker._proc.pid
        first = []
        t = threading.Thread(target=lambda: first.append(worker.evaluate("1.5", timeout=10)))
        t.start()
        time.sleep(0.2)
        result, elapsed = timed(worker, "0", timeout=0.3)
        assert result is None and elapsed < 1.0  # 依自己的時限返回
        t.join()
        assert first == ["1.5"] and worker._proc.pid == pid  # 正在算的那筆不受影響
    finally:
        worker.close()


def test_a_short_remaining_budget_does_not_kill_a_healthy_worker():
    """排隊用掉大半時限的那筆先放棄，但子行程沒有超時，不必結束再重啟；它的結果也不能給下一筆。"""
    worker = SympyWorker("tests.test_sympy_worker:nap")
    try:
        assert worker.evaluate("0", timeout=30) == "0"
        pid = worker._proc.pid
        t = threading.Thread(target=worker.evaluate, args=("0.8", 1.2))
        t.start()
        time.sleep(0.1)
        result, elapsed = timed(worker, "0.81", timeout=1.2)  # 等 0.7 秒，剩 0.5 秒不夠算
        assert result is None and elapsed < 1.6
        t.join()
        assert worker.evaluate("0.01", timeout=5) == "0.01"
        assert worker._proc.pid == pid
    finally:
        worker.close()


def test_loading_packages_does_not_use_up_the_timeout():
    worker = SympyWorker("tests.test_sympy_worker:slow_first_time", warm_up="x")
    try:
        assert worker.evaluate("a", timeout=0.5) == "a"  # 第一次啟動
        assert worker.evaluate("hang", timeout=0.5) is None
        assert worker.evaluate("b", timeout=0.5) == "b"  # 逾時後重新啟動
    finally:
        worker.close()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="用 /proc 檢查")
def test_failed_start_leaves_no_zombie():
    def zombies() -> set[str]:
        found = set()
        for stat in Path("/proc").glob("[0-9]*/stat"):
            try:
                state, parent = stat.read_text().rsplit(")", 1)[1].split()[:2]
            except OSError:  # 剛好結束
                continue
            if state == "Z" and int(parent) == os.getpid():
                found.add(stat.parent.name)
        return found

    before = zombies()
    assert SympyWorker("src.data.no_such_module:fn").evaluate("x") is None
    assert zombies() <= before
