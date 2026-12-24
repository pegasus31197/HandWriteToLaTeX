"""在獨立的子行程跑 SymPy，超過時限就結束子行程（Demo 用）。

為什麼不用執行緒加逾時：像 ``9^{9^{9}}`` 這種式子，Python 的大整數運算是一整段 C 程式碼、
不會釋放 GIL，背景執行緒算的時候整個伺服器（包含網頁請求）都會卡住，逾時也沒用。
放在子行程就不會影響伺服器；逾時時把子行程結束掉，下次呼叫再重新啟動。

用法：``SympyWorker("模組:函式")``，函式收一個 LaTeX 字串、回傳可以 pickle 的結果；
函式拋例外時回傳 None。子行程用 ``spawn`` 啟動（Windows 只有這種），第一次呼叫與逾時重啟後
會等它啟動完，這段等待不算在計算時限內。套件在函式裡才 import 的話，用 ``warm_up`` 給一個
簡單的輸入，子行程會先算一次再接受工作，載入套件的時間就也算在啟動裡。
"""

from __future__ import annotations

import importlib
import multiprocessing as mp
import threading
import time
from typing import Any

__all__ = ["SympyWorker"]


def _serve(conn: Any, target: str, warm_up: str | None) -> None:  # 子行程
    module, name = target.split(":")
    fn = getattr(importlib.import_module(module), name)
    if warm_up is not None:
        try:
            fn(warm_up)
        except Exception:  # 例如沒裝 SymPy：照常啟動，之後每筆都回傳 None
            pass
    conn.send("ready")
    while True:
        try:
            latex = conn.recv()
        except EOFError:
            return
        try:
            result = fn(latex)
        except Exception:
            result = None
        conn.send(result)


class SympyWorker:
    """``evaluate(latex, timeout)``：回傳 ``target`` 函式的結果；逾時或出錯回傳 None。"""

    def __init__(
        self, target: str, startup_timeout: float = 60.0, *, warm_up: str | None = None
    ) -> None:
        self.target = target
        self.warm_up = warm_up
        self.startup_timeout = startup_timeout
        self._ctx = mp.get_context("spawn")
        self._proc: Any = None
        self._conn: Any = None
        self._lock = threading.Lock()  # 一次只算一筆；持有的人才能用下面的子行程與連線

    def _start(self) -> bool:
        self._stop()  # 子行程自己結束過的話，先回收
        parent, child = self._ctx.Pipe()
        proc = self._ctx.Process(
            target=_serve,
            args=(child, self.target, self.warm_up),
            daemon=True,
            name="sympy-worker",
        )
        proc.start()
        child.close()
        self._proc, self._conn = proc, parent
        try:
            if parent.poll(self.startup_timeout) and parent.recv() == "ready":
                return True
        except (OSError, EOFError):  # 子行程啟動失敗（例如 import 錯誤）
            pass
        self._stop()
        return False

    def _stop(self) -> None:
        if self._proc is not None:
            self._proc.kill()
            self._proc.join(timeout=5)
        if self._conn is not None:
            self._conn.close()
        self._proc = self._conn = None

    def evaluate(self, latex: str, timeout: float = 2.0) -> Any:
        """``timeout`` 包含等前一筆算完的時間，不含啟動子行程的時間。"""
        deadline = time.monotonic() + timeout
        if not self._lock.acquire(timeout=timeout):
            return None  # 前一筆還在算，不打斷它
        release = True
        try:
            if self._proc is None or not self._proc.is_alive():
                before = time.monotonic()
                if not self._start():
                    return None
                deadline += time.monotonic() - before
            self._conn.send(latex)
            sent = time.monotonic()
            if self._conn.poll(max(0.0, deadline - sent)):
                return self._conn.recv()
            # 排隊用掉的時間不能算在子行程頭上：這筆先放棄，鎖交給背景執行緒，
            # 等子行程用完完整的時限才結束它，免得下一筆要等重新啟動
            waiter = threading.Thread(target=self._finish, args=(sent + timeout,), daemon=True)
            waiter.start()
            release = False
            return None
        except (OSError, EOFError):  # 子行程壞掉：結束它，下次重新啟動
            self._stop()
            return None
        finally:
            if release:
                self._lock.release()

    def _finish(self, deadline: float) -> None:
        """已經沒有人要的那筆：期限內算完就丟掉結果，否則結束子行程；最後釋放鎖。"""
        try:
            if self._conn.poll(max(0.0, deadline - time.monotonic())):
                self._conn.recv()
            else:
                self._stop()
        except (OSError, EOFError):
            self._stop()
        finally:
            self._lock.release()

    def close(self) -> None:
        with self._lock:
            self._stop()
