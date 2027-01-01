"""機器にためている固定刻みの音を、描画の間隔が延びても切れない量に保つ。

音は操作の刻みで作るので、1コマが長いと、その間はためた分だけで鳴らす。起動時の長い1コマや、
50ミリ秒を超えて切り捨てたコマで減ったためは、そのままでは戻らない。足りなくなりそうな間だけ、
音を0.5〜1%引き伸ばして足す。無音や繰り返しは挟まない。間隔が落ち着いたら、足した分だけ0.5%縮めて戻す
（戻さないと、音の遅れだけが残る）。"""
import ctypes
from collections import deque
from time import perf_counter

import numpy as np

BLOCK = 400                 # 120 Hzの1刻み（標本）
WINDOW = 4.                 # 直近の何秒で判断するか
LOADING = .1                # これより長い間隔は読み込みや停止とみなし、見込みに入れない


def stretch(y, more, before):
    """(n,2) の音を more 標本だけ長くする（負なら短くする）。before は直前の3標本。最後の標本は動かさず、次の区間とつなぐ"""
    n = len(y)
    x = np.concatenate((before, y, y[-1:]))
    at = np.arange(1, n + more + 1) * (n / (n + more)) + 2      # 直前の標本の次から、最後の標本まで
    k = np.minimum(at.astype(int), n + 1)
    f = (at - k)[:, None].astype(np.float32)
    a, b, c, d = x[k - 1], x[k], x[k + 1], x[np.minimum(k + 2, n + 3)]
    return (b + .5 * f * (c - a + f * (2 * a - 5 * b + 4 * c - d + f * (3 * (b - c) + d - a)))).astype(np.float32)


class Pace:
    def __init__(self):
        self.stats = (ctypes.c_uint64 * 4)()
        self.reset()

    def reset(self):
        self.before = np.zeros((3, 2), np.float32)
        self.last = None
        self.lows, self.gaps = deque(), deque()     # (時刻, 値)
        self.added = 0

    def ready(self, device):
        """本当に鳴らしている機器で、ためている数を読めるか。書き出しと消音の試験では働かせない"""
        try: return bool(device.ha_stats) and bool(self._driver(device))
        except AttributeError: return False

    @staticmethod
    def _driver(device):
        fn = device.ha_driver
        fn.restype = ctypes.c_char_p
        return fn()

    def fit(self, device, y):
        n = len(y)
        if not 100 <= n <= 3 * BLOCK or not self.ready(device): return y
        now = perf_counter()
        device.ha_stats(self.stats)
        more = self.want(now, int(self.stats[3]))
        return stretch(y, round(n * more), self.before) if more else y

    def want(self, now, queued):
        """送る直前にためている数から、足す割合を決める"""
        gap = now - self.last if self.last is not None else 0.
        self.last = now
        done = self.added / BLOCK           # 足した分は、過去の最小値にも足して数える（足しすぎない）
        for q, v in ((self.lows, queued - done), (self.gaps, gap if gap < LOADING else 0.)):
            q.append((now, v))
            while q[0][0] < now - WINDOW: q.popleft()
        worst = max(v for _, v in self.gaps) * 48000 / BLOCK
        short = min(6, int(np.ceil(worst / 2 - .05))) - min(v for _, v in self.lows) - done
        if short <= 0: return -.005 if short < -1 and self.added > 0 else 0.
        return .005 if short <= 1 else .01

    def sent(self, y, posted):
        self.before = np.concatenate((self.before, y[-3:]))[-3:].astype(np.float32)
        self.added += posted - len(y)
