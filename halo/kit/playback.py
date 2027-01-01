# Copyright (c) 2026 Lida
"""制作机の再生。描画側にはTkオブジェクトを渡さない。"""
from concurrent.futures import Future, ThreadPoolExecutor
from copy import copy
import os
from queue import Empty, Queue
import sys
from threading import Thread
from time import monotonic

import numpy as np


def _alarm(write_fd, deadlines):
    # Tkに触れずに単調時計で待つ。中止通知は待機中にも受け取れる。
    try:
        while (deadline := deadlines.get()) is not None:
            try:
                deadlines.get(timeout=max(0, deadline-monotonic()))
                return  # 次の予約は通知後だけ。待機中に届くのは中止。
            except Empty:
                os.write(write_fd, b".")
    except BrokenPipeError:
        pass  # 終了時に読み手が先に閉じた
    finally:
        os.close(write_fd)


class Timer:
    """LinuxのTkは壁時計が戻るとafterも遅れるため、パイプの読取通知で起こす。"""
    def __init__(self, root, callback):
        self.root, self.callback = root, callback
        self.fd = self.token = None
        if sys.platform.startswith("linux") and hasattr(root.tk,"createfilehandler"):
            from tkinter import READABLE, TclError
            self.deadlines = Queue()
            try:
                self.fd, writer = os.pipe()
            except OSError:
                return
            try:
                root.tk.createfilehandler(self.fd, READABLE, self._wake)
                Thread(target=_alarm, args=(writer,self.deadlines),
                       name="playback-clock", daemon=True).start()
            except (TclError, OSError, RuntimeError):
                root.tk.deletefilehandler(self.fd)
                os.close(writer)
                os.close(self.fd)
                self.fd = None

    def _wake(self, fd, mask):
        if fd == self.fd and os.read(fd,1):
            self.callback()

    def schedule(self, ms):
        if self.fd is None:
            self.token = self.root.after(ms, self.callback)
        else:
            self.deadlines.put(monotonic()+ms/1000)

    def close(self):
        if self.fd is not None:
            self.root.tk.deletefilehandler(self.fd)
            self.deadlines.put(None)
            os.close(self.fd)
            self.fd = None
        elif self.token is not None:
            self.root.after_cancel(self.token)
            self.token = None


def render(key, seconds, size):
    view, motion, yaw, pitch, zoom, clay, quality = key
    pose = view.pose(motion, seconds, directions=quality)
    return view.render(pose, yaw, size, clay, pitch, zoom, quality=quality)


def snapshot(key):
    # pose は g.j["nodes"] を置換する。頂点・画像・読取専用のGLBは共有し、
    # 姿勢と描画中に書き換える辞書・精密描画器だけを分離する。
    view = copy(key[0])
    view.g = copy(view.g)
    view.g.j = view.g.j.copy()
    view._coords, view.mips, view.fine = {}, {}, None
    return (view, *key[1:])


def compute(key, pos, size):
    image, ids = render(key, pos / 100, size)
    return image, ids.astype(np.int32, copy=False)


class Stream:
    """1本の描画列。最大4コマまで保持し、視点や再生区間の変更で破棄する。"""
    depth = 4
    loop_limit = 32  # 508角の画像とint32面番号で最大約64 MiB

    def __init__(self, size):
        self.size = size
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="playback")
        self.pending = {}
        self.key = self.source = self.loop = None

    def clear(self):
        for _, job in self.pending.values():
            job.cancel()
        self.pending.clear()
        self.key = self.source = self.loop = None

    def close(self):
        self.clear()
        self.pool.shutdown(wait=False, cancel_futures=True)

    def stage(self, key, times, cache):
        if self.key != key:
            self.clear()
            self.key = key
        for index, pos in times:
            if index in self.pending:
                continue
            if len(self.pending) >= self.depth:
                break
            pair = cache.get(pos)
            if pair is None and self.loop is not None:
                pair = self.loop.get(pos)
            if pair is not None:
                job = Future()
                job.set_result(pair)
            else:
                if self.source is None:
                    self.source = snapshot(key)
                job = self.pool.submit(compute, self.source, pos, self.size)
            self.pending[index] = pos, job

    def take(self, due):
        # 遅れた場合も、完成した最新の組を使う。未完成の先頭を毎回
        # 捨てると、描画に40 ms以上かかる場面で1枚も表示できない。
        ready = None
        for index in list(self.pending):
            pos, job = self.pending[index]
            if index > due or not job.done():
                break
            del self.pending[index]
            ready = index, pos, job.result()
        if ready is not None:
            for index in list(self.pending):
                if index <= due and self.pending[index][1].cancel():
                    del self.pending[index]
        return ready
