# Copyright (c) 2026 Lida
"""連続出力。描画した順に全画像を返す。単発の描画と画面表示には使わない。"""
import ctypes as ct
from collections import deque
from threading import Lock
from weakref import finalize, ref

import numpy as np

from .geom import ptr

# 3840×2160のRGBは約23.7 MiB。列内に残す空きは1枚、列をまたぐ保持は合計24 MiBまで。
RETAIN_BYTES = 24*1024*1024
_submit_lock = Lock()
_preparing = None
_worker = None


def available(d):
    return all(hasattr(d, name) for name in ("hr_read_push", "hr_read_pop", "hr_read_free"))


class _Pixels:
    """返した配列とそのビューがすべて手放されてから、同じ列にだけ領域を返す。"""
    __slots__ = ("_data", "_spare")

    def __init__(self, data, spare):
        self._data = data
        self._spare = ref(spare)

    @property
    def __array_interface__(self):
        return self._data.__array_interface__

    def __del__(self):
        spare = self._spare()
        if spare is not None:
            spare.append(self._data)


def _image(h, w, spare):
    shape = (h, w, 3)
    if not 1024*1024 <= h*w*3 <= RETAIN_BYTES:
        return np.empty(shape, np.uint8)
    try:
        data = spare.pop()
    except IndexError:
        data = None
    if data is None or data.shape != shape:
        data = np.empty(shape, np.uint8)
    return np.asarray(_Pixels(data, spare))


def _prepare(h, w):
    """初回書き込みの負担を転送と重ねる。描画器や返却済み画像には触らない。"""
    data = np.empty((h,w,3),np.uint8)
    data.reshape(-1)[::4096] = 0
    return data


def _prefetch(h, w):
    """中断した列の確保が続いていても、待たずに先行確保を1件に抑える。"""
    global _preparing, _worker
    if not _submit_lock.acquire(False):
        return None
    try:
        previous = _preparing() if _preparing is not None else None
        if previous is not None and not previous.done():
            return None
        # 画像を複数保持した場合だけ起動。列ごとにスレッドを作り直さない。
        # 渡すのは寸法だけで、描画器・転送枠・返却済みの画像は共有しない。
        if _worker is None:
            from concurrent.futures import ThreadPoolExecutor
            _worker = ThreadPoolExecutor(max_workers=1)
        try:
            job = _worker.submit(_prepare,h,w)
        except RuntimeError:
            # 起動失敗時にはキューに残った作業も捨て、次の機会に作り直す。
            _worker.shutdown(wait=False,cancel_futures=True)
            _worker = None
            raise
        _preparing = ref(job)  # 完了した画像を列の外に保持しない。
        return job
    finally:
        _submit_lock.release()


class _Slots:
    """読み終えた画像だけ、同じ描画器の次の列で使う。"""
    def __init__(self, d, depth):
        self.handles = [ct.c_void_p() for _ in range(depth)]
        self.capacity = [0]*depth
        self.returns = None
        self.release = finalize(self, self._free, d.hr_read_free, self.handles)

    def resize(self, d, depth):
        # 解放処理も同じリストを参照する。2枚と3枚の切替時は差分だけ入れ替える。
        if depth < len(self.handles):
            self._free(d.hr_read_free, self.handles[depth:])
            del self.handles[depth:]
            del self.capacity[depth:]
        while len(self.handles) < depth:
            self.handles.append(ct.c_void_p())
            self.capacity.append(0)

    def retain(self, d, spare):
        # 全枚数を保持できない解像度でも、合計24MiB以内の先頭分は次の列へ渡す。
        remaining = RETAIN_BYTES
        for i, size in enumerate(self.capacity):
            if size > remaining:
                self.resize(d, i)
                break
            remaining -= size
        # 4Kでは転送枠が1つも残らない。次の列が始まるまで返却先を残すと、
        # 列を閉じた後で手放した画像も1枚だけ同じ予算で再利用できる。
        if not self.handles:
            self.returns = spare

    @staticmethod
    def _free(free, handles):
        for handle in handles:
            if handle:
                free(handle)


def frames(renderer, indices, draw, *, depth=3):
    """draw(index, read) で1枚描く。先行分を含めて最大 depth 枚を保持する。

    read=False の時は Renderer.frame(..., read=False) で描画を終える。
    CPUでの加工は返された画像に行う。旧版やSDLでは同期描画で同じ順序を保つ。
    """
    if type(depth) is not int or depth not in (1, 2, 3):
        raise ValueError("連続出力の画像数は1、2、3のいずれかです")
    d = renderer.d
    if depth == 1 or not available(d):
        for index in indices:
            yield draw(index, True)
        return

    slot = ct.c_void_p
    d.hr_read_push.argtypes = (ct.POINTER(slot), ct.POINTER(ct.c_int))
    d.hr_read_pop.argtypes = (slot, ct.c_int, ct.c_int, ct.c_void_p)
    d.hr_read_free.argtypes = (slot,)
    d.hr_read_free.restype = None
    # 使用中の組は外しておく。同じ描画器で別の列を始めても上書きしない。
    pool = getattr(renderer, "_read_slots", None)
    renderer._read_slots = None
    if pool is None:
        pool = _Slots(d, depth)
    elif len(pool.handles) != depth:
        pool.resize(d, depth)
    slots = pool.handles
    size = (ct.c_int * 2)()
    queue = deque()
    spare = deque(maxlen=1)
    # 前の列の返却先を切り離す。遅れて戻った画像は今回の空きに混ぜない。
    if pool.returns:
        spare.append(pool.returns.pop())
    pool.returns = None
    drained = False
    pending = None
    first = True
    misses = 0

    def receive():
        nonlocal pending,misses,first
        handle, w, h = queue.popleft()
        if spare:
            # 引き継いだ1枚はこの列での返却ではない。3枚保持時の先行確保を遅らせない。
            misses = int(first)
            # 準備中に同じ寸法の領域が戻れば、次の画像を待たせない。
            if pending is not None and spare[-1].shape==(h,w,3):
                pending.cancel()
                pending = None
        elif pending is None:
            misses += 1
        first = False
        if pending is not None and pending.cancel():
            # 転送先が必要になっても未着手なら、実行待ちをせず通常の確保に戻す。
            # 開始済みなら同時にもう1枚確保せず、準備中の領域を使う。
            pending = None
            misses = 0
        if pending is not None:
            # この間に利用側が画像を手放したら、次から元の再利用に戻る。
            try:
                prepared = pending.result()
                if not spare or spare[-1].shape!=prepared.shape:
                    spare.append(prepared)
            except MemoryError:
                misses = 0
            pending = None
        image = _image(h, w, spare)
        # 2枚の交互利用で足りない大画像だけ。既に転送を依頼した次の1枚を先に確保。
        if (misses>=3 and queue and queue[0][1:]==(w,h)
                and 16*1024*1024 < h*w*3 <= RETAIN_BYTES):
            try:
                pending = _prefetch(h,w)
            except RuntimeError:
                # スレッドを開始できない環境では、通常の読み出しを続ける。
                misses = 0
        if not d.hr_read_pop(handle, w, h, ptr(image)):
            raise RuntimeError(renderer._err())
        return image

    try:
        for i, index in enumerate(indices):
            slot_index = i % depth
            handle = slots[slot_index]
            if draw(index, False) is not None:
                raise ValueError("連続出力の描画には read=False を渡してください")
            if not d.hr_read_push(ct.byref(handle), size):
                raise RuntimeError(renderer._err())
            # 小さい画像の転送では大きい領域が残るため、各領域の最大寸法分を数える。
            pool.capacity[slot_index] = max(pool.capacity[slot_index], size[0]*size[1]*4)
            queue.append((handle, *size))
            if len(queue) == depth:
                yield receive()
        while queue:
            image = receive()
            drained = not queue
            yield image
    finally:
        if pending is not None:
            # 開始済みの確保は未公開の配列だけに書く。転送枠は直ちに解放できる。
            pending.cancel()
        # 編集処理は最後の画像で消費を止め、次の next() を呼ばないこともある。
        if drained and renderer._read_slots is None:
            pool.retain(d, spare)
            renderer._read_slots = pool
        else:
            pool.release()
