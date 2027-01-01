# Copyright (c) 2026 Lida
"""面の検査（audit.scan）の高速版。engine/halo_scan.cpp を、続いたコマのまとまりごとに別のスレッドで回す。

部品の多い人物（リダは三角形144万枚）では、NumPy 版だと1コマ約0.25秒かかる。揺れの強さ・演技・補正の採否がこの検査を何度も呼ぶ。
無い・開けない環境と、環境変数 HALO_SCAN_NUMPY=1 のときは None を返し、audit.scan_numpy が同じ計算をする。"""
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import os

import numpy as np

from .. import film
from ..core.coords import m_to_mm
from ..core.native import Absent, load

_lib = None
BLOCK = 24          # 1つのスレッドが続けて受け持つコマ数


class Part(ct.Structure):
    _fields_ = [("nv", ct.c_int32), ("nt", ct.c_int32)]+[(n, ct.c_void_p) for n in ("rest", "tri", "w", "j", "loose", "area", "length", "used")]


class Result(ct.Structure):
    _fields_ = [(n, ct.c_double) for n in ("collapse", "stretch", "spike")]+[(n, ct.c_int32) for n in ("collapse_at", "stretch_at", "spike_at", "collapsed", "stretched", "spiked", "finite")]


def native():
    global _lib
    if _lib is None:
        _lib = False
        try:
            d = load("scan")
            d.hq_frame.restype = ct.c_int
            d.hq_frame.argtypes = [ct.c_void_p, ct.c_int32, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_double, ct.c_void_p]
            d.hq_move.restype = ct.c_int
            d.hq_move.argtypes = [ct.c_void_p, ct.c_int32]+[ct.c_void_p]*7
            d.hq_count.restype = ct.c_int32
            d.hq_count.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int32]
            d.hq_dress.restype = None
            d.hq_dress.argtypes = [ct.c_void_p, ct.c_int32, ct.c_int32]
            _lib = d if d.hq_version() == 6 else False
        except (Absent, AttributeError):
            pass
    return None if os.environ.get("HALO_SCAN_NUMPY") else _lib or None


class Fast:
    """1つの部品を C++ へ渡す形。配列はここで持ち、計算の間は動かさない"""
    def __init__(self, surf):
        p = surf.part
        self.surf, self.name, self.n = surf, p.name, len(p.V)
        hold = lambda a, t: np.ascontiguousarray(a, t)
        used = np.zeros(self.n, np.uint8)
        used[surf.used] = 1
        self.a = dict(rest=hold(p.V, np.float32), tri=hold(surf.tri, np.int32), area=hold(surf.area, np.float64), length=hold(surf.length, np.float64), used=used)
        if surf.weights is not None:
            self.a.update(w=surf.four[0], j=surf.four[1], loose=hold(surf.unbound, np.uint8))
        self.c = Part(self.n, len(surf.tri), **{k: v.ctypes.data for k, v in self.a.items()})
        self.keys, self.moving = {}, {}

    def parts(self, k):
        """表情 k の差。動く点が半分より少なければ、動く点の番号とその差だけにする → (番号 か None, 差)"""
        a = self.surf.part.keys[k]
        have = self.moving.get(k)
        if have is None or have[0] is not a:
            ids = np.flatnonzero((a != 0).any(1)).astype(np.int32)
            few = len(ids)*2 < len(a)
            have = self.moving[k] = a, ids if few else None, np.ascontiguousarray(a[ids] if few else a)
        return have[1:]

    def on(self, weights):
        """効いている表情 → (数, 差の配列, 強さ, 持っておく物)"""
        L = [(self.key(k), v) for k, v in weights.items() if k in self.surf.part.keys and abs(v) > 1e-4]
        at = (ct.c_void_p*max(1, len(L)))(*[a.ctypes.data for a, _ in L])
        return len(L), at, np.array([v for _, v in L], np.float32), L

    def key(self, k):
        if k not in self.keys:
            self.keys[k] = np.ascontiguousarray(self.surf.part.keys[k], np.float32)
        return self.keys[k]

    def frame(self, lib, M, weights, x, x1, x2, offset2):
        nk, at, value, keep = self.on(weights)
        r = Result()
        lib.hq_frame(ct.byref(self.c), nk, at, value.ctypes.data, M.ctypes.data, x.ctypes.data, None if x1 is None else x1.ctypes.data, None if x2 is None else x2.ctypes.data, offset2, ct.byref(r))
        if not r.finite:
            raise ValueError(f"{self.name} の変形後の頂点に有限でない値があります")
        return r

    def events(self, r, f):
        face = self.surf.faces
        if r.collapsed:
            yield dict(kind="collapse", frame=f, part=self.name, face=int(face[r.collapse_at]), count=r.collapsed, ratio=round(float(r.collapse), 5))
        if r.stretched:
            yield dict(kind="stretch", frame=f, part=self.name, face=int(face[r.stretch_at]), count=r.stretched, ratio=round(float(r.stretch), 5))
        if r.spiked:
            yield dict(kind="vertex", frame=f-1, part=self.name, vertex=int(r.spike_at), count=r.spiked, mm=round(m_to_mm(r.spike), 3))


def ready(surf):
    """面を渡す形。補正の試しは部品の頂点・表情の配列を差し替えるので、元と違う配列になっていたら渡し直す"""
    q = surf.__dict__.get("fast")
    if q is None or q.source is not surf.part.V:
        q = Fast(surf)
        q.source = surf.part.V
        surf.fast = q
    return q


def shaped(surf, weights):
    """効いている表情を hq_move へ渡す形 → (部品, 数, 差, 番号, 点の数, 強さ, 計算の桁, 配列の持ち主)。使えない桁なら None。
    差と番号は場所だけを渡すので、計算が終わるまで最後の1つも手放さない。別のスレッドが同じ表情を同時に準備すると、控えの側は入れ替わる"""
    p, q, on = surf.part, ready(surf), []
    for k, v in weights.items():
        if k in p.keys and abs(v) > 1e-4:
            a = p.keys[k]
            wide = a.dtype == np.float64
            if not wide and a.dtype != np.float32:
                return None
            # NumPy は、Python の数なら配列の桁に合わせ、64ビットの NumPy の数なら64ビットで計算する
            on.append((*q.parts(k), float(v), 1 if wide else 2 if type(v) is not float and np.asarray(v).dtype == np.float64 else 0))
    table = lambda L: (ct.c_void_p*max(1, len(L)))(*[None if a is None else a.ctypes.data for a in L])
    ids, keys = table([i for i, *_ in on]), table([d for _, d, *_ in on])
    size, value, kind = np.array([len(d) for _, d, *_ in on], np.int32), np.array([v for *_, v, _ in on], np.float64), np.array([k for *_, k in on], np.uint8)
    return q, len(on), keys, ids, size, value, kind, on


def vertices(surf, M, weights):
    """Surface.vertices_numpy と1ビットも変わらない頂点 (n,3) float32。使えないときは None"""
    lib = native()
    p = surf.part
    if lib is None or M is None or M.dtype != np.float32 or not len(p.V):
        return None
    got = shaped(surf, weights)
    if got is None:
        return None
    q, n, keys, ids, size, value, kind, hold = got
    x = np.empty((q.n, 3), np.float32)
    M = np.ascontiguousarray(M.reshape(len(M), 12))
    if not lib.hq_move(ct.byref(q.c), n, keys, ids, size.ctypes.data, value.ctypes.data, kind.ctypes.data, M.ctypes.data, x.ctypes.data):
        raise ValueError(f"{p.name} の変形後の頂点に有限でない値があります")
    return x


class Dress(ct.Structure):
    _fields_ = [(n, ct.c_void_p) for n in ("p", "keys", "ids", "count", "value", "kind", "M", "tri", "weld", "out")]+[
        (n, ct.c_int32) for n in ("nk", "nt", "groups", "stride", "finite", "pad")]


def dress(rows, threads):
    """動かした頂点と、geom.normals と同じ向きを、描画の頂点の並びへ直接書く → 書けたか。
    rows: [(Surface, 骨の行列 float32, 表情, 同じ位置とみなす点の番号 int32, 描く面 int32, 並び)]。並びは位置・陰影の向き・形の向きの順で始まる"""
    lib = native()
    if lib is None:
        return False
    hold, jobs = [], (Dress*len(rows))()
    for job, (surf, M, weights, weld, tri, out) in zip(jobs, sorted(rows, key=lambda r: -len(r[4]))):
        got = shaped(surf, weights) if M is not None and M.dtype == np.float32 else None
        if got is None:
            return False
        q, n, keys, ids, size, value, kind, _ = got
        M = np.ascontiguousarray(M.reshape(len(M), 12))
        hold.append((got, M, surf))
        job.p, job.keys, job.ids = ct.addressof(q.c), ct.addressof(keys), ct.addressof(ids)
        job.count, job.value, job.kind, job.M = (a.ctypes.data for a in (size, value, kind, M))
        job.tri, job.weld, job.out = tri.ctypes.data, weld.ctypes.data, out.ctypes.data
        job.nk, job.nt, job.groups, job.stride = n, len(tri), int(weld.max(initial=-1))+1, out.strides[0]
    lib.hq_dress(jobs, len(rows), threads)
    for job, (_, _, surf) in zip(jobs, hold):
        if not job.finite:
            raise ValueError(f"{surf.part.name} の変形後の頂点に有限でない値があります")
    return True


def count(surf, v):
    """頂点 v での、つぶれた面と伸びた面の数。Surface.measure から数えた値と同じ。使えないときは None"""
    lib = native()
    kinds = {surf.area.dtype, surf.length.dtype}
    if lib is None or v.dtype != np.float32 or not len(v) or kinds not in ({np.dtype(np.float32)}, {np.dtype(np.float64)}):
        return None
    v = np.ascontiguousarray(v)
    return int(lib.hq_count(ct.byref(ready(surf).c), v.ctypes.data, surf.area.dtype == np.float64))


def scan(stage, plan, surfaces, threads=None):
    from .audit import OFFSET, bones, frame_data
    lib = native()
    if lib is None:
        return None
    rig = stage.rig
    driven = {k: np.broadcast_to(np.ravel(a), (plan.F,)) for k, a in stage.base.drive(plan.D).items()}
    fast = [Fast(s) for s in surfaces]
    for q in fast:                                   # 表情の配列は、スレッドへ分ける前にそろえる
        for k in q.surf.part.keys:
            if k in plan.w or k in driven:
                q.key(k)
    offset2 = OFFSET**2

    def block(shot, start, a, b):
        """a〜b の候補。頂点の跳びは前の2コマも要るので、カットの中で2コマ手前から始める"""
        at = max(start, a-2)
        old = [[np.empty((q.n, 3)) for _ in range(3)] for q in fast]
        out = []
        for f in range(at, b):
            M, w = frame_data(stage, plan, shot, f, driven)
            M = np.ascontiguousarray(M.reshape(len(M), 12), np.float64)
            i = f-at
            for q, x in zip(fast, old):
                r = q.frame(lib, M, w, x[i % 3], x[(i-1) % 3] if i > 1 else None, x[(i-2) % 3] if i > 1 else None, offset2)
                if f >= a:
                    out.extend(q.events(r, f))
        return out

    events, jobs = [], []
    n = threads or min(12, max(1, (os.cpu_count() or 2)//2))
    with ThreadPoolExecutor(n) as pool:
        for shot, (start, count) in zip(plan.shots, film.shot_frames(plan.shots, plan.fps)):
            frames = slice(start, start+count)
            events.append(list(bones(rig, plan.D[:, frames], plan.P[:, frames], start, stage.scale)))
            jobs.append([pool.submit(block, shot, start, a, min(a+BLOCK, start+count)) for a in range(start, start+count, BLOCK)])
        out = []
        for bone, rows in zip(events, jobs):
            out += bone
            for job in rows:
                out += job.result()
    return sorted(out, key=lambda x: x["frame"])
