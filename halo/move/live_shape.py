# Copyright (c) 2026 Lida
"""ゲームの1コマ分の姿勢補正。engine/halo_shape.cpp の LiveJob に対応。"""
import ctypes as ct

import numpy as np

from . import live_pose
from ..core import render


class Job(ct.Structure):
    _fields_ = [("shape", ct.c_void_p), ("vertices", ct.c_void_p)] + [
        (name, ct.c_int) for name in "first count all base turns both runs".split()
    ] + [("ranges", ct.c_int*12)]


class Buffer:
    """描画器ごとに確保。キーの配列は形と法線で共用する。"""
    def __init__(self, lib):
        self.lib = lib
        self.apply = lib.hp_live_shapes
        self.apply.argtypes = [ct.c_int, ct.POINTER(Job), ct.c_void_p, ct.c_void_p]
        self.apply.restype = None
        self.register = lib.hp_normal_key
        self.register.argtypes = [ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_void_p]
        self.register.restype = ct.c_int
        self.jobs = (Job*32)()
        self.ids = np.empty(256, np.int32)
        self.weights = np.empty(256, np.float64)

    def normal(self, shape, name, t):
        cache = shape._normal_ids
        saved = cache.get(name)
        if saved is not None and saved[0] is t:
            return saved[1]
        # 倍精度以外の積や重複行はNumPyの演算規則を使う。
        i, d = t
        if not len(i):
            return None
        if (d.dtype != np.float64 or d.shape != (len(i),3) or i.ndim != 1 or
                i.dtype.kind not in "iu" or i.max() >= len(shape.V) or i.min() < 0):
            return None
        rows = np.ascontiguousarray(i, np.int32)
        values = np.ascontiguousarray(d)
        key = self.register(shape.h, len(i), rows.ctypes.data, values.ctypes.data)
        if key < 0:
            return None
        cache[name] = t, key
        return key

    def turns(self, q, w):
        # Shape.turn と同じ順に単独の補正、次に組合せを足す。
        if not q.turns:
            return [], 0
        if not hasattr(q, "_normal_ids"):
            q._normal_ids = {}
        keys = [(self.normal(q, k, q.turns[k]), v) for k,v in w.items() if k in q.turns]
        base = len(keys)
        if base:
            normals = q.part.nkeys
            for k,t in normals.items():
                if "*" not in k:
                    continue
                a,b = k.split("*")
                v = w.get(a,0.)
                if not v:
                    continue
                if b:
                    factor = w.get(b,0.)
                else:
                    if any(m.startswith(k) and m != k and w.get(m[len(k):],0.) > 0
                           for m in normals):
                        continue
                    factor = max(0.,1.-v)
                weight = 4*v*factor
                if weight > 1e-4:
                    keys.append((self.normal(q,k,t),weight))
        return keys, base

    def run(self, renderer, changes):
        if len(changes) > len(self.jobs):
            self.jobs = (Job*(2*len(changes)))()
        j = 0
        for slot,(q,w,mesh,a) in enumerate(changes):
            q.register(w)
            normals, base = self.turns(q,w)
            if any(key is None for key,_ in normals):
                return render._batch(renderer,changes)
            end = j + len(w) + len(normals)
            if end > len(self.ids):
                self.ids.resize(2*end, refcheck=False)
                self.weights.resize(2*end, refcheck=False)
            job = self.jobs[slot]
            job.shape, job.vertices = q.h, a.ctypes.data
            job.first, job.count, job.all = j, len(w), q.all
            job.base, job.turns = base, len(normals)
            job.both = bool(getattr(q.part,"nform",False))
            for k,weight in w.items():
                self.ids[j], self.weights[j] = q.keys[k][1], weight
                j += 1
            for key,weight in normals:
                self.ids[j], self.weights[j] = key, weight
                j += 1
        self.apply(len(changes), self.jobs, self.ids.ctypes.data, self.weights.ctypes.data)
        for slot,(q,w,mesh,a) in enumerate(changes):
            job = self.jobs[slot]
            ranges = job.ranges
            for k in range(0,2*job.runs,2):
                renderer._upload(mesh,a,None,ranges[k],ranges[k+1])
                if k:
                    renderer.upload_stats["previous_bytes"] += (ranges[k]-ranges[k-1])*a.itemsize
            q.all = False
            renderer.shape[q.part.name] = w


def batch(renderer, changes):
    # 同じ部品が複数回届いた場合、従来は全ての形を解いた後で法線だけを順に加える。
    # 独立した部品だけを一括で処理する。
    if len({q.h for q,_,_,_ in changes}) != len(changes):
        return render._batch(renderer, changes)
    buf = getattr(renderer,"_live_shapes",None)
    if buf is None or buf.lib is not renderer.d:
        buf = renderer._live_shapes = Buffer(renderer.d)
    buf.run(renderer,changes)


def pose(r, base, D, P, root, weights, tolerance):
    """ゲームの1コマ専用。キーの閾値と累積誤差の判定は Renderer と共通。"""
    if (not tolerance or not live_pose.enabled or D.shape[1]!=1 or
            getattr(r,"partial_uploads",None)!="auto" or
            not hasattr(r.d,"hp_live_shapes") or not hasattr(r.d,"hp_normal_key")):
        return r.pose(base,D,P,0,root,weights,tolerance=tolerance)
    submit=getattr(r,"_submit_pose",None)
    if submit is not None:
        return submit(_live,r,base,D,P,root,weights,tolerance)
    return _live(r,base,D,P,root,weights,tolerance)


def _live(r,base,D,P,root,weights,tolerance):
    r._bind()
    r._posed = base
    w = {k:float(np.ravel(v)[0]) for k,v in base.drive(D).items()}
    for k,v in (weights or {}).items():
        w[k] = w.get(k,0.) + float(v)
    active = [(k,v) for k,v in w.items() if abs(v)>1e-4]
    changes = []
    for p in base.parts.values():
        if not p.keys or p.name not in r.mesh:
            continue
        current = {k:v for k,v in active if k in p.keys}
        prev = r.shape.get(p.name,{})
        if current == prev:
            continue
        q = r._shape(p)
        if prev and current and q.within(prev,current,tolerance):
            continue
        mesh,a = r.mesh[p.name]
        changes.append((q,current,mesh,a))
    if changes:
        batch(r,changes)
    M = base.rig.matrices(D,P,0,root)
    r.bones(M)
    return M
