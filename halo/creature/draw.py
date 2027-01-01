# Copyright (c) 2026 Lida
"""身体の定義と、描画用の骨組みをつなぐ。

  rig(m)              定義そのままの骨組み（節1つが骨1本）
  poses(m, st)        計算した姿勢 → その骨組みの回転 D と位置 P
  attach(rig, names)  すでにある骨組みへ写す。names は {骨: 節}。書かない骨は親と一緒に動く
  body(m)             太さの半径で作った簡単な体。形の無いうちに動きを見るため
"""
from types import SimpleNamespace

import numpy as np

from ..core.geom import Material, Part
from ..core.rig import Rig


def rig(m):
    st = m.fk(np.zeros((1, m.nq)), m.at[:1])
    bones = {}
    for k, n in enumerate(m.names):
        a = st["O"][k, 0]
        bones[n] = dict(head=a.tolist(), tail=(a+m.tip[k]).tolist(), parent=m.names[m.p[k]] if k else None)
    r = Rig(bones)
    return r


def poses(m, st, r=None):
    """→ D (骨,F,3,3), P (骨,F,3)。r を渡すと、その骨の並びにそろえる"""
    names = m.names if r is None else r.names
    pick = [m.i[n] for n in names]
    return st["R"][pick], st["O"][pick]


def attach(r, m, st, names, scale=1.):
    """{骨: 節} → 描画用の骨組みの (D, P)。骨の長さは描画用のまま。いちばん根元の写した骨を、節の位置へ置く。
    定義と描画用の休止姿勢の向きが違うときは、骨の向きの差だけ回してから合わせる"""
    lost = [f"{b}→{s}" for b, s in names.items() if b not in r.i or s not in m.i]
    if lost:
        raise ValueError("対応する骨か節がありません　"+" ".join(lost))
    F = st["O"].shape[1]
    D, P = np.empty((len(r.names), F, 3, 3)), np.empty((len(r.names), F, 3))
    root = next(b for b in r.names if b in names)
    for k, b in enumerate(r.names):
        p = r.p[k]
        if b in names:
            s = m.i[names[b]]
            D[k] = st["R"][s]@_between(r.T[k]-r.H[k], m.tip[s])
        else:
            D[k] = D[p] if p >= 0 else np.eye(3)
        P[k] = P[p]+np.einsum("fij,j->fi", D[p], r.H[k]-r.H[p]) if p >= 0 else r.H[k]
    move = st["O"][m.i[names[root]]]/scale-P[r.i[root]]
    return D, P+move


def _between(a, b):
    """向き a を b へ回す、いちばん小さい回転。描画用の休止姿勢から、定義の休止姿勢へ"""
    a, b = np.asarray(a, float)/np.linalg.norm(a), np.asarray(b, float)/np.linalg.norm(b)
    v, c = np.cross(a, b), float(a@b)
    if c < -1+1e-9:
        t = np.cross(a, [1., 0, 0] if abs(a[0]) < .9 else [0, 1., 0])
        t /= np.linalg.norm(t)
        return 2*np.outer(t, t)-np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3)+K+K@K/(1+c)


def body(m, around=10, along=4):
    """節ごとの丸い筒と、翼の面。→ export.glb と描画に渡せる {rig, parts}"""
    r = rig(m)
    st = m.fk(np.zeros((1, m.nq)), m.at[:1])
    mat = [Material("body", (.62, .66, .74), role="cloth"), Material("wing", (.78, .56, .50), role="cloth")]
    parts = {}

    def add(name, V, T, bone, k):
        parts[name] = Part(name, np.array(V, float), np.array(T, np.int64), [mat[k]], W={bone: np.ones(len(V))})
    for k, n in enumerate(m.names):
        a, tip, R = st["O"][k, 0], m.tip[k], m.radius[k]
        u = tip/m.length[k]
        x = np.cross(u, [0, 0, 1.] if abs(u[2]) < .9 else [1., 0, 0])
        x /= np.linalg.norm(x)
        y = np.cross(u, x)
        t = np.linspace(-np.pi/2, np.pi/2, 2*along+1)
        rows = [(a+u*(-R*.0+R*np.sin(q) if q < 0 else m.length[k]+R*np.sin(q)), R*np.cos(q)) for q in np.r_[t[1:along+1], t[along:-1]]]
        ang = np.linspace(0, 2*np.pi, around, endpoint=False)
        V = [a-u*R]+[c+w*(np.cos(b)*x+np.sin(b)*y) for c, w in rows for b in ang]+[a+u*(m.length[k]+R)]
        T, last = [], len(V)-1
        for i in range(around):
            j = (i+1) % around
            T.append([0, 1+j, 1+i])
            for q in range(len(rows)-1):
                p, s = 1+q*around, 1+(q+1)*around
                T += [[p+i, p+j, s+j], [p+i, s+j, s+i]]
            p = 1+(len(rows)-1)*around
            T.append([last, p+i, p+j])
        add(n, V, T, n, 0)
    for w in m.d.get("wings", ()):
        k = m.i[w["segment"]]
        a, b = (st["O"][k, 0]+m.place(w["segment"], v) for v in w["span"])
        front = np.array(w["front"], float)
        front /= np.linalg.norm(front)
        c0, c1 = w["chord"]
        n = np.cross(front, b-a)
        n = n/np.linalg.norm(n)*.004
        q = [a+front*c0*.25, a-front*c0*.75, b-front*c1*.75, b+front*c1*.25]
        add(w["id"]+"（翼）", [v+n for v in q]+[v-n for v in q], [[0, 1, 2], [0, 2, 3], [6, 5, 4], [7, 6, 4], [0, 4, 5], [0, 5, 1], [1, 5, 6], [1, 6, 2], [2, 6, 7], [2, 7, 3], [3, 7, 4], [3, 4, 0]], w["segment"], 1)
    return SimpleNamespace(rig=r, parts=parts, helpers=[])


def glb(m, st, path, fps, names=None, name="walk"):
    """計算した動きを、簡単な体と一緒に GLB へ書く"""
    from ..export import glb as write
    b = body(m)
    D, P = poses(m, st, b.rig)
    write(path, b, 1., [(name, D, P, fps)], keys=[])
    return path
