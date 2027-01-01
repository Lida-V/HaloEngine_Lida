# Copyright (c) 2026 Lida
"""動かしたときに新しく裏返る面を数え、それを作る直しだけを外す。

数え方は halo check の M20 と同じで、外から見えない所と、揺れる布（骨を止めた形）も数える。
どの姿勢でも、直す前より1面も増やさない。直しは1か所ずつ外し、いちばん減る物から選ぶ。
布の裏を寄せる直しは部品全体に1つなので、外す前に、裏返らない強さまで弱める"""
import time
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

from . import find, fix

MORE = {"首をひねる": (-75, -60, -45, -30, 30, 45, 60, 75), "首を前へ倒す": (-30, 20, 40)}      # 標準の姿勢へ足す角度。襟は、標準の30・60度の間でも裏返る
SAME = .002         # 直す前から裏返っている面とみなす、立ち姿での距離 m
NEAR = .02          # 裏返った面の原因とみなす、直した場所までの距離 m
WEAK = (.3, .5, .7, 1.)      # 布の裏を寄せる直しを弱めるときの、残す厚みの下限 mm


def poses(b):
    """人物 b の姿勢を、計算役へ渡せる形で → (骨の表, [(名前, 骨の回転, 骨の位置, 補正の量)])"""
    from ..body import drive
    from ..quality import pose as Q
    K = {k.name: k for k in Q.standard(b.rig)}; K.update({k.name: k for k in Q.standard(b.rig, MORE) if k.group in MORE}); Q.corrected(K.values(), b.rig, drive); s = Q.Skin({}, b.rig)
    return SimpleNamespace(i=dict(b.rig.i), H=np.array(b.rig.H)), [(k.name, *s.solve(k), k.all) for k in K.values()]


def turned(p, rig, P, only=None):
    """部品 p が裏返る面 → {姿勢の番号: 立ち姿での面の中心}。only この番号の姿勢だけ"""
    from ..quality import pose as Q
    from ..quality.topo import Topo
    s = Q.Skin({p.name: p}, rig); r = {}
    if p.name not in s.A or not len(p.T): return r
    t = Topo(p); mb = s.main(p.name)[p.T]
    for i in range(len(P)) if only is None else only:
        _, D, X, keys = P[i]; f, _ = Q.turned(t, np.einsum("fab,fb->fa", D[mb].mean(1), t.N), s.move(p, D, X, keys))
        if f.any(): r[i] = p.V[p.T[f]].mean(1)
    return r


def excess(a, z):
    """a（直す前）より z で増えた姿勢 → {姿勢の番号: 増えた数}"""
    return {i: len(x) - len(a.get(i, ())) for i, x in z.items() if len(x) > len(a.get(i, ()))}


def pick(ops, keep):
    """操作の列から、keep に入っている物だけを残す。keep は (操作の番号, 場所の番号か None) の集まり"""
    out = []
    for i, q in enumerate(ops):
        if "spots" not in q:
            if (i, None) in keep: out.append(q)
        elif s := [x for j, x in enumerate(q["spots"]) if (i, j) in keep]: out.append({**q, "spots": s})
    return out


def harm(p):
    """直しで増やしてはいけない種類ごとの数（交差は別に比べ、向きは見るだけ）"""
    return {k: v[0] for k, v in find.places(find.topo(p), None).items() if k not in ("交差", "向き")}


def calm(job):
    """部品1つの直し ops から、裏返りを増やす物を外す（計算役が呼ぶ）→ {name, ops, off: [(外した操作, 裏返った姿勢)], weak: 弱めた後の厚みの下限 か None, late}"""
    p, ops, rig, P = job["part"], list(job["ops"]), job["rig"], job["poses"]; weak = own = None; until = time.time() + job["seconds"]; late = False
    make = lambda k: fix.trial(p, pick(ops, k)); a = turned(p, rig, P); keep = [(i, j) for i, q in enumerate(ops) for j in (range(len(q["spots"])) if "spots" in q else (None,))]; full = tuple(keep); off = []
    z = turned(make(keep), rig, P); bad = excess(a, z)
    while bad and keep:
        X = [z[i][cKDTree(a[i]).query(z[i])[0] > SAME] if i in a else z[i] for i in bad]; X = np.concatenate(X) if sum(map(len, X)) else np.concatenate([z[i] for i in bad]); tree = cKDTree(X)
        far = {u: 0. if u[1] is None else float(tree.query(np.asarray(ops[u[0]]["spots"][u[1]][:3], float))[0]) for u in keep}; near = [u for u in keep if far[u] < NEAR] or [min(keep, key=far.get)]
        if time.time() > until: gone, late = near, True      # 時間が無ければ、近い物をまとめて外す（増やすよりは、直さない方を採る）
        else:
            R = []
            for u in near:
                q = make([v for v in keep if v != u]); R.append((sum(excess(a, turned(q, rig, P, bad)).values()), len(find.own(find.topo(q))["i"]), u))
            n, m, u = min(R, key=lambda x: (x[:2], full.index(x[2]))); gone, q = [u], ops[u[0]]
            for least in WEAK if q["op"] == "shell" else ():      # 外したときと同じだけ裏返りが減り、交差も減る強さがあれば、弱めて残す
                if least <= q["least"]: continue
                ops[u[0]] = {**q, "least": least}; x = make(keep)
                if sum(excess(a, turned(x, rig, P, bad)).values()) <= n and len(find.own(find.topo(x))["i"]) < m:
                    own = harm(p) if own is None else own      # 弱めた厚みで、つぶれなどが新しくできることがある
                    if all(v <= own.get(k, 0) for k, v in harm(x).items()): gone, weak = [], least; break
                ops[u[0]] = q
        off += [(u, P[max(bad, key=bad.get)][0]) for u in gone]; keep = [u for u in keep if u not in gone]; z = turned(make(keep), rig, P); bad = excess(a, z)
    for u in [u for u, _ in off][:-1] if not late else ():      # 先に外した物は、後の物を外した今なら無害なことがある
        if time.time() > until: break
        k = [v for v in full if v in keep or v == u]
        if not excess(a, turned(make(k), rig, P)) and len(find.own(find.topo(make(k)))["i"]) < len(find.own(find.topo(make(keep)))["i"]): keep = k; off = [x for x in off if x[0] != u]
    return dict(name=p.name, ops=pick(ops, keep), off=[(ops[i]["op"], w) for (i, _), w in off], weak=weak if any(q["op"] == "shell" and q["least"] == weak for q in pick(ops, keep)) else None, late=late)
