# Copyright (c) 2026 Lida
"""2人でつなぐ手の、指と手のひらが相手の手・手首・袖の面を抜ける所を数える。
重なりの深さの上限だけで合否を決めると、つないだ手どうしの浅い貫通を見逃すので、面と辺の交差を直接調べる。"""
from collections import defaultdict

import numpy as np

from ..core.coords import m_to_mm
from ..move import audit

HAND = "Hand", "Thumb", "Index", "Middle", "Ring", "Little"
THIN = .22                      # 前腕の長さに対する、体に沿う布とみなす軸からの距離。これより外は広い袖
SKIN_MM = .3                    # 計算の丸めとみなす深さ


def _faces(s, sd, snug=False):
    """手と前腕（手甲・袖も）の面 [(部品, 計算, 三角, 三角ごとの骨)]。snug: 広い袖を除く"""
    out = []
    a, b = s.rig.H[s.rig.i["Hand."+sd]], s.rig.H[s.rig.i["Forearm."+sd]]
    for p in s.base.parts.values():
        if not p.W or not len(p.T) or p.name in getattr(s.base, "helpers", ()) or not any(m.visible for m in p.mats):
            continue
        names = [n for n in p.W if n in s.rig.i]
        top = np.array(names, object)[np.argmax([np.asarray(p.W[n], float).ravel() for n in names], 0)]
        ok = np.array([n.endswith("."+sd) and n.split(".")[0].split("Twist")[0].rstrip("0123456789") in HAND+("Forearm",) for n in top])
        if snug:
            u = ((p.V-a)@(b-a))/((b-a)@(b-a))
            ok &= (u < -.05) | (np.linalg.norm(p.V-a-u[:, None]*(b-a), axis=1) < THIN*np.linalg.norm(b-a))
        t = np.flatnonzero(ok[p.T].all(1))
        if len(t):
            out.append((p, audit.Surface(p, s.rig, s.scale), p.T[t], top[p.T[t][:, 0]]))
    return out


def _world(s, p, f, L):
    M = s.rig.matrices(p.D, p.P, f, p.root[f])
    w = {k: x[f] if np.ndim(x) else x for k, x in p.w.items()}
    V, T, B, n = [], [], [], 0
    for q, sf, t, b in L:
        v = sf.vertices(M, w)
        u = np.unique(t)
        g = np.full(len(v), -1)
        g[u] = np.arange(len(u))
        V.append(v[u])
        T.append(g[t]+n)
        B.append(b)
        n += len(u)
    return np.concatenate(V), np.concatenate(T), np.concatenate(B)


def cross(A, B):
    """A の三角の辺が、B の三角を抜ける所 → [(A の三角, B の三角, 抜けた先の深さ)]"""
    a, b = A[0][A[1]], B[0][B[1]]
    la, ha, lb, hb = a.min(1), a.max(1), b.min(1), b.max(1)
    i = np.flatnonzero((la < hb.max(0)).all(1) & (ha > lb.min(0)).all(1))
    j = np.flatnonzero((lb < ha.max(0)).all(1) & (hb > la.min(0)).all(1))
    if not len(i) or not len(j):
        return np.zeros((0, 3))
    I, J = [], []
    # 近い三角どうしをまとめ、まとまりを囲む箱に掛かる相手だけと比べる
    mid = (la[i]+ha[i])/2
    cell = np.floor((mid-mid.min(0))/.012).astype(int)
    i = i[np.lexsort(cell.T)]
    for c in np.array_split(i, max(1, len(i)//48)):
        k = j[((lb[j] < ha[c].max(0)) & (hb[j] > la[c].min(0))).all(1)]
        if not len(k):
            continue
        x, y = np.nonzero(((la[c][:, None] < hb[k][None]) & (ha[c][:, None] > lb[k][None])).all(2))
        I.append(c[x])
        J.append(k[y])
    if not I:
        return np.zeros((0, 3))
    I, J = np.concatenate(I), np.concatenate(J)
    q = b[J]
    u, v = q[:, 1]-q[:, 0], q[:, 2]-q[:, 0]
    N = np.cross(u, v)
    n = N/np.maximum(np.linalg.norm(N, axis=1), 1e-15)[:, None]
    uu, uv, vv = (u*u).sum(1), (u*v).sum(1), (v*v).sum(1)
    D = np.maximum(uu*vv-uv*uv, 1e-20)
    out = []
    for k in range(3):
        p, d = a[I, k], a[I, (k+1) % 3]-a[I, k]
        den = (d*N).sum(1)
        t = ((q[:, 0]-p)*N).sum(1)/np.where(abs(den) < 1e-15, 1e-15, den)
        x = p+d*t[:, None]-q[:, 0]
        xu, xv = (x*u).sum(1), (x*v).sum(1)
        g, h = (vv*xu-uv*xv)/D, (uu*xv-uv*xu)/D
        ok = (t >= 0) & (t <= 1) & (g >= 0) & (h >= 0) & (g+h <= 1)
        out.append(np.c_[I, J, np.maximum(-((p-q[:, 0])*n).sum(1), -((p+d-q[:, 0])*n).sum(1))][ok])
    return np.concatenate(out)


def _hand(base, sd):
    """手と前腕の面と重み [(点, {骨: 重み}, 三角, 三角ごとの骨)]。場面を作らずに、手だけを動かして調べる時に使う"""
    out = []
    for p in base.parts.values():
        if not p.W or not len(p.T) or p.name in getattr(base, "helpers", ()) or not any(m.visible for m in p.mats):
            continue
        names = [n for n in p.W if n in base.rig.i]
        W = np.stack([np.asarray(p.W[n], float).ravel() for n in names])
        top = np.array(names, object)[W.argmax(0)]
        ok = np.array([n.endswith("."+sd) and n.split(".")[0].split("Twist")[0].rstrip("0123456789") in HAND+("Forearm",) for n in top])
        t = np.flatnonzero(ok[p.T].all(1))
        if len(t):
            u = np.unique(p.T[t])
            g = np.full(len(p.V), -1)
            g[u] = np.arange(len(u))
            w = W[:, u]/np.maximum(W[:, u].sum(0), 1e-9)
            out.append((p.V[u], {n: x for n, x in zip(names, w) if x.any()}, g[p.T[t]], top[p.T[t][:, 0]]))
    return out


def girth(base):
    """前腕の太さ (手首側, ひじ側)。骨の座標。体に沿う布や手甲までを数え、広い袖は除く。測れなければ None"""
    r, out = base.rig, []
    a, b = r.H[r.i["Hand.L"]], r.H[r.i["Forearm.L"]]
    F = [(v, t, k) for v, _, t, k in _hand(base, "L")]
    if not F:
        return None
    v = np.concatenate([x[np.unique(t[[n.startswith("Forearm") for n in k]])] for x, t, k in F])
    u = (v-a)@(b-a)/((b-a)@(b-a))
    d = np.linalg.norm(v-a-u[:, None]*(b-a), axis=1)
    thin = THIN*np.linalg.norm(b-a)
    for x, y in ((.02, .35), (.45, 1.)):
        m = (u > x) & (u < y) & (d < thin)
        if m.sum() < 8:
            return None
        out.append(float(np.percentile(d[m], 97)))
    return tuple(out)


def grip_pose(rig, F, lead, grip, h, curl, away):
    """つないだ手の面を、触れる点を原点にして作る。curl: 指を閉じた割合、away: 親指の開き"""
    from . import pair as q
    sd = "L" if lead else "R"
    R, at = q.frames(rig, sd, lead, grip, h)
    G = {b: np.eye(3)[None].copy() for b in rig.names}
    for b in rig.names:
        if b.endswith("."+sd) and b.startswith(("Hand", "Forearm")):
            G[b] = R[None].copy()
    w = np.ones(1)
    q.fingers(rig, dict(mix=[dict(left="open", right="open", weight=dict(left=w, right=w))]), G, np.arange(1), 1)
    H = [dict(side=sd, w=w, curl=w*curl, grip=grip, lead=lead, h=h, away=away)]
    q.clasp(rig, G, H)
    q.thumbs(rig, G, H)
    D, P = rig.fk(G, np.zeros((1, 3)))
    o = P[rig.i["Hand."+sd], 0]+R@at
    k, turn = (1., np.eye(3)) if lead else (h, np.diag([-1., -1., 1.]))
    V, T, B, n = [], [], [], 0
    for v, W, t, b in F:
        x = sum(w_[:, None]*(P[rig.i[c], 0]+(v-rig.H[rig.i[c]])@D[rig.i[c], 0].T) for c, w_ in W.items())
        V.append((x-o)@turn.T*k)
        T.append(t+n)
        B.append(b)
        n += len(v)
    return np.concatenate(V), np.concatenate(T), np.concatenate(B)


def depth(A, B):
    """手どうしの、指が抜けた所のいちばん深い量。無ければ 0"""
    d = 0.
    for X, Y in ((A, B), (B, A)):
        k = np.flatnonzero([not n.startswith("Forearm") for n in X[2]])
        r = cross((X[0], X[1][k]), Y)
        d = max(d, float(r[:, 2].max()) if len(r) else 0.)
    return d


def opening(base, grip, h):
    """指を閉じる途中で相手の手へ入らない、親指の開き [主役, 相手]。既定で当たらなければ、既定のまま"""
    from itertools import product
    from .pair import AWAY
    F = {s: _hand(base, s) for s in "LR"}
    if not F["L"] or not F["R"]:
        return [AWAY[0]]*2
    seen, best = {}, None
    def one(lead, c, a):
        k = lead, c, a
        if k not in seen:
            seen[k] = grip_pose(base.rig, F["L" if lead else "R"], lead, grip, h, c, a)
        return seen[k]
    for i, j in sorted(product(range(len(AWAY)), repeat=2), key=sum):
        d = 0.
        for c in (0., .5, .75, .25, .85, .1):
            d = max(d, depth(one(True, c, AWAY[i]), one(False, c, AWAY[j])))
            if best is not None and d >= best[0]:
                break
        if best is None or d < best[0]:
            best = d, [AWAY[i], AWAY[j]]
        if d == 0:
            break
    return best[1]


def check(s, plans, other, side=False, frames=None, hands=None, snug=False):
    """[dict(who 抜けた指の持ち主, finger 骨, into 相手の骨, frame いちばん深いコマ, frames コマの数, depth_mm)]。深い順"""
    a, b = plans["main"], plans[other]
    got = defaultdict(dict)
    for x, y in hands or ((("L", "R"),) if side else (("L", "R"), ("R", "L"))):
        X, Y = _faces(s, x, snug), _faces(s, y, snug)
        for f in range(0, a.F, 2) if frames is None else frames:
            A, B = _world(s, a, f, X), _world(s, b, f, Y)
            for who, P, Q in (("main", A, B), (other, B, A)):
                k = np.flatnonzero([not n.startswith("Forearm") for n in P[2]])
                for i, j, d in cross((P[0], P[1][k]), Q):
                    key = who, P[2][k][int(i)], Q[2][int(j)]
                    got[key][int(f)] = max(got[key].get(int(f), 0.), float(m_to_mm(d)))
    out = []
    for (who, n, m), v in got.items():
        f = max(v, key=v.get)
        if v[f] > SKIN_MM:
            out.append(dict(who=who, finger=n, into=m, frame=f, frames=len(v), depth_mm=round(v[f], 1)))
    return sorted(out, key=lambda q: -q["depth_mm"])
