# Copyright (c) 2026 Lida
"""曲げた後の陰影の向き。骨の回転を混ぜた向きは、重みが急に変わる所（わき・肩）で、曲がった面の本当の向きと10〜40度ずれる。
形がなめらかでも、しわ・粒・よごれに見える。姿勢の補正のキーごとに、そのずれを打ち消す差を Part.nkeys に持たせ、描くときに補正と同じ量だけ足す。
    turn.set(base)      # 形と補正が決まった最後に1回。頭（表情で動く所）は触らない
    turn.set(base, part=布)      # 肌の補正をそのまま受け取った布（models の "follow": true）にも同じ直しを作る。無いと、曲げたときに立ち姿の折れ目の影が残る"""
import numpy as np
from ..core.geom import normals, ss, unit, weld


def skinned(p, r, D, P, X):
    """(曲げた点, 点ごとの骨の回転の混ぜ)"""
    A = np.zeros((len(X), 3, 3)); V = np.zeros_like(X)
    for n, w in p.W.items(): i = r.i[n]; q = np.flatnonzero(w > 0); A[q] += w[q, None, None] * D[i, 0]; V[q] += w[q, None] * ((X[q] - r.H[i]) @ D[i, 0].T + P[i, 0])
    return V, A


def gap(p, r, D, P, w, g, own):
    """この姿勢で、陰影の向きに足す差（休止の体の座標）と、直す前のずれ（度）"""
    X = p.V + sum((a * p.keys[k] for k, a in w.items() if k in p.keys and a > 1e-4), np.zeros_like(p.V)); V, A = skinned(p, r, D, P, X); n = own(X); ok = np.abs(np.linalg.det(A)) > .02; A[~ok] = np.eye(3)
    want = normals(V, p.T, g); now = unit(np.einsum("nij,nj->ni", A, n)); off = np.degrees(np.arccos(np.clip((want * now).sum(1), -1, 1))); d = unit(np.linalg.solve(A, want[..., None])[..., 0]) - n; d[~ok] = 0; return d, np.where(ok, off, 0)


def near(p, r, D, P, w, g, n0):
    """1つの関節だけを曲げた姿勢の gap を、結果が 0 にならない所（重みが混ざる所と、補正が動かす所）だけで計算する → (点の番号, 差)"""
    return _near(p, r, D, P, w, g, n0, {})


def _near(p, r, D, P, w, g, n0, masks):
    from types import SimpleNamespace as NS
    from ..core.geom import follow_normals
    delta = np.max(np.abs(D[:, 0] - np.eye(3)), axis=(1, 2))
    turned = tuple(n for n in p.W if delta[r.i[n]] > 1e-9)
    # 同じ骨を別の角度へ曲げても、重みが混ざる点は共通。
    if turned not in masks:
        m = sum((p.W[n] for n in turned), np.zeros(len(p.V)))
        masks[turned] = (m > 1e-5) & (m < 1 - 1e-5)
    act = masks[turned].copy()
    ks = {k: a for k, a in w.items() if k in p.keys and a > 1e-4}
    for k in ks:
        x, y, z = np.abs(p.keys[k]).T
        act |= np.maximum(np.maximum(x, y), z) > 1e-8
    # 縫い目を越えて1周広げ、その点の法線に必要な面を元の順に集める。
    a, b, c = p.T.T
    hot = np.zeros(g.max() + 1, bool)
    hot[g[act]] = True
    live = hot[g]
    hot[g[p.T[live[a] | live[b] | live[c]]]] = True
    act = hot[g]
    T = p.T[act[a] | act[b] | act[c]]
    use = np.zeros(len(p.V), bool)
    use[T] = True
    u = np.flatnonzero(use)
    if not len(u): return u, np.zeros((0, 3))
    at = np.full(len(p.V), -1); at[u] = np.arange(len(u)); sub = NS(V=p.V[u], T=at[T], W={n: v for n, x in p.W.items() if (v := x[u]).any()}, keys={k: p.keys[k][u] for k in ks}); gu = np.unique(g[u], return_inverse=True)[1].ravel(); N = None if p.N is None else unit(p.N[u]); own = lambda X: normals(X, sub.T, gu) if N is None else follow_normals(N, n0[u], normals(X, sub.T, gu))
    d = gap(sub, r, D, P, ks, gu, own)[0]; k = act[u]; return u[k], d[k]


def lit(b, deg):
    """うつむいた顔（上から見た顔）を、明るいまま見せる向きの差。素体の base.json の "face_light": {"down": 度} で使う。
    顔が下を向くと、頬から鼻までの面が光とほぼ平行になり、明暗の境が顔の中をさまよって、にじんだ影に見える。絵の顔は、うつむいても明るいまま。
    そこで、上から見る補正（AFXF_High25）と同じ量だけ、顔の前の面の向きを上へ起こす。あごの裏と首は起こさない（影のまま残す）。→ (点の番号, 向きの差)"""
    p = b.face; n = unit(np.asarray(p.N, float)); L = b.landmarks; z = p.V[:, 2]; chin, eye = float(np.asarray(L["chin"])[2]), float(np.asarray(L["eye"])[2]); head = np.clip(sum((np.asarray(w, float) for k, w in p.W.items() if k.startswith("Head")), np.zeros(len(z))), 0, 1)
    m = head * ss(-.75, -.35, n[:, 2]) * ss(chin - .010, chin + .004, z) * ss(-.35, .15, n[:, 0]); a = np.radians(deg) * m; up = np.array([0, 0, 1.]); t = up - n * n[:, 2:3]; t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    d = n * np.cos(a)[:, None] + t * np.sin(a)[:, None] - n; i = np.flatnonzero(np.linalg.norm(d, axis=1) > 1e-4); return i, d[i]


def down_keys(b, deg):
    """lit の差を持つ項目。真横では AFXF_High25 が弱まるので、真横の補正と重なる分を足して、同じ明るさに保つ"""
    i, d = lit(b, deg); return {"AFXF_High25": (i, d)} | {f"AFXF_High25*AFXF_Design90_{s}": (i, d * .7) for s in "LR" if f"AFXF_Design90_{s}" in b.face.keys}


def set(b, least=1., part=None):
    """b.face（part を渡すとその部品）の nkeys を作る。least 度より小さいずれは直さない"""
    from . import drive, fix
    from ..core.geom import follow_normals
    from ..see import stand
    p, r = part or b.face, b.rig; g = p.weld if p.weld is not None else weld(p.V, 1e-6); n0 = normals(p.V, p.T, g); p.nkeys = {}
    own = lambda X: normals(X, p.T, g) if p.N is None else follow_normals(unit(p.N), n0, normals(X, p.T, g))
    head = np.clip(sum((w for k, w in p.W.items() if k.startswith("Head")), np.zeros(len(p.V))) * 3, 0, 1)[:, None]
    def put(k, d): d = d * (1 - head); i = np.flatnonzero(np.linalg.norm(d, axis=1) > np.radians(least)); p.nkeys[k] = (i, d[i])
    left = p.V[:, 1:2] > 0
    if all(f"Pose.arm_down{d}.{s}" in p.keys for d in (78, 40) for s in "LR"):      # 腕を下ろす：立ち姿（70度）と少し開いた腕（50度）でちょうど合わせる
        Q = [stand(r, a) for a in (70., 50.)]; W = [{k: float(np.ravel(v)[0]) for k, v in drive(r, q[0]).items()} for q in Q]; R = [gap(p, r, q[0], q[1], w, g, own)[0] for q, w in zip(Q, W)]
        C = np.linalg.inv(np.array([[w.get(f"Pose.arm_down{d}.L", 0.) for d in (78, 40)] for w in W]))
        for s in "LR": x = [q * (left if s == "L" else ~left) for q in R]; [put(f"Pose.arm_down{d}.{s}", c[0] * x[0] + c[1] * x[1]) for d, c in zip((78, 40), C)]
    before, jobs, used = {}, [], {}
    def pose(q, s, deg=None):
        D, P = r.fk(fix.pose_G(r, q, deg, s), np.zeros((1, 3)))
        w = {k: float(np.ravel(v)[0]) for k, v in drive(r, D).items()}
        return D, P, w
    def add(k, old, f, D, P, w):
        live = [(a, v) for a, v in w.items() if a in p.keys and v > 1e-4]
        for a, _ in live: used[a] = p.keys[a]
        jobs.append((k, old, f, D, P, live, w.get(old, 0.), w.get(k, 0.)))
    for n, q in fix.poses().items():
        if q["group"] == "arm_down" or q.get("finger"): continue
        for s in "LR":
            k = f"Pose.{n}.{s}"
            if k not in p.keys: continue
            add(k, None, None, *pose(q, s))
            old, od = before.get((q["group"], s), (None, 0))
            before[q["group"], s] = (k, q["deg"])
            D, P, W = pose(q, s, (od + q["deg"]) / 2)
            f = 4 * W.get(k, 0.) * (W.get(old, 0.) if old else 1 - W.get(k, 0.))
            if f >= .2: add(k, old, f, D, P, W)
    if jobs:
        from ..core import stages
        # 腕を下ろす立ち姿とは別に保存。実際にこの姿勢で混ぜたキーだけを照合する。
        args = (p.V, p.T, p.N, list(p.W.items()), used, r.i, r.H, g, n0, head, least, jobs)
        result = stages.product("関節ごとの陰影", _joints, args) if len(jobs) * len(p.V) >= 100000 else _joints(*args)
        p.nkeys.update(result)
    down = ((getattr(b, "info", None) or {}).get("face_light") or {}).get("down")
    if down and p is b.face and p.N is not None and "AFXF_High25" in p.keys: p.nkeys.update(down_keys(b, float(down)))
    return p.nkeys


def _joints(V, T, N, weights, keys, indices, H, g, n0, head, least, jobs):
    from types import SimpleNamespace as NS
    p = NS(V=V, T=T, N=N, W=dict(weights), keys=keys)
    r = NS(i=indices, H=H)
    result, masks = {}, {}
    for k, old, f, D, P, live, prev, cur in jobs:
        i, d = _near(p, r, D, P, dict(live), g, n0, masks)
        if f is None:
            d *= 1 - head[i]
            j = np.linalg.norm(d, axis=1) > np.radians(least)
            result[k] = i[j], d[j]
            continue
        # 中間角では両端の直しを引いた残りだけを持つ。
        have = np.union1d(result[old][0], result[k][0]) if old else result[k][0]
        x = np.zeros((len(have), 3))
        _, a, b = np.intersect1d(have, i, assume_unique=True, return_indices=True)
        x[a] = d[b] * (1 - head[have[a]])
        for name, amount in ((old, prev), (k, cur)):
            if name: x[np.searchsorted(have, result[name][0])] -= result[name][1] * amount
        j = np.linalg.norm(x, axis=1) > np.radians(least)
        result[f"{old}*{k}" if old else f"{k}*"] = have[j], x[j] / f
    return result
