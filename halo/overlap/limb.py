# Copyright (c) 2026 Lida
"""布が挟まれないよう、腕などを、体・ほかの布から布の厚み分だけ離す。付け根の関節を中心に、最小の回転で。先の関節の曲げは変えない"""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial.transform import Rotation as Q
from ..core.geom import Tree
from .person import Motion
from .sheet import face_normal


def family(rig, bone):
    k = {rig.i[bone]}
    for i in range(len(rig.p)):
        if rig.p[i] in k: k.add(i)
    return sorted(k)


def spread(motion, bones, cloths, need, most, rounds=5, say=lambda *_: None):
    """bones: 回す骨。cloths: {名前: (部品, 面)}（need に書いた布と、よける相手の布）。need: {名前: 空けたい m} → (動き, {骨: 角度・先の移動・がたつき})"""
    b, r = motion.base, motion.base.rig; D0, P0 = motion.D, motion.P; D, P = D0.copy(), P0.copy(); F = len(motion); fam = {q: family(r, q) for q in bones}; w = {n: {q: sum((v for a, v in p.W.items() if r.i[a] in fam[q]), np.zeros(len(p.V))) for q in bones} for n, (p, _) in cloths.items()}; sw = {q: sum((np.asarray(v, "f8") for a, v in b.face.W.items() if r.i[a] in fam[q]), np.zeros(len(b.face.V))) for q in bones}
    mine = {(n, q): w[n][q] > .5 for n in cloths for q in bones}; TK = {q: b.face.T[(sw[q][b.face.T] < .02).all(1)] for q in bones}; total = {q: np.zeros((F, 3)) for q in bones}; short = {q: 0. for q in bones}
    for step in range(rounds):
        now = Motion(b, D, P, motion.fps); X = {n: now.at(p).astype("f4") for n, (p, _) in cloths.items()}; skin = now.at(b.face).astype("f4"); root = now.root

        def one(f):
            o = {}
            for q in bones:
                C = [(skin[f], TK[q]), *((X[n][f], t[~mine[n, q][t].any(1)]) for n, (_, t) in cloths.items())]; a = np.cumsum([0] + [len(c[0]) for c in C]); V = np.concatenate([c[0] for c in C]).astype("f8"); T = np.concatenate([c[1] + i for c, i in zip(C, a)]); tr = Tree(V, T); S = P[r.i[q], f] - root[f]; best = np.zeros(3); top = 0.
                for n, gap in need.items():
                    A = X[n][f][mine[n, q]].astype("f8"); A = A[np.linalg.norm(A - S, axis=1) > .16]
                    if not len(A): continue
                    c, t = tr.near(A); N = face_normal(V, T[t]); h = ((A - c) * N).sum(1); l = np.linalg.norm(A - c, axis=1); h = np.where(h < 0, -l, l); m = (h < gap) & (h > -.006)
                    if m.any(): k = np.flatnonzero(m)[np.argsort(h[m])[:12]]; j = A[k] - S; v = np.cross(j, N[k]) * ((gap - h[k]) / (j ** 2).sum(1))[:, None]; x = v[np.argmax(np.linalg.norm(v, axis=1))]; best = x if np.linalg.norm(x) > np.linalg.norm(best) else best; top = max(top, gap - h[m].min())
                o[q] = best, top
            return o
        with ThreadPoolExecutor(3) as e: O = list(e.map(one, range(F)))
        for q in bones:
            short[q] = max(o[q][1] for o in O); total[q] = total[q] + np.stack([o[q][0] for o in O]); a = np.linalg.norm(total[q], axis=1); keep = gaussian_filter1d(maximum_filter1d(a, 5), 1.5); way = gaussian_filter1d(total[q], 2., axis=0); way /= np.maximum(np.linalg.norm(way, axis=1), 1e-9)[:, None]; v = way * np.minimum(keep, np.radians(most))[:, None]; M = Q.from_rotvec(v).as_matrix(); S = P0[r.i[q]]
            for k in fam[q]: D[k] = M @ D0[k]; P[k] = S + np.einsum("fij,fj->fi", M, P0[k] - S)
            total[q] = v
        say(f"離す {step + 1}/{rounds} 足りない最大 mm " + "・".join(f"{q} {short[q] * 1000:.1f}" for q in bones))
    shake = lambda A, i: round(float(np.linalg.norm(np.diff(A[i], 2, axis=0), axis=1).max(initial=0) * 1000), 1); tip = {q: max(fam[q], key=lambda k: float(np.linalg.norm(r.H[k] - r.H[r.i[q]]))) for q in bones}
    return Motion(b, D, P, motion.fps), {q: dict(開いた角度=round(float(np.degrees(np.linalg.norm(total[q], axis=1).max())), 1), 先の移動mm=round(float(np.linalg.norm(P[tip[q]] - P0[tip[q]], axis=1).max() * 1000), 1), 先のがたつきmm=[shake(P0, tip[q]), shake(P, tip[q])]) for q in bones}
