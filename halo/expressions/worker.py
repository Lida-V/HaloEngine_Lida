# Copyright (c) 2026 Lida
"""find.Pool の計算役。顔を持ったまま、頼まれた表情・直す案を1つずつ調べて返す"""
import pickle
import sys
import traceback

import numpy as np

from ..core.geom import Tree
from . import find, mend


class Desk:
    def __init__(s, look, poses): s.look, s.poses, s.held, s.tried, s.origin, s.first = look, poses, {}, {}, look, {}

    def do(s, q):
        if "keep" in q: s.look = s.look.with_parts(mend.trial(s.look.b, q["keep"])); s.tried = {}; s.held = {}; return True
        if not q.get("ops"): return [s.look.one(s.poses[i]) for i in q["poses"]]
        k = repr(q["ops"])      # 名前でなく中身で見分ける（同じ名前の別の案に、前の結果を使わない）
        if k not in s.tried: new = mend.trial(s.look.b, q["ops"]); s.tried = {k: (set(new), s.look.with_parts(new))}
        return [s.changed(*s.tried[k], i) for i in q["poses"]]

    def changed(s, new, look, i):
        """案を当てた顔で表情 i を調べる → (調べ直した部品, その部品が関わる崩れ)。形が変わらなければ None"""
        p = s.poses[i]
        if i not in s.held: s.held[i] = s.look.shape(p)[0]
        old = s.held[i]; V = look.shape(p, new)[0]; new = {n for n in V if np.abs(V[n] - old[n]).max() > 1e-7}
        if not new: return None
        redo = new | {n for n, (L, *_) in look.on.items() if new & set(L)} | {m for k, (L, *_) in look.eyes.items() if new & {look.face, *L} or any(n.startswith("Lash") and n.endswith("." + k) for n in new) for m in L}
        # 舌が動くと、それまで隠れていた歯と肌の交差も見える。口内は一緒に調べ直す。
        if new & look.mouth: redo |= look.mouth
        full = old | {n: V[n] for n in new}
        return redo, look.one(p, redo, full) + s.moved(look, i, full, new)

    def moved(s, look, i, V, new):
        """直しを始める前の形から、外に見える所がどれだけ動いたか mm・載せた線の傾きがどれだけ変わったか・裏返りがどれだけ増えたか（見えない所も）。肌は面から離れた分と、唇・まぶたの縁の動き。ほかの部品は、正面から見えにくい前後の動きを半分に数える"""
        if i not in s.first: s.first[i] = s.origin.shape(s.poses[i])[0]
        out, tree = [], look.join(list(V), V)[1]
        for n in sorted(new):
            A, B, p = s.first[i][n], V[n], look.tp[n].part; t = look.tp[n]; turn = int(find.Q.turned(t, t.N, B)[0].sum()) - int(find.Q.turned(s.origin.tp[n], s.origin.tp[n].N, A)[0].sum())
            if turn > 0: out.append(("隠れた裏返り", n, turn))      # 口の奥など、外から見えない所の裏返りも増やさない
            d = np.linalg.norm((B - A) * (1. if n == look.face else [.5, 1., 1.]), axis=1); k = np.flatnonzero(d > 2e-5)
            if not len(k): continue
            if n == look.face:
                rim = np.zeros(len(B), bool); rim[p.T[look.outer]] = True; m = np.zeros(len(B), bool); m[p.T[~look.outer]] = True; rim &= m; off = k[~rim[k]]
                if len(off): d[off] = np.linalg.norm(Tree(A, p.T).near(B[off])[0] - B[off], axis=1)
            k = k[np.argsort(-d[k])][:1500]; c = np.cross(B[p.T[:, 1]] - B[p.T[:, 0]], B[p.T[:, 2]] - B[p.T[:, 0]]); N = np.zeros_like(B); [np.add.at(N, p.T[:, a], c) for a in range(3)]; O = B[k] + N[k] / np.maximum(np.linalg.norm(N[k], axis=1, keepdims=True), 1e-18) * 5e-5; D = np.broadcast_to(look.sky[::3], (len(k), *look.sky[::3].shape)); see = np.isinf(tree.ray(np.broadcast_to(O[:, None], D.shape), D, 1.)[0]).any(1)
            if not see.any(): continue
            out.append(("動き", n, float(d[k[see]].max()) * 1000))
            if n in look.cards: out.append(("ゆがみ", n, bend(A, B, k[see])))
        return [dict(kind=kind, part=n, other=None, place="", size=np.array([round(v, 3)]), depth=np.array([v])) for kind, n, v in out]


def bend(A, B, k, near=.002, far=.004):
    """載せた線や眉の傾きが、案でどれだけ変わったか（正面から見た度）。2〜4mm 離れた点どうしの、横と縦のずれの差で測る。となりの点だけを比べると、ゆるい波を見落とす"""
    from scipy.spatial import cKDTree
    m = (B - A)[:, 1:]; pair = np.array([(i, j) for i, q in zip(k, cKDTree(A).query_ball_point(A[k], far)) for j in q], int).reshape(-1, 2); d = np.linalg.norm(A[pair[:, 0]] - A[pair[:, 1]], axis=1); q = d > near; return float(np.degrees(np.arctan((np.linalg.norm(m[pair[q, 0]] - m[pair[q, 1]], axis=1) / d[q]).max(initial=0.))))


def main(src):
    with open(src, "rb") as h: desk = Desk(*pickle.load(h))
    out = sys.stdout.buffer; sys.stdout = sys.stderr
    while True:
        try: q = pickle.load(sys.stdin.buffer)
        except EOFError: return
        try: r = desk.do(q)
        except Exception: r = traceback.format_exc()[-1500:]
        pickle.dump(r, out, protocol=5); out.flush()


if __name__ == "__main__": main(sys.argv[1])
