# Copyright (c) 2026 Lida
"""find.Pool の計算役。人物を持ったまま、頼まれた姿勢・直す案を1つずつ調べて返す"""
import pickle
import sys
import traceback

import numpy as np


class Desk:
    def __init__(s, look, b, poses): s.look, s.b, s.poses, s.held, s.tried, s.origin, s.first, s.made = look, b, poses, {}, {}, look, {}, None

    def do(s, q):
        from . import mend
        if "keep" in q:
            new = mend.trial(s.b, q["keep"]); s.b.parts |= new; s.look = s.look.with_parts(new); s.tried = {}
            for i, V in s.held.items(): V |= s.look.shape(s.poses[i], set(new))[0]
            if any(o["op"] == "thick" for o in q["keep"]): s.origin, s.first = s.look, {}      # 太さを戻した後の形を、輪郭の新しい基準にする
            return True
        if not q.get("ops"): return [s.look.one(s.poses[i], q.get("focus")) for i in q["poses"]]
        k, o = q["name"], repr(q["ops"])
        if k not in s.tried or s.made != o: s.made = o; s.tried = {k: (n := mend.trial(s.b, q["ops"]), s.look.with_parts(n))}      # 名前が同じでも、場所の違う案は当て直す
        return [s.changed(*s.tried[k], i) for i in q["poses"]]

    def changed(s, new, look, i):
        """案を当てた形で姿勢 i を調べる → (変わった所 {部品: (面の印, 辺の印)}, そこが関わる崩れ)。変わらない所は、前の結果がそのまま使える"""
        if i not in s.held: s.held[i] = s.look.shape(s.poses[i])[0]
        held = s.held[i]; V = look.shape(s.poses[i], set(new))[0]; only = {n: look.touched(n, held[n], V[n]) for n in V if n in held}; only = {n: x for n, x in only.items() if x[0].any()}
        if not only: return {}, []
        full = held | V; r = look.one(s.poses[i], set(only), full, only)
        if look.face in only: r += s.drift(look, i, full)
        for n in only:      # 部品がどれだけ動いたか（直すのに要る量より大きく動かす案を、選ぶ側で外す）
            d = np.linalg.norm(V[n] - held[n], axis=1) * 1000; j = d.argmax(); r.append(dict(kind="動き", part=n, other=None, place="", i=np.array([0]), j=None, size=d[[j]], depth=d[[j]], x=V[n][[j]]))
        return only, r

    def drift(s, look, i, V, least=1.5):
        """体の肌が、直しを始める前の曲げた形からどれだけ離れたか mm（外から見える所だけ）"""
        from ..core.geom import Tree
        from ..quality.cross import visible
        n = look.face; t = look.tp[n]; T = t.part.T
        if i not in s.first: s.first[i] = s.origin.shape(s.poses[i], {n})[0][n]
        A, B = s.first[i], V[n]; m = np.linalg.norm(B - A, axis=1) > 3e-4; f = look.touched(n, A, B)[0]; k = np.unique(T[f]); k = k[m[k]]
        if not len(k): return []
        d = np.linalg.norm(B[k] - Tree(A, T[f]).near(B[k])[0], axis=1) * 1000; far = np.flatnonzero(d > least)
        if not len(far): return []
        # 折れ目の底や服の下のように、外から見えない所の動きは数えない
        c = np.cross(B[T[f][:, 1]] - B[T[f][:, 0]], B[T[f][:, 2]] - B[T[f][:, 0]]); N = np.zeros_like(B); [np.add.at(N, T[f][:, a], c) for a in range(3)]; V = {m: V[m] for m in look.tp}; o = np.cumsum([0] + [len(v) for v in V.values()]); tree = Tree(np.concatenate(list(V.values())), np.concatenate([look.tp[m].part.T + a for m, a in zip(V, o)])); far = far[visible(tree, B[k[far]], N[k[far]])]
        if not len(far): return []
        j = far[d[far].argmax()]; return [dict(kind="ずれ", part=n, other=None, place="", i=np.array([0]), j=None, size=d[[j]], depth=d[[j]], x=B[k[[j]]])]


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
