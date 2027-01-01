# Copyright (c) 2026 Lida
"""芯の線1本で、束のまとまりを曲げる。何本もの束を1つの房とみなし、まん中を通る線（芯）を動かすと、全部の束が並びを保ったまま付いて行く。
根元は動かず、よけいなねじれも足さない。ポニーテールを曲げる、裾をまとめて内へ寄せる、毛先だけ流す、のような直しに使う。

{"op":"core","ids":["後ろ束"]}                                                        今の芯を測るだけ（何も変えない）
{"op":"core","ids":["後ろ束"],"by":[[0.6,[0,0,0]],[1,[15,-40,0]]]}                       芯の途中 0.6 から先を、前へ15・本人の右へ40 mm
{"op":"core","ids":["尾"],"to":[[-120,0,20],[-190,0,-60],[-170,20,-220]]}                 芯を、書いた線にする（根元から先へ）
{"op":"core","ids":["後ろ束"],"scale":[[0,1],[0.75,1],[1,[0.55,1]]],"width":0}             裾へ向けて、左右だけ半分ほどに寄せる

ids    束の名前の頭。子の束は親に付いて行く
by     [[芯の位置 0〜1, [前, 左, 上] mm], …] 今の芯から動かす量。書いた所の間はなめらかにつなぎ、0（根元）は書かなければ動かない
to     [[前, 左, 上] mm, …] 新しい芯の線。頭の中心が 0。by とは一緒に書けない
scale  [[芯の位置, 倍率], …] 芯からの離れ方。倍率を [左右, 厚み] で書くと、向きごとに変えられる
twist  [[芯の位置, 度], …] 芯のまわりのひねり
length "free"（既定）書いた所へ届くように伸び縮みする ／ "keep" 元の長さのまま、向きだけ合わせる
width  0〜1（1）。束そのものの幅も scale と一緒に変える割合。0 なら、束の太さは変えずに寄せるだけ"""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from ..strand.lock import transport
from .girth import chosen, move, swaying
KEYS = {"op", "ids", "by", "to", "scale", "twist", "length", "width", "note"}
N = 121      # 芯を刻む数


def _len(P): return np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]


def _even(P, n=N): d = _len(P); return PchipInterpolator(d / d[-1], P)(np.linspace(0, 1, n))


def line(hair, L):
    """束のまとまりの、今の芯（mm、頭の中心が 0。根元から先へ N 点）。同じ割合の所どうしの平均を、ならした線。短い束は入れない"""
    names = {l["id"] for l in L}; C = [np.asarray(p.P) for p in hair.pieces if p.of in names and p.P is not None and len(p.P) > 3]
    if not C: raise ValueError("芯を測れる束がありません")
    seen = {}; [seen.setdefault(np.round(c, 5).tobytes(), c) for c in C]      # 編み込みは、葉の全部が同じ線を持つ
    P = [(c - hair.C) * 1000 for c in seen.values()]; far = max(_len(c)[-1] for c in P); M = gaussian_filter1d(np.stack([_even(c) for c in P if _len(c)[-1] > .6 * far]).mean(0), 2., axis=0, mode="nearest")
    d = M[-1] - M[-9]; d /= max(np.linalg.norm(d), 1e-9); more = max(float((c[-1] - M[-1]) @ d) for c in P); return _even(np.r_[M, [M[-1] + d * more]] if more > 1 else M)      # いちばん長い束の先まで


def _table(T, name, size):
    """[[0〜1, 値], …] → (位置, 値 (n,size))。値1つなら、全部の成分に同じ"""
    ok = isinstance(T, list) and T and all(isinstance(r, list) and len(r) == 2 and isinstance(r[0], (int, float)) for r in T)
    try: V = np.array([np.broadcast_to(np.asarray(r[1], float), size) for r in T]) if ok else None
    except (TypeError, ValueError): V = None
    if V is None or not np.isfinite(V).all() or not all(0 <= r[0] <= 1 for r in T): raise ValueError(f"{name} は [[芯の位置 0〜1, {'値' if size == 1 else '値の並び（' + str(size) + '個）'}], …] の形で書いてください")
    a = np.array([r[0] for r in T], float); o = np.argsort(a)
    if (np.diff(a[o]) < 1e-3).any(): raise ValueError(f"{name} に、同じ位置の行があります")
    return a[o], V[o]


def _along(a, V, s): return PchipInterpolator(a, V)(np.clip(s, a[0], a[-1])) if len(a) > 1 else np.broadcast_to(V[0], (len(s), V.shape[1])).copy()


def frames(P, up):
    """芯の各点の (先, 横, 外)。よけいなねじれを足さない"""
    T, S, U = transport(P, up); return np.stack([T, S, U], 1)


def run(doc, q, hair):
    x = set(q) - KEYS
    if x: raise ValueError(f"core に無い項目です：{'、'.join(sorted(x))}（使えるのは {'、'.join(sorted(KEYS - {'op'}))}）")
    L = chosen(doc, q.get("ids")); A = line(hair, L); s = np.linspace(0, 1, N); long = _len(A)[-1]; show = lambda P: [[round(float(s[i]), 2), *np.round(P[i], 1).tolist()] for i in range(0, N, 15)]
    if q.get("length", "free") not in ("free", "keep"): raise ValueError('length は "free"（伸び縮みする）か "keep"（元の長さのまま）です')
    own = q.get("width", 1)
    if isinstance(own, bool) or not isinstance(own, (int, float)) or not 0 <= own <= 1: raise ValueError("width は 0〜1 です")
    if not any(k in q for k in ("by", "to", "scale", "twist")): return {"変えた束": [], "芯（位置・前・左・上 mm）": show(A), "芯の長さ mm": round(float(long), 1), "束": [l["id"] for l in L]}
    if "by" in q and "to" in q: raise ValueError("by（動かす量）と to（新しい線）は、どちらか1つを書いてください")
    B = A
    if "by" in q:
        a, V = _table(q["by"], "by", 3)
        if a[0] > 0: a, V = np.r_[0, a], np.r_[np.zeros((1, 3)), V]
        B = A + _along(a, V, s)
    elif "to" in q:
        try: V = np.asarray(q["to"], float)
        except (TypeError, ValueError): V = np.zeros(0)
        if V.ndim != 2 or V.shape[1:] != (3,) or len(V) < 2 or not np.isfinite(V).all() or (np.linalg.norm(np.diff(V, axis=0), axis=1) < .1).any(): raise ValueError("to は [[前, 左, 上] mm, …] を、根元から先へ2点以上並べてください")
        B = _even(V)
    if q.get("length") == "keep": d = np.gradient(B, axis=0); d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9); m = (d[:-1] + d[1:]) / 2; m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9); B = np.r_[B[:1], B[0] + np.cumsum(m * np.diff(_len(A))[:, None], 0)]
    r = _len(B)[-1] / long
    if not .4 <= r <= 2.5: raise ValueError(f"芯の長さが {long:.0f} mm から {long * r:.0f} mm になります。1回で変えられるのは 0.4〜2.5 倍です（元の長さのままにするなら \"length\":\"keep\"）")
    k = np.ones((N, 2)) if "scale" not in q else _along(*_table(q["scale"], "scale", 2), s); w = np.zeros(N) if "twist" not in q else np.radians(_along(*_table(q["twist"], "twist", 1), s)[:, 0])
    if k.min() < .1 or k.max() > 5: raise ValueError(f"scale は 0.1〜5 です（今は {k.min():.2f}〜{k.max():.2f}）")
    out = hair.out(A[:1] / 1000 + hair.C)[0]; E = frames(A, out); T0, T1 = E[0, 0], frames(B, out)[0, 0]; v, c = np.cross(T0, T1), float(T0 @ T1)      # 根元の向きが変わるときは、いちばん短い回し方で合わせる
    turn = np.eye(3) + (lambda K: K + K @ K / max(1 + c, 1e-6))(np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])); G = frames(B, turn @ E[0, 2])
    S, U = G[:, 1].copy(), G[:, 2].copy(); G[:, 1], G[:, 2] = S * np.cos(w)[:, None] + U * np.sin(w)[:, None], U * np.cos(w)[:, None] - S * np.sin(w)[:, None]; mix = lambda M, a: np.stack([np.interp(a, s, M.reshape(N, -1)[:, i]) for i in range(M[0].size)], 1).reshape(len(a), *M.shape[1:])

    def bind(P):
        """束の線 P（mm、根元から先へ）が、芯のどこにあるか（戻らない並びにする）→ 点を動かす関数 f(点, 線の上の割合)"""
        i = np.linalg.norm(P[:, None] - A[None], axis=2).argmin(1); g = np.maximum.accumulate(s[i]); g = gaussian_filter1d(g, 1.5, mode="nearest") if len(g) > 8 else g; u = _len(P); u = u / max(u[-1], 1e-9)

        def f(Q, at):
            Q = np.asarray(Q, float); a = np.interp(at, u, g); e, h = mix(E, a), mix(G, a); d = np.einsum("nij,nj->ni", e, Q - mix(A, a)); d[:, 1:] *= mix(k, a); return mix(B, a) + np.einsum("nij,ni->nj", h, d)
        f.wide = lambda at: float(mix(k, np.interp(at, u, g))[:, 0].mean()); return f
    done = move(doc, L, hair, None, own, None, bind); return {"変えた束": done, "芯（位置・前・左・上 mm）": show(B), "芯の長さ mm": [round(float(long), 1), round(float(long * r), 1)], **swaying(doc, L)}
