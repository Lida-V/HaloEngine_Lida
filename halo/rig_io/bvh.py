# Copyright (c) 2026 Lida
"""BVH（骨だけの動き）の書き出しと読み戻し。必須22本＋指30本だけを入れる。cm、正面 +Z・上 +Y。

    bvh.save("歩く.bvh", figure, figure.clips[0])
    b = bvh.Bvh("歩く.bvh"); b.heads(コマ) → {骨: 位置 cm}"""
import numpy as np

from . import standard as S
from .fbx import AXES, CM


def _euler_zxy(R):
    """R = Rz·Rx·Ry → 度 (…,3)（書く順の Z X Y）"""
    x = np.arcsin(np.clip(R[..., 2, 1], -1, 1)); lock = np.abs(R[..., 2, 1]) > 1 - 1e-9; z = np.where(lock, np.arctan2(R[..., 1, 0], R[..., 0, 0]), np.arctan2(-R[..., 0, 1], R[..., 1, 1])); y = np.where(lock, 0., np.arctan2(-R[..., 2, 0], R[..., 2, 2])); return np.degrees(np.stack([z, x, y], -1))


def save(path, f, clip):
    """腰の位置と、52本の親に対する回転。休止は f の休止（T字）"""
    C, i = AXES["y"], f.i; tree = {n: p for n, p in {**S.REQUIRED, **S.FINGERS}.items() if n in i}; kids = {}; H = f.H @ C.T * CM; order, lines = [], ["HIERARCHY"]
    for n, p in tree.items():
        while p is not None and p not in tree: p = {**S.REQUIRED, **S.FINGERS}[p]
        kids.setdefault(p, []).append(n)
    def walk(n, p, d):
        t = "\t" * d; o = H[i[n]] - (H[i[p]] if p else 0); order.append(n); lines.extend([f"{t}{'JOINT' if p else 'ROOT'} {n}", t + "{", f"{t}\tOFFSET {o[0]:.6f} {o[1]:.6f} {o[2]:.6f}", f"{t}\tCHANNELS " + ("3 Zrotation Xrotation Yrotation" if p else "6 Xposition Yposition Zposition Zrotation Xrotation Yrotation")])
        for k in kids.get(n, []): walk(k, n, d + 1)
        if n not in kids: e = (f.T[i[n]] - f.H[i[n]]) @ C.T * CM; lines.extend([f"{t}\tEnd Site", f"{t}\t" + "{", f"{t}\t\tOFFSET {e[0]:.6f} {e[1]:.6f} {e[2]:.6f}", f"{t}\t" + "}"])
        lines.append(t + "}")
    walk("Pelvis", None, 0); up = {k: n for n, L in kids.items() for k in L}; D = C @ clip.D[[i[n] for n in order]] @ C.T; at = {n: k for k, n in enumerate(order)}; L = np.stack([D[k] if up.get(n) is None else np.swapaxes(D[at[up[n]]], -1, -2) @ D[k] for k, n in enumerate(order)]); E = _euler_zxy(L); p = clip.P[i["Pelvis"]] @ C.T * CM; F = E.shape[1]; E = np.degrees(np.unwrap(np.radians(E), axis=1)); lines += ["MOTION", f"Frames: {F}", f"Frame Time: {1 / clip.fps:.8f}"] + [" ".join(f"{x:.6f}" for x in (*p[k], *E[:, k].ravel())) for k in range(F)]
    with open(path, "w", encoding="ascii", newline="\n") as h: h.write("\n".join(lines) + "\n")
    return dict(path=str(path), bones=len(order), frames=F, fps=clip.fps)


def check(path, f, clip, limit=.01):
    """読み戻して、52本の付け根の位置（cm）を元の動きと比べる → 合わない所の一覧（空なら合格）"""
    b = Bvh(path); e = [] if b.frames == clip.D.shape[1] else [f"コマの数が {b.frames}（元は {clip.D.shape[1]}）"]; i = f.i
    for k in range(0, min(b.frames, clip.D.shape[1]), max(1, b.frames // 12)):
        X = b.solve(k)[1]; d = {n: float(np.abs(x - AXES["y"] @ clip.P[i[n], k] * CM).max()) for n, x in X.items() if n in i}; n = max(d, key=d.get)
        if d[n] > limit: e.append(f"{k}コマ目の {n} が {d[n] * 10:.2f}mm ずれている")
    return e


class Bvh:
    def __init__(s, path):
        w = open(path, encoding="ascii").read().split(); s.name, s.up, s.off, s.ch, stack, k = [], [], [], [], [], 1
        while w[k] != "MOTION":
            if w[k] in ("ROOT", "JOINT", "End"): s.name.append(w[k + 1] if w[k] != "End" else f"{s.name[stack[-1]]}_end"); s.up.append(stack[-1] if stack else -1); s.off.append(None); s.ch.append([]); k += 2
            elif w[k] == "{": stack.append(len(s.name) - 1); k += 1
            elif w[k] == "}": stack.pop(); k += 1
            elif w[k] == "OFFSET": s.off[-1] = np.array(w[k + 1:k + 4], float); k += 4
            elif w[k] == "CHANNELS": n = int(w[k + 1]); s.ch[-1] = w[k + 2:k + 2 + n]; k += 2 + n
            else: raise ValueError(f"BVH の読めない語 {w[k]!r}")
        s.frames = int(w[k + 2]); s.time = float(w[k + 5]); s.data = np.array(w[k + 6:], float).reshape(s.frames, -1)

    def solve(s, f):
        """→ ({骨: 世界の回転}, {骨: 位置})"""
        v, c = s.data[f], 0; R, X = {}, {}
        def r(ax, d): t = np.radians(d); a, b = np.cos(t), np.sin(t); return np.array([[1, 0, 0], [0, a, -b], [0, b, a]] if ax == "X" else [[a, 0, b], [0, 1, 0], [-b, 0, a]] if ax == "Y" else [[a, -b, 0], [b, a, 0], [0, 0, 1.]])
        for k, n in enumerate(s.name):
            M, t = np.eye(3), s.off[k].copy()
            for q in s.ch[k]:
                if q.endswith("position"): t["XYZ".index(q[0])] = v[c]
                else: M = M @ r(q[0], v[c])
                c += 1
            p = s.up[k]; R[n], X[n] = (M, t) if p < 0 else (R[s.name[p]] @ M, R[s.name[p]] @ t + X[s.name[p]])
        return R, X
