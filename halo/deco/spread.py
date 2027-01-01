# Copyright (c) 2026 Lida
"""翼の開閉。骨は、腕（Wing1〜。関節 に書いた数だけ。上腕・前腕・手首・手）と、いちばん下の層の羽根1枚ごとの羽軸（Quill1〜）。羽軸は生えている腕の骨の子で、根元で回る。

開閉 [{"値": 1, "名": "開く", "腕": [[向き, 表], … 腕の骨の数だけ], "羽根": [[所, 向き, 表], …]}]
  値は 0 が作った形、+1 が開く、-1 が閉じる（間の値にも、途中の形を足せる）。向き・表は [前後, 左右, 高さ] で、本人の左の羽で書く。長さは変わらない（骨の回転だけで動く）
動きへは apply(rig, D, P, q, 量, …)。量は1つの数か、コマごとの列"""
import numpy as np
from ..core.geom import unit
from .wing import Frame, first, table


def arm_at(q): return np.array(q.get("関節", [0, 26, 55]), float) / 100


def joints(q):
    """骨 → dict(names, head, tail, parent（番号か None）, up 表の向き, at 所)。座標は本人の左、m"""
    F = Frame(q); s = arm_at(q); m = len(s); e = F.ends[1]; p = F.arm(np.r_[s, e]); t = first(q); S = [F.spine(x, 9)[0] for x in t]
    return dict(names=[f"Wing{i + 1}" for i in range(m)] + [f"Quill{i + 1}" for i in range(len(t))], head=np.r_[p[:m], [c[0] for c in S]], tail=np.r_[p[1:], [c[-1] for c in S]], arm=m, parent=[None, *range(m - 1)] + [int(np.clip(np.searchsorted(s, x, "right") - 1, 0, m - 1)) for x in t], up=np.array([F.up(x) for x in np.r_[(s + np.r_[s[1:], e]) / 2, t]]), at=np.r_[s, t])


def weights(q, t, arm, names):
    """点ごとの所 t と、腕の点か arm → 骨の重み。羽根1枚の中では同じ値なので、羽根は曲がらず・伸びない"""
    a = first(q); m = len(arm_at(q)); arm = np.asarray(arm, bool); W = np.zeros((len(t), len(names))); k = np.clip(np.searchsorted(a, t, "right") - 1, 0, len(a) - 2); u = np.clip((t - a[k]) / (a[k + 1] - a[k]), 0, 1); r = np.arange(len(t)); W[r, m + k] = 1 - u; W[r, m + k + 1] += u
    if arm.any():      # 腕の肉は腕の骨だけに付ける（扇に開く羽軸に付けると、手首で膜のように広がる）。骨の中ほどで1、境でなめらかに混ぜる
        s = arm_at(q); c = (s + np.r_[s[1:], a[-1]]) / 2; g = np.linspace(0, 1, 201); from scipy.ndimage import gaussian_filter1d; B = gaussian_filter1d(np.stack([np.interp(g, c, np.eye(m)[i]) for i in range(m)], 1), 8., axis=0, mode="nearest"); W[arm] = 0; X = np.stack([np.interp(t[arm], g, B[:, i]) for i in range(m)], 1)
        if m > 4: X = np.where(X >= np.sort(X, 1)[:, -4:-3], X, 0)
        W[np.ix_(arm, np.arange(m))] = X / X.sum(1, keepdims=True)
    return {n: W[:, i] for i, n in enumerate(names) if W[:, i].any()}


def _frame(d, u): d = unit(np.asarray(d, float)); u = np.asarray(u, float); u = unit(u - (u * d).sum(-1, keepdims=True) * d); return np.stack([d, u, np.cross(d, u)], -1)


def states(q):
    """値の小さい順に [(値, 骨ごとの回転 (骨,3,3))]。0 は作った形（回転なし）"""
    J = joints(q); R0 = _frame(J["tail"] - J["head"], J["up"]); out = {0.: np.tile(np.eye(3), (len(R0), 1, 1))}
    for z in q.get("開閉", ()):
        f = [table([[x[0], *unit(np.array(x[k], float))] for x in z["羽根"]]) for k in (1, 2)]; t = J["at"][J["arm"]:]; d = np.r_[[a[0] for a in z["腕"]], unit(f[0](t))]; u = np.r_[[a[1] for a in z["腕"]], unit(f[1](t))]; out[float(z["値"])] = _frame(d, u) @ R0.transpose(0, 2, 1)
    return sorted(out.items(), key=lambda x: x[0])


def _slerp(A, B, u):
    from scipy.spatial.transform import Rotation as Q
    v = Q.from_matrix(np.swapaxes(A, -1, -2) @ B).as_rotvec(); return A @ Q.from_rotvec(v * u[:, None]).as_matrix()


def rotations(q, amount, lag=0.):
    """量 (F,) → 本人の左の骨の回転 (骨,F,3,3)。lag 先の羽根ほど遅れるコマ数"""
    S = states(q); J = joints(q); a = np.atleast_1d(np.asarray(amount, float)); F = len(a); k = np.array([s[0] for s in S]); out = np.empty((len(J["names"]), F, 3, 3)); f = np.arange(F, dtype=float)
    for i, at in enumerate(J["at"]):
        x = np.clip(np.interp(f - lag * at, f, a) if lag else a, k[0], k[-1]); j = np.clip(np.searchsorted(k, x, "right") - 1, 0, len(k) - 2) if len(k) > 1 else np.zeros(F, int)
        if len(k) < 2: out[i] = np.eye(3); continue
        M = np.stack([s[1][i] for s in S]); out[i] = _slerp(M[j], M[j + 1], (x - k[j]) / (k[j + 1] - k[j]))
    return out


def apply(rig, D, P, q, amount=0., lag=0., beat=None):
    """姿勢 D・P（rig.fk の結果）に、開き具合を入れて返す（その場で書き換える）。beat 羽ばたきの角度 度 (F,)：上げるのが正"""
    N = joints(q)["names"]; F = D.shape[1]; R = rotations(q, np.broadcast_to(np.asarray(amount, float), (F,)), lag); par = joints(q)["parent"]
    if beat is not None:      # 肩で上げ下げし、先ほど遅れてしなる
        b = np.radians(np.broadcast_to(np.asarray(beat, float), (F,))); f = np.arange(F, dtype=float); at = joints(q)["at"]
        for i in range(len(N)): x = np.interp(f - (lag or 2.) * 1.5 * at[i], f, b); c, s, z = np.cos(x), np.sin(x), 0 * x; R[i] = np.stack([np.stack([z + 1, z, z], -1), np.stack([z, c, -s], -1), np.stack([z, s, c], -1)], -2) @ R[i]
    M = np.diag([1., -1., 1.])
    for sd in ("L", "R") if q.get("鏡", True) else ("L",):
        ix = [rig.i[f"{n}.{sd}"] for n in N]; root = rig.p[ix[0]]; X = R if sd == "L" else M @ R @ M
        for k, i in enumerate(ix): p = root if par[k] is None else ix[par[k]]; D[i] = D[root] @ X[k]; P[i] = P[p] + np.einsum("fij,j->fi", D[p], rig.H[i] - rig.H[p])
    from . import tip; return tip.follow(rig, q, D, P)      # 先のしなり（tip.py）は、床に着いたときだけ入る


def moved(q, V, W, amount, side="左", beat=None):
    """人物なしで、点 V と重み W（骨の名前 → 量）を開き具合 amount の形へ動かす"""
    J = joints(q); H, par = J["head"], J["parent"]; R = rotations(q, amount)[:, 0]; P = np.array(H); m = np.array([1, 1 if side == "左" else -1, 1.]); v = V * m; o = np.zeros_like(v)
    for i, p in enumerate(par): P[i] = H[i] if p is None else P[p] + R[p] @ (H[i] - H[p])
    for i, n in enumerate(J["names"]):
        w = next((x for k, x in W.items() if k.split(".")[0] == n), None)
        if w is not None: o += w[:, None] * ((v - H[i]) @ R[i].T + P[i])
    return o * m
