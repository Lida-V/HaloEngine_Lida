# Copyright (c) 2026 Lida
"""脚を高く上げる動き（蹴り・開脚・提膝）で、脚がスカートを突き抜けるのを直す。布の計算（solver）が不合格になったときの、もう1つの道。

裾は骨の揺れで動くので、水平より上へ上げた脚には付いて来ず、脚が布を貫く。その形を計算の目標にすると、布が脚をまたいで引かれて絡まる。
ここでは布を解かず、今の布の形を保ったまま、脚の前へ出るのに足りない角度だけ、股を中心に回す。
  ・足りない角度は、ももの断面（股からの距離×左右の位置ごとの、前と後ろの面の向き）から点ごとに出す
  ・角度は立ち姿の同じ場所でまとめてならす。重なった布は同じだけ回るので、内と外の順が入れ替わらない
  ・腰に縫い付けた所は回さない。ももが腹に付くほど上がるときは、布をももに沿って根元へ寄せる（本物の布は滑り落ちる）
体は +X が正面、+Z が上。左右の脚の骨 UpperLeg・LowerLeg が無い体では使わない。"""
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
from ..core.geom import Tree
from ..quality.cross import crossing
from .sheet import Body
LEGS = "UpperLeg.L", "UpperLeg.R"
BEGIN, FULL = 40., 65.      # 腰に対するももの角度 °。これより上げた所から効き始め、ここで全部効く
SURE = 150.       # これより高く上げるカットは、布の計算を試さずにこちらを使う（試した161・174°は、どちらも不合格だった）
GAP = .004, .02   # ももから空ける幅 m（立ち姿での肌からの距離を、この範囲に収めた物）
BAND = .03, .07   # 布の上の端から、回さない幅と、なめらかに効き始める幅 m
TOP = .75         # 股の近くで、ももの前の面とみなす向きの上限 rad。近いほど大きく見積もって布が跳ね上がる
MOST = 105.       # 回す角度の上限 °
SLIP = .15        # いちばん高く上げたときに、布を根元へ寄せる割合
SLOPE, SOFT = 7., .03      # まわりへ広げるときの減り方 rad/m と、ならす幅 m
CELL = .015       # 立ち姿の升 m
LESS = .85        # 使う条件：外から見える突き抜けの長さが、今のこの倍より短い。体に埋まった布の割合も増えていないこと
SAME = 20.        # mm/コマ。見える突き抜けがこれより短いカットは、直す物が無いとみなす


def raised(motion):
    """腰に対する、左右のももの角度 ° {骨: (コマ)}。真下が0、前へ水平が90。後ろへ引いた脚は0"""
    r = motion.base.rig; o = {}
    if "Pelvis" not in r.i: return o
    D = motion.D[r.i["Pelvis"]]
    for n in LEGS:
        k = n.replace("Upper", "Lower")
        if n not in r.i or k not in r.i: return {}
        t = motion.P[r.i[k]] - motion.P[r.i[n]]; t = np.einsum("fji,fj->fi", D, t / np.linalg.norm(t, axis=1, keepdims=True)); o[n] = np.where((t[:, 0] > 0) | (t[:, 2] > .9), np.degrees(np.arccos(np.clip(-t[:, 2], -1, 1))), 0.)
    return o


def carried(base, names, others, near=.025):
    """布 names に載っていて、一緒に動かす部品。点の9割が布のすぐ近くにある物"""
    t = cKDTree(np.concatenate([base.parts[n].V for n in names])); return [n for n in others if (t.query(base.parts[n].V, distance_upper_bound=near)[0] < near).mean() > .9]


def lift(base, names, more, motion, skin):
    """布 names と、一緒に動かす部品 more を、上げた脚の外へ回す → {部品: 点 (コマ,点,3)}。skin [(部品, 面)]"""
    r = base.rig; F = len(motion); hip = motion.D[r.i["Pelvis"]]; N = [*names, *more]; off = np.cumsum([0] + [len(base.parts[n].V) for n in N]); V = np.concatenate([base.parts[n].V for n in N]).astype(float); root = motion.root[:F, None]; X = np.concatenate([motion.at(base.parts[n]) for n in N], 1).astype(float) + root
    SV, SX = np.concatenate([p.V for p, _ in skin]), np.concatenate([motion.at(p) for p, _ in skin], 1) + root; own = np.concatenate([np.stack([sum((np.asarray(v, float) for n, v in p.W.items() if n.split(".")[0].startswith(("UpperLeg", "LowerLeg")) and n.endswith(s[-2:])), np.zeros(len(p.V))) for s in LEGS], 1) for p, _ in skin]) > .5
    gap = np.clip(cKDTree(SV).query(V)[0], *GAP); top = max(base.parts[n].V[:, 2].max() for n in names); free = np.clip((top - BAND[0] - V[:, 2]) / BAND[1], 0, 1); free = free * free * (3 - 2 * free); turn = raised(motion)
    _, cell = np.unique(np.floor(V / CELL).astype(int), axis=0, return_inverse=True); cell = cell.ravel(); m = np.bincount(cell); C = np.stack([np.bincount(cell, V[:, i]) / m for i in range(3)], 1); n = len(C); tree = cKDTree(C)
    M = tree.sparse_distance_matrix(tree, np.radians(MOST) / SLOPE, output_type="coo_matrix"); k = M.row != M.col; i, j, d = np.r_[M.row[k], np.arange(n)], np.r_[M.col[k], np.arange(n)], np.r_[M.data[k], np.zeros(n)]; o = np.argsort(i, kind="stable"); i, j, d = i[o], j[o], d[o]; first = np.searchsorted(i, np.arange(n)); G = coo_matrix((np.exp(-.5 * (d / SOFT) ** 2), (i, j)), shape=(n, n)).tocsr(); G = G.multiply(1 / np.asarray(G.sum(1))).tocsr()
    a, b = tree.query(V, k=min(8, n)); w = np.exp(-.5 * (a / .012) ** 2); w /= w.sum(1, keepdims=True); B, W, H = .02, 40, 30      # ももの断面の升：B m おきに、左右 W・距離 H
    for c, s in enumerate(LEGS):
        q, knee, at = r.i[s], r.i[s.replace("Upper", "Lower")], np.asarray(r.H[r.i[s]], float); front = V[:, 0] - at[0]; mine = (front > .03) & (abs(V[:, 1] - at[1]) < .085); A = np.zeros((2, F, n)); axis = np.zeros((F, 3))
        for f in range(F):
            h = motion.P[q, f]; t = motion.P[knee, f] - h; t = t / np.linalg.norm(t); u = hip[f][:, 1] - t * (hip[f][:, 1] @ t); u = u / max(np.linalg.norm(u), 1e-9)
            if np.cross(u, t) @ motion.D[q, f][:, 0] < 0: u = -u
            axis[f] = u; on = np.clip((turn[s][f] - BEGIN) / (FULL - BEGIN), 0, 1)
            if on == 0: continue
            g = np.cross(u, t)      # ももの前の側。角度は、もも t から g へ向けて測る

            def polar(x): e, y = x @ t, x @ g; l = np.hypot(e, y); return np.floor(x @ u / B).astype(int) + W // 2, np.floor(l / B).astype(int), l, np.arctan2(y, e)
            I, J, l, p = polar(SX[f][own[:, c]] - h); k = (I >= 0) & (I < W) & (J >= 2) & (J < H) & (abs(p) < 1.9); up, low = np.full((W, H), -9.), np.full((W, H), 9.); np.maximum.at(up, (I[k], J[k]), p[k]); np.minimum.at(low, (I[k], J[k]), p[k])
            I, J, l, p = polar(X[f] - h); k = (I >= 0) & (I < W) & (J >= 2) & (J < H) & (l > .045); I, J = np.clip(I, 0, W - 1), np.clip(J, 0, H - 1); k &= up[I, J] > -9; hi, lo, e = np.minimum(up[I, J], TOP), low[I, J], gap / np.maximum(l, .05)
            inside, under = k & (p < hi + e) & (p > lo - e), k & mine & (p <= lo - e); on = on * on * (3 - 2 * on)
            np.maximum.at(A[0, f], cell, np.where((inside & (front > 0)) | under, np.clip(hi + e - p, 0, np.radians(MOST)), 0) * on); np.maximum.at(A[1, f], cell, np.where(inside & (front <= 0), np.clip(p - lo + e, 0, .6), 0) * on)
        if not A.any(): continue
        for z in A:
            for f in np.flatnonzero(z.any(1)): z[f] = np.maximum.reduceat(np.maximum(z[f][j] - SLOPE * d, 0), first)
            z[:] = (G @ gaussian_filter1d(maximum_filter1d(z, 3, 0, mode="nearest"), .8, axis=0, mode="nearest").T).T
        slip = SLIP * gaussian_filter1d(np.clip((turn[s] - 95) / 70, 0, 1), 1., mode="nearest")
        for f in range(F):
            t = ((A[0, f] - A[1, f])[b] * w).sum(1) * free; k = np.flatnonzero(abs(t) > 1e-5)
            if not len(k): continue
            h, u, t = motion.P[q, f], axis[f], t[k][:, None]; x = X[f, k] - h; x = x * (1 - slip[f] * np.clip(t / .9, 0, 1) * np.clip((np.linalg.norm(x, axis=1, keepdims=True) - .06) / .12, 0, 1)); X[f, k] = x * np.cos(t) + np.cross(u, x) * np.sin(t) + (x @ u)[:, None] * u * (1 - np.cos(t)) + h
    X -= root; return {q: X[:, a:z].astype("f4") for q, a, z in zip(N, off, off[1:])}


def ways():
    """見る向き：水平から真上まで"""
    return np.array([[np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)] for e in np.radians((-10, 20, 50)) for a in np.radians(np.arange(0, 360, 30))] + [[0, 0, 1.]])


def through(base, names, more, motion, skin, Y=None, every=3):
    """体が布を突き抜けた線のうち、外から見える長さ mm と、体に埋まった布の点の割合 %（どちらもコマごと）。Y 直した後の点（省くと今の動き）"""
    T = np.vstack([t + a for (_, t), a in zip(skin, np.cumsum([0] + [len(p.V) for p, _ in skin]))]); R = ways(); o = []
    body = Body(np.concatenate([p.V for p, _ in skin]), T); sunk = []
    for f in range(0, len(motion), every):
        B = np.concatenate([motion.at(p, [f])[0] for p, _ in skin]).astype(float); P = {n: (np.asarray(Y[n][f]) if Y and n in Y else motion.at(base.parts[n], [f])[0]).astype(float) for n in [*names, *more]}; all_, F_, k = [B], [T], len(B)
        for n in P: all_.append(P[n]); F_.append(base.parts[n].T + k); k += len(P[n])
        tree = Tree(np.concatenate(all_), np.vstack(F_)); s = 0.; flesh = Tree(B, T); sunk.append(100 * float(np.concatenate([body.inside(flesh, P[n], .12) for n in names]).mean()))
        for n in names:
            q = crossing(P[n], base.parts[n].T, B, T)
            if not len(q["i"]): continue
            c = (q["p0"] + q["p1"]) / 2; O = np.repeat(c, len(R), 0) + np.tile(R, (len(c), 1)) * .003; d = tree.ray(O, np.tile(R, (len(c), 1)) + 0., 2.)[0]; s += float(q["length"][~(np.asarray(d) < 2.).reshape(len(c), -1).all(1)].sum()) * 1000
        o.append(s)
    return o, sunk


def solve(base, names, more, motion, skin):
    """→ (点か空, 記録)"""
    (now, a), Y = through(base, names, more, motion, skin), lift(base, names, more, motion, skin); new, b = through(base, names, more, motion, skin, Y); m = [float(np.mean(x)) for x in (now, new, a, b)]; good = m[0] > SAME and m[1] < m[0] * LESS and m[3] <= m[2]
    row = lambda x, y, k: dict(今=[round(x, k), round(max(y[0]), k)], 後=[round(float(np.mean(y[1])), k), round(max(y[1]), k)])
    return (Y if good else {}), dict(判定="注意" if good else "不合格", 方法="脚に合わせて布を回した", 見える突き抜けmm=row(m[0], (now, new), 1), 埋まった布=row(m[2], (a, b), 2), ももの角度={n: round(float(x.max())) for n, x in raised(motion).items()}, 理由=["布は解かずに、上げた脚の外へ回した。細かい重なりと、とても高く上げたときの腰のすき間は残るので、図で見る" if good else f"脚に合わせて回しても、十分には減らない（見える突き抜け {m[0]:.0f} → {m[1]:.0f} mm/コマ、埋まった布 {m[2]:.1f} → {m[3]:.1f}%）"])
