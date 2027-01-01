# Copyright (c) 2026 Lida
"""着替えの体の動き：しゃがむ・つまむ・引き上げる・立ったままの手仕事。手の位置は、つまむ点の道すじから決める"""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter, label
from scipy.spatial import cKDTree
from ..body.hands import hand
from ..core.rig import Rig
from ..geo import backend
from ..move.tools import exp, frame, log, slerp, ss5, unit
from ..quality.pose import X, Z, rot, sides, world
from .mesh import H, compact, outer, spread, surface
Y_ = np.array([0., 1, 0]); FPS = 30
DOWN, GRAB, UP, FREE, END = (.15, 1.35), (1.45, 1.75), (1.95, 4.75), (5.15, 5.45), 6.3      # 秒：しゃがむ・つまむ・引き上げる・手を離す・終わり
SIDE = np.array([.02, .43, .86])      # 手を下ろしている所（左手）


def skin(b, V, W, local):
    D, P = b.rig.fk(world(b.rig, local), np.zeros((1, 3))); D, P = D[:, 0], P[:, 0]; use = np.flatnonzero(W.max(0) > 1e-4); w = W[:, use] / W[:, use].sum(1, keepdims=True)
    return sum(w[:, [k]] * ((V - b.rig.H[j]) @ D[j].T + P[j]) for k, j in enumerate(use))


def rest_shell(d):
    """見えている肌と、体に沿う服を合わせた、当たり用の1枚の殻（T字）→ (点, 面, 骨の重み)"""
    P = d["parts"]; use = d["c"].body; V = np.vstack([P[k].V for k in use]).astype(float); n0 = np.cumsum([0] + [len(P[k].V) for k in use]); T = np.vstack([(P[k].T if k == "Face.Skin" else outer(P[k])) + o for k, o in zip(use, n0)]); lo = V.min(0) - .07; n = np.ceil((V.max(0) + .07 - lo) / H).astype(int) + 1
    igl = backend("igl"); g = np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing="ij"), -1).reshape(-1, 3) * H + lo; dist, _ = cKDTree(V).query(g, distance_upper_bound=.08, workers=4); near = np.isfinite(dist); S = np.full(len(g), .08); u, i = np.unique(T, return_inverse=True); S[near] = igl.signed_distance(g[near], V[u], i.reshape(-1, 3).astype("i8"), igl.SignedDistanceType.SIGNED_DISTANCE_TYPE_FAST_WINDING_NUMBER)[0]; S = S.reshape(n); L, _ = label(S >= .079); S[(L > 0) & (L != L[0, 0, 0])] = -.08; S = gaussian_filter(S, .8)
    BV, BT = surface(S, lo, n, lambda g: np.full(g.shape[:-1], .0005), 26000); rig = Rig(d["bones"]); p = P["Face.Skin"]; W = np.zeros((len(p.V), len(rig.names)))
    for k, w in p.W.items():
        if k in rig.i: W[:, rig.i[k]] = w
    dd, i = cKDTree(p.V).query(BV, k=6, workers=4); a = 1 / (dd + .002); a /= a.sum(1, keepdims=True); BW = np.einsum("ij,ijk->ik", a, W[i]); A = spread(len(BV), BT)
    for _ in range(12): BW = .5 * BW + .5 * (A @ BW)
    return BV, BT, BW.astype("f4").astype(float)


def stand(d, B, arms=38):
    """腕を下ろして立った殻の点"""
    class b: rig = Rig(d["bones"])
    return skin(b, B[0], B[2], sides(lambda s, g: {f"UpperArm.{s}": rot(X, -g * arms), f"Forearm.{s}": rot(Z, -g * 12)}))


def two(a, c, l1, l2, pole):
    """2本の骨の付け根 a から先 c へ。関節は pole の側 → (1本目の向き, 2本目の向き, 曲げの軸, 伸び切り具合)"""
    v = c - a; L = np.linalg.norm(v, axis=-1, keepdims=True); full = L / (l1 + l2); L_ = np.minimum(L, (l1 + l2) * .99999); e = v / L; p = pole - (pole * e).sum(-1, keepdims=True) * e; p = p / np.linalg.norm(p, axis=-1, keepdims=True); x = (l1**2 - l2**2 + L_**2) / (2 * L_); y = np.sqrt(np.maximum(l1**2 - x**2, 0)); j = e * x + p * y; d1 = j / l1; d2 = (e * L_ - j) / l2; return d1, d2, np.cross(e, p), full[..., 0]


def solve(rig, t, skin, high, low=None, real=None, plan=None, draw=0.):
    """real: {"L": (コマ,3), "R": …} 計算で出た、つまんでいる布の実際の位置。渡すと、つまんでいる間は手をそこへ合わせる
    plan: 立ったままの手の仕事。path・grip・palm・aim・pole {"L","R"：コマごと}、look 頭を下げる角度（度）"""
    low = np.array([-.066, .150, .055]) if low is None else low; lows = low if isinstance(low, dict) else {"L": low, "R": low}; low = (lows["L"] + lows["R"]) / 2      # 手ごとに違う所をつまめる（右手も左手の座標で書く）。draw: 上げる前に前へ引き出す長さ m
    n = len(t); H_ = lambda k: rig.H[rig.i[k]]; one = np.ones(n); up = ss5(*UP, t); hz = low[2] + (high[2] - low[2]) * up; curve = lambda x, y: PchipInterpolator(x, y)(np.clip(hz, x[0], x[-1])); down = ss5(*DOWN, t); c = down * curve([.055, .14, .27, .42, .60, .90], [1, .82, .45, .20, .06, 0])      # 脚は先に伸ばす：しゃがんだままだと、腰とももの周り（135cm）に腰の輪がつかえる
    G_ = {}; grip = ss5(*GRAB, t) * (1 - ss5(*FREE, t)); info = {}
    if plan: c = 0 * t; grip = plan["grip"]["L"]
    lean = np.radians(plan.get("lean", 0 * t)) if plan else np.radians(down * curve([.055, .24, .42, .60, .80, .95], [74, 94, 90, 58, 18, 0]) + 7 * np.sin(np.pi * np.clip((t - UP[1] + .65) / 1.2, 0, 1))); R = lambda k: exp(lean[:, None] * k * Y_)
    for k, a in (("Pelvis", .72), ("Spine", .85), ("Chest", .95), ("UpperChest", 1.)): G_[k] = R(a)
    G_["Neck"], G_["Head"] = R(.78), R(.55)
    if plan: G_["Neck"], G_["Head"] = (exp((np.radians(plan["look"]) * k)[:, None] * Y_) for k in (.45, 1.))
    drop = .60 * c; pel = np.stack([0 * t, 0 * t, -drop], 1)
    ank = {s: H_(f"Foot.{s}") for s in "LR"}; L1, L2 = np.linalg.norm(H_("LowerLeg.L") - H_("UpperLeg.L")), np.linalg.norm(H_("Foot.L") - H_("LowerLeg.L"))
    for _ in range(6):      # 重心が足の真ん中に来るように、腰を前後へ
        hip = {s: H_("Pelvis") + pel + np.einsum("nij,j->ni", G_["Pelvis"], H_(f"UpperLeg.{s}") - H_("Pelvis")) for s in "LR"}; knee = {}
        for s, g in (("L", 1), ("R", -1)):
            pole = np.stack([one, g * .22 * c, 0 * t], 1); d1, d2, ax, full = two(hip[s], np.broadcast_to(ank[s], (n, 3)), L1, L2, pole); info[f"脚{s}"] = full; knee[s] = hip[s] + d1 * L1; h0 = np.array([0, -1., 0]); r1, r2 = unit(H_(f"LowerLeg.{s}") - H_(f"UpperLeg.{s}")), unit(H_(f"Foot.{s}") - H_(f"LowerLeg.{s}")); h = -ax if (ax @ h0).mean() < 0 else ax; G_[f"UpperLeg.{s}"] = frame(d1, h) @ frame(r1, h0).T; G_[f"LowerLeg.{s}"] = frame(d2, h) @ frame(r2, h0).T; G_[f"Foot.{s}"] = np.broadcast_to(np.eye(3), (n, 3, 3)); G_[f"Toes.{s}"] = G_[f"Foot.{s}"]
        ch = H_("Pelvis") + pel + np.einsum("nij,j->ni", G_["Spine"], H_("Chest") - H_("Pelvis")); com = .50 * ch + .10 * (ch + np.einsum("nij,j->ni", G_["Chest"], H_("Head") - H_("Chest"))) + .10 * ch + .20 * .25 * (hip["L"] + knee["L"] + hip["R"] + knee["R"]) + .10 * .25 * (knee["L"] + ank["L"] + knee["R"] + ank["R"]); pel[:, 0] -= (com[:, 0] - (com[0, 0] + .02 * c)) / .85
    D, P = rig.fk(dict(G_), pel); info["重心"] = com[:, 0]
    for s, g in (("L", 1), ("R", -1)):
        m = np.array([1, g, 1.]); shape = hand(rig, "pinch", s, 1., None, skin); D1, P1 = rig.fk({k: v[None] for k, v in shape.items()}, np.zeros((1, 3))); w0 = H_(f"Hand.{s}"); tips = [P1[rig.i[f"{f}3.{s}"], 0] + D1[rig.i[f"{f}3.{s}"], 0] @ (rig.T[rig.i[f"{f}3.{s}"]] - H_(f"{f}3.{s}")) * .8 for f in ("Index", "Thumb")]; o = np.mean(tips, 0) - w0; info[f"つまむ点{s}"] = o
        A0 = P[rig.i[f"UpperArm.{s}"]]; lu, lf = np.linalg.norm(H_(f"Forearm.{s}") - H_(f"UpperArm.{s}")), np.linalg.norm(w0 - H_(f"Forearm.{s}"))
        # つまむ点の道すじ：体の横から下り、輪をつまみ、体の外側を通って腰へ
        lo = lows[s]; side = SIDE; a = ss5(.1, 1.45, t)[:, None]; b = ss5(FREE[1], END - .1, t)[:, None]; z = lo[2] + (high[2] - lo[2]) * up; pull = draw * ss5(GRAB[1] - .05, UP[0] + .55, t) * (1 - ss5(.10, .42, up)); out = np.interp(z, [.05, .45, .80, .94], [0, .035, .045, 0]); q = np.stack([lo[0] + (high[0] - lo[0]) * up + pull, lo[1] + (high[1] - lo[1]) * up + out + pull * .35, z], 1); over = np.stack([0 * t, .10 * np.sin(np.pi * a[:, 0]), 0 * t], 1); q = side * (1 - a) + q * a + over; q = q * (1 - b) + side * b + np.stack([0 * t, .05 * np.sin(np.pi * b[:, 0]), 0 * t], 1); q = q * m
        if plan: q = plan["path"][s]; grip = plan["grip"][s]; fw0, palm0, pole0 = plan["aim"][s], plan["palm"][s], plan["pole"][s]
        if real is not None and plan: hold = plan["hold"][s][:, None]; q = q * (1 - hold) + real[s] * hold
        elif real is not None: hold = (ss5(GRAB[0] + .1, GRAB[1], t) * (1 - ss5(FREE[0] + .1, FREE[1] + .1, t)))[:, None]; q = q * (1 - hold) + real[s] * hold
        fw = unit(np.stack([.10 + 0 * t, g * (.10 * (1 - c)), -1 + 0 * t], 1))
        if plan: fw = unit(fw0)
        for _ in range(4):      # 手の向きは前腕になじませる
            palm = palm0 if plan else np.stack([0 * t, -g * one, 0 * t], 1); ax = unit(np.cross(fw, palm)); RH = frame(fw, palm - (palm * fw).sum(1, keepdims=True) * fw) @ frame(np.array([0, g * 1., 0]), np.array([0, 0, -1.])).T; w = q - np.einsum("nij,j->ni", RH, o); pole = np.stack([-1 + 0 * t, g * (.35 + .3 * c), -.15 + 0 * t], 1); pole = pole0 if plan else pole; d1, d2, h, full = two(A0, w, lu, lf, pole); fw = unit(d2 * .75 + (fw0 * .55 if plan else np.stack([.1 + 0 * t, 0 * t, -1 + 0 * t], 1) * .45))
        h0 = np.array([0, 0, -1. * g]); r0 = np.array([0, g * 1., 0]); e0 = np.cross(r0, np.array([-1., 0, 0])); ru, rf = unit(H_(f"Forearm.{s}") - H_(f"UpperArm.{s}")), unit(w0 - H_(f"Forearm.{s}")); G_[f"UpperArm.{s}"] = frame(d1, h) @ frame(ru, e0).T; F_ = frame(d2, h) @ frame(rf, e0).T; G_[f"Forearm.{s}"] = F_; G_[f"Hand.{s}"] = RH; info[f"腕{s}"] = full; info[f"手首{s}"] = np.degrees(np.arccos(np.clip((d2 * fw).sum(1), -1, 1)))
        # 前腕のねじれを2本の補助の骨へ配る
        tw = np.swapaxes(F_, 1, 2) @ RH; v = tw @ r0; from_ = np.stack([between_(r0, x) for x in v]); ang = log(np.swapaxes(from_, 1, 2) @ tw) @ r0; info[f"前腕のねじれ{s}"] = np.degrees(ang)
        for j, k in ((1, .33), (2, .66)):
            if f"ForearmTwist{j}.{s}" in rig.i: G_[f"ForearmTwist{j}.{s}"] = F_ @ exp((ang * k)[:, None] * r0)
        relax = hand(rig, "pinch", s, .28)
        for k, v in shape.items():
            if k != f"Hand.{s}": G_[k] = RH @ slerp(np.broadcast_to(relax[k], (n, 3, 3)), np.broadcast_to(v, (n, 3, 3)), grip)
        info[f"道{s}"] = q
    D, P = rig.fk(G_, pel); return G_, pel, D, P, info


def between_(a, b): v = np.cross(a, b); c = a @ b; K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); return np.eye(3) + K + K @ K / (1 + c)


def lbs(rig, V, W, D, P, f): return np.einsum("nb,bij,nbj->ni", W, D[:, f], V[:, None] - rig.H[None], optimize=True) + W @ P[:, f]


def dense(rig, p): W = np.zeros((len(p.V), len(rig.names))); [W.__setitem__((slice(None), rig.i[k]), w) for k, w in p.W.items() if k in rig.i]; return W / W.sum(1, keepdims=True)


class Hands:
    """本物の手の肌（手首から先）。体の殻の手は、面を外して描かない"""
    def __init__(s, d, rig):
        p = d["parts"]["Face.Skin"]; W = dense(rig, p); on = lambda W: W[:, [rig.i[k] for k in rig.names if k.split(".")[0].rstrip("123") in ("Hand", "Index", "Middle", "Ring", "Little", "Thumb")]].sum(1); w = on(W); s.V, s.T = compact(np.asarray(p.V, float), p.T[(w[p.T] > .02).all(1)]); u = np.unique(p.T[(w[p.T] > .02).all(1)]); s.W = W[u]; s.V = np.asarray(p.V, float)[u]; m = np.full(len(p.V), -1); m[u] = np.arange(len(u)); s.T = m[p.T[(w[p.T] > .02).all(1)]]; s.on = on
    def cut(s, BT, BW, k=.5): return BT[~(s.on(BW)[BT] > k).all(1)]


def noarms(rig, BT, BW):
    """当たりの体から、肩から先を外す（手もとの仕事で、腕に布や板が引っかからないように）"""
    w = BW[:, [i for k, i in rig.i.items() if k.split(".")[0].rstrip("123") in ("UpperArm", "Forearm", "ForearmTwist", "UpperArmTwist", "Hand", "Index", "Middle", "Ring", "Little", "Thumb")]].sum(1); return BT[~(w[BT] > .5).any(1)]
