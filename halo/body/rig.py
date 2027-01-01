# Copyright (c) 2026 Lida
"""骨格・重み・ねじれの補助骨。骨の名前と「休止からの世界の回転」の持ち方は core/rig.py と同じ。"""
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu
from ..core.geom import ss, unit
from ..core.rig import Rig
from . import topo
FINGERS = ("Index", "Middle", "Ring", "Little", "Thumb")


def rot(axis, deg):
    """軸のまわりの回転。deg は配列でもよい"""
    a = unit(axis); t = np.radians(np.asarray(deg, float)); K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]]); return np.eye(3) + np.sin(t)[..., None, None] * K + (1 - np.cos(t))[..., None, None] * (K @ K)


def swing_twist(R, axis):
    """R = 振り @ ひねり。戻り値 (振り, ひねりの角度 ラジアン)"""
    a = unit(axis); d = R @ a; v = np.cross(np.broadcast_to(a, d.shape), d); c = (d * a).sum(-1); k = 1 / np.maximum(1 + c, 1e-6); Z = np.zeros_like(c); K = np.stack([Z, -v[..., 2], v[..., 1], v[..., 2], Z, -v[..., 0], -v[..., 1], v[..., 0], Z], -1).reshape(c.shape + (3, 3)); S = np.eye(3) + K + (K @ K) * k[..., None, None]; T = np.swapaxes(S, -1, -2) @ R; p = unit(np.cross(a, [1, 0, 0] if abs(a[0]) < .8 else [0, 1, 0])); q = np.cross(a, p); return S, np.arctan2((T @ p @ q), (T @ p @ p))


class BodyRig(Rig):
    """ひねりを腕・脚の長さへ分ける補助骨つき。fk() を呼ぶと自動で決まる"""
    def helpers(s, D, G):
        super().helpers(D, G)
        for sd in "LR":
            for a, p, n in ((f"UpperArm.{sd}", f"Shoulder.{sd}", "UpperArm"), (f"UpperLeg.{sd}", "Pelvis", "UpperLeg")):
                if a not in s.i: continue
                i, j = s.i[a], s.i[p]; ax = unit(s.T[i] - s.H[i]); S, t = swing_twist(np.swapaxes(D[j], -1, -2) @ D[i], ax)
                for k, f in ((1, 0.), (2, .5)): D[s.i[f"{n}Twist{k}.{sd}"]] = D[j] @ S @ rot(ax, np.degrees(t * f))
            i, j = s.i[f"Forearm.{sd}"], s.i[f"Hand.{sd}"]; ax = unit(s.T[i] - s.H[i]); _, t = swing_twist(np.swapaxes(D[i], -1, -2) @ D[j], ax)
            for k, f in ((1, .36), (2, .72)): D[s.i[f"ForearmTwist{k}.{sd}"]] = D[i] @ rot(ax, np.degrees(t * f))


def bones(s):
    """寸法から骨の一覧"""
    J, B = s.J, {}
    def add(n, h, t, p): B[n] = dict(head=np.asarray(h, float).tolist(), tail=np.asarray(t, float).tolist(), parent=p)
    add("Root", [0, 0, 0], [0, 0, .1], None); c = ["Pelvis", "Spine", "Chest", "UpperChest", "Neck", "Head"]
    for a, b, p in zip(c, c[1:] + [None], ["Root"] + c): add(a, J[a], J[b] if b else J["Head"] + [0, 0, .8 * s.h], p)
    O = np.array([s.cx, 0, s.zc]); add("Jaw", O + np.array([.02, 0, .23]) * s.h, O + np.array([.32, 0, .02]) * s.h, "Head")
    for sd, k in (("L", 1), ("R", -1)):
        m = np.array([1, k, 1]); e = O + s.eb[0] * s.h; add(f"Eye.{sd}", e * m, (e + [.1 * s.h, 0, 0]) * m, "Head"); j = {n: np.asarray(v) * m for n, v in J.items()}
        add(f"Shoulder.{sd}", j["Shoulder"], j["UpperArm"], "UpperChest"); add(f"UpperArm.{sd}", j["UpperArm"], j["Forearm"], f"Shoulder.{sd}"); add(f"Forearm.{sd}", j["Forearm"], j["Hand"], f"UpperArm.{sd}"); add(f"Hand.{sd}", j["Hand"], j["Hand"] + np.array([0, .05 * s.H, 0]) * m, f"Forearm.{sd}")
        for q in (1, 2):   # ねじれの骨は腕・脚の骨の子（普通の Rig で読んだときも付いて行く。向きは BodyRig.helpers が決める）
            add(f"UpperArmTwist{q}.{sd}", j["UpperArm"], j["Forearm"], f"UpperArm.{sd}"); add(f"ForearmTwist{q}.{sd}", j["Forearm"], j["Hand"], f"Forearm.{sd}")
            add(f"UpperLegTwist{q}.{sd}", j["UpperLeg"], j["LowerLeg"], f"UpperLeg.{sd}")
        add(f"ElbowBend.{sd}", j["Forearm"], j["Forearm"] + [0, .02 * k, 0], f"UpperArm.{sd}"); add(f"UpperLeg.{sd}", j["UpperLeg"], j["LowerLeg"], "Pelvis"); add(f"LowerLeg.{sd}", j["LowerLeg"], j["Foot"], f"UpperLeg.{sd}"); add(f"KneeBend.{sd}", j["LowerLeg"], j["LowerLeg"] - [0, 0, .02], f"UpperLeg.{sd}"); add(f"Foot.{sd}", j["Foot"], j["Toes"], f"LowerLeg.{sd}"); add(f"Toes.{sd}", j["Toes"], j["ToesEnd"], f"Foot.{sd}")
        for f, n in enumerate(FINGERS):
            for q in range(3): add(f"{n}{q + 1}.{sd}", s.JF[f][q] * m, s.JF[f][q + 1] * m, f"Hand.{sd}" if q == 0 else f"{n}{q}.{sd}")
    return B


def soft(N, f):
    """元の点につけた印（0〜1）を細かくした網目へなめらかに移す"""
    a = np.array([float(f(k)) for k in N.name]); return N.S @ np.concatenate([a, a[~N.seam]])


def ramp(x, c, w): return ss(c - w, c + w, x)


def weights(s, rig):
    """左半分の重みを決めて右へ写す。関節は網目の列に沿った式、肩と股は種から広げて（熱の広がり）つなぐ"""
    N, V, H, J = s.N, s.V, s.H, s.J; n = len(V); names = rig.names; ix = rig.i; W = np.zeros((n, len(names))); half = np.unique(N.F[N.side == 0]); Lside = np.zeros(n, bool); Lside[half] = True; x, y, z = V.T; tz = lambda t: s.zk + t * s.TL
    tag = lambda t: soft(N, lambda k: k[0] == t); Tt, At, Lt = tag("T") + tag("S"), tag("A"), tag("L"); hd = soft(N, lambda k: k[0] in "DBC"); hnd = soft(N, lambda k: k[0] in ("H", "HQ", "F") and not (len(k) > 1 and k[1] == 9 and k[0] != "F")); ft = soft(N, lambda k: k[0] == "J" or (k[0] in ("H", "HQ") and k[1] == 9))
    arm = (At + hnd) > .5; lg = (Lt + ft) > .5
    # 背骨：高さで順に渡す
    c = [("Pelvis", None), ("Spine", J["Spine"][2]), ("Chest", J["Chest"][2]), ("UpperChest", J["UpperChest"][2]), ("Neck", tz(1.10))]; T = np.zeros_like(W); a = np.ones(n); zz = z - .10 * (x + .01 * H) * ss(1.0, 1.15, (z - s.zk) / s.TL)
    for (p, _), (q, h) in zip(c, c[1:]): r = ramp(zz, h, .036 * H if q != "Neck" else .020 * H); T[:, ix[p]] += a * (1 - r); a = a * r
    T[:, ix["Neck"]] += a
    # 頭：首の上半分から顎の下まで。顎の線より上は頭だけ
    top = soft(N, lambda k: k[0] in "DC") > .97; low = soft(N, lambda k: not (k[0] in "DCB" or (k[0] == "T" and k[1] >= 13))) > .97; e = np.concatenate([N.E, N.E[:, ::-1]]); g = 1 / np.maximum(np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1), 1e-5); A = coo_matrix((g, e.T), (n, n)).tocsr(); Lp = diags(np.asarray(A.sum(1)).ravel()) - A; fr = np.flatnonzero(~top & ~low); r = top.astype(float); r[fr] = splu(Lp[fr][:, fr].tocsc()).solve(-(Lp[fr] @ r))   # 首の途中から顎の線まで、面に沿った距離でなだらかに渡す
    T = T * (1 - r[:, None]); T[:, ix["Head"]] += r
    # 種
    U, E, Wr, P, K, F = J["UpperArm"], J["Forearm"], J["Hand"], J["UpperLeg"], J["LowerLeg"], J["Foot"]
    S = np.zeros((n, 4)); tau = (z - s.zk) / s.TL; seed_t = (Tt > .5) & ((tau < .80) & (tau > .36) | (np.abs(y) < .036 * H) & (tau > .30) | (tau > 1.13)) | (hd > .5); seed_a = arm & (y > U[1] + .030 * H); d = np.abs(np.clip((y - .03 * H) / (U[1] - .03 * H), 0, 1)); mid = J["Shoulder"] + (U - J["Shoulder"]) * d[:, None]; seed_s = (Tt > .5) & (y > .050 * H) & (y < U[1] - .020 * H) & (z > U[2] + .012 * H); seed_l = lg & (z < tz(-.10)) | lg & (y > P[1] + .030 * H) & (z < tz(.06)); crotch = soft(N, lambda k: k[0] == "S" and k[1] == 0) > .5
    seed_t = seed_t & ~seed_s | crotch
    for k, q in enumerate((seed_t, seed_a, seed_s, seed_l)): S[q, k] = 1
    S[crotch] = [.75, 0, 0, .25]; fix = (S.sum(1) > 0); e = np.concatenate([N.E, N.E[:, ::-1]]); e = e[Lside[e].all(1)]; A = coo_matrix((np.ones(len(e)), e.T), (n, n)).tocsr(); fr = np.flatnonzero(~fix & Lside); Lp = diags(np.asarray(A.sum(1)).ravel()) - A; S[fr] = splu(Lp[fr][:, fr].tocsc()).solve(-(Lp[fr][:, np.flatnonzero(fix)] @ S[fix]))
    M = diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    for _ in range(6): S = np.where(Lside[:, None], .5 * S + .5 * (M @ S), S)
    S /= np.maximum(S.sum(1, keepdims=True), 1e-9); W = T * S[:, :1]; W[:, ix["Shoulder.L"]] += S[:, 2]
    # 腕
    def limb(w, u, e, bend, t1, t2, lo):
        """w: この手足の量、u: 0〜1 の位置、e: 先の骨の割合。根元ほどひねらない"""
        b = 1.1 * e * (1 - e); up = w * (1 - e - b / 2); W[:, ix[bend]] += w * b; k2 = 1 - np.abs(u - .48) / .34; k2 = np.clip(k2, 0, 1); k1 = np.where(u < .48, 1 - k2, 0); W[:, ix[t1]] += up * k1; W[:, ix[t2]] += up * k2; W[:, ix[lo]] += up * np.clip(1 - k1 - k2, 0, 1); return w * (e - b / 2)
    ra = .021 * H * s.d.arm_r; u = (y - U[1]) / (E[1] - U[1]); e = ramp(y, E[1], ra * 1.15); fo = limb(S[:, 1], np.clip(u, 0, 1), e, "ElbowBend.L", "UpperArmTwist1.L", "UpperArmTwist2.L", "UpperArm.L")
    v = np.clip((y - E[1]) / (Wr[1] - E[1]), 0, 1); hw = ramp(y, Wr[1], .013 * H); k = np.stack([np.interp(v, [0, .12, .48], [1, 1, 0]), np.interp(v, [.12, .48, .86], [0, 1, 0]), np.interp(v, [.48, .86], [0, 1])], 1)
    for q, nm in enumerate(("Forearm.L", "ForearmTwist1.L", "ForearmTwist2.L")): W[:, ix[nm]] += fo * (1 - hw) * k[:, q]
    hand = fo * hw; Hs = H * s.d.hand
    for f, nm in enumerate(FINGERS):
        lab = soft(N, lambda k: (k[0] == "F" and k[1] == f) or (f < 4 and k[0] == "H" and k[1] in (3, 4) and k[3] // 3 == f)) if f < 4 else soft(N, lambda k: 1. if k[0] == "F" and k[1] == 4 else .45 if (k[0] == "H" and k[1] in (1, 2) and k[3] == 0) else 0)
        jf = s.JF[f]; D = unit(jf[3] - jf[1]); r = (s.F[f]["r"] if f < 4 else .0056) * Hs; p = lambda q: (V - jf[q]) @ D; g = hand * lab * (ramp(p(0), .001 * Hs, .0115 * Hs) if f < 4 else ramp(p(0), .008 * Hs, .014 * Hs)); hand = hand - g
        for q in (1, 2): t = ramp(p(q), 0, r * 1.0) * (lab > .5); W[:, ix[f"{nm}{q}.L"]] += g * (1 - t); g = g * t
        W[:, ix[f"{nm}3.L"]] += g
    W[:, ix["Hand.L"]] += hand
    # 脚
    rl = .033 * H * s.d.leg_r; u = np.clip((P[2] - z) / (P[2] - K[2]), 0, 1); e = ramp(-z, -K[2], rl * 1.15); lo = limb(S[:, 3], u, e, "KneeBend.L", "UpperLegTwist1.L", "UpperLegTwist2.L", "UpperLeg.L"); Hf = H * s.d.foot; d = (F[2] - z) * .75 + (x - F[0]) * .55; a = ramp(d, .002 * Hf, .024 * Hf); t = ramp((V - J["Toes"]) @ unit(J["ToesEnd"] - J["Toes"]), .001 * Hf, .010 * Hf); W[:, ix["LowerLeg.L"]] += lo * (1 - a); W[:, ix["Foot.L"]] += lo * a * (1 - t); W[:, ix["Toes.L"]] += lo * a * t
    # 右へ写す。中央の線は左右の平均
    sw = np.array([ix[(b[:-1] + ("R" if b[-1] == "L" else "L")) if b[-2:] in (".L", ".R") else b] for b in names]); R = W[N.mirror][:, sw]; W = np.where(Lside[:, None] & Lside[N.mirror][:, None], (W + R) / 2, np.where(Lside[:, None], W, R))
    th = np.sort(W, 1)[:, -5][:, None]; W = np.where(W > np.maximum(th + 1e-9, 1e-3), W, 0); return W / W.sum(1, keepdims=True)


def skin(V, W, rig, D, P, f=0):
    """重みで混ぜた行列 (点,3,4) と動かした点"""
    R = D[:, f]; t = P[:, f] - np.einsum("bij,bj->bi", R, rig.H); M = np.einsum("vb,bij->vij", W, np.concatenate([R, t[..., None]], 2)); return M, np.einsum("vij,vj->vi", M[:, :, :3], V) + M[:, :, 3]
