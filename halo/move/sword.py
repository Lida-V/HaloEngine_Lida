# Copyright (c) 2026 Lida
"""剣を持つ素材（S001〜S005）。柄の位置と刃の向きを先に決め、この体の上で両腕を解く（腕の長さが違っても、手が柄から外れない）。"""
import numpy as np
from .shape import of
from .tools import *


def hand(rig, sd):
    H = lambda n: rig.H[rig.i[f"{n}.{sd}"]]; w = H("Hand"); f = unit(H("Middle1") - w); th = H("Index1") - H("Little1"); th = unit(th - (th @ f) * f); return dict(f=f, th=th, off=(H("Middle1") - w) * .86 + np.array([0, 0, -of(rig).limb["Hand"]]))


def reach(rig, sd, A, W, pole):
    """手首を W へ。肘は pole の側へ出す"""
    U, Fo, Ha = (rig.H[rig.i[f"{n}.{sd}"]] for n in ("UpperArm", "Forearm", "Hand")); a0, b0 = Fo - U, Ha - Fo; l1, l2 = np.linalg.norm(a0), np.linalg.norm(b0); v = W - A; L = np.linalg.norm(v, axis=1); c = np.clip(L, .06, (l1 + l2) * .998); e = v / L[:, None]; q = smooth(unit(pole - (pole * e).sum(1)[:, None] * e), 2.); q = unit(q - (q * e).sum(1)[:, None] * e); x = (l1 ** 2 - l2 ** 2 + c ** 2) / (2 * c); K = A + e * x[:, None] + q * np.sqrt(np.maximum(l1 ** 2 - x ** 2, 0))[:, None]; E = A + e * c[:, None]; h = np.cross(K - A, E - K); r = -Z * (1 if sd == "L" else -1); return frame(K - A, h) @ frame(a0, r).T, frame(E - K, h) @ frame(b0, r).T, K, E


def push_out(rig, D, P, pts, r, dt, fwd):
    """点 pts が胴・頭へ入る分だけ動かす量 (F,3)。胴からは体の前 fwd の側へ、頭からはまっすぐ離す（頭でも前へ寄せると、手が顔の前を追いかけて離れきらない）。前後のコマへなめらかにつなぐ"""
    from scipy.ndimage import maximum_filter1d
    go = np.zeros_like(pts[0]); cap = of(rig).caps(D, P, rig)
    for _ in range(5):
        push, deep = np.zeros_like(go), np.zeros(len(go))
        for n, p, q, rr in cap:
            ab = q - p; a1 = unit(ab)
            for x in pts:
                x = x + go; u = np.clip(((x - p) * ab).sum(1) / np.maximum((ab ** 2).sum(1), 1e-9), 0, 1); v = x - p - ab * u[:, None]; g = fwd - (fwd * a1).sum(1)[:, None] * a1; g = unit(unit(g) * (n != "Head") + v / (rr + r) * .5); b = (v * g).sum(1); c = (rr + r) ** 2 - (v ** 2).sum(1); d = np.where(c > 0, -b + np.sqrt(np.maximum(b * b + c, 0)), 0); m = d > deep; push[m] = (g * d[:, None])[m]; deep = np.maximum(deep, d)
        if deep.max() < .002: break
        go = go + unit(smooth(push, .05 / dt) + 1e-9 * fwd) * smooth(maximum_filter1d(np.maximum(deep, 0), 2 * int(.06 / dt) + 1), .05 / dt)[:, None]
    return go


def hold(rig, G, pel, sw, pick, dt):
    """G の両腕を、柄を握る形に解き直す。戻り値は剣の {pos: 柄 (F,3), blade: 刃の向き (F,3), side: つばの向き (F,3)}（骨格の座標）と、握りのずれ cm"""
    from .clips import Q
    D, P = rig.fk(G, pel); C = D[rig.i["UpperChest"]]; toC = lambda v: mv(C, np.asarray(v, float) @ Q.T); H = lambda n, s: rig.H[rig.i[f"{n}.{s}"]]; ln = np.mean([np.linalg.norm(H("Forearm", s) - H("UpperArm", s)) + np.linalg.norm(H("Hand", s) - H("Forearm", s)) for s in "LR"]); k = ln / sw.get("ref_arm", .419); sh = {s: P[rig.i[f"UpperArm.{s}"]] for s in "LR"}; mid = P[rig.i["UpperChest"]] + mv(C, (H("UpperArm", "L") + H("UpperArm", "R")) / 2 - rig.H[rig.i["UpperChest"]]); gp = mid + toC((pick(sw["grip"]) - np.array(sw.get("ref_mid", [0, .03, -.016]))) * k); bl = unit(toC(pick(sw["blade"]))); shift = push_out(rig, D, P, [gp, gp - bl * sw.get("back", .085) * k], 2 * of(rig).limb["Hand"], dt, C[:, :, 0]); gp = gp + shift; two = np.clip(pick(np.asarray(sw["two"], float)[:, None])[:, 0], 0, 1); down = toC([0, -.15, 0]); geo = {s: hand(rig, s) for s in "LR"}
    def grab(sd, point):
        g = geo[sd]; sg = 1 if sd == "L" else -1; pole = toC([.7 * sg, -.6, -.4]); f = unit(point - sh[sd]) + down; f = unit(f - (f * bl).sum(1)[:, None] * bl); lean = np.full(len(f), np.radians(18))
        for _ in range(10):
            ax = g["th"] * np.cos(lean)[:, None] + g["f"] * np.sin(lean)[:, None]; R = frame(bl, f) @ np.swapaxes(frame(ax, np.broadcast_to(g["f"], ax.shape)), 1, 2); Ua, Fa, K, E = reach(rig, sd, sh[sd], point - mv(R, g["off"]), pole); fo = unit(E - K); phi = np.degrees(np.arccos(np.clip((fo * bl).sum(1), -1, 1))); lean = .5 * lean + .5 * np.radians(np.clip(90 - phi, 8, 52)); c = fo - (fo * bl).sum(1)[:, None] * bl; ok = np.linalg.norm(c, axis=1) > .2; f = np.where(ok[:, None], unit(f + unit(c)), f); f = smooth(f, 1.5); f = unit(f - (f * bl).sum(1)[:, None] * bl); lean = smooth(lean, 1.5)
        return R, Ua, Fa, E, K
    back = sw.get("back", .085) * k; w = two[:, None]; tip = {x: (rig.T[rig.i[f"Hand.{x}"]] - rig.H[rig.i[f"Hand.{x}"]]) * 1.3 for x in "LR"}
    for turn in range(6):   # 握った手と前腕が体へ入るなら、入った分だけ柄を外へ出して握り直す
        R, Ua, Fa, E, K1 = grab("R", gp); real = E + mv(R, geo["R"]["off"]); hold_ = real - bl * back; R2, Ub, Fb, E2, K2 = grab("L", hold_)
        if two.min() < .999:   # 片手になる間は、素材の左腕へ戻す
            R2 = slerp(G["Hand.L"], R2, two); W = P[rig.i["Hand.L"]] * (1 - w) + (hold_ - mv(R2, geo["L"]["off"])) * w; Ub, Fb, K2, E2 = reach(rig, "L", sh["L"], W, toC([.7, -.6, -.4]))
        if turn < 5: mine = lambda x: x * w + gp * (1 - w); gp = gp + push_out(rig, D, P, [E, E + mv(R, tip["R"]), E * .7 + K1 * .3, mine(E2), mine(E2 + mv(R2, tip["L"])), mine(E2 * .7 + K2 * .3)], 1.15 * of(rig).limb["Hand"], dt, C[:, :, 0])
    G["UpperArm.R"], G["Forearm.R"], G["Hand.R"] = Ua, Fa, R
    G["UpperArm.L"], G["Forearm.L"], G["Hand.L"] = Ub, Fb, R2; gap = np.linalg.norm(E2 + mv(R2, geo["L"]["off"]) - hold_, axis=1)[two > .99]; return dict(pos=real, blade=bl, side=mv(R, geo["R"]["f"])), round(float(max(np.linalg.norm(real - gp, axis=1).max(), gap.max(initial=0))) * 100, 1)
