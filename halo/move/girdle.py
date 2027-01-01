# Copyright (c) 2026 Lida
"""肩：腕を動かすと、鎖骨と肩甲骨も付いて動く。骨は Shoulder（鎖骨の付け根 → 肩関節）の1本だけなので、肩甲骨の回りで肩関節がずれる分も、この骨の向きに含める。

値は、10人の実測から作った式（Robert-Lachaine ほか 2013、動かしながら・自分の力：腕を1°上げるごとに 後ろへ 0.152°・上へ 0.109°・肩甲骨の上向きの回り 0.337°）と、
参考動画「肩の動き確認アプリ」の値（腕 99/125/170° で、鎖骨は後ろへ 7/12/22°・上へ 7/7/11°・ねじれ 16/27/35°）の中間。ねじれの平均 31° は Ludewig ほか 2009 とも合う。
【仮】実測の無い所：腕を体の前で交差させたとき前へ CROSS、腕を後ろへ引いたとき後ろへ BEHIND。肩を回す動画の可動域（前 16°・後ろ 17°）より内側に置いた"""
import numpy as np
from .shape import of
from .tools import *
LIFT = (0, 30, 60, 100, 125, 170, 180)   # 腕の上がり（度、真下が0）
BACK = (0, 1.5, 3.5, 7, 10, 15, 16)       # 肩関節が後ろへ（度）。肩甲骨が後ろへ傾くと関節は前へ戻るので、鎖骨だけの値（11/15/24°）より小さい
UP = (-5, -2.5, 1, 5, 8, 15, 16)          # 上へ（度）。0 が素体の休止の形で、腕を下げて立つと -5
ROLL = (0, 2, 7, 16, 25, 34, 35)          # 鎖骨の軸まわりに、上の面が後ろへ（度）
SKIN = .5                                 # 皮膚は骨のねじれの半分だけ付いて来る
CROSS, BEHIND = 14., 12.
# 肩を回す（上 → 後ろ → 下 → 前）：動画の1周。安静からの (後ろへ, 上へ)
CIRCLE = np.array([[0, 0], [8, 11], [17, 0], [10, -6], [-5, -7], [-16, -2], [-13, 9]], float)


def angles(d, sg):
    """胸から見た上腕の向き d (F,3)（前・左・上）→ 肩の (後ろへ, 上へ, ねじれ) 度。sg: 左 1・右 -1"""
    d = unit(d); e = np.degrees(np.arccos(np.clip(-d[:, 2], -1, 1))); side = np.degrees(np.arctan2(d[:, 0], sg * d[:, 1])); level = np.hypot(d[:, 0], d[:, 1])   # side: 真横 0・前 90・後ろ -90
    side = np.where(side < -135, side + 360, side); return np.interp(e, LIFT, BACK) - CROSS * level * ss(80, 150, side) + BEHIND * level * ss(0, 90, -side), np.interp(e, LIFT, UP), np.interp(e, LIFT, ROLL)


def turn(d, sg, back=0., up=0.):
    """胸から見た Shoulder の骨の回転 (F,3,3)。back・up は足す分（度）"""
    b, u, r = angles(d, sg); return deg(Z, sg * (b + back)) @ deg(X, sg * (u + up)) @ deg(Y, -SKIN * r)


def clear_dir(rig, d, sg, t_deg=None, start=120., full=160., head_k=1.5, arm_k=1.0):
    """高挙上時に頭・髪とのクリアランスが不足する骨格だけ、純骨格寸法から求めた外転角を d へ併用する。
    既存の angles()/turn() の挙動は変えない（move_check.py 非影響）。"""
    d = unit(np.asarray(d, float))
    if rig is None or not {"Head", "UpperArm.L", "UpperArm.R", "Forearm.L", "Forearm.R"} <= set(rig.i): return d
    sd = "L" if sg > 0 else "R"
    sh = of(rig)
    ua, fa = rig.H[rig.i[f"UpperArm.{sd}"]], rig.H[rig.i[f"Forearm.{sd}"]]
    head_ry = float(sh.head[2])
    arm_r = float(sh.limb["UpperArm"])
    ua_len = max(float(np.linalg.norm(fa - ua)), 1e-6)
    need = head_k * head_ry + arm_k * arm_r
    deficit = max(0., need - abs(float(ua[1])))
    if deficit <= 1e-6: return d
    e = float(np.degrees(np.arccos(np.clip(-d[2], -1., 1.)))) if t_deg is None else float(t_deg)
    abd = float(np.degrees(np.arcsin(np.clip(deficit / ua_len, 0., .6)))) * float(ss(start, full, e))
    if abd <= 1e-6: return d
    sy = float(np.sin(np.radians(abd)))
    cur = sg * float(d[1])
    if cur >= sy: return d
    xz = np.hypot(d[0], d[2])
    if xz <= 1e-9: return d
    c = float(np.sqrt(max(1. - sy * sy, 0.))) / xz
    return unit(np.array([d[0] * c, sg * sy, d[2] * c], float))


def circle(t, period=2.6):
    """肩を回す。t 秒 → 足す分 (後ろへ, 上へ)"""
    from scipy.interpolate import CubicSpline
    n = len(CIRCLE); x = CubicSpline(np.arange(n + 1) / n, np.r_[CIRCLE, CIRCLE[:1]], bc_type="periodic")(np.mod(np.asarray(t, float) / period, 1)); return x[:, 0], x[:, 1]


def still(rig, G, sd):
    """素材の鎖骨が前後に動いていない（作っていない）か"""
    n = f"Shoulder.{sd}"
    if n not in G: return True
    v = np.einsum("fji,fjk,k->fi", G["UpperChest"], G[n], rig.H[rig.i[f"UpperArm.{sd}"]] - rig.H[rig.i[n]]); return float(np.degrees(np.arctan2(v[:, 0], np.abs(v[:, 1]))).std()) < .5


def add(rig, G, pel, dt, scale, keep=True):
    """鎖骨の動きが入っていない素材へ足す。体・反対の手の近くにある手は、元の場所に残るよう肘で受ける（keep=False なら留めない。剣のように、あとで両腕を解き直す物）。戻り値は足した側"""
    side = [s for s in "LR" if still(rig, G, s)]
    if not side: return side
    D, P = rig.fk(G, pel); T = D[rig.i["UpperChest"]]; sh = of(rig); m = 1 / scale; W = {s: P[rig.i[f"Hand.{s}"]].copy() for s in "LR"}; both = ss(.30 * m, .16 * m, np.linalg.norm(W["L"] - W["R"], axis=1)); cap = sh.caps(D, P, rig); old = {}
    for sd in side:
        sg = 1 if sd == "L" else -1; U, Fo, Ha = (rig.i[f"{n}.{sd}"] for n in ("UpperArm", "Forearm", "Hand")); near = both
        for _, p, q, r in cap: ab = q - p; u = np.clip(((W[sd] - p) * ab).sum(1) / np.maximum((ab ** 2).sum(1), 1e-9), 0, 1); near = np.maximum(near, ss(.20 * m, .08 * m, np.linalg.norm(W[sd] - p - ab * u[:, None], axis=1) - r))
        a, b = P[Fo] - P[U], P[Ha] - P[Fo]; bent = np.linalg.norm(a + b, axis=1) / (np.linalg.norm(a, axis=1) + np.linalg.norm(b, axis=1)); near = near * ss(.995, .955, bent) * ss(.20, .36, bent)   # 伸び切った腕と、深くたたんだ腕は手を留めない（わずかな差で、ひじが大きく跳ねる）
        d = np.einsum("fji,fj->fi", T, a); d = smooth(d, .08 / dt); old[sd] = (a, b, smooth(near, .08 / dt) * keep); G[f"Shoulder.{sd}"] = T @ turn(d, sg)
    P = rig.fk(G, pel)[1]
    for sd in side:
        a, b, k = old[sd]; A = P[rig.i[f"UpperArm.{sd}"]]; free = A + a + b; goal = free + (W[sd] - free) * k[:, None]; l1, l2 = np.linalg.norm(a[0]), np.linalg.norm(b[0]); v = goal - A; L = np.linalg.norm(v, axis=1); c = np.clip(L, abs(l1 - l2) + .01, (l1 + l2) * .9995); e = v / L[:, None]
        e0 = unit(a + b); pole = mv(between(e0, e), a - (a * e0).sum(1)[:, None] * e0); pole = unit(pole + 1e-9); x = (l1 ** 2 - l2 ** 2 + c ** 2) / (2 * c); y = np.sqrt(np.maximum(l1 ** 2 - x ** 2, 0)); K = e * x[:, None] + pole * y[:, None]; K = unit(a + smooth(K - a, .05 / dt)) * l1; go = k > 1e-4
        for n, R in ((f"UpperArm.{sd}", between(a, K)), (f"Forearm.{sd}", between(b, goal - A - K))): G[n] = np.where(go[:, None, None], R @ G[n], G[n])
    return side
