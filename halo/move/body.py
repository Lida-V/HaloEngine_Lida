# Copyright (c) 2026 Lida
"""体の物理。体を13個の質量のかたまりとみなし、動きを調べる・直す。
  空中   : 重心は放物線だけを通る。全身の回転の勢い（角運動量）は一定
  床の上 : 床は押すことしかできない。押す力の中心は足の裏の中にある。押す力には上限がある
  関節   : 出ている力（トルク）を逆動力学で求め、人が出せる目安と比べる
scale は骨格の単位 → m。"""
import numpy as np
from .shape import across, of
from .tools import *
# 骨, 相手の点, 全体に占める質量, 重心の位置(割合), 回転半径/長さ（横・縦）… de Leva 1996 の女性の値
SEG = [("Head", "頭頂", .0668, .45, .30, .26), ("UpperChest", "Neck", .1545, .50, .40, .42), ("Chest", "UpperChest", .1465, .5, .45, .55), ("Pelvis", "Spine", .1247, .2, .9, .9)]
for s in "LR": SEG += [(f"UpperArm.{s}", f"Forearm.{s}", .0255, .575, .27, .15), (f"Forearm.{s}", f"Hand.{s}", .0194, .50, .30, .10), (f"UpperLeg.{s}", f"LowerLeg.{s}", .1478, .361, .37, .16), (f"LowerLeg.{s}", f"Foot.{s}", .0481, .44, .27, .09), (f"Foot.{s}", f"Toes.{s}", .0129, .5, .30, .14)]
LIMIT = {"ankle": 2.6, "knee": 3.6, "hip": 3.8}   # 体重 1kg あたりの力の目安 Nm
HOLD = .05                            # 力は、この秒数続いた高さで決める。着地の最初の約 50 ミリ秒の衝撃の山は、筋が反応するより速く、骨と軟らかい組織が受けるので、関節の筋の目安とは比べない
KNEEL = .195                          # 床についているとみなすひざの高さ m（身長 1.6m のとき。撮影から取り出した素材は、ついたひざが 10cm ほど浮いている）


def held(x, dt, sec=HOLD):
    """sec 秒以上続いた高さの列（それより短い山は、その裾の高さまで下がる）。コマの間は直線とみなすので、コマ数にも、切り出した長さにもよらない"""
    from scipy.ndimage import maximum_filter1d, minimum_filter1d
    n = len(x); h = .0025; t = np.arange(n) * dt; g = np.arange(int(round((n - 1) * dt / h)) + 1) * h; k = 2 * int(round(sec / h / 2)) + 1; v = np.pad(np.interp(g, t, x), k, mode="edge"); v = maximum_filter1d(minimum_filter1d(v, k), k)[k:-k]; return np.minimum(np.interp(t, g, v), x)


class Body:
    def __init__(s, rig, scale, mass=None):
        """mass: 体重 kg。省くと、面から測った体積で決める。節の割合は、人の値と体積の割合の中間（幾何平均）。胴の面が無い素体では人の値"""
        s.sh = sh = of(rig); mass = mass or getattr(rig, "mass", None) or sh.mass(scale); s.rig, s.k, s.mass = rig, scale, float(mass); vol = sum(sh.volume.values()); share = {x[0]: x[2] if sh.no_trunk else np.sqrt(x[2] * sh.volume[x[0]] / vol) for x in SEG}; s.i, s.c0, s.m, s.J = [], [], [], []; tot = sum(share.values())
        for b, e, m, c, kt, kl in SEG:
            i = rig.i[b]; a = rig.H[i]; z = rig.H[rig.i[e]] if e in rig.i else np.array([sh.head[0], 0, sh.top]); d = z - a; L = np.linalg.norm(d); d = d / L; m = share[b] / tot * mass; L = L * scale; s.i.append(i); s.c0.append((z - a) * c); s.m.append(m); s.J.append(m * L * L * (kt ** 2 * (np.eye(3) - np.outer(d, d)) + kl ** 2 * np.outer(d, d)))
        s.c0, s.m, s.J = np.array(s.c0), np.array(s.m), np.array(s.J)

    def com(s, D, P): return sum((P[i] + mv(D[i], c)) * m for i, c, m in zip(s.i, s.c0, s.m)) / s.mass

    def state(s, G, pel, dt):
        """重心・角運動量・慣性など。単位は m・kg・秒"""
        D, P = s.rig.fk(G, pel); C = np.stack([P[i] + mv(D[i], c) for i, c in zip(s.i, s.c0)], 1) * s.k; R = np.stack([D[i] for i in s.i], 1); com = (C * s.m[None, :, None]).sum(1) / s.mass; w = np.stack([spin_rate(R[:, j], dt) for j in range(len(s.i))], 1); I = R @ s.J[None] @ np.swapaxes(R, -1, -2)
        r = C - com[:, None]; v = diff(C, dt) - diff(com, dt)[:, None]; L = (np.cross(r, v) * s.m[None, :, None]).sum(1) + np.einsum("fsij,fsj->fi", I, w); rr = (r ** 2).sum(-1)[..., None, None] * np.eye(3) - r[..., :, None] * r[..., None, :]; It = (rr * s.m[None, :, None, None]).sum(1) + I.sum(1)
        return dict(dt=dt, D=D, P=P, C=C, com=com, L=L, I=It, w=w, Is=I)


def kneeling(body, st, still=.45):
    """ひざをついているコマ (F,2)。低く、しかも止まっている（深くしゃがんだだけのひざは動く）"""
    o = []
    for sd in "LR": q = st["P"][body.rig.i[f"LowerLeg.{sd}"]] * body.k; v = np.linalg.norm(diff(q, st["dt"]), axis=1); kr = body.sh.knee * body.k; m = (q[:, 2] < kr + .027) | (q[:, 2] < KNEEL * body.sh.top * body.k / 1.58) & (smooth(v, .04 / st["dt"]) < still); o.append(m if len(m) < 3 else tidy(m, st["dt"]))
    return np.stack(o, 1)


def support(body, st, touch):
    """床に着いている点（足の裏の角・ひざ）。傾いた足は、床に近い側だけを数える。戻り値 (点 F×n×2 m, 着いているか F×n)"""
    pts, on = [], []; rig, sh = body.rig, body.sh
    for sd in "LR":
        i = rig.i[f"Foot.{sd}"]; pts_ = np.array([[x, across(sh, sd, x) + y, -sh.ankle] for x in (sh.heel, sh.ball, sh.tip) for y in (sh.half, -sh.half)]); q = st["P"][i][:, None] + np.einsum("fij,nj->fni", st["D"][i], pts_); toe = q[:, 2:4] + mv(st["D"][rig.i[f"Toes.{sd}"]], np.array([sh.tip - sh.ball, 0, 0]))[:, None]; q[:, 4:] = toe; low = q[..., 2].min(1, keepdims=True)
        for j in range(6): pts.append(q[:, j, :2] * body.k); on.append(touch[sd] & (q[:, j, 2] < low[:, 0] + .020))
    kn = kneeling(body, st)
    for j, sd in enumerate("LR"): pts.append(st["P"][rig.i[f"LowerLeg.{sd}"]][:, :2] * body.k); on.append(kn[:, j])
    return np.stack(pts, 1), np.stack(on, 1)


def zmp(st, body, dt):
    a = acc(st["com"], dt); n = np.maximum(a[:, 2] + G9, .15 * G9); dL = smooth(diff(st["L"], dt), .02 / dt) / body.mass; z = st["com"][:, 2]
    return np.stack([st["com"][:, 0] - (z * a[:, 0] + dL[:, 1]) / n, st["com"][:, 1] - (z * a[:, 1] - dL[:, 0]) / n], 1), a


ANG = np.linspace(0, 2 * np.pi, 48, endpoint=False); DIR = np.stack([np.cos(ANG), np.sin(ANG)], 1)
def outside(p, pts, on):
    """点が、支えの範囲（凸の形）から何 m 外にあるか。中なら縁までの余裕を負で返す"""
    h = np.where(on[..., None], pts @ DIR.T, -9).max(1); return np.where(on.any(1), (p @ DIR.T - h).max(1), 0)


def rel_reach(rig):
    return {sd: (np.linalg.norm(rig.H[rig.i[f"LowerLeg.{sd}"]] - rig.H[rig.i[f"UpperLeg.{sd}"]]) + np.linalg.norm(rig.H[rig.i[f"Foot.{sd}"]] - rig.H[rig.i[f"LowerLeg.{sd}"]])) * .998 for sd in "LR"}


def headroom(rig, G, pel, feet, touch, edge=None):
    """着いている足が届くために、腰をあと何（骨格の単位）上げられるか。負なら下げる必要がある。
    edge: 着く・離れる瞬間にひざを残す長さ（コマ）。None なら残さない"""
    _, P = rig.fk_subset(G, pel, (f"UpperLeg.{sd}" for sd in feet))
    ln = rel_reach(rig); r = np.full(len(pel), .5)
    for sd, T in feet.items():   # 着く・離れる瞬間は、ひざを約20度残す（浮いた足は legs が伸び切る手前でゆるめるので、着いた1コマだけ伸び切ると、ひざが跳ねる）
        t = np.flatnonzero(np.diff(touch[sd] * 1)); c = 0. if edge is None or not len(t) else np.exp(-.5 * (np.maximum(np.abs(np.arange(len(pel))[:, None] - t - .5).min(1) - .5, 0) / edge) ** 2); m = ln[sd] * (1 - .014 * c); v = P[rig.i[f"UpperLeg.{sd}"]] - T; h = np.minimum(np.linalg.norm(v[:, :2], axis=1), m * .98); r = np.minimum(r, np.where(touch[sd], np.sqrt(m ** 2 - h ** 2) - v[:, 2], .5))
    return r


def band(n, dt, k):
    """k 階の差分の行列（帯）"""
    from scipy.sparse import diags
    c = {2: (1, -2, 1), 3: (-1, 3, -3, 1)}[k]; return diags([np.full(n - k, float(x)) for x in c], range(k + 1), (n - k, n)).tocsr() / dt ** k


def track(ref, dt, w, ws, rows):
    """なめらかさを保ちつつ ref を追う列。rows: [(疎行列, 目標, 重み)]"""
    from scipy.sparse import diags
    from scipy.sparse.linalg import spsolve
    J = band(len(ref), dt, 3); A = diags(w) + ws * (J.T @ J); b = w * ref
    for M, t, q in rows: W = diags(np.asarray(q, float)) ** 2; A = A + M.T @ W @ M; b = b + M.T @ (W @ np.asarray(t, float))
    return spsolve(A.tocsc(), b)


def ankle_bound(body, st, pts, on, a_z, margin=.90):
    """片足接地フレームで足首トルクが margin * LIMIT['ankle'] を超えない ZMP 方向上限（m）。
    足裏ポリゴンと最低 1.6cm の重なりが残る向きのみ適用し、つま先立ち等で空領域を作らない"""
    n = len(a_z); m = len(DIR); bnd = np.full((n, m), 9.0)
    sole = np.where(on[..., None], pts @ DIR.T, -9.0).max(1)
    nz = np.maximum(a_z + G9, .15 * G9); lim_r = LIMIT["ankle"] * margin / nz
    fL, fR, kn = on[:, :6].any(1), on[:, 6:12].any(1), on[:, 12:].any(1); half = m // 2
    opp = np.roll(sole, half, axis=1)
    for sd, mask in (("L", fL & ~fR & ~kn), ("R", fR & ~fL & ~kn)):
        if not mask.any(): continue
        p = st["P"][body.rig.i[f"Foot.{sd}"]][:, :2] * body.k
        b = p @ DIR.T + lim_r[:, None]
        ok = b >= -opp + .016
        bnd[mask] = np.where(ok[mask], np.minimum(bnd[mask], b[mask]), bnd[mask])
    return bnd


def solve_com(com, pts, on, air, dt, zmax, dL, push=3.2, keep=None, ankle_bnd=None, ws_z=1e-11, ws_x=1e-10):
    """重心の道筋を、床が出せる力・支えの範囲・脚の届く高さ（任意で足首トルク上限）に、同時に合わせて解き直す。keep: 1 のコマは元の位置を強く保つ（ひざをついた姿勢は、腰を動かすと脚の形が崩れる）"""
    from scipy.sparse import eye, diags, vstack
    n = len(com); A = band(n, dt, 2); A = vstack([A[:1], A, A[-1:]]).tocsr(); E = eye(n, format="csr"); out = com.copy(); fly = air.copy(); fly[[0, -1]] = False; free = np.where(air, .02, 1.) * (1 if keep is None else 1 + 400 * keep); base = [(A[fly], np.full(fly.sum(), -G9), np.full(fly.sum(), 30.))]; add = []; lim = np.zeros(n, bool); lo = hi = lim
    for _ in range(12):   # 高さ：押す力 0.1〜push 倍、脚の届く高さより上へ行かない
        z = track(com[:, 2], dt, free, ws_z, base + add); a = A @ z; l2, h2, m2 = lo | (a < -.92 * G9) & ~air, hi | (a > (push - 1) * G9) & ~air, lim | (z > zmax + 5e-4) & ~air
        if (l2 == lo).all() and (h2 == hi).all() and (m2 == lim).all(): break
        lo, hi, lim = l2, h2, m2; hi = hi & ~lo; add = [(A[lo], np.full(lo.sum(), -.88 * G9), np.full(lo.sum(), .3)), (A[hi], np.full(hi.sum(), (push - 1.1) * G9), np.full(hi.sum(), .3)), (E[lim], (zmax - 1e-3)[lim], np.full(lim.sum(), 12.))]
    out[:, 2] = z; nz = np.maximum(A @ z + G9, .15 * G9); h = z / nz; sh = np.stack([dL[:, 1], -dL[:, 0]], 1) / nz[:, None]; Q = (E - diags(h) @ A).tocsr(); g = ~air & on.any(1); bnd = np.where(on[..., None], pts @ DIR.T, -9).max(1)
    if ankle_bnd is not None: bnd = np.minimum(bnd, ankle_bnd)
    x = com[:, :2].copy(); goal = None
    for _ in range(14):   # 押す力の中心が支えから出たコマだけ、縁の内側へ引き戻す（前後・左右を一緒に見る）
        q = np.stack([Q @ x[:, k] for k in (0, 1)], 1) - sh; d = q @ DIR.T - bnd + .008; j = d.argmax(1); bad = g & (d.max(1) > .002)
        if goal is None: goal = np.zeros((n, 2)); use = np.zeros(n, bool)
        if not bad.any(): break
        for _ in range(4): d = q @ DIR.T - bnd + .008; j = d.argmax(1); q = q - np.maximum(d.max(1), 0)[:, None] * DIR[j] * bad[:, None]   # いちばん外れた向きから順に中へ
        goal[bad] = q[bad]; use |= bad; r = np.flatnonzero(use)
        for k in (0, 1): x[:, k] = track(com[:, k], dt, free, ws_x, [(A[fly], np.zeros(fly.sum()), np.full(fly.sum(), 30.)), (Q[r], (goal + sh)[r, k], np.full(len(r), 2.))])
    if not g.all() and goal is not None and not use.any():
        for k in (0, 1): x[:, k] = track(com[:, k], dt, free, ws_x, [(A[fly], np.zeros(fly.sum()), np.full(fly.sum(), 30.))])
    out[:, :2] = x; return out


def conserve_spin(body, G, pel, air, dt, yaw_free=False):
    """空中の区間ごとに、全身の角運動量が一定になるよう体の向きを直す。飛び出し・着地の向きは変えない"""
    G, pel = dict(G), pel.copy()
    for a, b in runs(air):
        if b - a < 4: continue
        a, b = max(a - 1, 0), min(b + 1, len(pel)); sl = slice(a, b); st = body.state({k: v[sl] for k, v in G.items()}, pel[sl], dt); L, I, n = st["L"], st["I"], b - a; Lb = L[1:-1].mean(0); R = np.tile(np.eye(3), (n, 1, 1)); Tspan = (n - 1) * dt
        for _ in range(24):
            RI = R @ I @ np.swapaxes(R, -1, -2); w = np.linalg.solve(RI, (Lb - mv(R, L))[..., None])[..., 0]; R = np.tile(np.eye(3), (n, 1, 1))
            for f in range(1, n): R[f] = exp((w[f] + w[f - 1]) / 2 * dt) @ R[f - 1]
            e = log(R[-1])
            if np.linalg.norm(e) < 1e-5: break
            # 回転後の慣性テンソル平均を使って Lb を更新（大きなスピンでも収束させる）
            Lb = Lb - (R @ I @ np.swapaxes(R, -1, -2)).mean(0) @ e / Tspan
        fade = np.linspace(0, 1, n)[:, None]; R = exp(-e * fade) @ R; H = body.rig.H[body.rig.i["Pelvis"]]; c = st["com"] / body.k; pel[sl] = c + mv(R, H + pel[sl] - c) - H
        for k in G: G[k] = np.concatenate([G[k][:a], R @ G[k][sl], G[k][b:]])
    return G, pel


def loads(body, st, pts, on, q, a, dt):
    """逆動力学：関節の力（体重 1kg あたり Nm）の列 {"ankle.L": (F,), …}、足ごとの押す点 {L/R: (F,2) m}、足ごとの受け持ち、ひざをついているコマ"""
    n = len(q); g = np.array([0, 0, G9])
    A = np.stack([acc(st["C"][:, j], dt) for j in range(len(SEG))], 1); dH = diff(np.einsum("fsij,fsj->fsi", st["Is"], st["w"]), dt); idx = {b[0]: j for j, b in enumerate(SEG)}; tau = {}; foot = {}; cps = {}; box = {}; k = body.k
    for j, sd in enumerate("LR"):   # 足ごとの、押せる範囲のうち全体の中心にいちばん近い点
        P4, o4 = pts[:, j * 6:j * 6 + 6], on[:, j * 6:j * 6 + 6]; lo, hi = np.where(o4[..., None], P4, 9).min(1), np.where(o4[..., None], P4, -9).max(1); foot[sd] = o4.any(1); box[sd] = lo, np.maximum(hi, lo); cps[sd] = np.where(foot[sd][:, None], np.clip(q, lo, np.maximum(hi, lo)), st["P"][body.rig.i[f"Foot.{sd}"]][:, :2] * k)
    two = (foot["L"] & foot["R"])[:, None]; mid = {sd: (lo + hi) / 2 for sd, (lo, hi) in box.items()}; ab = mid["R"] - mid["L"]; u = np.clip(((q - mid["L"]) * ab).sum(1) / np.maximum((ab ** 2).sum(1), 1e-5), 0, 1); left = q - mid["L"] - u[:, None] * ab
    for sd in "LR": cps[sd] = np.where(two, np.clip(mid[sd] + left, *box[sd]), cps[sd])   # 両足で立つ間は、左右の足の真ん中どうしで分け合い、残りの前後だけ一緒にずらす
    ab = cps["R"] - cps["L"]; u = np.clip(((q - cps["L"]) * ab).sum(1) / np.maximum((ab ** 2).sum(1), 1e-5), 0, 1); both = foot["L"] & foot["R"]; kneel = on[:, 12:].any(1); share = {"L": np.where(both, 1 - u, foot["L"] * 1.), "R": np.where(both, u, foot["R"] * 1.)}
    for sd in "LR":
        F = np.maximum((a + g) * body.mass, [-9e9, -9e9, 0]) * share[sd][:, None] * np.where(kneel, .5, 1.)[:, None]; cp = np.c_[cps[sd], np.zeros(n)]
        for jn, bone, parts in (("ankle", "Foot", ["Foot"]), ("knee", "LowerLeg", ["Foot", "LowerLeg"]), ("hip", "UpperLeg", ["Foot", "LowerLeg", "UpperLeg"])):
            p = st["P"][body.rig.i[f"{bone}.{sd}"]] * k; t = -np.cross(cp - p, F)
            for x in parts: j = idx[f"{x}.{sd}"]; t = t + np.cross(st["C"][:, j] - p, body.m[j] * (A[:, j] + g)) + dH[:, j]
            tau[f"{jn}.{sd}"] = np.linalg.norm(smooth(t, .012 / dt), axis=1) / body.mass
    return tau, cps, share, kneel


def inspect(body, G, pel, touch, dt, use=None):
    """動き全体を調べる。戻り値は数値の表。use: 数えるコマ（省くと全部）。加速度などは全部のコマから求める"""
    use = np.ones(len(pel), bool) if use is None else use
    st = body.state(G, pel, dt); pts, on = support(body, st, touch); q, a = zmp(st, body, dt); air = ~on.any(1); near = lambda m: m & np.r_[m[:1], m[:-1]] & np.r_[m[1:], m[-1:]]; core = near(near(air)) & use; n = len(pel); push = (a[:, 2] + G9) / G9; g = np.array([0, 0, G9]); r = dict(frames=int(use.sum()), air_frames=int((air & use).sum()))
    r["air_accel_error"] = round(float(np.sqrt(((a[core] + g) ** 2).sum(1).mean())) if core.any() else 0., 2); L = st["L"]
    r["air_spin_drift_percent"] = round(max([float(np.linalg.norm(L[i:j] - L[i:j].mean(0), axis=1).max() / max(np.linalg.norm(L[i:j].mean(0)), 4.) * 100) for i, j in runs(core) if j - i > 2] or [0.]), 1)
    ground = near(~air) & (push > .35) & use; ground[:2] = ground[-2:] = False; o = outside(q, pts, on) * 100; r["balance_outside_cm_p95"] = round(float(np.percentile(np.maximum(o[ground], 0), 95)) if ground.any() else 0., 1); r["balance_margin_cm_median"] = round(float(-np.median(o[ground])) if ground.any() else 0., 1); r["floor_push_max"] = round(float(push[ground].max()) if ground.any() else 0., 2); r["floor_pull_frames"] = int((push[ground] < -.02).sum())
    tau, _, _, kneel = loads(body, st, pts, on, q, a, dt); k = body.k; ok = near(~kneel); ok[[0, -1]] = False; tau = {jn: max(round(float(held(np.where(ok, tau[f"{jn}.{sd}"], 0), dt)[use].max()), 2) for sd in "LR") for jn in LIMIT}
    r["joint_force_Nm_per_kg"] = tau; r["joint_over_limit"] = [k_ for k_, v in tau.items() if v > LIMIT[k_]]
    s = slide(body.rig, st, touch, use) * k; r["foot_slide_mm_per_frame"] = round(float(np.percentile(s, 95)) * 1000 if len(s) else 0., 2); r["foot_slide_mm_max"] = round(float(s.max()) * 1000 if len(s) else 0., 2); r["foot_under_floor_mm"] = round(max(0., -float(min((st["P"][body.rig.i[f"Foot.{sd}"]][:, None, 2] + np.einsum("fij,nj->fni", st["D"][body.rig.i[f"Foot.{sd}"]], sole_points(body.sh))[..., 2])[use].min() for sd in "LR")) * k * 1000), 1); return r


def slide(rig, st, touch, use=None):
    """着いている足の、床に触れている点のコマごとの動き。転がり・軸足の回転は滑りと数えない"""
    o = []
    for sd in "LR":
        i = rig.i[f"Foot.{sd}"]; D, P = st["D"][i], st["P"][i]; s = contact_point(rig, sd, D); on = touch[sd][1:] & touch[sd][:-1] & (True if use is None else use[1:] & use[:-1]); o.append(np.linalg.norm((P[1:] + mv(D[1:], s) - P[:-1] - mv(D[:-1], s))[:, :2], axis=1)[on])
    return np.concatenate(o)


def contact_point(rig, sd, D):
    """となり合うコマの間で床に触れている点（足首から見た位置）。(F-1, 3)"""
    sh = of(rig); xs = np.linspace(sh.heel, sh.ball, 15); h = sh.ankle; p = np.array([[x, across(sh, sd, x) + y, z] for x, z in [*((x, -h) for x in xs), *roll(h, sh.ball, sh.toe_z)] for y in (sh.half, 0, -sh.half)]); M = D[1:] + D[:-1]; z = np.einsum("fj,nj->fn", M[:, 2], p) / 2; w = np.exp(-(z - z.min(1, keepdims=True)) / .0008); return w @ p / w.sum(1, keepdims=True)


def plant(rig, G, feet, touch, limit=.14):
    """着いている間の足を、滑らずに転がる道筋へ置き直す。ずれは、足が浮いている間に少しずつ戻す。戻り値は最大の直した量"""
    out = {}; worst = 0.
    for sd, T in feet.items():
        i = rig.i[f"Foot.{sd}"]; D = G[f"Foot.{sd}"]; h = of(rig).ankle; F = len(T); s = contact_point(rig, sd, D) if F > 1 else np.zeros((0, 3)); step = -mv(D[1:] - D[:-1], s); sp = sole_points(of(rig)); low = -np.einsum("fj,nj->fn", D[:, 2], sp).min(1); tilt = np.degrees(np.arccos(np.clip(D[:, 2, 2], -1, 1))); flat = 1 - ss(55, 75, tilt); q = T.copy(); d = np.zeros((F, 3)); known = np.zeros(F, bool)
        for a, b in runs(touch[sd]):
            x = np.zeros((b - a, 2)); x[1:] = np.cumsum(step[a:b - 1, :2], 0); off = T[a:b, :2] - x; m = np.median(off, 0); wander = np.linalg.norm(off - m, axis=1).max()
            if wander > limit: continue   # 元の動きが足を滑らせている（踊りの滑りなど）
            d[a:b, :2] = x + m - T[a:b, :2]; d[a:b, 2] = (np.maximum(low[a:b], 0) - T[a:b, 2]) * flat[a:b]; known[a:b] = True
        k = np.flatnonzero(known)
        if len(k):
            for a, b in runs(~known):
                l, r = (d[a - 1] if a else d[b]), (d[b] if b < F else d[a - 1]); d[a:b] = l + (r - l) * ss(a - 1, b, np.arange(a, b))[:, None]
        worst = max(worst, float(np.abs(d).max())); q = q + d; q[:, 2] = np.maximum(q[:, 2], np.where(flat > 0, low, 0) * flat); out[sd] = q
    return out, worst


def anchor(rig, G, feet, touch, sig, tol=.03):
    """支えの足が床を大きく滑る素材（撮影から取り出した回転など）は、足が止まるように体ごと水平へずらす。戻り値 (F,3)"""
    F = len(next(iter(feet.values()))); num, den, bad = np.zeros((F, 2)), np.zeros(F), False
    for sd, T in feet.items():
        D = G[f"Foot.{sd}"]; u = np.diff(T, axis=0)[:, :2] + mv(D[1:] - D[:-1], contact_point(rig, sd, D))[:, :2]; on = touch[sd][1:] & touch[sd][:-1]
        for a, b in runs(on): x = np.cumsum(u[a:b], 0); bad |= np.linalg.norm(x - np.median(x, 0), axis=1).max() > tol
        w = on / (np.linalg.norm(u, axis=1) + 2e-4) ** 2; num[1:] += u * w[:, None]; den[1:] += w
    if not bad: return np.zeros((F, 3))
    return np.c_[smooth(np.cumsum(-num / np.maximum(den, 1e-9)[:, None], 0), sig), np.zeros(F)]   # 足が入れ替わる所で速さが跳ねないよう少しならす。残りは plant が消す


def lows(rig, D, P):
    """床からの高さ（骨格の単位）。{L/R: 靴底}, ひざ (F,2)"""
    r = {}; sh = of(rig)
    for sd in "LR":
        i = rig.i[f"Foot.{sd}"]; a = (P[i][:, None] + np.einsum("fij,nj->fni", D[i], sole_points(sh)))[..., 2].min(1); t = rig.i[f"Toes.{sd}"]; r[sd] = np.minimum(a, P[t][:, 2] + mv(D[t], np.array([sh.tip - sh.ball, 0, -sh.toe_z]))[:, 2] + .004)
    return r, np.stack([P[rig.i[f"LowerLeg.{sd}"]][:, 2] - sh.knee for sd in "LR"], 1)


def flights(c, z, dt, touch=None):
    """床から離れていて、上がり下がりが落下の法則におおむね合う区間だけを「空中」とみなす。c: 床からの高さ m、z: 重心 m"""
    air = np.zeros(len(c), bool)
    for i, j in runs((c > .025) & (True if touch is None else ~touch)):
        if i == 0 or j == len(c): continue
        T = (j - i) * dt; rise = z[i:j].max() - (z[i] + z[j - 1]) / 2
        if T >= .07 and rise > .28 * G9 * T * T / 8 and c[i:j].max() > .035: air[i:j] = True
    return air


def tidy(m, dt):
    """短すぎる接地・離れを消す"""
    m = m.copy()
    for want in (False, True):
        for i, j in runs(m == want):
            if (j - i) * dt < .055 and i and j < len(m): m[i:j] = not want
    return m


def trim(rig, sd, G, feet, on, other, dt, k, fast=.9, most=.13):
    """もう動き出している足を、反対の足が支えている間だけ、接地の印の終わりから外す。留めたままだと、離れた瞬間に足が跳ぶ"""
    D = G[f"Foot.{sd}"]; T = feet[sd]; on = on.copy()
    if len(T) < 3: return on
    v = np.r_[0, np.linalg.norm(((T[1:] - T[:-1]) + mv(D[1:] - D[:-1], contact_point(rig, sd, D)))[:, :2], axis=1) * k / dt]; lim = int(most / dt)
    for a, b in runs(on):
        n = 0
        while b < len(on) and n < lim and b - a - n > .06 / dt and v[b - 1 - n] > fast and other[b - 1 - n]: n += 1
        on[b - n:b] = False
    return on


def ground(rig, G, pel, feet, touch, dt, k, limit=.14):
    """空中でない間、体のどこか（靴底・ひざ）が必ず床に触れるように高さを合わせ、着いた足を滑らない道筋へ置き直す"""
    legs(rig, G, pel, feet); D, P = rig.fk(G, pel); lo, kn = lows(rig, D, P); c = np.minimum(np.minimum(lo["L"], lo["R"]), kn.min(1)); z = P[rig.i["Pelvis"]][:, 2]; tt = touch["L"] | touch["R"]; air = flights(c * k, z * k, dt, tt); d = c.copy(); g = np.flatnonzero(~air)
    d = smooth(np.interp(np.arange(len(c)), g, c[g]), .035 / dt) if len(g) else 0 * c; pel = pel - np.c_[0 * d, 0 * d, d]; feet = {s: feet[s] - np.c_[0 * d, 0 * d, d] for s in feet}; t2 = {}
    for s in feet: v = np.linalg.norm(diff(feet[s], dt)[:, :2], axis=1) * k; t2[s] = tidy((touch[s] | (lo[s] - d < .010) & (v < .5)) & ~air, dt)
    none = ~(t2["L"] | t2["R"] | (kn.min(1) - d < .02) | air)
    for i, j in runs(none):   # どの足も印が無い所は、低い方の足が支えている
        q = smooth(lo["L"][i:j] - lo["R"][i:j], .03 / dt); t2["L"][i:j] |= q < .006; t2["R"][i:j] |= q > -.006
    t2 = {s: tidy(t2[s], dt) & ~air for s in t2}; go = anchor(rig, G, feet, t2, .05 / dt); pel = pel + go; feet = {s: feet[s] + go for s in feet}; t2["L"] = trim(rig, "L", G, feet, t2["L"], t2["R"], dt, k); t2["R"] = trim(rig, "R", G, feet, t2["R"], t2["L"], dt, k); feet, _ = plant(rig, G, feet, t2, limit); legs(rig, G, pel, feet, on=t2, dt=dt); return pel, feet, t2


FAST, NEAR, BRIEF = .9, .035, .055   # 床を押している足とみなす速さの上限 m/秒、高さの上限 m、これより短い浮きは数えない（秒）
def contacts(body, st, touch, dt):
    """空中とみなす区間を決め、支えの無いコマを印に足す"""
    rig = body.rig; lo, kn = lows(rig, st["D"], st["P"]); knee = kneeling(body, st).any(1); r = {s: v.copy() for s, v in touch.items()}; free = ~(r["L"] | r["R"] | knee); c = np.minimum(np.minimum(lo["L"], lo["R"]), kn.min(1)) * body.k; air = free & (flights(np.where(free, np.maximum(c, .026), 0), st["com"][:, 2], dt)); lost = 0
    for i, j in runs(free & ~air):
        q = lo["L"][i:j] - lo["R"][i:j]; r["L"][i:j], r["R"][i:j] = q < .006, q > -.006; lost += j - i
    # 両足とも速く動いている間は、低くても床を押していない（留めると足が滑る）。その区間では、低くて遅い足だけを支えにする
    v = {s: np.min([np.linalg.norm(diff(st["P"][rig.i[f"{a}.{s}"]], dt)[:, :2], axis=1) for a in ("Foot", "Toes")], 0) * body.k for s in "LR"}; on = {s: (lo[s] * body.k < NEAR) & (v[s] < FAST) for s in "LR"}; quick = np.minimum(v["L"], v["R"]) > FAST
    for i, j in runs(free & ~air):
        if i == 0 or j == len(air) or not any((q - p) * dt >= BRIEF for p, q in runs(quick[i:j])): continue
        off = ~(on["L"] | on["R"])[i:j]
        for p, q in runs(off):
            if (q - p) * dt >= BRIEF and quick[i + p:i + q].any(): air[i + p:i + q] = True; r["L"][i + p:i + q] = r["R"][i + p:i + q] = False; lost -= q - p
        for s in "LR": r[s][i:j] = np.where(off, r[s][i:j], on[s][i:j])
    return r, air, lost


def leap(rig, G, pel, touch, fps, k):
    """関節の跳びの大きさ cm の合計（補正が新しい跳びを作っていないかを見る）"""
    from .check import jumps
    names = (f"{n}.{sd}" for n in ("Forearm","Hand","LowerLeg","Foot") for sd in "LR")
    _, P = rig.fk_subset(G,pel,names)
    return sum(v["max_cm"] * min(v["count"], 4) for v in jumps(rig, P, touch, fps, k).values())


def score(r, moved=0.):
    """検査の悪さを1つの数にする（小さいほど良い）"""
    t = r["joint_force_Nm_per_kg"]; return 2 * np.log1p(max(0, r["balance_outside_cm_p95"]) / 3) + r["air_accel_error"] / 2.5 + r["air_spin_drift_percent"] / 15 + max(0, r["floor_push_max"] - 3) + r["floor_pull_frames"] * .3 + r["foot_slide_mm_per_frame"] / 2 + sum(max(0, t[k] - v) / v * 2 + .4 * min(1, max(0, t[k] - v) / (.05 * v)) for k, v in LIMIT.items()) + .4 * min(1, max(0, r["balance_outside_cm_p95"] - 3) / .5) + max(0, moved - .10) * 12   # 合格の線を越えると、段で悪くする


def ease(feet, touch, dt, sec):
    """浮いている足の道筋の、急な出だしと止まりをならす。着いている足は動かさない"""
    from scipy.sparse import diags
    from scipy.sparse.linalg import spsolve
    o = {}
    for sd, T in feet.items():
        n = len(T); A = band(n, dt, 2); w = np.where(touch[sd], 1e6, 1.); lam = sec ** 4; x = spsolve((diags(w) + lam * A.T @ A).tocsc(), w[:, None] * T); d = x - T; d[:, 2] = np.maximum(d[:, 2], -.01); o[sd] = T + np.where(touch[sd][:, None], 0, d)
    return o


def correct(rig, G, pel, feet, touch, fps, scale, rounds=9, trust=False, limit=.14, soft=0.):
    """動きを物理に合わせる。1回ごとに直す量を変えて試し、良くなった物だけを残す。soft: 着く・離れる瞬間にひざを残す長さ（秒）。戻り値 (G, pel, feet, touch, 報告)"""
    b, dt = Body(rig, scale), 1 / fps; edge = (soft or None) and soft / dt; before = inspect(b, G, pel, touch, dt)
    if len(pel) < 12: return G, pel, feet, touch, dict(before=before, after=before, applied=False, reason="短すぎるので直していません")
    if trust: air, lost = ~(touch["L"] | touch["R"]), 0   # 接地が分かっている動き
    else: touch, air, lost = contacts(b, b.state(G, pel, dt), touch, dt); G = dict(G); feet, _ = plant(rig, G, feet, touch, limit); legs(rig, G, pel, feet, on=touch, dt=dt)
    cur = (G, pel, feet); rep = inspect(b, G, pel, touch, dt); first = rep; jump0 = leap(rig, G, pel, touch, fps, scale); best = score(rep); pel0 = pel; used, tried, top, miss, alt = [], [], cur, 0, None
    for r in range(rounds):
        G, pel, feet = cur; st = b.state(G, pel, dt); pts, on = support(b, st, touch); room = headroom(rig, G, pel, feet, touch, edge) * scale; abnd = ankle_bound(b, st, pts, on, acc(st["com"], dt)[:, 2]); c = solve_com(st["com"], pts, on, air, dt, st["com"][:, 2] + np.maximum(room, -.12), smooth(diff(st["L"], dt), .02 / dt) / b.mass, keep=smooth(1. * on[:, 12:].any(1), .10 / dt), ankle_bnd=abnd); step = (c - st["com"]) / scale; good = None
        leg_on = None if trust else touch   # trust 時は tools.legs の平滑境界段差を避ける
        for al in (1., .6, .3):
            p2 = pel + step * al; f2 = {sd: feet[sd] + (step * al) * smooth((air & ~touch[sd]) * 1., .012 / dt)[:, None] * ~touch[sd][:, None] for sd in feet}; room2 = headroom(rig, G, p2, f2, touch, edge); p2 = p2 + np.c_[np.zeros((len(pel), 2)), np.minimum(smooth(np.minimum(room2, 0), .03 / dt), 0)]; G2 = {k: v for k, v in G.items()}; legs(rig, G2, p2, f2, on=leg_on, dt=dt)
            if air.any():
                G2, p2 = conserve_spin(b, G2, p2, air, dt)
                _, P = rig.fk_subset(G2, p2, (f"Foot.{sd}" for sd in f2))
                f2 = {sd: np.where(touch[sd][:, None], f2[sd], P[rig.i[f"Foot.{sd}"]]) for sd in f2}
                legs(rig, G2, p2, f2, on=leg_on, dt=dt)
            if not np.isfinite(p2).all() or np.abs(p2 - pel0).max() * scale > .50: continue   # 元の動きから離れすぎる直しは採らない
            q = inspect(b, G2, p2, touch, dt); raw = score(q, float(np.linalg.norm(p2 - pel0, axis=1).max())); alt = (raw, (G2, p2, f2), q, tried + [al]) if alt is None or raw < alt[0] else alt; sc = raw + max(0, leap(rig, G2, p2, touch, fps, scale) - jump0) * .2
            if good is None or sc < good[0]: good = (sc, al, (G2, p2, f2), q)
        if good is None: break
        cur = good[2]; tried.append(good[1])
        if good[0] > best * .98 - .005:   # 良くならなくても2回までは続ける。残すのは、いちばん良かった物
            miss += 1
            if miss > 2: break
            continue
        best, rep, top, used, miss = good[0], good[3], good[2], list(tried), 0
    def calm(G, pel, feet, q):
        """足が離れる・着く瞬間の跳びを、浮いている足の道筋をならして減らす → (点, 姿勢, 検査)"""
        j1 = leap(rig, G, pel, touch, fps, scale)
        if j1 > 0:
            f0, G0 = feet, G
            for sec in (.02, .035, .055):
                f2 = ease(f0, touch, dt, sec); G2 = dict(G0); legs(rig, G2, pel, f2, on=touch, dt=dt); q2 = inspect(b, G2, pel, touch, dt); j2 = leap(rig, G2, pel, touch, fps, scale)
                if j2 < j1 and score(q2) + .2 * j2 < score(q) + .2 * j1: G, feet, q, j1 = G2, f2, q2, j2
        return score(q, float(np.linalg.norm(pel - pel0, axis=1).max())) + max(0, j1 - jump0) * .2, (G, pel, feet), q
    v, (G, pel, feet), rep = calm(*top, rep)
    if alt and alt[0] < best - .3:   # 跳びのために落とした候補も、ならした後の点で比べる
        w = calm(*alt[1], alt[2])
        if w[0] < v - .05: (G, pel, feet), rep, used = w[1], w[2], alt[3]
    ok = bool(used); info = dict(before=first, after=rep, applied=ok, rounds=used, moved_cm=round(float(np.linalg.norm(pel - pel0, axis=1).max()) * scale * 100, 1), unclear_contact_frames=int(lost))
    if not ok: info["reason"] = "直しても検査の値が良くならないので、元のまま"
    return G, pel, feet, touch, info


def clear_arms(rig, G, pel, dt, allow=.012):
    """前腕・手が胴や頭へ入る所を、入った分だけ外へ出し、腕を解き直す。戻り値は動かした最大（骨格の単位）"""
    big = 0.; sh = of(rig); wr = sh.limb["Hand"] * 1.1; cap = sh.caps(*rig.fk(G, pel), rig)
    for sd in "LR":
        U, Fo, Ha = (rig.i[f"{n}.{sd}"] for n in ("UpperArm", "Forearm", "Hand")); moved = np.zeros((len(pel), 3)); D, P = rig.fk(G, pel); W0 = P[Ha].copy(); K0 = P[Fo].copy(); a0, b0 = rig.H[Fo] - rig.H[U], rig.H[Ha] - rig.H[Fo]; l1, l2 = np.linalg.norm(a0), np.linalg.norm(b0); tipv = mv(D[Ha], (rig.T[Ha] - rig.H[Ha]) * 1.3); start = np.zeros(len(pel))
        for it in range(4):
            push = np.zeros((len(pel), 3)); deep = np.zeros(len(pel)); W = W0 + moved
            for n, p, q, r in cap:
                for off, rr in ((0., wr), (.5, wr * .55), (1., wr * .55), (-.4, wr)):
                    x = W + tipv * off if off >= 0 else W + (K0 - W0) * -off; ab = q - p; u = np.clip(((x - p) * ab).sum(1) / np.maximum((ab ** 2).sum(1), 1e-9), 0, 1); v = x - p - ab * u[:, None]; l = np.linalg.norm(v, axis=1); d = r + rr - allow - l; m = d > deep; push[m] = (v / np.maximum(l, 1e-6)[:, None] * d[:, None])[m]; deep = np.maximum(deep, d)
            if deep.max() < .002: break
            from scipy.ndimage import maximum_filter1d
            env = np.maximum(maximum_filter1d(deep, 2 * int(.06 / dt) + 1), 1e-9); w = smooth(env, .05 / dt); dirn = unit(smooth(push, .05 / dt) + 1e-9); moved += dirn * w[:, None]   # 入る前後もなめらかに動かす
        if np.abs(moved).max() < 1e-4: continue
        A = P[U]; v = W0 + moved - A; L = np.linalg.norm(v, axis=1); c = np.clip(L, abs(l1 - l2) + .01, (l1 + l2) * .999); e = v / L[:, None]; pole = K0 - A; pole = unit(pole - (pole * e).sum(1)[:, None] * e); x = (l1 ** 2 - l2 ** 2 + c ** 2) / (2 * c); y = np.sqrt(np.maximum(l1 ** 2 - x ** 2, 0)); K = A + e * x[:, None] + pole * y[:, None]; E = A + e * c[:, None]; R1 = between(K0 - A, K - A); R2 = between(W0 - K0, E - K); G[f"UpperArm.{sd}"] = R1 @ D[U]; G[f"Forearm.{sd}"] = R2 @ D[Fo]; h = D[Ha]; G[f"Hand.{sd}"] = h; big = max(big, float(np.linalg.norm(moved, axis=1).max()))
    return big
