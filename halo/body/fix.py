# Copyright (c) 2026 Lida
"""姿勢別の補正の形。重みで曲げた形を出発点に、断面を保つ支え（反対側の面と結ぶ線）つきの弾性の釣り合いを解き、
折れ目の面で当たりを受ける。その差を休止の形へ戻してキーにする。左だけ解き、右は鏡で作る。"""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, diags
from scipy.sparse.linalg import splu
from ..core.geom import *
from .rig import FINGERS, rot, skin, soft, swing_twist


PREFIX = "Pose."   # 保存したときのキーの名前の頭。表情のキーと見分ける


def poses():
    """{名前: dict(bone 動かす骨, axis 軸(左), deg 角度, r 解く範囲, side 閉じる側)}"""
    P = {}
    def add(n, bone, ax, degs, **k):
        for d in degs: P[f"{n}{d}"] = dict(group=n, bone=bone, axis=np.array(ax, float), deg=d, **k)
    add("elbow", "Forearm", (0, 0, -1), (45, 90, 120, 145), r=4.2, inner=(1, 0, 0)); add("knee", "LowerLeg", (0, 1, 0), (45, 90, 120, 140), r=5.4, inner=(-1, 0, 0))
    add("arm_down", "UpperArm", (-1, 0, 0), (40, 78), r=3.6, inner=(0, 0, -1)); add("arm_up", "UpperArm", (1, 0, 0), (45, 100), r=3.4, inner=(0, 0, 1)); add("arm_fwd", "UpperArm", (0, 0, -1), (45, 95), r=3.4, inner=(1, 0, 0)); add("arm_back", "UpperArm", (0, 0, 1), (40,), r=3.2, inner=(-1, 0, 0))
    add("hip_fwd", "UpperLeg", (0, -1, 0), (45, 90, 130), r=3.4, inner=(1, 0, 0)); add("hip_back", "UpperLeg", (0, 1, 0), (25,), r=3.0, inner=(-1, 0, 0)); add("hip_out", "UpperLeg", (1, 0, 0), (45,), r=3.0, inner=(0, 1, 0))
    add("wrist_in", "Hand", (-1, 0, 0), (65,), r=3., inner=(0, 0, -1)); add("wrist_out", "Hand", (1, 0, 0), (65,), r=3., inner=(0, 0, 1)); add("ankle_up", "Foot", (0, -1, 0), (20,), r=3., inner=(1, 0, 0)); add("ankle_down", "Foot", (0, 1, 0), (55,), r=3., inner=(-1, 0, 0))
    for f in FINGERS:
        for q, dg in ((1, (45, 90) if f != "Thumb" else (45,)), (2, (50, 100) if f != "Thumb" else (60,)), (3, (70, 90) if f != "Thumb" else (70,))): add(f"{f}{q}_", f"{f}{q}", (-1, 0, 0), dg, r=4.4 if q == 1 else 3.2, inner=(0, 0, -1), finger=f)
    return P


def deep():
    """深く動かす股の補正と、間の角度の補正。poses の補正に足して使う。作り直した体（body/hip_bend.py。rig.deep が印）だけが持つ。
    start 度から効き始めて deg 度で全部。end があれば、そこで 0 に戻る（両隣の補正だけでは形が合わない、途中の角度の直し）。both: 両脚を一緒に動かしたときの分（.LR）も持つ
    mix: 前と横の間の、斜めの向きの形（しゃがんでひざを開く・あぐら・回し蹴り）。横の割合（0 が真ん前・1 が真横。向きの正弦の2乗）が真ん中の値のとき全部、両端の値で 0。真ん前と真横の形は変えない"""
    q = lambda group, ax, start, deg, **k: dict(group=group, bone="UpperLeg", axis=np.array(ax, float), start=start, deg=deg, **k); fwd, out = (0, -1, 0), (1, 0, 0)
    return {"hip_wide88": q("hip_wide", out, 45, 88, base="hip_out45"), "hip_rear50": q("hip_rear", (0, 1, 0), 25, 50, base="hip_back25"), "hip_mid67": q("hip_mid67", fwd, 45, 67, end=90, both=True), "hip_mid110": q("hip_mid110", fwd, 90, 110, end=130, both=True), "hip_fan66": q("hip_fan66", out, 45, 66, end=88),
            **{f"{g}{d}": q(g, fwd, 45, d, both=True, mix=m) for g, m in (("hip_squat", (0., .15, .5)), ("hip_diag", (.15, .5, 1.))) for d in ((90, 130) if g == "hip_squat" else (90, 115))}}


def more(rig):
    """人物ごとに足す補正。作り直した股（rig.deep）と、作り直した足（rig.foot。body/foot_bend.py）"""
    q = deep() if getattr(rig, "deep", False) else {}
    if getattr(rig, "foot", False):
        from .foot_bend import extra
        q = q | extra()
    return q


# 球の関節の割合の決め方。angle: 付け根側から測った角（度）でどこからどこまで配るか、reach: 関節の半径の何倍までか、mid: 股の中央からの幅（身長比）
# soft: 股の高さで回す割合が折れないように丸める幅（身長比。0 は折れたまま）。面の流れ 2 は付け根に輪が多く、折れがあると1本の輪だけが伸びる
BALL = {"hip": dict(angle=(2, 176), reach=(1.8, 3.2), mid=.070, soft=0, keep=.25, strut=.15), "hip_flow": dict(mid=.105, soft=.05), "finger": dict(angle=(5, 165), reach=(1.7, 2.6), keep=.40, strut=.2, web=8)}


THUMB_UP = unit([.70, -.30, .65])   # 親指の爪の向き（ほかの指の爪から外へ約60度）


def finger_axis(rig, f, k=1, q=2):
    """指を手のひら側へ曲げる軸（左 k=1、右 k=-1）。親指の先の2関節は手のひらを横切る向き、付け根 q=1 は手のひらの前へ倒す向き"""
    D = unit(rig.T[rig.i[f"{f}3.L"]] - rig.H[rig.i[f"{f}2.L"]]); up = np.array([0, 0, 1.]) if f != "Thumb" or q == 1 else THUMB_UP; a = unit(np.cross(D, -up)); return a if k == 1 else a * [-1, 1, -1]


def pose_G(rig, p, deg=None, side="L"):
    """1つの関節だけ曲げた姿勢 {骨: (1,3,3)}。先の骨は一緒に動く"""
    k = 1 if side == "L" else -1; ax = finger_axis(rig, p["finger"], k, int(p["bone"][-1])) if p.get("finger") else p["axis"] * ([1, 1, 1] if k == 1 else [-1, 1, -1]); return {f"{p['bone']}.{side}": rot(ax, p["deg"] if deg is None else deg)[None]}


def struts(V, F):
    """各点から内側へ進んで当たる反対側の面の、いちばん近い点"""
    T = tris(F)[0]; N = normals(V, T); d, t = Tree(V, T).ray(V - N * 2e-4, -N); ok = np.isfinite(d) & (t >= 0); q = V - N * (2e-4 + np.where(ok, d, 0))[:, None]; c = T[np.maximum(t, 0)]; j = c[np.arange(len(V)), np.linalg.norm(V[c] - q[:, None], axis=2).argmin(1)]; i = np.flatnonzero(ok & (d < .25)); return np.stack([i, j[i]], 1)


class _Elastic:
    """1姿勢の反復中、辺の接続と固定点は不変。接触による対角成分が変わった時だけ分解し直す。"""
    def __init__(s, E, ids, a, b, w, d0, off):
        s.i, s.j = E.T
        s.ids, s.w, s.d0, s.off = ids, w[:, None], d0, off
        # 端点ごとの加算を元の順（始点を全て足してから終点）に保つ。
        ends = np.concatenate([a, b])
        take = np.flatnonzero(ends >= 0)
        order = take[np.argsort(ends[take], kind="stable")]
        ptr = np.r_[0, np.cumsum(np.bincount(ends[take], minlength=len(ids)))]
        col = order % len(E)
        size = (len(ids), len(E))
        s.both = csr_matrix((np.ones(len(col)), col, ptr), shape=size)
        s.diff = csr_matrix((np.where(order < len(E), 1., -1.), col, ptr), shape=size)
        left, right = (a >= 0) & (b < 0), (b >= 0) & (a < 0)
        s.border = np.r_[a[left], b[right]], np.r_[w[left], w[right]][:, None], np.r_[s.j[left], s.i[right]]
        s.last = None

    def forces(s, C, R):
        i, j = s.i, s.j
        o = np.einsum("e,ei,ej->eij", s.w[:, 0], C[i] - C[j], s.d0)
        S = (s.both @ o.reshape(len(i), 9)).reshape(-1, 3, 3)
        U, _, Vt = np.linalg.svd(S)
        U[:, :, 2] *= np.sign(np.linalg.det(U @ Vt))[:, None]
        R[s.ids] = U @ Vt
        B = s.diff @ (s.w * np.einsum("eij,ej->ei", (R[i] + R[j]) / 2, s.d0))
        a, w, b = s.border
        np.add.at(B, a, w * C[b])
        return B

    def solve(s, diagonal, rhs):
        if s.last is None or not np.array_equal(s.last, diagonal):
            s.lu = splu((s.off + diags(diagonal)).tocsc())
            s.last = diagonal
        return s.lu.solve(rhs)


def _recross(C, F, pairs, moved):
    """動いた四角面と交差しうる面を箱で絞る。ほかの面どうしの判定は維持する。"""
    from .check import cross
    from scipy.spatial import cKDTree
    changed = moved[F].any(1)
    if not changed.any(): return pairs
    fixed = pairs[~changed[pairs].any(1)]
    P = C[F]
    lo, hi = P.min(1), P.max(1)
    center = (lo + hi) * .5
    radius = (hi - lo).max(1) * .5
    # 最大辺の半分を半径とする立方体。境界の丸めを外側に逃がす。
    ids = np.flatnonzero(changed)
    tree = cKDTree(center)
    near = tree.query_ball_point(center[ids], radius[ids] + radius.max() + 1e-10, p=np.inf)
    use = changed.copy()
    for i, js in zip(ids, near):
        j = np.asarray(js, int)
        overlap = ((hi[j] >= lo[i] - 1e-10) & (lo[j] <= hi[i] + 1e-10)).all(1)
        use[j[overlap]] = True
    new = cross(C, F, only=use)
    return np.concatenate([fixed, new[changed[new].any(1)]])


class Solver:
    knuckle = .15   # 指の関節の外側の角を残す強さ

    def __init__(s, sh, rig, W): s.s, s.rig, s.W, s.N = sh, rig, W, sh.N; F = s.N.F; s.E = np.unique(np.sort(np.concatenate([s.N.E, F[:, [0, 2]], F[:, [1, 3]]]), 1), axis=0); s.X = struts(sh.V, F); s.T = tris(F)[0]; e = np.concatenate([s.N.E, s.N.E[:, ::-1]]); A = coo_matrix((np.ones(len(e)), e.T), (len(sh.V),) * 2).tocsr(); s.M = diags(1 / np.asarray(A.sum(1)).ravel()) @ A

    def radius(s, bone): H = s.s.H; b = bone[:-1] if bone[-1] in "123" else bone; return H * dict(Forearm=.0212, LowerLeg=.033, UpperArm=.031, UpperLeg=.050, Hand=.0155, Foot=.021).get(b, (s.s.F[FINGERS.index(b)]["r"] if b in FINGERS[:4] else .0050) * s.s.d.hand) * (1 if b in FINGERS or b == "Foot" else s.s.d.arm_r if b in ("Forearm", "UpperArm", "Hand") else s.s.d.leg_r)

    def edge(s, E): return np.ones(len(E))   # 辺ごとの硬さ。自分の網目は間隔がそろっているので一定

    def share(s, p, J, ax, tail, inn, r):
        """球の関節（股・指の付け根）で、点ごとの回す割合 0〜1。関節のまわりの角で決めるので、どの向きの縁でも伸びが均等に散る"""
        sh, V, H = s.s, s.s.V, s.s.H; q = V - J; q = q - np.outer(q @ ax, ax); x, z = q @ inn, q @ tail; d = np.hypot(x, z); al = np.degrees(np.arctan2(np.abs(x), -z)); lo, hi = BALL["finger" if p.get("finger") else "hip"]["angle"]; t = np.clip((al - lo) / (hi - lo), 0, 1); u = .55 * t + .45 * ss(0, 1, t); a, b = BALL["finger" if p.get("finger") else "hip"]["reach"]; far = ss(a * r, b * r, d); u = u * (1 - far) + (al > 90) * far
        if not p.get("finger"):
            B = BALL["hip" if s.N.kind == 1 else "hip_flow"]; low = sh.zk - V[:, 2]; low = B["soft"] * H * np.logaddexp(0, low / (B["soft"] * H)) if B["soft"] else np.maximum(0, low); return u * ss(0, B["mid"] * H, V[:, 1] + low * .6) * (V[:, 1] > 1e-6)   # 股の中央は動かさず、内ももへ向けて増やす
        f = FINGERS.index(p["finger"]); own = soft(s.N, lambda k: (k[0] == "F" and k[1] == f) or (k[0] == "H" and k[1] in (3, 4) and k[3] // 3 == f))
        for _ in range(BALL["finger"]["web"]): own = .5 * own + .5 * (s.M @ own)   # 水かきのずれを、両どなりの指の横まで広げて受ける
        return u * ss(.04, .96, own)

    def unfold(s, C, act, times=12):
        """自分と交差した面の点を、まわりの平均へ寄せてほどく（C を直接書き換える）。同じ側の面どうしの細かい折り重なりは、touch では受けられない"""
        from .check import cross
        F = s.N.F; mid = np.abs(s.s.V[:, 1]) < 1e-7
        for k in range(times):
            c = cross(C, F) if k == 0 else _recross(C, F, c, moved)
            hot = np.zeros(len(C), bool)
            if not len(c): return
            hot[F[np.unique(c[:, :2])]] = True; w = hot.astype(float)
            for _ in range(2): w = np.maximum(w, .7 * (s.M @ w))
            hot = np.flatnonzero((w > .1) & act)
            moved = mid & (C[:, 1] != 0)
            moved[hot] = True
            if not moved.any(): return
            M = s.M[hot]
            for _ in range(3): C[hot] += (.6 * w[hot])[:, None] * (M @ C - C[hot])
            C[mid, 1] = 0

    def ball(s, p, two=False, it=24):
        """球の関節の補正。割合で回した形を下敷きに、辺の伸びをならし、面どうしの当たりだけを受ける"""
        rig, W, V = s.rig, s.W, s.s.V; B_ = BALL["finger" if p.get("finger") else "hip"]; keep = B_["keep"]; G = pose_G(rig, p) | (pose_G(rig, p, side="R") if two else {}); D, P = rig.fk(G, np.zeros((1, 3))); M, Q = skin(V, W, rig, D, P); i0 = rig.i[f"{p['bone']}.L"]; J, r = rig.H[i0], s.radius(p["bone"]); ax = finger_axis(rig, p["finger"], 1, int(p["bone"][-1])) if p.get("finger") else p["axis"]; tail = unit(rig.T[i0] - J); tail = unit(tail - ax * (tail @ ax)); inn = unit(np.cross(ax, tail)); u = s.share(p, J, ax, tail, inn, r); n = len(V)
        def turn(u, k): a = ax if k == 1 else ax * [-1, 1, -1]; c = J * [1, k, 1]; R = rot(a, p["deg"] * u); return c + np.einsum("vij,vj->vi", R, V - c), R
        T, R = turn(u, 1)
        if two: u2 = u[s.N.mirror]; T2, R2 = turn(u2, -1); T = np.where((u2 > u)[:, None], T2, T); R = np.where((u2 > u)[:, None, None], R2, R)
        far = np.linalg.norm(V - J, axis=1); far = np.minimum(far, np.linalg.norm(V * [1, -1, 1] - J, axis=1)) if two else far; lim = p["r"] * r; free = far < lim
        if p.get("finger"): free &= u + W[:, [rig.i[f"{p['finger']}{q}.L"] for q in (1, 2, 3)] + [rig.i["Hand.L"]]].sum(1) > .3
        ids = np.flatnonzero(free); act = free; m = len(ids); pos = np.full(n, -1); pos[ids] = np.arange(m); E = s.E[act[s.E].any(1)]; w = 1 / np.maximum(np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1), 1e-5); w = np.clip(w / np.median(w), .3, 4.); X = s.X[act[s.X].any(1)]; X = X[np.linalg.norm(V[X[:, 0]] - V[X[:, 1]], axis=1) < 3 * r]; E = np.concatenate([E, X]); w = np.concatenate([w, np.full(len(X), B_['strut'])]); d0 = V[E[:, 0]] - V[E[:, 1]]; a, b = pos[E[:, 0]], pos[E[:, 1]]; ia, ib = a >= 0, b >= 0; bo = ia & ib; diag = np.bincount(a[ia], w[ia], m) + np.bincount(b[ib], w[ib], m); off = coo_matrix((np.concatenate([-w[bo], -w[bo]]), (np.concatenate([a[bo], b[bo]]), np.concatenate([b[bo], a[bo]]))), (m, m)).tocsc(); dist = far[ids] / lim; k_ = keep + 3 * ss(.55, 1., dist) ** 2
        if not p.get("finger"): k_ = k_ + 2 * (np.abs(V[ids, 1]) < 1e-7)
        C = T.copy(); eps = .00025 * s.s.H; own = np.maximum(u, u[s.N.mirror] if two else 0) > .5
        elastic = _Elastic(E, ids, a, b, w, d0, off)
        for k in range(it):
            B = elastic.forces(C, R)
            lam = np.zeros(m); pr = C[ids]
            if not p.get("finger") and k > 2: hit, tg = s.touch(C, ids, own[ids], act, r, eps, own); lam[hit] = 12 * np.median(diag) / 6; pr = tg
            C[ids] = elastic.solve(diag + lam + k_ * diag, B + lam[:, None] * pr + (k_ * diag)[:, None] * T[ids])
        if s.N.kind > 1 and not p.get("finger"): s.unfold(C, act)
        d = np.einsum("vij,vj->vi", np.linalg.inv(M[ids][:, :, :3]), C[ids] - M[ids][:, :, 3]) - V[ids]; d *= (1 - ss(.85, 1., dist))[:, None]; o = np.zeros_like(V); o[ids] = d; return o

    def __call__(s, p, it=28, two=False):
        """two: 左右を同時に曲げる（股だけ）"""
        if p["group"][:3] == "hip" or (p.get("finger") not in (None, "Thumb") and p["bone"][-1] == "1"): return s.ball(p, two)
        sh, rig, W, V = s.s, s.rig, s.W, s.s.V; G = pose_G(rig, p) | (pose_G(rig, p, side="R") if two else {}); D, P = rig.fk(G, np.zeros((1, 3))); M, Q = skin(V, W, rig, D, P); b = f"{p['bone']}.L"; i0 = rig.i[b]; J, r = rig.H[i0], s.radius(p["bone"]); far = np.linalg.norm(V * [1, -1, 1] - J, axis=1) if two else np.inf; far = np.minimum(np.linalg.norm(V - J, axis=1), far); near = far < p["r"] * r; kids = [i0] + ([rig.i[f"{p['bone']}.R"]] if two else []); [kids.append(k) for k in range(len(rig.names)) if rig.p[k] in kids]
        th = np.radians(p["deg"]); ax = finger_axis(rig, p["finger"], 1, int(p["bone"][-1])) if p.get("finger") else p["axis"]; tail = unit(rig.T[i0] - J); inn = unit(np.cross(ax, tail)) if abs(ax @ tail) < .9 else p["inner"]   # 曲がって閉じる側
        lab = np.ones(len(V), bool)
        if p.get("finger"): f = FINGERS.index(p["finger"]); lab = W[:, [rig.i[f"{p['finger']}{q}.L"] for q in (1, 2, 3)]].sum(1) > .02; oth = W[:, [rig.i[f"{x}{q}.L"] for x in FINGERS if x != p["finger"] for q in (1, 2, 3)]].sum(1); lab = lab | ((oth < .75) & (p["bone"][-1] == "1") & ((V - J) @ tail < 2.6 * r))
        if p["bone"] in ("UpperLeg",): lab = V[:, 1] > (-9 if two else -.030 * sh.H)
        free = near & lab & (V[:, 1] > (-1e-6 if p["bone"] != "UpperLeg" else -1)); mid = (np.abs(V[:, 1]) < 1e-7) & (p["bone"] != "UpperLeg")
        ids = np.flatnonzero(free)
        if len(ids) < 8: return None
        # 弾性：辺（面の形）と支え（太さ）
        act = np.zeros(len(V), bool); act[ids] = True; E = s.E[act[s.E].any(1)]; X = s.X[act[s.X].any(1)]; Lx = np.linalg.norm(V[X[:, 0]] - V[X[:, 1]], axis=1); X = X[Lx < 3 * r]; e = np.concatenate([E, X]); w = np.concatenate([s.edge(E), np.full(len(X), .55)]); d0 = V[e[:, 0]] - V[e[:, 1]]; n = len(V); pos = np.full(n, -1); pos[ids] = np.arange(len(ids)); C = Q.copy()
        # 反復の先頭で自由点の回転は上書きする。初期値が必要なのは相手側の固定点だけ。
        border = np.unique(e[~act[e]])
        R = np.empty_like(M[:, :, :3])
        R0 = np.linalg.svd(M[border, :, :3])
        R[border] = np.einsum("vij,vjk->vik", R0[0], R0[2])
        a, bb = pos[e[:, 0]], pos[e[:, 1]]; m = len(ids)
        ia, ib = a >= 0, bb >= 0; both = ia & ib; diag = np.bincount(a[ia], w[ia], m) + np.bincount(bb[ib], w[ib], m); off = coo_matrix((np.concatenate([-w[both], -w[both]]), (np.concatenate([a[both], bb[both]]), np.concatenate([bb[both], a[both]]))), (m, m)).tocsc()
        # 閉じる面：曲げの半分の向きの平面。付け根側・先側の点は、それぞれ自分の側にとどまる
        half = rot(ax, p["deg"] / 2); nrm = half @ tail; s_ = (V[ids] - J) @ tail; closing = (V[ids] - J) @ inn; pt = J.copy(); own = W[ids][:, kids].sum(1)
        if p["group"] == "arm_down": d_ = half @ half @ tail; q_ = half @ half @ inn; wall = float(sh.section(np.array(.86))[0]); u_ = max((wall - J[1] - r * q_[1]) / max(d_[1], .05), 0); pt = J + r * q_ + u_ * d_; b_ = unit(unit(d_ * [0, 1, 1]) + [0, 0, -1.]); nrm = np.array([0, -b_[2], b_[1]]); tailside = own > .5   # 脇は、胸の横の壁と腕の間で受ける
        elif p["group"][:3] in ("arm", "hip"): tailside = own > .5
        else: tailside = s_ > 0
        # 肘先・膝頭・指の関節は角を残す：外側の点を外へ
        out = np.zeros((m, 3)); wo = np.zeros(m)
        if p["bone"] in ("Forearm", "LowerLeg") or p.get("finger"):
            g = np.exp(-(s_ / (.62 * r)) ** 2) * ss(.25, .9, -closing / r); wo = 1.2 * g * min(1., th / 1.2); k = {"Forearm": .20, "LowerLeg": .20}.get(p["bone"], s.knuckle) * (1 - np.cos(th / 2)) * 1.6; q = (V[ids] - J); out = J + (q @ half.T) * 1.0 + np.outer(-closing * k, half @ -inn)
        dist = far[ids] / (p["r"] * r); anc = 1e-4 + 2.5 * ss(.50, 1., dist) ** 2   # 範囲の端は、重みで曲げた形へなめらかにつなぐ
        eps = .00025 * sh.H * (.4 if p.get("finger") else 1); lam = np.zeros(m); con = np.zeros(m, bool)
        zone = (V[ids] - J) @ (inn if p["group"] != "arm_down" else np.array([0, 0, -1.])) > (.05 if p["group"][:3] not in ("arm", "hip") else .35 if p["group"] == "arm_down" else .15 if p["group"][:3] == "hip" else .2) * r
        if p["group"][:3] == "hip": zone &= np.where(two, np.abs(V[ids, 1]), V[ids, 1]) > .25 * J[1]      # 恥骨の側では受けない
        hip = p["group"][:3] == "hip"; soft_own = W[:, kids].sum(1) > .5 if hip else None
        elastic = _Elastic(e, ids, a, bb, w, d0, off)
        for k in range(it):
            B = elastic.forces(C, R)
            c = C[ids]; h = (c - pt) @ nrm; sg = np.where(tailside, 1, -1); pen = sg * h < eps; low = zone; con = (pen | (con & (sg * h < eps * 3))) & low if k > 1 else np.zeros(m, bool)
            lam = np.where(con, 40., 0.); proj = c - np.outer(h - sg * eps * 1.5, nrm)
            if hip and k > 3:   # 平面で受けられない股の内側は、脚と胴の面どうしで受ける
                hit, tg = s.touch(C, ids, own > .5, act, r, eps, soft_own); u = hit & ~con; lam[u] = 25.; proj[u] = tg[u]
            B += lam[:, None] * proj + wo[:, None] * out + anc[:, None] * Q[ids]
            c = elastic.solve(diag + lam + wo + anc, B); c[mid[ids], 1] = 0; C[ids] = c
        c = C[ids]; h = (c - pt) @ nrm; hit = low & (np.where(tailside, 1, -1) * h < eps * .6); C[ids] = c - np.outer(np.where(hit, h - np.where(tailside, 1, -1) * eps * .6, 0), nrm)
        d = np.einsum("vij,vj->vi", np.linalg.inv(M[ids][:, :, :3]), C[ids] - M[ids][:, :, 3]) - V[ids]; d *= (1 - ss(.80, 1., dist))[:, None]; o = np.zeros_like(V); o[ids] = d; return o


    def touch(s, C, ids, own, act, r, eps, side):
        """脚の点と胴の面（逆も）の当たり。戻り値 (当たった印, 行き先)"""
        V, T = s.s.V, s.T; T = T[act[T].any(1)]; N = normals(C, T); a = side[T].sum(1) >= 2; hit, tg = np.zeros(len(ids), bool), C[ids].copy()
        for me, tri in ((own, T[~a]), (~own, T[a])):
            i = ids[me]; tr = Tree(C, tri); q, t = tr.near(C[i]); n = tr.normal(t); d = ((C[i] - q) * n).sum(1); ok = (d < eps * 2) & (d > -.7 * r) & ((N[i] * n).sum(1) < .2) & (np.linalg.norm(V[i] - V[tri[t]].mean(1), axis=1) > .30 * r) & (np.linalg.norm(C[i] - q, axis=1) < 1.05 * np.abs(d) + eps); k = np.flatnonzero(me)[ok]; hit[k] = True; tg[k] = C[i[ok]] + n[ok] * (eps * 1.6 - d[ok])[:, None] * .6
        return hit, tg


def build(s, rig, W):
    """{名前.L / 名前.R: 差}"""
    S = Solver(s, rig, W); P = poses(); K = {}
    T = [n for n, p in P.items() if p["group"] == "hip_fwd"]
    with ThreadPoolExecutor(8) as ex: R = ex.map(S, P.values()); R2 = ex.map(lambda n: S(P[n], two=True), T); R, R2 = list(R), list(R2)
    for (n, p), d in zip(P.items(), R):
        if d is None: continue
        m = d[s.N.mirror] * [1, -1, 1]; K[n + ".L"], K[n + ".R"] = d, m
    for n, d in zip(T, R2): d = d - K[n + ".L"] - K[n + ".R"]; K[n + ".LR"] = (d + d[s.N.mirror] * [1, -1, 1]) / 2      # 両脚を同時に曲げたときの差
    return K


class _SinglePose:
    """操作時用。曲げ軸・親・補正キーの区間を初回に固定し両手両脚を一括で解く。"""
    def __init__(self,rig):
        arm,hand,dirs,axes,knots,mix=[],[],[],[],[],[]
        for sd,k in (("L",1),("R",-1)):
            groups={}
            for name,p in (poses()|more(rig)).items():
                i=rig.i[p["bone"]+"."+sd]
                if "finger" in p:
                    if i not in hand:
                        hand.append(i)
                        axes.append(finger_axis(rig,p["finger"],k,int(p["bone"][-1])))
                    j=-1-hand.index(i)
                else:
                    if i not in arm:arm.append(i)
                    j=len(dirs)
                    if p["group"] not in groups:
                        dirs.append((arm.index(i),p["axis"]*[k,1,k]))
                        if "mix" in p:mix.append((j,groups["hip_fwd"][0][2],groups["hip_out"][0][2],p["mix"]))
                groups.setdefault(p["group"],[]).append((p["deg"],name+"."+sd,j,p.get("start",0),p.get("end",np.inf),p["group"]=="hip_fwd" or "both" in p))
            for group,items in groups.items():
                j=items[0][2]
                for l,(angle,name,_,start,stop,pair) in enumerate(items):
                    low=items[l-1][0] if l else start
                    end=items[l+1][0] if l+1<len(items) else stop
                    knots.append((name,j,low,angle,end,pair))
        self.heads=rig.H
        self.bones=np.array(arm+hand)
        self.parent=np.asarray(rig.p)[self.bones]
        self.axis=unit(rig.T[arm]-rig.H[arm])
        self.fingers=np.array(axes)
        self.index=np.array([d[0] for d in dirs])
        self.direction=np.array([d[1] for d in dirs])
        self.names,j,self.lo,self.mid,hi,hip=map(np.asarray,zip(*knots))
        self.hip=np.flatnonzero(hip)[:sum(hip)//2]
        self.column=np.where(j>=0,j,len(dirs)-1-j)
        self.tail=np.where(np.isfinite(hi),hi-self.mid,1.)
        self.last=~np.isfinite(hi)
        self.mix=mix

    def __call__(self,D):
        R=D[self.parent,0].transpose(0,2,1)@D[self.bones,0]
        a=self.axis
        d=(R[:len(a)]@a[:,:,None])[:,:,0]
        # swing_twist の振りだけを使う。反転付近の分母も一括版とそろえる。
        v=np.cross(a,d)
        c=(a*d).sum(1)
        e=np.cross(v,a)
        swung=a+e+np.cross(v,e)/np.maximum(1+c,1e-6)[:,None]
        v=np.cross(a,swung)
        sn=np.linalg.norm(v,axis=1)
        angle=np.arctan2(sn,(swung*a).sum(1))
        gain=np.maximum(0,((v/np.maximum(sn,1e-9)[:,None])[self.index]*self.direction).sum(1))**2
        for j,a_,b_,m in self.mix:
            f_,s_=gain[a_],gain[b_]
            gain[j]=np.interp(s_/max(f_+s_,1e-9),m,(0,1,0))*(f_+s_)
        f=R[len(a):]
        cross=f[:,[2,0,1],[1,2,0]]-f[:,[1,2,0],[2,0,1]]
        finger=np.arctan2(np.maximum((cross*self.fingers).sum(1),0),np.trace(f,axis1=1,axis2=2)-1)
        t=np.degrees(np.concatenate((angle[self.index],finger)))[self.column]
        rise=(t-self.lo)/(self.mid-self.lo)
        fall=np.where(self.last,1.,1.-(t-self.mid)/self.tail)
        w=np.maximum(0,np.minimum(rise,fall))
        w*=np.concatenate((gain,np.ones(len(f))))[self.column]
        out={str(self.names[i]):w[i:i+1] for i in np.flatnonzero(w>1e-4)}
        for i in self.hip:
            n=self.names[i]
            if n in out and n[:-1]+"R" in out:
                out[n+"R"]=np.minimum(out[n],out[n[:-1]+"R"])
        return out


def drive(rig, D):
    """姿勢 D (骨,F,3,3) → {補正の名前: (F,) 量}"""
    if D.shape[1]==1 and D.dtype==np.float64:
        if not hasattr(rig,"_single_pose") or rig._single_pose.heads is not rig.H:
            rig._single_pose=_SinglePose(rig)
        return rig._single_pose(D)
    plus = more(rig); F = D.shape[1]; o = {}; P = poses() | plus; G = {}
    for n, p in P.items(): G.setdefault(p["group"], []).append((p["deg"], n))
    def hat(g, a, w, sd):
        q = sorted(G[g]); a_ = P[q[0][1]]; k = [a_.get("start", 0)] + [d for d, _ in q] + ([a_["end"]] if "end" in a_ else [])
        for i, (d, n) in enumerate(q, 1): o[f"{n}.{sd}"] = np.interp(a, k, np.eye(len(k))[i]) * w
    for sd, k in (("L", 1), ("R", -1)):
        def rel(b): i = rig.i[f"{b}.{sd}"]; return np.swapaxes(D[rig.p[i]], -1, -2) @ D[i], unit(rig.T[i] - rig.H[i])
        def omega(b):   # 振りの回転ベクトル（左の向きへそろえる）
            R, a = rel(b); S, _ = swing_twist(R, a); v = np.cross(np.broadcast_to(a, (F, 3)), S @ a); sn = np.linalg.norm(v, axis=1); t = np.degrees(np.arctan2(sn, (S @ a) @ a)); v = v / np.maximum(sn, 1e-9)[:, None]; return v * [k, 1, k] if k == -1 else v, t
        def card(b, items):   # 4方向へ、向きの2乗で分ける
            v, t = omega(b)
            sq = lambda g: np.maximum(v @ P[G[g][0][1]]["axis"], 0) ** 2
            for g in dict.fromkeys(items):
                m = P[G[g][0][1]].get("mix")
                if m: f, s = sq("hip_fwd"), sq("hip_out"); hat(g, t, np.interp(s / np.maximum(f + s, 1e-9), m, (0, 1, 0)) * (f + s), sd)
                else: hat(g, t, sq(g), sd)
        card("Forearm", ["elbow"]); card("LowerLeg", ["knee"]); card("UpperArm", ["arm_down", "arm_up", "arm_fwd", "arm_back"]); card("UpperLeg", ["hip_fwd", "hip_back", "hip_out", *(q["group"] for q in plus.values() if q["bone"] == "UpperLeg")]); card("Hand", ["wrist_in", "wrist_out"]); card("Foot", ["ankle_up", "ankle_down", *(q["group"] for q in plus.values() if q["bone"] == "Foot")]); card("Toes", [q["group"] for q in plus.values() if q["bone"] == "Toes"])
        for f in FINGERS:
            for q in (1, 2, 3): a = finger_axis(rig, f, k, q); R, t = rel(f"{f}{q}"); v = np.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], 1); hat(f"{f}{q}_", np.degrees(np.arctan2(np.maximum(v @ a, 0) / 2, (np.trace(R, axis1=1, axis2=2) - 1) / 2)), 1., sd)
    for n, p in P.items():
        if p["group"] == "hip_fwd" or "both" in p: o[n + ".LR"] = np.minimum(o[n + ".L"], o[n + ".R"])
    return {n: np.broadcast_to(w, (F,)) for n, w in o.items() if np.any(w > 1e-4)}
