# Copyright (c) 2026 Lida
"""脚の線。組み上がった人物の脚を、手本の絵の線（内・外・前・後ろ）へ合わせ、脚を上げたときのももの裏を、骨と筋肉の並びに合わせる。
form.json の figure に書く（体の比率を当てた後の座標で、最後に掛かる）：
  "legline": {"z": [19, 21, …], "out": […], "in": […], "front": […], "back": […], "raised": true, "on": ["下ばき", "下ばきの縁"]}
    z      床からの高さ cm（小さい順）。両端の量は 0 にする（そこから先は動かさない。0 でないと段になる）
    out・in・front・back   その高さで、脚の外側・内側・前・後ろの線を外へ出す量 mm（負で細くする）。省いた向きは 0
    front_out・back_out    斜め前・斜め後ろ（45度）の丸みを外へ出す量 mm。前・後ろ・外の線は動かさない
    raised 脚を前へ上げた姿の補正（Pose.hip_fwd*）を直す。いちばん出る所を坐骨の下に置き、そこからひざ裏へ張った面でつなぐ。
           坐骨は骨盤に付いていて、脚を上げても動かない（股の関節の少し後ろの下）。脚の間の帯も、面が折れ返らないようにならす。false で触らない
    on     肌と一緒に動かす、脚にぴったり付いた布の名前（下ばき・タイツ）。スカートは書かない
肌と on の布を、場所だけで決まる同じ動きで動かすので、間がずれない。試験は tests/legline_check.py"""
import numpy as np
from scipy.interpolate import PchipInterpolator

SIDES = ("out", "in", "front", "back", "front_out", "back_out")
KEYS = {"z", "raised", "on", *SIDES}
SIT = (-.10, -.17)            # 坐骨の場所。股の関節から前後・上下へ、ももの長さに対する割合。比率からの見積もり
S = np.linspace(-.26, .96, 62)               # ももの軸に沿う位置（0 股の関節、1 ひざ）
A = np.radians(np.arange(-100, 101, 10.))    # 軸のまわりの向き（0 真後ろ）
ANGLES = (45, 90, 130)


def ss(a, b, x): t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


def validate(q):
    if not isinstance(q, dict) or set(q) - KEYS: raise ValueError(f"legline に書けるのは {', '.join(sorted(KEYS))} です")
    if not isinstance(q.get("raised", True), bool): raise ValueError("legline の raised は true か false です")
    if not isinstance(q.get("on", []), list) or not all(isinstance(n, str) for n in q.get("on", [])): raise ValueError("legline の on は、布の名前の並びです")
    given = [k for k in SIDES if k in q]
    if not given: return q
    try: z = np.asarray(q.get("z", ()), float); v = [np.asarray(q[k], float) for k in given]
    except (TypeError, ValueError): raise ValueError("legline の z と線の量は、数の並びです") from None
    if z.ndim != 1 or len(z) < 2 or not np.isfinite(z).all() or (np.diff(z) <= 0).any(): raise ValueError("legline の z は、小さい順の高さ cm を2つ以上並べます")
    for k, x in zip(given, v):
        if x.shape != z.shape or not np.isfinite(x).all() or np.abs(x).max() > 40: raise ValueError(f"legline の {k} は、z と同じ数の mm です（-40〜40）")
        if x[0] or x[-1]: raise ValueError(f"legline の {k} は、両端を 0 にしてください（端で段になります）")
    return q


def worn(b, q):
    """動かす部品。先頭は肌"""
    lost = [n for n in q.get("on", []) if n not in b.parts]
    if lost: raise ValueError(f"legline の on にある布がありません: {'・'.join(lost)}")
    return [b.face] + [b.parts[n] for n in q.get("on", []) if b.parts[n] is not b.face]


def frame(r, sd):
    h, k = r.H[r.i[f"UpperLeg.{sd}"]], r.H[r.i[f"LowerLeg.{sd}"]]; L = float(np.linalg.norm(k - h)); ax = (k - h) / L; f = np.array([1., 0, 0]); f = f - ax * (f @ ax); f /= np.linalg.norm(f); return h, L, ax, f, np.cross(ax, f)


def own(p, sd):
    """その側の脚に付いている割合（骨盤は、体のその側だけ）"""
    return np.clip(sum((np.asarray(w, float) for n, w in p.W.items() if n == "Pelvis" or n.startswith(("UpperLeg", "LowerLeg")) and n.endswith(sd)), np.zeros(len(p.V))), 0, 1) * (p.V[:, 1] * (1 if sd == "L" else -1) > 1e-4)


def push(b, q, oval=False):
    """立ち姿の線 → {部品: 動く前の点}。oval：だ円の断面がだ円のまま伸び縮みする配り方（outline.json）。False は、向きごとの線だけへ寄せる配り方（figure の legline）"""
    z = np.asarray(q["z"], float); T = {k: PchipInterpolator(z, np.asarray(q[k], float), extrapolate=False) for k in SIDES if k in q}; r = b.rig; old = {}
    for p in worn(b, q):
        V = p.V.astype(float); O = np.zeros_like(V)
        for sd, sg in (("L", 1.), ("R", -1.)):
            w = own(p, sd); i = np.flatnonzero((w > .01) & (V[:, 2] * 100 > z[0]) & (V[:, 2] * 100 < z[-1]))
            if not len(i): continue
            h, k, a = (r.H[r.i[f"{n}.{sd}"]] for n in ("UpperLeg", "LowerLeg", "Foot")); x = V[i]; up = x[:, 2] > k[2]; c = np.where(up[:, None], h + (k - h) * ((h[2] - x[:, 2]) / (h[2] - k[2]))[:, None], k + (a - k) * ((k[2] - x[:, 2]) / (k[2] - a[2]))[:, None]); e = x - c; n = np.maximum(np.hypot(e[:, 0], e[:, 1]), 1e-9); cf, cy = e[:, 0] / n, e[:, 1] * sg / n; m = {s: np.nan_to_num(T[s](x[:, 2] * 100)) if s in T else np.zeros(len(i)) for s in SIDES}
            slant = (2 * cf * cy) ** 2 * (cy > 0) * np.where(cf > 0, m["front_out"], m["back_out"]) * w[i] * 1e-3; O[i, 0] += cf * slant; O[i, 1] += sg * cy * slant
            O[i, 0] += np.where(cf > 0, m["front"], m["back"]) * cf * (1 if oval else np.abs(cf)) * w[i] * 1e-3; O[i, 1] += sg * np.where(cy > 0, m["out"], m["in"]) * cy * (1 if oval else np.abs(cy)) * w[i] * ss(0, .012, np.abs(x[:, 1])) * 1e-3
        old[id(p)] = p, p.V; p.V = (V + O).astype(p.V.dtype)
    return old


# ── 脚を上げた姿

def _pose(b, sd, a):
    """脚を a 度上げた骨の姿 → (骨の回転, 骨の場所, 補正の効き)。部品によらないので、呼び出しの中で部品どうし使い回す"""
    from ..move.tools import Y, deg
    t = np.array([-float(a)]); D, P = b.rig.fk({f"UpperLeg.{sd}": deg(Y, t), f"LowerLeg.{sd}": deg(Y, t)}, np.zeros((1, 3)))
    return D[:, 0], P[:, 0], {k: float(np.ravel(v)[0]) for k, v in b.drive(D).items()}


def _bones(p, r, i=None):
    """部品 p の骨ごとの点と重み → (点を動かす分 [(骨, 点, 重み)], 回転を混ぜる分 [(骨, i の中の番号, 重み)])。
    i を渡すと、i の点に付く骨だけにする。点を動かす分は、行列積の端数まで変わらないよう、その骨の点を削らずに持つ"""
    skin, mix = [], []
    for n, x in p.W.items():
        j = r.i[n]; x = np.asarray(x, float); q = np.flatnonzero(x > 0); u = x[q]
        if i is None: s, t = q, u
        else: t = x[i]; s = np.flatnonzero(t > 0); t = t[s]
        if len(s): skin.append((j, q, u)); mix.append((j, s, t))
    return skin, mix


def _points(p, r, pose, skin):
    """上げた形の点。skin を絞ったときは、絞った点の行だけが正しい"""
    D, P, w = pose; X = p.V + sum((p.keys[k] * v for k, v in w.items() if k in p.keys and abs(v) > 1e-6), np.zeros((len(p.V), 3))); V = np.zeros_like(X)
    for j, q, x in skin: V[q] += x[:, None] * ((X[q] - r.H[j]) @ D[j].T + P[j])
    return V


def _mix(n, D, mix):
    """点ごとの骨の回転の混ぜ [n, 3, 3]"""
    M = np.zeros((n, 3, 3))
    for j, s, x in mix: M[s] += x[:, None, None] * D[j]
    return M


def posed(b, p, sd, a):
    """脚を a 度上げた形 → (点, 点ごとの骨の回転の混ぜ, 骨の回転, 骨の場所, 補正の効き)"""
    pose = _pose(b, sd, a); skin, mix = _bones(p, b.rig); return _points(p, b.rig, pose, skin), _mix(len(p.V), pose[0], mix), *pose


GRID = np.array([(i, j, 6 - i - j) for i in range(7) for j in range(7 - i)], float) / 6      # 面の上の測る点（重心座標）


def _p90(x):
    """np.percentile(x, 90) と同じ値（3点以上・nan なし）。何千回も呼ぶので、下ごしらえを省く。式の順も numpy に合わせる"""
    v = (len(x) - 1) * .9; k = int(v); t = v - k; y = np.partition(x, (k, k + 1)); a, b = y[k], y[k + 1]; d = b - a
    return b - d * (1 - t) if t >= .5 else a + d * t


def table(b, sd, a):
    """ももの骨の線から肌までの遠さ m [位置 S, 向き A]。測れない所は nan。点が少ない向き（網目の粗い体）は、面の上の点で測る"""
    p = b.face; o = own(p, sd); pose = _pose(b, sd, a); return _table(b, sd, _points(p, b.rig, pose, _bones(p, b.rig, np.flatnonzero(o > .3))[0]), pose, o > .3, [])


def _table(b, sd, V, pose, on, tri):
    """table の中身。V 上げた形の点、on 測る点、tri 測る面の置き場（空の並び。要るときに1回だけ作り、同じ側の角度どうし使い回す）"""
    D, P, _ = pose; r = b.rig; h, L, ax, f, g = frame(r, sd); j = r.i[f"UpperLeg.{sd}"]; R = np.full((len(S), len(A)), np.nan)
    def measure(X, cols):
        Q = (X - P[j]) @ D[j]; s = Q @ ax / L; k = (s > S[0] - .03) & (s < S[-1] + .03); Q, s = Q[k], s[k]; d, y = -(Q @ f), Q @ g; far, t = np.hypot(d, y), np.arctan2(y, d); q = np.argsort(s); s, far, t = s[q], far[q], t[q]
        lo, hi = np.searchsorted(s, S - .03, "right"), np.searchsorted(s, S + .03, "left")
        for n in cols:      # 向きで1回だけ選ぶ。位置の順に並んでいるので、各位置の分は続いた区間になる
            k = np.flatnonzero(np.abs(t - A[n]) < .16); x = far[k]
            for m, (u, v) in enumerate(zip(np.searchsorted(k, lo).tolist(), np.searchsorted(k, hi).tolist())):
                if v - u > 2: R[m, n] = _p90(x[u:v])
    measure(V[on], range(len(A))); few = np.flatnonzero(np.isfinite(R).sum(0) < 30)
    if len(few):
        if not tri: T = b.face.T; tri.append(T[on[T].all(1)])
        measure(np.einsum("gk,tkj->tgj", GRID, V[tri[0]]).reshape(-1, 3), few)
    return R


def sit(a):
    """脚を a 度上げたとき、坐骨がももの軸のどこ・どれだけ裏に来るか（ももの長さに対する割合）"""
    q = np.radians(a); return SIT[0] * np.sin(q) - SIT[1] * np.cos(q), -SIT[0] * np.cos(q) - SIT[1] * np.sin(q)


def blur(x, n):
    x = x.copy()
    for _ in range(n): x[1:-1] = .25 * x[:-2] + .5 * x[1:-1] + .25 * x[2:]
    return x


def target(R, a, L, R0, hi=.74, soft=.040, belly=.004):
    """坐骨の下をいちばん出た所にし、そこからひざ裏の上 hi まで、わずかにふくらむ張った面にする。ももは立ち姿の太さ R0 より細くしない"""
    T = R.copy(); lo, deep = sit(a); i = (S >= lo) & (S <= hi)
    for n in range(R.shape[1]):
        ok, f = np.isfinite(R[:, n]), np.isfinite(R0[:, n])
        if ok.sum() < 30: continue
        c = np.interp(S, S[ok], R[ok, n]); c = np.convolve(np.pad(c, 2, "edge"), np.ones(5) / 5, "valid"); u = np.clip((S[i] - lo) / (hi - lo), 0, 1); s0, e = np.interp([lo, hi], S, c)
        if np.cos(A[n]) > .8: s0 = max(s0, deep * L + soft)
        m1 = (np.interp(hi + .06, S, c) - e) / .06 * (hi - lo); t = c.copy(); t[i] = s0 + (e - s0) * u + (m1 - (e - s0)) * (u ** 3 - u ** 2) + belly * np.sin(np.pi * u ** .7)
        if f.sum() > 30: w = ss(.05, .25, S); d = np.minimum(np.interp(S, S[f], R0[f, n]), c + .004) * w - t; t = np.where(i, t + np.logaddexp(0, d / .003) * .003 * w, t)
        w = np.exp(-((S - lo) / .10) ** 2); T[:, n] = t * (1 - w) + blur(t, 40) * w      # 坐骨の下は、角にせず丸くつなぐ
    return T


def raise_(b, q):
    """脚を上げた姿の補正へ、今の形との差を足す（1回）"""
    from scipy.interpolate import RegularGridInterpolator
    names = [f"Pose.hip_fwd{a}" for a in ANGLES]; r = b.rig; parts = worn(b, q); face = b.face      # 先頭は肌
    for sd in "LR":
        # keys は側の終わりで変わるので、点の使い回しは側の中だけ。骨の選び出しは、その側の脚の点に付く分だけ持つ
        use = {}
        for p in parts:
            if id(p) not in use: o = own(p, sd); i = np.flatnonzero(o > .01); use[id(p)] = o, i, *_bones(p, r, i)
        on, tri, skin = use[id(face)][0] > .3, [], use[id(face)][2]; pose = _pose(b, sd, 0); rows, out, R0 = [], {}, _table(b, sd, _points(face, r, pose, skin), pose, on, tri); h, L, ax, f, g = frame(r, sd); j = r.i[f"UpperLeg.{sd}"]
        for a in ANGLES:
            pose = D, P, w = _pose(b, sd, a); F = _points(face, r, pose, skin); R = _table(b, sd, F, pose, on, tri); E = target(R, a, L, R0) - R; e = np.zeros_like(E)
            for n in range(E.shape[1]):
                if (k := np.isfinite(E[:, n])).sum() > 20: e[:, n] = np.interp(S, S[k], E[k, n])
            lo = sit(a)[0]; e *= (ss(lo - .15, lo + .02, S) * (1 - ss(.76, .92, S)))[:, None] * np.cos(np.clip(np.abs(A) - .5, 0, None) / (A[-1] - .5) * np.pi / 2)[None] ** 1.5
            for _ in range(8): e = blur(blur(e, 1).T, 1).T
            at = RegularGridInterpolator((S, A), e, bounds_error=False, fill_value=0.)
            for p in parts:
                o, i, bones, mix = use[id(p)]; V = F if p is face else _points(p, r, pose, bones); M = _mix(len(i), D, mix); Q = (V[i] - P[j]) @ D[j]; d, y = -(Q @ f), Q @ g; n = np.maximum(np.hypot(d, y), 1e-9); v = at(np.c_[Q @ ax / L, np.arctan2(y, d)]) * o[i] * ss(0, .015, np.abs(p.V[i, 1])); off = ((-d / n)[:, None] * f + (y / n)[:, None] * g) * v[:, None]; x = np.zeros((len(V), 3)); x[i] = np.linalg.solve(M, (off @ D[j].T)[..., None])[..., 0]; out.setdefault(id(p), (p, []))[1].append(x)
            rows.append([w.get(f"{n}.{sd}", 0.) for n in names])
        C = np.linalg.inv(np.array(rows))
        for p, x in out.values():
            for c, n in zip(C, names): k = f"{n}.{sd}"; p.keys[k] = np.asarray(p.keys.get(k, 0.), float) + sum(q * v for q, v in zip(c, x))


def band(b, q, times=60):
    """脚の間の帯を、脚を上げた形でなだらかにする。帯は骨盤の側に残り、すぐ横の列はももに付いて上がるので、そのままだと数 mm の間に段ができて面が折れ返る。
    上げた形で動いた量を、帯の上だけ隣とならす（休止の形・ももの形は変えない）。布 on は、下の肌と同じだけ動かす"""
    from scipy.sparse import coo_matrix, diags
    from scipy.spatial import cKDTree
    from ..core.geom import weld
    f = b.face; g = f.weld if f.weld is not None else weld(f.V, 1e-6); m = int(g.max()) + 1; first = np.unique(g, return_index=True)[1]; Q = f.quads if f.quads is not None and np.shape(f.quads)[-1] == 4 else f.T; Q = np.asarray(Q)[(np.asarray(Q) >= 0).all(1)]; Q = g[Q]; n = Q.shape[1]; E = np.unique(np.sort(np.concatenate([Q[:, [i, (i + 1) % n]] for i in range(n)]), 1), axis=0)
    V = f.V[first].astype(float); hip = b.rig.H[b.rig.i["UpperLeg.L"]]; s = float(hip[1]) / .085; mid = (np.abs(V[:, 1]) < .004 * s) & (np.abs(V[:, 2] - hip[2] + .06 * s) < .09 * s); low = float(V[mid, 2].min()) if mid.any() else float(hip[2]) - .06 * s; near = lambda P: (1 - ss(.022 * s, .034 * s, np.abs(P[:, 1]))) * (1 - ss(low + .02 * s, low + .05 * s, P[:, 2])) * ss(low - .045 * s, low - .01 * s, P[:, 2])
    w = near(V); k = 1 / np.maximum(np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1), 1e-3); A = coo_matrix((np.r_[k, k], (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (m, m)).tocsr(); A = diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1e-9)) @ A; names = [f"Pose.hip_fwd{a}" for a in ANGLES]; parts = []
    for p in worn(b, q):      # 布の点には、いちばん近い肌の4点の量を、近さで混ぜて渡す
        i = np.flatnonzero(near(p.V.astype(float)) > 1e-4); d, j = cKDTree(V).query(p.V[i], 4) if len(i) else (np.zeros((0, 4)), np.zeros((0, 4), int)); u = 1 / np.maximum(d, 1e-5); parts.append((p, i, j, u / u.sum(1, keepdims=True), _bones(p, b.rig, i)[1]))
    skin = _bones(f, b.rig)[0]
    for sd in "LR":
        rows, out = [], [[] for _ in parts]
        for a in ANGLES:
            pose = D, _, c = _pose(b, sd, a); d = (_points(f, b.rig, pose, skin) - f.V)[first]; e = d.copy()
            for _ in range(times): e += (w * .8)[:, None] * (A @ e - e)
            for (p, i, j, u, mix), o in zip(parts, out): x = np.zeros((len(p.V), 3)); x[i] = np.linalg.solve(_mix(len(i), D, mix), ((e - d)[j] * u[..., None]).sum(1)[..., None])[..., 0]; o.append(x)
            rows.append([c.get(f"{n}.{sd}", 0.) for n in names])
        C = np.linalg.inv(np.array(rows))
        for (p, *_), o in zip(parts, out):
            for c, n in zip(C, names): k = f"{n}.{sd}"; p.keys[k] = np.asarray(p.keys.get(k, 0.), float) + sum(q_ * v for q_, v in zip(c, o))


def shade(b, q, old):
    """形が変わった分だけ、陰影の向きと、曲げたときの向きの直し（脚の補正のぶんだけ）を作り直す"""
    from . import turn
    from ..core.geom import follow_normals, normals, unit, weld
    for p in worn(b, q):
        if p.N is not None and id(p) in old: g = p.weld if p.weld is not None else weld(p.V, 1e-6); V0 = old[id(p)][1]; go = np.abs(p.V - V0).max(1) > 1e-7; go = np.isin(np.arange(len(p.V)), p.T[go[p.T].any(1)]); N = follow_normals(unit(p.N), normals(V0, p.T, g), normals(p.V, p.T, g)); p.N = np.where(go[:, None], N, p.N)
        if getattr(p, "nkeys", None):
            was = dict(p.nkeys); leg = lambda k: any(x in k for x in ("Pose.hip_", "Pose.knee", "Pose.ankle_")); new = dict(turn.set(b, part=None if p is b.face else p)); p.nkeys = {k: new.get(k, v) if leg(k) else v for k, v in was.items()} | {k: v for k, v in new.items() if leg(k)}


def apply(b, q):
    """人物 b（服まで付いて、体の比率を当てた物）へ掛ける"""
    if not q: return None
    validate(q); old = push(b, q) if any(k in q for k in SIDES) else {}
    if q.get("raised", True) and any(k.startswith("Pose.hip_fwd") for k in b.face.keys):
        for _ in range(2): raise_(b, q)      # 1回目で残る差（向きの混ざる所）を、もう1回詰める
        band(b, q)
    shade(b, q, old); b.rig.__dict__.pop("_single_pose", None); return q
