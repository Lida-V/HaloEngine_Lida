# Copyright (c) 2026 Lida
"""動きの計算の共通部品。回転・微分・区間・脚の2本骨の計算・靴底の転がり。座標は骨格（正面 +X・左 +Y・上 +Z）。"""
import numpy as np
G9 = 9.81
unit = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)
mv = lambda R, v: np.einsum("...ij,...j->...i", R, v)
X, Y, Z = np.eye(3)


def quat_m(q):
    q = np.asarray(q, float); q = q / np.linalg.norm(q, axis=-1, keepdims=True); x, y, z, w = np.moveaxis(q, -1, 0)
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1), np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1), np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def skew(v):
    K = np.zeros(v.shape[:-1] + (3, 3)); K[..., 0, 1], K[..., 0, 2], K[..., 1, 0], K[..., 1, 2], K[..., 2, 0], K[..., 2, 1] = -v[..., 2], v[..., 1], v[..., 2], -v[..., 0], -v[..., 1], v[..., 0]; return K


def exp(w):
    """回転ベクトル（ラジアン）→ 行列"""
    w = np.asarray(w, float); a = np.linalg.norm(w, axis=-1)[..., None, None]; K = skew(w); s = np.sinc(a / np.pi); c = .5 * np.sinc(a / 2 / np.pi) ** 2; return np.eye(3) + s * K + c * (K @ K)


def log(R):
    """行列 → 回転ベクトル"""
    v = np.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1) / 2; s = np.linalg.norm(v, axis=-1); c = (np.trace(R, axis1=-2, axis2=-1) - 1) / 2; a = np.arctan2(s, c); r = v * np.where(s > 1e-7, a / np.maximum(s, 1e-9), 1)[..., None]; far = c < -.9999
    if np.any(far):   # 180度の近く
        M = (R[far] + np.eye(3)) / 2; k = np.argmax(np.diagonal(M, axis1=-2, axis2=-1), -1); r[far] = unit(np.take_along_axis(M, k[..., None, None], -1)[..., 0]) * a[far][..., None]
    return r


def rot(axis, a): return exp(unit(np.asarray(axis, float)) * np.asarray(a, float)[..., None])
def deg(axis, a): return rot(axis, np.radians(a))
def slerp(A, B, t): return A @ exp(log(np.swapaxes(A, -1, -2) @ B) * (np.asarray(t, float)[..., None] if np.ndim(t) else t))


def between(a, b):
    """向き a を b へ回す最小の回転"""
    a, b = unit(a), unit(b); K = skew(np.cross(a, b)); return np.eye(3) + K + K @ K / np.maximum(1 + (a * b).sum(-1), 1e-6)[..., None, None]


def frame(d, h):
    """向き d と、ひざ・ひじの軸 h から作る枠（列＝d, h, d×h）"""
    d = unit(d); h = unit(h - (h * d).sum(-1, keepdims=True) * d); return np.stack([d, h, np.cross(d, h)], -1)


def ss(a, b, x): t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def ss5(a, b, x): t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * t * (t * (6 * t - 15) + 10)
def diff(x, dt): return np.gradient(x, dt, axis=0) if len(x) > 2 else np.zeros_like(x)


def acc(x, dt):
    if len(x) < 3: return np.zeros_like(x)
    a = (x[2:] - 2 * x[1:-1] + x[:-2]) / dt ** 2; return np.concatenate([a[:1], a, a[-1:]])


def smooth(x, sigma, mode="nearest"):
    """時間方向のガウス。sigma はコマ数"""
    from scipy.ndimage import gaussian_filter1d
    return gaussian_filter1d(np.asarray(x, float), sigma, axis=0, mode=mode) if sigma > .05 and len(x) > 2 else np.asarray(x, float)


def runs(m):
    d = np.diff(np.r_[0, np.asarray(m).astype(int), 0]); return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def spin_rate(D, dt):
    """回転の列 (F,3,3) → 世界の角速度"""
    if len(D) < 2: return np.zeros(D.shape[:-2] + (3,))
    w = log(D[1:] @ np.swapaxes(D[:-1], -1, -2)) / dt; return np.concatenate([w[:1], (w[1:] + w[:-1]) / 2, w[-1:]])


def curve(t, keys):
    """なめらかな補間 [(時刻, 値)]。鍵ごとに止まる"""
    k = np.array([a for a, _ in keys], float); v = np.array([b for _, b in keys], float); i = np.clip(np.searchsorted(k, t, "right") - 1, 0, len(k) - 2); u = ss5(0, 1, (t - k[i]) / (k[i + 1] - k[i])).reshape((-1,) + (1,) * (v.ndim - 1)); return v[i] * (1 - u) + v[i + 1] * u


def flow(t, keys):
    """鍵を止まらずに通る補間（行き過ぎなし）"""
    from scipy.interpolate import PchipInterpolator
    k = np.array([a for a, _ in keys], float); v = np.array([b for _, b in keys], float); return PchipInterpolator(k, v, axis=0)(np.clip(t, k[0], k[-1]))


def lag(x, dt, freq=2.6, damp=.72):
    """重さのある物がばねで追う動き（遅れと行き過ぎが出る）"""
    x = np.asarray(x, float); y, v = x[0].copy(), (x[1] - x[0]) / dt if len(x) > 1 else 0 * x[0]; w = 2 * np.pi * freq; o = []; n = max(4, int(np.ceil(dt * 400)))
    for t in x:
        for _ in range(n): v = v + ((t - y) * w * w - 2 * damp * w * v) * dt / n; y = y + v * dt / n
        o.append(y.copy())
    return np.array(o)


def yaw_of(R): return np.arctan2(R[..., 1, 0], R[..., 0, 0])


def roll(ankle, ball, r, n=14):
    """指の付け根の丸み（足首から見た (前後, 高さ)）。つま先は床に沿ったまま、付け根の関節（床から r）のまわりに足が回る。角のまま転がすと、つま先が床へ沈む"""
    a = np.linspace(0, 1.25, n + 1)[1:]; return np.c_[ball + r * np.sin(a), -ankle + r * (1 - np.cos(a))]


class Sole:
    """靴底の転がり。傾き φ（ラジアン、つま先が下で正）のとき、滑らずに転がった足首の前後 x と高さ z を返す。
    底のいちばん低い点は soft-min で求め、転がりの条件 dx/dφ = z を積分する。"""
    def __init__(s, ankle, heel, ball, toe=0., eps=.0002):
        s.h = ankle; xs = np.linspace(heel, ball, 25); s.p = np.r_[np.c_[xs, np.full(25, -ankle)], roll(ankle, ball, toe)] if toe > 0 else np.c_[xs, np.full(25, -ankle)]; s.e = eps; g = np.linspace(-1.2, 1.6, 5601); z = s._z(g); i0 = np.searchsorted(g, 0); x = np.r_[0, np.cumsum((z[1:] + z[:-1]) / 2 * np.diff(g))]; s.g, s.gz, s.gx = g, z, x - x[i0]; s.off = s.gz[i0] - ankle
        from scipy.interpolate import CubicSpline
        s.fz, s.fx = CubicSpline(g, z), CubicSpline(g, s.gx); s.dz = s.fz.derivative()
    def _z(s, f):
        q = -s.p[:, 0] * np.sin(f)[:, None] + s.p[:, 1] * np.cos(f)[:, None]; m = q.min(1); return -(m - s.e * np.log(np.exp(-(q - m[:, None]) / s.e).sum(1))) - s.e * np.log(25)
    def z(s, f): return s.fz(f.real) + 1j * s.dz(f.real) * f.imag if np.iscomplexobj(f) else s.fz(f)
    def x(s, f): return s.fx(f.real) + 1j * s.fz(f.real) * f.imag if np.iscomplexobj(f) else s.fx(f)


def sole_points(sh):
    """足首から見た靴底の点（かかと2・指の付け根の丸み）。sh: Shape"""
    return np.array([[x, y, z] for x, z in [(sh.heel, -sh.ankle), (sh.ball, -sh.ankle), *roll(sh.ankle, sh.ball, sh.toe_z, 7)] for y in (sh.half, -sh.half)])


def legs(rig, G, pel, feet, reach=.9998, on=None, dt=None):
    """足首を目標 feet {L/R: (F,3)} へ置く（腿・すねの2本骨）。ひざの軸に腿とすねの両方を合わせる。戻り値は届かなかった量 (F,)。
    on: {L/R: 着いているか}。浮いた足は、脚が伸び切る手前でゆるめる（伸び切る所でひざが跳ねるのを防ぐ）
    dt: 1コマの秒数。指定すると平滑化幅を時間基準 (0.05 / dt) にそろえる（24fps では従来の 1.2 と一致）"""
    needed = ["Pelvis"] + [f"{b}.{sd}" for sd in feet for b in ("UpperLeg","LowerLeg","Foot","Toes")]
    D, P = rig.fk_subset(G, pel, needed); short = np.zeros(len(pel))
    sig = (0.05 / dt) if dt is not None else 1.2
    for sd, T in feet.items():
        U, Lw, Fo = (rig.i[f"{x}.{sd}"] for x in ("UpperLeg", "LowerLeg", "Foot")); A = P[U]; a0, b0 = rig.H[Lw] - rig.H[U], rig.H[Fo] - rig.H[Lw]; l1, l2 = np.linalg.norm(a0), np.linalg.norm(b0); v = T - A; L = np.linalg.norm(v, axis=1); c = np.clip(L, abs(l1 - l2) + .02, (l1 + l2) * reach); short = np.maximum(short, L - c); m = (l1 + l2) * .9995; a = m * .955
        if on is not None: w = smooth(1. * ~on[sd], sig) * ~on[sd]; c = c + w * (np.where(L > a, a + (m - a) * (1 - np.exp(-np.maximum(L - a, 0) / (m - a))), c) - c)
        e = v / np.maximum(L, 1e-6)[:, None]
        fw = D[Fo][:, :, 0] + D[rig.i["Pelvis"]][:, :, 0]; pole = P[Lw] - A if f"UpperLeg.{sd}" in G else 0 * A; pole = pole - (pole * e).sum(1)[:, None] * e; fw = fw - (fw * e).sum(1)[:, None] * e; pole = unit(pole + unit(fw) * .05)
        x = (l1 ** 2 - l2 ** 2 + c ** 2) / (2 * c); y = np.sqrt(np.maximum(l1 ** 2 - x ** 2, 0)); K = A + e * x[:, None] + pole * y[:, None]; E = A + e * c[:, None]; G.setdefault(f"Foot.{sd}", D[Fo].copy()); G.setdefault(f"Toes.{sd}", D[rig.i[f"Toes.{sd}"]].copy()); h = np.cross(pole, e)
        G[f"UpperLeg.{sd}"] = frame(K - A, h) @ frame(a0, Y).T; G[f"LowerLeg.{sd}"] = frame(E - K, h) @ frame(b0, Y).T
    return short


def knee_angles(rig, D):
    """ひざの曲げ（度、反対向きに曲がれば負）{L/R: (F,)}"""
    r = {}
    for sd in "LR": u, w = rig.i[f"UpperLeg.{sd}"], rig.i[f"LowerLeg.{sd}"]; a = mv(D[u], unit(rig.H[w] - rig.H[u])); b = mv(D[w], unit(rig.H[rig.i[f"Foot.{sd}"]] - rig.H[w])); h = D[u][:, :, 1]; r[sd] = np.degrees(np.arctan2((np.cross(a, b) * h).sum(1), (a * b).sum(1)))
    return r


KNEE = (0, 45, 75, 95, 110, 125, 135)
def knee_keys(ang):
    """ひざの曲げ → 素体の表情キー（区間ごとに線形に入れ替わる）"""
    return {f"AFXF_Knee{sd}{k}": np.interp(a, KNEE, np.eye(len(KNEE))[i]) for sd, a in ang.items() for i, k in enumerate(KNEE) if k}


CURL = {"relax": (18, 24, 14), "open": (4, 6, 4)}      # 力を抜いた手と開いた手の、4本の指の曲げ。ほかの形（拳・握り・ピース・ねこの手）は body/hands.py の MOTION


def fingers(rig, hands, G, fr, F):
    """手の形。hands は {"left": 形, "right": 形, "weight": {"left": 効き, …}}。{"mix": [それ, …]} なら、効きをかけて足し合わせる（つないだ素材）"""
    from ..body.hands import MOTION, moving
    sets = hands.get("mix") or [hands]
    for s, sd, sg in (("left", "L", 1), ("right", "R", -1)):
        K = {}
        for h in sets:
            w = np.ones(F)
            if isinstance(h.get("weight"), dict): x = np.asarray(h["weight"][s], float); w = np.interp(fr, np.arange(len(x)), x)
            k = h.get(s, "relax"); K[k] = K.get(k, 0.) + w
        rest, ax = {}, {}
        for name in ("Index", "Middle", "Ring", "Little", "Thumb"):
            for j in range(3):
                n = f"{name}{j + 1}.{sd}"
                if n in rig.i: k = rig.i[n]; ax[n] = np.cross(rig.T[k] - rig.H[k], -Z) if name != "Thumb" else np.array([-.35 * sg, 0, -sg]); rest[n] = deg(ax[n], ((8, 10, 8) if name == "Thumb" else CURL["relax"])[j])
        add = {n: np.zeros((F, 3)) for n in rest}
        for kind, w in K.items():
            if kind in MOTION and len(rest) == 15:
                for n, R in moving(rig, sd, rest, kind, w).items(): add[n] += log(np.swapaxes(rest[n], -1, -2) @ R)
            elif kind != "relax" and kind in CURL:
                for n in rest:
                    if not n.startswith("Thumb"): j = int(n[-3]) - 1; add[n] += unit(ax[n]) * (np.radians(CURL[kind][j] - CURL["relax"][j]) * w)[:, None]
        for name in ("Index", "Middle", "Ring", "Little", "Thumb"):
            m = G[f"Hand.{sd}"]
            for j in range(3):
                n = f"{name}{j + 1}.{sd}"
                if n in rest: m = m @ rest[n] @ exp(add[n]); G[n] = m
