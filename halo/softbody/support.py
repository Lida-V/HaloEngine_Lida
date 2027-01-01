# Copyright (c) 2027 Lida
"""着ている服が、揺れる部位（胸など）を支える力を、実際の服の網目から測る。

  python -m halo.softbody.support <作品> [--parts 部品=布 部品=ひも …] [--fabric ブラ] [--write]

服を「伸びた時だけ引く膜とひも」とみなし、部位の柔らかさ・肌との当たりとつり合わせて、次を出す。
  K         部位をずらした時に服が押し戻す硬さ（N/m、3×3。向きごとに違う）。揺れは、この分だけ小さくなる
  K2        同じ硬さを「全体のずれ」と「上下で違うずれ」に分けた物（6×6）。下から支える服は、下側ほど揺れが小さくなる
  shift     着ただけで変わる形（寄せ・押さえ・持ち上げ）
  pressure  肌を押す圧力（kPa）
softbody.json に "support": {"parts": {"部品": "布" か "ひも"}, "fabric": "名前"} と書くと、揺れの計算がこの支えを使う。
"shape": true を足すと、寄せ・押さえを肌の形にも反映する（省くと揺れだけ。服を着た形で作ってある人物では、二重に押さないよう省く）。
parts を省くと、部位の近くの服を自動で選び、全部を布とみなす。座標は骨格の向き（正面 +X・左 +Y・上 +Z）、単位は m・N・kg。
布の伸びにくさは見た目のための値で、実物の布や圧力の測定とは照らしていない。"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

# sheet 布の伸びにくさ N/m、band 縁・ひもの伸びにくさ N（伸び1あたり）、snug 仕立ての小ささ（元の長さに対する割合）
# cup 下半分のカップの張り（縮む向きにも押し返す割合。ワイヤーや厚いカップは大きく、薄い布は0）
# center 左右の間（前の真ん中）だけを、さらに短く仕立てる割合（寄せる作り）
FABRICS = {"水着": dict(sheet=850., band=170., snug=.020, cup=.3), "ブラ": dict(sheet=2200., band=450., snug=.022, cup=.6), "寄せるブラ": dict(sheet=2200., band=450., snug=.022, cup=.6, center=.16), "支え強め": dict(sheet=6000., band=900., snug=.026, cup=1.)}      # 走りでの高さごとの揺れの残り方が、NatuPy の bikini・bra・sports に近くなるように合わせた値（布の実測ではない）
DENSITY, G = 950., 9.80665


def weld(V, T):
    _, f, w = np.unique(np.round(np.asarray(V, float) / 1e-6).astype(np.int64), axis=0, return_index=True, return_inverse=True); T = w.ravel()[T]; T = T[(T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 2] != T[:, 0])]; return np.asarray(V, float)[f], T


def springs(V, T, k, tube):
    """辺のばね（番号, 硬さ N/m）。膜は、辺が受け持つ幅（両側の面の高さの 1/3）× 硬さ ÷ 長さ。閉じた管（縁・ひも）は、周の長さで割って膜の硬さに直す"""
    a = V[T]; n = np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]); A = np.linalg.norm(n, axis=1) / 2
    if tube: vol = abs(np.einsum("ij,ij->i", a[:, 0], np.cross(a[:, 1], a[:, 2])).sum()) / 6; k = k / max(2 * np.pi * 2 * vol / A.sum(), 1e-4)
    e = np.sort(np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1); u, i = np.unique(e, axis=0, return_inverse=True); L = np.linalg.norm(V[u[:, 0]] - V[u[:, 1]], axis=1); w = np.bincount(i.ravel(), np.tile(2 * A / 3, 3)) / L * 1.0; return u, k * w / L, L


class Skin:
    def __init__(s, V, T):
        s.V, s.T = weld(V, T); a = s.V[s.T]; n = np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]); N = np.zeros_like(s.V); [np.add.at(N, s.T[:, i], n) for i in range(3)]; s.N = N / np.maximum(np.linalg.norm(N, axis=1), 1e-20)[:, None]; s.tree = cKDTree(s.V); s.A = np.zeros(len(s.V)); [np.add.at(s.A, s.T[:, i], np.linalg.norm(n, axis=1) / 6) for i in range(3)]
    def at(s, Q):
        d, i = s.tree.query(Q, 4); w = 1 / (d + 1e-4) ** 2; w /= w.sum(1)[:, None]; n = (s.N[i] * w[..., None]).sum(1); n /= np.linalg.norm(n, axis=1)[:, None]; p = (s.V[i] * w[..., None]).sum(1); return p, n, i, w


def mobility(V, r):
    """部位の中での動きやすさ 0〜1（中心ほど大きい。halo/softbody と同じ形）"""
    t = np.clip((1 - np.linalg.norm((V - r["center"]) / r["radii"], axis=1)) / .4, 0, 1); return t * t * (3 - 2 * t)


def height(V, r):
    """部位の中の高さ −1（下）〜1（上）"""
    return np.clip((V[:, 2] - r["center"][2]) / r["radii"][2], -1, 1)


def volume(skin, r):
    """部位のふくらみの体積 ml：まわりの肌を張り渡した面（ふくらみが無い時の胴）と、今の肌の間。指定があればそれを使う"""
    if "volume_ml" in r: return float(r["volume_ml"])
    from scipy.sparse.linalg import spsolve
    V, T = skin.V, skin.T; d = np.linalg.norm((V - r["center"]) / r["radii"], axis=1); axis = np.argmax(np.abs(r["center"] - skin.V[np.linalg.norm((V - r["center"]) / (2 * r["radii"]), axis=1) < 1].mean(0))) if "axis" not in r else r["axis"]; e = np.unique(np.sort(np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1), axis=0); w = 1 / np.maximum(np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1), 1e-6); n = len(V); L = coo_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr(); sg = np.sign(r["center"][0]) or 1.; I = np.flatnonzero((d < 1) & (sg * (skin.N[:, 0]) > -.2)); o = np.setdiff1d(np.arange(n), I); W = np.asarray(L.sum(1)).ravel(); A = coo_matrix((W[I], (np.arange(len(I)),) * 2), shape=(len(I),) * 2).tocsr() - L[I][:, I]; B = V.copy(); B[I] = np.stack([spsolve(A.tocsc(), L[I][:, o] @ V[o][:, x]) for x in range(3)], 1); a = lambda X: np.einsum("ij,ij->i", X[T][:, 0], np.cross(X[T][:, 1], X[T][:, 2])).sum() / 6
    return float(abs(a(V) - a(B)) * 1e6)


class System:
    """cloth: [(点, 面, "布" か "ひも")]。regions: [{center, radii, hz, volume_ml}]"""
    def __init__(s, skin, cloth, regions, fabric, stick=4000., gap=None):
        f = FABRICS[fabric] if isinstance(fabric, str) else fabric; s.skin, s.r, s.f = skin, regions, f; X, E, K, L, kind, off = [], [], [], [], [], 0
        for V, T, k in cloth: V, T = weld(V, T); e, kk, l = springs(V, T, f["sheet"] if k == "布" else f["band"], k != "布"); X.append(V); E.append(e + off); K.append(kk); L.append(l); kind.append(np.full(len(V), k == "布")); off += len(V)
        s.X0 = np.vstack(X); s.E, s.K = np.vstack(E), np.concatenate(K); s.L = np.concatenate(L) * (1 - f["snug"]); s.sheet = np.concatenate(kind); c_ = min((abs(r["center"][1]) for r in regions), default=0.); m_ = s.X0[s.E].mean(1); dr = np.abs(s.X0[s.E[:, 0]] - s.X0[s.E[:, 1]]); k_ = (abs(m_[:, 1]) < c_) & (m_[:, 0] > 0); s.L = s.L * (1 - f.get("center", 0.) * k_ * dr[:, 1] / np.maximum(dr.sum(1), 1e-9))
        # 別の部品どうし（縁と布、ひもと縁）は、縫い付けた所でつなぐ
        part = np.repeat(np.arange(len(X)), [len(x) for x in X]); J = []
        for a in range(len(X)):
            for b in range(len(X)):
                if a != b: i = np.flatnonzero(part == a); o = np.flatnonzero(part == b); d, j = cKDTree(s.X0[o]).query(s.X0[i]); k = d < .0035; J.append(np.c_[i[k], o[j[k]]])
        J = np.vstack(J) if J else np.zeros((0, 2), int); s.J = np.unique(np.sort(J, 1), axis=0) if len(J) else J; s.D = s.X0[s.J[:, 0]] - s.X0[s.J[:, 1]]; s.kj = 3e3
        s.p, s.n, i, w = skin.at(s.X0); s.h0 = ((s.X0 - s.p) * s.n).sum(1); s.near = s.h0 < .012; M = np.stack([mobility(skin.V, r) for r in regions]); hh = np.stack([height(skin.V, r) for r in regions]); M2 = np.stack([M, M * hh], 1).reshape(-1, len(skin.V)); s.M = np.stack([(m[i] * w).sum(1) for m in M2]); s.Ms = M; s.kc = 4e3
        s.stick = stick * np.where(s.near, 1., 0.) * (1 - s.M[::2].max(0)) ** 2 * (np.median(s.K * s.L) / 300 + .02) / 10      # 胸郭の上では、布が肌にとどまろうとする
        s.mass = np.array([DENSITY * volume(skin, r) * 1e-6 for r in regions]); s.kt = s.mass * (2 * np.pi * np.array([r["hz"] for r in regions])) ** 2; s.n_ = len(s.X0)
        fw = [m * m * skin.A * (skin.N[:, 0] > -.2) for m in M]; s.mode = np.array([[[1., (w_ * h_).sum() / w_.sum()], [(w_ * h_).sum() / w_.sum(), (w_ * h_ * h_).sum() / w_.sum()]] for w_, h_ in zip(fw, hh)]); s.KT = np.zeros((2 * len(regions),) * 2)
        for k in range(len(regions)): s.KT[2 * k:2 * k + 2, 2 * k:2 * k + 2] = s.kt[k] * s.mode[k]
        e = s.X0[s.E].mean(1); c0 = np.mean([r["center"][2] for r in regions]); s.L0 = np.linalg.norm(s.X0[s.E[:, 0]] - s.X0[s.E[:, 1]], axis=1); low = np.clip((c0 - e[:, 2]) / .02 + .5, 0, 1) * (e[:, 0] > np.mean([r["center"][0] for r in regions]) - .05); s.Kc = s.K * f.get("cup", 0.) * low
    def energy(s, Y, q):
        """→ エネルギー, 布の点の力の向き, 部位の勾配, 肌の押し"""
        d = Y[s.E[:, 0]] - Y[s.E[:, 1]]; l = np.linalg.norm(d, axis=1); x = np.maximum(l - s.L, 0); e = .5 * (s.K * x * x).sum(); g = np.zeros_like(Y); z = np.minimum(l - s.L0, 0); e += .5 * (s.Kc * z * z).sum(); t = ((s.K * x + s.Kc * z) / np.maximum(l, 1e-9))[:, None] * d; np.add.at(g, s.E[:, 0], t); np.add.at(g, s.E[:, 1], -t)
        if len(s.J): z = Y[s.J[:, 0]] - Y[s.J[:, 1]] - s.D; e += .5 * s.kj * (z * z).sum(); np.add.at(g, s.J[:, 0], s.kj * z); np.add.at(g, s.J[:, 1], -s.kj * z)
        u = s.M.T @ q; h = ((Y - s.p - u) * s.n).sum(1) - s.h0; c = np.where(s.near, np.maximum(-h, 0), 0); e += .5 * s.kc * (c * c).sum(); push = s.kc * c; g -= push[:, None] * s.n; gq = s.M @ (push[:, None] * s.n)
        v = Y - s.X0 - u; v = v - (v * s.n).sum(1)[:, None] * s.n;      # 面に沿う向きだけ（押す向きは当たりが受け持つ）
        e += .5 * (s.stick * (v * v).sum(1)).sum(); g += s.stick[:, None] * v; gq -= s.M @ (s.stick[:, None] * v); return e, g, gq, push
    def hess(s, Y, q, free):
        """2階の係数（縮んだばねは引かない。圧縮側の向きの項は落として、いつも下り坂になるようにする）"""
        n = s.n_; m = len(s.M); d = Y[s.E[:, 0]] - Y[s.E[:, 1]]; l = np.maximum(np.linalg.norm(d, axis=1), 1e-9); u = d / l[:, None]; on = l > s.L; I = np.eye(3); uu = u[:, :, None] * u[:, None]; B = (np.where(on, s.K, 1e-4 * s.K) + np.where(l < s.L0, s.Kc, 0))[:, None, None] * uu + (np.where(on, s.K * (1 - s.L / l), 1e-4 * s.K))[:, None, None] * (I - uu); R, C, W = [], [], []
        def put(a, b, M_): r = (3 * a[:, None, None] + np.arange(3)[None, :, None]) + 0 * M_; c = (3 * b[:, None, None] + np.arange(3)[None, None]) + 0 * M_; R.append(r.ravel()); C.append(c.ravel()); W.append(M_.ravel())
        for E, M_ in ((s.E, B), (s.J, np.repeat(s.kj * I[None], len(s.J), 0))):
            if len(E): put(E[:, 0], E[:, 0], M_); put(E[:, 1], E[:, 1], M_); put(E[:, 0], E[:, 1], -M_); put(E[:, 1], E[:, 0], -M_)
        h = ((Y - s.p - s.M.T @ q) * s.n).sum(1) - s.h0; c = np.where(s.near & (h < 0), s.kc, 0.); N = c[:, None, None] * s.n[:, :, None] * s.n[:, None] + s.stick[:, None, None] * (I - s.n[:, :, None] * s.n[:, None]) + 1e-3 * I; a = np.arange(n); put(a, a, N)
        if free:
            for k in range(m):
                z = s.M[k][:, None, None] * N; o = np.flatnonzero(s.M[k] != 0); put(o, np.full(len(o), n + k), -z[o]); put(np.full(len(o), n + k), o, -z[o])
                for b in range(m): put(np.array([n + k]), np.array([n + b]), ((s.M[k] * s.M[b])[:, None, None] * N).sum(0)[None] + s.KT[k, b] * I[None])
        z = 3 * (n + (m if free else 0)); return coo_matrix((np.concatenate(W), (np.concatenate(R).astype(int), np.concatenate(C).astype(int))), shape=(z, z)).tocsc()
    def solve(s, q=None, Y=None, tol=2e-5, most=60):
        """q を渡すと、その位置に部位を留めて布だけをつり合わせる。→ 布の点, 部位のずれ, 部位が受ける力 N, 押し"""
        from scipy.sparse.linalg import splu
        free = q is None; q = np.zeros((len(s.M), 3)) if free else np.asarray(q, float).copy(); q = q if len(q) == len(s.M) else np.stack([q, 0 * q], 1).reshape(-1, 3); Y = s.X0.copy() if Y is None else Y.copy()
        def f(Y, q):
            e, g, gq, push = s.energy(Y, q)
            if free: e += .5 * (q * (s.KT @ q)).sum(); gq = gq + s.KT @ q
            return e, g, gq
        e, g, gq = f(Y, q)
        for s.steps in range(most):
            z = np.r_[g.ravel(), gq.ravel()] if free else g.ravel()
            if np.abs(z).max() < tol: break
            d = -splu(s.hess(Y, q, free), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0., options=dict(SymmetricMode=True)).solve(z); dY = d[:3 * s.n_].reshape(-1, 3); dq = d[3 * s.n_:].reshape(-1, 3) if free else 0 * q; a = min(1., .004 / max(np.abs(dY).max(), 1e-12)); sl = z @ d
            while True:
                e1, g1, h1 = f(Y + a * dY, q + a * dq)
                if e1 <= e + 1e-4 * a * sl + 1e-15 or a < 1e-5: break
                a *= .5
            Y, q, e, g, gq = Y + a * dY, q + a * dq, e1, g1, h1
        e, g, gq, push = s.energy(Y, q); s.left = float(np.abs(g).max()); return Y, q, -gq, push


def support(skin, cloth, regions, fabric="ブラ", **kw):
    from scipy.sparse.linalg import splu
    s = System(skin, cloth, regions, fabric, **kw); Y, q, F, push = s.solve(); n = len(regions); K, K2 = np.zeros((n, 3, 3)), np.zeros((n, 6, 6)); H = s.hess(Y, q, True).tocsr(); m = 3 * s.n_; A = H[m:, :m]; C = H[m:, m:].toarray(); Q = C - A @ splu(H[:m, :m].tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0., options=dict(SymmetricMode=True)).solve(A.T.toarray())      # 布がつり合い直す分まで含めた、部位から見た硬さ
    for a in range(n): K2[a] = Q[6 * a:6 * a + 6, 6 * a:6 * a + 6] - np.kron(s.KT[2 * a:2 * a + 2, 2 * a:2 * a + 2], np.eye(3))
    K2 = (K2 + K2.transpose(0, 2, 1)) / 2; K = K2[:, :3, :3]; full, q = q, q[::2]; P = np.bincount(skin.at(Y)[2][:, 0], push, len(skin.V)); d = cKDTree(Y).query_ball_point(skin.V, .008); near = np.array([len(x) > 0 for x in d]); from scipy.sparse.csgraph import connected_components
    tr = cKDTree(skin.V); i = np.flatnonzero(near); pr = np.zeros(len(skin.V)); nb = tr.query_ball_point(skin.V[i], .012); pr[i] = [P[b].sum() / max(skin.A[b].sum(), 1e-9) for b in nb]
    R = []
    for a, r in enumerate(regions):
        w0 = 2 * np.pi * r["hz"]; k = np.linalg.eigvalsh(K[a]); tm = np.kron(s.KT[2 * a:2 * a + 2, 2 * a:2 * a + 2], np.eye(3)); S_ = np.linalg.solve(tm + K2[a], tm); R.append(dict(lower_left=round(float(S_[2, 2] - .6 * S_[5, 2]), 3), upper_left=round(float(S_[2, 2] + .6 * S_[5, 2]), 3), K2=K2[a].round(2).tolist(), mode=s.mode[a].round(4).tolist(), shift_mm=(q[a] * 1e3).round(2).tolist(), up_mm=round(float(q[a, 2] * 1e3), 2), gather_mm=round(float(-np.sign(r["center"][1]) * q[a, 1] * 1e3), 2), press_in_mm=round(float(-q[a, 0] * 1e3), 2), tissue_N_m=round(float(s.kt[a]), 1), K=K[a].round(2).tolist(), hz_up=round(float(np.sqrt((s.kt[a] + max(K[a, 2, 2], 0)) / s.mass[a]) / 2 / np.pi), 2), bounce_left=round(float(s.kt[a] / (s.kt[a] + max(K[a, 2, 2], 0))), 3), mass_kg=round(float(s.mass[a]), 3)))
    return dict(regions=R, pressure_kPa=dict(mean=round(float(pr[pr > 1e-3].mean() / 1e3), 3) if (pr > 1e-3).any() else 0., p95=round(float(np.percentile(pr[pr > 1e-3], 95) / 1e3), 3) if (pr > 1e-3).any() else 0., max=round(float(pr.max() / 1e3), 3)), residual_N=s.left, points=s.n_), s, Y, q, pr



def held(center, rotation, ticks, region, hz=120):
    """支えのある部位の遅れ。elastic.lag と同じ入出力（世界の向き, m）。向きごとに硬さが違うばねを、刻みの中の外力を一定として解く"""
    from scipy.linalg import expm
    from .elastic import settings
    omega, ratio, gain, _ = settings(region); h = region["hold"]; K = np.asarray(h["K"], float); m = float(h["mass"])
    if K.shape != (3, 3) or not np.isfinite(K).all() or not m > 0: raise ValueError("support の K は 3×3、mass は正の値です")
    g = np.array([0., 0., -G]); a = np.pad(np.diff(center, n=2, axis=0) * hz ** 2, ((1, 1), (0, 0)), mode="edge"); f = gain * (np.einsum("nji,nj->ni", rotation, g - a) - g)
    e, U = np.linalg.eigh(omega ** 2 * np.eye(3) + (K + K.T) / 2 / m); e = np.maximum(e, omega ** 2); A = np.zeros((9, 9)); A[:3, 3:6] = np.eye(3); A[3:6, :3] = -(U * e) @ U.T; A[3:6, 3:6] = -(U * (2 * ratio * np.sqrt(e))) @ U.T; A[3:6, 6:] = np.eye(3); M = expm(A / hz)[:6]; x = np.zeros(6); out = np.zeros((len(ticks), 3)); s = np.asarray(h.get("shift", (0, 0, 0)), float); out[0] = rotation[0] @ s
    for i in range(1, len(center)):
        x = M @ np.r_[x, f[i]]
        if i % ticks.step == 0: out[i // ticks.step] = rotation[i] @ (x[:3] + s)
    return out


def eased(motion, rotation, region, local=None):
    """胸専用の計算（NatuPy、服なし）の揺れに、服の支えを掛ける。motion (コマ, 点, 3) 世界の向き、rotation (コマ,3,3)。揺れの作り（柔らかさ・減り方）は変えない。
    local（部位の中の位置 −1〜1）と K2 があれば、揺れを「全体のずれ」と「上下で違うずれ」に分け、下側・上側で別々に効かせる"""
    h = region["hold"]; K = np.asarray(h["K"], float); k = float(h["tissue"]); shift = np.einsum("nij,j->ni", rotation, np.asarray(h.get("shift", (0, 0, 0)), float))[:, None]
    if K.shape != (3, 3) or not np.isfinite(K).all() or not k > 0: raise ValueError("support の K は 3×3、tissue は正の値です")
    if local is None or "K2" not in h: e, U = np.linalg.eigh((K + K.T) / 2); S = (U * (k / (k + np.maximum(e, 0)))) @ U.T; A = np.einsum("nij,jk,nlk->nil", rotation, S, rotation); return np.einsum("nij,nvj->nvi", A, motion) + shift
    K2 = np.asarray(h["K2"], float); T = k * np.kron(np.asarray(h["mode"], float), np.eye(3))
    if K2.shape != (6, 6) or not np.isfinite(K2).all() or T.shape != (6, 6): raise ValueError("support の K2 は 6×6、mode は 2×2 です")
    t, W = np.linalg.eigh(T); W = W / np.sqrt(np.maximum(t, 1e-9)); e, U = np.linalg.eigh(W.T @ (K2 + K2.T) / 2 @ W); Z = W @ U; S = Z @ np.diag(1 / (1 + np.maximum(e, 0))) @ Z.T @ T          # 服は押し返すだけ（負の硬さは使わない）
    u = np.clip((1 - np.linalg.norm(local, axis=1)) / .4, 0, 1); w = u * u * (3 - 2 * u) + 1e-9; B = np.stack([np.ones(len(local)), np.clip(local[:, 2], -1, 1)], 1); P = np.linalg.solve(B.T @ (w[:, None] * B), B.T * w)
    c = np.einsum("nji,mv,nvj->nmi", rotation, P, motion).reshape(len(motion), 6); d = (c @ (S - np.eye(6)).T).reshape(-1, 2, 3); return motion + np.einsum("nij,vm,nmj->nvi", rotation, B, d) + shift


def needles(points, faces, thin=.05):
    """針のように細い面（高さが長い辺の thin 倍未満）→ (頂の点, 長い辺の端2つ, 辺の上の割合)。points は立ち姿、faces は points の番号"""
    E = points[faces]; L = np.stack([np.linalg.norm(E[:, (i + 2) % 3] - E[:, (i + 1) % 3], axis=1) for i in range(3)], 1); k = L.argmax(1); r = np.arange(len(faces)); long = L[r, k]; area = np.linalg.norm(np.cross(E[:, 1] - E[:, 0], E[:, 2] - E[:, 0]), axis=1); q = (long > 1e-9) & (area < thin * long ** 2)
    top, a, b = (faces[r, (k + i) % 3][q] for i in range(3)); d = points[b] - points[a]; t = np.clip(((points[top] - points[a]) * d).sum(1) / (d * d).sum(1), 0, 1); u = np.unique(top, return_index=True)[1]; u = u[~(np.isin(a[u], top) | np.isin(b[u], top))]; return top[u], a[u], b[u], t[u]


def unflip(moved, points, faces):
    """針のような面は、わずかなずれで裏返る。頂の点を、長い辺の2点の間と同じだけ動かす（moved はその場で直す）"""
    top, a, b, t = needles(points, faces)
    if len(top): moved[:, top] = moved[:, a] * (1 - t)[:, None] + moved[:, b] * t[:, None]
    return len(top)


def _bare(r):
    """服の種類の名前（bra など）で決めた支えを外す。実際の服で測った支えと二重に掛けない"""
    if isinstance(r.get("chest"), dict): r["chest"] = {**r["chest"], "condition": "none"}


def thin(V, T, size=.004):
    """細かい網目と、厚みの表と裏を、4 mm の升にまとめる"""
    _, w = np.unique(np.round(np.asarray(V, float) / size).astype(np.int64), axis=0, return_inverse=True); w = w.ravel(); n = np.bincount(w); X = np.stack([np.bincount(w, np.asarray(V, float)[:, k]) / n for k in range(3)], 1); T = w[T]; T = T[(T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 2] != T[:, 0])]; return X, T[np.unique(np.sort(T, 1), axis=0, return_index=True)[1]]


def _skin(base, k, c, regions):
    """部位のまわりの肌。服に隠れて面が抜けている人物では、残っている点を胴のまわりの角度と高さで張り直す"""
    from ..move.shape import filled
    p = base.face; V, W = filled(p); V = np.asarray(V, float) * k; arm = sum((np.asarray(w, float) for n, w in W.items() if n.startswith(("UpperArm", "Forearm", "Hand", "ElbowBend"))), np.zeros(len(V))); ok = (np.abs(V - c) < [.30, .22, .24]).all(1) & (arm < .5); F = np.asarray(p.T if getattr(base, "bare", None) is None else base.bare[0]); F = F[ok[F].all(1)]; used = np.zeros(len(V), bool); used[F] = True; m = np.max([mobility(V, r) for r in regions], 0) * ok > .3
    if not m.any(): raise ValueError("部位の中に肌の点がありません。fit の位置を確認してください")
    if used[m].mean() > .97: u, j = np.unique(F, return_inverse=True); return Skin(V[u], j.reshape(-1, 3))
    from scipy.spatial import Delaunay
    X = V[ok]; X = X[np.unique(np.round(X / .005).astype(np.int64), axis=0, return_index=True)[1]]; o = np.array([c[0] - .10, 0.]); a = np.arctan2(X[:, 1], X[:, 0] - o[0]); X, a = X[abs(a) < 2.4], a[abs(a) < 2.4]; T = Delaunay(np.c_[a * .12, X[:, 2]]).simplices; e = X[T]; T = T[np.linalg.norm(e - np.roll(e, 1, 1), axis=2).max(1) < .03]; e = X[T]; n = np.cross(e[:, 1] - e[:, 0], e[:, 2] - e[:, 0]); q = e.mean(1); flip = (n[:, :2] * (q[:, :2] - o)).sum(1) < 0; T[flip] = T[flip][:, ::-1]; return Skin(X, T)


def measure(stage, regions, config):
    """人物と部位（actor.fit の結果）→ (支えを書き足した部位, 記録)。胸のように joint が UpperChest・Chest の部位だけを対象にする"""
    from ..core.coords import R_WORLD_SKEL
    from ..move.shape import filled
    from .follow import LOOSE
    if not isinstance(config, dict) or config.keys() - {"parts", "fabric", "joints", "shape"}: raise ValueError("support の項目は parts・fabric・joints・shape です")
    fabric = config.get("fabric", "ブラ"); base, rig, k = stage.base, stage.rig, stage.scale
    if isinstance(fabric, str) and fabric not in FABRICS: raise ValueError(f"素材 {fabric} はありません。使えるのは {'・'.join(FABRICS)}")
    use = [i for i, r in enumerate(regions) if r["joint"] in config.get("joints", ("UpperChest", "Chest")) and abs(r["center"][0]) > 1e-6]
    if not use: raise ValueError("支える部位がありません。fit に chest を書きます")
    R = []
    for i in use: r = regions[i]; c = np.asarray(rig.H[rig.i[r["joint"]]], float) * k + R_WORLD_SKEL @ np.asarray(r["center"], float); R.append(dict(center=c, radii=np.abs(R_WORLD_SKEL @ np.asarray(r["radii"], float)), hz=float(r.get("hz", 4.1))))
    c = np.mean([r["center"] for r in R], 0); skin = _skin(base, k, c, R)
    for r in R: r["volume_ml"] = volume(skin, r)
    parts = config.get("parts")
    if not parts:
        M = np.max([mobility(skin.V, r) for r in R], 0); Q = skin.V[M > .3]; parts = {}
        for n, p in base.parts.items():      # 部位の肌の一部でも、すぐ外（15 mm 以内）を覆っている服
            if p is base.face or LOOSE.search(n) or not any(m.visible for m in p.mats): continue
            X = np.asarray(filled(p)[0], float) * k; X = X[(np.abs(X - c) < [.28, .20, .22]).all(1)]
            if len(X) and (cKDTree(X).query(Q, distance_upper_bound=.015)[0] < .015).mean() > .08: parts[n] = "布"
        if not parts: raise ValueError("胸の近くに服が見つかりません。parts に部品の名前を書きます")
    lost = [n for n in parts if n not in base.parts]; odd = [v for v in parts.values() if v not in ("布", "ひも")]
    if lost or odd: raise ValueError(f"support.parts を確認してください：{'・'.join(lost + odd)}（値は 布 か ひも）")
    cloth = []
    for n, kind in parts.items():
        p = base.parts[n]; X = np.asarray(filled(p)[0], float) * k; T = p.T if len(X) == len(p.V) else getattr(p, "source", p).T; near = (np.abs(X - c) < [.28, .20, .22]).all(1); T = np.asarray(T)[near[np.asarray(T)].all(1)]; cloth.append((*(thin(X, T) if kind == "布" else (X, T)), kind))
    rep, s, Y, q, _ = support(skin, cloth, R, fabric); out = [dict(r) for r in regions]; B = R_WORLD_SKEL.T
    for a, i in enumerate(use): _bare(out[i]); out[i]["hold"] = dict(tissue=float(s.kt[a]), K=(B @ np.asarray(rep["regions"][a]["K"]) @ B.T).tolist(), shift=(B @ q[a] * bool(config.get("shape", False))).tolist(), mass=float(s.mass[a]), K2=(np.kron(np.eye(2), B) @ np.asarray(rep["regions"][a]["K2"]) @ np.kron(np.eye(2), B).T).tolist(), mode=rep["regions"][a]["mode"]); rep["regions"][a]["volume_ml"] = round(R[a]["volume_ml"])
    return out, dict(rep, parts=parts, fabric=fabric)


def main():
    import argparse, json
    from pathlib import Path
    from types import SimpleNamespace
    from .. import person, spec
    from ..notes import folder_of
    from .actor import fit
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument("project"); a.add_argument("--parts", nargs="*"); a.add_argument("--fabric"); a.add_argument("--write", action="store_true", help="softbody.json へ support を書く"); a = a.parse_args(); folder = Path(folder_of(a.project)); c = spec.normalize(json.loads((folder / "project.json").read_text("utf-8-sig")))["character"]; b = person.build(c, folder)[0]
    f = folder / "softbody.json"; J = json.loads(f.read_text("utf-8-sig")) if f.is_file() else {"enabled": True, "fit": {"chest": {}}}; st = SimpleNamespace(base=b, rig=b.rig, scale=c["body"]["height"] / b.height)
    cfg = dict(J.get("support") or {})
    if a.parts: cfg["parts"] = dict((x.split("=") + ["布"])[:2] for x in a.parts)
    if a.fabric: cfg["fabric"] = a.fabric
    chest = {k: v for k, v in ((J.get("fit") or {}).get("chest") or {}).items() if k != "chest"}; _, r = measure(st, fit(st, {"chest": chest}), cfg); print(json.dumps(r, ensure_ascii=False, indent=1))
    if a.write:
        t = f.with_suffix(".tmp"); t.write_text(json.dumps({**J, "support": {"parts": r["parts"], "fabric": r["fabric"]}}, ensure_ascii=False, indent=1), "utf8"); t.replace(f); print("書きました", f)


if __name__ == "__main__": main()
