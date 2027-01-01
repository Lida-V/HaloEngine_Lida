# Copyright (c) 2026 Lida
"""斜めから見た奥の頬の線を、へこみの無いひと続きの弧にする。look.json の "fair" で使う（省くと何もしない）。
角度ごとの補正を足していくと、線の差は 1mm 以内でも、小さなふくらみとへこみが交互に出て、ぼこぼこして見える。向きごとに、今の線にいちばん近い「へこみの無い線」を解いて、輪郭のそばの面だけを寄せる。
  solve(b, base, q)  補正の項目に足す。戻り値は {見る向き: [直す前のへこみ mm, 直した後, 動かした最大 mm]}
  line(b, view)      奥の頬の線（下へ測った長さ mm, 外へ mm）。試験と図でも使う
  bow(b, base, q)    下を向いた顔（上から見た顔）の、ほお〜あごの線。あごの縁の面が輪郭を作るので、列の境で細かい段が出る
  jaw(b, base, q)    口を開けた顔の輪郭（あごの脇にできる角）も同じようにならす。直しは jawOpen に入れるので、どの向き・どの表情の開いた口にも効く
見る向き (左右, 上下, 笑顔) と、直しを入れる項目は VIEWS。左右は両側を解く。上下は、上から見ると正"""
import numpy as np
from scipy.optimize import lsq_linear
from scipy.spatial import cKDTree
from ..core.geom import Tree, ss

VIEWS = (("AFXF_Design30_{s}", 30, 0, 0), ("AFXF_Design45_{s}", 45, 0, 0), ("AFXF_Design60_{s}", (52,), 0, 0), ("AFXF_Design60_{s}", 60, 0, 0), ("AFXF_SmileOblique45_{s}", 45, 0, 1), ("AFXF_LowTurn12_{s}", (31, 42), -12, 0), ("AFXF_LowTurn25_{s}", (24, 31, 42), -25, 0), ("AFXF_LowTurn40_{s}", (31, 42), -40, 0))      # 左右の角度を並べた項目は、その全部の向きで線がなめらかになるように、1つの直しを解く。52度は、45度と60度の補正が半分ずつ混ざる所（それぞれの角度だけで解くと、間にへこみが残る）
SET = dict(top=24., near=(5., 24.), even=60., most=2.5, low=1.3, stiff=.6)      # top 瞳から何 mm 下から直すか（目の下は動かさない）、near 輪郭からの奥まり mm（ここまで全部 → ここで 0）、even 曲がり方をそろえる強さ、most 動かす量の上限 mm、low 下から見た向きでの、動かす量の合計の上限 mm（いくつかの向きを1つの直しで合わせるので、動かしすぎると、あご先に傷が出る）、stiff 下を向いた顔（bow）で、面をなめらかに保つ強さ


def _mask(b, base):
    """顔の皮の三角（あごの裏・耳・首を除く）"""
    from .style import Body
    f = b.face; T = b.T(f); h = Body(base); V = b.V(f).astype(float); C = V[T].mean(1); p = np.load(h.dir / "head.npz")["tri"][Tree(h.V(h.face).astype(float), h.T(h.face)).near(C)[1]]; L = b.info["landmarks"]; keep = np.isin(b.kind(f), ("skin", "skin_plain")) & (p < 9) & (p >= 0) & (C[:, 0] > L["chin"][0] - .115)
    if "ear_L" in L: e = np.asarray(L["ear_L"], float); keep &= ~((np.linalg.norm((C - e) * [1, 0, 1], axis=1) < .034) & (np.abs(C[:, 1]) > abs(e[1]) - .012))
    return T[keep]


OPEN, WIDE = (.001, 25, 45, 60), .7      # 口を開けた輪郭を見る向き（.001 は正面）と、あごを開く強さ


def posed(b, n, view, extra=None):
    from ..film.view import mouth, weights
    yaw, pitch, smile = view; w = {k: float(np.ravel(v)[0]) for k, v in weights(yaw, pitch, smile, lips=mouth(extra or {}), frown=sum((extra or {}).get(f"mouthFrown{s}", 0.) for s in ("Left", "Right")) / 2, grit=(extra or {}).get("mouthGrit", 0.)).items()} | ({"mouthSmileLeft": 1., "mouthSmileRight": 1.} if smile else {}) | (extra or {}); have = b.keys(n); V = b.V(n).astype(float).copy()
    for k, v in w.items():
        if abs(v) > 1e-6 and k in have: V += b.key(n, k) * v
    return V


def _axes(b, view):
    a, p = np.radians(view[0]), np.radians(view[1]); d = np.array([np.cos(p) * np.cos(a), np.cos(p) * np.sin(a), np.sin(p)]); r = np.array([-np.sin(a), np.cos(a), 0.]); u = np.cross(d, r); return -np.sign(view[0]) * r, u if u[2] > 0 else -u, np.asarray(b.info["landmarks"]["eye"], float) * [1, 0, 1]


def line(b, T, view, step=1., V=None):
    """→ (下へ mm, 外へ mm, 立体の点)。奥の側の外の縁"""
    V = posed(b, b.face, view) if V is None else V; r, u, e = _axes(b, view); X, Y = (V - e) @ r * 1e3, -((V - e) @ u) * 1e3; tip = np.asarray(b.info["landmarks"]["chin"], float); i = np.argmin(np.linalg.norm(b.V(b.face) - tip, axis=1)); end = Y[i]; E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); A, B = E.T; H = np.arange(0, end - 1.5, step); out = np.full(len(H), np.nan); P = np.zeros((len(H), 3)); lo, hi = np.minimum(Y[A], Y[B]), np.maximum(Y[A], Y[B])
    for j, h in enumerate(H):
        k = np.flatnonzero((lo <= h) & (hi > h))
        if len(k): t = (h - Y[A[k]]) / (Y[B[k]] - Y[A[k]]); x = X[A[k]] * (1 - t) + X[B[k]] * t; m = np.argmax(x); out[j] = x[m]; P[j] = V[A[k[m]]] * (1 - t[m]) + V[B[k[m]]] * t[m]
    return H, out, P


DOWN = (("AFXF_High25", ((0, 12), (0, 25), (0, 38)), True), ("AFXF_HighOblique25_{s}", ((22, 13), (22, 26), (30, 13), (30, 26), (38, 13), (38, 26), (47, 13), (47, 26), (24, 36), (32, 36), (40, 36)), False))      # 下を向いた顔で直す項目と、見る向き (左右, 上下)。True は左右をいっしょに解く。補正の強さは25度で止まるが、線を作る面は、もっと深く下を向くと入れ替わるので、36度も見る


def _edge(b, T, view, V):
    """line と同じ線を、辺の両端の点と割合で返す：(下へ mm, 外へ mm, 立体の点, 点 A, 点 B, 割合)"""
    r, u, e = _axes(b, view); X, Y = (V - e) @ r * 1e3, -((V - e) @ u) * 1e3; tip = np.asarray(b.info["landmarks"]["chin"], float); end = Y[np.argmin(np.linalg.norm(b.V(b.face) - tip, axis=1))]; E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); A, B = E.T; H = np.arange(0, end - .8, .8); n = len(H); lo, hi = np.minimum(Y[A], Y[B]), np.maximum(Y[A], Y[B]); x, i, j, w = np.full(n, np.nan), np.zeros(n, int), np.zeros(n, int), np.zeros(n)
    for m, h in enumerate(H):
        k = np.flatnonzero((lo <= h) & (hi > h))
        if len(k): t = (h - Y[A[k]]) / (Y[B[k]] - Y[A[k]]); v = X[A[k]] * (1 - t) + X[B[k]] * t; c = v.argmax(); x[m], i[m], j[m], w[m] = v[c], A[k[c]], B[k[c]], t[c]
    return H, x, V[i] * (1 - w)[:, None] + V[j] * w[:, None], i, j, w


def wave(H, X, wide=7):
    """線の細かい波 mm：前後 wide 点のなめらかな曲線からのずれの、最大"""
    if len(X) < 2 * wide + 3: return 0.
    t = np.arange(-wide, wide + 1); A = np.stack([t ** 0, t, t ** 2], 1); K = np.linalg.pinv(A)[0]; return float(np.abs(np.convolve(X, K[::-1], "valid") - X[wide:-wide]).max())


def bow(b, base, q=None, rounds=5):
    """下を向いた顔の輪郭を、面ごとなめらかに動かしてならす。輪郭の点を1つずつ寄せると、強く直すほど面に傷が出るので、「輪郭が目標の線に乗る」「面の動きがなめらか」の2つを、網目全体の連立方程式で同時に解く。→ {向き: [直す前の細かい波 mm, 直した後]}"""
    from scipy.sparse import coo_matrix, diags, vstack
    from scipy.sparse.linalg import splu
    from ..film.view import weights
    q = SET | (q or {}); T = _mask(b, base); f = b.face; V0 = b.V(f).astype(float); L = {k: np.asarray(v, float) for k, v in b.info["landmarks"].items()}; _, node = np.unique(np.round(V0, 6), axis=0, return_inverse=True); node = node.ravel(); m = node.max() + 1; first = np.zeros(m, int); first[node] = np.arange(len(V0)); C = V0[first]; use = np.zeros(m, bool); use[node[T.ravel()]] = True; use &= (C[:, 2] < L["eye"][2] - .016) & (np.linalg.norm((C - L["mouth"]) * [.4, 1, 1.4], axis=1) > .017) & (C[:, 2] > L["chin"][2] - .020); idx = np.full(m, -1); idx[use] = np.arange(use.sum()); n = use.sum(); E = node[np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])]; E = np.unique(np.sort(E, 1), axis=0); W = coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(m, m)).tocsr(); deg = np.maximum(np.asarray(W.sum(1)).ravel(), 1); Lap = (diags(np.ones(m)) - diags(1 / deg) @ W).tocsr()[:, use]; K = (Lap.T @ Lap) * q["stiff"] + diags(np.full(n, .004)); rep = {}; others = [k for k in b.names if k != f and k.startswith(("Cheek", "Jaw"))]
    for name, pairs, both in DOWN:
        for tag, sg in (("LR", 1),) if both else (("L", 1), ("R", -1)):
            key = name.format(s=tag); views = [((y or .001) * g, p, 0) for y, p in pairs for g in ((1, -1) if both else (sg,))]; amp = {v: float(np.ravel(weights(*v)[key])[0]) for v in views}; base_ = {v: posed(b, f, v) for v in views}; D = np.zeros((m, 3)); before, after = {}, {}
            for z in range(rounds + 1):
                rows, rhs = [], []
                for v in views:
                    a = amp[v]; r, u, e = _axes(b, v); H, X, P, i, j, w = _edge(b, T, v, base_[v] + D[node] * a); on = part(b, H, X, P, q["top"]); k = np.flatnonzero(on)
                    if len(k) < 16 or a < .15: continue
                    (before if z == 0 else after)[v] = max(wave(H[k], X[k]), dent(H[k], X[k]))
                    if z == rounds: continue
                    go = np.clip(smooth(H[k], X[k], q["even"]) - X[k], -q["most"], q["most"]); c = np.arange(len(k)); s_ = np.sqrt(.5); A = 0
                    for ax in range(3): A = A + coo_matrix((np.r_[(1 - w[k]) * r[ax] * a, w[k] * r[ax] * a] * s_, (np.r_[c, c], np.r_[node[i[k]] + ax * m, node[j[k]] + ax * m])), shape=(len(k), 3 * m)).tocsr()
                    rows.append(A); rhs.append((go + (A @ D.T.ravel()) * 1e3 / s_) * s_)
                if z == rounds or not rows: break
                A = vstack(rows).tocsc()[:, np.concatenate([np.flatnonzero(use) + ax * m for ax in range(3)])]; M = diags(np.zeros(3 * n)).tolil(); from scipy.sparse import block_diag; M = (block_diag([K] * 3) + A.T @ A).tocsc(); x = splu(M).solve(A.T @ np.concatenate(rhs)); D = np.zeros((m, 3)); D[use] = x.reshape(3, n).T / 1e3
            b.put(f, None, {key: (b.key(f, key) if key in b.keys(f) else 0) + D[node]}); d, i = cKDTree(C).query(np.concatenate([b.V(k) for k in others]) if others else C[:1], k=4); w = 1 / np.maximum(d, 1e-6); G = (D[i] * (w / w.sum(1, keepdims=True))[..., None]).sum(1); o = 0
            for k in others: c = len(b.V(k)); b.put(k, None, {key: (b.key(k, key) if key in b.keys(k) else 0) + G[o:o + c]}); o += c
            for v in before: rep[f"{round(v[0])}/{v[1]}" + ("左" if both and v[0] > 0 else "右" if both else "")] = [round(before[v], 2), round(after.get(v, before[v]), 2)]
            rep[f"{key} の動き mm"] = round(float(np.linalg.norm(D, axis=1).max() * 1e3), 2)
    return rep


def _by(P, W):
    """輪郭の点 P から立体で離れた点（重なって見えるだけの首など）を動かさない重み"""
    return 1 - ss(.018, .032, cKDTree(P).query(W)[0])


def smooth(H, X, even, hold=6.):
    """いちばん近い、へこみの無い線（曲がりの向きが変わらない線）"""
    n = len(H); s = H - H[0]; J = np.arange(2., s[-1] - 1, 2.5); A = np.c_[np.ones(n), s, -np.clip(s[:, None] - J, 0, None)]; w = np.ones(n); w[:3] = w[-3:] = hold; m = len(J); R = np.zeros((m - 2, m + 2)); i = np.arange(m - 2); R[i, i + 2], R[i, i + 3], R[i, i + 4] = 1, -2, 1; r = lsq_linear(np.r_[A * w[:, None], R * even], np.r_[X * w, np.zeros(m - 2)], bounds=(np.r_[-np.inf, -np.inf, np.zeros(m)], np.inf)); return A @ r.x


def part(b, H, X, P, top):
    """直す範囲：目の下から、鼻・口が縁に出ている所より下だけ"""
    c = np.abs(P[:, 1]) * 1e3; nose = np.asarray(b.info["landmarks"]["nose"], float); on = np.isfinite(X) & (H >= top); mid = on & (c < 11) & (P[:, 0] > nose[0] - .030) & (H < H[-1] - 24); return on & (H > (H[mid].max() + 4 if mid.any() else 0))


def dent(H, X):
    """へこみの深さ mm：線の両側を結んだまっすぐな線より、内へ入った量の最大（長さ 14mm の窓）"""
    d = 0.
    for i in range(len(H)):
        j = np.searchsorted(H, H[i] + 14.)
        if j < len(H): t = (H[i:j + 1] - H[i]) / (H[j] - H[i]); d = max(d, float((X[i] * (1 - t) + X[j] * t - X[i:j + 1]).max()))
    return d


def jaw(b, base, q=None, rounds=2):
    q = SET | (q or {}); T = _mask(b, base); f = b.face; R = {}; names = [f] + [n for n in b.names if n != f and n.startswith(("Cheek", "Jaw"))]; w0 = {"jawOpen": WIDE}; old = {n: b.key(n, "jawOpen") if "jawOpen" in b.keys(n) else np.zeros_like(b.V(n), float) for n in names}; add = {n: np.zeros_like(b.V(n), float) for n in names}
    pose = lambda n, v: posed(b, n, (v, 0, 0), w0) + add[n] * WIDE; first = {}
    for z in range(rounds):
        for a in OPEN:
            for sg in (1, -1):
                view = (a * sg, 0, 0); V = pose(f, view[0]); r, u, e = _axes(b, view); H, X, P = line(b, T, view, V=V); on = part(b, H, X, P, q["top"]); h, x = H[on], X[on]
                if len(h) < 16: continue
                k = f"{round(view[0])}{'L' if sg > 0 else 'R'}"; first.setdefault(k, round(bend(h, x), 1)); go = np.clip(smooth(h, x, q["even"]) - x, -q["most"], q["most"])
                for n in names: W = pose(n, view[0]); y = -((W - e) @ u) * 1e3; gap = np.interp(y, H[np.isfinite(X)], X[np.isfinite(X)]) - (W - e) @ r * 1e3; w = (1 - ss(*q["near"], np.abs(gap))) * _by(P[np.isfinite(X)], W) * ss(h[0] - 1, h[0] + 6, y) * (1 - ss(h[-1] - 3, h[-1] + 3, y)); add[n] += (np.interp(y, h, go) * w)[:, None] * r / 1e3 / WIDE
    for a in OPEN:
        for sg in (1, -1): view = (a * sg, 0, 0); H, X, P = line(b, T, view, V=pose(f, view[0])); on = part(b, H, X, P, q["top"]); k = f"{round(view[0])}{'L' if sg > 0 else 'R'}"; R[k] = [first.get(k), round(bend(H[on], X[on]), 1)]
    for n in names:
        if np.abs(add[n]).max() > 1e-6: b.put(n, None, {"jawOpen": old[n] + add[n]})
    return R | {"動かした最大 mm": round(float(np.linalg.norm(add[f], axis=1).max() * 1e3), 2)}


def bend(H, X, wide=6):
    """線の角のきつさ：前後 wide mm の向きの差（度）の最大"""
    if len(H) < 2 * wide + 2: return 0.
    a = np.degrees(np.arctan((X[wide:] - X[:-wide]) / (H[wide:] - H[:-wide]))); return float(np.abs(a[wide:] - a[:-wide]).max())


EYE = {30: ((24, 0), (18, .4), (14, .8), (10, 1.4), (6, 2.3), (2, 3.7)), 45: ((24, 0), (18, .2), (14, .4), (10, .9), (6, 1.7), (2, 3.)), 53: ((24, 0), (18, .1), (14, .2), (10, .5), (6, 1.), (2, 2.))}      # 奥の目じり〜ほおの線：(瞳から下へ mm, 24mm 下より外へ mm)。ほおから上へ、内側に反りながら目じりへ開く
UP = .85      # 25度以上見上げたとき、寄せた分を戻す割合
TAIL, REACH, LID = 9., (2., 18.), .7      # 瞳より何 mm 上で動かす量を 0 にするか、輪郭からの奥まり mm（ここまで全部 → ここで 0）、上まぶたの量を決める高さ（0 開いたとき 〜 1 閉じたとき）


def eye(b, base, q=None, rounds=3):      # rounds=0 は測るだけ
    """奥の目じりからほおへの線。奥の目を手前へ回す補正（makeup.far_eye）は、目の下の肌まで外へ押し出し、目の高さだけがふくらむ。画面の中で、輪郭に近いほど大きく、肌・目・まつ毛を一緒に内へ寄せる（目と肌の重なりは変わらない）。
    形は look.json の "fair": {"eye": {"45": [[24, 0], …]}} で替えられる。戻り値は {見る向き: [ふくらみ mm 前, 後]}"""
    from scipy.interpolate import PchipInterpolator as Pc
    G = {int(a): v for a, v in ((q or {}).get("eye") or EYE).items()}; T = _mask(b, base); f = b.face; names = [n for n in b.names if not n.startswith(("Mouth", "Lip", "Teeth", "Tongue", "Ear", "Jaw", "Nose."))]; ball = [n for k in ("iris", "cornea", "glint") for sd in "LR" for n in b.find(k, sd) if n in names]; R = {}; done = dict(L={}, R={})
    from ..film.view import weights
    for yaw in sorted(G):
        P = np.array(sorted(map(tuple, G[yaw])), float); want = Pc(P[:, 0], P[:, 1]); lo, hi = P[0, 0], P[-1, 0]; name = f"AFXF_Design{30 if yaw <= 30 else 45 if yaw <= 45 else 60}_"
        for tag, sg in (("L", 1), ("R", -1)):
            v = (yaw * sg, 0, 0); k = name + tag; a = float(np.ravel(weights(*v)[k])[0]); r, u, e = _axes(b, v); D = {n: np.zeros_like(b.V(n), float) for n in names}; pose = {n: posed(b, n, v) for n in names}; low = {n: LID * np.maximum(-np.mean([b.key(n, x) @ u * 1e3 if x in b.keys(n) else np.zeros(len(b.V(n))) for x in (f"eyeBlink{sd_}", f"eyeBlinkSmile{sd_}")], 0), 0) for sd_ in ["Left" if -yaw * sg > 0 else "Right"] for n in names}      # 上まぶたとまつ毛は、閉じたときの高さへ寄せて量を決める。開いた高さだけで決めると、閉じたとき下の肌とずれて、目じりに小さな輪が出る
            for z in range(rounds + 1):
                H, X = _side(T, pose[f] + D[f] * a, r, u, e, np.arange(-TAIL, hi + 1, 1.)); on = np.isfinite(X) & (H >= lo); top = np.maximum.accumulate(np.where(on, X, -1e3)[::-1])[::-1]; on &= X >= top - .3      # 目の開いた所では、肌の縁が内へ飛ぶ。そこは輪郭と読まない
                X = np.interp(H, H[on], X[on]); go = np.where(on, want(np.clip(H, lo, hi)) + X[-1] - X, 0.); bulge = float((-go[on]).max()); R.setdefault(f"{yaw}{tag}", [round(bulge, 2), 0.])[1] = round(bulge, 2)
                if z == rounds: break
                m = len(H); K = np.zeros((m - 2, m)); i = np.arange(m - 2); K[i, i], K[i, i + 1], K[i, i + 2] = 1, -2, 1; E_ = np.zeros((4, m)); E_[0, 0] = E_[1, -1] = 30; E_[2, :2], E_[3, -2:] = (-30, 30), (-30, 30); go = np.minimum(np.linalg.lstsq(np.r_[np.diag(on.astype(float)), K * 4, E_], np.r_[np.minimum(go, 0), np.zeros(m + 2)], rcond=None)[0], 0)      # 上下になめらかに。両端は 0
                pull = lambda x, y, go_, X_: go_ * (1 - ss(*REACH, X_ - x))
                for n in names:
                    W = pose[n] + D[n] * a; x, y = (W - e) @ r * 1e3, -((W - e) @ u) * 1e3; side = ss(.006, .016, -np.sign(yaw * sg) * W[:, 1])
                    if n in ball:      # 瞳は、傾かないように、どの高さも同じ量だけずらして細くする
                        if side.max() < .5: continue
                        h = np.linspace(y.min(), y.max(), 9); go_, X_ = np.interp(h, H, go).mean(), np.interp(h, H, X).mean(); t = np.linspace(x.min(), x.max(), 9); D[n] += np.polyval(np.polyfit(t, pull(t, 0, go_, X_), 1), x)[:, None] * r / 1e3 / a
                    else: t = y + low[n]; D[n] += (pull(x, y, np.interp(t, H, go), np.interp(y, H, X)) * side * ((t > -TAIL) & (t < hi)))[:, None] * r / 1e3 / a
            white = b.find("sclera", "L" if -yaw * sg > 0 else "R")
            for n in ball if white else ():      # ずらした瞳を、白目の面の上へ載せ直す（見る向きに沿って前後だけ動かすので、絵は変わらない）。少し先の角度でも沈まないように、2つの向きで多いほうを取る
                if np.abs(D[n]).max() < 1e-6: continue
                w = white[0]; best = None
                for more in (0, 9):
                    v_ = ((yaw + more) * sg, 0, 0); a_ = float(np.ravel(weights(*v_)[k])[0]); r_, u_, _ = _axes(b, v_); d = np.cross(r_, u_); d = d if d[0] > 0 else -d; W0, S0 = posed(b, n, v_), posed(b, w, v_); W1, S1 = W0 + D[n] * a_, S0 + D[w] * a_; T_ = b.T(w); top = lambda V, W: Tree(V, T_).ray(W + d * .03, np.broadcast_to(-d, W.shape))[0] - .03; g = top(S0, W0) - top(S1, W1); on = np.isfinite(g) & (np.abs(g) < .006)
                    if on.sum() > 12: c = W1 - W1.mean(0); q_ = np.c_[np.ones(len(c)), c @ r_ * 100, c @ u_ * 100]; q_ = np.c_[q_, q_[:, 1:] ** 2, q_[:, 1] * q_[:, 2]]; z_ = q_ @ np.linalg.lstsq(q_[on], g[on], rcond=None)[0]; g = (z_ + np.clip(np.percentile((g - z_)[on], 98), 0, .0008)) / a_; best = (g, d) if best is None else (np.maximum(best[0], g), d)
                if best: D[n] += best[0][:, None] * best[1]
            for n in names:
                if np.abs(D[n]).max() > 1e-6: b.put(n, None, {k: (b.key(n, k) if k in b.keys(n) else 0) + D[n]}); part_ = float(np.ravel(weights(36 * sg, 0)[k])[0]); done[tag][n] = done[tag].get(n, 0) + D[n] * part_
    for tag, L in done.items():      # 大きく見上げると、輪郭を作る面が替わり、ふくらみは出ない。同じだけ寄せると、ほおの線がへこむので、その分を戻す。12度まではそのまま効かせる
        for n, M_ in L.items(): b.put(n, None, {k: (b.key(n, k) if k in b.keys(n) else 0) + M_ * g for k, g in ((f"AFXF_LowTurn12_{tag}", UP * 12 / 25), (f"AFXF_LowTurn25_{tag}", -UP), (f"AFXF_LowTurn40_{tag}", -UP))})
    return R


def _side(T, V, r, u, e, H):
    """高さごとの、奥の側の外の縁（mm）。目の高さも測る"""
    X, Y = (V - e) @ r * 1e3, -((V - e) @ u) * 1e3; A, B = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]).T; o = np.full(len(H), np.nan); lo, hi = np.minimum(Y[A], Y[B]), np.maximum(Y[A], Y[B])
    for j, h in enumerate(H):
        k = np.flatnonzero((lo <= h) & (hi > h))
        if len(k): t = (h - Y[A[k]]) / (Y[B[k]] - Y[A[k]]); o[j] = (X[A[k]] * (1 - t) + X[B[k]] * t).max()
    return H, o


def solve(b, base, q=None, rounds=3):
    from ..film.view import weights
    q = SET | (q or {}); T = _mask(b, base); f = b.face; R = {}; names = [f] + [n for n in b.names if n != f and n.startswith(("Mouth", "Lip", "Cheek", "Teeth", "Tongue"))]
    for name, yaws, pitch, smile in VIEWS:
        many = isinstance(yaws, tuple); yaws = yaws if many else (yaws,)
        for tag, sg in (("L", 1), ("R", -1)):
            k = name.format(s=tag); D = {n: np.zeros_like(b.V(n), float) for n in names}; views = [(y * sg, pitch, smile) for y in yaws]; pose = {v: {n: posed(b, n, v) for n in names} for v in views}; on_ = {v: float(np.ravel(weights(*v)[k])[0]) if many else 1. for v in views}; first, last = {}, {}
            for z in range(rounds + 4 * many):
                for v in views:
                    r, u, e = _axes(b, v); a = on_[v]; H, X, P = line(b, T, v, V=pose[v][f] + D[f] * a); m = part(b, H, X, P, q["top"]); h, x = H[m], X[m]
                    if len(h) < 16 or a < .2: continue
                    first.setdefault(v, dent(h, x)); go = np.clip(smooth(h, x, q["even"]) - x, -q["most"], q["most"]) * (.5 if many else 1.); ok = np.isfinite(X); tail = 14. if many else 5.
                    for n in names: W = pose[v][n] + D[n] * a; y = -((W - e) @ u) * 1e3; gap = np.interp(y, H[ok], X[ok]) - (W - e) @ r * 1e3; w = (1 - ss(*q["near"], np.abs(gap))) * _by(P[ok], W) * ss(h[0] - (5 if many else 1), h[0] + (2 if many else 6), y) * (1 - ss(h[-1] - tail, h[-1] - tail + 8, y)); D[n] = D[n] + (np.interp(y, h, go) * w)[:, None] * r / 1e3 / a; g_ = np.linalg.norm(D[n], axis=1) * 1e3; D[n] *= np.minimum(1, q["low"] / np.maximum(g_, 1e-6))[:, None] if many else 1.
            for v in first: H, X, P = line(b, T, v, V=pose[v][f] + D[f] * on_[v]); m = part(b, H, X, P, q["top"]); last[v] = dent(H[m], X[m])
            if first: j = max(last, key=last.get); R[f"{j[0]}/{pitch}{'笑' if smile else ''}"] = [round(max(first.values()), 2), round(last[j], 2), round(float(np.linalg.norm(D[f], axis=1).max() * 1e3), 2)]
            for n in names:
                if np.abs(D[n]).max() > 1e-6: b.put(n, None, {k: (b.key(n, k) if k in b.keys(n) else 0) + D[n]})
    return R
