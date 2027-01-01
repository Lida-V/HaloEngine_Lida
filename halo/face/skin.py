# Copyright (c) 2026 Lida
"""設定画の外形・横顔・面の向きから、頭の面を1枚のなめらかな面として解く（網目に頼らない）。
    S = Skin(views, C, prof, axis, extra)      extra: [(必ず通る点 (n,3), 重さ)]（あごの線など）、fine: [(点, 角度, 割合)] そのまわりだけ、なめらかさを弱める（鼻・口）  views: [(向き yaw 度, 重さ, 外形の点 (n,2) 右・上 m, 外向き (n,2), 法線 (h,w,3) 骨格の座標, 使える所, 画素へ直す関数, 省略可：場所ごとの重さ)]、C: 頭の中の中心、prof: 真横の横顔の点 (n,2) 前後・高さ m
    S.V, S.T                      面（左右とも）。S.at(X) は、点 X を中心からの向きのまま面へ載せる
面は、中心からの距離 r の対数を、本人の左半分の経度 0〜180・緯度の1度刻みで持つ。面の向きが分かると、対数の傾きがそのまま決まるので、連立一次方程式で1回に解ける。"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from ..core.geom import Tree, unit


class Skin:
    def __init__(s, views, C, prof, axis, extra=(), r0=None, step=1., low=-78., rounds=5, smooth=1., line=3.5, bend=2., fine=(), start=0, anchor=0., pin=6.):
        s.C = np.asarray(C, float); s.step = step; lo = np.arange(0, 180 + step / 2, step); la = np.arange(low, 90 - step / 2, step); s.lo, s.la = lo, la; n, m = s.n, s.m = len(lo), len(la); A, B = np.radians(np.meshgrid(lo, la, indexing="ij")); s.d = np.stack([np.cos(B) * np.cos(A), np.cos(B) * np.sin(A), np.sin(B)], -1); s.ea = np.stack([-np.sin(A), np.cos(A), 0 * A], -1); s.eb = np.stack([-np.sin(B) * np.cos(A), -np.sin(B) * np.sin(A), np.cos(B)], -1); s.cb = np.maximum(np.cos(B), .05); N = n * m; h = np.radians(step); id_ = np.arange(N).reshape(n, m)
        # なめらかさ：経度・緯度の2階の差（極のそばは経度の幅で割る）。0度と180度は左右対称で折り返す
        up, dn = np.minimum(np.arange(n) + 1, n - 1), np.maximum(np.arange(n) - 1, 0); up[-1], dn[0] = n - 2, 1; k = id_.ravel(); I = np.repeat(np.arange(n), m); J = np.tile(np.arange(m), n); one = np.ones(N); c = s.cb.ravel(); L1 = sp.csr_matrix((np.r_[one, one, -2 * one], (np.r_[k, k, k], np.r_[id_[up[I], J], id_[dn[I], J], k])), (N, N)); q = np.flatnonzero((J > 0) & (J < m - 1)); L2 = sp.csr_matrix((np.r_[np.ones(len(q)), np.ones(len(q)), -2 * np.ones(len(q))], (np.r_[q, q, q], np.r_[k[q] + 1, k[q] - 1, k[q]])), (N, N)); t = np.tan(np.radians(la))[J]; Db = sp.csr_matrix((np.r_[np.ones(len(q)), -np.ones(len(q))] * .5, (np.r_[q, q], np.r_[k[q] + 1, k[q] - 1])), (N, N))
        Lp = sp.diags(1 / c ** 2) @ L1 + L2 - sp.diags(t * h) @ Db; a = c; sw = np.ones(N)
        for p, rad, v in fine: u = np.asarray(p) - s.C; u /= np.linalg.norm(u); ang = np.degrees(np.arccos(np.clip(s.d.reshape(-1, 3) @ u, -1, 1))); sw = np.minimum(sw, v + (1 - v) * np.clip((ang - rad) / (rad * .8), 0, 1) ** 2)
        s.K = (Lp.T @ sp.diags(a * sw) @ Lp) * smooth + sp.diags(np.full(N, 1e-5)); s.g = np.full(N, np.log(.11)) if r0 is None else np.log(r0(s.d.reshape(-1, 3))); s.h, s.id = h, id_; s.g0 = s.g.copy(); s.anchor = anchor; s.log = []; s.views, s.axis = views, axis
        P = np.c_[prof[:, 0] - s.C[0], np.zeros(len(prof)), prof[:, 1] - s.C[2]]; r = np.linalg.norm(P, axis=1); lat = np.degrees(np.arcsin(P[:, 2] / r)); fr = P[:, 0] > 0; s.pins = [(0. if f else 180., b, np.log(v), pin) for f, b, v in zip(fr, lat, r) if low + 1 < b < 88]
        for q, w in extra: e = np.asarray(q) - s.C; r = np.linalg.norm(e, axis=1); s.pins += [(float(np.degrees(np.arctan2(abs(a[1]), a[0]))), float(np.degrees(np.arcsin(a[2] / b))), float(np.log(b)), w) for a, b in zip(e, r)]
        s.line, s.w_bend = line, bend
        for it in range(start, start + rounds): s.step_(it)
        s.mesh()

    @classmethod
    def kept(cls, tag, views, *a, **k):
        """同じ入力で前に解いた面があれば、読むだけにする（1回 約9秒 → 約1秒）。入力の数値の全部と、このファイルと、tag（呼ぶ側の決まり）が同じ時だけ使う"""
        import hashlib, pickle
        from pathlib import Path
        from ..core.geom import ROOT
        h = hashlib.sha256(Path(__file__).read_bytes() + tag.encode()); f = lambda v: [f(x) for x in v] if isinstance(v, (list, tuple)) else h.update(v.tobytes() + str(v.shape).encode()) if isinstance(v, np.ndarray) else None if callable(v) else h.update(repr(v).encode()); f(list(views)); f(list(a)); f(sorted((n, v) for n, v in k.items())); r0 = k.get("r0"); d = ROOT / "work/cache"; d.mkdir(parents=True, exist_ok=True)
        if r0 is not None: h.update(np.asarray(r0(np.eye(3)[[0, 1, 2, 0]] * [[1], [1], [1], [-1]])).tobytes())
        p = d / f"face_skin_{h.hexdigest()[:20]}.npz"
        if p.is_file():
            z = np.load(p); s = cls(views, *a, **{**k, "rounds": 0}); s.g, s.log, s.sure = z["g"], z["log"].tolist(), z["sure"]; s.mesh(); return s
        s = cls(views, *a, **k); t = p.with_suffix(f".{id(s)}.npz"); np.savez(t, g=s.g, log=s.log, sure=s.sure); t.replace(p); old = sorted(d.glob("face_skin_*.npz"), key=lambda q: -q.stat().st_mtime)[24:]; [q.unlink(missing_ok=True) for q in old]; return s

    def P(s): return s.C + s.d.reshape(-1, 3) * np.exp(s.g)[:, None]
    def bil(s, lon, lat):
        """経度・緯度 → 4点の番号と重み"""
        u = np.clip(np.asarray(lon) / s.step, 0, s.n - 1.001); v = np.clip((np.asarray(lat) - s.la[0]) / s.step, 0, s.m - 1.001); i, j = u.astype(int), v.astype(int); a, b = u - i, v - j; return np.stack([s.id[i, j], s.id[i + 1, j], s.id[i, j + 1], s.id[i + 1, j + 1]], -1), np.stack([(1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b], -1)

    def step_(s, it):
        N = s.n * s.m; P = s.P(); d = s.d.reshape(-1, 3); g = s.g.reshape(s.n, s.m); ga = np.gradient(np.pad(g, ((1, 1), (0, 0)), "reflect"), s.h, axis=0)[1:-1]; gb = np.gradient(g, s.h, axis=1); nn = unit(s.d - (ga / s.cb)[..., None] * s.ea - gb[..., None] * s.eb).reshape(-1, 3); lim = [.06, .03, .015, .012][min(it, 3)]
        rows, rhs, wt = [], [], []; er = []
        o, w = np.zeros((N, 3)), np.zeros(N); T = s.tris(); tree = Tree(np.r_[P, P * [1, -1, 1]], np.r_[T, T[:, ::-1] + N])
        for yaw, wv, L, D2, bend, ok, px, *zone in s.views:
            q = np.radians(yaw); r, v = np.array([np.sin(q), np.cos(q), 0]), np.array([np.cos(q), -np.sin(q), 0])
            for f in (1, -1):
                M = np.array([1., f, 1.]); X = P * M - s.axis; U = np.c_[X @ r, P[:, 2]]
                for p, m in zip(L, D2):      # 外形：線に直角な向きの、いちばん外の点を線へ
                    e = U - p; k = np.flatnonzero(np.abs(e @ np.array([-m[1], m[0]])) < .0022)
                    if not len(k): continue
                    b = e[k] @ m; j = b.argmax(); i = k[j]
                    if abs(b[j]) > lim: continue
                    D = (r * m[0] + np.array([0, 0, 1.]) * m[1]) * M; c = d[i] @ D
                    if c < .25: continue
                    rows.append(([i], [1.])); rhs.append(np.log(max(((P[i] - s.C) @ D - b[j]) / c, .02))); wt.append(s.line * wv * c); er.append(abs(b[j]))
                if it == 0: continue
                Nw = nn * M; c = Nw @ v; x, y = px(X @ r, P[:, 2]); k = np.flatnonzero((c > .35) & (x >= 0) & (x < ok.shape[1]) & (y >= 0) & (y < ok.shape[0])); k = k[ok[y[k], x[k]]]; z, _ = tree.ray(P[k] * M + Nw[k] * .001 + v * .001, np.broadcast_to(v, (len(k), 3))); k = k[~np.isfinite(z)]; e = (c[k] - .3) ** 2 * 2 * (zone[0](P[k]) if zone else 1.); o[k] += e[:, None] * bend[y[k], x[k]] * M; w[k] += e
        G = s.K + sp.diags(np.full(N, s.anchor)); b = 1e-5 * s.g + s.anchor * s.g0
        if w.any():      # 面の向き → 対数の傾き
            nb = unit(o); c = (nb * d).sum(1); k = np.flatnonzero((w > .3) & (c > .25)); W = np.clip(w / 1.5, 0, 1) * np.sqrt(s.cb.ravel()); sa = -(nb * s.ea.reshape(-1, 3)).sum(1) / np.maximum(c, .25) * s.cb.ravel(); sb = -(nb * s.eb.reshape(-1, 3)).sum(1) / np.maximum(c, .25); I, J = k // s.m, k % s.m
            for (di, dj), sl in (((1, 0), sa), ((0, 1), sb)):
                q = (I + di < s.n) & (J + dj < s.m); a = k[q]; b_ = s.id[I[q] + di, J[q] + dj]; u = W[a] > 0; both = (w[b_] > .3) & (c[b_] > .25); a, b_ = a[both], b_[both]; val = (sl[a] + sl[b_]) / 2 * s.h; we = np.minimum(W[a], W[b_]) * (1 / s.cb.ravel()[a] if di else 1.); e = np.arange(len(a)); H = sp.csr_matrix((np.r_[-we, we], (np.r_[e, e], np.r_[a, b_])), (len(a), N)); G = G + H.T @ H * s.w_bend; b = b + H.T @ (we * val) * s.w_bend
        lon, lat, val, we = (np.array(z) for z in zip(*s.pins)); I, Wp = s.bil(lon, lat); e = np.arange(len(lon)); M1 = sp.csr_matrix(((Wp * we[:, None]).ravel(), (np.repeat(e, 4), I.ravel())), (len(e), N)); G = G + M1.T @ M1 * .02; b = b + M1.T @ (val * we) * .02
        if rows: i = np.array([r[0][0] for r in rows]); we = np.array(wt); M2 = sp.csr_matrix((we, (np.arange(len(i)), i)), (len(i), N)); G = G + M2.T @ M2 * .02; b = b + M2.T @ (np.array(rhs) * we) * .02
        s.g = splu(G.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0, options=dict(SymmetricMode=True)).solve(np.asarray(b).ravel()); s.log.append(round(float(np.mean(er)) * 1000, 2) if er else 0.); s.sure = w.reshape(s.n, s.m)

    def tris(s): a, b, c, d = s.id[:-1, :-1].ravel(), s.id[1:, :-1].ravel(), s.id[1:, 1:].ravel(), s.id[:-1, 1:].ravel(); return np.r_[np.c_[a, b, c], np.c_[a, c, d]].astype(np.int32)
    def mesh(s): P = s.P(); T = s.tris(); N = len(P); top = np.arange(s.n) * s.m + s.m - 1; c = 2 * N; f = np.c_[top[:-1], top[1:], np.full(s.n - 1, c)]; g = np.c_[top[1:] + N, top[:-1] + N, np.full(s.n - 1, c)]; s.V = np.r_[P, P * [1, -1, 1], [s.C + [0, 0, float(np.exp(s.g[top].mean()))]]]; s.T = np.r_[T, T[:, ::-1] + N, f, g].astype(np.int32); s.tree = Tree(s.V.copy(), s.T)
    def at(s, X): X = np.asarray(X, float); e = X - s.C; r = np.linalg.norm(e, axis=1, keepdims=True); e = e / np.maximum(r, 1e-9); lon, lat = np.degrees(np.arctan2(np.abs(e[:, 1]), e[:, 0])), np.degrees(np.arcsin(np.clip(e[:, 2], -1, 1))); I, W = s.bil(lon, lat); return s.C + e * np.exp((s.g[I] * W).sum(1))[:, None]

    def save(s, file, shift=(0, 0, 0)):
        """解いた面だけを書く（shift: 素体の座標へのずれ m）"""
        np.savez_compressed(file, C=s.C + shift, g=s.g.astype(np.float32), size=[s.n, s.m], step=s.step, low=s.la[0])

    @classmethod
    def load(cls, file):
        """save で書いた面。at だけが使える"""
        z = np.load(file); s = cls.__new__(cls); s.C, s.g, (s.n, s.m), s.step = z["C"], z["g"].astype(float), z["size"], float(z["step"]); s.la = float(z["low"]) + np.arange(s.m) * s.step; s.id = np.arange(s.n * s.m).reshape(s.n, s.m); return s
