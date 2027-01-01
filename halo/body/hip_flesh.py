# Copyright (c) 2026 Lida
"""股の骨と肉の模型。骨盤と ももの骨を動かし、まわりの肉を「体積をほぼ保つやわらかい塊」として解いて、脚を上げた・開いた・引いた形を出す。
決まりは5つ。(1) ももの骨は、骨盤の受け皿の中心（股の関節）で回る。首の先の出っ張り（大転子）は、関節の外側にある (2) 肉は、骨盤と ももの骨に付いている分だけ一緒に動き、間は伸び縮みする
(3) 肉の量は減らない。縮んだ側は、つぶれずに横へふくらむ (4) 皮膚は骨の中へ入らない。坐骨・腰骨の角・大転子の上は、薄くなっても骨の形が残る (5) お腹と ももは、触れた所から平らに押し合う 立ち姿で近い左右の内ももは、離れてよい別の肉として解く。
皮膚の網目とは別の、立方体の格子で解く。結果は「休止の点 → 動かした点」の写像なので、網目や服が変わっても使える。
座標は股の関節が原点、x 前・y 外・z 上。長さは、ももの骨（股の関節〜ひざ）が 38 になる単位（およそ cm）。体の左側を解き、右は左右を返して使う。
骨の寸法は、成人女性の骨盤と ももの骨の平均的な比を、ももの長さで割り付けた見積もり。使い方と、体へ入れる所は hip_bend.py。試験は tests/hip_bend_check.py"""
import numpy as np
from scipy.sparse import coo_matrix, diags, vstack
from scipy.sparse.linalg import splu

ss = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((np.asarray(x, float) - a) / (b - a), 0, 1))
TOP, LOW, WIDE = 15., -25., 6.      # 解く範囲。関節から上・下と、まん中を越えて反対側へ
VOL = 4.                            # 体積を保つ強さ（形を保つ強さを 1 として）
FIRM, PUSH = .30, .5                # 皮膚を内から押す力の上限と、足りない分を力へ変える速さ
PAD = 1.1                           # 骨の上に残る皮膚と脂肪の厚み。立ち姿でそれより薄い所は、立ち姿の厚みのまま


def rot(ax, deg):
    a = np.radians(deg); x, y, z = np.asarray(ax, float) / np.linalg.norm(ax); c, s = np.cos(a), np.sin(a); K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]]); return np.eye(3) + s * K + (1 - c) * K @ K


class Hip:
    def __init__(s, V, F, knee, mid, crotch, sym, h=1.5):
        """V, F: 左右そろった肌（上の座標）。knee: ひざの関節、mid: 体のまん中の y（負）、crotch: 股の底の z。sym: 両脚を同じだけ動かすとき true（左半分だけを、まん中を鏡にして解く）"""
        from ..core.geom import Tree
        s.V, s.F, s.h, s.sym, s.mid, s.cr, s.knee = V, F, h, sym, mid, crotch, np.asarray(knee, float); s.tree = Tree(V, F); n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); s.fn = n / np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
        s._bones(); s._grid(); s._pins(); s._skin()

    def sign(s, q): c, i = s.tree.near(q); d = q - c; r = np.linalg.norm(d, axis=1); return np.where((d * s.fn[i]).sum(1) > 0, r, -r)

    # ── 骨 ──
    def _bones(s):
        m, k = s.mid, s.knee; asis, crest, psis, sock = (4.4, 2.8, 6.3), (.4, 4.6, 9.2), (-6.6, m + 4.2, 7.2), (0, -.6, .6); pub, sit, tail = (3.4, m + .8, -2.2), (-3.4, m + 5.2, -6.6), (-7.6, m, -1.2)
        s.pelvis = [np.array(x, float) for x in ((*asis, *crest, 1.), (*crest, *psis, 1.), (*asis, .8, -.4, 1.8, 1.2), (*crest, *sock, 1.3), (*psis, -1.4, -.8, .4, 1.4), (*sock, *sit, 1.5), (*sock, *pub, 1.1), (pub[0], pub[1], pub[2] - 1.8, *sit, .8), (*pub, pub[0] - .4, m, pub[2] - 2., 1.), (-6.8, m, 8., *tail, 1.3))]
        gt = (-.9, 5.0, -.4); s.neck = [np.array(x, float) for x in ((0, 0, 0, 0, 0, .01, 2.1), (0, 0, 0, *gt, 1.3), (*gt, -.6, 3.9, -4.5, 1.5))]; a = np.array([-.6, 3.6, -6.]); s.shaft = [np.array([*a, *(a + (k - a) * .9), 1.35])]
        for L in (s.pelvis, s.neck, s.shaft):      # 細い体では、骨の端を皮膚の内側へ寄せる。それでも出る分だけ細くする
            for b in L:
                for k in (0, 3):
                    for _ in range(4):
                        q = b[k:k + 3][None].copy(); d = float(-s.sign(q)[0]); want = b[6] + .8
                        if d >= want or np.abs(q).max() < .02: break
                        c = s.tree.near(q)[0][0]; v = (q[0] - c) * (1 if d > 0 else -1); v = v / max(np.linalg.norm(v), 1e-6) if abs(d) > .05 else -q[0] / np.linalg.norm(q[0]); b[k:k + 3] = c + v * want
                q = b[:3] + np.linspace(0, 1, 7)[:, None] * (b[3:6] - b[:3]); b[6] = max(.3, min(b[6], float((-s.sign(q)).min()) - .5))

    @staticmethod
    def away(q, b): a, v = b[:3], b[3:6] - b[:3]; t = np.clip((q - a) @ v / max(v @ v, 1e-9), 0, 1); c = a + t[:, None] * v; d = q - c; return np.linalg.norm(d, axis=1), c

    def inside(s, q, L, more=0.): return np.any([s.away(q, b)[0] < b[6] + more for b in L], axis=0)

    # ── 格子 ──
    def _grid(s):
        h, V = s.h, s.V; lo = np.array([V[:, 0].min() - h, s.mid - (0 if s.sym else np.ceil(WIDE / h) * h), LOW]); near = V[(V[:, 2] > LOW) & (V[:, 2] < TOP)]; hi = np.array([near[:, 0].max() + h, near[:, 1].max() + h, TOP]); lo[0] = near[:, 0].min() - h; N = np.ceil((hi - lo) / h).astype(int); s.lo, s.N = lo, N
        G = np.stack(np.meshgrid(*[lo[i] + h * np.arange(N[i] + 1) for i in range(3)], indexing="ij"), -1).reshape(-1, 3); s.id = np.arange(len(G)).reshape(N + 1); C = np.stack(np.meshgrid(*[np.arange(k) for k in N], indexing="ij"), -1).reshape(-1, 3); cen = lo + (C + .5) * h
        ok = s.sign(cen) < .55 * h; ok &= ~((cen[:, 1] < s.mid) & (cen[:, 2] < s.cr + .3 * h)); C = C[ok]; T = []      # 反対の脚は入れない（触れ合いだけ、まん中の面で受ける）
        for a in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
            p = np.zeros(3, int); q = [s.id[tuple((C + p).T)]]
            for k in a: p[k] = 1; q.append(s.id[tuple((C + p).T)])
            T.append(np.stack(q, 1))
        T = np.concatenate(T); use = np.unique(T); s.re = np.full(len(G), -1); s.re[use] = np.arange(len(use)); s.X = G[use]; T = s.re[T]; D = np.stack([s.X[T[:, k]] - s.X[T[:, 0]] for k in (1, 2, 3)], -1); neg = np.linalg.det(D) < 0; T[neg] = T[neg][:, [0, 2, 1, 3]]; D = np.stack([s.X[T[:, k]] - s.X[T[:, 0]] for k in (1, 2, 3)], -1); Bi = np.linalg.inv(D); s.vol = np.linalg.det(D) / 6; s.T = T
        ct = s.X[T].mean(1); s.fill = np.clip(.5 - s.sign(ct) / h, .05, 1); s.wr = s.vol * s.fill; s.wv = s.wr * VOL; g = np.concatenate([-Bi.sum(1)[:, None], Bi], 1); m = len(T); r = np.repeat(np.arange(m * 3), 4); c = np.repeat(T, 3, axis=0).ravel(); s.G = coo_matrix((g.transpose(0, 2, 1).reshape(-1), (r, c)), (m * 3, len(s.X))).tocsr(); s.A = (s.G.T @ diags(np.repeat(s.wr + s.wv, 3)) @ s.G).tocsc()

    def _pins(s):
        X = s.X; d = -s.sign(X); s.depth = d; pel = s.inside(X, s.pelvis) | ((d > 4.2) & (X[:, 2] > 1.5) & (X[:, 1] < 3.)) | (X[:, 2] > TOP - 1.2 * s.h); far = X[:, 1] < s.mid - WIDE + 1.6 * s.h if not s.sym else np.zeros(len(X), bool); pel |= far
        neck = s.inside(X, s.neck) & ~pel; shaft = (s.inside(X, s.shaft) | (X[:, 2] < LOW + 1.2 * s.h)) & ~pel & ~neck; s.w = np.stack([pel * 60., neck * 60., shaft * 60.]); s.half = np.clip(-X[:, 2] / 38., 0, 1)      # ももを軸のまわりにひねる割合。ひざで 1（骨格のひねりの骨と同じ配り方）
        s.flat = np.flatnonzero((np.abs(X[:, 1] - s.mid) < 1e-6) & (X[:, 2] > s.cr - .21 * s.h)) if s.sym else np.zeros(0, int)      # 鏡の面の点は、左右へ動かない。股の底より下は、左右の内ももの間のすき間なので、離れてよい（留めると、内ももがまん中に貼り付いて伸びる）

    # ── 皮膚 ──
    def embed(s, q):
        x = (q - s.lo) / s.h; b = np.round(x).astype(int); f = x - b; w = [.5 * (.5 - f) ** 2, .75 - f ** 2, .5 * (.5 + f) ** 2]; R, C, W = [], [], []
        for i in range(3):
            for j in range(3):
                for k in range(3):
                    o = b + [i - 1, j - 1, k - 1]; ok = ((o >= 0) & (o <= s.N)).all(1); c = np.full(len(q), -1); c[ok] = s.re[s.id[tuple(o[ok].T)]]; v = w[i][:, 0] * w[j][:, 1] * w[k][:, 2]; g = (c >= 0) & (v > 1e-9); R.append(np.flatnonzero(g)); C.append(c[g]); W.append(v[g])
        M = coo_matrix((np.concatenate(W), (np.concatenate(R), np.concatenate(C))), (len(q), len(s.X))).tocsr(); return diags(1 / np.maximum(np.asarray(M.sum(1)).ravel(), 1e-9)) @ M

    def carry(s, q, x):
        """休止の点 q が、格子が x へ動いたとき、どこへ行くか。まわりの格子の動きに一番合う一次の動きで運ぶ"""
        from scipy.spatial import cKDTree
        M = s.embed(q).tocsr(); n = len(q); bare = np.flatnonzero(np.diff(M.indptr) < 6)
        if len(bare): near = s.X[cKDTree(s.X).query(q[bare])[1]]; o = np.zeros((n, 3)); full = np.setdiff1d(np.arange(n), bare); o[full] = s.carry(q[full], x) if len(full) else 0; o[bare] = s.carry(near * .999 + s.X.mean(0) * .001, x) + q[bare] - near; return o
        r = np.repeat(np.arange(n), np.diff(M.indptr)); w, c = M.data, M.indices; a0, a1 = M @ s.X, M @ x; e0, e1 = s.X[c] - a0[r], x[c] - a1[r]; A, B = np.zeros((n, 3, 3)), np.zeros((n, 3, 3)); np.add.at(A, r, w[:, None, None] * e0[:, :, None] * e0[:, None]); np.add.at(B, r, w[:, None, None] * e1[:, :, None] * e0[:, None]); I = np.eye(3) * 1e-3 * s.h ** 2; return a1 + np.einsum("nij,njk,nk->ni", B + I, np.linalg.inv(A + I), q - a0)

    def _skin(s):
        q = s.V[s.F]; c = q.mean(1); on = (c[:, 2] > LOW + 1.5) & (c[:, 2] < TOP - 1.5) & (c[:, 1] > s.mid - (0 if s.sym else WIDE - 2)) & ~((c[:, 1] < s.mid) & (c[:, 2] < s.cr)); q, c, n = q[on], c[on], s.fn[on]; b = np.array([[1, 1, 1], [4, 1, 1], [1, 4, 1], [1, 1, 4]], float); b /= b.sum(1)[:, None]; s.P = (b @ q).reshape(-1, 3); s.S = s.embed(s.P); s.Pn = np.repeat(n, 4, axis=0)
        s.area = np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1) / 2; s.Sc = s.embed(c); s.Sq = [s.embed(q[:, k]) for k in range(3)]; s.press_w = ss(LOW + 2, LOW + 9, c[:, 2]) * (1 - ss(TOP - 8, TOP - 2, c[:, 2]))
        # 骨の上の厚み。骨ごとに、近い点だけ見る
        s.guard = []
        for L, who in ((s.pelvis, 0), (s.neck, 1)):
            for b in L:
                d = s.away(s.P, b)[0]; k = np.flatnonzero(d < b[6] + 9.); s.guard.append((k, b, np.minimum(d[k], b[6] + PAD), who))
        y, z = s.P[:, 1], s.P[:, 2]; line = np.interp(y, [s.mid + 1.5, 2.8], [-5.2, 6.0]); s.belly = z > line; s.front = (s.P[:, 0] > -2.) & (s.Pn[:, 0] > -.5) & (y > s.mid + .5)      # 足の付け根の線の上がお腹、下が もも

    # ── 解く ──
    def bone(s, R, tw):
        """R: ももの骨の振り（3,3）、tw: 骨の軸のまわりの外回し（度）→ 骨盤・大転子・ももの、格子の点の行き先"""
        ax = s.knee / np.linalg.norm(s.knee); full = rot(ax, -tw); X = s.X; part = np.stack([rot(ax, -tw * f) for f in np.linspace(0, 1, 41)]); i = np.round(s.half * 40).astype(int); return X, X @ (R @ full).T, np.einsum("nij,nj->ni", part[i], X) @ R.T, R @ full

    def carried(s, x, a, b):
        """ももを a から b（どちらも (振り, 外回し)）へ進めたときの、肉の出だしの形。格子の点を、骨からの近さ（s.near_bone）で混ぜた動きで一緒に運ぶ。骨だけを先に動かすと、遠い肉が置いて行かれ、反復では追いつかない"""
        ax = s.knee / np.linalg.norm(s.knee); f = np.linspace(0, 1, 41); i = np.round(s.half * 40).astype(int); q = b[0] @ rot(ax, a[1] - b[1]) @ a[0].T; Q = np.stack([b[0] @ rot(ax, (a[1] - b[1]) * v) @ a[0].T for v in f]); p = s.near_bone; return x + p[:, 1:2] * (x @ q.T - x) + p[:, 2:3] * (np.einsum("nij,nj->ni", Q[i], x) - x)

    def touch(s, x, R, gap=.06, bin=.6):
        """お腹と ももの重なり → (押す見本の点, 行き先)"""
        a = np.array([0, 0, 1.]); b = R @ (s.knee / np.linalg.norm(s.knee)); e = a + b; L = np.linalg.norm(e); none = np.zeros(0, int), np.zeros((0, 3))
        if L < .75 or b[0] < .5: return none
        e = e / L; n = a - b; n = n - e * (n @ e); n /= np.linalg.norm(n); v = np.cross(n, e); p = s.S @ x; u, w, k = p @ e, p @ v, p @ n; g = s.front & (u > -1.) & (u < 24) & (np.abs(w) < 20); i, j = np.floor((u + 1.) / bin).astype(int), np.floor((w + 21) / bin).astype(int); H = [np.full((46, 74), np.inf), np.full((46, 74), -np.inf)]; up = s.belly
        np.minimum.at(H[0], (i[g & up], j[g & up]), k[g & up]); np.maximum.at(H[1], (i[g & ~up], j[g & ~up]), k[g & ~up])
        def grow(A, op): B = np.pad(A, 1, constant_values=np.inf if op is np.minimum else -np.inf); return op.reduce([B[1 + c:B.shape[0] - 1 + c, 1 + d:B.shape[1] - 1 + d] for c, d in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))])
        A, B = np.where(np.isfinite(H[0]), H[0], grow(H[0], np.minimum)), np.where(np.isfinite(H[1]), H[1], grow(H[1], np.maximum)); over = np.isfinite(A) & np.isfinite(B) & (B - A > -gap) & (B - A < 9); M = np.where(over, (np.where(over, A, 0) + np.where(over, B, 0)) / 2, 0.); q = g.copy(); q[g] = over[i[g], j[g]]; m = np.zeros(len(p)); m[q] = M[i[q], j[q]]; q &= np.where(up, k < m + gap / 2, k > m - gap / 2); r = np.flatnonzero(q); return r, p[r] + n * (np.where(up[r], m[r] + gap / 2, m[r] - gap / 2) - k[r])[:, None]

    def keep(s, x, Rn, open=0.):
        """骨の上の厚みより薄くなった皮膚と、まん中を越えた ももの内側 → (点, 行き先)"""
        p = s.S @ x; to = p.copy(); hit = np.zeros(len(p), bool)
        for k, b, need, who in s.guard:
            q = to[k] if not who else to[k] @ Rn; d, c = s.away(q, b); m = d < need
            if m.any(): e = c[m] + (q[m] - c[m]) * (need[m] / np.maximum(d[m], 1e-3))[:, None]; to[k[m]] = e if not who else e @ Rn.T; hit[k[m]] = True
        m = (s.P[:, 2] < s.cr) & (s.P[:, 1] > s.mid) & (p[:, 1] < s.mid + .05) & (open < 20); to[m, 1] = s.mid + .05; hit |= m; i = np.flatnonzero(hit); return i, to[i]

    def push(s, x, pr):
        a, b, c = (M @ x for M in s.Sq); n = np.cross(b - a, c - a) * (pr * s.press_w / 6)[:, None]; return sum(M.T @ n for M in s.Sq)

    def solve(s, path, stops, it=20, last=60, wc=10., say=False):
        """path(t) → (R, tw)。t を 0 から順に進め、stops に書いた所の形を返す {t: 格子の点}"""
        x = s.X.copy(); out = {}; pr = 0.; P = s.w.sum(0); base = (s.A + diags(P)).tocsc(); opt = dict(permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0., options=dict(SymmetricMode=True)); flat = np.zeros(len(P)); flat[s.flat] = 1e4; lu = splu(base, **opt); luy = splu((base + diags(flat)).tocsc(), **opt) if len(s.flat) else lu; full = float((s.vol * s.fill).sum()); area = float(s.area.sum()); T = sorted(stops); at = path(0.); info = {}; s.near_bone = lu.solve(s.w.T).clip(0, 1)
        def answer(rhs, L): o = L[0].solve(rhs); o[:, 1] = L[1].solve(rhs[:, 1] + flat * s.mid) if len(s.flat) else o[:, 1]; return o
        steps = np.unique(np.concatenate([np.linspace(a, b, max(2, int(np.ceil((b - a) / .1)) + 1)) for a, b in zip([0.] + T[:-1], T)]))[1:]
        for t in steps:
            R, tw = path(t); now = s.bone(R, tw); d = R @ (s.knee / np.linalg.norm(s.knee)); wide = float(np.degrees(np.arctan2(d[1], max(-d[2], 1e-6))) - np.degrees(np.arctan2(s.knee[1], -s.knee[2]))); x = s.carried(x, at, (R, tw)); at = R, tw; rhs0 = sum(s.w[k][:, None] * now[k] for k in range(3)); stop = min(abs(t - q) for q in T) < 1e-6; act = np.zeros(0, int); LU = lu, luy; prev, mom, least = x, 1., np.inf
            for i in range(last if stop else it):
                y0 = x if i >= it else x + min((mom - 1) / (mom + 2), .9) * (x - prev); prev = x; x = y0; mom += 1      # 前の 2 回の動きから先を読む。遠くまで伸びる形（開脚の内もも）は、読まないと何百回も掛かる
                Fd = (s.G @ x).reshape(-1, 3, 3).transpose(0, 2, 1); U, sg, Vt = np.linalg.svd(Fd); neg = np.linalg.det(U) * np.linalg.det(Vt) < 0; U[neg, :, 2] *= -1; sg = sg.copy(); sg[neg, 2] *= -1; y = np.maximum(sg, .05); J = sg.prod(1)
                for _ in range(4): c = y.prod(1) - 1; gr = np.stack([y[:, 1] * y[:, 2], y[:, 0] * y[:, 2], y[:, 0] * y[:, 1]], 1); y = y - gr * (c / np.maximum((gr ** 2).sum(1), 1e-9))[:, None]
                tgt = s.wr[:, None, None] * (U @ Vt) + s.wv[:, None, None] * ((U * y[:, None]) @ Vt); pr = float(np.clip(pr + PUSH * (full - float((s.vol * s.fill * J).sum())) / area, 0, FIRM)); rhs = rhs0 + s.G.T @ tgt.transpose(0, 2, 1).reshape(-1, 3) + s.push(x, pr) * 4.
                if i % 4 == 0:
                    a0, g0 = s.touch(x, R); a1, g1 = s.keep(x, now[3], wide); act = np.r_[a0, a1]; goal = np.concatenate([g0, g1])
                    if len(act): Sa = s.S[act]; gap_ = goal - Sa @ x; nn = gap_ / np.maximum(np.linalg.norm(gap_, axis=1), 1e-9)[:, None]; dd = (goal * nn).sum(1); B = (base + wc * (Sa.T @ Sa)).tocsc(); one = splu(B, **opt); LU = one, splu((B + diags(flat)).tocsc(), **opt) if len(s.flat) else one
                    else: LU = lu, luy
                if len(act): pa = Sa @ x; goal = pa + nn * (dd - (pa * nn).sum(1)).clip(0)[:, None]      # 触れた面に沿っては、すべってよい
                x1 = answer(rhs + (wc * (Sa.T @ goal) if len(act) else 0), LU); move = float(np.abs(x1 - prev).max()); mom = 1. if move > 1.3 * least else mom; least = min(least, move); x = x1 if i < it else (x + x1) / 2      # 触れる・離れるを行き来する所は、間を取って落ち着かせる
                if move < .01: break
            if say: print(f"t {t:.2f} {i + 1}回 動き {move:.3f} 触れた点 {len(act)} 体積 {float((s.vol * s.fill * J).sum()) / full:.3f} 圧 {pr:.2f} 裏返り {int((J < 0).sum())}", flush=True)
            if stop: q = min(T, key=lambda q: abs(q - t)); out[q] = x.copy(); info[q] = dict(volume=float((s.vol * s.fill * J).sum()) / full, move=move, flip=int((J < 0).sum()))
        s.info = info; return out
