# Copyright (c) 2026 Lida
"""ひざの肉の模型。骨（ももの骨・すねの骨・皿）を動かし、まわりの肉を「体積をほぼ保つやわらかい塊」として解いて、曲げた脚の形を出す。
決まりは4つ。(1) ももの骨の先は、後ろが丸く前へ張り出す。関節はその後ろ側の丸みの中心に置く (2) 皿は、すねの骨から腱で一定の遠さに付いて動き、曲げるほど、ももの骨の溝へ沈む
(3) 皮膚は骨の上を滑り、骨の中へは入らない (4) ももの裏とふくらはぎは、触れた所から平らに押し合う。押された肉は横と上下へ逃げる。
皮膚の網目とは別の、立方体の格子で解く。結果は「休止の点 → 曲げた点」の写像なので、網目の作りが変わっても使える。単位は cm、x が前・y が左・z が上。大きさの基準 u は、ひざの前後の厚み 8.7cm を 1 とする。
使い方と、体へ入れる所は halo/body/kneecap.py。試験は tests/bodyfit_check.py knee:素体名"""
import contextvars, os
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, diags, vstack
from scipy.sparse.linalg import splu

ss = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((np.asarray(x, float) - a) / (b - a), 0, 1))      # a から b へなめらかに 0 → 1
def ry(d): a = np.radians(d); c, s = np.cos(a), np.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])      # +d で、すね（下向き）が後ろへ振れる
SINK = .23       # 深く曲げたとき、皿がももの骨の溝へ沈む割合（関節からの遠さに対して）
CORE = .62       # 肉を骨へ貼り付ける芯の太さ（骨の表面を 1 とする）。太くすると、皮膚が骨の上を滑れず、横にえぐれが出る
FIRM = .32       # 押す力の上限（肉の張り）。足の太い体で、ふくらみすぎない
DOWN, FLARE = 3.7, .15      # ももの骨の先の、下の面までの遠さ（関節から。ひざの前後の厚み 8.7 を単位とする）と、下ほど広がる割合。小さいと、深く曲げたひざの先が細くくびれる
SKIN = 12.       # 皿の前の皮膚を皿へ付ける強さ（0 で付けない。大きいと、皿の角が立つ）
FAR = 17.        # 体積を測って押す範囲（関節から上下へ cm）
NEAR = 4., 10.  # 関節からこの遠さ（cm、ひざの太さ 8.7 cm の脚で）までは押さず、ここから全部押す
LOSS, PUSH = .15, .6          # 140度で減ってよい体積の割合（測る範囲の外へ逃げる分）・足りない分を圧力へ変える速さ
CREW, SHARE = 4, 500     # 特異値分解を分け合うスレッドの上限（1 で分けない）・1本に渡す四面体の数の下限。どちらを変えても、結果はビット単位で同じ
REACH = .05, .30, 3.     # 近い点の一覧を作り直さずに済ませる、格子の点の動きの幅（cm）の下限・上限と、直前の動きの何倍にするか。どう変えても、結果はビット単位で同じ
def cores():
    """この処理が使ってよい CPU の数"""
    try: return len(os.sched_getaffinity(0))
    except AttributeError: return os.cpu_count() or 1


def _volume_stretches(y):
    """四面体ごとの体積比を1へ寄せる。y は (n, 3) の浮動小数で、書き換えない
    反復中は3軸を分け、作業用の配列を使い回す。演算の種類・順・回数（a*b の2度の計算も）は元の式のままなので、値も np.errstate の知らせも同じ"""
    v = np.array(y.T, order="C"); a, b, c = v      # 必ず写す（y の並びによっては、写さないと y を書き換えてしまう）
    work = np.empty((6, len(a)), v.dtype); ga, gb, gc, step, den, t = work
    for _ in range(4):
        np.multiply(b, c, out=ga); np.multiply(a, c, out=gb); np.multiply(a, b, out=gc)
        np.multiply(a, b, out=step); np.multiply(step, c, out=step); np.subtract(step, 1, out=step)
        np.multiply(ga, ga, out=den); np.multiply(gb, gb, out=t); np.add(den, t, out=den); np.multiply(gc, gc, out=t); np.add(den, t, out=den)
        np.maximum(den, 1e-9, out=den); np.divide(step, den, out=step)
        np.multiply(ga, step, out=ga); np.subtract(a, ga, out=a); np.multiply(gb, step, out=gb); np.subtract(b, gb, out=b); np.multiply(gc, step, out=gc); np.subtract(c, gc, out=c)
    del work, ga, gb, gc, step, den, t      # 戻り値を作る前に作業用を放し、最大の使用量を抑える
    return v.T.copy()


def _targets(R, U, Vt, y, wr, wv):
    """(wr·R + wv·(U·y@Vt)) を四面体ごとに転置し、(3n, 3) に並べた物。R（= U@Vt）は作業用に上書きする。ほかの引数は書き換えない。dtype はすべて同じ浮動小数にする
    途中の配列へ上書きし、最後の和は転置の並びへ直接書く。行列の積と、演算の順は元の式のまま"""
    W = np.multiply(U, y[:, None], order="C"); Bv = W @ Vt
    np.multiply(wr, R, out=R); np.multiply(wv, Bv, out=Bv); np.add(R, Bv, out=W.transpose(0, 2, 1)); return W.reshape(-1, 3)


def _cross(a, b):
    """np.cross と同じ積と差の順で計算する、(n, 3) どうしの外積。軸の並べ替えなどの前処理を省く"""
    o = np.empty(a.shape, np.promote_types(a.dtype, b.dtype)); (ax, ay, az), (bx, by, bz) = a.T, b.T
    np.subtract(ay * bz, az * by, out=o[:, 0]); np.subtract(az * bx, ax * bz, out=o[:, 1]); np.subtract(ax * by, ay * bx, out=o[:, 2]); return o


class Skin:
    """体積と圧力の計算で、面の並びだけで決まる物を使い回す。volume が取り出した面の頂点は、同じ q の press へ一度だけ渡す
    q は中身のバイト列で照合するので、途中で書き換えられても、古い頂点は使わない"""
    def __init__(s, f): s.f = f.copy(); s.cols = [f[:, i].copy() for i in range(3)]; s.sum = s.last = None
    def corners(s, q, keep):
        """面の3頂点の位置。keep: 次の呼び出しのために残す"""
        key = q.shape, q.dtype, q.tobytes(); last = s.last; p = last[1] if last is not None and last[0] == key else [q.take(i, 0) for i in s.cols]; s.last = (key, p) if keep else None; return p
    def spread(s, n, count):
        """面ごとの値を3頂点へ足す。行の中を面の順に並べるので、bincount と足す順が同じ（重なりをまとめると順が変わるので、まとめない）"""
        m = s.sum
        if m is None or m[0] != count: i = s.f.ravel(); e = np.r_[0, np.cumsum(np.bincount(i, minlength=count))]; m = s.sum = count, csr_matrix((np.ones(len(i)), np.argsort(i, kind="stable") // 3, e), (len(e) - 1, len(s.f)))
        return m[1] @ n


class Near:
    """骨へ入るかもしれない見本点だけの一覧。keep が、遠い点の計算を省くのに使う
    embed の重みは 0 以上で和が 1 以下なので、見本点の各座標は、格子の点の動きの最大より多くは動かない。一覧を作ったときから slack までの動きで届かない点は、計算しなくても答えが同じ"""
    def __init__(s, M): s.M, s.x, s.slack = M, None, 0.      # slack: 次に作る一覧で許す動き（cm）。0 で一覧を作らない
    def aim(s, move): s.slack = float(np.clip(REACH[2] * move, *REACH[:2])) if move < REACH[1] else 0.
    def at(s, x, d):
        """(一覧の番号, その点の今の位置)。一覧が使えないときは (None, 全部の点の位置)"""
        if s.x is not None and s.d == d and np.abs(x - s.x).max() <= s.room: return s.k, s.Mk @ x
        s.x = None; return None, s.M @ x
    def save(s, x, d, on): s.k = np.flatnonzero(on); s.Mk, s.x, s.d, s.room = s.M[s.k], x.copy(), d, s.slack
    def dot(s, k, v, R):
        """(全部の点の v) @ R の、一覧の行。BLAS は行の位置や行数で丸めが変わりうるので、元と同じ大きさ・同じ位置に置いて掛ける"""
        if k is None: return v @ R
        o = np.zeros((s.M.shape[0], 3)); o[k] = v; return (o @ R)[k]

class Carrier:
    """Leg.carry のうち、休止の点と格子だけで決まる物（重み・休止の差・慣性の逆行列）を1度だけ求めておく
    値は作ったときの写しで、あとから q や格子を書き換えても変わらない。呼び出しの間で書き換える物はなく、点の数に比例する量だけを持つ"""
    __slots__ = "M", "r", "c", "w", "e0", "inv", "dq", "sum", "eps"
    def __init__(s, leg, q):
        M = s.M = leg.embed(q).tocsr(); n, m = len(q), M.nnz; s.r = np.repeat(np.arange(n), np.diff(M.indptr)); s.c = M.indices; s.w = M.data[:, None]; a0 = M @ leg.X; s.e0 = (leg.X[s.c] - a0[s.r])[:, None]; s.dq = q - a0
        s.sum = csr_matrix((np.ones(m), np.arange(m), M.indptr), (n, m))      # 行ごとの和。重みは 1 で、足す順は np.add.at と同じ。積を先に丸めるので、積和の融合命令（FMA）がある機械でも値が変わらない
        s.eps = np.eye(3) * 1e-3 * leg.h ** 2; s.inv = np.linalg.inv(s.moment(s.e0[:, 0]) + s.eps)
        for v in (s.r, s.e0, s.dq, s.eps, s.inv): v.flags.writeable = False
    def moment(s, e):
        """点ごとの Σ w·e·e0ᵀ。積の順 (w·e)·e0 も元の式のまま"""
        return (s.sum @ ((s.w * e)[:, :, None] * s.e0).reshape(-1, 9)).reshape(-1, 3, 3)
    def __call__(s, x): a1 = s.M @ x; return a1 + np.einsum("nij,njk,nk->ni", s.moment(x[s.c] - a1[s.r]) + s.eps, s.inv, s.dq)


class Leg:
    def __init__(s, V, F, hip, knee, foot, back=.50, h=1.25, top=20., low=-20., wv=4., soft=.02, size=None):
        # top・low: 解く範囲（関節から上・下へ cm）、h: 格子の間隔、wv: 体積を保つ強さ、soft: 関節のすき間の固さ
        """V, F: 脚の肌（cm、休止）。knee は今の関節。back: 前の面から何割の所に関節を置くか。size: 骨の大きさ（省くと V の前後の厚みから。ゆったりした服で V がふくらんでいるときに書く）"""
        from halo.core.geom import Tree
        s.V, s.F, s.h = V, F, h; s.tree = Tree(V, F); e1, e2 = V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]; n = np.cross(e1, e2); s.fn = n / np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
        z0 = knee[2]; m = np.abs(V[:, 2] - z0) < .8; y0 = (V[m, 1].max() + V[m, 1].min()) / 2; s.front = lambda z, k=1: s.edge(y0, z, k); fr, bk = s.front(z0), s.front(z0, -1); s.K = np.array([fr - back * (fr - bk), y0, z0]); s.depth = fr - bk; s.fr, s.bk = fr, bk; s.hip, s.foot = hip, foot; w = np.ptp(V[m, 1]); s.w = w; u = size or s.depth / 8.7; s.u = u
        # 格子
        lo, hi = V[(V[:, 2] < z0 + top) & (V[:, 2] > z0 + low)].min(0) - h, V[(V[:, 2] < z0 + top) & (V[:, 2] > z0 + low)].max(0) + h; lo[2], hi[2] = z0 + low, z0 + top; N = np.ceil((hi - lo) / h).astype(int); s.lo, s.N = lo, N; ax = [lo[i] + h * np.arange(N[i] + 1) for i in range(3)]; G = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3); s.id = np.arange(len(G)).reshape(N + 1); C = np.stack(np.meshgrid(*[np.arange(k) for k in N], indexing="ij"), -1).reshape(-1, 3); cen = lo + (C + .5) * h; d = s.sign(cen); keep = d < .75 * h; pts = np.unique(np.floor((V[(V[:, 2] < z0 + top) & (V[:, 2] > z0 + low)] - lo) / h).astype(int).clip(0, N - 1), axis=0); key = lambda c: c[:, 0] * 10**6 + c[:, 1] * 10**3 + c[:, 2]; keep |= np.isin(key(C), key(pts)); C = C[keep]
        cor = lambda o: s.id[tuple((C + o).T)]; T = []
        for a in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)): p0 = np.zeros(3, int); q = [cor(p0)]; [(p0.__setitem__(k, 1), q.append(cor(p0.copy()))) for k in a]; T.append(np.stack(q, 1))
        T = np.concatenate(T); use = np.unique(T); re = -np.ones(len(G), int); re[use] = np.arange(len(use)); s.re = re; s.X = G[use]; T = re[T]; D = np.stack([s.X[T[:, k]] - s.X[T[:, 0]] for k in (1, 2, 3)], -1); neg = np.linalg.det(D) < 0; T[neg] = T[neg][:, [0, 2, 1, 3]]; s.T = T; D = np.stack([s.X[T[:, k]] - s.X[T[:, 0]] for k in (1, 2, 3)], -1); s.Bi = np.linalg.inv(D); s.vol = np.linalg.det(D) / 6
        ct = s.X[T].mean(1); fill = np.clip(.5 - s.sign(ct) / h, .08, 1); s.bones(); cav = s.cavity(ct); s.wr = s.vol * fill * np.where(cav, soft, 1.); gapz = cav & (np.hypot(ct[:, 0] - s.K[0], ct[:, 2] - s.K[2]) < s.rc + .35 * s.u) & (ct[:, 0] < s.K[0] + .5 * s.rc); s.wv = s.vol * fill * np.where(gapz, 0, wv)
        # 勾配の行列
        g = np.concatenate([-s.Bi.sum(1)[:, None], s.Bi], 1); m_ = len(T); s.g = g; r = np.repeat(np.arange(m_ * 3), 4); c = np.repeat(T, 3, axis=0).ravel(); v = g.transpose(0, 2, 1).reshape(-1); s.Gm = coo_matrix((v, (r, c)), (m_ * 3, len(s.X))).tocsr(); W = np.repeat(s.wr + s.wv, 3); s.A = (s.Gm.T @ diags(W) @ s.Gm).tocsc()
        z = s.X[:, 2] - z0; s.cords(); s.bw = np.zeros((5, len(s.X)))         # 骨へ固定する強さ：もも・すね・皿
        s.bw[0] = np.where(s.in_femur(s.X) | (z > top - 1.3 * h), 60., 0); s.bw[1] = np.where(s.in_tibia(s.X) | (z < low + 1.3 * h), 60., 0); s.bw[2] = np.where(s.in_patella(s.X), 60., 0); s.bw[0][s.bw[2] > 0] = 0; s.bw[2] = np.maximum(s.bw[2], np.where((s.bw[:2] > 0).any(0), 0, SKIN * s.over(s.X))); free = ~(s.bw[:3] > 0).any(0); s.bw[3] = np.where(free & s.cord[0][0], 3., 0); s.bw[4] = np.where(free & ~s.cord[0][0] & s.cord[1][0], 1.5, 0); s.bw[1][s.bw[0] > 0] = 0
        # 触れ合う所の見本点（裏側の肌）
        q = V[F]; cz = q.mean(1); on = (np.abs(cz[:, 2] - z0) < min(top, -low) - 1) & (cz[:, 0] < s.K[0] + .3 * s.depth); q = q[on]; b = np.array([[1, 1, 1], [4, 1, 1], [1, 4, 1], [1, 1, 4]], float); b /= b.sum(1)[:, None]; s.P0 = (b @ q).reshape(-1, 3); s.S = s.embed(s.P0); s.up = s.P0[:, 2] > s.K[2]; q = V[F]; q = q[np.abs(q.mean(1)[:, 2] - z0) < 11 * u]; s.P1 = (b @ q).reshape(-1, 3); s.S1 = s.embed(s.P1); s.walls()
        # 体積を測る範囲の皮膚。減った分だけ、内側から皮膚を押す（肉は縮まず、押された分は横へ逃げる）
        k = np.unique(F[np.abs(V[F][:, :, 2] - z0).max(1) < FAR]); re = np.full(len(V), -1); re[k] = np.arange(len(k)); f = F[np.abs(V[F][:, :, 2] - z0).max(1) < FAR]; s.B = s.embed(V[k]); s.f = re[f]; d = np.concatenate([s.f[:, [0, 1]], s.f[:, [1, 2]], s.f[:, [2, 0]]]); _, i, c = np.unique(np.sort(d, 1), axis=0, return_index=True, return_counts=True); r = d[i[c == 1]]; up = V[k][r[:, 0], 2] > z0; s.rims = r[up], r[~up]; s.full = s.volume(V[k]); c = V[k][s.f].mean(1) - s.K; e = np.clip((np.hypot(c[:, 0], c[:, 2]) / s.u - NEAR[0]) / (NEAR[1] - NEAR[0]), 0, 1); q = V[k][s.f]; n = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]); n = n[:, 0] / np.maximum(np.linalg.norm(n, axis=1), 1e-12); s.pw = e * e * (3 - 2 * e) * (1 - np.where(c[:, 2] < 0, 1., .5) * ss(-.1, .6, n))      # すねの前は骨なので押さない（押すと、真ん中だけがへこむ）。ももの前は半分。 ひざの横は、骨のすぐ上が皮膚。関節の近くは膨らませない
    def edge(s, y, z, k):
        """高さ z の、真ん中の前（k=1）・後ろ（k=-1）の面の x。点でなく面を光線で測る（点がまばらな高さでは、前の点を後ろと取り違える）"""
        hit = []
        for dz in (-.25, 0., .25):
            o = np.array([[s.V[:, 0].mean() + k * 40., y + 1e-4, z + dz + 1e-4]]); d, i = s.tree.ray(o, np.array([[-k, 1e-9, 1e-9]]))[:2]; d = np.ravel(d)
            if np.isfinite(d[0]) and 0 < d[0] < 80: hit.append(float(o[0, 0] - k * d[0]))
        if not hit: raise ValueError("knee: ひざの前後の面を測れません（脚の肌に大きな穴があります）")
        return float(np.median(hit))
    def sign(s, q): c, i = s.tree.near(q); d = q - c; r = np.linalg.norm(d, axis=1); return np.where((d * s.fn[i]).sum(1) > 0, r, -r)
    # 骨の形（ひざの前後の厚み 8.7cm を 1 とした大きさ u）
    def bones(s):
        u = s.u; s.rc = 2.5 * u; f = s.front; z = s.K[2]; s.p0 = np.array([f(z + 2.5 * u) - 1.3 * u, s.K[1], z + 2.5 * u]); s.tub = np.array([f(z - 3.8 * u) - .7 * u, s.K[1], z - 3.8 * u]); t = np.array([f(z + 4 * u) - f(z + 1. * u), 0, 3. * u]); s.t0 = t / np.linalg.norm(t); s.LP = np.linalg.norm(s.p0 - s.tub); s.d0 = np.linalg.norm(s.p0 - s.K)
    def in_femur(s, q): d = q - s.K; a = s.hip - s.K; a = a / np.linalg.norm(a); t = d @ a; r = np.linalg.norm(d - t[:, None] * a, axis=1); return (s.egg(d) < CORE) & (np.abs(d[:, 1]) < .24 * s.w) | (t > 0) & (r < (1.3 + 1.1 * (1 - ss(2.5, 8.5, t / s.u))) * s.u)
    def in_tibia(s, q): d = q - s.K; e = np.array([s.front(s.K[2] - 18) - 1.7 * s.u, s.K[1], s.K[2] - 18]); a = e - s.tub + [1. * s.u, 0, 0]; L = np.linalg.norm(a); a = a / L; g = q - (s.tub - [1. * s.u, 0, 0]); t = g @ a; r = np.linalg.norm(g - t[:, None] * a, axis=1); return (np.abs(d[:, 1]) < .24 * s.w) & (np.abs(d[:, 0] + .2 * s.u) < 1.9 * s.u) & (d[:, 2] < -(s.rc + .25 * s.u)) & (d[:, 2] > -(s.rc + 1.9 * s.u)) | (t > 0) & (r < 1.15 * s.u)
    def in_patella(s, q): d = q - s.p0; n = np.array([s.t0[2], 0, -s.t0[0]]); return (d @ s.t0 / (2.1 * s.u)) ** 2 + (d[:, 1] / (2.2 * s.u)) ** 2 + (d @ n / (.95 * s.u)) ** 2 < 1
    def over(s, q): d = q - s.p0; n = np.array([s.t0[2], 0, -s.t0[0]]); r = np.sqrt((d @ s.t0 / (2.2 * s.u)) ** 2 + (d[:, 1] / (2.2 * s.u)) ** 2); return np.where(d @ n > 0, 1 - np.clip((r - .75) / .35, 0, 1), 0)      # 皿の前の皮膚。骨のすぐ上で薄く、皿と一緒に動く
    def egg(s, d):
        """ももの骨の先の横から見た形。1 で骨の表面。後ろと下は半径 rc、前は 1.3 倍まで張り出し、上へ伸びる"""
        x, z = d[..., 0], d[..., 2]; return np.hypot(x / np.where(x > 0, 1.30 * s.rc, s.rc), np.where(z > 0, z / 1.5, z) / s.rc)
    def cavity(s, q): d = q - s.K; return (s.egg(d) < 1.35) & (d[:, 0] > -.8 * s.rc) & (np.abs(d[:, 1]) < .42 * s.w) & ~s.in_femur(q) & ~s.in_tibia(q) & ~s.in_patella(q) & (d[:, 2] < s.rc)
    def shank(s, q, d): return s.K + (q - s.K) @ ry(d).T
    def patella(s, d):
        """皿の (回転, 中心)。すねの骨から一定の遠さで付いて動き、ももの骨の丸みに沿う"""
        def at(d): tub = s.shank(s.tub[None], d)[0]; dp = s.d0 * (1 - SINK * ss(15, 130, d)); v = tub - s.K; L = np.hypot(v[0], v[2]); a = (dp ** 2 - s.LP ** 2 + L ** 2) / (2 * L); k = np.sqrt(max(dp ** 2 - a ** 2, 0)); u = v / L; P = s.K + u * a + np.array([-u[2], 0, u[0]]) * k; Q = np.array([s.front(s.K[2] + 9 * s.u) - 2 * s.u, s.K[1], s.K[2] + 9 * s.u]); g = Q - P; g /= np.linalg.norm(g); e = P - tub; e /= np.linalg.norm(e); t = g + e; return P, np.degrees(np.arctan2(t[0], t[2]))
        P, a = at(d); _, a0 = at(0.); return ry(a - a0), P, 0
    def embed(s, q):
        """点 → 格子の点の重み（2次のなめらかな補間）"""
        x = (q - s.lo) / s.h; b = np.round(x).astype(int); f = x - b; w = [.5 * (.5 - f) ** 2, .75 - f ** 2, .5 * (.5 + f) ** 2]; R, C, W = [], [], []
        for i in range(3):
            for j in range(3):
                for k in range(3):
                    o = b + [i - 1, j - 1, k - 1]; ok = ((o >= 0) & (o <= s.N)).all(1); c = np.full(len(q), -1); c[ok] = s.re[s.id[tuple(o[ok].T)]]; v = w[i][:, 0] * w[j][:, 1] * w[k][:, 2]; g = (c >= 0) & (v > 1e-9); R.append(np.flatnonzero(g)); C.append(c[g]); W.append(v[g])
        M = coo_matrix((np.concatenate(W), (np.concatenate(R), np.concatenate(C))), (len(q), len(s.X))).tocsr(); t = np.asarray(M.sum(1)).ravel(); return diags(1 / np.maximum(t, 1e-9)) @ M
    def cords(s):
        """皿の下の腱（すねまで）と、上の腱（ももの前まで）。格子の点が、どの腱の、端から何割の所にあるか"""
        s.ends = [(s.p0 - s.t0 * 1.6 * s.u, s.tub), (s.p0 + s.t0 * 1.6 * s.u, np.array([s.front(s.K[2] + 10 * s.u) - 1.5 * s.u, s.K[1], s.K[2] + 10 * s.u]))]; s.cord = []
        for (a, b), wide in zip(s.ends, (1.3, 2.4)): v = b - a; L = np.linalg.norm(v); g = s.X - a; k = np.clip(g @ v / L ** 2, 0, 1); e = g - k[:, None] * v; s.cord.append(((np.abs(e[:, 1]) < wide * s.u) & (np.hypot(e[:, 0], e[:, 2]) < .8 * s.u) & (k > 0) & (k < 1), k, e))
    def cord_goal(s, d, n):
        Rp, P, _ = s.patella(d); a = P + Rp @ (s.ends[n][0] - s.p0); b = s.shank(s.ends[0][1][None], d)[0] if n == 0 else s.ends[1][1]; on, k, e = s.cord[n]; v0, v1 = s.ends[n][1] - s.ends[n][0], b - a; ang = np.degrees(np.arctan2(v1[0], v1[2]) - np.arctan2(v0[0], v0[2])); R = ry(ang); c = a + k[:, None] * v1; o = np.zeros(3); g = c - s.K; g[:, 1] = 0; r = s.egg(g); push = np.maximum(1.33 / np.maximum(r, 1e-6), 1); push = np.where(np.sin(np.pi * k) > .02, 1 + (push - 1), 1); c2 = s.K + g * push[:, None]; c2[:, 1] = c[:, 1]; return c2 + e @ R.T
    def carry(s, q, x):
        """休止の点 q が、格子の点が x へ動いたとき、どこへ行くか。まわりの格子の動きに一番合う一次の動きで運ぶ"""
        return Carrier(s, q)(x)
    def carrier(s, q):
        """同じ点 q を何度も運ぶときの下ごしらえ。carrier(q)(x) は carry(q, x) とビット単位で同じ"""
        return Carrier(s, q)
    def skin(s):
        """今の s.f の Skin。面の並びが変わっていれば作り直す"""
        k = s.__dict__.get("_skin")
        if k is None or not np.array_equal(k.f, s.f): k = s._skin = Skin(s.f)
        return k
    def volume(s, q):
        """皮膚の内側の量（cm3）。上下の切り口は平らにふさぐ"""
        a, b, c = s.skin().corners(q, True); return float(np.einsum("ij,ij->", a, _cross(b, c)) + sum(np.einsum("ij,ij->", q[r[:, 1]], _cross(q[r[:, 0]], np.broadcast_to(q[r].mean((0, 1)), (len(r), 3)))) for r in s.rims)) / 6
    def press(s, x, pr, q=None):
        """皮膚を内側から押す力（格子の点へ配った物）。q: 計算済みの s.B @ x（省くとここで計算）"""
        q = s.B @ x if q is None else q; k = s.skin(); a, b, c = k.corners(q, False); return s.B.T @ k.spread(_cross(b - a, c - a) * (pr * s.pw / 6)[:, None], len(q))
    def fold(s, q):
        """裏の折り目からの、皮膚に沿ったおよその遠さ（cm）"""
        d = q - np.array([s.bk, s.K[1], s.K[2]]); return np.hypot(np.maximum(np.abs(d[:, 0]) - 1.5 * s.u, 0), d[:, 2])
    def goals(s, d): Rp, P, _ = s.patella(d); return [s.X, s.shank(s.X, d), P + (s.X - s.p0) @ Rp.T, s.cord_goal(d, 0), s.cord_goal(d, 1)]
    def touch(s, x, d, gap=.05, bin=.55):
        """ももの裏とふくらはぎの重なり → (押す見本点, 行き先)"""
        a = s.hip - s.K; a = a / np.linalg.norm(a); b = (s.foot - s.K) @ ry(d).T; b = b / np.linalg.norm(b); e = a + b; L = np.linalg.norm(e)
        if L < .3 or d < 40: return np.zeros(0, int), np.zeros((0, 3))
        e = e / L
        n = a - b
        n = n - e * (n @ e)
        n /= np.linalg.norm(n)
        w = s.S @ x
        p = w - s.K
        u = p @ e
        v = p[:, 1]
        k = p @ n
        ok = u > .5
        i, j = np.floor(u / bin).astype(int), np.floor((v + 12) / bin).astype(int)
        H = [np.full((60, 50), np.inf), np.full((60, 50), -np.inf)]
        g = np.flatnonzero(ok & (i >= 0) & (i < 59) & (j >= 1) & (j < 49))
        # 升目に入った点だけを、通し番号で扱う。最小・最大は、番号が1列だと速い道を通る
        up = s.up[g]
        cell = i[g] * 50 + j[g]
        kg = k[g]
        np.minimum.at(H[0].ravel(), cell[up], kg[up])
        np.maximum.at(H[1].ravel(), cell[~up], kg[~up])
        def grow(A, op):
            # 各方向の参照元は常に元の配列。更新済みの隣から2升先まで伝えない。
            o = A.copy()
            op(o[:-1], A[1:], out=o[:-1])
            op(o[1:], A[:-1], out=o[1:])
            op(o[:, :-1], A[:, 1:], out=o[:, :-1])
            op(o[:, 1:], A[:, :-1], out=o[:, 1:])
            return o
        A = np.where(np.isfinite(H[0]), H[0], grow(H[0], np.minimum))
        B = np.where(np.isfinite(H[1]), H[1], grow(H[1], np.maximum))
        over = np.isfinite(A) & np.isfinite(B) & (B - A > -gap)
        q = np.flatnonzero(over.ravel()[cell])
        g, kg, up = g[q], kg[q], up[q]
        cell = cell[q]
        M = (A.ravel()[cell] + B.ravel()[cell]) / 2
        to = np.where(up, M + gap / 2, M - gap / 2)
        q = np.flatnonzero(np.where(up, kg < to, kg > to))
        r = g[q]
        return r, w[r] + n * (to[q] - kg[q])[:, None]
    def walls(s):
        """ももの骨の先と、すねの骨の上の端の、皮膚の厚みを足した外側の形。立ち姿の皮膚がその外にあるように大きさを合わせる"""
        u, w = s.u, s.w; s.wall = []
        for c, rx, bx, up_, dn, y in ((s.K, 1.30 * s.rc + 1.0 * u, s.rc + .9 * u, 1.6 * s.rc, s.rc + 1.05 * u, .49 * w), (s.K - [-.3 * u, 0, s.rc + 1.5 * u], 3.4 * u, 3.0 * u, 1.7 * u, 2.6 * u, .48 * w)):
            r = np.array([rx, bx, up_, dn, y]); f = s.shell(s.P1 - c, r)[0]; k = min(1., float(np.percentile(f, .2))); r = r * k; s.wall.append((c, r))
        s.wall[0][1][3] = max(s.wall[0][1][3], DOWN * u)      # 下の面は、立ち姿では皮膚に当たらない（脚の中）ので、縮めない
    @staticmethod
    def shell(d, r, grad=True):
        """角の丸い箱に近い形。1 で表面 → (値, 外向き)。grad=False なら値だけ"""
        a = np.where(d[:, 0] > 0, r[0], r[1]); c = np.where(d[:, 2] > 0, r[2], r[3]); e = np.hypot(d[:, 0] / a, d[:, 2] / c); w = r[4] * (1 + FLARE * ss(0, .6, -d[:, 2] / r[3])); y = np.abs(d[:, 1]) / w; f = (e ** 4 + y ** 4) ** .25
        if not grad: return f
        g = np.stack([e ** 2 * d[:, 0] / a ** 2, y ** 3 * np.sign(d[:, 1]) / w, e ** 2 * d[:, 2] / c ** 2], 1) / np.maximum(f, 1e-9)[:, None] ** 3; return f, g
    def _keep_full(s, x, d):
        """骨の中へ入った皮膚 → (点, 外の行き先)"""
        q = s.S1 @ x; to = q.copy(); hit = np.zeros(len(q), bool)
        for k, (c, r) in enumerate(s.wall):
            R = ry(d) if k else np.eye(3); e = (to - s.K) @ R + s.K - c; f, g = s.shell(e, r); m = f < 1; m &= f > .3; g2 = np.maximum((g ** 2).sum(1), 1e-9); e[m] += (g * ((1 - f) / g2)[:, None])[m]; to[m] = (e[m] + c - s.K) @ R.T + s.K; hit |= m
        i = np.flatnonzero(hit); return i, to[i]
    def keep(s, x, d, near=None):
        """骨の中へ入った皮膚 → (点, 外の行き先)。near: 近い点の一覧（Near。省くと全部の点を計算。結果は同じ）"""
        # 肘は指数と幅の異なる外形を使う。膝の境界・傾きの上限を流用しない。
        if s.shell is not Leg.shell:
            return s._keep_full(x, d)
        near = near or Near(s.S1); p, q = near.at(x, d); to = q.copy(); hit = np.zeros(len(q), bool); hold = hit.copy(); slack = near.slack if p is None else 0.
        for k, (c, r) in enumerate(s.wall):
            R = ry(d); e = (near.dot(p, to - s.K, R) if k else to - s.K) + s.K - c; top = 1.
            # slack まで動いて f < 1 になりうる点の、今の f の上限。f の傾きは a + b·f 以下（a: 横から見た形と幅、b: 下ほど広がる分）
            if slack: t = 2 ** .5 * slack + 1e-6; b = 2.5 * FLARE / r[3]; top = 1 + t * (1 / r[:4].min() + 1 / r[4] + b) * np.exp(t * b)
            l = top * (1 + 1e-9); o = np.flatnonzero((np.abs(e[:, 1]) < l * (1 + FLARE) * r[4]) & (e[:, 0] < l * r[0]) & (e[:, 0] > -l * r[1]) & (e[:, 2] < l * r[2]) & (e[:, 2] > -l * r[3])); f = s.shell(e[o], r, False); hold[o[f < top]] = True      # 箱の外は f が top 以上
            i = (f < 1) & (f > .3); m, f = o[i], f[i]; e = e[m]; g = s.shell(e, r)[1]; e += g * ((1 - f) / np.maximum((g ** 2).sum(1), 1e-9))[:, None]; e = e + c - s.K; to[m] = (e @ R.T if k else e) + s.K; hit[m] = True
        if slack: near.save(x, d, hold | hit)
        i = np.flatnonzero(hit); return i if p is None else p[i], to[i]
    @staticmethod
    def flips(U, Vt):
        """回転に直すとき裏返す要素（det(U)·det(Vt) < 0）。U・Vt は直交行列で行列式が ±1 なので、LU 分解をせず三重積の符号で決めても同じ"""
        t = lambda m: m[:, 0, 0] * (m[:, 1, 1] * m[:, 2, 2] - m[:, 1, 2] * m[:, 2, 1]) - m[:, 0, 1] * (m[:, 1, 0] * m[:, 2, 2] - m[:, 1, 2] * m[:, 2, 0]) + m[:, 0, 2] * (m[:, 1, 0] * m[:, 2, 1] - m[:, 1, 1] * m[:, 2, 0]); return t(U) * t(Vt) < 0
    @staticmethod
    def svds(pool, team, Fd):
        """np.linalg.svd(Fd) を team 本のスレッドで分ける。行列は1つずつ独立に解かれるので、分け方で値は変わらない。毎回すべての終わりを待つ
        分けるのは特異値分解だけ。ほかの短い numpy の計算まで分けると、GIL の取り合いで遅くなる（実測）"""
        if team == 1: return np.linalg.svd(Fd)
        m = len(Fd); cut = [m * k // team for k in range(team + 1)]; U, sg, Vt = np.empty((m, 3, 3)), np.empty((m, 3)), np.empty((m, 3, 3))
        def work(a, b): U[a:b], sg[a:b], Vt[a:b] = np.linalg.svd(Fd[a:b])
        jobs = [pool.submit(contextvars.copy_context().run, work, a, b) for a, b in zip(cut[1:-1], cut[2:])]; work(0, cut[1])      # numpy の誤差の扱い（errstate）も引き継ぐ
        for j in jobs: j.result()
        return U, sg, Vt
    @classmethod
    def _turn(cls, U, sg, Vt):
        # 判定結果を一度だけ行番号に変換し、両方の配列へ同じ補正を適用する。
        neg = np.flatnonzero(cls.flips(U, Vt))
        U[neg, :, 2] *= -1
        sg[neg, 2] *= -1

    def solve(s, degs, step=5., it=20, say=False, wc=8.):
        team = max(1, min(CREW, cores(), len(s.T) // SHARE))
        if team == 1: return s.steps(None, 1, degs, step, it, say, wc)
        with ThreadPoolExecutor(team) as pool: return s.steps(pool, team, degs, step, it, say, wc)      # スレッドは、この solve の中だけで使って片づける。team - 1 本が特異値分解、1本が行列の分解
    def steps(s, pool, team, degs, step, it, say, wc):
        x = s.X.copy(); out = {}; pr = 0.; area = np.linalg.norm(np.cross(*(lambda q: (q[s.f[:, 1]] - q[s.f[:, 0]], q[s.f[:, 2]] - q[s.f[:, 0]]))(s.B @ x)), axis=1).sum() / 2; B = s.bw.sum(0); base = s.A + diags(B); lu = splu(base.tocsc()); d = 0.
        GT, wr, wv = s.Gm.T, s.wr[:, None, None], s.wv[:, None, None]; b0 = b1 = lu2 = None; dp = gp = None; near = Near(s.S1)      # b0・b1: 今の lu2 を作ったときの触れた点。dp・gp: 前の角度と、その行き先
        spare = max(1, min(team, cores() - 1))      # 行列の分解と重なる回の、特異値分解の本数。分解に1コア空ける（同じコアを取り合うと、遅れた1本を全員が待つ）。結果は同じ
        def split(Sa, Sat): return splu((base + wc * (Sat @ Sa)).tocsc())
        for d in np.arange(step, max(degs) + .1, step):
            g0, g1 = gp if dp == d - step else s.goals(d - step), s.goals(d); dp, gp = d, g1; x = x + sum((s.bw[k] > 0)[:, None] * (g1[k] - g0[k]) for k in range(5)); rhs0 = sum(s.bw[k][:, None] * g1[k] for k in range(5)); act = np.zeros(0, int); n = it * (3 if min(abs(d - q) for q in degs) < .1 else 1)
            near.slack = 0.      # 角度を変えた直後は大きく動くので、一覧を作らない
            for i in range(n):
                job = None
                if i % 4 == 0:
                    # 触れた点は x だけで決まるので、先に調べる。行列の分解を始めておき、四面体の計算と同時に進める
                    a0, t0 = s.touch(x, d); a1, t1 = s.keep(x, d, near); act = np.r_[a0, a1]
                    # 触れた点が、今の lu2 を作ったときと同じなら、行列も同じ。分解し直さずに使い回す
                    if len(act) and not (lu2 is not None and np.array_equal(a0, b0) and np.array_equal(a1, b1)):
                        b0, b1 = a0, a1; Sa = vstack([s.S[a0], s.S1[a1]]).tocsr(); Sat = Sa.T
                        if pool is None: lu2 = split(Sa, Sat)
                        else: job = pool.submit(contextvars.copy_context().run, split, Sa, Sat)
                Fd = (s.Gm @ x).reshape(-1, 3, 3).transpose(0, 2, 1); U, sg, Vt = s.svds(pool, team if job is None else spare, Fd); s._turn(U, sg, Vt); R = U @ Vt; y = np.maximum(sg, .05)
                y = _volume_stretches(y)
                tgt = _targets(R, U, Vt, y, wr, wv); q = s.B @ x; rhs = rhs0 + GT @ tgt; want = s.full * (1 - LOSS * np.clip((d - 60) / 80, 0, 1)); pr = np.clip(pr + PUSH * (want - s.volume(q)) / area, 0, FIRM); rhs = rhs + s.press(x, pr, q)
                if job is not None: lu2 = job.result()      # 下で使う前に、必ず終わりを待つ
                if len(act):
                    if i % 4 == 0: to = np.concatenate([t0, t1])      # 同じ x で測ったばかりの行き先（全部の点が触れている）
                    else:
                      to = Sa @ x
                      for pick, had, o in ((s.touch, a0, 0), (lambda x, d: s.keep(x, d, near), a1, len(a0))): i2, t2 = pick(x, d); mp = np.full(max(len(s.P0), len(s.P1)), -1); mp[i2] = np.arange(len(i2)); k = mp[had]; g = np.flatnonzero(k >= 0); to[o + g] = t2[k[g]]
                    x1 = lu2.solve(rhs + wc * (Sat @ to))
                else: x1 = lu.solve(rhs)
                move = np.abs(x1 - x).max(); x = x1; near.aim(move)
                if move < .004: break
            if say and (d % 15 == 0 or d in degs): vol = s.volume(s.B @ x) / s.full; print(f"{d:5.0f}度 {i+1}回 動き {move:.4f} 触れた点 {len(act)} 体積 {vol:.3f} 圧 {pr:.2f}", flush=True)
            if min(abs(d - q) for q in degs) < .1: out[min(degs, key=lambda q: abs(q - d))] = x.copy()
        return out
