# Copyright (c) 2026 Lida
"""編集できる網目：面を押し出す・切る・つなぐ・丸める。人物・服・物・建物のどれにも使う。

    p = Poly.box((.6, .4, .3)); p.extrude("上", .05, scale=.9, name="ふた"); p.bevel(angle=40, width=.01); p.subdiv(2); part = p.part("箱", [Material("木", …)])

面の選び方（sel）：None 全部 ／ "名前" ／ {"normal": [0,0,1], "min": .7} 向き ／ {"box": [[最小],[最大]]} 場所 ／ {"near": [x,y,z], "r": .1} ／ {"mat": 1} ／
  {"not": …} ／ {"all": [条件, 条件]} ／ 面の番号の並び。操作で生まれた面には name が付き、次の操作で名前だけで選べる。脇の面は「<name>_脇」。
縁の輪（loop）：開いた縁のうち、書いた点 [x,y,z] にいちばん近い輪。
手順は JSON でも書ける（build）。{"parts": [{"name": "箱", "material": {"color": "#a07040", "role": "world"}, "steps": [["box", {"size": [.6,.4,.3]}], ["extrude", {"sel": "上", "d": .05}]]}]}
単位は m、角度は度、上は +Z。人物に付ける物は、正面 +X・本人の左 +Y。"""
import inspect, json
from pathlib import Path
import numpy as np
from . import fast
from .core.geom import Material, Tree, lin, make, unit
A3 = dict(x=0, y=1, z=2)
E3 = np.eye(3)


def turn_(deg, axis):
    a = np.radians(deg); k = unit(E3[A3[axis]] if isinstance(axis, str) else np.asarray(axis, float)); K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]]); return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def around(q, th, sides=True):
    """[[角度, 値…], …] を、一周なめらかにつないで角度 th で読む。sides で 0〜180 度だけ書いた物を反対側へ写す"""
    from scipy.interpolate import PchipInterpolator
    q = np.atleast_2d(np.asarray(q, float))
    if len(q) == 1: return np.broadcast_to(q[0, 1:], (len(th), q.shape[1] - 1)).copy()
    if sides: q = np.concatenate([q, q[(q[:, 0] > 0) & (q[:, 0] < 180)] * np.r_[-1, np.ones(q.shape[1] - 1)]])
    q = q[np.argsort(q[:, 0])]; x, y = q[:, 0], q[:, 1:]; return PchipInterpolator(np.r_[x - 360, x, x + 360], np.concatenate([y] * 3))((np.asarray(th) + 180) % 360 - 180)


def taut(r, a):
    """ぴんと張った布：角度 a ごとの半径 r を、へこみをまたぐ形（凸包）へ広げる"""
    from scipy.spatial import ConvexHull
    P = np.c_[r * np.cos(a), r * np.sin(a)]; h = P[ConvexHull(P).vertices]; n = len(h); A, B = h, np.roll(h, -1, 0); d = np.c_[np.cos(a), np.sin(a)]; e = B - A; det = d[:, None, 0] * -e[None, :, 1] + d[:, None, 1] * e[None, :, 0]
    with np.errstate(divide="ignore", invalid="ignore"): t = (A[None, :, 0] * -e[None, :, 1] + A[None, :, 1] * e[None, :, 0]) / det; u = (d[:, None, 0] * A[None, :, 1] - d[:, None, 1] * A[None, :, 0]) / det
    return np.maximum(r, np.where((u > -1e-6) & (u < 1 + 1e-6) & (t > 0), t, 0).max(1))


def _axes(P):
    """輪の点 P → 面の向き n と、その上の (n,2) の座標"""
    d = P - P.mean(0); n = unit(np.cross(d, np.roll(d, -1, 0)).sum(0) + 1e-30); u = unit(np.cross(n, E3[np.abs(n).argmin()])); return n, np.stack([d @ u, d @ np.cross(n, u)], 1)


def _x(a, b): return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def ears(X, rings):
    """平面の輪を三角に分ける（耳を順に切る）。X は点 (n,2)、rings[0] は外の輪（反時計回り）、残りは穴（時計回り）。点の番号の三角を返す"""
    L = list(rings[0]); wait = sorted((list(h) for h in rings[1:]), key=lambda h: -X[h, 0].max())
    while wait:      # 穴を、外の輪から見える点へ切れ目でつなぐ
        h = wait.pop(0); a = h[int(X[h, 0].argmax())]; E = np.array([(o[k - 1], o[k]) for o in (L, h, *wait) for k in range(len(o))]); P, Q = X[E[:, 0]], X[E[:, 1]]; order = np.argsort(((X[L] - X[a]) ** 2).sum(1), kind="stable"); best = order[0]
        for j in order:
            b = L[j]; d = X[b] - X[a]; s0, s1 = _x(d, P - X[a]), _x(d, Q - X[a]); r0, r1 = _x(Q - P, X[a] - P), _x(Q - P, X[b] - P); e0, e1 = _x(X[b] - X[L[j - 1]], X[a] - X[b]), _x(X[L[(j + 1) % len(L)]] - X[b], X[a] - X[b]); turn = _x(X[b] - X[L[j - 1]], X[L[(j + 1) % len(L)]] - X[b])
            if ((s0 * s1 < 0) & (r0 * r1 < 0)).any() or not (e0 > 0 and e1 > 0 if turn > 0 else e0 > 0 or e1 > 0): continue
            best = j; break
        k = h.index(a); L = L[:best + 1] + h[k:] + h[:k + 1] + L[best:]
    P = X[L]; n = len(L); nx, pv = np.roll(np.arange(n), -1), np.roll(np.arange(n), 1); live = np.ones(n, bool); size = float(np.ptp(P, 0).max()) ** 2 + 1e-30; out = []
    def cost(i):
        """耳なら切る線の長さ、耳でなければ無限大"""
        a, b, c = pv[i], i, nx[i]; k = _x(P[b] - P[a], P[c] - P[b])
        if k <= 1e-12 * size: return np.inf
        q = P[live]; inside = (_x(P[b] - P[a], q - P[a]) >= -1e-12 * size) & (_x(P[c] - P[b], q - P[b]) >= -1e-12 * size) & (_x(P[a] - P[c], q - P[c]) >= -1e-12 * size); same = np.zeros(len(q), bool)
        for v in (a, b, c): same |= np.abs(q - P[v]).max(1) < 1e-9 * size ** .5
        return np.inf if (inside & ~same).any() else float(((P[c] - P[a]) ** 2).sum())
    C = np.array([cost(i) for i in range(n)])
    for _ in range(n - 2):
        i = int(np.where(live, C, np.inf).argmin())
        if not np.isfinite(C[i]): k = np.flatnonzero(live); i = int(k[np.argmin([abs(_x(P[q] - P[pv[q]], P[nx[q]] - P[q])) for q in k])])      # つぶれた所は、いちばん平らな角から外す
        a, c = pv[i], nx[i]; out.append([L[a], L[i], L[c]]); live[i] = False; nx[a], pv[c] = c, a; C[a], C[c] = cost(a), cost(c)
    return out


def pieces(P):
    """1つの面（角の点 P）を、裏返りの出ない三角・四角に分ける → 角の番号の並びの一覧。元のままで描ける面は、これまでと同じ分け方"""
    n = len(P)
    if n < 4: return [list(range(n))]
    e = P[1:] - P[0]; c = np.cross(e[:-1], e[1:]); N = c.sum(0); flat = c @ N > -1e-9 * (N @ N)
    if n == 4:
        if flat.all(): return [[0, 1, 2, 3]]
        e = P[[2, 3, 0]] - P[1]; d = np.cross(e[:-1], e[1:]); return [[1, 2, 3, 0]] if (d @ N).min() > (c @ N).min() else [[0, 1, 2, 3]]
    return [[0, k, k + 1] for k in range(1, n - 1)] if flat.all() else ears(_axes(P)[1], [list(range(n))])


class Poly:
    def __init__(s, V=(), F=(), name="", mat=0):
        s.V = np.asarray(V, float).reshape(-1, 3); s.F = [list(map(int, f)) for f in F]; s.g = [name] * len(s.F); s.m = [mat] * len(s.F); s.sharp = {}      # sharp {(小,大): 1 で完全に角を残す}

    # ---- 始まりの形
    @classmethod
    def box(c, size=(1, 1, 1), div=(1, 1, 1), at=(0, 0, 0)):
        """箱。面の名前は 上 下 前(+x) 後(-x) 左(+y) 右(-y)"""
        s = c(); size, at = np.asarray(size, float), np.asarray(at, float)
        for ax, sg, nm in ((2, 1, "上"), (2, -1, "下"), (0, 1, "前"), (0, -1, "後"), (1, 1, "左"), (1, -1, "右")):
            u, v = (ax + 1) % 3, (ax + 2) % 3; a, b = np.meshgrid(np.linspace(-.5, .5, div[u] + 1), np.linspace(-.5, .5, div[v] + 1), indexing="ij"); P = np.zeros((a.size, 3)); P[:, ax], P[:, u], P[:, v] = .5 * sg, a.ravel(), b.ravel(); w = div[v] + 1; f = [[i * w + j, (i + 1) * w + j, (i + 1) * w + j + 1, i * w + j + 1] for i in range(div[u]) for j in range(div[v])]; s.add(c(P * size + at, f if sg > 0 else [q[::-1] for q in f], nm))
        return s.merge(1e-7)

    @classmethod
    def grid(c, size=(1, 1), div=(1, 1), at=(0, 0, 0)):
        x, y = np.meshgrid(np.linspace(-.5, .5, div[0] + 1) * size[0], np.linspace(-.5, .5, div[1] + 1) * size[1], indexing="ij"); w = div[1] + 1; return c(np.c_[x.ravel(), y.ravel(), 0 * x.ravel()] + at, [[i * w + j, (i + 1) * w + j, (i + 1) * w + j + 1, i * w + j + 1] for i in range(div[0]) for j in range(div[1])], "面")

    @classmethod
    def sheet(c, rows, closed=False, name="面"):
        """点の列を並べて張った面。rows[行][列]。closed で列の終わりと始まりをつなぐ（筒）"""
        R = np.asarray(rows, float); n, w = R.shape[:2]; k = w if closed else w - 1; return c(R.reshape(-1, 3), [[i * w + j, i * w + (j + 1) % w, (i + 1) * w + (j + 1) % w, (i + 1) * w + j] for i in range(n - 1) for j in range(k)], name)

    @classmethod
    def lathe(c, profile, n=24, at=(0, 0, 0), start=0., sweep=360.):
        """輪郭 [[半径, 高さ], …]（下から上）を縦の軸のまわりに回す。半径 0 の端は閉じる"""
        q = np.asarray(profile, float); full = abs(sweep) >= 360; a = np.radians(start + np.linspace(0, sweep, n + (not full), endpoint=not full)); R = np.stack([np.c_[r * np.cos(a), r * np.sin(a), 0 * a + z] for r, z in q]) + at; return c.sheet(R, full, "側").merge(1e-7)

    @classmethod
    def cylinder(c, r=.5, h=1., n=24, top=None, at=(0, 0, 0)):
        t = r if top is None else top; s = c.lathe([[r, 0], [t, h]], n, at); s.fill([at[0], at[1], at[2] + h], "上"); s.fill(at, "下"); return s

    @classmethod
    def sphere(c, r=.5, div=4, at=(0, 0, 0)):
        """四角面だけの球"""
        s = c.box((2, 2, 2), (div,) * 3); s.V = unit(np.tan(s.V * np.pi / 4)) * r + at; s.g = ["面"] * len(s.F); return s

    @classmethod
    def tube(c, path, r=.02, n=8, closed=False, up=(0, 0, 1), flat=1.):
        """道に沿った筒。r は1つか、点ごと。flat は断面の縦の倍率"""
        P = np.asarray(path, float); m = len(P); r = np.broadcast_to(np.asarray(r, float), (m,)); T = unit(np.roll(P, -1, 0) - np.roll(P, 1, 0) if closed else np.gradient(P, axis=0)); X = np.zeros_like(P); u = np.asarray(up, float); u = u if abs(unit(u) @ T[0]) < .95 else np.array([1., 0, 0]); X[0] = unit(np.cross(u, T[0]))
        for i in range(1, m): X[i] = unit(X[i - 1] - T[i] * (X[i - 1] @ T[i]))
        if closed: e = np.cross(T[0], X[0]); k = unit(X[-1] - T[0] * (X[-1] @ T[0])); w = np.arctan2(k @ e, k @ X[0]); X = np.stack([X[i] * np.cos(-w * i / m) + np.cross(T[i], X[i]) * np.sin(-w * i / m) for i in range(m)])
        Y = np.cross(T, X); a = np.linspace(0, 2 * np.pi, n, endpoint=False); R = P[:, None] + r[:, None, None] * (np.cos(a)[None, :, None] * X[:, None] + flat * np.sin(a)[None, :, None] * Y[:, None]); s = c.sheet(np.concatenate([R, R[:1]]) if closed else R, True, "側").merge(1e-7)
        if not closed: s.fill(P[0], "始"); s.fill(P[-1], "終")
        return s

    @classmethod
    def skirt(c, waist, hem, tiers=(1.,), folds=20, depth=.012, lift=.010, scallop=.012, cols=144, rows=6, sides=True, seed=1, overlap=.35, flare=1., lobes=0, vary=.35, puff=0., lining=False, even=.6, curl=0., calm=None):
        """段のあるスカート・マント・カーテン。waist と hem は [[角度, 半径, 高さ], …]（角度 0 が正面、左右対称なら 0〜180 だけ書く）。
        tiers は各段の裾の位置（腰 0〜裾 1）。[[角度, 位置], …] と書けば角度で変わる（前だけ段を減らすなど）。folds ひだの数、depth 裾でのひだの深さ、lift 下の段から浮かせる量、scallop 裾の波、overlap 上の段の下へもぐる割合、flare 1 より小さいと腰ですぐ広がる、
        lobes 裾の丸い波の数（0 なら波はひだに合わせる）、vary ひだの幅の不ぞろいさ 0〜.45、puff 各段の裾を外へ浮かせ、付け根を内へ入れる量（段の影がはっきり出る）、lining 一番下の段を腰から始める（内側から見たとき1枚の裏地に見える）、even 腰の側の列を等間隔へ戻す割合、curl 裾をひだに合わせて上下させる量、calm ひだの細かさ [[角度, 割合], …]（裾が急に奥へ回る所を .3 ほどにすると、ひだが詰まって見えない）"""
        rng = np.random.default_rng(seed); g0 = np.linspace(-180, 180, 1441)[:-1]; h0 = around(hem, g0, sides); q = np.stack([h0[:, 0] * np.cos(np.radians(g0)), h0[:, 0] * np.sin(np.radians(g0)), h0[:, 1]], 1); ln = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.r_[q, q[:1]], axis=0), axis=1))]; f0 = np.linspace(0, 1, cols, endpoint=False); th = np.interp(f0 * ln[-1], ln, np.r_[g0, 180.]); tw = th + (f0 * 360 - 180 - th) * even      # 列は裾の長さで等間隔に置く（急に奥へ回る所でも、ひだの幅がそろう）
        W, H = around(waist, tw, sides), around(hem, th, sides); q_ = around([[a, b, b] for a, b in calm], th, sides)[:, 0] if calm else np.ones(cols); fg = np.r_[0, np.cumsum(q_)][:-1] / q_.sum(); s = c(); last = np.zeros(cols); over = []; aw, ah = np.radians(tw), np.radians(th); Hx = np.stack([H[:, 0] * np.cos(ah), H[:, 0] * np.sin(ah)], 1); Wx = np.stack([W[:, 0] * np.cos(aw), W[:, 0] * np.sin(aw)], 1); tg = np.roll(Hx, -1, 0) - np.roll(Hx, 1, 0); from scipy.ndimage import gaussian_filter1d; tg = gaussian_filter1d(tg, cols / 90, axis=0, mode="wrap"); out = unit(np.c_[tg[:, 1], -tg[:, 0]]); ow = np.stack([np.cos(aw), np.sin(aw)], 1)
        for k, e in enumerate(tiers):
            e = around(e, th, sides)[:, 0] if np.ndim(e) else np.full(cols, float(e)); n = folds + 3 * k; j = rng.uniform(-vary, vary, n); big = np.interp(fg * n, np.arange(n + 1), np.r_[(e_ := rng.uniform(1 - 1.25 * vary, 1 + .7 * vary, n)), e_[0]]); ph = np.interp(fg * n, np.arange(n + 1), np.r_[j, j[0]]); a2 = 2 * np.pi * (fg * n + ph); fold = (np.cos(a2) + .22 * np.cos(2 * a2 + .6)) * big; m2 = lobes or n; wave = np.abs(np.sin(np.pi * (fg * m2 + rng.uniform(0, 1)))) ** .8; up = np.clip(last - overlap * np.maximum(e - last, .12), 0, None) if k and not (lining and k == len(tiers) - 1) else np.zeros(cols); R, U_, Q_, Y_ = [], [], [], []
            for t in np.linspace(0, 1, rows + 1):
                u = up + (e - up) * t; v = (u ** flare)[:, None]; g = t ** .75; mid = Wx + (Hx - Wx) * v; o = unit(ow * (1 - v) + out * v); d = lift * (len(tiers) - 1 - k) * np.minimum(1, u * 5) + puff * (1 - (1 - t) ** 2.2 - .5) * np.minimum(1, u * 6) + depth * g * fold * (.7 + .3 * u); z = W[:, 1] + (H[:, 1] - W[:, 1]) * u - scallop * g * wave * (t > .5) * (2 * t - 1) + curl * fold * t ** 4; U_.append(u); Q_.append(d); R.append(z); Y_.append((mid, o))
            U_, Q_ = np.array(U_), np.array(Q_)
            for uu, rr in over:      # 上の段の下にある所は、必ず内側。境は段差にせず、なだらかに外へ出す
                lim = np.stack([np.interp(U_[:, i], uu[:, i], rr[:, i], left=9, right=9) for i in range(cols)], 1) - .0065; cutn = np.maximum(Q_ - lim, 0); from scipy.ndimage import gaussian_filter; Q_ = np.minimum(Q_ - gaussian_filter(cutn, (1.6, 1.2), mode=("nearest", "wrap")), lim)
            R = [np.c_[m_ + o_ * d_[:, None], z] for (m_, o_), d_, z in zip(Y_, Q_, R)]
            s.add(c.sheet(np.array(R), True, f"段{k + 1}")); last = e; over.append((U_, Q_))
        s.flip(); return s

    @classmethod
    def wear(c, axis, top, bottom, gap=.004, shape=None, most=None, tight=True, soft=1., rows=16, cols=96, sides=True, name="布", bumps=(), flare=None, bridge=None, span=None, hug=0., corset=None, press=.01, edge=None, against=None):
        """体に沿う服を起こす（胴着・袖・手袋・襟・靴下・腰巻き）。axis は通す軸 [始まり, 終わり]（骨の名前か [x,y,z]）。
        top・bottom は縁の位置 [[角度, 軸の上の位置 m], …]。角度は 0 が正面、90 が（軸を上向きに見て）左。軸の上の位置は始まりから測る。
        gap は体から浮かせる量（数か [[位置, 量], …]）。shape は、これより細くしない外形 [[位置, 前, 横, 後ろ], …]。most はこれより太くしない半径。tight 1 で胸の谷間などのへこみをまたいで張り、0 で体の丸みに沿う（間の値でも、高さごとの [[位置, 値], …] でもよい）。
        soft は体の細かい凹凸を布に出さない度合い（大きいほど張った布になる）。
        bumps は丸いふくらみ [[角度, 位置, 広がり m, 高さ m], …]。flare は裾の広がり [[角度, 量 m], …]（付け根 0 から裾へ増える）。
        bridge は、軸に沿って布が曲がれるいちばんきつい へこみの半径 m（0.12 など）。胸の下のような急なへこみに貼り付かず、またいで張る。[[角度, 半径], …] と書くと、向きごとに変えられる（大きいほど、その向きの縦の線がまっすぐ張る）。
        span は、同じことを横向きにする半径 m（0.05 など。高さごとの [[位置, 値], …] でもよい）。谷間のような狭い縦の溝が、布に細い筋で出ない。hug の範囲（縁の近く）は体に沿ったまま。
        hug は、上の縁からその長さ m の間で布を体へ戻す（縦にまたいだ分とならした分を外す）。胸の上のような斜面で、縁が体から浮かない
        corset は、コルセットのように締めて決める外形 [[位置, 前, 横, 後ろ], …]（軸からいちばん遠い所まで m。決めない所は None）。断面の形は保ったまま、太い所は締め、細い所は張る。表の外では 3cm で元の形へ戻る。体へ食い込んでよいのは press m まで
        edge は [すき間 m, 幅 m]。上の縁から 幅 の間で、布を肌のすぐ上まで寄せる（縁が肌から浮かない）。すき間を [[角度, すき間], …] と書くと向きごとに変えられ、負の値で肌へ食い込ませる"""
        if against is None: raise ValueError("人物がありません。作品の models/ に置いたときだけ使えます")
        at = lambda q: np.asarray(against["at"][q] if isinstance(q, str) else q, float); A, B = map(at, axis); d = unit(B - A); f = E3[0] - d * d[0]; f = unit(f if np.linalg.norm(f) > .2 else E3[2] - d * d[2]); s = np.cross(d, f); th = np.linspace(-180, 180, cols, endpoint=False); a = np.radians(th); D = np.cos(a)[:, None] * f + np.sin(a)[:, None] * s; T, U = around(top, th, sides)[:, 0], around(bottom, th, sides)[:, 0]; tree = _surface(against, "体"); lo, hi = min(T.min(), U.min()), max(T.max(), U.max()); Z = np.linspace(lo, hi, max(rows * 3, 24)); G = np.interp(Z, *np.asarray(gap, float).T) if np.ndim(gap) else np.full(len(Z), float(gap)); R = np.zeros((len(Z), cols)); near, skin = R.copy(), R.copy()
        pull = np.interp(Z, *np.asarray(tight, float)[np.argsort(np.asarray(tight, float)[:, 0])].T) if np.ndim(tight) else np.full(len(Z), float(tight))
        distances = tree.ray(A + d * Z[:, None, None], D, .6)[0]
        for i, z in enumerate(Z):
            r = distances[i]; q = np.isfinite(r); r = (np.interp(np.arange(cols), np.flatnonzero(q), r[q], period=cols) if q.any() else np.zeros(cols)) + G[i]; r = np.minimum(r, most) if most else r
            near[i], skin[i] = r - G[i] * .5, r - G[i]
            if pull[i] and (r > 0).all(): r = r + (taut(r, a) - r) * pull[i]
            if shape is not None: q = np.asarray(shape, float); q = q[np.argsort(q[:, 0])]; x, y, w = (np.interp(z, q[:, 0], q[:, k]) for k in (1, 2, 3)); r = np.maximum(r, 1 / np.sqrt((np.cos(a) / np.where(np.cos(a) > 0, x, w)) ** 2 + (np.sin(a) / y) ** 2))
            R[i] = r
        close = R.copy()
        if span:      # 横の輪の上で玉を転がす。深い谷をまたいだ分だけ、布が前へ残る
            sp = np.interp(Z, *np.asarray(sorted(span), float).T) if np.ndim(span) else np.full(len(Z), float(span))
            for i, r in enumerate(R):
                if (r > 0).all() and sp[i] > 0: x = np.abs((a[:, None] - a[None] + np.pi) % (2 * np.pi) - np.pi) * np.median(r); q = x * x / (2 * sp[i]); R[i] = ((r[None] - q).max(1)[None] + q).min(1)
        if bridge:      # 半径 bridge の玉を外から転がした形（へこみだけが埋まる）
            q = ((Z[:, None] - Z[None]) ** 2)[..., None] / (2 * (around(bridge, th, sides)[:, 0] if np.ndim(bridge) else np.full(cols, float(bridge)))); R = ((R[None] - q).max(1)[None] + q).min(1); R = np.stack([r + (taut(r, a) - r) * f if f and (r > 0).all() else r for r, f in zip(R, pull)])
        from scipy.ndimage import gaussian_filter, map_coordinates
        k = soft * cols / 96; R = gaussian_filter(R, (1.2 * soft * len(Z) / 48, k), mode=("nearest", "wrap")); 
        def clear(R, near=near):      # 体に当たる所を、まわりごとなだらかに外へ出す。1回で切り上げると、いちばん出た所のまわりに角の輪が残る
            for _ in range(40):
                q = np.maximum(near - R, 0)
                if q.max() < 2e-5: break
                g = gaussian_filter(q, (1.5 * soft, 1.5 * k), mode=("nearest", "wrap")); R = R + g * min(1.6 if _ == 0 else 1., q.max() / g.max())
            return np.maximum(R, near)
        R = clear(R)
        if hug: w = np.clip((Z[:, None] - (T[None] - hug)) / hug, 0, 1); w = w * w * (3 - 2 * w); close = clear(gaussian_filter(close, (.4 * soft, k), mode=("nearest", "wrap"))); R = R + (np.minimum(close, R) - R) * w
        for g, z, w, e in bumps: h = (th - g + 180) % 360 - 180; R = R + e * np.exp(-((np.radians(h)[None] * R) ** 2 + (Z[:, None] - z) ** 2) / (2 * w * w))
        if corset:      # 高さごとに、断面を前・横・後ろの寸法へ縮め伸ばす
            q = np.array([[np.nan if v is None else v for v in r] for r in sorted(corset, key=lambda r: r[0])], float); F = np.ones((len(Z), 3))
            for j in range(3):
                g = np.isfinite(q[:, j + 1])
                if not g.any(): continue
                X = R * (np.abs(np.sin(a)) if j == 1 else np.maximum(np.cos(a) * (1 - j), 0))[None]; u, v = q[g, 0], q[g, j + 1]; m = np.maximum(u[0] - Z, Z - u[-1]); m = np.clip(1 - m / .03, 0, 1); F[:, j] = 1 + (np.interp(Z, u, v) / np.maximum(X.max(1), 1e-6) - 1) * m * m * (3 - 2 * m)
            for i in range(len(Z)):
                x, y = R[i] * np.cos(a), R[i] * np.sin(a); x, y = x * np.where(x > 0, F[i, 0], F[i, 2]), y * F[i, 1]; g = np.arctan2(y, x); o = np.argsort(g); R[i] = np.interp(a, g[o], np.hypot(x, y)[o], period=2 * np.pi)
            R = clear(gaussian_filter(R, (.6 * soft, .6 * k), mode=("nearest", "wrap")), skin - press)
        if edge: e = (around(edge[0], th, sides)[:, 0] if np.ndim(edge[0]) else np.full(cols, float(edge[0])))[None]; w = np.clip(1 - (T[None] - Z[:, None]) / edge[1], 0, 1); w = w * w * (3 - 2 * w); q = clear(gaussian_filter(skin + e, (.4 * soft, k), mode=("nearest", "wrap")), skin + np.where(e > 0, e * .5, e)); R = R + (q - R) * w
        if bridge is not None and np.ndim(bridge):      # 縁を寄せた後でも、縦の線がまっすぐ張るように、縁から下だけをもう一度またぐ（縁より上の体のふくらみは見ない）
            b = around(bridge, th, sides)[:, 0]; f = np.clip((b - .03) / .07, 0, 1); q = np.stack([np.interp(np.minimum(Z, T[j]), Z, R[:, j]) for j in range(cols)], 1); u = ((Z[:, None] - Z[None]) ** 2)[..., None] / (2 * b); q = ((q[None] - u).max(1)[None] + u).min(1); q = gaussian_filter(q, (2.2 * soft, k), mode=("nearest", "wrap")); R = R + (np.maximum(q, skin - press) - R) * f[None]
        # 体が出る所は、まわりごとなだらかに広げる
        L_ = around(flare, th, sides)[:, 0] if flare else np.zeros(cols); t = np.linspace(0, 1, rows + 1); P = np.stack([(lambda z: A + d * z[:, None] + D * map_coordinates(R, [np.interp(z, Z, np.arange(len(Z))), np.arange(cols)], order=1, mode="nearest")[:, None] + D * (L_ * k ** 1.6)[:, None])(T + (U - T) * k) for k in t]); s_ = c.sheet(P, True, name); n = s_.normal(); m = s_.center(); out = ((m - (A + ((m - A) @ d)[:, None] * d)) * n).sum(1).sum() > 0; return s_ if out else s_.flip()

    @classmethod
    def under(c, top, bottom, gap=.003, soft=6, bridge=0., wave=0., front=1., name="布", against=None):
        """肌にぴったり沿う下ばき（ペチパンツ・スパッツ・タイツ）。高さ bottom〜top（m）の体の面を写し、gap だけ浮かせる。股で左右の脚に分かれる形も、そのまま作れる。soft は体の細かい凹凸を布に出さない度合い。
        bridge（m）を書くと、体のまん中からその幅までは、へこみに入り込まず、またいで張る。
        wave（mm）を書くと、それより短い凹凸を最後に磨いて消す（halo/body/polish.py）。肌の細かい凹凸や、またいだ範囲の境の筋が布に出ない。
        front（0〜1）を書くと、体の前側だけ、またぐ量と磨く量をこの割合にする。足の付け根の線が、布で埋まらずに残る"""
        if against is None: raise ValueError("人物がありません。作品の models/ に置いたときだけ使えます")
        if not top > bottom: raise ValueError("top は bottom より高くしてください")
        if not 0 <= front <= 1: raise ValueError("front は 0〜1 です")
        V, T = np.asarray(against["V"], float), np.asarray(against["T"]); z = V[T][:, :, 2]; arm = np.abs(V[T][:, :, 1]).min(1) > .30; out, F = [], []
        for t in T[(z.max(1) > bottom) & (z.min(1) < top) & ~arm]:
            P = [V[i] for i in t]
            for h, sg in ((top, 1), (bottom, -1)):
                Q = []
                for a, b in zip(P, P[1:] + P[:1]):
                    u, v = sg * (h - a[2]), sg * (h - b[2])
                    if u >= 0: Q.append(a)
                    if u * v < 0: lo, hi, x, y = (a, b, u, v) if tuple(a) < tuple(b) else (b, a, v, u); Q.append(lo + (hi - lo) * (x / (x - y)))
                P = Q
                if len(P) < 3: break
            if len(P) >= 3: F.append(list(range(len(out), len(out) + len(P)))); out += P
        s = c(out, F, name).merge(1e-6); tree = Tree(V, T); edge = np.unique(np.concatenate([np.asarray(l) for l in s.loops()])) if len(s.F) else np.zeros(0, int)
        E = np.unique(np.sort(np.array([(a, b) for f in s.F for a, b in zip(f, f[1:] + f[:1])]), 1), axis=0); dg = np.maximum(np.bincount(E.ravel(), minlength=len(s.V)), 1)[:, None]; fan = np.array([[f[0], f[k], f[k + 1]] for f in s.F for k in range(1, len(f) - 1)]); fn = np.cross(s.V[fan[:, 1]] - s.V[fan[:, 0]], s.V[fan[:, 2]] - s.V[fan[:, 0]]); vn = np.zeros_like(s.V); [np.add.at(vn, fan[:, k], fn) for k in range(3)]; X = s.V + unit(vn) * gap; z0 = X[edge, 2].copy() if len(edge) else None
        for _ in range(int(soft)):
            A = np.zeros_like(X); np.add.at(A, E[:, 0], X[E[:, 1]]); np.add.at(A, E[:, 1], X[E[:, 0]]); Y = X + .5 * (A / dg - X); q, f = tree.near(Y)[:2]; N = np.cross(V[T[f, 1]] - V[T[f, 0]], V[T[f, 2]] - V[T[f, 0]]); N = unit(N); d = ((Y - q) * N).sum(1); X = Y + N * np.maximum(gap * .8 - d, 0)[:, None]
        ahead = lambda X: 1 - (1 - front) * np.clip((X[:, 0] - .005) / .03, 0, 1)      # 前側ほど front に近づく
        if bridge > 0:      # まん中のへこみだけを外へ埋める（出っ張りは削らない）
            w = np.clip((bridge * 1.5 - np.abs(X[:, 1])) / (bridge * .5), 0, 1) * ahead(X)
            for k in range(120):
                if k % 10 == 0: fn = np.cross(X[fan[:, 1]] - X[fan[:, 0]], X[fan[:, 2]] - X[fan[:, 0]]); vn = np.zeros_like(X); [np.add.at(vn, fan[:, j], fn) for j in range(3)]; vn = unit(vn); vn[:, 1:] *= [.15, .3]      # 左右へ大きく動かすと、谷の両側の点が真ん中で行き違い、細いひだになる
                A = np.zeros_like(X); np.add.at(A, E[:, 0], X[E[:, 1]]); np.add.at(A, E[:, 1], X[E[:, 0]]); X = X + vn * (np.maximum(((A / dg - X) * vn).sum(1), 0) * w)[:, None]
            hold = np.ones(len(X)); hold[edge] = 0
            for k in range(80):      # またいだ所は点が詰まるので、面に沿って間隔をそろえる（形はほぼ変わらない）
                if k % 10 == 0: fn = np.cross(X[fan[:, 1]] - X[fan[:, 0]], X[fan[:, 2]] - X[fan[:, 0]]); vn = np.zeros_like(X); [np.add.at(vn, fan[:, j], fn) for j in range(3)]; vn = unit(vn)
                A = np.zeros_like(X); np.add.at(A, E[:, 0], X[E[:, 1]]); np.add.at(A, E[:, 1], X[E[:, 0]]); d = A / dg - X; X = X + (d - vn * (d * vn).sum(1)[:, None]) * (.5 * w * hold)[:, None]
        if wave > 0:
            from .body.polish import free, solve; from scipy.spatial import cKDTree
            m = np.clip(cKDTree(X[edge]).query(X)[0] / .025, 0, 1) if len(edge) else np.ones(len(X)); m = m * m * (3 - 2 * m) * free(X, fan) * ahead(X)
            for _ in range(3):      # 磨く → 肌より外へ出す、をくり返す
                X = solve(X, fan, np.full(len(X), wave / 1000), m); q, f = tree.near(X)[:2]; N = unit(np.cross(V[T[f, 1]] - V[T[f, 0]], V[T[f, 2]] - V[T[f, 0]])); d = ((X - q) * N).sum(1); X = X + N * np.maximum(gap * .7 - d, 0)[:, None]
        s.V = X
        if len(edge): s.V[edge, 2] = np.where(np.abs(z0 - top) < np.abs(z0 - bottom), top, bottom)
        return s

    @classmethod
    def trim(c, lines, on, view="front", n=8, flat=.75, lift=.6, mirror=False, start=None, grow=1., keep=.12, against=None):
        """服や体の面に載せる飾りの線（銀の縁・刺しゅう・縫い目）。lines は [[[横, 高さ, 太さ（半径 m）], …], …]（halo/trace.py が設定画から読んだ形）。
        on は載せる部品の名前（並びも可）。view は線を描いた向き front・back・left・right。lift は太さに対する浮き、flat は断面のつぶし、keep より急に奥へ跳んだ所で線を切る、start は光線の始まりの距離"""
        if against is None: raise ValueError("載せる相手がありません。作品の models/ に置いたときだけ使えます")
        V, T = _of(against, on); tree = Tree(V, T); d, r, up = VIEW[view]; s = c(); q = V[T]; N = unit(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])); L = [np.array(l, float) for l in lines]; L += [l * [-1, 1, 1] for l in L if abs(l[:, 0]).max() > .004] if mirror else []
        from scipy.ndimage import gaussian_filter1d, median_filter
        for l in L:
            O = l[:, :1] * r + l[:, 1:2] * up + d * (start or 2.5); t, f = tree.ray(O, np.broadcast_to(-d, O.shape), 3.); ok = np.isfinite(t) & (f >= 0); near_ = np.interp(np.arange(len(l)), np.flatnonzero(ok), t[ok]) if ok.sum() > 3 else t; med = median_filter(near_, 7, mode="nearest") if ok.sum() > 3 else t; bad = ~ok | (np.abs(near_ - med) > .006); fix = np.array([bad[max(0, k - 5):k].any() * 0 + (ok[max(0, k - 6):k].any() and ok[k + 1:k + 7].any()) for k in range(len(l))]); t = np.where(bad & fix, med, t); f = np.where(f < 0, 0, f); g_ = np.flatnonzero(ok); f = np.where(ok, f, f[g_[np.abs(g_[None] - np.arange(len(l))[:, None]).argmin(1)]] if len(g_) else f); ok = ok | (bad & fix); i = 0
            while i < len(l):
                if not ok[i]: i += 1; continue
                j = i + 1
                while j < len(l) and ok[j] and abs(t[j] - t[j - 1]) < keep * .1 + 3 * np.linalg.norm(l[j, :2] - l[j - 1, :2]): j += 1
                if j - i >= 4:
                    P = O[i:j] - d * t[i:j, None]; n_ = N[f[i:j]]; n_ = n_ * np.where((n_ @ d)[:, None] < 0, -1, 1); n_ = unit(gaussian_filter1d(n_, 4., axis=0, mode="nearest")); w = l[i:j, 2] * grow; P = np.stack([gaussian_filter1d(np.pad(P[:, k], 8, mode="reflect", reflect_type="odd"), 2.2)[8:-8] if len(P) > 9 else P[:, k] for k in range(3)], 1); P = P + n_ * (w * lift)[:, None]; X = unit(np.cross(n_, unit(np.gradient(P, axis=0)))); a = np.linspace(0, 2 * np.pi, n, endpoint=False); R = P[:, None] + w[:, None, None] * (np.cos(a)[None, :, None] * X[:, None] + flat * np.sin(a)[None, :, None] * n_[:, None]); o = c.sheet(R, True, "飾り"); o.fill(P[0], "始"); o.fill(P[-1], "終"); s.add(o)
                i = j
        return s

    @classmethod
    def collar(c, center, top, join, out, gap=.004, rows=(8, 10), cols=120, sides=True, name="襟", against=None):
        """首を囲む立ち襟と、肩へ広がる掛け布。center は首の軸 [x, y]、top・join は [[角度, 高さ], …]（立ち襟の上の縁・首の付け根）、out は付け根から外への長さ [[角度, 長さ], …]（0 なら立ち襟だけ）。肩の面へは上から載せる"""
        th = np.linspace(-180, 180, cols, endpoint=False); a = np.radians(th); D = np.stack([np.cos(a), np.sin(a), 0 * a], 1); o = np.r_[np.asarray(center, float)[:2], 0.]; tree = Tree(np.asarray(against["V"], float), np.asarray(against["T"])); T, J, U = (around(q, th, sides)[:, 0] for q in (top, join, out)); from scipy.ndimage import gaussian_filter1d as G
        def hit(z): h = tree.ray(o + E3[2] * z[:, None], D, .3)[0]; g = np.isfinite(h); return G(np.interp(np.arange(cols), np.flatnonzero(g), h[g], period=cols), 2, mode="wrap") + gap
        R = []
        for t in np.linspace(0, 1, rows[0] + 1): z = T + (J - T) * t; R.append(o + D * (hit(z) + .006 * (1 - t) ** 2)[:, None] + E3[2] * z[:, None])
        if U.max() > 0:      # 付け根から、体の面の上を外へ歩く
            V, F = np.asarray(against["V"], float), np.asarray(against["T"]); p = R[-1]
            for i, e in enumerate(R):      # 肩へ上がる首の付け根で、肌が出ないようにする
                q, f = tree.near(e)[:2]; n = unit(np.cross(V[F[f, 1]] - V[F[f, 0]], V[F[f, 2]] - V[F[f, 0]])); R[i] = e + n * np.maximum(gap - ((e - q) * n).sum(1), 0)[:, None]
            p = R[-1]
            for _ in range(rows[1]):
                w = unit(D - E3[2] * .55); q, f = tree.near(p)[:2]; n = unit(np.cross(V[F[f, 1]] - V[F[f, 0]], V[F[f, 2]] - V[F[f, 0]])); n = unit(G(n, 2, axis=0, mode="wrap")); w = unit(w - n * (w * n).sum(1, keepdims=True)); e = p + w * (U / rows[1])[:, None]; q, f = tree.near(e)[:2]; p = G(q + n * gap, 1., axis=0, mode="wrap"); R.append(p)
        s = c.sheet(np.array(R), True, name); n, m = s.normal(), s.center(); return s if ((m - o) * n * [1, 1, 0]).sum() + n[:, 2].sum() * .02 > 0 else s.flip()

    @classmethod
    def pump(c, piece="upper", side="L", heel=(.040, .027), throat=.60, back=.052, low=.032, toe=.016, room=.0035, sole=.007, against=None):
        """パンプス。足の形を前後に輪切りにして包む。piece は upper 甲・sole 底・heel かかと。heel かかとの幅 [上, 下]、throat 口の前の端（かかと0〜つま先1）、back・low 後ろと横の縁の高さ、toe つま先の余り"""
        at = against["at"]; F, B = (np.asarray(at[f"{n}.{side}"], float) for n in ("Foot", "Toes")); V = np.asarray(against["V"], float); q = V[(np.abs(V[:, 1] - F[1]) < .058) & (V[:, 2] < F[2] - .012) & (V[:, 1] * F[1] > 0)]; x0, x1 = q[:, 0].min(), q[:, 0].max(); n = 44; t = .5 - .5 * np.cos(np.linspace(0, np.pi, n)); xs = x0 - .004 + (x1 - x0 + .004 + toe) * t; from scipy.ndimage import gaussian_filter1d as G
        def cutx(f, x): p = q[np.abs(q[:, 0] - np.clip(x, x0 + .006, x1 - .012)) < .009]; return f(p)
        lo = G(np.array([cutx(lambda p: p[:, 2].min(), x) for x in xs]), 2.); hi = G(np.array([cutx(lambda p: p[:, 2].max(), x) for x in xs]), 2.); yl = np.array([cutx(lambda p: p[:, 1].min(), x) for x in xs]); yh = np.array([cutx(lambda p: p[:, 1].max(), x) for x in xs]); yc, w = G((yl + yh) / 2, 3.), G((yh - yl) / 2, 2.) + room; s = (xs - xs[0]) / (xs[-1] - xs[0]); tip = np.clip((s - .50) / .50, 0, 1); w = np.where(s > .50, np.interp(.50, s, w) * np.maximum(1 - tip ** 1.9, 0) ** .62, w); w = w * np.sqrt(np.clip(s / .11, 0, 1) * (2 - np.clip(s / .11, 0, 1))); yc = np.where(s > .7, np.interp(.7, s, yc) + (yc - np.interp(.7, s, yc)) * .4, yc); floor = lo.min() - .001; lo = np.maximum(lo - .001, floor) + .004 * tip ** 2.5
        if piece == "sole": g = np.linspace(0, 2 * np.pi, 28, endpoint=False); return c.sheet(np.stack([np.stack([0 * g + xs[i], yc[i] + (w[i] * .74 + .0002) * np.cos(g), lo[i] - sole * .35 + sole * .65 * np.sign(np.sin(g)) * np.abs(np.sin(g)) ** .5], 1) for i in range(n)]), True, "底").fill([xs[0], yc[0], lo[0]]).fill([xs[-1], yc[-1], lo[-1]])
        if piece == "heel":
            g = np.linspace(0, 2 * np.pi, 24, endpoint=False); e = lambda v: np.sign(v) * np.abs(v) ** .6; a, b = heel; top = np.interp(xs[0] + a * .5, xs, lo) + .002; z = np.linspace(top, floor - sole, 8); u = np.linspace(0, 1, 8); r = a / 2 + (b - a) / 2 * u ** .55; return c.sheet(np.stack([np.stack([xs[0] + .003 + .004 * u[i] + r[i] + r[i] * e(np.cos(g)), yc[3] + r[i] * .95 * e(np.sin(g)), 0 * g + z[i]], 1) for i in range(8)]), True, "かかと").fill([xs[0], yc[3], z[0]]).fill([xs[0], yc[3], z[-1]]).flip()
        top = np.where(s < throat, lo + .085, hi + room); top = np.interp(s, [0, throat - .12, throat, .80, 1], [lo[0] + back * 1.25, np.interp(throat - .12, s, hi) + .012, np.interp(throat, s, hi) + room, np.interp(.80, s, hi) + room * 1.2, floor + .020]); top = np.maximum(G(top, 1.5), lo + .012); top = lo + (top - lo) * np.clip(np.sqrt(np.clip((1 - s) / .10, 0, 1)), .03, 1); rim = lo + np.interp(s, [0, .16, .40, throat], [back, back * .86, low, np.interp(throat, s, top - lo)]); hh, zc = (top - lo) / 2, (top + lo) / 2; m = 33; R = []
        for i in range(n):
            k = np.clip((s[i] - (throat - .22)) / .22, 0, 1); k = k * k * (3 - 2 * k); a1 = np.arccos(np.clip(-(rim[i] - zc[i]) / hh[i], -1, 1)); g = np.linspace(-1, 1, m) * (a1 + (np.pi - a1) * k); e = lambda v, p: np.sign(v) * np.abs(v) ** p; hz_ = np.clip((1 - e(np.cos(g), .80)) / 2, 0, 1); R.append(np.stack([0 * g + xs[i] - .007 * np.sin(np.pi * np.clip(hz_ * 1.3, 0, 1)) * max(0, 1 - s[i] / .14), yc[i] + w[i] * e(np.sin(g), .95), zc[i] - hh[i] * e(np.cos(g), .92)], 1))
        o = c.sheet(np.array(R), False, "甲").merge(2e-4); N, C_ = o.normal(), o.center(); return o if ((C_ - [0, np.median(yc), np.median(zc)]) * N * [0, 1, 1]).sum() > 0 else o.flip()

    @classmethod
    def patch(c, top, bottom, on, view="front", gap=.004, rows=14, cols=60, soft=3., fold=0., folds=5, mirror=True, name="布", against=None):
        """設定画で見た輪郭のまま、面の上へ載せる1枚の布（前垂れ・エプロン・胸当て・ワッペン）。top・bottom は上と下の縁 [[横, 高さ], …]（mirror なら右半分だけ書く）。凹凸は soft でならして、下の形へ食い込まないように載せる"""
        from scipy.ndimage import gaussian_filter, maximum_filter
        d, r, up = VIEW[view]; f = lambda q: (lambda q: q[np.argsort(q[:, 0])])(np.array(q + [[-a, b] for a, b in q if a > 1e-6] if mirror else q, float)); A, B = f(top), f(bottom); h0, h1 = min(A[0, 0], B[0, 0]), max(A[-1, 0], B[-1, 0]); h = np.linspace(h0, h1, cols + 1); za, zb = np.interp(h, *A.T), np.interp(h, *B.T); t = np.linspace(0, 1, rows + 1)[:, None]; Y = np.broadcast_to(h, (rows + 1, cols + 1)); Z = za + (zb - za) * t; O = Y[..., None] * r + Z[..., None] * up + d * 2.5; k = Tree(*_of(against, on)).ray(O.reshape(-1, 3), np.broadcast_to(-d, (O.size // 3, 3)), 3.)[0].reshape(Y.shape); x = np.where(np.isfinite(k), 2.5 - k, np.nan); x = np.where(np.isnan(x), np.nanmin(x), x); s_ = gaussian_filter(maximum_filter(x, 3), soft, mode="nearest"); s_ = s_ + max(0., float((x - s_).max())) * .0 + gaussian_filter(np.maximum(x - s_, 0), soft * .6, mode="nearest") * 1.8; x = np.maximum(s_, x) + gap + fold * np.cos(np.pi * 2 * folds * (h - h0) / (h1 - h0)) * t ** 1.5
        o = c.sheet(Y[..., None] * r + Z[..., None] * up + x[..., None] * d, False, name); return o if (o.normal() @ d).sum() > 0 else o.flip()

    @classmethod
    def band(c, on, axis, at, r=.003, out=0., n=8, flat=.8, sides=True, cols=72, reach=.35, against=None):
        """体や服のまわりを一周する帯（ベルト・腕輪・交差するリボン）。at は [[角度, 軸の上の位置], …]。on の面へ外から当てて、その上に載せる。reach は軸から面を探す距離（脚のように隣がある所は短くする）"""
        P = against["at"]; q = lambda x: np.asarray(P[x] if isinstance(x, str) else x, float); A, B = map(q, axis); d = unit(B - A); f = E3[0] - d * d[0]; f = unit(f if np.linalg.norm(f) > .2 else E3[2] - d * d[2]); s = np.cross(d, f); th = np.linspace(-180, 180, cols, endpoint=False); a = np.radians(th); D = np.cos(a)[:, None] * f + np.sin(a)[:, None] * s; C = A + d * around(at, th, sides); V, T = _of(against, on); t, _ = Tree(V, T).ray(C + D * reach, -D, reach); h = reach - t; g = np.isfinite(h); h = np.interp(np.arange(cols), np.flatnonzero(g), h[g], period=cols); from scipy.ndimage import gaussian_filter1d; h = np.maximum(h, gaussian_filter1d(h, 3, mode="wrap")); h = gaussian_filter1d(h + gaussian_filter1d(np.maximum(h - gaussian_filter1d(h, 3, mode="wrap"), 0), 3, mode="wrap") * 1.5, 1.5, mode="wrap") + out + r * .6; return c.tube(C + D * h[:, None], r, n, True, tuple(d), flat)

    @classmethod
    def piping(c, on, r=.002, n=8, near=None, reach=.1, flat=1., even=.004, against=None):
        """前に作った部品の縁に沿う丸い縁取り。even m より細かいがたつきはならす。near を書くと、その点に近い縁だけ"""
        L = [np.asarray(l) for x in ([on] if isinstance(on, str) else on) for l in against.get("rims", {}).get(x, [])]; s = c()
        if not L: raise ValueError(f"「{on}」に縁がありません")
        for l in L:
            if near is not None and np.linalg.norm(l - near, axis=1).min() > reach: continue
            q = np.r_[l, l[:1]]; e = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; m = max(12, int(e[-1] / max(r * 1.6, .003))); t = np.linspace(0, e[-1], m, endpoint=False); P = np.stack([np.interp(t, e, q[:, k]) for k in range(3)], 1); from scipy.ndimage import gaussian_filter1d; P = gaussian_filter1d(P, even / (e[-1] / m), axis=0, mode="wrap") if even else P; s.add(c.tube(P, r, n, True, flat=flat))
        return s

    @classmethod
    def gem(c, at, size, on, view="front", depth=.4, lift=.3, frame=0., mirror=False, kite=.5, face=.5, against=None):
        """面に載せるひし形の宝石。at [横, 高さ]、size [幅, 高さ]、kite 上の角の長さの割合、depth 幅に対する厚み、frame 縁取りの太さ（材質1番）、face は面の傾きより正面へ向ける割合"""
        d, r, up = VIEW[view]; V, T = _of(against, on); tree = Tree(V, T); s = c()
        for g in (1, -1) if mirror else (1,):
            O = r * at[0] * g + up * at[1] + d * 2.5; t, f = tree.ray(O[None], -d[None], 3.)
            if not np.isfinite(t[0]): raise ValueError(f"宝石 {at} の下に「{on}」がありません")
            q = V[T[f[0]]]; k = unit(np.cross(q[1] - q[0], q[2] - q[0])); k = k if k @ d > 0 else -k; k = unit(k * (1 - face) + d * face); y = unit(up - k * (up @ k)); x = np.cross(y, k); w, h = size; e = w * depth; o = O - d * t[0] + k * e * lift; E = [(0, h * kite), (-w / 2, 0), (0, -h * (1 - kite)), (w / 2, 0)]; ring = lambda m, z: [o + x * a * m + y * b * m + k * z for a, b in E]; s_ = c(ring(1, 0) + ring(.52, e * .5) + ring(.8, -e * .5), [[j, (j + 1) % 4, 4 + (j + 1) % 4, 4 + j] for j in range(4)] + [[4, 5, 6, 7]] + [[8 + j, 8 + (j + 1) % 4, (j + 1) % 4, j] for j in range(4)] + [[11, 10, 9, 8]], "石")
            if (np.cross(s_.V[1] - s_.V[0], s_.V[5] - s_.V[0]) @ k) < 0 and (s_.normal()[4] @ k) < 0: s_.flip()
            s.add(s_)
            if frame:
                L = [o + x * a * 1.12 + y * b * 1.10 for a, b in E]; Q = np.concatenate([np.linspace(L[j], L[(j + 1) % 4], 7)[:-1] for j in range(4)]); F = c.tube(Q, frame, 8, True, tuple(k)); F.m = [1] * len(F.F); s.add(F)
        return s

    @classmethod
    def petal(c, length=.1, width=.05, cup=.2, curl=20., tip=.5, base=.35, rows=8, cols=6, name="花びら"):
        """1枚の花びら・葉・羽根・飾り布。根元が原点、+Z へ伸び、表が +X。cup 幅方向の反り、curl 先が外（+X）へ倒れる角度、tip とがり具合 0 丸い〜1 とがる、base 根元の幅の割合"""
        t = np.linspace(0, 1, rows + 1); w = width / 2 * (base * (1 - t) ** 2 + (1 - base * (1 - t) ** 2) * np.sin(np.pi * np.clip(t, 0, 1) ** .8) ** (.55 + .6 * tip)); w[-1] = 0; b = np.radians(curl) * t; dt = length / rows; Z = np.r_[0, np.cumsum(np.cos((b[1:] + b[:-1]) / 2) * dt)]; X = np.r_[0, np.cumsum(np.sin((b[1:] + b[:-1]) / 2) * dt)]; u = np.linspace(-1, 1, cols + 1); R = np.stack([np.stack([X - cup * w * v * v * np.cos(b), w * v, Z + cup * w * v * v * np.sin(b)], 1) for v in u], 1); return c.sheet(R, False, name).merge(1e-6)

    @classmethod
    def outline(c, points, name="面"):
        """囲んだ線の内側を1枚の面にする（反時計回りが表）"""
        return c(points, [range(len(points))], name)

    # ---- 調べる
    def normal(s, i=None):
        return fast.normal(s.V, s.F if i is None else [s.F[j] for j in i])

    def center(s, i=None): return fast.center(s.V, s.F if i is None else [s.F[j] for j in i])

    def edges(s, faces=None):
        """{(小,大): [(面, 角), …]}。角 k の辺は f[k]→f[k+1]"""
        E = {}
        for i in range(len(s.F)) if faces is None else faces:
            f = s.F[i]; [E.setdefault((min(a, b), max(a, b)), []).append((i, k)) for k, (a, b) in enumerate(zip(f, f[1:] + f[:1]))]
        return E

    def pick(s, sel=None):
        """選んだ面の番号"""
        n = len(s.F); every = np.arange(n)
        if sel is None: return every
        if isinstance(sel, str):
            r = np.array([i for i, g in enumerate(s.g) if g == sel], int)
            if not len(r): raise ValueError(f"面の名前 {sel!r} がありません（今あるのは {'、'.join(sorted(set(filter(None, s.g))))}）")
            return r
        if not isinstance(sel, dict):
            try: r = np.unique(np.asarray([x + 0 for x in sel], int))
            except TypeError: raise ValueError(f"選び方が分かりません: {sel}（名前・条件・面の番号の並びのどれかで書いてください）") from None
            if not len(r): raise ValueError("選んだ面が1つもありません（番号の並びが空です）")
            if r[0] < 0 or r[-1] >= n: raise ValueError(f"面の番号 {int(r[0] if r[0] < 0 else r[-1])} はありません（0〜{n - 1}）")
            return r
        r = np.ones(n, bool); bad = set(sel) - {"name", "normal", "min", "box", "near", "r", "mat", "not", "all"}
        if bad: raise ValueError(f"知らない選び方です: {'、'.join(bad)}")
        if "name" in sel: r &= np.isin(every, s.pick(sel["name"]))
        if "normal" in sel: r &= s.normal() @ unit(np.asarray(sel["normal"], float)) >= sel.get("min", .7)
        if "box" in sel: C = s.center(); r &= ((C >= np.min(sel["box"], 0)) & (C <= np.max(sel["box"], 0))).all(1)
        if "near" in sel and "r" in sel: r &= np.linalg.norm(s.center() - sel["near"], axis=1) <= sel["r"]
        if "mat" in sel: r &= np.isin(s.m, s._mat(sel["mat"]))
        if "not" in sel: r &= ~np.isin(every, s.pick(sel["not"]))
        for q in sel.get("all", ()): r &= np.isin(every, s.pick(q))
        r = np.flatnonzero(r)
        if not len(r): raise ValueError(f"条件に合う面がありません: {json.dumps(sel, ensure_ascii=False, default=str)}{s._hint(sel)}")
        if "near" in sel and "r" not in sel:      # ほかの条件に合う面の中で、いちばん近い1枚
            C = s.center(r); d = np.linalg.norm(C - sel["near"], axis=1); k = np.flatnonzero(d <= d.min() + 1e-7); r = r[k]
            if len({tuple(f[(a := f.index(min(f))):] + f[:a]) for f in (s.F[i] for i in r)}) > 1: raise ValueError(f"{sel['near']} に同じ近さの面が {len(r)} 枚あり、1枚に決まりません（{'、'.join(f'{q} 向き {v}' for q, v in zip(s._at(C[k][:4]), s._at(s.normal(r[:4]), 2)))}）。normal か r を足してください")
        return r

    def _mat(s, q): return [q]
    @staticmethod
    def _at(X, n=4): return [[round(float(a), n) + 0. for a in x] for x in np.atleast_2d(X)]

    def _hint(s, sel):
        """見つからないとき、直し方の分かる場所を添える"""
        if not len(s.F): return "。面が1つもありません"
        C = s.center()
        if "near" in sel: d = np.linalg.norm(C - sel["near"], axis=1); i = int(d.argmin()); return f"。いちばん近い面は {s._at(C[i])[0]} で、{d[i] * 1000:.1f}mm 離れています"
        if "box" in sel: b = np.array(sel["box"], float).reshape(2, 3); d = np.linalg.norm(np.maximum(np.maximum(b.min(0) - C, C - b.max(0)), 0), axis=1); i = int(d.argmin()); return f"。いちばん近い面は {s._at(C[i])[0]} で、箱から {d[i] * 1000:.1f}mm 離れています（面の中心の範囲 {s._at(C.min(0))[0]}〜{s._at(C.max(0))[0]}）"
        return ""

    def loops(s, closed=False):
        """開いた縁の輪（面の向きに沿った順）。面のつながりが乱れた形では、途中で切れた並びも混ざる。closed で、ひと回りした輪だけにする"""
        nx = {}
        for i, k in fast.rim(s.F): f = s.F[i]; nx.setdefault(f[k], []).append(f[(k + 1) % len(f)])
        out = []
        while nx:
            a = next(iter(nx)); o = [a]
            while True:
                q = nx[o[-1]]; b = q.pop(0)
                if not q: del nx[o[-1]]
                if b == a or b not in nx: break
                o.append(b)
            if not closed or b == a and len(o) > 2: out.append(o)
        return out

    def loop(s, near=None):
        """点 near にいちばん近い、開いた縁の輪。縁の上の点でも、輪の中心でもよい"""
        L = s.loops(True); C = np.array([s.V[q].mean(0) for q in L]).reshape(-1, 3); tell = lambda k: "、".join(f"{len(L[i])}点で中心 {s._at(C[i])[0]}" for i in list(k)[:6])
        if not L: raise ValueError("開いた縁がありません" if not s.loops() else "開いた縁はありますが、ひと回りした輪になっていません（面のつながりが乱れています）")
        if near is None:
            if len(L) > 1: raise ValueError(f"開いた縁が {len(L)} 本あり、1本に決まりません（{tell(range(len(L)))}）。近くの点 [x, y, z] を書いてください")
            return L[0]
        rim = np.array([np.linalg.norm(s.V[q] - near, axis=1).min() for q in L]); mid = np.linalg.norm(C - near, axis=1); R = np.array([np.linalg.norm(s.V[q] - c, axis=1).mean() for q, c in zip(L, C)]); on = np.flatnonzero(rim < .02 * R + 1e-6)
        for d, k in ((rim, on), (mid, np.arange(len(L)))):      # 縁の上の点なら、その縁。そうでなければ、中心の近い縁
            if not len(k): continue
            k = k[np.argsort(d[k], kind="stable")]
            if len(k) > 1 and d[k[0]] >= .9 * d[k[1]] - 1e-9: raise ValueError(f"{near} に同じくらい近い縁が2本あり、1本に決まりません（{tell(k[:2])}）。使う縁の上の点を書いてください")
            return L[k[0]]

    def check(s):
        """壊れていないかの確認"""
        E = s.edges(); n = len(s.F); turned = sum(1 for (a, b), L in E.items() if len(L) == 2 and s.F[L[0][0]][L[0][1]] == s.F[L[1][0]][L[1][1]]); area = [np.linalg.norm(sum(np.cross(s.V[f[k - 1]] - s.V[f[0]], s.V[f[k]] - s.V[f[0]]) for k in range(2, len(f)))) for f in s.F]
        return dict(面=n, 点=len(s.V), 四角面=round(sum(len(f) == 4 for f in s.F) / max(n, 1), 3), 開いた辺=sum(len(L) == 1 for L in E.values()), 三面以上の辺=sum(len(L) > 2 for L in E.values()), 向きの食い違い=turned, つぶれた面=int(sum(a < 1e-12 for a in area)))

    # ---- 内側の道具
    def add(s, o):
        """別の網目を同じ部品へ足す（つながない）"""
        n = len(s.V); s.V = np.concatenate([s.V, o.V]); s.F += [[a + n for a in f] for f in o.F]; s.g += o.g; s.m += o.m; s.sharp.update({(a + n, b + n): v for (a, b), v in o.sharp.items()}); return s

    def _new(s, P, of=None, on=None):
        """点を足す。of は元になった点（番号の並び、または (番号, 番号, 割合) で2点の間。None の所は場所で決める）、on は元の面の上での場所（P を面から離して置くとき）。できた部品への操作（halo/carry.py）が値の受け継ぎに使う"""
        n = len(s.V); s.V = np.concatenate([s.V, np.asarray(P, float).reshape(-1, 3)]); return list(range(n, len(s.V)))
    def _face(s, f, g, m): s.F.append(list(map(int, f))); s.g.append(g); s.m.append(m)

    def _drop(s, faces):
        d = set(map(int, faces)); k = [i for i in range(len(s.F)) if i not in d]; s.F, s.g, s.m = [s.F[i] for i in k], [s.g[i] for i in k], [s.m[i] for i in k]

    def relief(s, sheet, view, cam, box, color=None, boost=1., detail=5, times=3, blur=2.5, feather=1.5, max=8, shift=(0, 0), sym=True, against=None):
        """設定画の法線の絵から、布の面の起伏（張り・しわ・胸の下の弧など）を直接起こす。書き方は halo/body/emboss.py。作品の models/ に置いたときだけ使える"""
        from types import SimpleNamespace
        from .body import emboss
        if not (against or {}).get("folder"): raise ValueError("設定画（design/）がありません。作品の models/ に置いたときだけ使えます")
        T = np.array([(f[0], f[i], f[i + 1]) for f in s.F for i in range(1, len(f) - 1)]); o = SimpleNamespace(V=s.V, T=T, weld=None, W={}); emboss.apply(SimpleNamespace(face=o), dict(sheet=sheet, view=view, cam=cam, box=box, boost=boost, detail=detail, times=times, blur=blur, feather=feather, max=max, shift=shift, sym=sym, **({"color": color} if color else {})), against["folder"]); s.V = o.V; return s

    def tidy(s):
        """使っていない点と、角が2つ以下の面を外す"""
        ok = []
        for i, f in enumerate(s.F):
            q = [a for k, a in enumerate(f) if a != f[k - 1]]; s.F[i] = q
            if len(set(q)) > 2: ok.append(i)
        s.F, s.g, s.m = [s.F[i] for i in ok], [s.g[i] for i in ok], [s.m[i] for i in ok]; u = np.unique([a for f in s.F for a in f]).astype(int); r = np.full(len(s.V), -1); r[u] = np.arange(len(u)); s.V = s.V[u]; s.F = [[int(r[a]) for a in f] for f in s.F]; s.sharp = {(int(min(r[a], r[b])), int(max(r[a], r[b]))): v for (a, b), v in s.sharp.items() if r[a] >= 0 and r[b] >= 0}; return s

    def _rim(s, sel):
        """選んだ面のまとまりの縁：点ごとの (前の点, 次の点, 面の向き)"""
        E = s.edges(sel); nx, pv = {}, {}
        for L in E.values():
            if len(L) == 1: f = s.F[L[0][0]]; k = L[0][1]; a, b = f[k], f[(k + 1) % len(f)]; nx.setdefault(a, []).append(b); pv.setdefault(b, []).append(a)
        N = {}
        for i, n in zip(sel, s.normal(sel)): [N.__setitem__(a, N.get(a, 0) + n) for a in s.F[i]]
        return nx, pv, {a: unit(n + 1e-30) for a, n in N.items()}

    def _pinch(s, sel):
        """選んだ面が1点だけで触れ合う所で、面のまとまりごとに別の点を使わせる → {仮の点: 元の点}。同じ点のまま押し出すと、間の辺に4枚の面が集まる"""
        nx, _, _ = s._rim(sel); tight = {a for a, q in nx.items() if len(q) > 1}
        if not tight: return {}
        E, back = s.edges(sel), {}
        for a in sorted(tight):
            C = [i for i in sel if a in s.F[i]]; up = {i: i for i in C}
            def top(i):
                while up[i] != i: i = up[i]
                return i
            for i in C:
                f = s.F[i]; k = f.index(a)
                for b in (f[(k + 1) % len(f)], f[k - 1]):
                    L = E.get((min(a, b), max(a, b)), ())
                    if len(L) == 2:
                        for j, _ in L: up[top(j)] = top(i)
            fan = {}; [fan.setdefault(top(i), []).append(i) for i in C]
            for G in list(fan.values())[1:]:
                q = s._new(s.V[a], [a])[0]; back[q] = a
                for i in G: s.F[i] = [q if x == a else x for x in s.F[i]]
        return back

    def _unpinch(s, back):
        if back: s.F = [[back.get(a, a) for a in f] for f in s.F]; s.tidy()

    def _inward(s, nx, pv, N, w):
        """縁の点を、面の内側へ w だけ寄せる動き {点: (3,)}"""
        D = {}
        for a in nx:
            t = [(unit(s.V[b] - s.V[a]), 1) for b in nx[a]] + [(unit(s.V[a] - s.V[b]), -1) for b in pv.get(a, [])]; I = np.array([unit(np.cross(N[a], d) + 1e-30) for d, _ in t]); m = unit(I.mean(0) + 1e-30); D[a] = m * w / max(float(np.mean(I @ m)), .35)
        return D

    def _shrink(s, sel, U, D, nx={}):
        """縁の動き D で裏返る面・逆向きになる縁の辺（w より小さいまとまりで、反対側まで突き抜けた所）があれば、その縁だけ動きを縮める"""
        R = [(a, b) for a in nx for b in nx[a]]
        at = {a: i for i, a in enumerate(U)}; F = [[at[a] for a in s.F[i]] for i in sel]; n = s.normal(sel)
        for _ in range(16):
            bad = np.flatnonzero((fast.normal(np.array([s.V[a] + D.get(a, 0) for a in U]), F) * n).sum(1) < .05); go = {U[a] for i in bad for a in F[i]} & set(D)
            go |= {x for a, b in R if (e := s.V[b] - s.V[a]) @ (e + D.get(b, 0) - D[a]) < .05 * (e @ e) for x in (a, b) if x in D}
            if not go: break
            for a in go: D[a] = D[a] * .6

    # ---- 面を作る
    def extrude(s, sel=None, d=0., vec=None, scale=1., steps=1, name=None, each=False, mat=None):
        """押し出す。d は面の向きへの長さ（負でへこむ）、vec は決まった向き、scale は先の大きさ、steps は段の数。each で1面ずつばらばらに"""
        sel = s.pick(sel)
        if each:
            keep = [name or s.g[i] for i in sel]
            for i, g in zip(list(sel), keep): s.extrude([i], d, vec, scale, steps, g, False, mat)
            return s
        back = s._pinch(sel)
        for _ in range(steps):
            nx, pv, N = s._rim(sel); n = s.normal(sel); T = {}
            for i, q in zip(sel, n):
                for a in s.F[i]: T.setdefault(a, []).append(q)
            U = sorted(T); P = s.V[U] + (np.array([N[a] / max(float(np.mean(np.array(T[a]) @ N[a])), .35) for a in U]) * d / steps if d else 0) + (0 if vec is None else np.asarray(vec, float) / steps); c = P.mean(0); P = c + (P - c) * np.asarray(scale, float) ** (1 / steps); r = dict(zip(U, s._new(P, U)))
            for a in list(nx):
                for b in nx[a]: i = next(i for i, k in s.edges_of(sel, a, b)); s._face([a, b, r[b], r[a]], (name or s.g[i]) + "_脇" if (name or s.g[i]) else "脇", s.m[i] if mat is None else mat)
            for i in sel: s.F[i] = [r[a] for a in s.F[i]]; s.g[i] = name or s.g[i]
        s._unpinch(back); return s

    def edges_of(s, sel, a, b):
        for i in sel:
            f = s.F[i]
            if a in f and f[(f.index(a) + 1) % len(f)] == b: yield i, f.index(a)

    def inset(s, sel=None, w=.01, d=0., name=None, each=False, mat=None):
        """面の内側に、w だけ小さい面を作る。d を付けると同時に押し出す。w が面より大きくて裏返る所だけは、裏返らない幅まで縮める"""
        sel = s.pick(sel)
        if each: [s.inset([i], w, d, name, False, mat) for i in list(sel)]; return s
        back = s._pinch(sel); nx, pv, N = s._rim(sel); D = s._inward(nx, pv, N, w); U = sorted({a for i in sel for a in s.F[i]}); s._shrink(sel, U, D, nx); P = np.array([s.V[a] + D.get(a, 0) for a in U]); r = dict(zip(U, s._new(P + np.array([N[a] for a in U]) * d, [None if a in D else a for a in U], P)))
        for a in list(nx):
            for b in nx[a]: i = next(i for i, k in s.edges_of(sel, a, b)); s._face([a, b, r[b], r[a]], s.g[i] + "_枠" if s.g[i] else "枠", s.m[i])
        for i in sel:
            s.F[i] = [r[a] for a in s.F[i]]; s.g[i] = name or s.g[i]
            if mat is not None: s.m[i] = mat
        s._unpinch(back); return s

    def extend(s, near=None, vec=None, scale=1., out=0., steps=1, name="延長"):
        """開いた縁を延ばして面を足す。vec 向き、scale 輪の中心からの倍率、out 外へ広げる量"""
        L = s.loop(near); src = next(i for i, k in s.edges_of(range(len(s.F)), L[0], L[1]))
        for _ in range(steps):
            P = s.V[L]; c = P.mean(0); Q = c + (P - c) * scale ** (1 / steps) + (0 if vec is None else np.asarray(vec, float) / steps)
            if out: f = P - c; f[:, 2] = 0; Q = Q + unit(f + 1e-12) * out / steps
            r = s._new(Q, L); [s._face([L[(k + 1) % len(L)], L[k], r[k], r[(k + 1) % len(L)]], name, s.m[src]) for k in range(len(L))]; L = r
        return s

    def fill(s, near=None, name="ふた", mat=None):
        """開いた縁を1枚の面でふさぐ"""
        L = s.loop(near); src = next(i for i, k in s.edges_of(range(len(s.F)), L[0], L[1])); s._face(L[::-1], name, s.m[src] if mat is None else mat); return s

    def bridge(s, a, b, steps=1, name="橋", bulge=0., mat=None, look="mix"):
        """2つの開いた縁の輪を面でつなぐ。点の数が違ってもよい。steps は間の段の数。mat は間の面の材質（書かなければ a の側）
        look は、できた部品の画像をどう続けるか："mix" 両側の画像の位置を割合で混ぜる（近い縁どうし向き。離れていると伸びる）、"color" 縁の色で塗る（a の色から b の色へなだらかに）、
        "a"・"b" その側の柄を、縁で折り返して続ける（柄の大きさは元のまま）、"both" まん中まで両側から続ける"""
        if look not in ("mix", "color", "a", "b", "both"): raise ValueError(f"look は mix・color・a・b・both のどれかです: {look!r}")
        A, B = s.loop(a), s.loop(b)
        if A == B: raise ValueError("同じ輪を選んでいます。a と b を、それぞれの輪の近くの点にしてください")
        A = A[::-1]; i, j = min(((x, y) for x in range(len(A)) for y in range(len(B))), key=lambda q: np.linalg.norm(s.V[A[q[0]]] - s.V[B[q[1]]])); A, B = A[i:] + A[:i], B[j:] + B[:j]; n, m = len(A), len(B); mt = s.m[s.edges()[(min(A[0], A[1]), max(A[0], A[1]))][0][0]] if mat is None else mat      # 材質は a の側から
        if n == m:
            B = min((B[k:] + B[:k] for k in range(m)), key=lambda q: np.linalg.norm(s.V[A] - s.V[q], axis=1).sum()); X = A; c = (s.V[A].mean(0) + s.V[B].mean(0)) / 2
            for k in range(1, steps + 1): t = k / steps; Y = B if k == steps else s._new((1 - t) * s.V[A] + t * s.V[B] + bulge * np.sin(np.pi * t) * unit(((1 - t) * s.V[A] + t * s.V[B]) - ((1 - t) * s.V[A].mean(0) + t * s.V[B].mean(0)) + 1e-12), (A, B, t)); [s._face([X[q], X[(q + 1) % n], Y[(q + 1) % n], Y[q]], name, mt) for q in range(n)]; X = Y
        else:
            X = A
            for k in range(1, steps): t = k / steps; u = np.arange(n) / n * m; f = np.floor(u).astype(int); w = (u - f)[:, None]; P = s.V[B][f % m] * (1 - w) + s.V[B][(f + 1) % m] * w; near = [B[int(round(q)) % m] for q in u]; q = (1 - t) * s.V[A] + t * P; Y = s._new(q + bulge * np.sin(np.pi * t) * unit(q - q.mean(0) + 1e-12), (A, near, t)); [s._face([X[z], X[(z + 1) % n], Y[(z + 1) % n], Y[z]], name, mt) for z in range(n)]; X = Y
            A0, A = A, X; i = j = 0      # 最後の段で、点の数の違いを三角で合わせる
            while i < n or j < m:
                go = j >= m or i < n and (i + 1) / n <= (j + 1) / m + 1e-9; both = i < n and j < m and abs((i + 1) / n - (j + 1) / m) < .5 / max(n, m)
                if both: s._face([A[i % n], A[(i + 1) % n], B[(j + 1) % m], B[j % m]], name, mt); i += 1; j += 1
                elif go: s._face([A[i % n], A[(i + 1) % n], B[j % m]], name, mt); i += 1
                else: s._face([A[i % n], B[(j + 1) % m], B[j % m]], name, mt); j += 1
            A = A0
        if look != "mix": s._span(A, B, look, mat)
        return s

    def _span(s, A, B, look, mat): raise ValueError("look は、できた部品（faces.json）だけで使えます。小物では材質を mat で選んでください")

    def reduce(s, near=None, vec=None, scale=1., name="減らし"):
        """開いた縁を延ばしながら、列の数を3分の1に減らす（四角面だけ）。縁の点の数は3の倍数"""
        L = s.loop(near); n = len(L)
        if n % 3: raise ValueError(f"縁の点が {n} 個です。3の倍数にしてください")
        src = next(i for i, k in s.edges_of(range(len(s.F)), L[0], L[1])); L = L[::-1]; P = s.V[L]; c = P.mean(0); go = lambda t: c + (P - c) * scale ** t + (0 if vec is None else np.asarray(vec, float) * t); half, end = go(.5), go(1.); m = n // 3; B = s._new(end[::3], L[::3]); M = s._new(np.stack([half[1::3], half[2::3]], 1).reshape(-1, 3), [L[3 * k + j] for k in range(m) for j in (1, 2)])
        for k in range(m): a = [L[(3 * k + j) % n] for j in range(4)]; b0, b1, m1, m2 = B[k], B[(k + 1) % m], M[2 * k], M[2 * k + 1]; [s._face(f, name, s.m[src]) for f in ([a[0], a[1], m1, b0], [a[1], a[2], m2, m1], [a[2], a[3], b1, m2], [b0, m1, m2, b1])]
        return s

    def solidify(s, t=.005, name="裏", inner=None):
        """薄い面に厚みを付ける。元の面が表、裏は向きの逆へ t。inner で裏だけ別の材質番号にする（裏地の色を変える）"""
        n = len(s.V); c, _, m = fast.corners(s.F); q = np.repeat(s.normal(), m, 0); N = np.stack([np.bincount(c, q[:, i], n) for i in range(3)], 1); L = s.loops(True); E = {(s.F[i][j], s.F[i][(j + 1) % len(s.F[i])]): i for i, j in fast.rim(s.F)}; own = [E[l[0], l[1]] for l in L]; k = len(s.F); done = {(a, b) for l in L for a, b in zip(l, l[1:] + l[:1])}; rest = [(a, b, i) for (a, b), i in E.items()]; s._new(s.V - unit(N + 1e-30) * t, range(n)); [s._face([a + n for a in s.F[i]][::-1], name, s.m[i] if inner is None else inner) for i in range(k)]
        for l, o in zip(L, own): [s._face([l[(q + 1) % len(l)], l[q], l[q] + n, l[(q + 1) % len(l)] + n], "縁", s.m[o]) for q in range(len(l))]
        for a, b, i in rest:
            if (a, b) not in done: s._face([b, a, a + n, b + n], "縁", s.m[i])
        return s

    def lining(s, keep=.03, name="裏"):
        """solidify で付けた裏のうち、縁から keep m より奥の見えない面を外す（体にぴったりした服の、三角形の数を減らす）"""
        from scipy.spatial import cKDTree
        at = lambda n: [i for i, k in enumerate(s.g) if k == n]; e, b = at("縁"), at(name)
        if not e or not b: raise ValueError("lining は、solidify の後に使ってください（縁と裏の面がありません）")
        c = lambda L: np.array([s.V[s.F[i]].mean(0) for i in L]); far = cKDTree(c(e)).query(c(b))[0] > keep; s._drop([i for i, f in zip(b, far) if f]); return s.tidy()

    # ---- 切る・分ける
    def loop_cut(s, at, along=None, t=(.5,), n=None):
        """点 at にいちばん近い辺から、四角面を横切って一周切る。along は切られる辺の向き。t は辺の上の位置（along の向き。書かなければ下から上、後ろから前、中央から外へ 0〜1）、n 等分でもよい"""
        t = [k / n for k in range(1, n)] if n else [t] if np.isscalar(t) else list(t); E = s.edges(); K = [e for e in E if any(len(s.F[i]) == 4 for i, _ in E[e])]
        if not K: raise ValueError("四角面がありません。loop_cut は四角面だけを横切ります（cut なら三角の面も切れます）")
        if not t or min(t) <= 0 or max(t) >= 1: raise ValueError(f"切る位置 t は 0 と 1 の間に書いてください: {t}")
        ev = np.array(K); M = s.V[ev].mean(1); d = np.linalg.norm(M - at, axis=1)
        if along is not None: d = d + 10 * (1 - np.abs(unit(s.V[ev[:, 1]] - s.V[ev[:, 0]]) @ unit(np.asarray(along, float))))
        e0 = K[int(d.argmin())]; seen, ring = {}, []; put = lambda a, b: seen.setdefault((min(a, b), max(a, b)), None) or seen.__setitem__((min(a, b), max(a, b)), dict(zip((a, b), (s_ := s._new([s.V[a] * (1 - x) + s.V[b] * x for x in t], ([a] * len(t), [b] * len(t), t)), s_[::-1])))) or seen[(min(a, b), max(a, b))]
        def side(a, b): q = seen.get((min(a, b), max(a, b))); q = q or put(a, b); return q[a]
        lo, hi = e0; g = s.V[hi] - s.V[lo]; k = next((x for x in ((g @ np.asarray(along, float),) if along is not None else (g[2], g[0], abs(s.V[hi, 1]) - abs(s.V[lo, 1]))) if abs(x) > 1e-3 * np.linalg.norm(g)), 1); lo, hi = (hi, lo) if k < 0 else (lo, hi); side(lo, hi); gone = {}
        for i0, _ in E[e0]:
            i, a, b = i0, lo, hi
            while i is not None and len(s.F[i]) == 4 and i not in gone:
                f = s.F[i]; k = f.index(a); c, d_ = (f[(k + 2) % 4], f[(k + 3) % 4]) if f[(k + 1) % 4] == b else (f[(k + 2) % 4], f[(k + 1) % 4])      # a の隣が d_、b の隣が c
                P, Q = [a, *side(a, b), b], None
                if (min(d_, c), max(d_, c)) not in seen: q = s._new([s.V[d_] * (1 - x) + s.V[c] * x for x in t], ([d_] * len(t), [c] * len(t), t)); seen[(min(d_, c), max(d_, c))] = {d_: q, c: q[::-1]}
                Q = [d_, *side(d_, c), c]; fw = f[(k + 1) % 4] == b; gone[i] = [[P[j], P[j + 1], Q[j + 1], Q[j]] if fw else [P[j + 1], P[j], Q[j], Q[j + 1]] for j in range(len(P) - 1)]; nxt = [j for j, _ in E[(min(d_, c), max(d_, c))] if j != i]; i, a, b = (nxt[0] if nxt else None), d_, c
        far = [K[k] for k in np.flatnonzero(d <= d.min() + 1e-7) if K[k] not in seen]
        if far: raise ValueError(f"{s._at(at)[0]} に同じ近さの辺があり、どの輪を切るか決まりません（辺の真ん中 {s._at(s.V[list(e0)].mean(0))[0]} と {s._at(s.V[list(far[0])].mean(0))[0]}）。切りたい辺の上の点か、along を書いてください")
        for i, L in gone.items(): [s._face(f, s.g[i], s.m[i]) for f in L]
        for (a, b), q in seen.items():      # 輪の端で、四角でない面にも点を入れて、すき間を作らない
            for i, k in E[(a, b)]:
                if i not in gone: f = s.F[i]; k = next(k for k in range(len(f)) if {f[k], f[(k + 1) % len(f)]} == {a, b}); f[k + 1:k + 1] = q[f[k]]
        s._drop(gone); return s

    def cut(s, at=(0, 0, 0), normal=(0, 0, 1), keep="both", cap=False, name="切り口"):
        """平面で切る。keep: both 両方残す／above 向きの側／below 反対側。cap で切り口をふさぐ"""
        n = unit(np.asarray(normal, float)); d = (s.V - at) @ n; d[np.abs(d) < 1e-9] = 0; M = {}
        def mid(a, b):
            k = (min(a, b), max(a, b))
            if k not in M: x = d[k[0]] / (d[k[0]] - d[k[1]]); M[k] = s._new(s.V[k[0]] * (1 - x) + s.V[k[1]] * x, ([k[0]], [k[1]], x))[0]
            return M[k]
        F, g, m, up = [], [], [], []
        for f, a_, b_ in zip(s.F, s.g, s.m):
            v = d[f]
            if (v >= 0).all() or (v <= 0).all(): F.append(f); g.append(a_); m.append(b_); up.append(v.sum() > 0 or (v == 0).all() and keep == "above"); continue
            for sg in (1, -1):
                q = []
                for k, a in enumerate(f):
                    b = f[(k + 1) % len(f)]
                    if d[a] * sg >= 0: q.append(a)
                    if d[a] * d[b] < 0: q.append(mid(a, b))
                if len(set(q)) > 2: F.append(q); g.append(a_); m.append(b_); up.append(sg > 0)
        k = range(len(F)) if keep == "both" else [i for i, u in enumerate(up) if u == (keep == "above")]; s.F, s.g, s.m = [F[i] for i in k], [g[i] for i in k], [m[i] for i in k]
        if cap and keep != "both": s._cap([L for L in s.loops(True) if np.abs((s.V[L] - at) @ n).max() < 1e-6], n if keep == "below" else -n, name)
        return s.tidy()

    def _cap(s, L, n, name):
        """平面の上の開いた縁をふさぐ。厚みのある筒や布のように輪が入れ子なら、間だけを張る"""
        E = s.edges(); key = lambda a, b: (min(a, b), max(a, b)); u = unit(np.cross(n, E3[np.abs(n).argmin()])); X = np.stack([s.V @ u, s.V @ np.cross(n, u)], 1); R = [q[::-1] for q in L]; A = [float(_x(X[q], np.roll(X[q], -1, 0)).sum()) / 2 for q in R]; m = [s.m[E[key(q[0], q[1])][0][0]] for q in L]
        def within(q, r): P, Q = X[r], np.roll(X[r], -1, 0); y = X[q[0], 1]; c = (P[:, 1] > y) != (Q[:, 1] > y); return bool((c & (X[q[0], 0] < P[:, 0] + (y - P[:, 1]) * (Q[:, 0] - P[:, 0]) / np.where(c, Q[:, 1] - P[:, 1], 1))).sum() % 2)
        hole = {}
        for i, q in enumerate(R):
            if A[i] < 0: o = [j for j in range(len(R)) if A[j] > -A[i] and within(q, R[j])]; hole.setdefault(min(o, key=lambda j: A[j]) if o else -1 - i, []).append(i)
        for i, q in enumerate(R):
            if A[i] < 0 and -1 - i not in hole: continue
            if i in hole and A[i] > 0: [s._face(f, name, m[i]) for f in ears(X, [q, *(R[j] for j in hole[i])])]
            else: s._face(q, name, m[i])

    def bevel(s, width=.01, angle=None, sel=None, name="面取り", edges=None):
        """角を面取りする。angle 度より折れた辺、または sel の面の縁。繰り返すと丸くなる"""
        E = s.edges(); N = s.normal()
        if edges is not None: B = {tuple(sorted(e)) for e in edges}
        elif sel is not None: S = set(map(int, s.pick(sel))); B = {e for e, L in E.items() if len(L) == 2 and sum(i in S for i, _ in L) == 1}
        else: a = np.cos(np.radians(30 if angle is None else angle)); B = {e for e, L in E.items() if len(L) == 2 and N[L[0][0]] @ N[L[1][0]] < a}
        if not B: raise ValueError("面取りする辺がありません（angle を小さくするか、sel を書いてください）")
        at = {}
        for i, f in enumerate(s.F): [at.setdefault(a, []).append((i, k)) for k, a in enumerate(f)]
        new, caps = {}, []; touched = {a for e in B for a in e}; key = lambda a, b: (min(a, b), max(a, b))
        for v in touched:
            C = at[v]; nxt = {}; op = {}
            for i, k in C: f = s.F[i]; nxt[f[k - 1]] = (i, k); op[f[(k + 1) % len(f)]] = (i, k)      # 入ってくる辺・出て行く辺で隣の面へ
            done = set(); fan = []
            start = [c for c in C if (lambda e: e in B or len(E[e]) == 1)(key(v, s.F[c[0]][(c[1] + 1) % len(s.F[c[0]])]))]
            for c in start or C[:1]:
                if c in done: continue
                G = [c]; done.add(c)
                while True:
                    i, k = G[-1]; p = s.F[i][k - 1]
                    if key(v, p) in B or len(E[key(v, p)]) == 1 or p not in op or op[p] in done: break
                    G.append(op[p]); done.add(op[p])
                fan.append(G)
            turn = [len(fan)]      # ひと続きに回れる束の数（点のまわりで面が切れていれば、切れた所で分ける）
            if len(fan) > 2:      # 点のまわりを回る順に並べる
                own = {c: k for k, G in enumerate(fan) for c in G}; go = [own.get(op.get(s.F[G[-1][0]][G[-1][1] - 1])) for G in fan]; left = list(range(len(fan))); order, turn = [], []
                while left:
                    k = next((k for k in left if k not in go or go.index(k) not in left), left[0]); q = []
                    while k is not None and k in left: q.append(k); left.remove(k); k = go[k]
                    order += q; turn.append(len(q))
                fan = [fan[k] for k in order]
            ids = []
            for G in fan:
                f0, k0 = G[0]; f1, k1 = G[-1]; a, b = s.F[f0][(k0 + 1) % len(s.F[f0])], s.F[f1][k1 - 1]; ua, ub = unit(s.V[a] - s.V[v]), unit(s.V[b] - s.V[v]); ba, bb = key(v, a) in B, key(v, b) in B; dist = min(np.linalg.norm(s.V[a] - s.V[v]), np.linalg.norm(s.V[b] - s.V[v]))
                if len(fan) == 1: P = s.V[v]
                elif len(G) == 1 and ba and bb: sn = max(np.linalg.norm(np.cross(ua, ub)), .3); P = s.V[v] + (ua + ub) * min(width / sn, dist * .45)
                else:
                    I = [unit(s.V[s.F[i][k - 1]] - s.V[v]) for i, k in G[:-1]]; I = I or ([ub] if ba else [ua]); u = unit(np.sum(I, 0) + 1e-30); e = ua if ba else ub; sn = max(np.linalg.norm(np.cross(u, e)), .3); P = s.V[v] + u * min(width / sn, dist * .45)
                q = s._new(P)[0]; ids.append(q); [new.__setitem__((i, k), q) for i, k in G]
            for k, n in zip(np.cumsum([0] + turn[:-1]).tolist(), turn):
                if n > 2: caps.append((ids[k:k + n][::-1], s.m[C[0][0]]))
        old = [list(f) for f in s.F]
        for (i, k), q in new.items(): s.F[i][k] = q
        for e in B: (i, k), (j, l) = E[e]; f, g = s.F[i], s.F[j]; s._face([f[(k + 1) % len(f)], f[k], g[(l + 1) % len(g)], g[l]], name, s.m[i])
        for c, k in caps: s._face(c, name, k)
        k = len(B) + len(caps); s.g[-k:] = [None] * k; s.tidy(); new = [i for i, g in enumerate(s.g) if g is None]; s.g = [name if g is None else g for g in s.g]; s._agree(new); return s

    def tangles(s, among=None):
        """3枚以上の面が集まる辺の場所 → [{"辺": 本数, "中心": [x, y, z], "広がりmm": 長さ}, …]（つながった辺ごと、本数の多い順）。among を書くと、その面が使う辺だけ"""
        L = [e for e, q in fast.crowded(s.F) if among is None or any(i in among for i, _ in q)]; up = {}
        def top(a):
            while up.setdefault(a, a) != a: a = up[a]
            return a
        for a, b in L: up[top(a)] = top(b)
        g = {}; [g.setdefault(top(a), []).append((a, b)) for a, b in L]; out = [(len(q), s.V[sorted({a for e in q for a in e})]) for q in g.values()]
        return [{"辺": n, "中心": s._at((P.min(0) + P.max(0)) / 2)[0], "広がりmm": round(float(np.linalg.norm(np.ptp(P, axis=0))) * 1000, 1)} for n, P in sorted(out, key=lambda q: -q[0])]

    def untangle(s, sel=None, flip=False):
        """3枚以上の面が集まる辺をほどく：なめらかに続く2枚ずつを組にして、同じ場所で切り離す（形は変わらない）。まったく同じ面が重なっていれば1枚にする。sel で範囲を選べる（書かなければ部品全体）。
        flip で、つながった面のうち裏返っている物を、面積の多い側の向きにそろえる"""
        S = set(range(len(s.F))) if sel is None else set(map(int, s.pick(sel))); seen, drop = {}, []
        for i, f in enumerate(s.F): j = f.index(min(f)); k = (*f[j:], *f[:j], -1, s.m[i]); drop.append(i) if k in seen and i in S else seen.setdefault(k, i)
        if drop: d = set(drop); keep = [i for i in range(len(s.F)) if i not in d]; S = {j for j, i in enumerate(keep) if i in S}; s._drop(drop)
        def pairs(e, L):
            """辺 e に集まる面を、なめらかに続く2枚ずつに分ける → [[(面, 角), …], …]"""
            t = unit(s.V[e[1]] - s.V[e[0]]); m = (s.V[e[0]] + s.V[e[1]]) / 2; D = [s.V[s.F[i]].mean(0) - m for i, _ in L]; D = [unit(q - (q @ t) * t + 1e-30) for q in D]; way = [s.F[i][k] == e[0] for i, k in L]; q = sorted((1 + float(D[a] @ D[b]) + 10 * (way[a] == way[b]), a, b) for a in range(len(L)) for b in range(a)); left, out = set(range(len(L))), []
            for _, a, b in q:
                if a in left and b in left: left -= {a, b}; out.append([L[b], L[a]])
            return out + [[L[a]] for a in sorted(left)]
        bad = {e: pairs(e, L) for e, L in fast.crowded(s.F) if any(i in S for i, _ in L)}
        if bad:
            E = s.edges(); at = {v: [] for e in bad for v in e}; sharp = dict(s.sharp); old = [list(f) for f in s.F]
            for i, f in enumerate(s.F): [at[a].append((i, k)) for k, a in enumerate(f) if a in at]
            for v, C in at.items():      # 点のまわりの面を、組になった辺だけでたどって束に分け、2つ目からの束に別の点を渡す
                up = {c: c for c in C}
                def top(c):
                    while up[c] != c: c = up[c]
                    return c
                for i, k in C:
                    f = old[i]
                    for w in (f[(k + 1) % len(f)], f[k - 1]):
                        e = (min(v, w), max(v, w)); G = next((g for g in bad[e] if any(x == i for x, _ in g)), ()) if e in bad else E[e]
                        for j, _ in G: up[top((i, k))] = top((j, old[j].index(v)))
                fan = {}; [fan.setdefault(top(c), []).append(c) for c in C]
                for G in sorted(fan.values(), key=lambda g: (-len(g), g))[1:]:
                    q = s._new(s.V[v], [v])[0]
                    for i, k in G: s.F[i][k] = q
            for i in {i for C in at.values() for i, _ in C}:
                f, g = old[i], s.F[i]
                for k in range(len(f)): a, b, x, y = f[k], f[(k + 1) % len(f)], g[k], g[(k + 1) % len(g)]; e = (min(a, b), max(a, b)); (a, b) != (x, y) and e in sharp and s.sharp.__setitem__((min(x, y), max(x, y)), sharp[e])
            for e, L in fast.crowded(s.F):      # 両端で面がひと続きの辺は、まん中に点を足して切り離す
                if not any(i in S for i, _ in L): continue
                for G in pairs(e, L)[1:]:
                    q = s._new((s.V[e[0]] + s.V[e[1]]) / 2, ([e[0]], [e[1]], .5))[0]
                    for i, _ in G: f = s.F[i]; k = next(k for k in range(len(f)) if {f[k], f[(k + 1) % len(f)]} == set(e)); s.F[i] = [q] + f[k + 1:] + f[:k + 1]
        if flip:
            E, A = s.edges(), fast.length(fast.cross_sum(s.V, s.F)); sign = np.zeros(len(s.F), int)
            for r in sorted(S):
                if sign[r]: continue
                sign[r] = 1; q = [r]
                for i in q:
                    f = s.F[i]
                    for k in range(len(f)):
                        a, b = f[k], f[(k + 1) % len(f)]; L = E[min(a, b), max(a, b)]
                        for j, l in L if len(L) == 2 else (): j != i and j in S and not sign[j] and (sign.__setitem__(j, sign[i] * (1 if s.F[j][l] != a else -1)), q.append(j))
                q = np.array(q)
                if A[q[sign[q] < 0]].sum() > A[q[sign[q] > 0]].sum(): sign[q] *= -1
                for i in q[sign[q] < 0].tolist(): s.F[i] = s.F[i][::-1]
        return s

    def _agree(s, only=None):
        """隣どうしの面の向きをそろえる。閉じた形は外向き。only を書くと、その面だけを、まわりの面に合わせる"""
        E = s.edges(); seen = np.zeros(len(s.F), bool)
        if only is not None:
            left = set(map(int, only)); seen[:] = True; seen[list(left)] = False; go = True
            while left and go:
                go = False
                for i in sorted(left):
                    f = s.F[i]; v = [1 if s.F[j][(s.F[j].index(x) + 1) % len(s.F[j])] != y else -1 for x, y in zip(f, f[1:] + f[:1]) for j, _ in E[(min(x, y), max(x, y))] if j != i and seen[j] and len(E[(min(x, y), max(x, y))]) == 2]
                    if not v: continue
                    if sum(v) < 0: s.F[i] = f[::-1]
                    seen[i] = go = True; left.discard(i)
            return s
        for a in np.argsort([-len(f) for f in s.F], kind="stable"):
            if seen[a]: continue
            st, own = [a], [a]; seen[a] = True
            while st:
                i = st.pop(); f = s.F[i]
                for x, y in zip(f, f[1:] + f[:1]):
                    for j, _ in E[(min(x, y), max(x, y))]:
                        if not seen[j]:
                            g = s.F[j]; k = g.index(x)
                            if g[(k + 1) % len(g)] == y: s.F[j] = g[::-1]
                            seen[j] = True; st.append(j); own.append(j)
            if all(len(E[(min(x, y), max(x, y))]) == 2 for i in own for x, y in zip(s.F[i], s.F[i][1:] + s.F[i][:1])) and sum(np.dot(s.V[f[0]], np.cross(s.V[f[k - 1]], s.V[f[k]])) for i in own for f in [s.F[i]] for k in range(2, len(f))) < 0:
                for i in own: s.F[i] = s.F[i][::-1]
        return s

    def delete(s, sel): s._drop(s.pick(sel)); return s.tidy()
    def keep(s, sel): k = set(map(int, s.pick(sel))); s._drop([i for i in range(len(s.F)) if i not in k]); return s.tidy()

    def merge(s, d=1e-4):
        """近い点をまとめる"""
        k, r = np.unique(np.round(s.V / d).astype(np.int64), axis=0, return_index=True, return_inverse=True)[1:]; r = r.ravel(); s.V = s.V[k]; s.F = [[int(r[a]) for a in f] for f in s.F]; s.sharp = {(int(min(r[a], r[b])), int(max(r[a], r[b]))): v for (a, b), v in s.sharp.items()}; return s.tidy()

    # ---- 丸める・そろえる
    def crease(s, angle=None, sel=None, amount=1.):
        """subdiv で角を残す辺。angle 度より折れた辺、または sel の面の縁"""
        E = s.edges(); N = s.normal()
        if sel is not None: S = set(map(int, s.pick(sel))); L_ = [e for e, L in E.items() if sum(i in S for i, _ in L) == 1]
        else: a = np.cos(np.radians(30 if angle is None else angle)); L_ = [e for e, L in E.items() if len(L) == 2 and N[L[0][0]] @ N[L[1][0]] < a]
        s.sharp.update({e: amount for e in L_}); return s

    def subdiv(s, times=1):
        """なめらかに細分する（Catmull–Clark）。面はすべて四角になる。開いた縁と crease した辺は丸めない"""
        for _ in range(times):
            E = s.edges(); K = list(E); n, m = len(s.V), len(s.F); C = s.center(); ev = np.array(K); M = s.V[ev].mean(1); bd = np.array([len(E[e]) != 2 for e in K]); w = np.array([s.sharp.get(e, 0.) for e in K]); w[bd] = 1; X = np.array([(s.V[a] + s.V[b] + C[E[(a, b)][0][0]] + C[E[(a, b)][-1][0]]) / 4 for a, b in K]); EP = M * w[:, None] + X * (1 - w[:, None]); fs, fc = np.zeros((n, 3)), np.zeros(n)
            for i, f in enumerate(s.F): fs[f] += C[i]; fc[f] += 1
            es, ec, hs, hc = np.zeros((n, 3)), np.zeros(n), np.zeros((n, 3)), np.zeros(n); [np.add.at(es, ev[:, k], M) for k in (0, 1)]; [np.add.at(ec, ev[:, k], 1) for k in (0, 1)]; h = w > .01; [np.add.at(hs, ev[h, k], s.V[ev[h, 1 - k]]) for k in (0, 1)]; [np.add.at(hc, ev[h, k], 1) for k in (0, 1)]; ec = np.maximum(ec, 1); fc = np.maximum(fc, 1); S = (fs / fc[:, None] + 2 * es / ec[:, None] + (ec[:, None] - 3) * s.V) / ec[:, None]; R = np.where((hc == 2)[:, None], (hs + 6 * s.V) / 8, S); R = np.where((hc > 2)[:, None], s.V, R); hw = np.zeros(n); [np.maximum.at(hw, ev[h, k], w[h]) for k in (0, 1)]; VP = np.where((hc >= 2)[:, None], R * hw[:, None] + S * (1 - hw[:, None]), S); at = {e: n + i for i, e in enumerate(K)}; F, g, mm, sh = [], [], [], {}
            for i, f in enumerate(s.F):
                for k, a in enumerate(f): b, c = f[(k + 1) % len(f)], f[k - 1]; F.append([a, at[(min(a, b), max(a, b))], n + len(K) + i, at[(min(a, c), max(a, c))]]); g.append(s.g[i]); mm.append(s.m[i])
            for (a, b), v in s.sharp.items():
                if (a, b) in at: sh[(a, at[(a, b)])] = sh[(b, at[(a, b)])] = v
            s.V, s.F, s.g, s.m, s.sharp = np.concatenate([VP, EP, C]), F, g, mm, sh
        return s

    def smooth(s, sel=None, times=5, amount=.5):
        """選んだ面の点を、縮まないようにならす。開いた縁は動かさない"""
        U = np.unique([a for i in s.pick(sel) for a in s.F[i]]).astype(int); E = s.edges(); ev = np.array(list(E)); n = len(s.V); go = np.zeros(n, bool); go[U] = True; go[np.unique([a for e, L in E.items() if len(L) != 2 for a in e]).astype(int)] = False; c = np.maximum(np.bincount(ev.ravel(), minlength=n), 1)[:, None]
        for i in range(2 * times): A = np.zeros((n, 3)); np.add.at(A, ev[:, 0], s.V[ev[:, 1]]); np.add.at(A, ev[:, 1], s.V[ev[:, 0]]); s.V = s.V + go[:, None] * (amount if i % 2 == 0 else -amount * .94) * (A / c - s.V)
        return s

    # ---- 動かす・増やす
    def move(s, sel=None, vec=(0, 0, 0), scale=1., turn=0., axis="z", at=None, soft=0.):
        """選んだ面を動かす・拡大・回す。at は中心（なければ選んだ所の中心）。soft は、まわりもなだらかに付いて来る幅"""
        U = np.unique([a for i in s.pick(sel) for a in s.F[i]]).astype(int); c = s.V[U].mean(0) if at is None else np.asarray(at, float); w = np.zeros(len(s.V)); w[U] = 1
        if soft:
            from scipy.spatial import cKDTree
            d = cKDTree(s.V[U]).query(s.V)[0] / soft; w = np.maximum(w, np.where(d < 1, (1 - np.clip(d, 0, 1) ** 2) ** 2, 0))
        s.V = s.V + w[:, None] * ((s.V - c) * np.asarray(scale, float) @ turn_(turn, axis).T + c + np.asarray(vec, float) - s.V); return s

    def mirror(s, axis="y", at=0., weld=1e-4):
        """反対側へ写してつなぐ"""
        k = A3[axis]; o = Poly(s.V.copy(), [f[::-1] for f in s.F]); o.g, o.m, o.sharp = list(s.g), list(s.m), dict(s.sharp); o.V[:, k] = 2 * at - o.V[:, k]; s.V[np.abs(s.V[:, k] - at) < weld, k] = at; o.V[np.abs(o.V[:, k] - at) < weld, k] = at; mid = {i for i, f in enumerate(s.F) if np.abs(s.V[f, k] - at).max() < 1e-9}; s._drop(mid); o._drop(mid); return s.add(o).merge(weld)

    def array(s, n=2, vec=(0, 0, 0), turn=0., axis="z", at=(0, 0, 0)):
        """同じ形を n 個並べる。1つごとに vec 動かし、turn 度回す"""
        b = Poly(s.V.copy(), s.F); b.g, b.m, b.sharp = list(s.g), list(s.m), dict(s.sharp)
        for i in range(1, n): o = Poly((b.V - at) @ turn_(turn * i, axis).T + at + np.asarray(vec, float) * i, b.F); o.g, o.m, o.sharp = list(b.g), list(b.m), b.sharp; s.add(o)
        return s

    def bend(s, deg=30., axis="z", up="x", at=(0, 0, 0)):
        """axis に沿って進むほど、up の側へ曲げる。deg は端から端までの角度"""
        k, u = A3[axis], A3[up]; X = s.V - at; l = np.ptp(X[:, k]); a = np.radians(deg) / max(l, 1e-9)
        if abs(a) < 1e-9: return s
        R = 1 / a; t = X[:, k] * a; r = R - X[:, u]; X[:, k], X[:, u] = r * np.sin(t), R - r * np.cos(t); s.V = X + at; return s

    def twist(s, deg=30., axis="z", at=(0, 0, 0)):
        k = A3[axis]; X = s.V - at; t = np.radians(deg) * (X[:, k] - X[:, k].min()) / max(np.ptp(X[:, k]), 1e-9); a, b = (k + 1) % 3, (k + 2) % 3; Y = X.copy(); Y[:, a], Y[:, b] = X[:, a] * np.cos(t) - X[:, b] * np.sin(t), X[:, a] * np.sin(t) + X[:, b] * np.cos(t); s.V = Y + at; return s

    def taper(s, scale=.5, axis="z", at=(0, 0, 0)):
        """axis の端で、太さを scale 倍にする"""
        k = A3[axis]; X = s.V - at; t = (X[:, k] - X[:, k].min()) / max(np.ptp(X[:, k]), 1e-9); q = 1 + (scale - 1) * t; [X.__setitem__((slice(None), j), X[:, j] * q) for j in range(3) if j != k]; s.V = X + at; return s

    def wrap(s, V, T, gap=.002, sel=None):
        """別の形（点 V・三角 T）の外側 gap へ、内へ入っている点だけを出す"""
        U = np.unique([a for i in s.pick(sel) for a in s.F[i]]).astype(int); t = Tree(np.asarray(V, float), np.asarray(T)); q, f = t.near(s.V[U])[:2]; n = unit(np.cross(V[T[f, 1]] - V[T[f, 0]], V[T[f, 2]] - V[T[f, 0]])); d = ((s.V[U] - q) * n).sum(1); s.V[U] += np.maximum(gap - d, 0)[:, None] * n; return s

    def flip(s, sel=None): [s.F.__setitem__(i, s.F[i][::-1]) for i in s.pick(sel)]; return s
    def paint(s, sel=None, mat=0): [s.m.__setitem__(i, mat) for i in s.pick(sel)]; return s
    def rename(s, sel=None, name=""): [s.g.__setitem__(i, name) for i in s.pick(sel)]; return s

    # ---- 部品にする
    def part(s, name, mats, smooth=40., **kw):
        """描画と書き出しに使う部品にする。smooth 度より折れた角は、陰影をつなげない（輪郭線はつながったまま）"""
        G, m = s.F, s.m
        if any(len(f) > 4 for f in G):      # 凹んだ多角形（切り口のふたなど）は、裏返りの出ない三角に分ける
            Z = [([f] if len(f) < 5 or len(q := pieces(s.V[f])) == len(f) - 2 and all(x[0] == 0 for x in q) else [[f[a] for a in x] for x in q]) for f in G]; m = [k for k, z in zip(m, Z) for _ in z]; G = [f for z in Z for f in z]
        V, F, W, M = fast.split(s.V, G, smooth)
        same = all(len(f) == 4 for f in F); p = make(name, V, np.array(F) if same else F, mats, m, orient=False, **kw); p.N = M; p.weld = W; return p


OPS = {k: f for k, f in vars(Poly).items() if not k.startswith("_") and k not in ("normal", "center", "edges", "edges_of", "pick", "loops", "loop", "check", "tangles", "add", "part", "wrap")}


VIEW = {k: tuple(np.array(x, float) for x in v) for k, v in dict(front=((1, 0, 0), (0, 1, 0), (0, 0, 1)), back=((-1, 0, 0), (0, -1, 0), (0, 0, 1)), left=((0, 1, 0), (-1, 0, 0), (0, 0, 1)), right=((0, -1, 0), (1, 0, 0), (0, 0, 1)), top=((0, 0, 1), (-1, 0, 0), (0, -1, 0))).items()}      # 見る向き, 横, 上


def _of(against, on):
    """名前で選んだ部品（"体" は人物の肌）→ (点, 三角)"""
    P = against.get("parts", {}); V, T, n = [], [], 0
    for x in [on] if isinstance(on, str) else on:
        if x != "体" and x not in P: raise ValueError(f"部品「{x}」がまだありません（使えるのは 体、{'、'.join(P)}）。先に作られるように、ファイル名の順を見てください")
        v, t = (against["V"], against["T"]) if x == "体" else P[x]; V.append(np.asarray(v, float)); T.append(np.asarray(t) + n); n += len(v)
    return np.concatenate(V), np.concatenate(T)


def _surface(against, on):
    """衣装1ファイルの中だけで同じ面の探索木を共有。_of の写しと照合し、途中で置き換えた面を使い回さない。"""
    key = (on,) if isinstance(on, str) else tuple(on)
    V, T = _of(against, key)
    pool = against.get("_surfaces")
    if pool is None: return Tree(V, T)
    saved = pool.get(key)
    if saved is not None and np.array_equal(saved.V, V) and np.array_equal(saved.T, T):
        return saved
    pool[key] = Tree(V, T)
    return pool[key]


def tint(o, layers, against=None):
    """点の色を重ねる。layers は [{…}, …]：
    {"color", "height": [[高さ, 量], …]} 高さで／{"color", "area": [[横, 高さ], …], "view": "front", "soft": m} 絵の上で囲んだ中（mirror で左右）／
    {"color", "valley": 量, "size": m, "depth": 割合} ひだの谷・くぼみ（depth を小さくすると浅い谷も濃くなる）／{"color", "under": 量, "reach": m} 上に重なる布の影（自分と前に作った部品）／{"color", "facing": [x,y,z], "from": 0, "to": 1} 向き。／"mat": 番号 その材質の面だけ（裏地など。他の条件と一緒に使う）。
    "mode": "mix" で混ぜる（初期値は掛ける）"""
    V = np.asarray(o.V, float); N = np.asarray(o.N, float); W = o.weld if o.weld is not None else np.arange(len(V)); T = o.T; col = np.array(o.col if o.col is not None else np.tile(o.mats[0].color, (len(V), 1)), float)
    for q in layers:
        c = np.array(lin(q["color"])); a = np.ones(len(V))
        if "height" in q: g = np.array(sorted(q["height"]), float); a = a * np.interp(V[:, 2], g[:, 0], g[:, 1])
        if "area" in q:
            import cv2
            k = {"front": (1, 1), "back": (1, -1), "left": (0, 1), "right": (0, -1)}[q.get("view", "front")]; h = V[:, 1] if k[0] else -V[:, 0]; d = V[:, 0] - np.median(V[:, 0]) if k[0] else V[:, 1]; A = (np.array(q["area"], np.float32) * 1000).reshape(-1, 1, 2); f = lambda y: np.array([cv2.pointPolygonTest(A, (float(u), float(v)), True) for u, v in zip(y * 1000, V[:, 2] * 1000)]) / 1000; e = f(h); e = np.maximum(e, f(-h)) if q.get("mirror") else e; a = a * np.clip(.5 + e / max(q.get("soft", .002), 1e-5), 0, 1) * (N[:, 0 if k[0] else 1] * k[1] > -.15)
            if q.get("outside"): a = 1 - a
        if "mat" in q: g = np.zeros(len(V)); g[T[np.asarray(o.mat) == q["mat"]].ravel()] = 1; a = a * g
        if "facing" in q: g = unit(np.array(q["facing"], float)); a = a * np.clip((N @ g - q.get("from", 0)) / max(q.get("to", 1) - q.get("from", 0), 1e-6), 0, 1)
        if "valley" in q:
            import scipy.sparse as sp
            n = int(W.max()) + 1; P = np.zeros((n, 3)); P[W] = V; M = np.zeros((n, 3)); np.add.at(M, W, N); M = unit(M); E = np.concatenate([W[T][:, [0, 1]], W[T][:, [1, 2]], W[T][:, [2, 0]]]); G = sp.coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (n, n)).tocsr(); G.data[:] = 1; G = sp.diags(1 / np.maximum(np.asarray(G.sum(1)).ravel(), 1)) @ G; step = float(np.median(np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1))); Q = P.copy()
            from .core.compute import relax
            rounds = int(np.clip((q.get("size", .02) / step) ** 2, 2, 400))
            Q = relax(G, Q, (np.ones((n, 1)),) * 2, rounds, blend=True)
            a = a * np.clip(((Q - P) * M).sum(1) / (q.get("size", .02) * q.get("depth", .22)), 0, 1)[W] * q["valley"]
        if "under" in q:
            S = [(V, T)] + [(np.asarray(v, float), np.asarray(t)) for v, t in ((against or {}).get("parts") or {}).values()]; n = 0; vv, tt = [], []
            for v, t in S: vv.append(v); tt.append(t + n); n += len(v)
            tree = Tree(np.concatenate(vv), np.concatenate(tt)); D = unit(np.array([[0, 0, 1.], [.5, 0, .85], [-.5, 0, .85], [0, .5, .85], [0, -.5, .85]])); g = np.zeros(len(V)); reach = q.get("reach", .05); w = 0.
            for d in D: u = unit(N * .55 + d); t = tree.ray(V + N * .0025, u, reach)[0]; g += np.where(np.isfinite(t), 1 - t / reach, 0) ** .7; w += 1
            a = a * np.clip(g / w * 1.4, 0, 1) * q["under"]
        a = (np.clip(a, 0, 1) * q.get("amount", 1.))[:, None]; col = col * (1 - a) + (c if q.get("mode") == "mix" else col * c) * a
    n = int(W.max()) + 1; o.col = col; [setattr(m, "vcol", True) or setattr(m, "color", (1, 1, 1)) for m in o.mats]


def _baked_folder(folder, value):
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        raise ValueError("材質の baked に画像のフォルダを指定してください")
    return Path(folder) / value


def baked_paths(path):
    """モデルの画像を差し替えたときにも場面を組み直す。入力の誤りは本読込時に報告。"""
    try:
        model = json.loads(path.read_text("utf8"))
        folders = {_baked_folder(path.parent, m["baked"]) for p in model["parts"]
                   for m in p.get("materials") or [p.get("material", {})] if "baked" in m}
        from .shade import surface
        extra = surface.files(model, path.parent)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return []
    if not folders:
        return extra
    from .shade.bake import FILES
    return [Path(__file__).parent / "shade/bake.py", Path(__file__).parent / "uv.py",
            *(folder / (name+".png") for folder in sorted(folders) for name in FILES),
            *(folder / "ao.png" for folder in sorted(folders) if (folder/"ao.png").is_file()), *extra]


def _baked_uv(part, flags):
    """部品の各方向に画像一枚を割り当てる。面の境でUVと立体材質用の点を分ける。"""
    from .uv import _split_part_by_corner_uv
    v, tri = part.V, part.T
    use = np.asarray(flags)[part.mat]
    a, b, c = v[tri].transpose(1,0,2)
    n = np.cross(b-a,c-a)
    axis = np.abs(n).argmax(1)
    negative = n[np.arange(len(tri)),axis] < 0
    side = np.where(use, 2*axis+negative, -1)
    xyz = (v-v.min(0))/np.maximum(np.ptp(v,axis=0),1e-10)
    uv = np.zeros((*tri.shape,2))
    for k, (u,up) in enumerate(((1,2),(0,2),(0,1))):
        mask = use & (axis==k)
        pts = xyz[tri[mask]]
        flip = negative[mask] ^ (k==1)
        uv[mask,:,0] = np.where(flip[:,None],1.-pts[:,:,u],pts[:,:,u])
        uv[mask,:,1] = 1.-pts[:,:,up]  # 画像左上が (0,0)
    return _split_part_by_corner_uv(part,uv,side)


def material(name, q, folder=".", person=False):
    if "graph" in q:      # 材質グラフ（halo/shade/surface.py）
        from .shade import surface
        return surface.material(name, q, folder, person)
    if "baked" in q:
        from .shade import bake
        if len(q)!=1:
            raise ValueError(f"材質 {name}: baked は単独で指定してください")
        return bake.material(name, _baked_folder(folder, q["baked"]))
    q = dict(q); c = lin(q.pop("color", "#c8c8c8")); known = {k for k in inspect.signature(Material).parameters}; bad = set(q) - known
    if bad: raise ValueError(f"材質 {name}: 知らない項目 {'、'.join(bad)}（使えるのは {'、'.join(sorted(known - {'name'}))}）")
    return Material(name, c, **q)


def run(steps, where="手順", against=None):
    """手順 [["box", {…}], …] から網目を作る。最初は始まりの形。["add", {"steps": […]}] で別の手順の形を足す"""
    s = None
    for i, st in enumerate(steps):
        op, k = (st, {}) if isinstance(st, str) else (st[0], dict(st[1]) if len(st) > 1 else {}); at = f"{where} {i + 1}番目（{op}）"
        if op == "add": o = run(k["steps"], at, against); s = o if s is None else s.add(o); continue
        if op == "boolean":
            from .geo.boolean import combine
            if s is None or not k.get("steps") or set(k)-{"steps","mode"}:
                raise ValueError(f"{at}: 立体の後に steps と mode を指定してください")
            s = combine(s, run(k["steps"], at, against), k.get("mode","difference"))
            continue
        if op == "wrap":
            if against is None: raise ValueError(f"{at}: 沿わせる相手（人物）がありません。作品の models/ に置いたときだけ使えます")
            v_, t_ = _of(dict(against, parts={**against.get("parts", {}), **against.get("face", {})}), k.pop("on", "体")); s.wrap(v_, t_, **k); continue
        if op not in OPS: raise ValueError(f"{at}: 知らない操作です。使えるのは {'、'.join(sorted(OPS))}")
        if op in ("wear", "under", "trim", "band", "piping", "gem", "collar", "pump", "patch", "relief"): k["against"] = against
        if op == "solidify" and against is not None and s is not None: against.setdefault("rims", {})[where] = [s.V[l] for l in s.loops()]
        first = isinstance(vars(Poly)[op], classmethod)
        if first and s is not None: raise ValueError(f"{at}: 始まりの形は最初に1つだけです。別の形を足すときは add を使ってください")
        if not first and s is None: raise ValueError(f"{at}: 最初は始まりの形（box・grid・sheet・lathe・cylinder・sphere・tube・outline）にしてください")
        f = getattr(Poly if first else s, op); bad = set(k) - set(inspect.signature(f).parameters)
        if bad: raise ValueError(f"{at}: 知らない項目 {'、'.join(bad)}（使えるのは {'、'.join(inspect.signature(f).parameters)}）")
        try: s = f(**k)
        except (ValueError, KeyError, IndexError, TypeError) as e: raise ValueError(f"{at}: {e}") from e
        if not np.isfinite(s.V).all(): raise ValueError(f"{at}: 点の位置が計算できませんでした")
    return s


def build(q, where="model", against=None):
    """設計（辞書か JSON のファイル）→ 部品の一覧。parts[].materials で材質を複数、smooth で陰影の角度、
    gradient [[高さ, 色], …] で上下の色の移り変わり。tint で色を重ねる（谷・重なりの影・囲んだ範囲）。against {"V","T","at": {骨: 位置}} は wear・wrap で沿わせる相手"""
    folder = Path(".")
    if not isinstance(q, dict):
        path = Path(q)
        where, folder = path.name, path.parent
        q = json.loads(path.read_text("utf8"))
    elif isinstance(where, Path):
        where, folder = where.name, where.parent
    out = []
    for p in q["parts"]:
        n = p["name"]; L = p.get("materials") or [p.get("material", {})]
        if "lod_ratio" in p and (against is not None or "cloth" in p or "petals" in p):
            raise ValueError(f"{n}: lod_ratio は独立した静止物にのみ指定できます")
        if "cloth" in p or "petals" in p:      # 布（halo/sew）。直しは作品の sew.json
            from .sew import cloth
            out.append(cloth.make(p, [material(f"{n}.{i}" if i else n, m, folder, against is not None) for i, m in enumerate(L)], against, folder.parent if folder.name == "models" else None))
            if p.get("tint"): tint(out[-1], p["tint"], against)
            if against is not None: o = out[-1]; against.setdefault("parts", {})[n] = (o.V, o.T); against.setdefault("face", {})[n] = (o.V, o.T[np.asarray(o.mat) == 0]); against.setdefault("rims", {})[n] = cloth.rims(o)
            continue
        if "shell" in p:      # 体から起こす、ゆとりのある服（halo/sew/shell.py）
            from .sew import shell
            if against is None: raise ValueError(f"{n}: shell は、人物に着せるときだけ使えます")
            o = shell.make(p, [material(f"{n}.{i}" if i else n, m, folder, against is not None) for i, m in enumerate(L)], against, folder); out.append(o); against.setdefault("parts", {})[n] = (o.V, o.T); against.setdefault("face", {})[n] = (o.V, o.T[np.asarray(o.mat) == 0]); against.setdefault("rims", {})[n] = shell.rims(o); continue
        if k_ := next((x for x in ("pleats", "flat", "cape") if x in p), None):      # プリーツ・平らな小物・マント（halo/sew の pleat.py・flat.py・cape.py）
            from .sew import cape, flat, pleat
            if against is None: raise ValueError(f"{n}: {k_} は、人物に着せるときだけ使えます")
            m_ = [material(f"{n}.{i}" if i else n, m, folder, against is not None) for i, m in enumerate(L)]; o = pleat.make(p, m_, against) if k_ == "pleats" else flat.make(p, m_, against, folder) if k_ == "flat" else cape.make(p, m_, against, folder); out.append(o); against.setdefault("parts", {})[n] = (o.V, o.T); against.setdefault("face", {})[n] = (o.V, o.T[np.asarray(o.mat) == 0]); continue
        if "relief" in p:      # 布に載せる浮き彫りの飾り（halo/sew/relief.py）
            from .sew import relief
            if against is None: raise ValueError(f"{n}: relief は、人物に載せるときだけ使えます")
            out.append(relief.make(p, [material(f"{n}.{i}" if i else n, m, folder, against is not None) for i, m in enumerate(L)], against)); against.setdefault("parts", {})[n] = (out[-1].V, out[-1].T); continue
        if "carve" in p:      # 彫り飾り（halo/deco/carve.py）。物・建物・服の、先に作った部品に載せる
            from .deco import carve
            o = carve.make(p, [material(f"{n}.{i}" if i else n, m, folder, against is not None) for i, m in enumerate(L)], {**({"体": (against["V"], against["T"])} if against is not None else {}), **(against or {}).get("parts", {}), **{x.name: (x.V, x.T) for x in out}}); out.append(o); against is not None and against.setdefault("parts", {}).update({n: (o.V, o.T)}); continue
        if "plumes" in p:      # 小さい羽飾り（halo/sew/plumes.py）
            from .sew import plumes
            out.append(plumes.make(p, [material(f"{n}.{i}" if i else n, m, folder, against is not None) for i, m in enumerate(L)], against)); against is not None and against.setdefault("parts", {}).update({n: (out[-1].V, out[-1].T)}); continue
        if "zori" in p:      # 草履（halo/sew/zori.py）
            from .sew import zori
            if against is None: raise ValueError(f"{n}: zori は、人物に履かせるときだけ使えます")
            out.append(zori.make(p, [material(f"{n}.{i}" if i else n, m, folder, against is not None) for i, m in enumerate(L)], against)); against.setdefault("parts", {})[n] = (out[-1].V, out[-1].T); continue
        if "shoe" in p:      # パンプス（halo/sew/shoe.py）
            from .sew import shoe
            if against is None: raise ValueError(f"{n}: shoe は、人物に履かせるときだけ使えます")
            out.append(shoe.make(p, [material(f"{n}.{i}" if i else n, m, folder, against is not None) for i, m in enumerate(L)], against)); against.setdefault("parts", {})[n] = (out[-1].V, out[-1].T); continue
        if against is not None and folder.name == "models": against["folder"] = folder.parent
        s_ = run(p["steps"], f"{where} {n}", against); R_ = (against or {}).get("rims", {}); R_.update({n: R_.pop(f"{where} {n}")}) if f"{where} {n}" in R_ else None
        mats = [material(f"{n}.{i}" if i else n, m, folder, against is not None) for i,m in enumerate(L)]
        if "lod_ratio" in p:
            from .geo.lod import static_copy
            s_ = static_copy(s_, p["lod_ratio"], p.get("smooth",40.))
        part = s_.part(n,mats,p.get("smooth",40.))
        baked = ["baked" in m for m in L]
        out.append(_baked_uv(part,baked) if any(baked) else part)
        if p.get("gradient"): g = sorted(p["gradient"]); o = out[-1]; o.col = np.stack([np.interp(o.V[:, 2], [x[0] for x in g], [lin(x[1])[k] for x in g]) for k in range(3)], 1); [setattr(m, "vcol", True) or setattr(m, "color", (1, 1, 1)) for m in o.mats]
        if p.get("tint"): tint(out[-1], p["tint"], against)
        if p.get("ridge"): out[-1].ridge = np.full(len(out[-1].V), float(p["ridge"]))      # mm。すぐ後ろの布との境の輪郭線を消す（外形の線は残る）
        if p.get("wrinkles"):      # 引きじわ（halo/sew/wrinkle.py）
            from .sew import wrinkle
            if against is None: raise ValueError(f"{n}: wrinkles は、人物に着せるときだけ使えます")
            wrinkle.make(out[-1], p["wrinkles"], against)
        if against is not None: against.setdefault("parts", {})[n] = (out[-1].V, out[-1].T); w = next((st[1]["inner"] for st in p["steps"] if st[0] == "solidify" and len(st) > 1 and "inner" in st[1]), None); w is not None and against.setdefault("face", {}).update({n: (out[-1].V, out[-1].T[np.asarray(out[-1].mat) != w])})      # 沿わせる相手には表だけを使う（裏が近いと、内と外を取り違える）
    if against is not None and any("cloth" in p for p in q["parts"]): from .sew import cloth; cloth.shade(out, against)
    if any("graph" in m for p in q["parts"] for m in p.get("materials") or [p.get("material", {})]) or any("paint" in p or "uv" in p for p in q["parts"]):      # 材質グラフと塗り（halo/shade/surface.py）
        from .shade import surface
        out = [surface.finish(o, p, folder) for o, p in zip(out, q["parts"], strict=True)]
    return out


def draw(parts, out, yaws=(30, 0, 90, 200), size=(560, 560), looks=("toon", "clay"), pitch=14.):
    """物だけを描く（人物なし）。looks ごとに1行。大きさは形に合わせる"""
    from . import spec as S
    from .core.render import Renderer, orbit, perspective
    d = S.normalize({}); R = Renderer(); [R.add(p) for p in parts]; V = np.concatenate([p.V for p in parts]); c = (V.max(0) + V.min(0)) / 2; r = float(np.linalg.norm(V - c, axis=1).max()); sky = dict(d["world"]["sky"], clouds=0., stars=0., top="#cfd6e4", horizon="#eceef3", sun_color="#ffffff"); rows = []
    for k in looks: rows.append(np.concatenate([R.frame(orbit(c, y, pitch, r * 4.6)[1], perspective(26, size[0] / size[1]), dict(sky, sun_yaw=float((y - 35 + 180) % 360 - 180)), dict(d["look"], preset=k, bloom=0.), size, head=c, focus=c, radius=r * 1.3, vignette=0.) for y in yaws], 1))
    from PIL import Image; Path(out).parent.mkdir(parents=True, exist_ok=True); Image.fromarray(np.concatenate(rows)).save(out); return str(out)
