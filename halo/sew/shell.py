# Copyright (c) 2026 Lida
"""体の面から起こす、ゆとりのある服（シャツ・ブラウス・着物の身ごろ・ズボン・タイツ）。袖や脚までひと続きの、四角だけの網目になる。
部品に steps の代わりに shell を書く。長さはすべて cm、角度は度（0 正面・90 左・180 後ろ。左右対称なので 0〜180 だけ書く）。

{"name": "Tシャツ", "materials": [表, 裏], "cover": {"keep": 5, "reach": 12}, "shell": {
  "kind": "top"                        top 上に着る物 ／ legs 脚に通す物 ／ band 胴に巻く帯（ベルト・帯・スカートの腰） ／ shaft 脚ごとの筒（ブーツ・靴下） ／ foot 靴（pivot と rows は readart.foot_table が手本から読む） ／ collar えり
  "neck": [[0, 126], [90, 131], [180, 131.5]]      えりぐり。首のまわりの向きごとの高さ
  "hem": 86 か [[角度, 高さ], …]        すそ（legs は、それぞれの脚の先の高さ）
  "shape": [[高さ, 前, 横, 後ろ], …]    胴の外形。まん中の線からの位置（後ろは負）で、これより細くしない。真横と正面の絵の目盛りの値をそのまま書ける。書かない高さは体に沿う
  "tight": .85                          胸の谷間やへこみをまたいで張る度合い 0〜1
  "hang": 1.                            いちばん出た所から下へ、まっすぐ垂らす度合い 0〜1（0 で体に沿う）
  "gap": .5                             肌とのすき間
  "sleeve": .4                          袖の長さ（肩の関節 0〜手首 1）。書かなければ袖なし
  "arm": [[所 0〜1, 上, 前, 下, 後ろ], …]   袖の外形。腕の軸からの長さで、これより細くしない（T字の姿で、下は床の側）
  "drop": 1.0                           袖の付け根を、肩先からどれだけ外へ置くか
  "leg": [[高さ, 前, 外, 後ろ, 内], …]   脚の外形（legs）。shape と同じく、まん中の線からの位置
  "waist": 98 か [[角度, 高さ], …]      上の縁の高さ（legs・band）
  "turn": 3.4                           すその折り返しの幅（legs）
  "lines": [[86, .16]]                  胴をひと回りする線 [高さ, 幅]（おはしょりの端など。絵で隠れていた横も切れずに回る）
  "ease": 14                            体の動きをならす回数。着物のすそのように、両脚の間を広くつなぐ布は大きくする
  "sway": {…}                           袖を重さで垂らす骨（着物の袖。halo/sew/hang.py）
  "square": 4                           袖の断面の角ばり。2 が楕円、大きいほど四角い袋（着物の袖）
  "over": ["着物"]                      この服の内側にある物。先に作った部品の名前（band）
  "on": "ブラウス"                      載せる服（collar）。"width": [[角度, 幅], …] 縫い目からの幅、"stand": 1.2 立ち上がり、"lift": .4 浮かせる量
  "hem_line": .12                       開いた縁に引く線の太さ（0 で無し）。"seam_line" は袖ぐりの縫い目の線
  "mesh": 1.1                           ます目の大きさ
  "thick": .16                          布の厚み
  "picture": "普段着/Tシャツ.png"       貼る絵（models/ からの場所か、assets/sew/styles/ からの場所）
  "pucker": [[高さか所, 本数, 深さ mm, 広がり cm, "arm" か "body"], …]   ゴムやカフスの縫い目から広がる、細かい寄せ
}}

重みと曲げの補正は、布の下の肌から受け取り、布の上でならす（bind）。どの体型でも同じ網目になるので、見本の絵（styles の picture）をそのまま貼れる。"""
import numpy as np
from ..core.geom import Part, Tree, normals, unit, weld
KEYS = {"kind", "neck", "hem", "shape", "tight", "hang", "gap", "sleeve", "arm", "drop", "leg", "waist", "mesh", "thick", "pucker", "soft", "corner", "picture", "turn", "square", "over", "on", "width", "stand", "lift", "hem_line", "seam_line", "sway", "lines", "pivot", "rows", "sole", "layout", "ease"}


def table(q, x, sides=False):
    """[[位置, 値…], …] か数 → 位置 x の値。なめらかにつなぐ"""
    from scipy.interpolate import PchipInterpolator
    x = np.asarray(x, float)
    if np.ndim(q) == 0: return np.full(x.shape, float(q))
    q = np.array(sorted(q), float); y = PchipInterpolator(q[:, 0], q[:, 1:], axis=0)(np.clip(np.abs((x + 180) % 360 - 180) if sides else x, q[0, 0], q[-1, 0])); return y[..., 0] if q.shape[1] == 2 else y


def least(q, x, k):
    """書いた範囲の外では効かない外形の表 → (位置 x の値 (…, k), 効き 0〜1)"""
    if not q: return np.zeros((*np.shape(x), k)), np.zeros(np.shape(x))
    a = np.array(sorted(q), float); lo, hi = a[0, 0], a[-1, 0]; e = 5. if hi > 2 else .10; return table(q, x) if k > 1 else table(q, x)[..., None], (lambda t: t * t * (3 - 2 * t))(np.clip(1 - np.maximum(lo - x, x - hi) / e, 0, 1))


class Net:
    """格子をつないだ網目。点は共有し、格子ごとに1枚の四角い絵を貼る"""
    def __init__(s): s.P, s.G, s.names = [], [], []
    def nodes(s, P): i = np.arange(len(s.P), len(s.P) + len(P)); s.P = np.concatenate([np.asarray(s.P, float).reshape(-1, 3), P]); return i
    def grid(s, name, idx): s.G.append(np.asarray(idx)); s.names.append(name)
    def close(s):
        s.Q = np.concatenate([np.stack([g[:-1, :-1], g[1:, :-1], g[1:, 1:], g[:-1, 1:]], -1).reshape(-1, 4) for g in s.G]); e = np.sort(np.concatenate([s.Q[:, [i, (i + 1) % 4]] for i in range(4)]), 1); s.E, n = np.unique(e, axis=0, return_counts=True); s.edge = np.unique(s.E[n == 1]); s.B = s.E[n == 1]; s.T = np.concatenate([s.Q[:, [0, 1, 2]], s.Q[:, [0, 2, 3]]])
        from scipy.sparse import coo_matrix
        m = len(s.P); s.deg = np.maximum(np.bincount(s.E.ravel(), minlength=m), 1)[:, None]; s.A = coo_matrix((np.ones(2 * len(s.E)), (np.r_[s.E[:, 0], s.E[:, 1]], np.r_[s.E[:, 1], s.E[:, 0]])), (m, m)).tocsr(); return s
    def mean(s, X): return (s.A @ X) / s.deg
    def loops(s):
        """開いた縁の輪（点の番号の並び）"""
        nb = {}
        for a, b in s.B: nb.setdefault(int(a), []).append(int(b)); nb.setdefault(int(b), []).append(int(a))
        out, seen = [], set()
        for a in nb:
            if a in seen: continue
            L, p, c = [a], None, a; seen.add(a)
            while True:
                k = next((x for x in nb[c] if x != p and x not in seen), None)
                if k is None: break
                L.append(k); seen.add(k); p, c = c, k
            out.append(np.array(L))
        return out


class Skin:
    """服の下の体"""
    def __init__(s, against):
        s.V, s.T, s.at = np.asarray(against["V"], float), np.asarray(against["T"]), {k: np.asarray(v, float) for k, v in against["at"].items()}; s.tree = Tree(s.V, s.T)
        s.sh, s.el, s.wr = s.at["UpperArm.L"], s.at["Forearm.L"], s.at["Hand.L"]
    def center(s, z):
        """高さ z の胴の前後の中心"""
        z = np.atleast_1d(z); o = np.c_[0 * z + .5, 0 * z + .012, z]; a = s.tree.ray(o, np.broadcast_to([-1., 0, 0], o.shape) + 0., 1.)[0]; o = np.c_[0 * z - .5, 0 * z + .012, z]; b = s.tree.ray(o, np.broadcast_to([1., 0, 0], o.shape) + 0., 1.)[0]; c = ((.5 - a) + (-.5 + b)) / 2; ok = np.isfinite(c) & (np.abs(c) < .2); return np.interp(z, z[ok][np.argsort(z[ok])], c[ok][np.argsort(z[ok])]) if ok.any() else 0 * z
    def out(s, O, D, far):
        """軸の点 O から向き D の、いちばん外の肌まで。外から内へ見る"""
        t = s.tree.ray(O + D * np.asarray(far)[..., None], -D, 2.)[0]; r = far - t; return np.where(np.isfinite(t) & (r > 0), r, np.nan)


def filled(R, wrap=True):
    """見つからなかった所を、隣から補う"""
    R = R.copy()
    for r in R:
        ok = np.isfinite(r)
        if ok.any() and not ok.all(): r[~ok] = np.interp(np.flatnonzero(~ok), np.flatnonzero(ok), r[ok], period=len(r) if wrap else None)
    ok = np.isfinite(R).all(1); return R if ok.all() else np.stack([np.interp(np.arange(len(R)), np.flatnonzero(ok), R[ok, j]) for j in range(R.shape[1])], 1)


def oval(a, f, b, l, r, p=2.):
    """4つの向きの長さ（0 度 f・90 度 l・180 度 b・270 度 r）をつないだ、丸みのある輪の半径。p が大きいほど四角い"""
    c, s = np.cos(a), np.sin(a); x = np.where(c > 0, f, b); y = np.where(s > 0, l, r); return ((np.abs(c) / np.maximum(x, 1e-4)) ** p + (np.abs(s) / np.maximum(y, 1e-4)) ** p) ** (-1 / p)


def even_turn(ph, wide, mid, p, s):
    """袖の列の向き (段, 列)。下へ長い袖では、断面の輪に沿って列が等しい間隔になるように並べ直す。肩の近くは元の向きのまま"""
    out = np.tile(ph, (len(wide), 1)); C = len(ph); t = np.radians(np.arange(-270, 451, .5))
    for i, v in enumerate(wide):
        if v[2] < .12: continue
        r = oval(t, *np.maximum(v, .001)[[1, 3, 0, 2]], p); x, z = r * np.cos(t), r * np.sin(t); a = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(z)))]; at = lambda d: np.interp(np.radians(d), t, a); k = np.clip(s[i] / .34, 0, 1); k = k * k * (3 - 2 * k); out[i] = ph * (1 - k) + k * np.interp(at(90) + (np.arange(C) - mid) / C * (at(450) - at(90)), a, t)
    return out


def _snug(net, skin, X, hold, gap, times=36, pin=None):
    """網目をならしながら、肌の gap 外へ貼り付ける。pin (点, 左右の位置) は、袖ぐりのように左右の位置を決めておく点"""
    for k in range(times):
        Y = X + .55 * (net.mean(X) - X); Y[hold] = X[hold]
        if pin is not None: Y[pin[0], 1] = pin[1]
        q, t = skin.tree.near(Y)[:2]; X = q + skin.tree.normal(t) * gap
        if pin is not None: X[pin[0], 1] = pin[1]
    return X


def _clear(net, skin, X, gap, hold=None, times=12):
    """肌に近すぎる所を、まわりごとなだらかに外へ出す"""
    for _ in range(times):
        q, t = skin.tree.near(X)[:2]; n = skin.tree.normal(t); d = ((X - q) * n).sum(1); far = np.linalg.norm(X - q, axis=1); d = np.where(far < .03, d, 1.); m = np.maximum(gap - d, 0)
        if m.max() < 1e-4: break
        D = n * m[:, None]; S = D.copy()
        for _ in range(4): S = np.where((np.linalg.norm(net.mean(S), axis=1) > np.linalg.norm(S, axis=1))[:, None], net.mean(S), S)
        X = X + S
    return X


def _pucker(R, along, turn, q, where):
    """縫い目から広がる細かい寄せ。R (段, 列) m、along 段ごとの位置（高さ cm か 0〜1）、turn 列ごとの角度（ラジアン）"""
    for i, (at, n, deep, wide, w) in enumerate(q or ()):
        if w != where: continue
        r = np.random.default_rng(11 + i); d = np.abs(along - at) * (1 if where == "body" else 100 * .54); e = np.exp(-(d / max(wide, .1) * 1.6)); ph = r.uniform(0, 6.28, 3); wave = np.sin(turn * n + ph[0] + .9 * np.sin(turn * 3 + ph[1])) * (.7 + .3 * np.sin(turn * 5 + ph[2])); R = R + e[..., None] * wave * deep / 1000 if np.ndim(e) == 1 else R + e * wave * deep / 1000
    return R


def _hang(R, z, k):
    """上の段から下の段へ、出た所からまっすぐ垂らす。k は度合い"""
    if not k: return R
    H = np.maximum.accumulate(R, 0); return R + (H - R) * k


def top(q, skin):
    from scipy.ndimage import gaussian_filter
    from ..poly import taut
    m, gap = q.get("mesh", 1.1) / 100, q.get("gap", .5) / 100; sh, wr = skin.sh, skin.wr; soft = q.get("soft", 1.)
    # わきの高さ：腕の下の面と胴の横の面が出会う所の少し下
    y = np.array([sh[1] + .012]); o = np.c_[[sh[0]], y, [sh[2]]]; under = skin.tree.ray(o - [[0, 0, .3]], np.array([[0, 0, 1.]]), .4)[0][0]; za = sh[2] - .3 + (under if np.isfinite(under) else .22) - .018
    ca = float(skin.center([za])[0]); af, ab = q.get("corner", (62, 119)); th = np.radians(np.arange(0, 360, 1.)); D = np.c_[np.cos(th), np.sin(th), 0 * th]; r = filled(skin.out(np.broadcast_to([ca, 0, za], D.shape), D, np.full(360, .4))[None])[0]; r = np.minimum(r, .16); ring = D[:, :2] * r[:, None]; arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.r_[ring, ring[:1]], axis=0), axis=1))]
    L = lambda a: np.interp(a, np.arange(361), arc); ny = 2 * max(6, int(round((2 * L(af)) / m / 2))); ns = max(6, int(round((L(ab) - L(af)) / m))); np_ = 2 * max(6, int(round(.30 / m / 2)))
    inv = lambda l: np.interp(np.mod(l, arc[-1]), arc, np.arange(361)); f = inv(np.linspace(-L(af), L(af), ny + 1)); f = np.where(np.arange(ny + 1) < ny / 2, (f + 180) % 360 - 180, f); sd = inv(np.linspace(L(af), L(ab), ns + 1)); bk = inv(np.linspace(L(ab), arc[-1] - L(ab), ny + 1)); ang = np.r_[f, sd[1:], bk[1:], 360 - sd[::-1][1:-1]]; C = len(ang); a = np.radians(ang)
    hem = table(q.get("hem", 90), ang, True) / 100; nr = max(4, int(round((za - hem.min()) / (m * 1.1)))); t = np.linspace(0, 1, nr + 1)[:, None]; Z = za + (hem[None] - za) * t; zc = Z.mean(1); c0 = np.interp(Z, *(lambda g: (g, skin.center(g)))(np.linspace(Z.min(), za, 40))); d = np.stack([np.cos(a), np.sin(a), 0 * a], 1); O = np.stack([c0, 0 * Z, Z], -1); DD = np.broadcast_to(d, O.shape)
    R0 = filled(skin.out(O.reshape(-1, 3), DD.reshape(-1, 3), np.full(O.size // 3, .4)).reshape(Z.shape)); R0 = np.minimum(R0, .30)
    net = Net(); body = net.nodes((O + DD * R0[..., None]).reshape(-1, 3)).reshape(nr + 1, C); net.grid("胴", np.c_[body, body[:, :1]])
    ring0 = net.P[body[0]]; yt = sh[1] + .004 + q.get("drop", 0.) / 100
    def arch(i, j, sg):
        u = np.linspace(0, 1, np_ + 1)[1:-1]; A, B = ring0[i], ring0[j]; e = np.sin(np.pi * u) ** .8; zt = sh[2] + .045; return np.c_[(A[0] + B[0]) / 2 + (A[0] - B[0]) / 2 * np.cos(np.pi * u), A[1] + (B[1] - A[1]) * u + (sg * yt - (A[1] + B[1]) / 2) * e, A[2] + (zt - A[2]) * e]
    sleeve = "sleeve" in q; il, jl, jr, ir = ny, ny + ns, 2 * ny + ns, 0; al, ar = net.nodes(arch(il, jl, 1)), net.nodes(arch(jr, ir, -1)[:, :]); outer = np.r_[body[0, :ny + 1], al, body[0, jl:jr + 1], ar]; M = len(outer)
    # えりぐり。首の軸のまわりの角度を、外の輪の並びに合わせて割り振る
    nk = skin.at["Neck"]; half = lambda n, x, y: np.linspace(x, y, n + 1); fa, ba = 62., 118.; na = np.r_[half(ny, -fa, fa), half(np_, fa, ba)[1:-1], half(ny, ba, 360 - ba), half(np_, 360 - ba, 360 - fa)[1:-1]]; nz = table(q.get("neck", 131), na, True) / 100; cx = np.interp(nz, *(lambda g: (g, skin.center(g)))(np.linspace(nk[2] - .10, nk[2] + .05, 16))); an = np.radians(na); dn = np.stack([np.cos(an), np.sin(an), 0 * an], 1); on = np.stack([cx * 0 + nk[0], 0 * nz, nz], 1); rn = filled(skin.out(on, dn, np.full(M, .25))[None])[0]; rn = np.minimum(rn, .13); rn = gaussian_filter(rn, 1.2, mode="wrap"); neck = net.nodes(on + dn * (rn + gap)[:, None])
    my = max(5, int(round(np.linalg.norm(net.P[neck] - net.P[outer], axis=1).mean() / (m * 1.05)))); rows = [neck]
    for k in range(1, my): u = k / my; rows.append(net.nodes(net.P[neck] + (net.P[outer] - net.P[neck]) * u))
    rows.append(outer); yk = np.stack(rows); net.grid("肩", np.c_[yk, yk[:, :1]]); arms = []
    if sleeve:
        end = sh[1] + (wr[1] - sh[1]) * float(q["sleeve"]); nl = max(4, int(round((end - sh[1]) / (m * 1.05)))); ph = np.radians(np.r_[np.linspace(-38, 218, np_ + 1), np.linspace(218, 322, ns + 1)[1:-1]]); ax = lambda y: np.stack([np.interp(y, [sh[1], skin.el[1], wr[1]], [p[0] for p in (sh, skin.el, wr)]), np.interp(y, [sh[1], skin.el[1], wr[1]], [p[2] for p in (sh, skin.el, wr)])], -1)
        for sg, name, ringi in ((1, "左袖", np.r_[body[0, il], al, body[0, jl], body[0, jl - 1:il:-1]]), (-1, "右袖", np.r_[body[0, ir], ar[::-1], body[0, jr], body[0, jr + 1:]])):
            y0 = np.abs(net.P[ringi][:, 1]); tt = np.linspace(0, 1, nl + 1)[1:, None]; Y = y0[None] + (end - y0[None]) * tt; Yq = np.maximum(Y, sh[1] + .030); X = ax(Yq); s_ = (Y.mean(1) - sh[1]) / (wr[1] - sh[1]); wide_ = least(q.get("arm"), s_, 4)[0] / 100; PH = even_turn(ph, wide_, np_ // 2, q.get("square", 2.), s_); DY = np.stack([np.cos(PH), 0 * PH, np.sin(PH)], -1); OO = np.stack([X[..., 0], Yq * 1., X[..., 1]], -1); rr = filled(skin.out(OO.reshape(-1, 3), np.broadcast_to(DY, OO.shape).reshape(-1, 3), np.full(Y.size, .085)).reshape(Y.shape)); Pq = OO + DY * rr[..., None]; Pq[..., 1] = Y; i = net.nodes((Pq * [1, sg, 1]).reshape(-1, 3)).reshape(nl, len(ph)); g = np.r_[ringi[None], i]; net.grid(name, np.c_[g, g[:, :1]] if sg > 0 else np.c_[g, g[:, :1]][:, ::-1]); arms.append((sg, i, Y, Yq, PH, rr, ax))
    net.close(); P = net.P; hold = np.zeros(len(P), bool); hold[neck] = hold[body[-1]] = True
    for sg, i, *_ in arms: hold[i[-1]] = True
    au = np.sin(np.pi * np.linspace(0, 1, np_ + 1)[1:-1]) ** .55; yc = np.abs(ring0[[il, jl, jr, ir], 1]); wide = lambda i, j: np.linspace(yc[i], yc[j], np_ + 1)[1:-1] * (1 - au) + yt * au; pin = np.r_[al, ar], np.r_[wide(0, 1), -wide(2, 3)]
    S = _snug(net, skin, P.copy(), hold, gap, pin=pin); hold_ = np.zeros(len(P), bool); hold_[neck] = True; S[neck] = P[neck]; S[body[-1]] = P[body[-1]] + DD[-1] * gap
    for sg, i, Y, *_ in arms: S[i[-1], 1] = sg * Y[-1]
    # ゆとり：胴は軸からの長さの表、袖は腕の軸からの長さの表で外へ。間（肩まわり）は、動いた量をなめらかにつなぐ
    F = S.copy(); known = np.zeros(len(P), bool); zcm = Z * 100; sc, on_ = least(q.get("shape"), zc * 100, 3); R = R0 + gap; tg = q.get("tight", .85); R = np.stack([x + (taut(x, a) - x) * tg for x in R]); mn = np.stack([oval(a, v[0] / 100 - c, c - v[2] / 100, v[1] / 100, v[1] / 100) for v, c in zip(sc, c0.mean(1))]); R = R + np.maximum(mn - R, 0) * on_[:, None]; R = _hang(R, Z, q.get("hang", 1.)); R = gaussian_filter(R, (1.6 * soft, 1.1 * soft), mode=("nearest", "wrap")); R = np.maximum(R, R0 + gap * .8); lim, u_ = least([[v[0], *v[1:]] for v in q.get("belt", ())], zc * 100, 3); R = _pucker(R, zc * 100, a, q.get("pucker"), "body"); F[body] = O + DD * R[..., None]; known[body] = True
    for sg, i, Y, Yq, ph, rr, ax in arms:
        s_ = (Y.mean(1) - sh[1]) / (wr[1] - sh[1]); w, on_ = least(q.get("arm"), s_, 4); lo = np.stack([oval(ph_, *(np.maximum(v, .1) / 100)[[1, 3, 0, 2]], q.get("square", 2.)) for ph_, v in zip(ph, w)]); Rq = rr + gap; Rq = Rq + np.maximum(lo - Rq, 0) * on_[:, None]; Rq = gaussian_filter(Rq, (1.0 * soft, .9 * soft), mode=("nearest", "wrap")); Rq = np.maximum(Rq, rr + gap * .8); Rq = _pucker(Rq, s_, ph[-1], q.get("pucker"), "arm"); X = ax(Yq); fr = np.clip((Y - (sh[1] + .015)) / .05, 0, 1); fr = fr * fr * (3 - 2 * fr); N_ = np.stack([X[..., 0] + np.cos(ph) * Rq, Y, X[..., 1] + np.sin(ph) * Rq], -1) * [1, sg, 1]; kn = fr > .999; F[i] = S[i] + (N_ - S[i]) * fr[..., None]; known[i[kn]] = True
    known[neck] = True; F[neck] = S[neck]; Dq = F - S; Dq[~known] = 0
    for _ in range(260): G = net.mean(Dq); Dq = np.where(known[:, None], Dq, G)
    F = S + Dq; free = ~known; free[body[:3]] = True; 
    for _ in range(int(10 * soft)): G = F + .5 * (net.mean(F) - F); F = np.where(free[:, None], G, F)
    F = _clear(net, skin, F, gap * .7); return net, S, F


def legs(q, skin):
    from scipy.ndimage import gaussian_filter
    from ..poly import taut
    m, gap = q.get("mesh", 1.1) / 100, q.get("gap", .4) / 100; soft = q.get("soft", 1.); hip, kn, an = (skin.at[n] for n in ("UpperLeg.L", "LowerLeg.L", "Foot.L"))
    # 股の高さ：左右のまん中を、下から見上げて当たる所
    zc = float(skin.tree.ray(np.array([[hip[0] - .02, .002, hip[2] - .35]]), np.array([[0, 0, 1.]]), .6)[0][0]) + hip[2] - .35; zw = q.get("waist", 98) / 100; zk = zc - .008
    cz = lambda z: np.interp(z, *(lambda g: (g, skin.center(g)))(np.linspace(zc + .02, zw + .01, 30))); r = .15; C = 4 * max(6, int(round(.92 / m / 4))); h = C // 2; a = np.linspace(0, 2 * np.pi, C, endpoint=False); nt = max(4, int(round((zw - zc) / m))); t = np.linspace(0, 1, nt + 1)[:, None]; side = np.abs(np.sin(a)); zl = zk + .0 * side; Z = zw + (zl[None] - zw) * t; d = np.stack([np.cos(a), np.sin(a), 0 * a], 1); O = np.stack([cz(Z), 0 * Z, Z], -1); DD = np.broadcast_to(d, O.shape); R0 = filled(skin.out(O.reshape(-1, 3), DD.reshape(-1, 3), np.full(Z.size, .4)).reshape(Z.shape))
    net = Net(); body = net.nodes((O + DD * R0[..., None]).reshape(-1, 3)).reshape(nt + 1, C); net.grid("腰", np.c_[body, body[:, :1]]); A, B = net.P[body[-1, 0]], net.P[body[-1, h]]; nc = max(4, int(round(np.linalg.norm(A - B) / m))); u = np.linspace(0, 1, nc + 1)[1:-1, None]; mid = A + (B - A) * u; mid[:, 2] = zk; cr = net.nodes(mid); end = q.get("hem", 9); end = (np.min(np.asarray(end, float)[:, 1]) if np.ndim(end) else end) / 100
    ax = lambda z: np.stack([np.interp(z, [an[2], kn[2], hip[2]], [p[0] for p in (an, kn, hip)]), np.interp(z, [an[2], kn[2], hip[2]], [p[1] for p in (an, kn, hip)])], -1); nl = max(6, int(round((zk - end) / (m * 1.1)))); L = []
    for sg, name, ringi in ((1, "左脚", np.r_[body[-1, :h + 1], cr[::-1]]), (-1, "右脚", np.r_[body[-1, 0], body[-1, :h - 1:-1], cr[::-1]])):
        ph = np.radians(np.r_[np.linspace(-62, 242, h + 1), np.linspace(242, 298, nc + 1)[1:-1]]); tt = np.linspace(0, 1, nl + 1)[1:, None]; z0 = net.P[ringi][:, 2]; Zq = z0[None] + (end - z0[None]) * tt; X = ax(Zq); D = np.stack([np.cos(ph), np.sin(ph), 0 * ph], 1); OO = np.stack([X[..., 0], X[..., 1], Zq], -1); far = np.where(np.sin(ph)[None] < 0, np.minimum(.16, X[..., 1] / np.maximum(-np.sin(ph)[None], 1e-3) * .985), .20); rr = filled(skin.out(OO.reshape(-1, 3), np.broadcast_to(D, OO.shape).reshape(-1, 3), far.reshape(-1)).reshape(Zq.shape)); Pq = (OO + D[None] * rr[..., None]) * [1, sg, 1]; i = net.nodes(Pq.reshape(-1, 3)).reshape(nl, len(ph)); g = np.r_[ringi[None], i]; net.grid(name, np.c_[g, g[:, :1]] if sg > 0 else np.c_[g, g[:, :1]][:, ::-1]); L.append((sg, i, Zq, ph, rr, X, far))
    net.close(); P = net.P; hold = np.zeros(len(P), bool); hold[body[0]] = True
    for sg, i, *_ in L: hold[i[-1]] = True
    S = _snug(net, skin, P.copy(), hold, gap); S[body[0]] = P[body[0]] + DD[0] * gap
    for sg, i, Zq, ph, rr, X, far in L: S[i[-1]] = (np.stack([X[-1, :, 0] + np.cos(ph) * (rr[-1] + gap), X[-1, :, 1] + np.sin(ph) * (rr[-1] + gap), Zq[-1]], -1)) * [1, sg, 1]
    F = S.copy(); known = np.zeros(len(P), bool); zr = Z.mean(1) * 100; sc, on_ = least(q.get("shape"), zr, 3); tg = q.get("tight", .5); R = R0 + gap; R = np.stack([x + (taut(x, a) - x) * tg for x in R]); mn = np.stack([oval(a, v[0] / 100 - c, c - v[2] / 100, v[1] / 100, v[1] / 100) for v, c in zip(sc, O[..., 0].mean(1))]); R = R + np.maximum(mn - R, 0) * on_[:, None]; R = gaussian_filter(R, (1.2 * soft, 1.1 * soft), mode=("nearest", "wrap")); R = np.maximum(R, R0 + gap * .8); R = _pucker(R, zr, a, q.get("pucker"), "body"); k = int(nt * .72); F[body[:k]] = (O + DD * R[..., None])[:k]; known[body[:k]] = True
    for sg, i, Zq, ph, rr, X, far in L:
        zl_ = Zq.mean(1) * 100; w, on_ = least(q.get("leg"), zl_, 4); lo = np.stack([oval(ph, v[0] / 100 - x[0], x[0] - v[2] / 100, v[1] / 100 - x[1], x[1] - v[3] / 100) for v, x in zip(w, X.mean(1))]); Rq = rr + gap; Rq = Rq + np.maximum(lo - Rq, 0) * on_[:, None]; Rq = gaussian_filter(Rq, (1.4 * soft, 1.0 * soft), mode=("nearest", "wrap")); Rq = np.maximum(Rq, rr + gap * .8); Rq = np.minimum(Rq, np.where(np.sin(ph)[None] < -.05, np.maximum(far - .0015, rr + gap * .3), 9.)); Rq = _pucker(Rq, zl_, ph, q.get("pucker"), "body"); N_ = np.stack([X[..., 0] + np.cos(ph) * Rq, X[..., 1] + np.sin(ph) * Rq, Zq], -1) * [1, sg, 1]; fr = np.clip((zk - Zq) / .07, 0, 1); fr = fr * fr * (3 - 2 * fr); F[i] = S[i] + (N_ - S[i]) * fr[..., None]; known[i[fr > .999]] = True
    Dq = F - S; Dq[~known] = 0
    for _ in range(260): G = net.mean(Dq); Dq = np.where(known[:, None], Dq, G)
    F = S + Dq
    for _ in range(int(10 * soft)): G = F + .5 * (net.mean(F) - F); F = np.where(known[:, None], F, G)
    F = _clear(net, skin, F, gap * .6)
    if q.get("turn"):      # 折り返し：先の輪を外へ出し、上へ戻す
        w = q["turn"] / 100; k = max(3, int(round(w / m))) ; G = [list(net.G), list(net.names)]; pass
        for g_, (sg, i, *_x) in enumerate(L):
            e = i[-1]; X = F[e]; c = X.mean(0); d = X - c; d[:, 2] = 0; d = unit(d); rows = [i[-1]]
            for h, out_ in [(0., .0032), *[(w * (j + 1) / k, .0040 + .0012 * (j + 1) / k) for j in range(k)], (w + .0006, .0014)]:
                b = np.stack([np.interp(X[0, 2] + h, F[i][::-1, j_, 2], F[i][::-1, j_, a_]) for j_ in range(len(e)) for a_ in range(2)]).reshape(-1, 2); Y = np.c_[b, np.full(len(e), X[0, 2] + h)] + d * out_; n0 = len(net.P); net.P = np.concatenate([net.P, Y]); S = np.concatenate([S, S[e] + [0, 0, h]]); F = np.concatenate([F, Y]); rows.append(np.arange(n0, n0 + len(e)))
            r = np.stack(rows); net.grid(("左", "右")[sg < 0] + "折り返し", np.c_[r, r[:, :1]] if sg > 0 else np.c_[r, r[:, :1]][:, ::-1])
        net.close()
    return net, S, F


def trunk(p, v, t):
    """服のうち、袖を除いた三角だけ。帯を巻くとき、垂れた袖を拾わない"""
    if p is None: return np.asarray(t)
    net = p["net"]; arm, body = np.zeros(len(net.P), bool), np.zeros(len(net.P), bool)
    for g, n in zip(net.G, net.names): (arm if "袖" in n else body)[g] = True
    k = p["node"]; return np.asarray(t)[~(arm & ~body)[k][np.asarray(t)].any(1)]


def band(q, skin, made, shells):
    """胴に巻く帯。内側の服（over）の外へ巻く"""
    from scipy.ndimage import gaussian_filter
    from ..poly import taut
    m, gap = q.get("mesh", 1.1) / 100, q.get("gap", .3) / 100; V, T, o = [skin.V], [skin.T], len(skin.V)
    for n in q.get("over", ()):
        if n not in made: raise ValueError(f"over の部品「{n}」がまだありません。先に作る番号のファイルへ書いてください")
        v, t = made[n]; V.append(np.asarray(v, float)); T.append(trunk(shells.get(n), v, t) + o); o += len(v)
    tree = Tree(np.concatenate(V), np.concatenate(T)); C = 4 * max(8, int(round(.80 / m / 4))); an = np.arange(C) * 360. / C; a = np.radians(an); hi, lo = table(q.get("waist", 104), an, True) / 100, table(q.get("hem", 98), an, True) / 100; nr = max(3, int(round((hi - lo).max() / m))); Z = hi + (lo - hi) * np.linspace(0, 1, nr + 1)[:, None]; g = np.linspace(Z.min(), Z.max(), 30); c0 = np.interp(Z, g, skin.center(g)); d = np.stack([np.cos(a), np.sin(a), 0 * a], 1); O = np.stack([c0, 0 * Z, Z], -1); DD = np.broadcast_to(d, O.shape); far = .30; t = tree.ray((O + DD * far).reshape(-1, 3), -DD.reshape(-1, 3), 1.)[0]; R0 = filled(np.where(np.isfinite(t), far - t, np.nan).reshape(Z.shape)); R = R0 + gap; R = np.stack([x + (taut(x, a) - x) * q.get("tight", 1.) for x in R]); sc, on_ = least(q.get("shape"), Z.mean(1) * 100, 3); mn = np.stack([oval(a, v[0] / 100 - c, c - v[2] / 100, v[1] / 100, v[1] / 100) for v, c in zip(sc, c0.mean(1))]); R = R + np.maximum(mn - R, 0) * on_[:, None]; R = gaussian_filter(R, (1.2, 1.), mode=("nearest", "wrap")); R = np.maximum(R, R0 + gap * .7)
    net = Net(); i = net.nodes((O + DD * R[..., None]).reshape(-1, 3)).reshape(nr + 1, C); net.grid("帯", np.c_[i, i[:, :1]]); net.close(); return net, net.P.copy(), net.P.copy()


def shaft(q, skin, made):
    """脚ごとの筒。上の縁 waist から下の縁 hem まで"""
    from scipy.ndimage import gaussian_filter
    m, gap = q.get("mesh", .9) / 100, q.get("gap", .3) / 100; V, T, o = [skin.V], [skin.T], len(skin.V); hip, kn, an = (skin.at[n] for n in ("UpperLeg.L", "LowerLeg.L", "Foot.L"))
    for n in q.get("over", ()):
        if n not in made: raise ValueError(f"over の部品「{n}」がまだありません。先に作る番号のファイルへ書いてください")
        v, t = made[n]; V.append(np.asarray(v, float)); T.append(np.asarray(t) + o); o += len(v)
    tree = Tree(np.concatenate(V), np.concatenate(T)); C = 4 * max(6, int(round(.36 / m / 4))); ang = np.arange(C) * 360. / C; ph = np.radians(ang); hi, lo = table(q.get("waist", 36), ang, True) / 100, table(q.get("hem", 4), ang, True) / 100; nr = max(3, int(round((hi - lo).max() / m))); Z = hi + (lo - hi) * np.linspace(0, 1, nr + 1)[:, None]; at = lambda z, i: np.interp(z, [an[2], kn[2], hip[2]], [p[i] for p in (an, kn, hip)]); O = np.stack([at(Z, 0), at(Z, 1), Z], -1); D = np.broadcast_to(np.stack([np.cos(ph), np.sin(ph), 0 * ph], 1), O.shape); far = np.where(np.sin(ph) < 0, np.minimum(.14, O[..., 1] / np.maximum(-np.sin(ph), 1e-3) * .985), .16); t = tree.ray((O + D * far[..., None]).reshape(-1, 3), -D.reshape(-1, 3), 1.)[0].reshape(Z.shape); R0 = filled(np.where(np.isfinite(t), far - t, np.nan)); R = R0 + gap; zl = Z.mean(1) * 100; w, on_ = least(q.get("leg"), zl, 4); X = O.mean(1); mn = np.stack([oval(ph, v[0] / 100 - x[0], x[0] - v[2] / 100, v[1] / 100 - x[1], x[1] - v[3] / 100) for v, x in zip(w, X)]); R = R + np.maximum(mn - R, 0) * on_[:, None]; R = gaussian_filter(R, (1.3, 1.), mode=("nearest", "wrap")); R = np.minimum(np.maximum(R, R0 + gap * .7), np.where(np.sin(ph) < -.05, np.maximum(far - .001, R0 + gap * .3), 9.))
    net = Net(); A = O + D * R[..., None]
    for sg, name in ((1, "左筒"), (-1, "右筒")): i = net.nodes((A * [1, sg, 1]).reshape(-1, 3)).reshape(nr + 1, C); g = np.c_[i, i[:, :1]]; net.grid(name, g if sg > 0 else g[:, ::-1])
    net.close(); return net, net.P.copy(), net.P.copy()


def foot(q, skin):
    """靴。甲の上の1点から放射状に切った断面を、口からつま先まで並べる。底まで含めた、閉じた靴の形"""
    from scipy.interpolate import PchipInterpolator
    from scipy.ndimage import gaussian_filter1d
    if not q.get("rows") or not q.get("pivot"): raise ValueError("foot には pivot [前後, 高さ] と rows [[向き, 甲まで, 底まで, 内側, 外側], …] を書いてください")
    m, gap = q.get("mesh", .8) / 100, q.get("gap", .15) / 100; a = np.array(sorted(q["rows"]), float); a[:, 1:] /= 100; px, pz = np.array(q["pivot"], float) / 100
    # 足の形が違う人（平らな足など）：つま先まで届くように向きを広げ、甲の線を足の外へ出す
    Y0 = (a[:, 3] + a[:, 4]).mean() / 2; ft = skin.V[(np.abs(skin.V[:, 1] - Y0) < .07) & (skin.V[:, 2] < pz - .005)]; an_ = np.degrees(np.arctan2(ft[:, 2] - pz, ft[:, 0] - px)) % 360; far_ = np.hypot(ft[:, 0] - px, ft[:, 2] - pz); need = float(an_[an_ < 352].max()) + 2.5 if (an_ < 352).any() else a[-1, 0]; a[:, 0] = 180 + (a[:, 0] - 180) * max(1., (need - 180) / (a[-1, 0] - 180))
    for j_, deg_ in enumerate(a[:, 0]):
        n_ = np.abs(an_ - deg_) < 3.5
        if n_.any(): a[j_, 1] = min(a[j_, 1], max(float(far_[n_].min()) - .006, .012)); a[j_, 2] = max(a[j_, 2], a[j_, 1] + .012); w_ = ft[n_ & (far_ > a[j_, 1])][:, 1]
        if n_.any() and len(w_): a[j_, 3] = min(a[j_, 3], w_.min() - .003); a[j_, 4] = max(a[j_, 4], w_.max() + .003)
    g_ = skin.V[(np.abs(skin.V[:, 1] - Y0) < .07) & (np.abs(skin.V[:, 2] - pz) < .06)]; ga, gr = np.degrees(np.arctan2(g_[:, 2] - pz, g_[:, 0] - px)) % 360, np.hypot(g_[:, 0] - px, g_[:, 2] - pz)
    for j_ in np.flatnonzero(a[:, 0] < a[0, 0] + 40):      # 履き口：足首がすっぽり通る幅
        w_ = g_[(np.abs((ga - a[j_, 0] + 180) % 360 - 180) < 9) & (gr > a[j_, 1] - .01) & (gr < a[j_, 2] + .01)][:, 1]
        if len(w_) > 3: a[j_, 3] = min(a[j_, 3], w_.min() - .006); a[j_, 4] = max(a[j_, 4], w_.max() + .006)
    k = np.r_[0, np.cumsum(np.hypot(np.diff(a[:, 2] * np.cos(np.radians(a[:, 0]))), np.diff(a[:, 2] * np.sin(np.radians(a[:, 0]))) + 1e-9))]; nr = max(12, int(round(k[-1] / m))); t = np.interp(np.linspace(0, k[-1], nr + 1), k, a[:, 0]); r0, r1, yi, yo = PchipInterpolator(a[:, 0], a[:, 1:], axis=0)(t).T; e = (t - t[0]) / (t[-1] - t[0]); C = 4 * max(7, int(round(.26 / m / 4))); ps = np.arange(C) * 2 * np.pi / C
    end = np.clip((e - .80) / .20, 0, 1); cap = np.sqrt(np.maximum(1 - end ** 2.4, 0)); ym, hw = (yi + yo) / 2, (yo - yi) / 2 * cap; rm, hr = (r0 + r1) / 2, (r1 - r0) / 2; d = np.stack([np.cos(np.radians(t)), 0 * t, np.sin(np.radians(t))], 1); p = q.get("square", 2.5); low = np.clip((t - 205) / 40, 0, 1)[:, None] * np.clip(np.cos(ps) * 2, 0, 1)[None]; p = p + (7. - p) * low * low * (3 - 2 * low); f = lambda v: np.sign(v) * np.abs(v) ** (2 / p); O = np.stack([px + d[:, 0] * rm, ym, pz + d[:, 2] * rm], 1); P = O[:, None] + (hr[:, None] * f(np.cos(ps)[None]))[..., None] * d[:, None]; P[..., 1] += hw[:, None] * f(np.sin(ps)[None])
    net = Net(); F_, S_ = [], []
    for sg, name in ((1, "左靴"), (-1, "右靴")): i = net.nodes((P * [1, sg, 1]).reshape(-1, 3)).reshape(nr + 1, C); g = np.c_[i, i[:, :1]]; net.grid(name, g[:, ::-1] if sg > 0 else g)
    net.close(); F = net.P.copy(); near = skin.V[(np.abs(np.abs(skin.V[:, 1]) - ym[0]) < .08) & (skin.V[:, 2] < pz)]; lo, fl, za = F[:, 2].min(), min(F[:, 2].min(), near[:, 2].min() - q.get("sole", .9) / 100), pz - .10; F[:, 2] = np.where(F[:, 2] < za, za + (F[:, 2] - za) * (za - fl) / (za - lo), F[:, 2]); F = _clear(net, skin, F, gap); F[:, 2] = np.maximum(F[:, 2], fl); bot = net.P[:, 2] < lo + .004; F[bot, 2] = fl + (net.P[bot, 2] - lo) * .5; net.draw = net.P - F; y, tr = skin.tree.near(F)[:2]; return net, y + skin.tree.normal(tr) * gap, F


def collar(q, skin, shells):
    """えり。載せる服のえりぐりから、肩の面に沿って外へ広げる"""
    b = shells.get(q.get("on"))
    if b is None: raise ValueError(f"collar の on「{q.get('on')}」は、先に作った shell の服の名前にしてください")
    net0, F = b["net"], b["form"]; yk = net0.G[net0.names.index("肩")][:, :-1]; X = F[yk]; N = normals(F, net0.T)[yk]; c = X[0].mean(0); an = np.degrees(np.arctan2(X[0, :, 1], X[0, :, 0] - c[0])); s = np.concatenate([np.zeros((1, X.shape[1])), np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=2), 0)]); w = np.maximum(table(q.get("width", 5), an, True) / 100, .0012); m = q.get("mesh", .7) / 100; n = max(5, int(round(w.max() / m))); t = np.linspace(0, 1, n + 1); st, lf = q.get("stand", 1.) / 100, q.get("lift", .35) / 100; L = t[:, None] * w; f = lambda A: np.stack([[np.interp(L[:, j], s[:, j], A[:, j, k]) for j in range(X.shape[1])] for k in range(3)], -1).transpose(1, 0, 2); P, M = f(X), unit(f(N)); up = np.exp(-(L / .013) ** 2); P = P + M * (lf * (.55 + .45 * np.minimum(L / .02, 1)))[..., None]; P[..., 2] += st * up; inn = np.c_[X[0] - np.c_[unit((X[0] - c) * [1, 1, 0])[:, :2], 0 * an] * .001]; inn[:, 2] -= .006
    net = Net(); i = net.nodes(np.concatenate([inn[None], P]).reshape(-1, 3)).reshape(n + 2, X.shape[1]); net.grid("えり", np.c_[i, i[:, :1]]); net.close(); G = net.P.copy(); return net, G, G

def sew(name, net, F, mats, thick, layout=None):
    """格子ごとに1枚の絵を持つ部品にする：表・裏・縁"""
    Nn = normals(F, net.T); V, I, U, Q, rect = [], [], [], [], {}; o = 0; H = 0.; size = []
    for g in net.G: P = F[g]; size.append((float(np.linalg.norm(np.diff(P, axis=1), axis=2).sum(1).max()), float(np.linalg.norm(np.diff(P, axis=0), axis=2).sum(0).max())))
    # 絵の並び：横いっぱいに積む。横長の格子はそのまま、残りは左右に2つ並べる
    order = sorted(range(len(net.G)), key=lambda i: -size[i][0]); W = max(s[0] for s in size); at, x, y, hh = {}, 0., 0., 0.
    for i in order:
        w, h = size[i]
        if x + w > W * 1.0001: x, y, hh = 0., y + hh + .012, 0.
        at[i] = (x, y, w, h); x += w + .012; hh = max(hh, h)
    H = y + hh; pad = .004
    if layout and set(layout["rect"]) == set(net.names): (W, H), at = layout["aspect"], {i: tuple(v * k for v, k in zip(layout["rect"][n], (*layout["aspect"], *layout["aspect"]))) for i, n in enumerate(net.names)}      # 絵を焼いた時の割り付け。体型が変わっても、同じ所を読む
    for i, g in enumerate(net.G):
        n, m = g.shape; x, y, w, h = at[i]; u = x + pad + (w - 2 * pad) * np.linspace(0, 1, m); v = y + pad + (h - 2 * pad) * np.linspace(0, 1, n); U.append(np.stack(np.broadcast_arrays((u / W)[None], (v / H)[:, None]), -1).reshape(-1, 2)); I.append(g.ravel()); j = np.arange(n * m).reshape(n, m) + o; Q.append(np.stack([j[:-1, :-1], j[1:, :-1], j[1:, 1:], j[:-1, 1:]], -1).reshape(-1, 4)); rect[net.names[i]] = (x / W, y / H, w / W, h / H, n, m); o += n * m
    I, U, Q = np.concatenate(I), np.concatenate(U), np.concatenate(Q); k = len(I); X, N = F[I], Nn[I]; back = X - N * thick; first = np.zeros(len(F), int); first[I[::-1]] = np.arange(k)[::-1]; e = net.B
    # 縁の面：表の並びの向きに合わせる
    d = {(int(a), int(b)) for q in net.Q for a, b in zip(q, np.roll(q, -1))}; e = np.array([(a, b) if (int(a), int(b)) in d else (b, a) for a, b in e]).reshape(-1, 2); a, b = e[:, 0], e[:, 1]; s = len(e); E = 2 * k + np.arange(s); rimV = np.r_[X[first[a]], X[first[b]], back[first[b]], back[first[a]]]; Z = np.stack([E, E + s * 3, E + s * 2, E + s], 1)
    VV = np.r_[X, back, rimV]; FF = np.r_[Q, Q[:, [0, 3, 2, 1]] + k, Z]      # 裏も同じ対角線で割る。逆に割ると、曲げたとき裏が表へ抜ける
    T = np.stack([FF[:, [0, 1, 2]], FF[:, [0, 2, 3]]], 1).reshape(-1, 3); mat = np.repeat(np.r_[np.zeros(len(Q), int), np.full(len(Q), min(1, len(mats) - 1)), np.zeros(s, int)], 2); p = Part(name, VV, T, mats, mat, uv=np.r_[U, U, U[first[a]], U[first[b]], U[first[b]], U[first[a]]], quads=FF); en = normals(VV, T); p.N = np.r_[N, -N, en[2 * k:]]; gi = np.r_[I, I + len(F), a, b, b + len(F), a + len(F)]; p.weld = gi; p.node = np.r_[I, I, a, b, b, a]; p.front = np.arange(len(VV)) < k; p.rect = rect; p.aspect = (W, H); return p


def picture(file, folder="."):
    from pathlib import Path
    from PIL import Image
    for r in (Path(folder), Path(__file__).resolve().parents[2] / "assets" / "sew" / "styles"):
        if (r / file).is_file(): return np.ascontiguousarray(Image.open(r / file).convert("RGB"))
    raise ValueError(f"shell の絵 {file} がありません")


def ruled(p, img, q, color=(50, 46, 58)):
    """絵に、開いた縁の線と、袖ぐりの縫い目の線を引く"""
    h, w = img.shape[:2]; img = img.astype(np.float32); net = p.shell["net"]; openn = np.zeros(len(net.P), bool); openn[net.edge] = True; W, H = p.aspect; px = W / w; hl, sl = q.get("hem_line", .12) / 100, q.get("seam_line", .07) / 100
    for g, name in zip(net.G, net.names):
        x, y, a, b, n, m = p.rect[name]; P = p.shell["form"][g]; long = np.linalg.norm(np.diff(P, axis=0), axis=2).sum(0); x0, x1 = int((x * W + .004) / px), int(np.ceil((x * W + a * W - .004) / px)); y0, y1 = (y * H + .004) / (H / h), (y * H + b * H - .004) / (H / h); u = np.linspace(0, m - 1, max(2, x1 - x0)); L = np.interp(u, np.arange(m), long); Y = np.arange(max(0, int(y0) - 4), min(h, int(y1) + 5)); v = (Y - y0) / (y1 - y0)
        for row, d in ((0, v), (-1, 1 - v)):
            wide = hl if openn[g[row]].all() else sl if "袖" in name and row == 0 else 0
            if not wide or p.shell["kind"] == "collar" and row == 0 or p.shell["kind"] == "foot" and row == -1: continue
            D = d[:, None] * L[None]; k = np.clip((wide - D) / (H / h) + .5, 0, 1) * (1. if openn[g[row]].all() else .6); c = slice(max(0, x0 - 4), min(w, x1 + 4)); kk = np.pad(k, ((0, 0), (4, 4)), mode="edge")[:, (0 if x0 >= 4 else 4 - x0):][:, :c.stop - c.start]; A = img[Y[0]:Y[-1] + 1, c]; img[Y[0]:Y[-1] + 1, c] = A * (1 - kk[..., None]) + np.array(color, np.float32) * kk[..., None]
    for z, wide in q.get("lines", ()) if "胴" in p.rect else ():
        x, y, a, b, n, m = p.rect["胴"]; Zg = p.shell["form"][net.G[net.names.index("胴")]][..., 2]; x0, x1, y0, y1 = int(x * w), int((x + a) * w), int(y * h), int((y + b) * h); from scipy.ndimage import map_coordinates; Zi = map_coordinates(Zg, np.meshgrid(np.linspace(0, n - 1, y1 - y0), np.linspace(0, m - 1, x1 - x0), indexing="ij"), order=1, mode="nearest"); k = np.clip((wide / 200 - np.abs(Zi - z / 100)) / (H / h) + .5, 0, 1)[..., None]; img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - k) + np.array(color, np.float32) * k
    return np.ascontiguousarray(np.clip(img + .5, 0, 255).astype(np.uint8))


def make(d, mats, against, folder="."):
    q = d["shell"]; bad = set(q) - KEYS
    if bad: raise ValueError(f"{d['name']}: shell に知らない項目があります：{'、'.join(sorted(bad))}（使えるのは {'・'.join(sorted(KEYS))}）")
    k = q.get("kind", "top"); make_ = dict(top=lambda: top(q, skin), legs=lambda: legs(q, skin), band=lambda: band(q, skin, against.get("parts", {}), worn), foot=lambda: foot(q, skin), shaft=lambda: shaft(q, skin, against.get("parts", {})), collar=lambda: collar(q, skin, worn)); worn = {k[7:]: v for k, v in against.get("rims", {}).items() if k.startswith("#shell ")}
    if k not in make_: raise ValueError(f"{d['name']}: shell の kind は {'・'.join(make_)} のどれかです（今は {k!r}）")
    skin = Skin(against)
    try: net, S, F = make_[k]()
    except ValueError as e: raise ValueError(f"{d['name']}: {e}") from e
    p = sew(d["name"], net, F, mats, q.get("thick", .16) / 100, q.get("layout")); p.shell = dict(net=net, snug=S, form=F, kind=k, sway=q.get("sway"), ease=q.get("ease"), node=p.node, draw=getattr(net, "draw", None)); against.setdefault("rims", {})["#shell " + d["name"]] = p.shell      # えりが、載せる服の網目を使う。ファイルをまたいで渡る入れ物は rims だけ
    if q.get("picture"): mats[0].texture, mats[0].color = ruled(p, picture(q["picture"], folder), q), (1, 1, 1)
    return p


def rims(p): return [p.shell["form"][l] for l in p.shell["net"].loops()]


def bind(p, f, at=None):
    """布の下の肌から、骨の重みと曲げの補正を受け取り、布の上でならす"""
    net, S, F = (p.shell[k] for k in ("net", "snug", "form")); tree = Tree(f.V, f.T); q, t = tree.near(S)[:2]; T = f.T[t]; A, B, C = (f.V[T[:, i]] for i in range(3)); n = np.cross(B - A, C - A); s = np.maximum((n * n).sum(1), 1e-18); u = (np.cross(C - B, q - B) * n).sum(1) / s; v = (np.cross(A - C, q - C) * n).sum(1) / s; w = np.clip(np.stack([u, v, 1 - u - v], 1), 0, 1); w /= w.sum(1, keepdims=True)
    take = lambda x: (x[T] * (w if x.ndim == 1 else w[..., None])).sum(1); names = [k for k, x in f.W.items() if x[T].max() > 1e-3]; keys = [k for k, x in f.keys.items() if k.startswith("Pose.") and np.abs(x[T]).max() > 1e-5]
    X = np.concatenate([np.stack([take(f.W[k]) for k in names], 1)] + [take(f.keys[k]) * 20 for k in keys], 1); ease = np.linalg.norm(F - S, axis=1); lift = np.clip((ease - .002) / .012, .10, 1)[:, None]
    for _ in range(int(p.shell.get("ease") or 14)): X = X + .6 * lift * (net.mean(X) - X)
    W = np.maximum(X[:, :len(names)], 0); W /= np.maximum(W.sum(1, keepdims=True), 1e-9); p.W = {k: W[p.node, i] for i, k in enumerate(names) if W[:, i].max() > 1e-3}; o = len(names); p.keys.update({k: X[p.node, o + 3 * i:o + 3 * i + 3] / 20 for i, k in enumerate(keys)})
    if p.shell.get("sway") and at: from . import hang; hang.sleeves(p, at, p.shell["sway"])
