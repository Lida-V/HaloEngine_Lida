# Copyright (c) 2026 Lida
"""ひざを覆う服（タイツ・ズボン・長い靴）を、作り直したひざ（kneecap.py）に付いて行かせる。ひじを覆う手袋・長袖は、elbow.py が肌と一緒に解く
脚に沿う服（hug）：点を、いちばん近い肌の面の上の場所と浮きで覚え、曲げた肌の上へ同じ浮きで置く → 裏で重なる所は平らに押し合わせる → 骨の重みは肌から写し、残りを服の曲げの補正へ入れる（follow）
肌から離れて垂れる服（着物・広がったズボン）と、範囲の外の点：前に肌から写したひざの補正を、新しい肌の補正との差の分だけ直す（again）
どちらも、伸ばした形は変えない"""
import numpy as np

LOOSE = .035       # ひざのまわりでこれより肌から離れる服は、脚に沿う服とみなさない m
PANTS = .05        # 片脚を一周おおうズボンなら、ここまで離れていても脚に沿う服とみなす m（スカートは片脚を一周しないので入らない）
NEAR = .012, .02   # 肌の補正を写す距離 m（make/character.py の follow_pose と同じ）
GAP = .0012        # 裏で押し合う布の間に残すすき間 m
PLY = .0012        # 挟まれた布に残す厚み m
EASE = .004        # 肌からこれより離れる服は、ゆとりのある服とみなす m
IRON = 0., .7, 1.4, 2., 2.8  # 折り目からこの範囲の、縮んだ布の細かい波をならす（関節から折り目までの奥行きに対する倍率）。重なりが消える、いちばん狭い範囲を使う
SOFT = 3.5         # ゆとりのある布の、曲げた動きを均す長さ（網目の間隔に対する倍率）。網目より短いと、折り目の端の布が細かく折れたまま残る
SPREAD = .5        # 挟まれた所から離れるにつれて、布がふくらみを取り戻す割合（布に沿った長さに対して）


def _skin(b, sd):
    """(ひざの寸法, 脚の肌の面)。服で隠した面は、隠す前の面を使う"""
    from .kneecap import frame, whole
    x = frame(b, b.face, sd); T = whole(b, x[6] & (np.abs(x[4]) < .06)); return x, T[x[6][T].all(1)]


LIMB = {"knee": ("UpperLeg", "LowerLeg", "Foot"), "elbow": ("UpperArm", "Forearm", "Hand")}


def _limb(p, sd, joint="knee"):
    """部品 p の点ごとの、脚（腕）の骨の重みの合計"""
    names = (*LIMB[joint], "KneeBend" if joint == "knee" else "ElbowBend"); return sum((np.asarray(v, float) for n, v in p.W.items() if n.endswith(f".{sd}") and n.startswith(names)), np.zeros(len(p.V)))


def away(X, H):
    """点 X から、いちばん近い骨の線（H を順につないだ折れ線）へ下ろした向き → 線から外へのベクトル"""
    o = []
    for a, c in zip(H, H[1:]): u = c - a; s = np.clip(((X - a) @ u) / (u @ u), 0, 1); o.append(X - a - s[:, None] * u)
    o = np.stack(o); return o[np.linalg.norm(o, axis=2).argmin(0), np.arange(len(X))]


def radial(b, X, joint, sd):
    """点 X の、脚（腕）の骨の線から外へのベクトル"""
    return away(X, [b.rig.H[b.rig.i[f"{n}.{sd}"]] for n in LIMB[joint]])


def wraps(b, p, joint, sd="L"):
    """服 p が関節を一周おおっていれば、骨からの距離 m（半分の太さ）。おおっていなければ None"""
    at = b.rig.H[b.rig.i[f"{LIMB[joint][1]}.{sd}"]]; ax = 2 if joint == "knee" else 1
    if p is b.face or not len(p.T) or not p.W or not any(m.visible for m in p.mats): return None
    c = np.flatnonzero((_limb(p, sd, joint) > .5) & (np.linalg.norm(p.V - at, axis=1) < .24) & (np.abs(p.V[:, ax] - at[ax]) < .03))
    if len(c) < 24: return None
    o = radial(b, p.V[c], joint, sd); v = o[:, 1 if ax == 2 else 2]; return float(np.median(np.linalg.norm(o, axis=1))) if len(np.unique(((np.arctan2(v, o[:, 0]) + np.pi) / (np.pi / 4)).astype(int) % 8)) == 8 else None


def seams(p):
    """点の組。縫い目で分かれた点を1つとみなす。つながりを持たない部品（自動の服など）は、同じ場所の点をまとめる"""
    from ..core.geom import weld
    return p.weld if p.weld is not None else weld(p.V, 1e-6)


def hug(b):
    """ひざの上下で脚に沿う服（タイツ・ズボン・長い靴）→ [部品]。左右が別の部品でもよい"""
    out = _hug(b, "L"); return out + [p for p in _hug(b, "R") if not any(p is q for q in out)]


def _hug(b, sd):
    from ..core.geom import Tree
    from .kneecap import REACH
    x, T = _skin(b, sd); z0 = b.rig.H[b.rig.i[f"LowerLeg.{sd}"], 2]; tree, out = None, []
    for p in b.parts.values():
        if p is b.face or not len(p.V) or not p.W or not any(m.visible for m in p.mats): continue
        k = (np.abs(p.V[:, 2] - z0) * 100 < REACH[1]) & (_limb(p, sd) > .5)
        if k.sum() < 8: continue
        if not len(T): raise ValueError("knee: ひざの肌が見つかりません")
        tree = tree or Tree(b.face.V, T)
        d = np.percentile(np.linalg.norm(p.V[k] - tree.near(p.V[k])[0], axis=1), 95)
        if d < LOOSE or (d < PANTS and wraps(b, p, "knee", sd) is not None): out.append(p)
    return out


def again(b, was):
    """前に肌から写したひざの補正を、肌の補正の変わった分だけ直す。was は作り直す前の、肌の補正（名前 → 点ごとの量）"""
    from ..core.geom import Tree
    f = b.face; new = {k: f.keys.get(k, 0) - v for k, v in was.items()}; done = []
    for p in b.parts.values():
        mine = [k for k in was if k in p.keys and p is not f]
        if not mine: continue
        T = getattr(b, "skin_T", None); T = np.asarray(f.T if T is None else T); q, t, u = _on(Tree(f.V, T), f.V, T, p.V); d = np.linalg.norm(q - p.V, axis=1); s = np.clip((d - NEAR[0]) / (NEAR[1] - NEAR[0]), 0, 1); s = 1 - s * s * (3 - 2 * s)
        for k in mine: p.keys[k] = p.keys[k] + (new[k][t] * u[..., None]).sum(1) * s[:, None]
        done.append(p)
    return done


def _on(tree, V, T, X):
    """点 X にいちばん近い面の上の (場所, 面の3点, 3点の割合)"""
    q, t = tree.near(X); t = T[t]; e0, e1, e2 = V[t[:, 1]] - V[t[:, 0]], V[t[:, 2]] - V[t[:, 0]], q - V[t[:, 0]]; a, h, k = (e0 * e0).sum(1), (e0 * e1).sum(1), (e1 * e1).sum(1); s0, s1 = (e2 * e0).sum(1), (e2 * e1).sum(1); d = np.maximum(a * k - h * h, 1e-18); y = np.clip((k * s0 - h * s1) / d, 0, 1); v = np.clip((a * s1 - h * s0) / d, 0, 1); return q, t, np.stack([1 - y - v, y, v], 1)


def _outer(X, K, m, i, up, out):
    """表と裏の2枚などに分かれた服の、いちばん外の面の点か。out は点 i ごとの、肌の外の向き。
    裾で表と裏がつながっている服もあるので、外を向く面だけで分けてから、いちばん外の1枚を選ぶ。広さが一番の3割に届かない切れ端は選ばない"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    O = np.zeros((m, 3)); O[i] = out; F = K[(np.cross(X[K[:, 1]] - X[K[:, 0]], X[K[:, 2]] - X[K[:, 0]]) * O[K].sum(1)).sum(1) > 0]
    if not len(F): F = K
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]]]); c = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (m, m)), False)[1]; use = np.zeros(m, bool); use[F] = True; q = np.flatnonzero(use[i]); n = np.bincount(c[i[q]]); k = np.flatnonzero(n >= .3 * n.max()); return use & (c == max(k, key=lambda x: np.median(up[q[c[i[q]] == x]])))


def squeeze(up, Q, N, V, T, E, L):
    """曲げた肌の間に挟まれた布の、肌からの離れ。up は伸ばしたときの離れ、Q・N は曲げた肌の上の場所と外の向き、V・T は曲げた肌、E・L は布の辺（点の番号）と休止の長さ
    向かい側の肌までの空きの半分より外へは、ふくらめない。折り目の線では向かいが見えないので、まわりの点の値から辺づたいに決める"""
    from ..core.geom import Tree
    d, i = Tree(V, T).ray(Q + N * .001, N, 2.5 * float(up.max()) + .001)[:2]; d, i = np.ravel(d) + .001, np.ravel(i).astype(int); hit = np.isfinite(d) & (i >= 0); F = V[T[np.where(hit, i, 0)]]; hit &= (np.cross(F[:, 1] - F[:, 0], F[:, 2] - F[:, 0]) * N).sum(1) < 0; room = np.where(hit, np.maximum(d / 2 - PLY, PLY), 1.)
    for _ in range(40):
        old = room.copy(); np.minimum.at(room, E[:, 0], old[E[:, 1]] + SPREAD * L); np.minimum.at(room, E[:, 1], old[E[:, 0]] + SPREAD * L)
        if np.abs(room - old).max() < 1e-6: break
    u = np.maximum(up, 1e-5); return np.where(up > 0, u / (1 + (u / room) ** 4) ** .25, up)


def crease(X, Y, H, a, b, back, soft=.001):
    """曲げた形 Y の、裏の折り目の場所 → (横, 休止の高さ)。a・b は関節から付け根へ・先への向き。いちばん奥（関節に近い所）を横に並べて読む"""
    e = a + b; e = e / np.linalg.norm(e); i = np.flatnonzero(back & (np.abs(X[:, 2] - H[2]) < .035)); u, x = (Y[i] - H) @ e, X[i, 1]; y = np.linspace(*np.percentile(x, (8, 92)), 13); z = np.full(13, np.nan)
    for k, q in enumerate(y):
        s = np.abs(x - q) < .007
        if s.any(): d = u[s]; z[k] = np.average(X[i[s], 2], weights=np.exp(-(d - d.min()) / soft))
    ok = np.flatnonzero(np.isfinite(z)); p, q = np.triu_indices(len(ok), 1); m = np.median((z[ok][q] - z[ok][p]) / (y[ok][q] - y[ok][p])) if len(ok) > 2 else 0.; c = np.median(z[ok] - m * y[ok]); return np.array([x.min(), x.max()]), m * np.array([x.min(), x.max()]) + c      # 布の折り目はまっすぐ。外れた点に引かれない線を当てる


def pierced(V, T, g, least=.0005):
    """面どうしが交わる線の長さ cm。深さが least m に届かない、触れているだけの所は数えない"""
    from ..quality.cross import crossing
    x = crossing(V, T, GA=g[T]); i, j = x["i"].astype(int), x["j"].astype(int)
    if not len(i): return 0.
    n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
    def depth(a, c): s = ((V[T[a]] - V[T[c]][:, :1]) * n[c][:, None]).sum(2); return np.minimum(np.maximum(s, 0).max(1), np.maximum(-s, 0).max(1))      # 片方の3点が、もう片方の面の表と裏へ出た長さの、短い方
    return float(x["length"][np.minimum(depth(i, j), depth(j, i)) > least].sum() * 100)


def press(X, Y, K, H, a, b, part, deep_, line, gap, hold=None):
    """ゆとりのある布の押し合わせ。重なっていなければ何もしない。重なっていれば、きわをならす範囲を変えて _press を試し、外の1枚が自分に食い込む長さがいちばん短い形（同じくらいなら、ならす範囲の狭い方）を選ぶ"""
    g = np.arange(len(X)); cut = lambda V: pierced(V, K, g); best = cut(Y), Y
    for n in IRON:
        if best[0] < .05: break
        Z = _press(X, Y, K, H, a, b, part, deep_, line, gap, n, hold); x = cut(Z)
        if x < best[0] - .2 or x < .05: best = x, Z
    return best[1]


def _press(X, Y, K, H, a, b, part, deep_, line, gap, wave, hold):
    """ゆとりのある布の押し合わせ。折り目より付け根側の布と先側の布を、間の1枚のなだらかな面で必ず分ける。
    X・Y は休止と曲げた形、K は外の1枚の面、a・b は関節から付け根へ・先への向き、part は点ごとの効かせる割合（裏 1 → 横 0）、deep_ は折り目へ並べ直す割合（真裏だけ）、line は折り目 (横, 休止の高さ)、gap は残すすき間、wave はきわをならす範囲（IRON）、hold は動かさない割合（袖口の近く。向かいの布が譲る）"""
    from scipy.spatial import cKDTree
    from .polish import solve
    from .kneecap import _ss
    e = a + b; e = e / np.linalg.norm(e); n = a - b; n = n - e * (n @ e); n /= np.linalg.norm(n); c = np.cross(n, e); use = np.zeros(len(X), bool); use[K] = True; part = part * use; s = X[:, 2] - np.interp(X[:, 1], *line); hi = s > 0; on = part > 0; slope = .5 * float(a @ e); Z = Y.copy()
    y = np.linspace(X[on, 1].min(), X[on, 1].max(), 13); step = np.median(np.linalg.norm(X[K[:, 0]] - X[K[:, 1]], axis=1))
    for turn in range(3):
        q = Z - H; u, v, k = q @ e, q @ c, q @ n
        if turn == 0:
            iron = wave * float(np.median(u[on & (np.abs(s) < step)]))
            for side in (hi, ~hi):      # 折り目のきわで縮んだ布は細かく波打つので、片側ずつ、なだらかな面へならす
                i = np.flatnonzero(on & side & (np.abs(s) < iron) & (deep_ > 0))
                if len(i) < 24 or not wave: continue
                h, x = np.abs(s[i]) / iron, (v[i] - v[i].mean()) / .05; B = np.stack([np.ones(len(i)), h, x, h * h, h * x, x * x], 1); w = deep_[i] * (1 - _ss(.5, 1, h)) * part[i]; G = B * deep_[i, None]
                for z in (u, k): z[i] += w * (B @ np.linalg.solve(G.T @ B + np.eye(6) * 1e-6, G.T @ z[i]) - z[i])
        i = np.flatnonzero(on & (np.abs(s) < step)); d = np.array([np.median(u[i[r]]) if (r := np.abs(X[i, 1] - x) < .012).any() else np.nan for x in y]); f = np.isfinite(d)
        if f.sum() < 3: return Y
        deep = np.interp(X[:, 1], y[f], np.convolve(np.pad(d[f], 1, mode="edge"), [.25, .5, .25], "valid")); u = u + part * deep_ * (1 - _ss(.7 * iron, 1.2 * iron + 1e-9, np.abs(s))) * (np.clip(u, deep + slope * np.abs(s), deep + np.abs(s)) - u)      # 折り目のきわの布が、折り目より奥へ回り込んで重ならないように並べる
        B = np.stack([np.ones(len(u)), u * 10, v * 10, u * u * 100, u * v * 100, v * v * 100], 1); g = np.round(np.c_[u, v] / .008).astype(int); key = g[:, 0] * 10000 + g[:, 1]; rows, mid, end = [], [], float(np.median(d[f])) + .015      # 両側の布の真ん中を通る、なだらかな面
        for x in np.intersect1d(key[on & hi & (u > deep)], key[on & ~hi & (u > deep)]):
            r = on & (key == x); h0, h1 = k[r & hi].mean(), k[r & ~hi].mean()
            if abs(h0 - h1) < .03: q = .5 if hold is None else .5 * (1 - hold[r & ~hi].mean()); rows.append(B[r].mean(0)); mid.append(h1 + (h0 - h1) * q); end = max(end, float(u[r].mean()))
        w = np.linalg.solve(np.array(rows).T @ np.array(rows) + np.eye(6) * .5, np.array(rows).T @ np.array(mid)) if len(rows) > 6 else np.zeros(6); M = B @ w; far = gap / 2 * np.maximum(_ss(0, .015, u - deep), _ss(0, .012, np.abs(s))); top = np.abs(s) + far; k = k + part * (1. if hold is None else 1 - hold) * (1 - _ss(end, end + .03, u)) * (np.where(hi, np.clip(k, M + far, M + top), np.clip(k, M - top, M - far)) - k);      # 折り目に近い布は、面からの離れも、折り目までの長さより大きくしない（折り目の線が片側へ垂れ込まない）
        if hold is not None:      # 動かさない布の向かいは、その布の今の位置より向こうまで譲る
            lo, up_ = np.flatnonzero(use & ~hi & (hold > 0)), np.flatnonzero(on & hi & (u > deep))
            if len(lo) > 8 and len(up_): d_, m_ = cKDTree(np.c_[u, v][lo]).query(np.c_[u, v][up_], 8); q_ = d_ < np.maximum(.015, 1.5 * d_[:, :1]); high = np.where(q_, k[lo][m_], -9).max(1); k[up_] += part[up_] * (d_[:, 0] < .015) * _ss(0, .3, hold[lo][m_[:, 0]]) * np.maximum(high + gap - k[up_], 0)      # 布は丸いので、まわりの平均でなく、いちばん高い所に合わせる
        Q = H + u[:, None] * e + v[:, None] * c + k[:, None] * n
        if turn == 2: return np.where(on[:, None], Q, Y)
        Z = Y + solve(X, K, np.full(len(X), .006), on.astype(float), np.where(on[:, None], Q, Y) - Y)


def _along(X, Y, Z, lead, rest, fold, Near):
    """外の面 lead が Y → Z へ動いた分だけ、重なる残りの面 rest も動かす。折り目の上と下は混ぜない"""
    out = np.where(lead[:, None], Z, Y); k, q = np.flatnonzero(lead), np.flatnonzero(rest)
    if not len(q) or not fold: return out
    y, z = fold[0]; above = lambda v: X[v, 2] > np.interp(X[v, 1], y, z)
    for s in (True, False):
        a, b = k[above(k) == s], q[above(q) == s]
        if len(a) and len(b): d, n = Near(X[a]).query(X[b], 4); w = 1 / (d + 1e-4); w /= w.sum(1, keepdims=True); out[b] += ((Z - Y)[a[n]] * w[..., None]).sum(1)
    return out


def follow(b, parts, degs, names):
    """作り直した肌のひざに、服 parts を合わせる → 部品ごとの、曲げた形が動いた量の最大 mm"""
    from ..core.geom import Tree, normals
    from . import fix
    from scipy.spatial import cKDTree
    from .elbow import _tidy
    from .kneecap import REACH, _back, _part, _ss, bent
    from .polish import solve
    f, r = b.face, b.rig; gf = f.weld if f.weld is not None else np.arange(len(f.V)); out = {}
    for sd in "LR":
        x, T = _skin(b, sd); tree = Tree(f.V, T); skin = np.zeros(len(f.V), bool); skin[T] = True; skin &= np.degrees(np.abs(np.arctan2(f.V[:, 1] - x[0][1], f.V[:, 0] - x[0][0]))) > 125; N0 = normals(f.V, T, gf); j, u, w = (r.i[f"{n}.{sd}"] for n in ("LowerLeg", "UpperLeg", "Foot")); z0 = r.H[j, 2]; A = {}
        for d in degs: V, M = bent(b, f, sd, d); D, P = r.fk(fix.pose_G(r, fix.poses()["knee90"], float(d), sd), np.zeros((1, 3)))[:2]; A[d] = V, M, normals(V, T, gf), D, P
        for p in parts:
            g = seams(p); m = g.max() + 1; c = np.maximum(np.bincount(g, minlength=m), 1)[:, None]; mean = lambda v: np.stack([np.bincount(g, v[:, i], m) for i in range(v.shape[1])], 1) / c; X = mean(p.V); on = _limb(p, sd) > .5; leg = np.zeros(m, bool); leg[g[on]] = True; z = np.abs(X[:, 2] - z0) * 100; hot = leg & (z < REACH[1]); near = leg & (z < REACH[1] + 5); F = g[np.asarray(p.T)]; F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])]; K = F[near[F].all(1)]; i = np.flatnonzero(hot)
            if len(i) < 8 or not len(K): continue
            q, t, B = _on(tree, f.V, T, X[i]); on_ = lambda Z: (Z[t] * B[..., None]).sum(1)
            n = on_(N0); n /= np.maximum(np.linalg.norm(n, axis=1), 1e-9)[:, None]; o = X[i] - q; up = (o * n).sum(1); side = o - up[:, None] * n; e = _ss(*REACH, z[i]); old = {d: bent(b, p, sd, d)[0] for d in degs}; ang = np.degrees(np.abs(np.arctan2(X[:, 1] - x[0][1], X[:, 0] - x[0][0]))); lead = _outer(X, K, m, i, up, n); goal, line = {}, None; ix = np.full(m, -1); ix[i] = np.arange(len(i)); E = np.unique(np.sort(np.concatenate([K[:, [0, 1]], K[:, [1, 2]], K[:, [2, 0]]]), 1), axis=0); E = E[(ix[E] >= 0).all(1)]; L = np.linalg.norm(X[E[:, 0]] - X[E[:, 1]], axis=1); E = ix[E]; wide = np.median(np.abs(up)) > EASE; end = REACH[1] + (10 if wide else 5)
            if wide: e = _ss(REACH[0] / 3, REACH[1], z[i])      # 短い範囲で切り替えると、ももの途中に角が出る
            if wide:      # 深く曲げると、ゆとりのある布は関節から離れた所まで触れる
                near = leg & (z < end); K = F[near[F].all(1)]; i_ = np.flatnonzero(near); q_, t_, Bq = _on(tree, f.V, T, X[i_]); nq = (N0[t_] * Bq[..., None]).sum(1); lead = _outer(X, K, m, i_, ((X[i_] - q_) * nq).sum(1), nq)
            for n_ in list(dict.fromkeys([*f.W, *p.W])):      # 重みは肌から写す（端は今の重みへなめらかに戻す）
                sk = (np.asarray(f.W[n_], float)[t] * B).sum(1) if n_ in f.W else np.zeros(len(i)); own = np.asarray(p.W.get(n_, np.zeros(len(p.V))), float); now = np.bincount(g, own, m) / c[:, 0]; new = now.copy(); new[i] = sk * (1 - e) + now[i] * e
                if np.abs(new - now).max() > 1e-6: go = hot[g]; o_ = own.copy(); o_[go] = new[g[go]]; p.W[n_] = o_
            if len(p.W) > 4: _tidy(p, np.flatnonzero(hot[g]))
            s = sum(np.asarray(p.W[k_], float) for k_ in p.W); p.W = {k_: np.where(hot[g], np.asarray(o_, float) / np.maximum(s, 1e-9), o_) for k_, o_ in p.W.items()}
            for d in sorted(degs, key=lambda d: abs(d - 120)):      # 折り目がはっきり出る角度から。折り目は、どの角度でも布の同じ線にする
                V, M, N, D, P = A[d]; nb = on_(N); nb /= np.maximum(np.linalg.norm(nb, axis=1), 1e-9)[:, None]; S = np.einsum("nij,nj->ni", (M[t] * B[..., None, None]).sum(1), side); rigid = np.where((X[:, 2] > z0)[:, None], X, (X - r.H[j]) @ D[j, 0].T + P[j, 0]); Y = rigid.copy(); v_ = squeeze(up, on_(V), nb, V, T, E, L); Y[i] = (on_(V) + v_[:, None] * nb + S) * (1 - e)[:, None] + rigid[i] * e[:, None]; w_ = (hot * (1 - _ss(REACH[0], REACH[1], z))).astype(float); Y = X + solve(X, K, np.full(m, max(.012, SOFT * float(np.median(L))) if wide else .012), w_, Y - X); a_, b_ = r.H[u] - r.H[j], D[j, 0] @ (r.H[w] - r.H[j]); fold = []; s = near & lead; back = s & (ang > 125); A_, B_ = a_ / np.linalg.norm(a_), b_ / np.linalg.norm(b_)
                if (back & (np.abs(X[:, 2] - z0) < .03)).sum() > 8:
                    F_ = K[lead[K].all(1)]
                    if wide: line = line or crease(f.V, V, r.H[j], A_, B_, skin); fold = [line]; Z = press(X, Y, F_, r.H[j], A_, B_, _ss(95, 125, ang) * s * (1 - _ss(end - 5, end, z)), _ss(125, 145, ang), fold[0], GAP)
                    else: Z = _part(X, Y, F_, r.H[j], A_, B_, back, GAP, .001, fold)
                    Y = _along(X, Y, Z, s, near & ~lead, fold, cKDTree)
                goal[d] = Y
            for c_, d in zip(names, degs):
                D, P = A[d][3:]; amount = {k_: float(np.ravel(v_)[0]) for k_, v_ in b.drive(D).items()}; me = f"{c_}.{sd}"; go = (near if wide else hot)[g]; E = _back(p, r, D, P, goal[d][g] + (p.V - X[g])) - p.V; E = E - sum((p.keys[k_] * v_ for k_, v_ in amount.items() if k_ != me and k_ in p.keys and abs(v_) > 1e-6), np.zeros_like(E)); p.keys[me] = np.where(go[:, None], E / amount[me], p.keys.get(me, np.zeros_like(E))); out[p.name] = max(out.get(p.name, 0), round(float(np.linalg.norm(bent(b, p, sd, d)[0] - old[d], axis=1)[go].max()) * 1000, 1))
    return out
