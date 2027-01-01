# Copyright (c) 2026 Lida
"""口の線と唇の塗り。線は唇の縁の点そのものから作る（どの表情・角度でも縁から離れず、途切れない）。
  lipline.paint(S, q)     肌の図 S（style の st["skin"]）の口まわりの写し跡を消し、下唇の淡い色とつやを左右対称に置く
  lipline.wear(b, q)      素体 b（style.Body）の Mouth.Line を作り直す。戻り値は線の絵（両端へ濃くなる帯）
q は look.json の "mouth"。長さは、口の幅の半分 M か、目からあごまでの長さ u に対する比。省いた値は SET。
上の線は、まん中が細く、口角の手前で太く、先を細く払う。下の線は、口が開くほど出てくる（閉じた口では上の線に隠れる）"""
import re
import numpy as np
from scipy.ndimage import maximum_filter1d
from ..core.geom import Tree, ss, unit

SET = dict(
    line=dict(at=(0., .45, .82, 1.), wide=(.030, .042, .072, .040), flick=(.045, .026), low=(.026, .050), lift=.026, wrap=.060),      # at まん中 0→口角 1、wide 上の線の太さ、flick 口角の先の払い（横, 上）、low 下の線の太さ（まん中, 口角の手前）、lift 肌からの浮き、wrap 内側の縁が唇の裏へ回り込む深さ。どれも÷M
    ends=(.45, .9), middle="#a8625c", end="#3f2526",      # 線の色：まん中 middle、ends の間で口角の色 end へ
    lip=dict(color=(.975, .86, .85), size=(.115, .036), down=.030, shine=(.026, .0065), at=.026, clear=(.33, .15)))      # 下唇の色（肌に掛ける）、大きさ、口の線からの下がり、つやの大きさと位置、写し跡を消す範囲。どれも÷u


# 動画の口の描き方（look.json の mouth に "style": "drawn"）。閉じた口は、両端が濃く丸く、まん中で消えそうに細い線。下唇は、線のすぐ下の小さな桃色の弧と、白いつや。開いた口は、同じ線が口をぐるりと囲む
DRAWN = dict(
    line=dict(at=(0., .30, .62, .86, 1.), wide=(.012, .022, .048, .092, .104), flick=(0., 0.), low=(.034, .050), lift=.062, wrap=.060, open=(.032, .032, .040, .062, .072), dot=.44, high=.050, proud=.045, thick=(.75, .25, .25), thin={45: 1., 60: .85, 90: .55}),      # wide 閉じた口、open 大きく開いた口の、上の線の太さ。dot 端の丸の半径÷線の太さ、high 口角の近くで足す浮き（くぼんだ口角で、肌に沈んで欠けないように）、proud 上唇を大きく上げるときに足す浮き。thick あご・下唇・上唇の動きで、線が太る割合。thin 見る角度 → 線の太さ（真横の絵は、正面より線が細い）
    ends=(.25, .75), middle="#4d2c2c", end="#34181b",
    lip=dict(color=(.965, .81, .82), half=.120, deep=.034, sag=.019, soft=.0045, clear=(.33, .15), light=dict(down=.0205, size=(.0100, .0060), lift=.0011)))      # half 桃色の弧の半分の幅、deep まん中の深さ、sag 口角の線が上がる量、soft 縁のぼかし、light 白いつや（線から下の位置、半分の大きさ）。どれも÷u


def setting(q):
    if (q or {}).get("style") == "drawn": q = dict(q); return SET | {k: (DRAWN[k] | q.get(k, {}) if isinstance(DRAWN[k], dict) else q.get(k, DRAWN[k])) for k in DRAWN} | dict(style="drawn")
    q = dict(q or {}); return SET | {k: (SET[k] | q[k] if isinstance(SET[k], dict) else q[k]) for k in SET if k in q}


DOT = 12      # 口角の丸の角の数


def _hex(c): return np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)], float)


def paint(S, q):
    q = setting(q)["lip"]; R = S["ratio"]; h, w = R.shape[:2]; ez, _ = S["eye"]; u = S["chin"] - ez; Y, X = np.mgrid[:h, :w].astype(np.float32); x, y = (X - S["eyemid"]) / u, (Y - S["mouth"]) / u
    keep = ss(.75, 1., np.hypot(x / q["clear"][0], y / q["clear"][1]))
    if "half" in q:
        t = np.abs(x) / q["half"]; top = -q["sag"] * (x / .149) ** 2; low = top + q["deep"] * np.maximum(1 - t ** 2, 0) ** .85; a = ss(-.002, .002, y - top) * (1 - ss(-q["soft"], q["soft"], y - low)) * (1 - ss(.80, 1., t)); S["ratio"] = ((1 + (R - 1) * keep[..., None]) * (1 - a[..., None] * (1 - np.array(q["color"], np.float32)))).astype(np.float32); return
    d = np.hypot(x / q["size"][0], (y - q["down"]) / q["size"][1]); a = (1 - ss(.35, 1.05, d)) * (1 - .85 * (1 - ss(.6, 1.05, np.hypot(x / q["shine"][0], (y - q["at"]) / q["shine"][1]))))
    S["ratio"] = ((1 + (R - 1) * keep[..., None]) * (1 - a[..., None] * (1 - np.array(q["color"], np.float32)))).astype(np.float32)


def rims(b):
    """上唇・下唇の縁の点の番号（本人の右の口角 → 左の口角）。肌と口の袋の境の輪を、あごを開いた形でたどる（閉じた唇は上下が同じ場所にあるため）"""
    n = b.face; V, T, k = b.V(n), b.T(n), b.kind(n); J = b.key(n, "jawOpen"); w = np.unique(np.round(np.c_[V, V + J] / 1e-5).astype(np.int64), axis=0, return_inverse=True)[1].ravel()
    e = lambda m: {tuple(sorted(x)) for t in w[T[m]] for x in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])) if x[0] != x[1]}
    E = e(np.isin(k, ("skin", "skin_plain")) & (np.abs(V[T][:, :, 2].mean(1) - b.info["landmarks"]["mouth"][2]) < .35 * b.unit)) & e(k == "oral"); nb = {}
    for x, y in E: nb.setdefault(x, []).append(y); nb.setdefault(y, []).append(x)
    if not nb or any(len(v) != 2 for v in nb.values()): raise ValueError("口の縁が1つの輪になっていません")
    first = np.full(w.max() + 1, -1); first[w[::-1]] = np.arange(len(w))[::-1]; a = min(nb, key=lambda i: V[first[i], 1]); ring = [a]
    while len(ring) < len(nb): ring.append(next(x for x in nb[ring[-1]] if x != (ring[-2] if len(ring) > 1 else nb[a][1])))
    ring = first[np.array(ring)]; c = int(np.argmax(V[ring, 1])); A, B = ring[:c + 1], np.r_[ring[c:], ring[:1]][::-1]; return (A, B) if J[A, 2].mean() > J[B, 2].mean() else (B, A)


def _curve(P, n, fine=False):
    """縁の点 → なめらかな線の点の重み。点に対して一次なので、休止にも表情の動きにも同じ重みが使える。fine は、端ほど細かく刻み、縁の折れ線そのものをたどる（なめらかな線だと、口角で肌の縁から離れ、すき間に肌や口の中がのぞく）。(重み (n,点), まん中 0→口角 ±1)"""
    from scipy.interpolate import CubicSpline
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; t /= t[-1]; s = np.linspace(-1, 1, n); s = (np.sign(s) * (1 - (1 - np.abs(s)) ** 1.5) + 1) / 2 if fine else (s + 1) / 2; return (np.stack([np.interp(s, t, e) for e in np.eye(len(P))], 1) if fine else CubicSpline(t, np.eye(len(P)), bc_type="natural")(s)), 2 * s - 1


MIXES = ({"a": 1.}, {"i": 1.}, {"u": 1.}, {"e": 1.}, {"o": 1.}, {"joy": 1.}, {"smile": .6, "a": .55}, {"a": .5}, {"o": .5}, {"e": .5}, {"joy": .5})      # 線の太さをそろえる口の形
SHARE = ("jawOpen", "mouthFunnel", "mouthPucker", "mouthClose", "mouthLowerDown", "mouthUpperUp", "mouthStretch")      # そろえる分を受け持つ動き。口角を上げ下げする動きと食いしばる動きは、口を閉じた形にも使うので変えない


def _ring(ang, r, back, out):
    """口角の丸の、向き → 半径。上下の線の外の角 (ang, r) を通し、口の中の側 (out の反対) は back まで細くする"""
    a = np.r_[ang, out + np.pi, out + np.pi - .7, out + np.pi + .7] % (2 * np.pi); return a, np.r_[r, back, back, back]


def even(b, keys, base, goal, sunk, soft=.004, rounds=4):
    """口の線の動きを、重ねて使う口の形に合わせる。動きは足し算なので、動きごとに太さを決めると、「あ」のように何個も重ねたとき、口角の線が設計の2倍ほどに太る。
    goal(D, 手前へ足す量) は、表情 D を組んだ顔の上にじかに作った線の点。それと足し算の結果との差を、点ごとの最小二乗で SHARE の動きへ割り振る。左右の動きは、自分の側の点だけを受け持つ。
    sunk(D, 点) は、線が肌に沈む量。沈む所は、目標を手前へ出して解き直す。→ {"重ねた口の形とのずれ mm": [直す前, 後], "肌に沈む量 mm": [直す前, 後]}（いちばん大きい所）"""
    from ..film.dims import Limits
    from ..film.face import solve
    f = b.face; have = set(b.keys(f)); lim = Limits(happy_eye="eyeBlinkSmile" if "eyeBlinkSmileLeft" in have else None, drawn=True, grit="mouthGrit" in have); W = [{k: float(np.ravel(v)[0]) for k, v in solve(m, marks=lim).items() if k in have and abs(float(np.ravel(v)[0])) > 1e-6} for m in MIXES]
    N = [k for k in keys if k.removesuffix("Left").removesuffix("Right") in SHARE and any(k in w for w in W)]; D = [sum(v * b.key(f, k) for k, v in w.items()) for w in W]; A = np.array([[w.get(k, 0.) for k in N] for w in W]); g = np.array([1. if max(m.values()) > .5 else .15 for m in MIXES]); keys0 = {k: keys[k] for k in N}
    y = base[:, 1] - b.mid; h = .15 * np.abs(y).max(); side = np.stack([ss(-h, h, y) if k.endswith("Left") else ss(-h, h, -y) if k.endswith("Right") else np.ones(len(y)) for k in N], 1); B = A[None] * side[:, None]; K = np.einsum("ptk,t,ptl->pkl", B, g, B) + soft * np.eye(len(N))
    now = lambda w: base + sum(v * keys[k] for k, v in w.items() if k in keys); dip = lambda: [sunk(d, now(w), 0.) for d, w in zip(D, W)]; push = [None] * len(W); first = None; before = max(float(x.max()) for x in dip())
    for _ in range(rounds):
        G = [goal(d, o) for d, o in zip(D, push)]; r = np.stack([a - base - sum(v * keys0.get(k, keys[k]) for k, v in w.items() if k in keys) for a, w in zip(G, W)]); z = np.linalg.solve(K, np.einsum("ptk,t,tpx->pkx", B, g, r)); left = r - np.einsum("ptk,pkx->tpx", B, z)
        for i, k in enumerate(N): keys[k] = keys0[k] + side[:, i:i + 1] * z[:, i]
        first = r if first is None else first; more = [sunk(d, now(w)) for d, w in zip(D, W)]
        if max(float(x.max()) for x in more) < 1e-5: break
        push = [m if p is None else p + m for p, m in zip(push, more)]
    big = lambda e: round(float(np.linalg.norm(e[g == 1], axis=2).max()) * 1000, 2); return {"重ねた口の形とのずれ mm": [big(first), big(left)], "肌に沈む量 mm": [round(before * 1000, 2), round(max(float(x.max()) for x in dip()) * 1000, 2)]}


def wear(b, q, n=65):
    q = setting(q); L = q["line"]; f = b.face; up, lo = rims(b); V, T = b.V(f), b.T(f); k = b.kind(f); M = np.ptp(V[up, 1]) / 2; near = np.linalg.norm(V[T].mean(1) - V[up].mean(0), axis=1) < 2.2 * M; T = T[near & np.isin(k, ("skin", "skin_plain"))]; tips = {}
    drawn = q.get("style") == "drawn"; (Wu, s), (Wl, _) = _curve(V[up], n, drawn), _curve(V[lo], n, drawn); a = np.abs(s); wu = np.interp(a, L["at"], L["wide"]) * M; wl = np.interp(a, (0., .8, 1.), (*L["low"], L["wide"][-1] if drawn else .030)) * M; wo = np.interp(a, L["at"], L["open"]) * M if drawn else wu

    def ribbon(D, open_, thin=1., joint=False, out_=None):
        """表情 D を組んだ形での、帯の点：上の線の外 → 内 → 裏、下の線の裏 → 内 → 外。joint は開いた口の口角のつなぎ方（線の端を細くせず、線の外側と同じ半径の丸でつなぐ。細くすると、口角に小さな段が出る）。out_ は手前へ足す量 (8, n) m"""
        tail = np.ones(n) if joint else tail_; X = V + D; t = Tree(X, T); N = np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]]); out = []
        for W, w, g, o, inn in ((Wu @ X[up], (wu + (wo - wu) * min(open_, 1.)) * thin, 1, 1., .22 if drawn else .30), (Wl @ X[lo], wl * thin, -1, open_, .30 if drawn else .55)):
            d = np.gradient(W[:, 1:], axis=0); m = unit(np.stack([-d[:, 1], d[:, 0]], 1)) * g      # 開きの外へ向く向き（左右, 高さ）
            if drawn: l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(W, axis=0), axis=1))]; G = np.exp(-((l[:, None] - l) / (.09 * M)) ** 2); G /= G.sum(1, keepdims=True); m = unit(G @ m); W = W + (G @ W - W) * (1 - ss(.88, .99, a))[:, None]      # 口角では縁が急に曲がるので、向きをならす（ならさないと、帯が折り重なってギザギザになる）
            for r, back in ((1 - inn, 0), (.06, 0), (-inn, 0), (-inn, 1))[::g]:
                p = W.copy(); p[:, 1:] += m * (w * r * o * tail)[:, None]; e = unit(np.c_[np.full(n, 1.4 * M), .75 * (p[:, 1] - b.mid), 0 * s]); x, i = t.ray(p + e * .03, -e); hit = np.isfinite(x) & (np.abs(x - .03) < .25 * M); y = np.where(hit[:, None], p + e * (.03 - np.where(hit, x, 0))[:, None], p) if r > 0 or (drawn and not back) else p
                if drawn and not back: o_ = ((y - p) * e).sum(1); y = p + e * (G @ maximum_filter1d(o_, 5))[:, None]      # 肌までの距離もならす。低くならないよう、近くのいちばん高い所を取ってから
                rise = 0 * a - L["wrap"] * o if back else L["lift"] + (L["high"] * (.3 + .7 * min(open_, 1.)) * ss(.55, .95, a) if drawn else 0 * a); out.append(y + e * (rise * M)[:, None])      # 内側の縁は、真後ろへ折って唇の裏へ回り込ませる（斜め・横から見て、線と口の中の間に肌がのぞかない）
        P = np.stack(out)      # (8, n, 3)
        if drawn:      # 口角の丸。上の線と下の線の端をつなぎ、閉じた口では線の先の丸みになる
            b_ = 2 * np.pi * np.arange(DOT) / DOT; w = (wu + (wo - wu) * min(open_, 1.)) * thin; o, deep = [], []
            if out_ is not None: P[:, :, 0] += out_
            for z in (0, -1):
                c = (P[0, z] + P[2, z]) / 4 + P[1, z] / 2; r_ = (L["dot"] + .16 * min(open_, 1.)) * w[z]
                if joint:      # 中心は上下の線の端の間。縁は、上下の線の外の角をちょうど通り、間は向きごとにつなぐ（奥行きも。頬の傾きで決めると、斜めで奥の口角の丸が頬の裏へ隠れて、切れ込みが残る）
                    c = (P[1, z] + P[6, z]) / 2; c[0] = max(P[1, z, 0], P[6, z, 0]); e_ = P[[0, 7], z] - c; l_ = np.linalg.norm(e_[:, 1:], axis=1); g_ = lambda v, back: np.interp(b_, *_ring(np.arctan2(e_[:, 2], e_[:, 1]), v, back, 0. if c[1] > b.mid else np.pi), period=2 * np.pi)
                    r_ = g_(l_, .8 * l_.min())[:, None]; deep.append(g_(e_[:, 0], 0.))
                o.append(np.r_[c[None], c + r_ * (np.cos(b_)[:, None] * [0, 1., 0] + np.sin(b_)[:, None] * [0, 0, 1.])])
            for i_, v in enumerate(o): v[1:, 0] = v[0, 0] + (deep[i_] if joint else 1.05 * abs(v[0, 1] - b.mid) - 1.05 * np.abs(v[1:, 1] - b.mid))      # 閉じた口では、頬の丸みに沿わせる
            return P, *o
        for z in (0, -1):      # 口角の先の払い：上の線の端を、横と上へ細く伸ばす
            sg = -1 if z == 0 else 1; tip = P[:3, z].mean(0) + np.array([-.02 * M, sg * L["flick"][0] * M, L["flick"][1] * M]); tips[z] = tip
        return P, tips[0].copy(), tips[-1].copy()

    def thick(name, D):
        if not drawn: return gap(D) if name in ("jawOpen", "tongueOut") else min(gap(D), .12)
        k = L["thick"]; return min(gap(D), k[0] if name in ("jawOpen", "tongueOut") else k[1] if name.startswith("mouthLower") else k[2] if name.startswith("mouthUpper") else 1. if name == "mouthGrit" else .10)
    tail_ = np.sqrt(np.clip(1 - np.clip((a - .985) / .015, 0, 1) ** 2, .12, 1)) if drawn else 1.      # 帯の端は、口角の丸の中へ収める
    gap = lambda D: float(np.clip(np.abs((D[lo] - D[up[np.round(np.linspace(0, len(up) - 1, len(lo))).astype(int)]])[:, 2]).max() / (.10 * M), 0, 1)); flat = lambda r: np.vstack([r[0].reshape(-1, 3), np.atleast_2d(r[1]), np.atleast_2d(r[2])]); base = flat(ribbon(0 * V, .04)); keys = {}
    def slim(name): m = re.fullmatch(r"AFXF_Design(\d+)_[LR]", name); return float(np.interp(float(m[1]), *zip(*sorted(L["thin"].items())))) if m and drawn and float(m[1]) <= 90 else 1.
    for name in b.keys(f):
        D = b.key(f, name)
        if max(np.abs(D[up]).max(), np.abs(D[lo]).max()) > 2e-5: much = 1.6 if drawn and name.startswith("mouthUpperUp") else 1.; keys[name] = (flat(ribbon(D * much, max(thick(name, D * much), .04), slim(name))) - base) / much; keys[name][:3 * n, 0] += np.tile(L["proud"] * M * np.clip(np.abs(Wu @ D[up])[:, 2] / (.2 * M), 0, 1), 3) if much > 1 else 0.      # 下の線の太さは、あごの開きだけで決める。表情は足し算なので、唇の動きごとに太らせると、重ねたとき口角が太くなる
    def sunk(D, P, gap=.00025, cut=5):
        """帯の面（点の間も）が、表情 D の肌より gap 手前にあるために足りない量 (8, n) m"""
        P = P[:8 * n].reshape(8, n, 3); t = Tree(V + D, T); need = np.zeros((8, n))
        for a_, b_ in ((0, 1), (1, 2), (5, 6), (6, 7)):
            for c in np.linspace(0, 1, cut): Q = P[a_] * (1 - c) + P[b_] * c; h, _ = t.ray(Q + [.02, 0, 0], np.tile([-1., 0, 0], (n, 1))); d = np.where(np.isfinite(h), .02 - h + gap, 0); d = np.maximum(d, 0); need[a_], need[b_] = np.maximum(need[a_], d), np.maximum(need[b_], d)
        return np.array([maximum_filter1d(x, 5) for x in need])
    if drawn: b.info["mouth_line"] = even(b, keys, base, lambda D, o: flat(ribbon(D, 1., joint=True, out_=o)), sunk)
    i = np.arange(n - 1); quad = lambda x, y: np.concatenate([np.stack([x + i, y + i, y + i + 1], 1), np.stack([x + i, y + i + 1, x + i + 1], 1)]); F = np.concatenate([*[quad(j * n, (j + 1) * n) for j in (0, 1, 2, 4, 5, 6)], *([[[0, 8 * n, n], [n, 8 * n, 2 * n]], [[n - 1, 2 * n - 1, 8 * n + 1], [2 * n - 1, 3 * n - 1, 8 * n + 1]]] if not drawn else [[[c, c + 1 + j, c + 1 + (j + 1) % DOT] for j in range(DOT)] for c in (8 * n, 8 * n + 1 + DOT)])])
    c = np.cross(base[F[:, 1]] - base[F[:, 0]], base[F[:, 2]] - base[F[:, 0]])[:, 0]; F[c < 0] = F[c < 0][:, ::-1]; u = np.r_[np.tile(.5 + .46 * s, 8), .03, .97] if not drawn else np.r_[np.tile(.5 + .46 * s, 8), np.full(1 + DOT, .03), np.full(1 + DOT, .97)]; uv = np.stack([u, np.full(len(u), .5)], 1)
    if drawn:      # 裏へ折り返す面は、口の中と同じ色にする（線の色のままだと、斜めで奥の縁が太い黒い帯に見える）。内側の縁の点を写し、線の面と色を分ける
        m = len(base); inner = np.r_[2 * n:3 * n, 5 * n:6 * n]; base = np.vstack([base, base[inner]]); keys = {k: np.vstack([v, v[inner]]) for k, v in keys.items()}; back = ((F >= 3 * n) & (F < 5 * n)).any(1); G_ = F[back]; G_ = np.where((G_ >= 2 * n) & (G_ < 3 * n), G_ - 2 * n + m, G_); F[back] = np.where((G_ >= 5 * n) & (G_ < 6 * n), G_ - 5 * n + m + n, G_)
        uv[:, 1] = .25; uv = np.vstack([uv, uv[inner]]); uv[3 * n:5 * n, 1] = uv[m:, 1] = .75
    b.drop(["Mouth.Line"]); b.material("Mouth.Line.Drawn", "line", "mouth"); b.add("Mouth.Line", base, F, "Mouth.Line.Drawn", uv, keys); b.info["images"]["mouth"] = "mouth.png"
    x = np.abs((np.arange(256) + .5) / 256 - .5) / .46; t = ss(q["ends"][0], q["ends"][1], x)[None, :, None]; line = np.broadcast_to(np.clip(_hex(q["middle"]) * (1 - t) + _hex(q["end"]) * t, 0, 255).round().astype(np.uint8), (8, 256, 3)).copy()
    if not drawn: return line
    c = next(np.array(m["color"][:3], float) for k, m in b.info["materials"].items() if b.roles.get(k) == "oral"); c = np.where(c <= .0031308, 12.92 * c, 1.055 * np.maximum(c, 1e-9) ** (1 / 2.4) - .055)
    return np.vstack([np.repeat(line, 8, 0), np.broadcast_to((c * 255).round().astype(np.uint8), (64, 256, 3))])      # 上の半分が線、下の半分が口の中の色


def rows(b, n=65):
    """開いた口の線（style: drawn）の点の持ち場。(下唇の側か (点,), 右の口角の丸の範囲, 左の口角の丸の範囲)。閉じた口では上下の線が同じ場所にあるので、位置では見分けられない"""
    m = len(b.V("Mouth.Line")); d = 1 + DOT
    if m != 10 * n + 2 * d: return None
    own = np.r_[np.arange(8 * n) // n >= 4, np.zeros(2 * d, bool), np.zeros(n, bool), np.ones(n, bool)]; return own, slice(8 * n, 8 * n + d), slice(8 * n + d, 8 * n + 2 * d)


AHEAD = {30: .9, 45: 1.5, 60: 1.3, 90: .6}      # 横の向き → 線の帯を、見ている側へ出す量 mm
AHEAD_LOW = .6      # 下から見た斜め（AFXF_LowTurn25_<L|R>）で出す量 mm


def ahead(b, q=None):
    """斜め・真横・下から見た、開いた口の線（項目 AFXF_Design30・45・60・90_<L|R> と AFXF_LowTurn25_<L|R>）。口を開く動きと向きの補正は別々に作って足すので、重ねると唇の肌が線の帯を突き抜け、白い点・細いすき間・ギザギザに見える。
    帯を、その向きのカメラの方へだけ出す。その向きから見た線の位置は変わらない。look.json の mouth の "ahead": {向き: mm} で変えられる"""
    n = "Mouth.Line"; V = b.V(n); half = np.abs(V[:, 1] - b.mid).max(); add = lambda name, w, d: b.put(n, None, {name: (b.key(n, name) if name in b.keys(n) else 0) + (w / 1e3)[:, None] * d})
    for tag, g in (("L", 1), ("R", -1)):
        far = .25 + .75 * ss(-.2, .5, -g * (V[:, 1] - b.mid) / half)
        for deg, mm in ((AHEAD if q is None else {int(k): v for k, v in q.items()}).items()): a = np.radians(deg * g); add(f"AFXF_Design{deg}_{tag}", mm * (far if deg < 90 else np.ones(len(V))), np.array([np.cos(a), np.sin(a), 0]))
        a, p = np.radians(50 * g), np.radians(-25); add(f"AFXF_LowTurn25_{tag}", np.full(len(V), AHEAD_LOW), np.array([np.cos(a) * np.cos(p), np.sin(a) * np.cos(p), np.sin(p)]))


def shine(b, q):
    """下唇の白いつや。肌の図は肌より明るくできないので、肌のすぐ上の小さな面で置く"""
    q = setting(q)["lip"].get("light")
    if q:
        from . import eye_art
        up, _ = rims(b); V = b.V(b.face)[up]; z = V[np.argmin(np.abs(V[:, 1] - b.mid)), 2]; eye_art.light(b, dict(q, up=-q["down"]), "Lip.Light", float(z))
