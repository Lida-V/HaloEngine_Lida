# Copyright (c) 2026 Lida
"""彫り飾り：鎧・武器・家具・建物・服の面に載せる、葉・渦・花・唐草・縄・玉・石の浮き彫り。人物は要らない。
モデルの JSON（assets/models/*.json や作品の models/*.json）の部品に、steps の代わりに carve を書く。寸法は mm、角度は度。

{"name": "鍔の葉", "materials": [地の材質, 石の材質（省ける）], "carve": {
  "fine": 0.4                     細かさ（1 が標準。小さいほど面が減る。遠くの物・ゲーム用は 0.2〜0.5）。飾りごとにも書ける
  "on": ["鍔"]                    この面に沿わせる（先に書いた部品の名前。省くと何にも沿わせない）
  "color": {"top": 高い所, "side": くぼみ, "line": 縁の線, "stone": [暗い順に色を5つ]},
  "items": [{"name": "大きい葉", "motif": "leaf", …形…, …置き方…}, …]}}

置き方（どれか1つ）
  "at": [x, y, z], "out": [x, y, z], "up": [x, y, z]      その場所で out を向いた平らな図。縦が up
  "axis": [[x,y,z], [x,y,z]], "at": [角度, 高さ]            軸のまわり（柱・握り・肩当て）。高さは軸の始まりから。"face": "end" で、軸の先を向いた面
  "path": [[x,y,z], …], "out": …（省くと面の向き）         線に沿って並べる。"close": true で輪。"rim": 部品名, "near": [x,y,z] と書くと、その部品の開いた縁が線になる
  "turn" 図の中で回す角度   "lift" 面から浮かす   "scale" 倍率   "flip" 左右を返す   "free": true 面に沿わせず、最初の1点だけで置く
  "on" この飾りだけ別の部品へ（[] なら、どこにも沿わせず書いた場所に置く）   "sink" 面の下へ埋める深さ（mm）
並べ方   "repeat": {"n": 8, "turn": 45}（axis のまわり。axis でない物は、できた飾りを about [x, y] を通る縦の軸で回して写す。柱の4面など）か {"n": 5, "step": [横, 縦]}   "alternate": true で1つおきに返す   path では "n"（個数）か "every"（間隔）
左右     "mirror": "y"（x・y・z。"xy" と続けると前後と左右の4つ）で反対側にも作る。軸のまわりの物は "mirror": "turn"（角度の ± で写す）

形（motif）
  leaf      彫りの葉（アカンサス）。size [幅, 長さ]・lobes 片側の切れ込みの数・curl 先の巻き返り（度）・bend 横への曲がり（度）・depth 起伏・sharp 0 丸い〜1 とがる
  palmette  扇の葉。size・lobes 枚数・spread 広がり（度）
  scroll    渦。size 渦の直径・turns 巻き数・tail [[横, 縦], …]（渦の外へ続く茎。渦の外側の端から）・width 茎の太さ・eye 中心の玉
  vine      唐草。length・height・waves 波の数・width・leaf 葉の大きさ（0〜1）・flower 真ん中の花（true/false）
  rosette   花。size・petals・rows 重ね・cup 花びらの起き・eye 芯の大きさ
  line      線。line [[横, 縦, 太さ], …]・section groove 溝／round 丸／ridge 稜／flat 平・close
  band      path に沿う帯。width・section   rope 縄。width・strands・pitch 1ひねりの長さ   beads 玉。size・long
  eggs      卵形と矢（エッグ・アンド・ダート）。path に沿って並ぶ。size [幅, 高さ]
  gem       石。size [幅, 高さ]・shape oval・round・kite・drop・rect・frame 枠の幅
  spike     鋲。size・long 高さ"""
import copy
import numpy as np
from ..core.geom import Part, Tree, lin, normals, unit, weld
from . import stone

SECTION = {      # 断面：横の位置 -1〜1・高さ・色（0 高い所／1 くぼみ／2 縁の線）
    "groove": ([-1, -.93, -.80, -.56, -.26, .26, .56, .80, .93, 1], [.10, .5, .88, 1, .62, .62, 1, .88, .5, .10], [1.7, 1.2, .5, 0, 1, 1, 0, .5, 1.2, 1.7]),
    "round": ([-1, -.90, -.62, -.3, 0, .3, .62, .90, 1], [.05, .44, .78, .95, 1, .95, .78, .44, .05], [1.7, 1.1, .5, .1, 0, .1, .5, 1.1, 1.7]),
    "ridge": ([-1, -.90, -.72, -.36, 0, .36, .72, .90, 1], [.05, .22, .38, .66, 1, .66, .38, .22, .05], [1.7, 1.1, .8, .4, 0, .4, .8, 1.1, 1.7]),
    "flat": ([-1, -.94, -.82, 0, .82, .94, 1], [.05, .6, 1, 1, 1, .6, .05], [1.7, 1.1, .1, 0, .1, 1.1, 1.7]),
    "finger": ([-1, -.92, -.74, -.42, -.12, 0, .12, .42, .74, .92, 1], [.10, .62, .98, .80, .42, .30, .42, .80, .98, .62, .10], [1.6, .9, .0, .35, 1.0, 1.25, 1.0, .35, .0, .9, 1.6])}      # 葉の1枚：縁が立ち、中が谷
PLACE = {"fine", "at", "out", "up", "axis", "face", "path", "close", "rim", "near", "turn", "lift", "scale", "flip", "free", "repeat", "alternate", "mirror", "n", "every", "sink", "on"}
SPARSE = {      # 細い線・粗くするときの断面：少ない点で、山と谷だけ残す（中くらい, 粗い）
    "groove": (([-1, -.60, 0, .60, 1], [.10, 1, .62, 1, .10], [1.5, .1, 1, .1, 1.5]), ([-1, 0, 1], [.10, .92, .10], [1.3, .3, 1.3])), "round": (([-1, -.62, 0, .62, 1], [.05, .80, 1, .80, .05], [1.5, .4, 0, .4, 1.5]), ([-1, 0, 1], [.05, 1, .05], [1.3, .1, 1.3])),
    "ridge": (([-1, -.72, 0, .72, 1], [.05, .38, 1, .38, .05], [1.5, .7, 0, .7, 1.5]), ([-1, 0, 1], [.05, 1, .05], [1.3, .1, 1.3])), "flat": (([-1, -.84, .84, 1], [.05, 1, 1, .05], [1.5, .1, .1, 1.5]), ([-1, -.8, .8, 1], [.05, 1, 1, .05], [1.3, .1, .1, 1.3])),
    "finger": (([-1, -.72, 0, .72, 1], [.10, 1, .30, 1, .10], [1.4, .1, 1.2, .1, 1.4]), ([-1, 0, 1], [.10, .72, .10], [1.2, .5, 1.2]))}
EDGE = .35      # mm。点の間隔は、これより詰めない（寄っても見えないため）
_now = [1., 1.]      # いま作っている飾りの 細かさ・倍率
KEYS = {"leaf": {"size", "lobes", "curl", "bend", "depth", "sharp"}, "palmette": {"size", "lobes", "spread", "depth", "curl"}, "scroll": {"size", "turns", "tail", "width", "eye", "section", "depth"},
        "vine": {"length", "height", "waves", "width", "leaf", "flower", "depth", "section"}, "rosette": {"size", "petals", "rows", "cup", "eye", "depth"}, "line": {"line", "section", "depth"},
        "band": {"width", "section", "depth"}, "rope": {"width", "strands", "pitch"}, "beads": {"size", "long"}, "eggs": {"size", "depth"}, "gem": {"size", "shape", "frame", "depth"}, "spike": {"size", "long"}}
ALONG = ("band", "rope", "beads", "eggs")      # 線に沿ってだけ作る物
SAMPLE = {"leaf": dict(size=[40, 60]), "palmette": dict(size=[50, 45]), "scroll": dict(size=40, tail=[[-20, -40], [-30, -80]]), "vine": dict(length=300, height=60), "rosette": dict(size=40), "line": dict(line=[[-30, 0, 5], [0, 12, 7], [30, 0, 5]]),
          "band": dict(width=6), "rope": dict(width=6), "beads": dict(size=6), "eggs": dict(size=[24, 26]), "gem": dict(size=[24, 34]), "spike": dict(size=14)}


# ---- 形。どれも図の上（横 u・縦 v・高さ w、mm）に作る → [(点, 三角, 色 0〜2, 石か)]
def _smooth(P, n):
    """点の並びを、なめらかな n 点の線に（間隔をそろえる）"""
    P = np.asarray(P, float)
    if len(P) < 3: t = np.linspace(0, 1, n)[:, None]; return P[0] * (1 - t) + P[-1] * t
    from scipy.interpolate import CubicSpline
    g = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1))]; Q = CubicSpline(g, P)(np.linspace(0, g[-1], n * 8)); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q[:, :2], axis=0), axis=1))]; t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, Q[:, i]) for i in range(P.shape[1])], 1)


def _k(n, length=None, least=3, curve=False):
    """点の数：標準の n 点を、細かさと、実際の長さ mm に合わせて減らす。curve は外形に出る丸み（渦・輪）で、減らし方をゆるめる"""
    f = _now[0] ** .55 if curve and _now[0] < 1 else _now[0]; m = n * f; m = m if length is None else min(m, float(length) * _now[1] / EDGE * f + 1); return max(least, int(round(m)))


def _big(mm, least):
    """この大きさ mm の細部を、いまの細かさで作る意味があるか"""
    return mm * _now[1] * min(_now[0], 1) >= least


def _section(kind, wide):
    """断面：幅 mm と細かさで、点の数を選ぶ"""
    w = wide * _now[1]; f = _now[0]; return SPARSE[kind][1] if w < .30 / f or f < .16 else SPARSE[kind][0] if w < 1.1 / f or f < .55 else SECTION[kind]


def sweep(C, W, H, section="round", sink=1., up=None, close=False, unit_=1.):
    """線 C (m,3) に沿って断面を通した、閉じた形。W 半分の幅・H 高さ（点ごと）。up は点ごとの高さの向き"""
    C = np.asarray(C, float); m = len(C); W, H = (np.broadcast_to(np.asarray(x, float), m) for x in (W, H)); x, h, k = (np.array(a, float) for a in _section(section, W.max() * unit_))
    t = np.roll(C, -1, 0) - np.roll(C, 1, 0) if close else np.gradient(C, axis=0); t = unit(t); U = np.tile([0, 0, 1.], (m, 1)) if up is None else np.asarray(up, float); U = unit(U - (U * t).sum(1, keepdims=True) * t); S = np.cross(t, U)
    R = C[:, None] + S[:, None] * (x[None, :, None] * W[:, None, None]) + U[:, None] * (h[None, :, None] * H[:, None, None]); low = np.minimum(sink, np.maximum(W, .05) * 1.2) if up is not None else np.full(m, float(sink))
    B = C[:, None] + S[:, None] * (np.array([.9, -.9])[None, :, None] * W[:, None, None]) - U[:, None] * low[:, None, None]; R = np.concatenate([R, B], 1); n = R.shape[1]; c = np.tile(np.r_[k, .7, .7], m); i, j = (a.ravel() for a in np.meshgrid(np.arange(m if close else m - 1), np.arange(n), indexing="ij")); i2, j2 = (i + 1) % m, (j + 1) % n
    T = np.r_[np.c_[i * n + j, i2 * n + j, i2 * n + j2], np.c_[i * n + j, i2 * n + j2, i * n + j2]]
    if not close: T = np.r_[T, [[0, a, a + 1] for a in range(1, n - 1)], [[(m - 1) * n, (m - 1) * n + a + 1, (m - 1) * n + a] for a in range(1, n - 1)]]
    return _out(R.reshape(-1, 3), T, c)


def _out(V, T, c, gem=False):
    """外向きにそろえる"""
    T = np.asarray(T); vol = (np.cross(V[T[:, 0]], V[T[:, 1]]) * V[T[:, 2]]).sum() - (V.mean(0) * np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])).sum()
    return V, T if vol > 0 else T[:, ::-1], np.broadcast_to(np.asarray(c, float), len(V)) if np.ndim(c) < 2 else np.asarray(c, float), gem


def dome(at, r, h, n=16, rings=5, tone=0., sink=1.):
    """半球（石の芯・鋲・渦の目）"""
    n, rings = _k(n, 2 * np.pi * r, 5, True), _k(rings, np.hypot(r, h) * 1.2, 2, True); a = np.linspace(0, 2 * np.pi, n, endpoint=False); V, k = [], []
    for i in range(rings): b = np.pi / 2 * i / rings; V.append(np.c_[np.cos(a) * r * np.cos(b), np.sin(a) * r * np.cos(b), np.full(n, h * np.sin(b))]); k += [2 - min(i, 2) if i < 2 else tone] * n
    V.append(np.c_[np.cos(a) * r * .95, np.sin(a) * r * .95, np.full(n, -sink)]); k += [2] * n; V = np.r_[np.concatenate(V), [[0, 0, h], [0, 0, -sink]]]; k += [tone, 2]; T = []; e = rings * n
    for j in range(n):
        q = (j + 1) % n
        for i in range(rings - 1): T += [[i * n + j, i * n + q, (i + 1) * n + q], [i * n + j, (i + 1) * n + q, (i + 1) * n + j]]
        T += [[(rings - 1) * n + j, (rings - 1) * n + q, len(V) - 2], [e + j, q, j], [e + j, e + q, q], [e + q, e + j, len(V) - 1]]
    return _out(V + np.r_[np.asarray(at, float), 0][:3] if len(at) == 2 else V + np.asarray(at, float), T, np.array(k, float))


def _tip(s, sharp, base=.55):
    """葉1枚の幅（根元 0 → 先 1）"""
    s = np.asarray(s, float); body = base + (1 - base) * np.sin(np.clip(s / .52, 0, 1) * np.pi / 2); end = np.clip((1 - s) / (.36 + .22 * sharp), 0, 1); return np.maximum(body * end ** (.5 + .35 * sharp), .035)


def leaf(q):
    """彫りの葉：真ん中の1枚と、左右に開く指のような小葉を、下から順に重ねる"""
    w, L = (float(x) for x in q.get("size", (40, 60))); n = int(q.get("lobes", 4)); sharp = float(q.get("sharp", .35)); dp = float(q.get("depth", min(w, L) * .11)); bend, curl = (np.radians(float(q.get(k, 0))) for k in ("bend", "curl")); out = []; sink = float(q.get("sink", 1.2))
    t = np.linspace(0, 1, 60); th = bend * t; axis = np.stack([np.r_[0, np.cumsum((np.sin(th[1:]) + np.sin(th[:-1])) / 2)], np.r_[0, np.cumsum((np.cos(th[1:]) + np.cos(th[:-1])) / 2)]], 1) / 59 * L
    def spine(s): return np.stack([np.interp(s, t, axis[:, i]) for i in (0, 1)], -1)
    def lift(P):      # 先の巻き返り：縦の後ろ半分を、手前へ丸める
        if not curl: return P, np.tile([0, 0, 1.], (len(P), 1))
        k = .56 * L - .42 * np.abs(P[:, 0]); r = .44 * L / curl; a = np.clip((P[:, 1] - k) / r, 0, None); s = np.sin(a); c = np.cos(a); z = P[:, 2]; f = P[:, 1] > k; V = P.copy(); V[f, 1] = k[f] + (r - z[f]) * s[f]; V[f, 2] = r - (r - z[f]) * c[f]; return V, np.stack([0 * a, np.where(f, -s, 0), np.where(f, c, 1)], 1)
    def finger(C, wd, h):
        V, T, k, g = sweep(C, wd, h, "finger", sink if not curl else sink * .8); V, _ = lift(V); out.append((V, T, k, g))
    for i in range(n):      # 小葉。下ほど外へ大きく開く
        s = .06 + .62 * (i / max(n, 1)) ** .92; a = np.radians(66 - 34 * i / max(n - 1, 1)); full = np.sin(np.pi * (.30 + .52 * (i + .5) / n)) ** .8; ln = w * .5 / np.sin(a) * full * 1.02; wd = L * .62 / n * .60 + .012 * w
        for sg in (-1, 1):
            u = np.linspace(0, 1, _k(15, ln, 4)); g = a * (1.12 - .62 * u ** 1.4); d = np.stack([np.sin(g) * sg, np.cos(g)], 1); P = np.r_[[[0, 0]], np.cumsum((d[1:] + d[:-1]) / 2, 0) / (len(u) - 1)] * ln; b = np.interp(s, t, th); R = np.array([[np.cos(b), np.sin(b)], [-np.sin(b), np.cos(b)]]); P = spine(np.array(s)) + P @ R.T; z = dp * (.16 + .10 * i / n + .30 * np.sin(np.pi * np.clip(u * .9, 0, 1))); finger(np.c_[P, z], wd * _tip(u, sharp), dp * (.55 + .12 * np.sin(np.pi * u)))
    u = np.linspace(0, 1, _k(27, L, 6)); top = .26 + .10 / n; C = np.c_[spine(u), dp * (.55 + .45 * np.sin(np.pi * np.clip(u, 0, 1) ** .8))]; finger(C, w * np.interp(u, [0, .5, .72, .86, 1], [.115, .085, .13, .11, 0.004]) * (1 + top * .2), dp * .72 * np.interp(u, [0, .9, 1], [1, .9, .4])); return out


def palmette(q):
    w, L = (float(x) for x in q.get("size", (50, 45))); n = int(q.get("lobes", 7)); sp = np.radians(float(q.get("spread", 150))); dp = float(q.get("depth", min(w, L) * .11)); out = []; e = np.linspace(-1, 1, n); sink = float(q.get("sink", 1.2))
    for i in sorted(range(n), key=lambda i: -abs(e[i])):
        a = e[i] * sp / 2; u = np.linspace(0, 1, _k(17, L, 5)); r = 1 / np.sqrt((np.sin(a) / (w / 2 / max(np.sin(min(sp / 2, np.pi / 2)), .2))) ** 2 + (np.cos(a) / L) ** 2); g = a * (1 + .30 * u ** 2); C = np.stack([np.sin(g) * u * r, np.cos(g) * u * r], 1); wd = (r * sp / max(n - 1, 1)) * .40 * np.interp(u, [0, .35, .72, .9, 1], [.20, .42, 1, .82, .06]); out.append(sweep(np.c_[C, dp * (.2 + .5 * (1 - abs(e[i])) + .25 * u)], wd, dp * .7, "finger", sink))
    return out + [dome([0, 0], w * .085, dp * 1.5, sink=sink)]


def _spiral(R, turns, m, a0=0., inner=.16):
    """外側の端（角度 a0）から内へ巻く線。半径は同じ割合で縮む"""
    s = np.linspace(0, 1, m); r = R * inner ** s; a = a0 + 2 * np.pi * turns * s; return np.stack([r * np.cos(a), r * np.sin(a)], 1), r


def scroll(q):
    D = float(q.get("size", 40)); tn = float(q.get("turns", 1.6)); wd = float(q.get("width", D * .12)); dp = float(q.get("depth", wd * .75)); tail = q.get("tail", ()); m = _k(42 * tn, np.pi * D * tn * .6, 10, True); P, r = _spiral(D / 2 - wd / 2, tn, m); P[:, 0] *= -1; e = np.array([-1, 1]); C = P * e      # 始まりは右の端。下から上がって来る茎へつながる
    w = wd / 2 * np.interp(np.linspace(0, 1, m), [0, .55, 1], [1, .82, .5]); sink = float(q.get("sink", 1.2))
    if len(tail): A = np.asarray(tail, float)[::-1, :2] + C[0]; far = _spiral(D / 2 - wd / 2, tn, 70)[0][[1, 5, 9]]; K = _smooth(np.r_[A, C[:1] - (far[:1] - C[0]) * .01, far], 60); d = np.linalg.norm(K - C[0], axis=1); K = K[:max(int(d.argmin()), 2)]; K = K[np.unique(np.linspace(0, len(K) - 1, _k(34, np.linalg.norm(np.diff(K, axis=0), axis=1).sum(), 5, True)).round().astype(int))]; w = np.r_[np.interp(np.linspace(0, 1, len(K)), [0, .5, 1], [.35, .85, 1]) * wd / 2, w]; C = np.r_[K, C]
    ey = float(q.get("eye", .15)); z = np.interp(np.arange(len(C)), [0, len(C) - m * .57, len(C) - 1], [0, 0, dp * .3]); return [sweep(np.c_[C, z], w, dp * np.clip(w / (wd / 2), .5, 1), q.get("section", "groove"), sink)] + ([dome([0, 0], D * ey / 1.0 * .62, dp * 1.35, sink=sink)] if ey else [])


def rosette(q):
    R = float(q.get("size", 40)) / 2; n = int(q.get("petals", 6)); rows = int(q.get("rows", 2)); cup = float(q.get("cup", .25)); dp = float(q.get("depth", R * .22)); ey = float(q.get("eye", .2)); out = []; sink = float(q.get("sink", 1.2))
    for k in range(rows):
        r = R * (1 - .36 * k / max(rows - 1, 1)) if rows > 1 else R
        for i in range(n): a = 2 * np.pi * (i + .5 * k) / n; u = np.interp(np.linspace(0, 15, _k(16, r, 6)), np.arange(16), np.r_[np.linspace(0, .72, 8), np.linspace(.79, 1, 8)]); C = np.c_[np.sin(a) * r * u, np.cos(a) * r * u, dp * (.25 + .75 * k) + r * cup * (u ** 1.6 * .5 + .25 * np.sin(np.pi * u))]; out.append(sweep(C, r * np.sin(np.pi / n) * .98 * np.interp(u, [0, .3, .60, .80, .91, .97, 1], [.18, .58, .96, .92, .70, .40, .04]), dp * .55, "finger", sink if k == 0 else dp * .8))
    return out + [dome([0, 0], R * ey, dp * (1.2 + rows * .8), sink=sink)] + [dome([np.sin(a) * R * ey * 1.25, np.cos(a) * R * ey * 1.25], R * ey * .30, dp * (.9 + rows * .75), 8, 3, sink=sink) for a in (np.linspace(0, 2 * np.pi, 8, endpoint=False) if _big(R * ey, .9) else ())]


def _put(L, turn=0., at=(0, 0), scale=1., flip=False, up=0.):
    a = np.radians(turn); R = np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1.]]); f = np.array([-1. if flip else 1., 1, 1]); return [((V * f * scale) @ R.T + [at[0], at[1], up], T[:, ::-1] if flip else T, k, g) for V, T, k, g in L]      # turn は時計回り


def vine(q):
    """唐草：波打つ茎の、山と谷の内側ごとに、枝が分かれて渦に巻く。渦は茎と縁に触れない大きさを計算して決める"""
    L, H, m = float(q.get("length", 300)), float(q.get("height", 60)), int(q.get("waves", 2)); wd = float(q.get("width", H * .085)); dp = float(q.get("depth", wd * .85)); lf = float(q.get("leaf", .55)); fl = q.get("flower", True); sec = q.get("section", "groove"); sink = float(q.get("sink", 1.2)); out = []; k = 2 * m; p = L / k; A = H / 2 - wd * .6
    u = np.linspace(0, L, _k(40 * m, L * 1.5, 8 * m, True) + 1); wave = lambda s: np.stack([s - L / 2, A * np.sin(np.pi * s / p)], -1); stem = wave(u); far = wave(np.linspace(-p, L + p, 90 * m)); slope = lambda s: unit(np.array([1, A * np.pi / p * np.cos(np.pi * s / p)]))
    room = lambda c: min(np.linalg.norm(far - c, axis=1).min() - wd * 1.15, H / 2 - abs(c[1])); ys = np.linspace(0, H / 2, 40); y0 = max(ys, key=lambda y: room(np.array([p / 2 - L / 2, -y]))); R = room(np.array([p / 2 - L / 2, -y0])) * .97; n = _k(64, 2 * np.pi * 1.62 * R * .7, 14, True); s = np.linspace(0, 1, n); size = lambda x: [H * .30 * lf * x, H * .46 * lf * x]; lobe = 3 if _big(H * lf, 13) else 2 if _big(H * lf, 4) else 1      # 小さい葉は切れ込みを減らす
    for i in range(k):
        up = 1 if i % 2 == 0 else -1; c = np.array([(i + .5) * p - L / 2, -up * y0]); s0 = (i - .10) * p if i else .06 * p; S = wave(s0); a0 = np.arctan2(S[1] - c[1], S[0] - c[0]); r0 = np.linalg.norm(S - c); e = np.clip(s / .20, 0, 1); e = e * e * (3 - 2 * e); r = r0 * (1 - e) + R * e; r = r - (R - R * .30) * np.clip((s - .24) / .76, 0, 1); C = c + np.stack([np.cos(a0 - up * 2 * np.pi * 1.62 * s), np.sin(a0 - up * 2 * np.pi * 1.62 * s)], 1) * r[:, None]
        out.append(sweep(np.c_[C, np.full(n, dp * .04)], wd / 2 * np.interp(s, [0, .5, 1], [.92, .78, .5]), dp * np.interp(s, [0, 1], [.92, .75]), sec, sink)); out += _put(rosette(dict(size=R * .92, petals=5, rows=1, cup=.15, depth=dp * .5, sink=sink)), at=c, up=dp * .1) if fl else [dome([*c, 0], R * .26, dp * 1.3, sink=sink)]
        if lf:
            for f, x, b, tilt in ((.30, .95, 34, 28), (.80, .85, 34, 34)):      # 山の外側の隅へ開く葉
                g = (i + f) * p; d = slope(g); nn = np.array([-d[1], d[0]]) * up; w = np.radians(tilt); v = d * np.cos(w) + nn * np.sin(w); v = -d * np.cos(w) + nn * np.sin(w) if f < .5 else v; out += _put(leaf(dict(size=size(x), lobes=lobe, bend=(-b if f < .5 else b) * up, depth=dp * .8, sink=sink)), np.degrees(np.arctan2(v[0], v[1])), wave(g) + nn * wd * .2)
            j = max(1, round(.137 * n)); v = unit(C[j + 1] - C[j - 1]); w = np.radians(24); v = np.array([v[0] * np.cos(w) + up * v[1] * np.sin(w), v[1] * np.cos(w) - up * v[0] * np.sin(w)]); out += _put(leaf(dict(size=size(.95), lobes=lobe, bend=40 * up, depth=dp * .8, sink=sink)), np.degrees(np.arctan2(v[0], v[1])), C[j])      # 枝から渦の内側へ
    out.append(sweep(np.c_[stem, 0 * u], wd / 2, dp, sec, sink)); return out


def line(q): P = np.asarray(q["line"], float); n = _k(max(12, int(np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1).sum() / max(P[:, 2].mean() * .5, .3))), least=6); c = bool(q.get("close")); K = _smooth(np.r_[P, P[:1]] if c else P, min(n, 400)); K = K[:-1] if c else K; h = float(q.get("depth", 0)); return [sweep(np.c_[K[:, :2], 0 * K[:, 0]], K[:, 2] / 2, h or K[:, 2] * .4, q.get("section", "round"), float(q.get("sink", 1.2)), close=c)]


def _shape(kind, w, h):
    a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    if kind in ("oval", "round"): return np.c_[np.cos(a) * w / 2, np.sin(a) * h / 2]
    if kind == "drop": return np.c_[np.cos(a) * w / 2 * np.clip(1 - np.sin(a), 0, 2) ** .5 / 1.05, np.sin(a) * h / 2]
    return np.array({"kite": [[w / 2, h * .08], [0, h / 2], [-w / 2, h * .08], [0, -h / 2]], "rect": [[w / 2, -h * .32], [w / 2, h * .32], [w * .32, h / 2], [-w * .32, h / 2], [-w / 2, h * .32], [-w / 2, -h * .32], [-w * .32, -h / 2], [w * .32, -h / 2]]}[kind], float)


def gem(q):
    w, h = (float(x) for x in np.broadcast_to(q.get("size", (24, 34)), 2)); kind = q.get("shape", "oval"); fr = float(q.get("frame", min(w, h) * .09)); O = _shape(kind, w, h); sink = float(q.get("sink", 1.2)); dp = float(q.get("depth", min(w, h) * .3)); out = []
    F = stone.cut(O, _k(12, least=6) if len(O) > 10 else len(O), table=.55, crown=1.)[0:2]; V = F[0].copy(); z = V[:, 2]; V[:, 2] = np.where(z < 0, -sink, z / z.max() * dp + fr * .35); P, T, N, _ = stone.facets(V, F[1], seed=3); out.append((P, T, N, True))
    if fr:
        Q = np.r_[O, O[:1]]; g = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]; t = np.linspace(0, g[-1], _k(72, g[-1], 12, True), endpoint=False); t = np.unique(np.r_[t, g[:-1]]) if len(O) < 10 else t; K = np.stack([np.interp(t, g, Q[:, i]) for i in (0, 1)], 1); out.append(sweep(np.c_[K * (1 + fr * .5 / np.array([w / 2, h / 2])), 0 * t], fr, fr * 1.25, "round", sink, close=True))
    return out


def spike(q): r = float(q.get("size", 14)) / 2; h = float(q.get("long", r * 1.6)); return [dome([0, 0], r, r * .35, 22, sink=float(q.get("sink", 1.2))), dome([0, 0], r * .66, h, 22, 6)]


SHAPE = dict(leaf=leaf, palmette=palmette, scroll=scroll, vine=vine, rosette=rosette, line=line, gem=gem, spike=spike)


# ---- 置く
class Base:
    """相手の面。光線を当てて、点と、なめらかな向きを返す"""
    def __init__(s, P):
        from ..fast import split
        n = 0; V, T, N = [], [], []
        for v, t in P:      # 40度より折れた角では、向きを混ぜない（柱の側面に、ふたの向きが入らないように）
            v = np.asarray(v, float); w = weld(v, 1e-6); Q = np.zeros((w.max() + 1, 3)); Q[w] = v; f = w[np.asarray(t)]; f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]; x, g, _, m = split(Q, f.tolist(), 40.); V.append(np.asarray(x)); T.append(np.asarray(g) + n); N.append(np.asarray(m)); n += len(x)
        s.V, s.T, s.N = np.concatenate(V), np.concatenate(T), np.concatenate(N); s.tree = Tree(s.V, s.T); s.size = float(np.ptp(s.V, axis=0).max())

    def smooth(s, X, f, D):
        q = s.V[s.T[f]]; a, b, c = q[:, 0], q[:, 1], q[:, 2]; n = np.cross(b - a, c - a); m = (n * n).sum(1) + 1e-30; w = np.stack([(np.cross(c - b, X - b) * n).sum(1), (np.cross(a - c, X - c) * n).sum(1), (np.cross(b - a, X - a) * n).sum(1)], 1) / m[:, None]; g = unit(n) * np.sign(-(n * D).sum(1, keepdims=True) + 1e-12); N = (np.clip(w, 0, 1)[:, :, None] * s.N[s.T[f]]).sum(1); N *= np.where((N * g).sum(1, keepdims=True) < 0, -1, 1); return unit(np.where(np.linalg.norm(N, axis=1, keepdims=True) > .2, N, g))

    def hit(s, O, D):
        """O から D へ → (点, 向き, 当たったか)"""
        d, f = s.tree.ray(O, D + 0.); ok = np.isfinite(d); X = O + np.where(ok, d, 0)[:, None] * D; N = np.where(ok[:, None], s.smooth(X, np.where(ok, f, 0), D), -D); return X, N, ok


def _frame(out, up):
    n = unit(np.asarray(out, float)); u = np.asarray(up, float); u = u - (u @ n) * n; u = unit(u if np.linalg.norm(u) > 1e-6 else np.cross(n, [0, 1., 0]) if abs(n[1]) < .9 else np.array([1., 0, 0])); return np.cross(u, n), u, n      # 右（表から見て）・上・手前


def _fill(X, N, ok, uv):
    """面から外れた点は、いちばん近い当たった点の平らな続きに置く"""
    if ok.all() or not ok.any(): return X, N
    from scipy.spatial import cKDTree
    i = np.flatnonzero(ok); k = i[cKDTree(uv[i]).query(uv[~ok])[1]]; return _ext(X, N, ok, k)


def _ext(X, N, ok, k): bad = np.flatnonzero(~ok); d = X[bad] - X[k]; n = N[k]; X, N = X.copy(), N.copy(); X[bad] = X[k] + d - (d * n).sum(1, keepdims=True) * n; N[bad] = n; return X, N


def _flat(q, base, at, out, up):
    """平らな図 → 写す関数 (u, v) mm → 点 m・向き"""
    P = np.asarray(at, float) / 1000; r, u, n = _frame(out, up); free = q.get("free") or base is None
    def f(U, V):
        X = P + r * (U / 1000)[:, None] + u * (V / 1000)[:, None]; F = np.broadcast_to(n, X.shape)
        if base is None: return X, F
        if free: Y, m, ok = base.hit((P + n * base.size)[None], -n[None]); Y, m = (Y[0], m[0]) if ok[0] else (P, n); a, b, c = _frame(m, u); return Y + a * (U / 1000)[:, None] + b * (V / 1000)[:, None], np.broadcast_to(c, X.shape)
        Y, m, ok = base.hit(X + n * base.size * .6, np.broadcast_to(-n, X.shape)); Y = np.where(ok[:, None], Y, X); return _fill(Y, m, ok, np.c_[U, V])
    return f


def _round(q, base, a, b, deg, high):
    """軸のまわりの図。横は、その高さの面に沿った長さ"""
    A, B = np.asarray(a, float) / 1000, np.asarray(b, float) / 1000; k = unit(B - A); x = np.array([1., 0, 0]) if abs(k[0]) < .9 else np.array([0, 1., 0]); x = unit(x - (x @ k) * k); y = np.cross(k, x); far = (base.size if base else 1.) * 2; dr = lambda t: x * np.cos(t)[:, None] + y * np.sin(t)[:, None]; t0 = np.radians(deg)
    if base is None: raise ValueError("axis で置くときは on（沿わせる部品）が要ります")
    if q.get("face") == "end":      # 軸の先を向いた面（柄頭の底・盾の真ん中）
        o = dr(np.array([t0]))[0]; return _flat(q, base, (B + o * high / 1000) * 1000, k, -o if high else x)
    P = A + k * high / 1000; X, n, ok = base.hit((P + dr(np.array([t0]))[0] * far)[None], -dr(np.array([t0])))
    if not ok[0]: raise ValueError(f"角度 {deg}・高さ {high} の所に、沿わせる面がありません")
    r0 = float(np.linalg.norm(X[0] - P))
    if q.get("free"): return _flat(q, base, X[0] * 1000, n[0], k)
    def f(U, V):
        t = t0 - U / 1000 / r0; D = dr(t); C = A + k * ((high + V) / 1000)[:, None]; X, N, ok = base.hit(C + D * far, -D); X = np.where(ok[:, None], X, C + D * r0); return _fill(X, N, ok, np.c_[U, V])      # 外から見て右が +u
    return f


def _stretch(W, X, T):
    """(伸びた辺の数, 辺の数)：図の中の長さより 2.5 倍以上、かつ 1mm 以上長くなった辺"""
    E = np.r_[T[:, :2], T[:, 1:]]; a, b = np.linalg.norm(W[E[:, 0]] - W[E[:, 1]], axis=1), np.linalg.norm(X[E[:, 0]] - X[E[:, 1]], axis=1) * 1000; return int(((b > a * 2.5) & (b - a > 1)).sum()), len(E)


def _solid(L, f, q, log=None):
    """図の形を、写す関数 f で面へ載せる。log に、面の角を越えて引き伸ばされた辺の割合を残す"""
    s = float(q.get("scale", 1)); a = np.radians(float(q.get("turn", 0))); up = float(q.get("lift", 0)); c, e = np.cos(a), np.sin(a); out = []; fl = -1. if q.get("flip") else 1.
    for V, T, k, g in L:
        W = V * [fl, 1, 1] * s; U = W[:, 0] * c + W[:, 1] * e; Y = -W[:, 0] * e + W[:, 1] * c; X, N = f(U, Y); X = X + N * ((W[:, 2] + up) / 1000)[:, None]; log is not None and log.append(_stretch(W, X, T)); out.append((X, T[:, ::-1] if fl < 0 else T, k, g))
    return out


def _road(q, base, rims):
    """path・rim → (点 m, 外向き, 閉じるか)。間隔 1mm ほど"""
    close = bool(q.get("close"))
    if "rim" in q:
        R = rims(q["rim"])
        if not R: raise ValueError(f"「{q['rim']}」には開いた縁がありません。path で線を書いてください")
        c = np.asarray(q.get("near", R[0][0] * 1000), float) / 1000; P = min(R, key=lambda r: np.linalg.norm(r - c, axis=1).min()); close = True
    else: P = np.asarray(q["path"], float) / 1000
    from scipy.interpolate import CubicSpline, PchipInterpolator
    Z = np.r_[P, P[:1]] if close else P; g = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Z, axis=0), axis=1))]; keep = np.r_[True, np.diff(g) > 1e-9]; Z, g = Z[keep], g[keep]; m = int(np.clip(g[-1] / .0012, 24, 2400)); t = np.linspace(0, g[-1], m, endpoint=not close); C = (CubicSpline(g, Z, bc_type="periodic") if close else PchipInterpolator(g, Z))(t) if len(Z) > 2 else Z[0] + (Z[1] - Z[0]) * (t / g[-1])[:, None]
    o = q.get("out"); d = unit((np.roll(C, -1, 0) - np.roll(C, 1, 0)) if close else np.gradient(C, axis=0))
    if o == "away" or (o is None and base is None): N = unit(C - C.mean(0))
    elif o is not None: N = np.tile(unit(np.asarray(o, float)), (len(C), 1))
    else:
        X, f = base.tree.near(C); N = base.smooth(X, f, -unit(base.N[base.T[f]].sum(1))); side = (N * (X - base.V.mean(0))).sum(1) > 0; k = side == (side.mean() >= .5) if .3 > min(side.mean(), 1 - side.mean()) > 0 else side if side.any() else ~side      # 薄い板の裏へ回った所を、表の側へそろえる
        if not k.all(): n = -N[~k]; Y, M, ok = base.hit(X[~k] + n * .02, -n); X[~k] = np.where(ok[:, None], Y, X[~k]); N[~k] = np.where(ok[:, None], M, n)
        C = X
    if o is not None and base is not None and not q.get("free"): h = N * base.size * .5; X, M, ok = base.hit(C + h, -N); near = ok & (np.linalg.norm(X - C, axis=1) < .02); C = np.where(near[:, None], X, C); N = np.where(near[:, None], M, N)
    N = unit(N - (N * d).sum(1, keepdims=True) * d); return C + N * float(q.get("lift", 0)) / 1000, N, close


def _bent(C, N, close, w):
    """曲がる所ほど点を多く、まっすぐな所は少なくして取り直す"""
    d = np.linalg.norm(np.diff(C, axis=0), axis=1); t = unit(np.diff(C, axis=0)); a = lambda x: np.r_[0, np.degrees(np.arccos(np.clip((x[1:] * x[:-1]).sum(1), -1, 1)))]; g = np.r_[0, np.cumsum((a(t) + a(N[1:])) / (7. / _now[0]) + d / (w * 10))]; n = max(6 if close else 2, int(np.ceil(g[-1])) + 1); i = np.interp(np.linspace(0, g[-1], n), g, np.arange(len(C))); i = i[:-1] if close and np.linalg.norm(C[0] - C[-1]) < d.mean() * .5 else i; at = lambda X: np.stack([np.interp(i, np.arange(len(C)), X[:, j]) for j in range(3)], 1); return at(C), unit(at(N))


def _along(q, C, N, close):
    """線に沿う物 → [(点 m, 三角, 色, 石か)]"""
    _now[1] = 1.; k = q["motif"]; m = lambda x: float(x) / 1000; g = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.r_[C, C[:1]] if close else C, axis=0), axis=1))]; L = g[-1]; Z, M = (np.r_[a, a[:1]] if close else a for a in (C, N)); at = lambda s: np.stack([np.interp(s, g, Z[:, i]) for i in range(3)], -1); no = lambda s: unit(np.stack([np.interp(s, g, M[:, i]) for i in range(3)], -1)); sc = float(q.get("scale", 1)); sink = m(q.get("sink", 1.2))
    if k == "band": w = m(q.get("width", 6)) * sc; C, N = _bent(C, N, close, w); return [sweep(C, w / 2, m(q["depth"]) if "depth" in q else w * .4, q.get("section", "round"), sink, N, close, 1000.)]
    if k == "rope":
        w = m(q.get("width", 6)) * sc; st = int(q.get("strands", 2)); p = m(q.get("pitch", w * 2600 / 1)) if "pitch" in q else w * 2.6; turns = max(1, round(L / p)); rd = _k(20, np.pi * w * 1000, 6); n = int(np.clip(min(L / (w * .16) * _now[0], L * 1000 / EDGE), max(8, turns * 5), 3000)); s = np.linspace(0, L, n, endpoint=not close); X, U = at(s), no(s); d = unit(np.roll(X, -1, 0) - np.roll(X, 1, 0)) if close else unit(np.gradient(X, axis=0)); U = unit(U - (U * d).sum(1, keepdims=True) * d); S = np.cross(d, U); a = np.linspace(0, 2 * np.pi, rd, endpoint=False); ph = 2 * np.pi * turns * s / L; r = w / 2 * (.66 + .34 * np.abs(np.cos(st / 2 * (a[None] - ph[:, None])))); V = X[:, None] + U[:, None] * w * .28 + S[:, None] * (r * np.cos(a))[..., None] + U[:, None] * (r * np.sin(a))[..., None]; tone = np.clip((1 - r / (w / 2)) / .34 * 1.9, 0, 2).ravel(); i, j = (b.ravel() for b in np.meshgrid(np.arange(n if close else n - 1), np.arange(rd), indexing="ij")); i2, j2 = (i + 1) % n, (j + 1) % rd; T = np.r_[np.c_[i * rd + j, i2 * rd + j, i2 * rd + j2], np.c_[i * rd + j, i2 * rd + j2, i * rd + j2]]
        if not close: T = np.r_[T, [[0, b, b + 1] for b in range(1, rd - 1)], [[(n - 1) * rd, (n - 1) * rd + b + 1, (n - 1) * rd + b] for b in range(1, rd - 1)]]
        return [_out(V.reshape(-1, 3), T, tone)]
    if k == "beads":
        z = m(q.get("size", 6)) * sc; ln = float(q.get("long", 1)); n = int(q["n"]) if "n" in q else max(1, round(L / (m(q["every"]) if "every" in q else z * ln * 1.06))); s = (np.arange(n) + .5) * L / n; X, U, Y = at(s), no(s), at(np.clip(s + 1e-4, 0, L)); out = []
        for x, u, y in zip(X, U, Y): V, T, _ = stone.bead(x + u * z * .22, y - x, z / 2, ln, _k(12, np.pi * z * 1000, 5), _k(8, np.pi * z * 500, 3)); h = ((V - x) @ u) / z; out.append((V, T, np.clip(1.9 - (h + .3) * 3.2, 0, 2), False))
        return out
    if k == "eggs":
        w, h = (m(v) * sc for v in np.broadcast_to(q.get("size", (24, 26)), 2)); n = int(q["n"]) if "n" in q else max(1, round(L / w)); W = L / n; dp = m(q["depth"]) if "depth" in q else w * .34; out = []; mm = 1000.
        for i in range(n):
            c = (i + .5) * W
            def f(U, V, c=c): s0 = c + U / mm; s = s0 % L if close else np.clip(s0, 0, L); X, M = at(s), no(s); e = np.full(len(s), 1e-3); d = unit(at((s + e) % L if close else np.clip(s + e, 0, L)) - at((s - e) % L if close else np.clip(s - e, 0, L))); return X + np.cross(M, d) * (V / mm)[:, None] + (0 if close else d * (s0 - s)[:, None]), M      # 線の端からはみ出す分は、まっすぐ延ばす
            R = W * mm * .285; E = dome([0, 0], R, R, 20, 6, sink=0.); V = E[0] / R; V = V * [R, h * mm * .44, dp * mm]; V[:, 0] *= 1 + .16 * V[:, 1] / (h * mm * .44); V[-(_k(20, 2 * np.pi * R, 5, True) + 2):, 2] = -1.2; V[-2, 2] = dp * mm; L_ = [(V, *E[1:])]
            b = np.radians(np.linspace(-52, 232, _k(40, h * 2500, 9))); K = np.stack([np.cos(b) * W * mm * .385, -np.sin(b) * h * mm * .50 + h * mm * .02], 1); L_.append(sweep(np.c_[K, 0 * b], W * mm * .066, dp * mm * .66, "round", 1.2)); y = np.interp(np.linspace(0, 1, _k(14, h * mm, 6)), np.linspace(0, 1, 6), h * mm * np.array([.46, -.06, -.23, -.25, -.37, -.50])); L_.append(sweep(np.c_[0 * y + W * mm / 2, y, 0 * y], W * mm * np.interp(.48 - y / (h * mm), [.02, .55, .72, .74, .98], [.030, .034, .038, .085, .014]), dp * mm * .5, "ridge", 1.2)); out += _solid(L_, f, {})
        return out
    raise ValueError(f"{k} は線に沿って作れません")


def _items(q):
    """くり返しと左右 → [(q, できた形に掛ける写し か None)]"""
    r = q.get("repeat"); L = []
    for i in range(int(r["n"]) if r else 1):
        z = dict(q); z.pop("repeat", None); at = list(q.get("at", (0, 0, 0))); M = None
        if r and "axis" in q: at[0] += float(r.get("turn", 0 if "step" in r else 360 / r["n"])) * i; at[1] += float((r.get("step") or (0, 0))[1]) * i
        elif r and "step" in r: a, b, _ = _frame(q.get("out", (1, 0, 0)), q.get("up", (0, 0, 1))); at = (np.asarray(at, float) + (a * r["step"][0] + b * r["step"][1]) * i).tolist()
        elif r: g = np.radians(float(r.get("turn", 360 / r["n"])) * i); c = np.r_[r.get("about", (0, 0)), 0] / 1000; M = (np.array([[np.cos(g), -np.sin(g), 0], [np.sin(g), np.cos(g), 0], [0, 0, 1.]]), c)
        if q.get("alternate") and i % 2: z["flip"] = not q.get("flip", False); z["turn"] = -float(q.get("turn", 0))
        z["at"] = at; L.append((z, M))
    mi = q.get("mirror")
    if mi == "turn": L += [({**z, "at": [-z["at"][0], *z["at"][1:]], "flip": not z.get("flip", False), "turn": -float(z.get("turn", 0))}, M) for z, M in L]
    else:
        for x in mi or "": f = np.ones(3); f["xyz".index(x)] = -1; L += [(z, (np.diag(f) @ (M[0] if M else np.eye(3)), M[1] if M else np.zeros(3))) for z, M in L]
    return L


def check(name, q):
    """書き間違いを、作る前に止める"""
    bad = set(q) - {"on", "color", "items", "fine"}
    if bad: raise ValueError(f"{name} の carve: 知らない項目 {'、'.join(sorted(bad))}（使えるのは on・color・items・fine）")
    if not q.get("items"): raise ValueError(f"{name} の carve: items に飾りを1つ以上書いてください")
    for i, z in enumerate(q["items"]):
        at = f"{name} の {z.get('name') or i + 1}"; k = z.get("motif")
        if k not in KEYS: raise ValueError(f"{at}: motif は {'・'.join(KEYS)} のどれか")
        bad = set(z) - KEYS[k] - PLACE - {"motif", "name"}
        if bad: raise ValueError(f"{at}: 知らない項目 {'、'.join(sorted(bad))}（{k} の形は {'・'.join(sorted(KEYS[k]))}、置き方は {'・'.join(sorted(PLACE))}）")
        way = [x for x in ("axis", "path", "rim") if x in z]
        if len(way) > 1: raise ValueError(f"{at}: axis・path・rim は、どれか1つだけにしてください")
        if k in ALONG and not {"path", "rim"} & set(z): raise ValueError(f"{at}: {k} は線に沿って作ります。path か rim を書いてください")
        if "axis" in z and len(z.get("at", ())) != 2: raise ValueError(f"{at}: axis のときの at は [角度, 高さ]")
        if not way and (len(z.get("at", ())) != 3 or "out" not in z): raise ValueError(f"{at}: 置く所を at [x, y, z] と out [x, y, z] で書いてください（軸のまわりは axis、線は path か rim）")
        f = z.get("fine", q.get("fine", 1))
        if type(f) not in (int, float) or not .05 <= f <= 2: raise ValueError(f"{at}: fine（細かさ）は 0.05〜2 の数")
        if z.get("section", "round") not in SECTION: raise ValueError(f"{at}: section は {'・'.join(SECTION)} のどれか")
        if z.get("mirror") not in (None, "turn") and not (z["mirror"] and set(z["mirror"]) <= set("xyz")): raise ValueError(f"{at}: mirror は x・y・z（xy と続けて書くと両方）か turn")


def pieces(name, q, parts):
    """→ [(飾りの番号, 点 m, 三角, 色か向き, 石か)]"""
    check(name, q); on = q.get("on"); on = [on] if isinstance(on, str) else on; lost = [x for x in on or () if x not in parts]
    if lost: raise ValueError(f"{name}: 沿わせる部品「{'、'.join(lost)}」がまだありません（使えるのは {'、'.join(parts) or 'なし'}）。先に書いてください")
    pool, out, seen, spots = {}, [], {}, {}
    def ground(o):
        o = tuple([o] if isinstance(o, str) else o or ()); lost = [x for x in o if x not in parts]
        if lost: raise ValueError(f"沿わせる部品「{'、'.join(lost)}」がまだありません（使えるのは {'、'.join(parts) or 'なし'}）")
        if o and o not in pool: pool[o] = Base([parts[x] for x in o])
        return pool.get(o)
    def rims(n):
        from ..poly import Poly
        if n not in parts: raise ValueError(f"{name}: rim の部品「{n}」がまだありません")
        V, T = parts[n]; w = weld(V, 1e-6); P = np.zeros((w.max() + 1, 3)); P[w] = V; p = Poly(P, w[np.asarray(T)]); return [p.V[l] for l in p.loops()]
    for i, z0 in enumerate(q["items"]):
        log = seen.setdefault(i, [])
        try:
            base = ground(z0["on"] if "on" in z0 else on)
            for z, M in _items(z0):
                _now[:] = float(z.get("fine", q.get("fine", 1))), float(z.get("scale", 1))
                k = z["motif"]; where = None
                if "path" in z or "rim" in z:
                    C, N, cl = _road(z, base, rims); where = (C[len(C) // 2], N[len(C) // 2]); d = np.linalg.norm(np.diff(C, axis=0), axis=1); log.append((int((d > np.median(d) * 4 + 5e-4).sum() + ((N[1:] * N[:-1]).sum(1) < 0).sum()) * 50, 100))
                    if k in ALONG: L = _along(z, C, N, cl)
                    else:      # 線の上に、同じ飾りを間をあけて置く
                        g = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.r_[C, C[:1]] if cl else C, axis=0), axis=1))]; n = int(z["n"]) if "n" in z else max(1, round(g[-1] * 1000 / float(z.get("every", 30)))); L = []; S = SHAPE[k](z)
                        for j in range(n): s = (j + (.0 if cl else .5)) * g[-1] / n; h = min(int(np.searchsorted(g, s)), len(C) - 1); d = C[(h + 1) % len(C)] - C[h - 1]; u = np.cross(N[h], d); y = {**z, "flip": bool(z.get("flip")) ^ bool(z.get("alternate") and j % 2)}; L += _solid(S, _flat({**y, "free": True} if z.get("free") else y, base, C[h] * 1000, N[h], u), y, log)
                elif "axis" in z: f = _round(z, base, *z["axis"], float(z["at"][0]), float(z["at"][1])); L = _solid(SHAPE[k](z), f, z, log)
                else: f = _flat(z, base, z["at"], z["out"], z.get("up", (0, 0, 1))); L = _solid(SHAPE[k](z), f, z, log)
                if where is None: o = np.zeros(1); X, N = f(o, o); where = (np.concatenate([a[0] for a in L]).mean(0) if L else X[0], N[0])
                if M: s = np.linalg.det(M[0]) > 0; where = ((where[0] - M[1]) @ M[0].T + M[1], where[1] @ M[0].T); L = [((V - M[1]) @ M[0].T + M[1], T if s else T[:, ::-1], c, g) for V, T, c, g in L]
                spots.setdefault(i, []).append(where); out += [(i, *a) for a in L]
        except ValueError as e: raise ValueError(f"{name} の {z0.get('name') or i + 1}（{z0['motif']}）: {e}") from e
        finally: _now[:] = 1., 1.
    pieces.spots = [spots[i] for i in range(len(q["items"]))]; pieces.fit = [(int(sum(a for a, _ in seen[i])), max(int(sum(b for _, b in seen[i])), 1)) for i in range(len(q["items"]))]
    return out


def make(p, mats, parts):
    """部品1つ（Part）。piece に飾りの番号、pieces に名前"""
    q = p["carve"]; P = pieces(p["name"], q, parts); fit, spots = pieces.fit, pieces.spots; pal = {**dict(top="#f2d489", side="#c79a45", line="#8a5f24", stone=list(stone.BLUE)), **q.get("color", {})}; ramp = np.array([lin(pal[k]) for k in ("top", "side", "line")]); gemc = np.array([lin(c) for c in pal["stone"]]); V, T, N, C, M, I, o = [], [], [], [], [], [], 0; r = np.random.default_rng(5)
    for i, v, t, k, g in P:
        n = normals(v, t, weld(v, 1e-9))
        if g:      # 石：面ごとに平らで、明るさを変える
            nn = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]); n = np.zeros_like(v); [np.add.at(n, t[:, j], nn) for j in range(3)]; n = unit(n); m = unit(n.mean(0) + 1e-9); _, f = np.unique(np.round(n, 4), axis=0, return_inverse=True); f = f.ravel(); s = np.clip(.30 + .60 * (np.asarray(k)[:, :] @ unit(np.array([-.35, .55, .76]))) - .10 + r.uniform(-.16, .16, f.max() + 1)[f], 0, 1); c = np.stack([np.interp(s, np.linspace(0, 1, len(gemc)), gemc[:, j]) for j in range(3)], 1)
        else: c = np.stack([np.interp(k, [0, 1, 2], ramp[:, j]) for j in range(3)], 1)
        V.append(v); T.append(np.asarray(t) + o); N.append(n); C.append(c); M.append(np.full(len(t), 1 if g and len(mats) > 1 else 0)); I.append(np.full(len(v), i)); o += len(v)
    V, T = np.concatenate(V), np.concatenate(T).astype(np.int32); a = Part(p["name"], V, T, mats, np.concatenate(M)); a.N = np.concatenate(N); a.col = np.concatenate(C); a.weld = weld(V, 1e-7); a.piece = np.concatenate(I); a.pieces = [z.get("name") or f"{z['motif']} {i + 1}" for i, z in enumerate(q["items"])]; a.fit, a.spots = fit, spots      # はみ出しの割合と、写しごとの (場所, 向き)
    for m in mats: m.vcol, m.color = True, (1, 1, 1)
    if not (np.isfinite(V).all() and np.isfinite(a.N).all()): raise ValueError(f"{p['name']}: 点の位置が計算できませんでした")
    return a


def faults(part, limit=.02):
    """彫り飾りの検査 → [{飾り, 何が, 量}]。角を越えた引き伸ばし・部品の間の飛び移り・閉じていない形・値の壊れ"""
    out = []; T = np.asarray(part.T); own = np.asarray(part.piece)[T[:, 0]]
    for i, n in enumerate(part.pieces):
        a, b = part.fit[i]
        if a / b > limit: out.append(dict(飾り=n, 何が="面の角を越えて伸びたか、隣の部品へ飛び移った。on を1つに絞るか、小さくするか、on を [] にする", 量=f"{a / b * 100:.0f}%"))
        F = T[own == i]; X = part.V[F]; bad = int((np.linalg.norm(np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]), axis=1) < 1e-15).sum())
        if bad: out.append(dict(飾り=n, 何が="つぶれた面", 量=bad))
        E = np.sort(np.r_[F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 1); _, c = np.unique(E, axis=0, return_counts=True)
        if part.mat[own == i].max() == 0 and (c % 2).any(): out.append(dict(飾り=n, 何が="閉じていない形", 量=int((c % 2).sum())))
    if not (np.isfinite(part.V).all() and np.isfinite(part.N).all()): out.append(dict(飾り=part.name, 何が="値が壊れた点", 量=1))
    return out
