# Copyright (c) 2027 Lida
"""胴着の背中のひも：蝶結びを結ぶ・ほどく（どれも前向きに解く）と、編み目の間をすべる道。
結ぶ：1 2本を1回半からめて引く → 2 輪を2つ作り、逆向きに1回半からめて引く → 3 手を放す。ほどく：4 端を引いて輪を抜く → 5 残ったからみを指で戻して離す"""
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import cdist
from ..core.geom import Tree
from ..move.tools import ss5, unit
from .act import FPS, solve
from .bodice import OPEN, face_normals
from .skin import bump, flat, keys
from .solver import Body, Cloth, Grip, Scene, say

LEN, STEP = .36, .0030; S1, SB, SC, SD = .070, .128, .222, .258      # ひもの長さと点の間隔。つまむ所（付け根からの長さ m）：1段目・輪の先・輪の戻り・端の側
SEC = (2.7, 3.6, 2.6, 2.4, 2.1); J2 = 104      # 段ごとの秒数・2段目を締め終わるコマ
HIGH, CORE = -.012, .0110      # 輪と端を引き上げる高さ・締まって固まったとみなす結び目の半径
IN, LEAVE, HOLD = .3, 1.0, J2 / FPS + .5      # 手がひもへ来る・下ろす秒数
AIM, PALM = (.7, -.1, -.7), (0, -1, 0)      # 結ぶ間の指の向き・てのひらの向き（左手）


def at(S): return int(S / STEP)


class Back:
    """背中の面の上の位置：q =（体の面から外へ, 左右, 胴着の下端からの高さ）→ 骨格の座標"""
    def __init__(s, X, T, tip):
        s.X, s.T, s.tip = np.asarray(X, float), T, tip; B = s.X[np.unique(T)]; s.z = np.arange(.45, .98, .01); s.x = gaussian_filter1d(np.array([B[(abs(B[:, 2] - h) < .012) & (abs(B[:, 1]) < .075), 0].min() for h in s.z]), 1.5)
    def __call__(s, q): return np.stack([np.minimum(np.interp(s.tip[2] + q[..., 2], s.z, s.x), np.where(q[..., 2] > -.03, s.tip[0], 9)) - q[..., 0], q[..., 1], s.tip[2] + q[..., 2]], -1)
    def one(s, *q): return s(np.array(q, float)[None])[0]


def _road(K, t): k = sorted(K); return PchipInterpolator(k, np.array([K[a] for a in k], float))(np.clip(t, k[0], k[-1]))


def _spin(t, a, b, turns, r, g):
    """2つの指先が、間の軸のまわりをからめるように回る：角度（最初は g の側）"""
    f = np.pi * 2 * turns * ss5(a, b, t) + (0 if g > 0 else np.pi); return np.stack([np.sin(f) * r, np.cos(f) * r], 1)


def _rope(n, P, grips, friction, fabric="紐"): return Cloth(f"ひも{n}", P, np.c_[np.arange(len(P) - 1), np.arange(1, len(P))], fabric, density=.004, friction=friction, thick=.0011, gap=.0006, grips=grips)
def _stay(P, n): return np.repeat(P[None], n, 0)
def _three(A): return np.repeat(A[:, None], 3, 1)
def _near(S): return np.arange(at(S) - 1, at(S) + 2)


def _tie1(w, t):
    C = []
    for n, g in ((0, 1), (1, -1)):
        P = w(CubicSpline([0, .012, .040, S1, .11, .20, LEN + .02], [(.010, g * .0095, .004), (.013, g * .013, -.007), (.022, g * .022, -.032), (.028, g * .030, -.060), (.026, g * .031, -.100), (.018, g * .032, -.190), (.016, g * .032, -.350)])(np.linspace(0, LEN + .02, 1200))); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; P = np.stack([np.interp(np.arange(0, LEN, STEP), l, P[:, x]) for x in range(3)], 1); i = _near(S1); r = np.interp(t, [0, .25, .65, 9], [.030, .030, .0075, .0075]); q = _spin(t, .6, 1.75, 1.5, r, g); a = ss5(1.75, 2.35, t)[:, None]; u = ss5(.2, .6, t)[:, None, None]
        H = np.c_[.028 + q[:, 0], q[:, 1], np.full(len(t), -.060)] * (1 - a) + np.array([.026, -g * .066, -.022]) * a; C.append(_rope(n, P, [Grip("付け根", np.arange(3), t, _stay(P[:3], len(t)), 9, 0.), Grip("指", i, t, w(H)[:, None] + (P[i] - P[i[1]])[None] * (1 - u) + np.array([[0, 0, .003], [0, 0, 0], [0, 0, -.003]])[None] * u, 9, 60.)], .25))
    return C


def _tie2(w, t, last):
    m = at(.055); d = cdist(last[0][:m], last[1][:m]) < .0036; C = []
    if not d.any(): raise RuntimeError("ひもの1段目が結べていません（2本が触れていない）")
    end = [int(np.flatnonzero(d.any(1)).max()), int(np.flatnonzero(d.any(0)).max())]      # ここまでは、指で押さえたまま（押さえないと1段目がほどける）
    for n, s in ((0, -1), (1, 1)):
        P = last[n]; k = np.arange(end[n] + 2); gr = [Grip("押さえる", k, t, _stay(P[k], len(t)), 9, 0.), Grip("指", _near(S1), t, _three(_road({0: P[at(S1)], .35: w.one(.028, s * .040, -.036)}, t)), .35, 40.)]
        # 輪の先：下へ垂らし、寄せて、逆向きに1回半からめ、反対側へ引く
        A = _road({0: P[at(SB)], .45: w.one(.050, s * .062, -.085), .9: w.one(.034, s * .026, -.110), 1.15: w.one(.034, s * .012, -.110)}, t); q = _spin(t, 1.2, 2.45, -1.5, np.full(len(t), .0125), s); a = ss5(1.1, 1.25, t)[:, None]; A = A * (1 - a) + w(np.c_[.034 + q[:, 0], q[:, 1], np.full(len(t), -.110)]) * a; a = ss5(2.45, 3.1, t)[:, None]; gr.append(Grip("輪の先", _near(SB), t, _three(A * (1 - a) + w.one(.026, -s * .108, HIGH) * a), 9, 60.))
        gr.append(Grip("輪の戻り", _near(SC), t, _three(_road({0: P[at(SC)], .45: w.one(.055, s * .045, -.055), .9: w.one(.026, s * .013, -.026), 2.45: w.one(.026, s * .013, -.026), 2.8: w.one(.024, s * .010, -.028)}, t)), 2.6, 40.)); gr.append(Grip("端", _near(SD), t, _three(_road({0: P[at(SD)], .45: w.one(.055, s * .080, -.075), .9: w.one(.034, s * .050, -.020), 2.45: w.one(.034, s * .050, -.020), 3.05: w.one(.034, s * .066, HIGH - .004)}, t)), 9, 40.)); C.append(_rope(n, P, gr, .25))
    return C


def _tie3(w, t, last):
    """締め終わりから手を放す。計算の紐は、締めた所がつぶれて固まらず、放すと滑る。結び目の芯だけは強く引いて保ち、輪と端は自由にする"""
    lo = [np.flatnonzero((np.arange(len(P)) > at(.039)) & (np.abs(P[:, 1]) < .010)) for P in last]; i, j = np.where(cdist(last[0][lo[0]], last[1][lo[1]]) < .0036); C = []
    if not len(i): raise RuntimeError("ひもの2段目が結べていません（輪どうしが触れていない）")
    mid = (last[0][lo[0][i]].mean(0) + last[1][lo[1][j]].mean(0)) / 2
    for n, P in enumerate(last): k = np.flatnonzero(np.linalg.norm(P - mid, axis=1) < CORE); b = _near(SB); u = np.r_[np.arange(k.min()), k]; C.append(_rope(n, P, [Grip("付け根から芯まで", u, t, _stay(P[u], len(t)), 9, 400.), Grip("輪の先", b, t, P[b][None] + (np.array([.004, -np.sign(P[b[1], 1]) * .010, -.012]) * ss5(0, .7, t)[:, None])[:, None], .55, 25.)], .25, "締めた紐"))
    return C


def _untie1(w, t, last):
    """蝶結びの端を、左右の手で外へ引く。輪が結び目の中へ吸い込まれて消える"""
    C = []
    for n, P in enumerate(last): s = (-1, 1)[n]; e = len(P) - 6; k = np.arange(at(.030)); C.append(_rope(n, P, [Grip("付け根", k, t, _stay(P[k], len(t)), 9, 0.), Grip("端", np.arange(e - 1, e + 2), t, _three(_road({0: P[e], .35: P[e] + np.array([-.012, s * .012, 0]), 1.0: w.one(.050, s * .125, -.135), 1.9: w.one(.055, s * .255, -.085), SEC[3]: w.one(.055, s * .262, -.080)}, t)), 9, 60.)], .2))
    return C


def left(last):
    """端を引いた後に残ったからみ（半回転いくつ分か。符号は向き）。輪の抜け方で、解くたびに 1 のことも 3 のこともある"""
    return round(2 * turns(*(q[:at(.10)] for q in last)))


def _more(k): return max(abs(k) - 1, 0) * .35      # 半回転 1 つ分より多いからみを戻すのに足す秒数


def _untie2(w, t, last):
    """つまむ所を寄せ、残ったからみの分だけ逆に回して離す"""
    C = []; m = left(last); more = _more(m)
    for n, P in enumerate(last): g = (1, -1)[n]; e = len(P) - 6; q = _spin(t, .7, 1.25 + more, m / 2, np.full(len(t), .0085), -g if m % 2 else g); b = ss5(1.25 + more, 1.75 + more, t)[:, None]; B = w(np.c_[.028 + q[:, 0], q[:, 1], np.full(len(t), -.060)] * (1 - b) + np.array([.028, g * .030, -.060]) * b); k = ss5(.05, .7, t)[:, None]; C.append(_rope(n, P, [Grip("付け根", np.arange(3), t, _stay(P[:3], len(t)), 9, 0.), Grip("指", _near(S1), t, _three(P[at(S1)] * (1 - k) + B * k), 9, 60.), Grip("端", np.arange(e - 1, e + 2), t, np.repeat(P[e][None, None], len(t), 0).repeat(3, 1), .12, 20.)], .2))
    return C


def turns(A, B):
    """2本が互いに何回からんでいるか（ガウスの式。1回転で約 1）"""
    m = lambda P: (.5 * (P[1:] + P[:-1]), P[1:] - P[:-1]); (a, da), (b, db) = m(A), m(B); r = a[:, None] - b[None]; return float((np.einsum("ijk,ijk->ij", np.cross(da[:, None], db[None]), r) / np.maximum(np.linalg.norm(r, axis=2), 1e-9) ** 3).sum() / (4 * np.pi))


def ropes(o, run):
    """胴着 o の背中で、結ぶ → 放す → ほどく → 離す を解く → 段ごとの [左, 右]（コマ, 点, 3）"""
    w = Back(o.X[0], o.BT, o.b.tip); R = []
    for k, f in enumerate((_tie1, _tie2, _tie3, _untie1, _untie2)):
        last = [q[J2 if k == 2 else -1] for q in R[-1]] if R else None; sec = SEC[k] + (_more(left(last)) if k == 4 else 0); t = np.arange(0, sec + 1e-6, 1 / FPS); C = f(w, t, last) if k else f(w, t); X = np.stack([w.X, w.X])
        R.append([q.astype(float) for q in run(Scene(C, [Body("体", w.T, np.array([0., sec]), X, friction=.1)], sec, FPS, dt=.0015 if k == 4 else .006), f"lace_{k + 1}")])
    a, b = (abs(turns(*(q[j][:at(.05)] for q in R[k]))) for k, j in ((2, -1), (4, -1))); say("からみ：結んだ時", round(a, 2), "離した時", round(b, 2))
    if a < .5 or b > .15: raise RuntimeError(f"ひもが結べていない・ほどけていません（結び目の近くのからみ：結んだ時 {a:.2f}、離した時 {b:.2f}）")
    return R


def _pinch(A, B, g, close=.0145):
    """左右の2点のうち、手 g の側。近いときは、間を空けて並べる"""
    own = A if (A[1] >= B[1]) == (g > 0) else B; n = np.clip(1 - (abs(A[1] - B[1]) + np.linalg.norm((A - B)[[0, 2]])) / .05, 0, 1) ** .5; q = own * (1 - n) + ((A + B) / 2 + [0, g * close, 0]) * n; q[1] = g * max(g * q[1], close); return q


_M = np.array([1, -1, 1.])


def _both(v): return {"L": v, "R": v * _M}


def _move(who, t, p): G, pel, _, _, info = solve(who.rig, t, who.skin, who.high, plan=p); D, P = who.rig.fk(flat(who, G), pel); return D, P, info


def tie_hands(who, R, start):
    """結ぶ手。start：前の動きの終わりの手の位置 → D, P, ひも2本（コマ, 点, 3）"""
    r = [np.concatenate([R[0][c], R[1][c][1:J2 + 1], R[2][c][1:]]) for c in (0, 1)]; n1, N = len(R[0][0]), len(r[0]); t = np.arange(int((IN + LEAVE) * FPS) + N) / FPS; n0 = int(IN * FPS); path = {}
    for h, g in (("L", 1), ("R", -1)):
        Q = np.zeros((N, 3))
        for j in range(N): s = j - n1 + 1; a = float(ss5(.0, .4, np.array([s / FPS]))[0]) if s > 0 else 0.; Q[j] = _pinch(*[(1 - a) * q[j][at(S1)] + a * q[j][at(SB)] for q in r], g)      # 1段目は指の点、2段目は輪の先へ持ち替える
        e = n1 - 1 + int(HOLD * FPS); Q[e:] = Q[e]; a = ss5(0, 1, t[:n0] / IN)[:, None]; q = np.concatenate([start[h] * (1 - a) + Q[0] * a, Q, np.repeat(Q[-1:], len(t) - n0 - N, 0)]); t0 = (n0 + e) / FPS; b = ss5(t0 + .1, t0 + 1.7, t)[:, None]; q = q * (1 - b) + np.array([-.03, g * .33, .80]) * b; q[:, 1] += g * .05 * np.sin(np.pi * b[:, 0]); q[:, 0] -= .05 * np.sin(np.pi * b[:, 0]) ** 2; path[h] = gaussian_filter1d(q, 1.6, 0, mode="nearest")
    rel = (n0 + n1 - 1) / FPS + HOLD; z = (n0 + n1) / FPS; aim = keys({0: AIM, .45: AIM, rel: AIM, rel + 1.0: (.1, -.1, -1), rel + 1.6: (.1, .1, -1)}, t); palm = keys({0: PALM, .45: PALM, rel: PALM, rel + 1.6: (0, -1, 0)}, t); pole = keys({0: (-.8, 1, -.3), rel: (-.8, 1, -.2), rel + 1.6: (-1, .35, -.15)}, t); gr = 1 - ss5(rel - .02, rel + .25, t); roll = .10 * np.sin(2 * np.pi * 2.2 * t) * (bump(t, IN + .6, IN + .9, IN + 1.7, IN + 2.) + bump(t, z + 1.1, z + 1.4, z + 2.4, z + 2.6)); roll = np.c_[0 * t, 0 * t, roll]      # roll：からめる間、指先をくるくる動かす
    D, P, info = _move(who, t, dict(path=path, grip={"L": gr, "R": gr}, aim={"L": unit(aim + roll), "R": unit(aim * _M - roll)}, palm={k: unit(v) for k, v in _both(palm).items()}, pole=_both(pole), hold={k: 0 * t for k in "LR"}, look=-6 * (1 - ss5(rel, rel + 1.2, t)), lean=0 * t)); return D, P, info, [np.concatenate([np.repeat(q[:1], n0, 0), q, np.repeat(q[-1:], len(t) - n0 - N, 0)]) for q in r]


def untie_hands(who, R, start, goal):
    """ほどく手：端をつまんで引き、1段目をつまみ直して離す → D, P, ひも2本"""
    a_, gap, end = 24, 20, 14; cut = len(R[4][0]) - 9; w = ss5(0, 1, (np.arange(end) + 1) / end)[:, None, None]; r = [np.concatenate([np.repeat(a[:1], a_, 0), a, np.repeat(a[-1:], gap, 0), c[1:cut], c[cut - 1:cut] * (1 - w) + d[:1] * w]) for a, c, d in zip(R[3], R[4], R[0])]; N = len(r[0]); j4 = a_ + len(R[3][0]) - 1; j5 = j4 + gap; f = np.arange(N); t = f / FPS; e = len(R[3][0][0]) - 6; path = {}
    for h, g in (("L", 1), ("R", -1)):
        Q = np.array([_pinch(r[0][j, at(S1)], r[1][j, at(S1)], g) for j in range(N)]); k = ss5(j4 + 2, j5 - 2, f)[:, None]; q = r[1 if g > 0 else 0][:, e] * (1 - k) + Q * k; q[:, 0] -= .05 * np.sin(np.pi * k[:, 0]); u = ss5(0, a_ - 2, f)[:, None]; q = start[h] * (1 - u) + q * u; q[:, 1] += g * .06 * np.sin(np.pi * u[:, 0]); q[:, 0] -= .07 * np.sin(np.pi * u[:, 0]); v = ss5(N - 12, N - 1, f)[:, None]; path[h] = gaussian_filter1d(q * (1 - v) + goal[h] * v, 1.6, 0, mode="nearest")
    one = np.ones((N, 1)); k = ss5(2, a_, f) * (1 - ss5(j4, j4 + 6, f)) + ss5(j5 - 5, j5, f); D, P, info = _move(who, t, dict(path=path, grip={h: k for h in "LR"}, aim=_both(one * unit(np.array(AIM, float))), palm=_both(one * np.array(PALM, float)), pole=_both(one * np.array([-.8, 1, -.3])), hold={h: 0 * t for h in "LR"}, look=-6 * ss5(0, .8, t), lean=0 * t)); return D, P, info, r


class Lace:
    """編み上げのひも1本：左右の垂れ ＋ 穴の間の行き来。長さを保ったまま、道の上をすべる。tail：結ぶ前の左右の垂れ、eyes(X)：穴の位置、hand：ひもを抜く右手の道、drop：抜いた後に床へ落とす高さ（省くと、手に持ったまま）"""
    def __init__(s, tail, eyes, hand, shut, body, T, drop=None): s.tail, s.eyes, s.hand, s.T, s.drop, s.L = tail, eyes, hand, T, drop, None; s.line(shut, 0, body)

    def row(s, X): e = s.eyes(X); n = len(e["L"]); u = [e["L" if i % 2 == 0 else "R"][i] for i in range(n)]; d = [e["R" if i % 2 == 0 else "L"][i] for i in range(n)]; return np.array(u + d[::-1])

    @staticmethod
    def sample(path, a, b): q = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]; x = np.linspace(a, q[-1] if b is None else b, 420); return np.stack([np.interp(x, q, path[:, z]) for z in range(3)], 1)

    def tied(s, X, a, c):
        """結び目の計算（左右の垂れ a・c）を、編み目の両端につなぐ"""
        l = s.row(X); w = np.exp(-np.arange(len(a)) / 3.)[:, None]; a = a + (l[0] - a[0]) * w; c = c + (l[-1] - c[0]) * w; return s.sample(np.vstack([a[::-1], l[1:-1], c]), 0, None)

    def line(s, X, f, body):
        """外す動きのコマ f の形。body：インナーの点"""
        l = s.row(X); a, c = s.tail; w = np.exp(-np.arange(len(a)) / 9.)[:, None]; a = a + (l[0] - a[0]) * w; c = c + (l[-1] - c[0]) * w; t = np.array([f / FPS]); g = ss5(4.05, 4.35, t)[0]; hand = s.hand[f]; size = lambda q: np.linalg.norm(np.diff(q, axis=0), axis=1).sum(); k = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]; lh = np.linalg.norm(hand - l[-1]); far = np.linspace(0, 2.2, 260)
        way = np.where((far < lh)[:, None], l[-1] + (hand - l[-1]) * (far / lh)[:, None], hand + np.array([-.006, -.004, -1.]) * np.maximum(far - lh, 0)[:, None]); hang = np.where((far <= k[-1])[:, None], np.stack([np.interp(far, k, c[:, x]) for x in range(3)], 1), c[-1] + np.array([0, 0, -1.]) * np.maximum(far - k[-1], 0)[:, None]); ll, la = size(l), size(a)
        if s.L is None or t[0] < OPEN[0]: s.L = la + ll + k[-1]
        st = max(0., (la + ll + k[-1] - s.L) / 2); out = ss5(4.35, 5.2, t)[0]; st = st * (1 - out) + (la + ll + lh * .98) * out; Y = s.sample(np.vstack([a[::-1], l[1:-1], hang * (1 - g) + way * g]), st, st + s.L)
        if s.drop is not None and t[0] > 5.2: Y[:, 2] = np.maximum(Y[:, 2] - 4.9 * (t[0] - 5.2) ** 2, s.drop)
        p, i = Tree(body, s.T).near(Y)[:2]; m = face_normals(body, s.T)[np.asarray(i).ravel()]; return Y + m * np.where(np.linalg.norm(Y - p, axis=1) < .012, np.maximum(.0030 - ((Y - p) * m).sum(1), 0), 0)[:, None]
