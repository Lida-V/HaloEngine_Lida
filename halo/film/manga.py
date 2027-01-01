# Copyright (c) 2026 Lida
"""紙と筆。描いた絵の上へ、線の太さが変わる筆の線・塗り・漫画記号を描く。画像素材は使わず、全部を点の並びから描く。
座標は画素（右 +x、下 +y）。記号は、頭の半径を 1 とした座標で形を決め、置く所で拡大・回転する。"""
import math
import numpy as np

INK, WHITE = "#2b1f2e", "#ffffff"
SS = 4              # 縁をなめらかにするための細かさ


def rgb(c):
    c = c.lstrip("#")
    return np.array([int(c[i:i + 2], 16) for i in (0, 2, 4)], np.float32)


def curve(P, closed=False, n=10):
    """点を通るなめらかな線（Catmull-Rom）"""
    P = np.asarray(P, float)
    if len(P) < 3 and not closed: return P[0] + (P[-1] - P[0]) * np.linspace(0, 1, n)[:, None]
    Q = np.concatenate([P[-1:], P, P[:2]]) if closed else np.concatenate([2 * P[:1] - P[1:2], P, 2 * P[-1:] - P[-2:-1]])
    t = np.arange(n)[:, None] / n
    out = []
    for a, b, c, d in zip(Q, Q[1:], Q[2:], Q[3:]):
        out.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3))
    return np.concatenate(out + ([] if closed else [P[-1:]]))


def circle(c, r, n=28):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.asarray(c, float) + np.stack([np.cos(a), np.sin(a)], 1) * np.asarray(r, float)


def ribbon(P, w):
    """中心線 P と半分の太さ w（点ごと）→ 多角形の並び。角でも穴が開かないよう、区間ごとの四角と丸でつなぐ"""
    P = np.asarray(P, float)
    w = np.broadcast_to(np.asarray(w, float), len(P))
    keep = np.r_[True, np.linalg.norm(np.diff(P, axis=0), axis=1) > 1e-6]
    P, w = P[keep], w[keep]
    if len(P) < 2: return []
    d = np.gradient(P, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
    n = np.stack([-d[:, 1], d[:, 0]], 1) * w[:, None]
    A, B = P + n, P - n
    out = [np.stack([A[i], A[i + 1], B[i + 1], B[i]]) for i in range(len(P) - 1)]
    return out + [circle(p, r, 12) for p, r in zip(P, w) if r > .4]


def taper(n, head=.15, tail=.5, low=0.):
    """筆の入りと抜き。0〜1 の太さの割合"""
    u = np.linspace(0, 1, n)
    k = np.minimum(np.clip(u / max(head, 1e-6), 0, 1), np.clip((1 - u) / max(tail, 1e-6), 0, 1))
    return low + (1 - low) * np.sin(k * np.pi / 2) ** .8


class Paper:
    """描く相手の絵（float32、0〜255）。clip は (高さ,幅) 0〜1 の、描いてよい範囲"""
    def __init__(s, img):
        s.a = np.asarray(img, np.float32).copy()
        s.h, s.w = s.a.shape[:2]

    def image(s): return np.clip(s.a + .5, 0, 255).astype(np.uint8)

    def mask(s, polys):
        """多角形の和 → (範囲, 0〜1 の濃さ)。画面の外なら None"""
        import cv2
        polys = [np.asarray(p, float) for p in polys if len(p) > 2]
        if not polys: return None
        q = np.concatenate(polys)
        if not np.isfinite(q).all(): raise ValueError("線の位置に有限でない値があります")
        x0, y0 = np.maximum(np.floor(q.min(0)).astype(int) - 1, 0)
        x1, y1 = np.minimum(np.ceil(q.max(0)).astype(int) + 2, [s.w, s.h])
        if x1 <= x0 or y1 <= y0: return None
        k = SS if (x1 - x0) * (y1 - y0) < 500_000 else 2
        m = np.zeros(((y1 - y0) * k, (x1 - x0) * k), np.uint8)
        for p in polys:
            z = np.clip((p - [x0, y0]) * k - .5, -30000, 30000)
            cv2.fillPoly(m, [np.rint(z * 16).astype(np.int32)], 255, cv2.LINE_8, 4)
        return (slice(y0, y1), slice(x0, x1)), cv2.resize(m, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA).astype(np.float32) / 255

    def lay(s, where, m, color, alpha=1., clip=None, mode="over"):
        """濃さ m（0〜1）で色を重ねる。mode: over add multiply"""
        m = m * alpha
        if clip is not None: m = m * clip[where]
        m = m[..., None]
        a, c = s.a[where], rgb(color) if isinstance(color, str) else np.asarray(color, np.float32)
        if mode == "add": a += c * m
        elif mode == "multiply": a *= 1 - m * (1 - c / 255)
        else: a += (c - a) * m

    def blend(s, where, old, k):
        """where を、描く前の old と今の絵の間へ戻す（k=1 で今のまま）"""
        s.a[where] = old + (s.a[where] - old) * k

    def warp(s, x, y):
        """絵そのものをゆがめる"""
        import cv2
        s.a = cv2.remap(s.a, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    def fill(s, polys, color, alpha=1., clip=None, mode="over"):
        r = s.mask(polys)
        if r: s.lay(*r, color, alpha, clip, mode)

    def glow(s, polys, color, radius, alpha=1., clip=None):
        """形のまわりへにじむ光"""
        import cv2
        r = s.mask(polys)
        if not r: return
        (ys, xs), m = r
        p = int(radius * 3) + 2
        full = np.zeros((s.h, s.w), np.float32)
        full[ys, xs] = m
        y0, y1, x0, x1 = max(ys.start - p, 0), min(ys.stop + p, s.h), max(xs.start - p, 0), min(xs.stop + p, s.w)
        w = slice(y0, y1), slice(x0, x1)
        s.lay(w, cv2.GaussianBlur(full[w], (0, 0), max(radius, .3)), color, alpha, clip, "add")


class Layer(Paper):
    """下の絵を持たない、透明な紙。ゲームの窓へ重ねる絵を作る。a は 色×濃さ と 濃さ の4つ組。汚した範囲だけを次に消す"""
    def __init__(s, size):
        s.w, s.h = size
        s.a, s.used = np.zeros((s.h, s.w, 4), np.float32), None

    def wipe(s):
        """前に描いた所を消して、その範囲を返す"""
        old = s.used
        if old: s.a[old] = 0
        s.used = None
        return old

    def touch(s, w):
        y, x = w
        u = s.used
        s.used = w if u is None else (slice(min(u[0].start, y.start), max(u[0].stop, y.stop)), slice(min(u[1].start, x.start), max(u[1].stop, x.stop)))

    def lay(s, where, m, color, alpha=1., clip=None, mode="over"):
        """光（add）は、下の絵が分からないので、同じ色を薄く重ねて代える"""
        s.touch(where)
        m = np.clip(m * alpha if clip is None else m * alpha * clip[where], 0, 1)[..., None]
        c = np.append(rgb(color) if isinstance(color, str) else np.asarray(color, np.float32), 255).astype(np.float32)
        s.a[where] += (c - s.a[where]) * m

    def warp(s, x, y): pass


class Pen:
    """記号を描く筆。u: 1単位の画素。白い縁を先に全部敷き、線と塗りを後から重ねるので、線どうしが白で切れない"""
    def __init__(s, paper, at, unit, angle=0., alpha=1., clip=None, halo=True, ops=None):
        s.ops = [] if ops is None else ops
        s.p, s.at, s.u, s.alpha, s.clip, s.halo = paper, np.asarray(at, float), float(unit), alpha, clip, halo
        c, n = math.cos(angle), math.sin(angle)
        s.R = np.array([[c, -n], [n, c]])

    def add(s, layer, polys, color, alpha=1.): s.ops.append((layer, polys, color, alpha))

    def done(s):
        """まとめて描く。薄くするときは、記号を描き上げてから全体を薄くする（重なりの色が濁らない）"""
        P = [np.concatenate(q[1]) for q in s.ops if len(q[1])]
        if not P: return
        P = np.concatenate(P)
        lo = np.clip(np.floor(P.min(0)).astype(int) - 2, 0, [s.p.w, s.p.h])
        hi = np.clip(np.ceil(P.max(0)).astype(int) + 3, 0, [s.p.w, s.p.h])
        w = slice(lo[1], hi[1]), slice(lo[0], hi[0])
        old = s.p.a[w].copy() if s.alpha < 1 else None
        for _, polys, color, alpha in sorted(s.ops, key=lambda q: q[0]): s.p.fill(polys, color, alpha, s.clip)
        if old is not None: s.p.blend(w, old, max(s.alpha, 0.))
        s.ops.clear()

    def put(s, P): return s.at + np.asarray(P, float) @ s.R.T * s.u

    def shape(s, P, color, line=.045, ink=INK, smooth=True, press=.35):
        """塗り＋太さの変わる輪郭。外側に白い縁を敷いて、背景の色に負けないようにする"""
        Q = s.put(curve(P, True) if smooth else P)
        E = np.concatenate([Q, Q[:1]])
        a = np.linspace(0, 2 * np.pi, len(E))
        w = line * s.u * .5 * (1 + press * np.sin(a + .9))
        if s.halo: s.add(0, ribbon(E, w + .035 * s.u), WHITE, .92)
        s.add(2, [Q], color)
        if line > 0: s.add(2, ribbon(E, w), ink)

    def line(s, P, width, color=INK, head=.12, tail=.3, low=.15, smooth=True, edge=0., ink=INK):
        """筆の線。edge > 0 で、色の線にインクの縁を付ける"""
        Q = s.put(curve(P) if smooth else P)
        w = width * s.u * .5 * taper(len(Q), head, tail, low)
        if s.halo: s.add(0, ribbon(Q, w + (.035 + edge) * s.u), WHITE, .92)
        if edge: s.add(1, ribbon(Q, w + edge * s.u), ink)
        s.add(2, ribbon(Q, w), color)



# ---- 記号の形。(Pen, 経過 0〜, 手描きの番号, 色) ----
def drop(k=1.): return np.array([[0, -.62], [.13, -.3], [.27, .02], [.2, .3], [0, .4], [-.2, .3], [-.27, .02], [-.13, -.3]]) * k


def heart(k=1.):
    a = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    return np.stack([16 * np.sin(a) ** 3, -(13 * np.cos(a) - 5 * np.cos(2 * a) - 2 * np.cos(3 * a) - np.cos(4 * a))], 1) / 34 * k


def star(points=4, inner=.28, k=1., turn=0.):
    a = np.arange(points * 2) * np.pi / points - np.pi / 2 + turn
    r = np.where(np.arange(points * 2) % 2, inner, 1.) * k
    return np.stack([np.cos(a) * r, np.sin(a) * r], 1)


def cloud(seed, lobes=6, k=1., flat=.72):
    """もくもくした輪郭"""
    g = np.random.default_rng(seed)
    a = np.linspace(0, 2 * np.pi, lobes, endpoint=False) + g.uniform(-.15, .15, lobes)
    out = []
    for i in range(lobes):
        b, c = a[i], a[(i + 1) % lobes] + (2 * np.pi if i == lobes - 1 else 0)
        for u in np.linspace(0, 1, 7)[:-1]:
            t = b + (c - b) * u
            out.append((np.cos(t) * (.74 + .3 * math.sin(math.pi * u) ** .7), np.sin(t) * (.74 + .3 * math.sin(math.pi * u) ** .7) * flat))
    return np.array(out) * k


def sweat(p, t, n, c):
    p.shape(drop(.8), c)
    p.line([[-.11, .02], [-.12, .14], [-.05, .22]], .055, WHITE, low=.4)
    q = Pen(p.p, p.put([.42, .34]), p.u * .55, .25, p.alpha, p.clip, ops=p.ops)
    q.shape(drop(.8), c, .06)


def anger(p, t, n, c):
    """血管の印。四すみの曲線で、真ん中に十字のすき間を残す"""
    for k in range(4):
        a = k * np.pi / 2 - .2
        R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        P = np.array([[.11, .56], [.13, .27], [.27, .13], [.56, .11]]) @ R.T
        p.line(P, .15, c, .2, .2, .45, edge=.022, ink="#5c1020")


def surprise(p, t, n, c):
    g = np.random.default_rng(n)
    for a, r0, r1, w in ((.12, 1.38, 1.92, .13), (.42, 1.34, 2.08, .17), (.74, 1.36, 1.98, .15), (1.04, 1.42, 1.8, .11)):       # 頭を囲むように、間をあけて外へ
        a += g.uniform(-.03, .03)
        d = np.array([math.sin(a), -math.cos(a)])
        p.line([d * r0, d * (r0 + (r1 - r0) * .5), d * r1], w, c, .8, .1, .12, smooth=False)


def question(p, t, n, c):
    p.line([[-.27, -.3], [-.2, -.52], [.04, -.6], [.27, -.44], [.24, -.2], [.04, -.04], [0, .16]], .17, c, .1, .15, .6, edge=.035)
    p.shape(circle([0, .42], .105), c, .045)


def exclaim(p, t, n, c):
    p.shape([[-.1, -.62], [.12, -.66], [.05, .14], [-.045, .14]], c, .05, smooth=False)
    p.shape(circle([0, .4], .105), c, .045)


def love(p, t, n, c):
    p.shape(heart(), c)
    p.line([[-.29, -.08], [-.24, -.22], [-.13, -.25]], .06, WHITE, low=.4)


def sleep(p, t, n, c):
    p.shape([[-.34, -.38], [.34, -.38], [.34, -.2], [-.06, .2], [.36, .2], [.36, .38], [-.36, .38], [-.36, .2], [.04, -.2], [-.34, -.2]], c, .045, smooth=False)


def sigh(p, t, n, c):
    p.shape(cloud(3, 6, .62), c, .04)
    p.line([[-.34, .02], [-.3, -.16], [-.14, -.24]], .04, "#a9b2ca", low=.2)
    for y, x in ((-.12, .1), (.06, 0.), (.22, .14)): p.line([[-.95 + x, y], [-.74, y * .9]], .035, "#8f99b5", low=.2, smooth=False)


def twinkle(p, t, n, c):
    p.shape(star(4, .22, .62), c, .03, smooth=False)


def note(p, t, n, c):
    p.line([[.15, .2], [.15, -.52]], .07, c, .01, .01, .9, smooth=False)
    p.line([[.15, -.52], [.3, -.3], [.42, -.2], [.36, .02]], .09, c, .05, .7, .1)
    a = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    p.shape(np.stack([.2 * np.cos(a), .14 * np.sin(a) - .05 * np.cos(a)], 1) + [-.02, .26], c, .0)


def spiral(p, t, n, c):
    a = np.linspace(0, 5 * np.pi, 46)
    r = np.linspace(.03, .5, 46)
    p.line(np.stack([r * np.cos(a + t * 5), r * np.sin(a + t * 5) * .92], 1), .075, c, .1, .15, .4, smooth=False)


def bulb(p, t, n, c):
    a = np.linspace(.72 * np.pi, 2.28 * np.pi, 22)
    P = np.concatenate([np.stack([.34 * np.cos(a), .34 * np.sin(a) - .16], 1), [[.13, .22], [-.13, .22]]])
    p.shape(P, c)
    p.shape([[-.13, .24], [.13, .24], [.12, .42], [.05, .5], [-.05, .5], [-.12, .42]], "#c9ccd8", .04, smooth=False)
    p.line([[-.1, .06], [-.05, -.12], [0, .0], [.05, -.12], [.1, .06]], .035, "#b3672a", low=.6, smooth=False)
    for k in range(7):
        b = -np.pi / 2 + (k - 3) * .52
        d = np.array([math.cos(b), math.sin(b)])
        p.line([d * .48 + [0, -.16], d * (.68 if k % 2 else .76) + [0, -.16]], .06, c, .3, .3, .3, smooth=False, edge=.018)


# 名前: (描き方, 色, 置く場所 [横, 縦]（頭の半径）, 大きさ, 個数, 動き)
SYMBOLS = {
    "sweat": (sweat, "#bfe8ff", (1.12, -.72), .78, 1, "slide"),
    "anger": (anger, "#ee3348", (.92, -.98), .72, 1, "pulse"),
    "surprise": (surprise, INK, (0., -.05), 1., 1, "pop"),
    "question": (question, "#ffd34d", (1.15, -1.2), .8, 1, "sway"),
    "exclaim": (exclaim, "#ff5a4d", (1.15, -1.25), .85, 1, "pop"),
    "heart": (love, "#ff6f9f", (1.2, -.7), .62, 3, "rise"),
    "sleep": (sleep, "#8fb4ff", (1.05, -.95), .5, 3, "drift"),
    "sigh": (sigh, "#eef2fb", (.95, .5), .72, 1, "blow"),
    "sparkle": (twinkle, "#fff2a8", (0, -.25), .8, 7, "twinkle"),
    "note": (note, "#5a3fc0", (1.2, -.6), .62, 2, "dance"),
    "dizzy": (spiral, "#7a6bd0", (1.08, -1.0), .72, 1, "sway"),
    "idea": (bulb, "#ffe066", (0.1, -2.05), .85, 1, "pop"),
}


def back(u, s=1.9):
    """行き過ぎて戻る出方"""
    u = np.clip(u, 0, 1) - 1
    return 1 + (s + 1) * u ** 3 + s * u ** 2


def symbol(paper, name, center, unit, up, u, life, seed, color=None, offset=None, size=1., side=1, count=None, alpha=1., clip=None):
    """center: 頭の中心（画素）、unit: 頭の半径（画素）、up: 頭の上の向き（画面）、u: 出てからの秒、life: 出ている秒"""
    draw, base, at, scale, many, move = SYMBOLS[name]
    color, many = color or base, int(count or many)
    at = np.array(offset if offset is not None else at, float) * ([side, 1] if offset is None else [1, 1])
    tilt = math.atan2(up[0], -up[1])
    R = np.array([[math.cos(tilt), -math.sin(tilt)], [math.sin(tilt), math.cos(tilt)]])
    g = np.random.default_rng(seed)
    grow, left = float(back(u / .16)), life - u
    fade = float(np.clip(left / .14, 0, 1))
    for k in range(many):
        q, s, a, f, v = at.copy(), scale * size, 0., fade, u
        if many > 1 and move in ("rise", "drift", "dance"):                      # 間をあけて次々に出て、上へ流れる
            period = min(1.5, max(life, .6))
            v = u - k * period / many
            if v < 0: continue
            v %= period
            w = v / period
            f *= float(np.clip(w / .12, 0, 1) * np.clip((1 - w) / .25, 0, 1))
            q += [side * (.1 + .55 * w + .28 * (k % 2)) + .12 * math.sin(v * 5 + k * 2.1), -1.35 * w]
            s *= (.55 + .6 * w) if move == "drift" else (.75 + .35 * math.sin(math.pi * min(w * 1.4, 1)))
            a = .3 * math.sin(v * 4.5 + k)
        elif move == "slide":
            q[1] += .42 * (1 - math.exp(-3 * u))
            s *= max(grow, .02)
        elif move == "pulse": s *= max(grow, .02) * (1 + .1 * math.sin(u * 15))
        elif move == "sway":
            s *= max(grow, .02)
            a = .14 * math.sin(u * 5)
        elif move == "blow":
            w = u / max(life, 1e-6)
            q += [side * .75 * w, .12 * w]
            s *= .5 + .75 * math.sqrt(w)
            f *= float(np.clip((1 - w) / .4, 0, 1))
        elif move == "twinkle":
            b = 2 * np.pi * (k + g.uniform(-.3, .3)) / many
            q += np.array([math.cos(b) * 1.42, math.sin(b) * 1.15]) * g.uniform(.85, 1.15)
            z = math.sin((u * 1.7 + g.uniform()) * 2 * np.pi)
            s *= g.uniform(.5, 1.) * max(z, 0)
            a = .15 * math.sin(u * 3 + k)
        else: s *= max(grow, .02)
        if s < .02 or f <= .01: continue
        pen = Pen(paper, center + R @ q * unit, unit * s, tilt + a, alpha * f, clip)
        draw(pen, u, seed + k, color)
        pen.done()
