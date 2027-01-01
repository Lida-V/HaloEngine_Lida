# Copyright (c) 2026 Lida
"""胸のような、体の壁に付いた丸みを作る（form.json の "bust" に "ball" を書く）。

正面から前へ押し出すだけの作り（高さの山）では、丸みが壁へ回り込む所が作れず、下と外側の境目がなだらかな坂になる。
ここでは、丸みの中心から外へ放射状に広げ、球と壁を「境目の丸さ」を向きごとに変えてつなぐ。下はきつく、上はゆるく、わき側はその間。
値は、設定画の法線の絵から「高さごとの面の傾き」を読むと決めやすい：傾きが 0 の高さが中心、いちばん急な高さが境目、頂点まわりの丸みの半径は down²/front
"""
import numpy as np
from ..core.geom import Tree

ARM = ("UpperArm", "Forearm", "Hand")


def smooth(u): u = np.clip(u, 0, 1); return u * u * (3 - 2 * u)


def _arm(p): return np.clip(sum((w for n, w in p.W.items() if n.startswith(ARM)), np.zeros(len(p.V))) * 1.6, 0, 1)


def ribs(b, z, x, bend=.022, wide=10.5):
    """丸みを足す前の壁：高さ z cm ごとの前の位置 x cm を決め、横へは bend でなだらかに曲がる1枚の面にする（まん中のくぼみ・出っ張りを消す）。wide は効く横幅 cm"""
    p = b.face; V = p.V.astype(float); h, y = V[:, 2] * 100, V[:, 1] * 100; w = smooth((h - z[0]) / 4) * smooth((z[-1] - h) / 5) * smooth((wide - np.abs(y)) / 4) * (V[:, 0] > .02) * (1 - _arm(p)); p.V = V + np.stack([(np.interp(h, z, x) - bend * y * y - V[:, 0] * 100) * w / 100, 0 * w, 0 * w], 1)


class Ball:
    """at [横, 高さ]・x 前後の中心 cm、front・up・down・in・out 半径 cm（in を大きくすると左右が寄る）、turn 外向き・tilt 下向き 度、blend 壁とのつなぎの丸さ cm {up, out, down, in}"""

    def __init__(s, at, x, front, up, down, out, turn=0., tilt=0., blend=None, **k):
        q = dict(up=3.5, out=2.5, down=1., **{"in": .5}); q.update(blend or {}); s.c = np.array([x, *at], float) / 100; s.r = dict(front=front / 100, up=up / 100, down=down / 100, out=out / 100, inn=k.pop("in") / 100); s.k = {n: v / 100 for n, v in q.items()}
        if k: raise ValueError(f"bust の ball：知らない項目 {sorted(k)}")
        a, t = np.radians([turn, tilt]); s.f = np.array([np.cos(a) * np.cos(t), np.sin(a) * np.cos(t), -np.sin(t)]); s.o = np.array([-np.sin(a), np.cos(a), 0.]); s.u = np.cross(s.f, s.o)

    def reach(s, X):
        """中心からの差 X → (その向きの、中心から球の面までの距離, つなぎの丸さ, X の長さ)"""
        L = np.maximum(np.linalg.norm(X, axis=1), 1e-9); f, o, u = X @ s.f / L, X @ s.o / L, X @ s.u / L; r = s.r; t = 1 / np.sqrt((f / r["front"]) ** 2 + (o / np.where(o > 0, r["out"], r["inn"])) ** 2 + (u / np.where(u > 0, r["up"], r["down"])) ** 2); m = np.hypot(o, u) + 1e-9; o, u = o / m, u / m
        return t, s.k["out"] * np.clip(o, 0, 1) ** 2 + s.k["in"] * np.clip(-o, 0, 1) ** 2 + s.k["up"] * np.clip(u, 0, 1) ** 2 + s.k["down"] * np.clip(-u, 0, 1) ** 2, L

    def rim(s, P):
        """本人の左の点が、丸みの縁の内（1 未満）か外か。網目の輪を合わせるときに使う"""
        t, k, L = s.reach(P - s.c); return 1 + (L - t - .004 - k * .25) / .02

    def add(s, b):
        p = b.face; V = p.V.astype(float); out = V.copy(); r = s.r; free = 1 - _arm(p); half = np.where(np.abs(V[:, 1]) < 1e-6, .5, 1.)
        for g in (1, -1):
            X = V * [1, g, 1] - s.c; t, k, L = s.reach(X); h = np.clip(.5 + .5 * (t - L) / k, 0, 1); on = (V[:, 1] * g >= -1e-6) & (L < .2); w = np.where(on, free * smooth((X[:, 0] + .05) / .05), 0) * half
            e = ((t - L) * h + k * h * (1 - h)) * w; side = smooth(V[:, 1] * g / .05)
            # 中央の線の近くは、放射状だと左右が押し合うので、正面から見た高さで決める
            y, z = X[:, 1], X[:, 2]; q = 1 - (y / np.where(y > 0, r["out"], r["inn"])) ** 2 - (z / np.where(z > 0, r["up"], r["down"])) ** 2; top = np.where(q > 0, r["front"] * np.sqrt(np.maximum(q, 0)), -.08); m = np.maximum(s.k["in"] + (s.k["up"] * .5 - s.k["in"]) * np.clip(z / r["up"], 0, 1) ** 2, .004); h = np.clip(.5 + .5 * (top - X[:, 0]) / m, 0, 1)
            out += (X / L[:, None] * (e * side)[:, None] + np.stack([((top - X[:, 0]) * h + m * h * (1 - h)) * w * (1 - side), 0 * w, 0 * w], 1)) * [1, g, 1]
        out[:, 1] = np.where(V[:, 1] > 1e-6, np.maximum(out[:, 1], V[:, 1] * .25), np.where(V[:, 1] < -1e-6, np.minimum(out[:, 1], V[:, 1] * .25), 0)); p.V = out


def make(b, q):
    """form.json の {"bust": {"ball": {...}, "ribs": {...}, "rings": true}}"""
    if q.get("ribs"): ribs(b, **q["ribs"])
    s = Ball(**q["ball"]); s.add(b)
    if q.get("rings"):
        from . import rings
        o = q["rings"] if isinstance(q["rings"], dict) else {}; y, z = s.c[1:]; t = Tree(b.face.V, b.face.T).ray(np.array([[.6, y, z]]), np.array([[-1., 0., 0.]]) + 0., 1.2)[0]
        return rings.rounds(b, s.rim, [.6 - float(t[0]), y, z], round_=o.get("round", .5), around=o.get("around", 120), near=o.get("near", 14.), mid=o.get("mid", 1.), tail=o.get("tail", .55))
