# Copyright (c) 2026 Lida
"""形から決まる塗り（paint の "style": "form"）。

濃い所は、(1) 上の束がかぶって影を落とす所、(2) 奥まった所、(3) 束の縁、の3つだけ。どれも、組んだ形へ光線を飛ばして測る。
線は、縁や根元から出て先の細る筆の跡を、束ごとに数本。上から下まで通る縦縞は描かない。
  "tones"  暗い順の色。左から等間隔の濃さに割り当てる（割合 % は使わない）
  "shadow" 影の濃さの倍率、"strands" 筆の跡の量の倍率、"crisp" 影のくっきり具合 0〜1（ぼけを減らし、線を細く濃く、地の色を落ち着かせる）、"bands" つやの帯"""
import numpy as np
import cv2
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from ..core.geom import Tree, unit
from ..strand.wire import dice
NT, NU, FAR = 72, 20, .04                                # 測る点の数（縦・横）、影を落とす束までの距離 m


def _grid(p):
    """上の面の点と外向き (縦, 横, 3)"""
    if p.strip is not None and p.kind != "braid":
        t, u = np.meshgrid(np.linspace(0, 1, NT), np.linspace(.03, .97, NU), indexing="ij"); P, U = p.strip(t.ravel(), u.ravel()); return P.reshape(NT, NU, 3), unit(U.reshape(NT, NU, 3))
    m = p.ring; n = len(p.V) // m; h = m // 2 - 1; return p.V.reshape(n, m, 3)[:, h::-1], p.N.reshape(n, m, 3)[:, h::-1]


def field(pieces):
    return _field(pieces, None)


def _field(pieces, grids):
    """{束: (かぶりの影, 奥まり)}。鏡の側は、もとの側と同じ画像を使うので測らない"""
    o = np.cumsum([0] + [len(p.V) for p in pieces]); tree = Tree(np.concatenate([p.V for p in pieces]), np.concatenate([p.T + k for p, k in zip(pieces, o)])); L, O, D = [], [], []
    a = np.arange(8) * np.pi / 4
    for p in pieces:
        if p.id.endswith(" 鏡") or p.share: continue
        P, U = _grid(p) if grids is None else grids[p.id]
        T = unit(np.gradient(P, axis=0) + 1e-12); S = np.cross(U, T); d = np.concatenate([U[None]] + [(.5 * U + .87 * (np.cos(x) * T + np.sin(x) * S))[None] for x in a]); L.append((p, U.shape[:2])); O.append(np.broadcast_to(P + U * .0012, d.shape).reshape(-1, 3)); D.append(unit(d).reshape(-1, 3))
    d, f = tree.ray(np.concatenate(O), np.concatenate(D), FAR); h = np.where(f >= 0, 1 - np.minimum(d, FAR) / FAR, 0.); out, k = {}, 0
    for p, (n, m) in L:
        q = h[k:k + 9 * n * m].reshape(9, n, m); k += 9 * n * m; mm = p.span[1] / n, p.span[0] / m; cover = (q[0] > .02).astype(float); g = lambda x, s: gaussian_filter(x, (s / mm[0], s / mm[1]), mode="nearest"); out[p.id] = np.maximum(g(cover, 5.), .8 * g(cover, 11.)), g(q[1:].mean(0), 2.)
    return out


def tile(p, q, seed, C, sh, ao, W, H):
    """1つの束の絵 (H,W,3) 0〜255"""
    from .paint import PX, gloss, rgb
    rng = dice(seed, (p.id.removesuffix(" 鏡") if p.kind == "braid" else p.of) + "/形の絵"); w, l = p.span; X = (np.arange(W) + .5) / W * w; T = (np.arange(H) + .5) / H; up = lambda a: cv2.resize(a.astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC).clip(0, 1); sh, ao = up(sh), up(ao); k = float(q["shadow"]); cr = float(q["crisp"]); edge = np.minimum(X, w - X) if not p.closed else np.full(W, 1e3); side = rng.choice([-1, 1])
    soft = lambda sx, sy: (lambda z: z / (np.abs(z).max() + 1e-9))(gaussian_filter(rng.normal(size=(H // 4 + 1, W // 4 + 1)), (sy / l * H / 4, sx / w * W / 4), mode="reflect"))
    sh, ao = sh * getattr(p, "cast", 1.), ao * getattr(p, "cast", 1.)
    b = np.full((H, W), .80 - .085 * cr) + .05 * (1 - .6 * cr) * cv2.resize(soft(5, 45).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC) + rng.uniform(-.02, .02)
    b -= k * .40 * (1 + (1.1 * cr if p.kind == 'braid' else 0)) * np.tanh((.42 * sh + .30 * ao) / .40)
    if p.plait: b += .15 + .38 * cr - (.46 + .34 * cr) * np.exp(-(edge / ((.085 + .035 * cr) * w)) ** 2)[None] - .30 * np.exp(-(T / .14) ** 2)[:, None] - .42 * np.exp(-((1 - T) / .13) ** 2)[:, None]
    elif p.kind == "braid": b += .34 - .52 * np.exp(-(edge / (.16 * w)) ** 2)[None] - .22 * np.exp(-(T / .22) ** 2)[:, None] - .30 * np.exp(-((1 - T) / .20) ** 2)[:, None]
    elif p.kind in ("lock", "panel"): x = X / w; c_ = p.kind == "panel"; b += .05 * np.sin(np.pi * x)[None] - (.12 if c_ else .20) * np.exp(-(edge / (min(.10 * w, 2.2) if c_ else max(.10 * w, 1.2))) ** 2)[None] - (.05 if c_ else .10) * np.exp(-((x if side > 0 else 1 - x) / .28) ** 2)[None] - .13 * (np.clip((T - .72) / .28, 0, 1) ** 1.5)[:, None]
    if p.dark is not None:      # 刻んだ谷と、割れた爪の縁。形と同じ場所を暗くする
        U_, D_, *t_ = p.dark; r = np.stack([np.interp(X / w, u_, d_) for u_, d_ in zip(U_, D_)])
        if t_: i_ = np.clip(np.interp(T, t_[0], np.arange(len(r))), 0, len(r) - 1.001); j_ = i_.astype(int); r = r[j_] * (1 - i_ + j_)[:, None] + r[j_ + 1] * (i_ - j_)[:, None]
        else: r = cv2.resize(r.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
        b += (.09 if p.kind == "panel" else 0) * (1 - .6 * cr) - .11 * (1 - .75 * cr) * k * np.clip(gaussian_filter(r, (2., 3.4 * W / w)) * 2.2, 0, 1) - ((.24 if p.kind == "panel" else .26) + .10 * cr) * np.clip(r, 0, 1) ** (1 + 1.6 * cr) * k      # crisp：まわりのぼけを減らし、谷の底だけを濃く
    # 絹のような明暗：両端の細る、幅の広いやわらかい帯。毛の流れに沿って、暗いのと明るいのを交ぜる
    z = np.zeros((H, W), np.float32)
    for i in range(int(np.clip(w * l / (520 if p.kind == "sheet" else 330) * q["silk"] * (.35 if p.kind == "panel" else 1), 2, 90)) if p.kind != "braid" else 0):
        x0, c, h, a, r = rng.uniform(0, w), rng.uniform(0, l), rng.uniform(22, 75), rng.uniform(1.6, 5.2), rng.choice([-1., -1., 1.]) * rng.uniform(.06, .20); e = (T * l - c) / h; k_ = np.clip(1 - e * e, 0, 1); half = a * k_ ** .7; m_ = x0 + rng.normal() * 2.5 * e; i0, i1 = int(np.clip((m_.min() - 2.2 * a) * W / w, 0, W)), int(np.clip((m_.max() + 2.2 * a) * W / w, 0, W))
        if i1 > i0: z[:, i0:i1] += r * k_[:, None] ** .5 * np.exp(-((X[None, i0:i1] - m_[:, None]) / np.maximum(half[:, None], .3)) ** 2)
    b += (1 - .6 * cr) * np.clip(z, -.26, .16) * (np.clip(T / .16, 0, 1)[:, None] if p.closed else 1)      # 頭頂で筋が1点に集まるのを避ける
    # 筆の跡：根元か毛先から出て、途中で細って消える。両側の縁へ寄せる
    y = np.zeros((H, W), np.float32)
    def stroke(x0, t0, t1, wide, deep, sway, from_root=True):
        e = np.clip((T - t0) / max(t1 - t0, 1e-6), 0, 1); on = (T >= t0) & (T <= t1); r = (1 - e if from_root else e) ** .8 * np.minimum(1, 8 * (e if from_root else 1 - e) + .15); half = np.maximum(wide * r * on, 0); mid = x0 + sway * np.sin(np.pi * .8 * e); i, j = int(np.clip((mid.min() - 3 * wide - 1) * W / w, 0, W)), int(np.clip((mid.max() + 3 * wide + 1) * W / w, 0, W))
        if j > i: d = np.abs(X[None, i:j] - mid[:, None]); np.maximum(y[:, i:j], deep * np.exp(-(d / np.maximum(half[:, None], .05)) ** 2) * np.minimum(1, half[:, None] / .18), out=y[:, i:j])
    n = q["strands"]
    if p.kind == "sheet":
        for x0 in np.sort(rng.uniform(0, w, max(2, int(w / 24 * n)))): a = rng.random() < .6; ln = rng.uniform(.18, .62); t0 = rng.uniform(0, .06) if a else rng.uniform(.98, 1.02) - ln; stroke(x0, t0, t0 + ln, rng.uniform(.7, 2.4), rng.uniform(.22, .46), rng.normal() * 2.5, a)
        for x0 in rng.uniform(0, w, max(3, int(w / 11 * n))): ln = rng.uniform(.08, .3); t0 = rng.uniform(0, 1 - ln); stroke(x0, t0, t0 + ln, rng.uniform(.25, .6), rng.uniform(.10, .24), rng.normal(), rng.random() < .5)
    else:
        m = int(np.clip(round(w / (22 if p.kind == "panel" else 9) * n), 1, 7)) if p.kind in ("lock", "panel") else 2
        for i in range(m): c = (i + rng.uniform(.25, .75)) / m; a = rng.random() < .55; ln = rng.uniform(.35, .75) if p.kind in ("lock", "panel") else rng.uniform(.5, .8); t0 = rng.uniform(.0, .12) if a else 1 - ln; stroke(c * w, t0, t0 + ln, rng.uniform(.35, 1.15) if p.kind in ("lock", "panel") else .5, rng.uniform(.14, .34), rng.normal() * .05 * w, a)
    b -= y * (1 + 1.3 * cr)
    if q["bands"]: b = b + (1.02 - b) * .85 * gloss(p, q, rng, C, W, H) * np.clip(1 - 1.6 * k * sh, 0, 1)
    b = b * (1 - .42 * getattr(p, "shade", 0.)); 
    if getattr(p, "dye", None): from .paint import ramped; from .styles import tint; return ramped(b, p.dye, lambda c: [x[0] for x in tint(c)["tones"]], .12)
    c = np.array([rgb(x[0] if not isinstance(x, str) else x) for x in q["tones"]]); s = np.linspace(.12, 1, len(c)); return np.stack([np.interp(b, s, c[:, i]) for i in range(3)], -1)
