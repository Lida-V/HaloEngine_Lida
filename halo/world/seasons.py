# Copyright (c) 2026 Lida
"""季節の草木（R25）。作品の climate.json の season から、広葉樹・桜・草・花・地面の色と、冬の裸木を決める。

春は作品に書いた色のまま。色を替えるのは、緑の葉と草、桜の花だけで、作品が赤や黄に決めた木はそのまま残す。
"""
import numpy as np

from .mesh import color

MAPLE = ("#d9622b", "#e39a2f", "#c8432f", "#dcb545")        # 秋の葉。見本の木1本ごとに替える
CHERRY = dict(summer=("#5f9a48",), autumn=("#c9572f", "#d98a3a"))
GRASS = dict(autumn=("#b7a052", .62), winter=("#b09c70", .80))      # 草の色へ混ぜる色と割合
FAR = dict(autumn="#8f7f4a", winter="#8b8068")
# 川沿い（riverside.py）。元の色は冬から春先。下草・常緑の低木・山の土へ混ぜる色と割合
VALLEY = dict(summer=dict(herb=("#5f8c36", .58), shrub=("#456f2e", .45), soil=("#4f662c", .50)),
              autumn=dict(herb=("#a8843f", .52), shrub=("#66662f", .30), soil=("#80592f", .42)),
              winter=dict(herb=("#85724f", .66), shrub=("#48483a", .32), soil=("#6b5b47", .48)))
HILL = dict(summer=("#435f28", "#6d8a39"), autumn=("#9c4422", "#cf9636"), winter=("#574b41", "#7f7060"))      # 山の広葉樹の2色
VALLEY_LEAF = dict(summer=("#4b752a", "#668f36", "#3d6525"), autumn=("#b63d1f", "#d3772a", "#dba63c"), winter=("#7c6145",))
LITTER = ("#a8431f", "#c98a30", "#8a5a2c")                  # 秋の落ち葉
TWIG = "#6f6059"                                            # 遠くの裸木の枝


def green(c):
    r, g, b = color(c)
    return g > r * 1.02 and g > b * 1.02


def mix(c, other, k):
    return color(c) * (1 - k) + color(other) * k


def grass(c, season):
    return mix(c, *GRASS[season]) if season in GRASS else color(c)


def valley(c, season, kind):
    """川沿いの草木と土の色。kind：herb 下草、shrub 常緑の低木、soil 山の土"""
    return mix(c, *VALLEY[season][kind]) if season in VALLEY else color(c)


def items(rows, season):
    """置く物の一覧へ、季節の色を入れる"""
    if season not in ("summer", "autumn", "winter"):
        return rows
    out = []
    for it in rows:
        t = it["type"]
        if t == "tree" and season != "summer" and green(it["color"]):
            it = dict(it, _leaf=MAPLE) if season == "autumn" else dict(it, _bare=True)
        elif t == "cherry":
            it = dict(it, _bare=True) if season == "winter" else dict(it, _leaf=CHERRY[season])
        elif t == "flowers" and season == "winter":
            continue
        elif t == "petals" and it["kind"] in ("sakura", "leaf"):
            if season in ("summer", "winter"):
                continue
            it = dict(it, kind="leaf", color="#d98436")
        elif t == "grass" and season in GRASS and green(it["color"]):
            it = dict(it, color=mix(it["color"], *GRASS[season]))
        out.append(it)
    return out


def ground(G, season):
    """草の地面の色。G.far は、遠くの地面と模様に使う色"""
    G.season = season
    if season in GRASS and G.type in ("grass", "stone"):
        if G.type == "grass":
            G.base = mix(G.base, *GRASS[season])
        G.far = FAR[season]


def leaf(it, i):
    """見本の木の i 本目に使う指定"""
    return dict(it, color=it["_leaf"][i % len(it["_leaf"])]) if "_leaf" in it else it


def broom(m, H, wide, high, count, rng):
    """遠くの裸木。幹の上から広がる枝を、1本1枚の細い三角で表す"""
    root = np.c_[rng.normal(0, .015 * H, (count, 2)), rng.uniform(.26, .50, count) * H]
    turn, out = rng.uniform(0, 6.28, count), rng.uniform(.25, 1., count) ** .7
    tip = np.c_[np.cos(turn) * wide * 1.15 * out, np.sin(turn) * wide * 1.15 * out, H * .62 + high * (1.45 - .95 * out) + rng.uniform(-.05, .05, count) * H]
    d = tip - root
    side = np.cross(d, rng.normal(0, 1, (count, 3)))
    side *= .0052 * H * (46 / count) ** .5 / np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-6)
    V = np.stack([root - side, root + side, tip], 1).reshape(-1, 3)
    m.raw(V, np.arange(count * 3).reshape(-1, 3), "bark", color(TWIG), ink=0)


def twigs(m, base, tips, r, col, rng, tube):
    """裸木の細い枝。大枝の先から外へ、2段に分かれる"""
    for tip in tips:
        out = tip - base
        out = out / max(np.linalg.norm(out), 1e-6)
        for _ in range(4):
            d = out + rng.normal(0, .55, 3) + [0, 0, .25]
            d /= np.linalg.norm(d)
            size = r * rng.uniform(9, 16)
            a, b = tip, tip + d * size
            V, F = tube(np.array([a, (a + b) / 2 + rng.normal(0, .06, 3) * size, b]), r * np.array([.13, .09, .035]), 3)
            m.add(V, F, "bark", col, orient=False)
            for s in (.45, .75):
                e = d + rng.normal(0, .6, 3)
                c = a + (b - a) * s
                V, F = tube(np.array([c, c + e / np.linalg.norm(e) * size * .55]), r * np.array([.07, .025]), 3)
                m.add(V, F, "bark", col, orient=False)
