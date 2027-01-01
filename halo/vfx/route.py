# Copyright (c) 2026 Lida
"""VX29 道（keys）を1行で作る。座標の表を手で書かなくてよいようにする。

  らせん:半径=0.9,高さ=2.3,回転=1.5,秒=1.2     円:半径=1,秒=2     直線:始点=-2/0/3,終点=0.6/0/0,秒=0.7
  どの道にも 流す=1 を足せる。0 は動く発生源から出し、1 は1粒ずつ道に沿って進める
  追う:始点=0/0/1,撃ち出し=3/0/5,的=0/-6/1,秒=0.9  （撃ち出した速さのまま飛び出し、曲がりながら的へ着く）
  放物線:始点=-2/0/0,終点=2/0/0,山=1.5,秒=0.8  （山は、始点と終点を結ぶ線からの高さ）
場所は効果の原点から測る。層の origin の分は自動で引く。"""
import math
import numpy as np

KINDS = {"直線": dict(始点=None, 終点=None, 秒=1.), "放物線": dict(始点=None, 終点=None, 山=1., 秒=1.),
         "円": dict(半径=1., 高さ=0., 回転=1., 角度=0., 秒=2.), "らせん": dict(半径=1., 高さ=2., 回転=1.5, 角度=0., 終わりの半径=None, 秒=1.5),
         "追う": dict(始点=None, 撃ち出し=None, 的=None, 秒=.9)}
POINTS = ("始点", "終点", "撃ち出し", "的")
for _k in KINDS.values():
    _k["流す"] = 0.
USE = " / ".join(k+"："+"・".join(v) for k, v in KINDS.items())


def read(text):
    kind, _, rest = text.partition(":")
    if kind.strip() not in KINDS:
        raise ValueError(f"道 {kind!r} はありません。{USE}")
    kind, k = kind.strip(), {}
    for item in filter(None, (x.strip() for x in rest.split(","))):
        key, eq, value = (x.strip() for x in item.partition("="))
        if not eq or key not in KINDS[kind]:
            raise ValueError(f"{item!r} は読めません。{kind} の項目は {'・'.join(KINDS[kind])}")
        try:
            v = [float(x) for x in value.split("/")]
        except ValueError:
            raise ValueError(f"{item!r} の値を読めません") from None
        if len(v) != (3 if key in POINTS else 1):
            raise ValueError(f"{key} は {'x/y/z' if key in POINTS else '数1つ'}")
        k[key] = v if len(v) == 3 else v[0]
    flow = bool(k.pop("流す", 0))
    return keys(kind, **k), flow


def keys(kind, **k):
    """→ [[秒,x,y,z], …]"""
    k = KINDS[kind] | k
    T = k["秒"]
    if not .02 <= T <= 60:
        raise ValueError("道の 秒 は 0.02〜60")
    if kind == "追う":
        if None in (k["始点"], k["撃ち出し"], k["的"]):
            raise ValueError("追う には 始点・撃ち出し・的 が要ります。例 始点=0/0/1,撃ち出し=3/0/5,的=0/-6/1")
        from .chase import way
        return way(k["始点"], k["撃ち出し"], k["的"], T)
    if kind in ("直線", "放物線"):
        if k["始点"] is None or k["終点"] is None or k["始点"] == k["終点"]:
            raise ValueError(f"{kind} には、違う場所の 始点 と 終点 が要ります。例 始点=-2/0/3,終点=0/0/0")
        u = np.linspace(0, 1, 2 if kind == "直線" else 17)[:, None]
        p = np.asarray(k["始点"])*(1-u)+np.asarray(k["終点"])*u
        if kind == "放物線":
            p[:, 2:] += 4*k["山"]*u*(1-u)
    else:
        n = max(9, math.ceil(abs(k["回転"])*20)+1)
        if n > 400:
            raise ValueError("回転 は20周まで")
        u = np.linspace(0, 1, n)
        a = np.radians(k["角度"])+2*np.pi*k["回転"]*u
        end = k.get("終わりの半径")
        r = k["半径"]+((k["半径"] if end is None else end)-k["半径"])*u
        p = np.stack([r*np.cos(a), r*np.sin(a), k["高さ"]*(u if kind == "らせん" else np.ones(n))], 1)
        u = u[:, None]
    return [[round(float(t), 4), *(round(float(c), 4) for c in x)] for t, x in zip(u[:, 0]*T, p)]


def lay(d, names, way):
    """層へ道を入れる。粒が次々に生まれる層は道の間ずっと生み、1粒だけの層はその粒ごと運ぶ"""
    from copy import deepcopy
    from . import validate
    points, flow = way
    d, T = deepcopy(d), points[-1][0]
    for q in d["layers"]:
        if q["name"] not in names:
            continue
        if q["type"] == "gas":
            raise ValueError(f"{q['name']} は気体なので、道を付けられません。jets を使います")
        o = q.get("origin", [0, 0, 0])
        q["keys"] = [[t, *(round(a-b, 4) for a, b in zip(p, o))] for t, *p in points]
        if q["type"] == "particles":
            if q["count"] == 1 or q.get("follow"):
                q["follow"], q["life"] = q.get("follow") or 1, max(T, .02)
                if "model" in q:                         # 立体の物は、着いた所で縮んで消える。飛んでいる間は大きさを保つ
                    q["life"] = round(T+.12, 4)
                    q["model"]["shrink"] = round(min(.9, .12/q["life"]), 4)
            elif "stream" not in q:
                if flow:                                  # 半分の時間で出し切り、残りで全部が道の先へ届く
                    q["stream"] = dict(speed=[.6, 1.05], radius=.2, turns=[-1.3, 1.3], grip=7, release=[.8, 1.], back=.15)
                    q["emit"], q["life"] = round(T*.6, 4), round(T*1.05, 4)
                else:
                    q["emit"] = T
    return validate(d)
