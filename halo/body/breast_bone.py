# Copyright (c) 2026 Lida
"""胸の骨（Breast.L・Breast.R）。ほかのソフトやゲームで、胸の揺れを骨で動かすために足す。

    from halo.body import breast_bone
    chains = breast_bone.add(base)        # 組み上がった人物へ足す → 揺れの列 [{"bones": ["Breast.L"], "kind": "cloth", "feel": {…}}, …]
    D, P = breast_bone.follow(base.rig, D, P)    # 足す前の骨で解いた動きへ、胸の骨の分を足す（体に付いて動くだけで、揺れない）

人物を組む時には足さない。髪とスカートの当たりは、体の骨の名前と重みから体の太さを測るので、先に足すと揺れが変わる。
エンジンの動画は、骨でなく軟体の計算（作品の softbody.json）で揺らす。両方を同時に使うと二重に揺れる。

- 骨は、胸の奥から、いちばん前の点へ向かう。場所と大きさは肌から測る（どの体型でも同じ決まり）
- 重みは、胸の骨の親（Chest か UpperChest の、胸の重みが多い方）の分だけを移す。骨を動かさなければ、どの姿勢でも形は変わらない
- 肌と、胸に沿う服を同じ式で動かす
設定（どれも省ける）：share 移す割合 0〜1（標準 1）、hz 揺れの速さ（標準 4.6。エンジンの軟体の計算の、胸の標準と同じ。小さいほど大きくゆっくり揺れる）、damp 揺れの止まりやすさ 0〜1（標準 0.5）"""
from copy import copy
from types import SimpleNamespace
import numpy as np

NAMES = ("Breast.L", "Breast.R")
SET = dict(share=1., hz=4.6, damp=.5)
MOST, LIGHT = 4, .03          # 描画と書き出しで1点に使える骨の数、落ちてもよい骨の重み
TRUNK = ("Pelvis", "Spine", "Chest", "UpperChest")
ease = lambda x: (lambda t: t * t * (3 - 2 * t))(np.clip(x, 0, 1))


def validate(q=None):
    q = {**SET, **(q or {})}
    if set(q) - set(SET): raise ValueError(f"胸の骨に書けるのは {'・'.join(SET)} です")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v) for v in q.values()): raise ValueError("胸の骨の値は数です")
    if not 0 < q["share"] <= 1 or not .5 <= q["hz"] <= 8 or not 0 <= q["damp"] <= 1: raise ValueError("胸の骨は、share 0より大きく1まで、hz 0.5〜8、damp 0〜1 です")
    return q


def place(b):
    """本人の左の胸 → dict(c いちばん前の点, r 大きさ, wall 胸の奥の前後の位置, parent 親の骨)。服で隠した肌の面も使って測る"""
    from .loops import Mesh, places
    f = copy(b.face); T = getattr(b, "skin_T", None); f.T, f.quads = (f.T if T is None else T), None
    M = Mesh(SimpleNamespace(face=f, rig=b.rig)); q = places(M)["胸"]; c, r = np.array(q["c"], float), float(q["r"]); V = M.V
    k = M.used & (np.linalg.norm((V - c)[:, 1:], axis=1) < .8 * r) & (V[:, 0] > c[0] - 1.3 * r); w = {n: float(M.W.get(n, np.zeros(M.m))[k].sum()) for n in ("Chest", "UpperChest")}; parent = max(w, key=w.get)
    # 正面から等間隔に面を読む。服に押されると、いちばん前の点は谷の側へ寄るので、中心は「前へ出ている所の重心」で決める
    from ..core.geom import Tree
    H, Y = np.meshgrid(c[2] + np.linspace(-1, 1, 33) * r, np.linspace(.004, c[1] + 1.5 * r, 45), indexing="ij"); n = H.size; X = .8 - np.ravel(Tree(np.asarray(f.V, float), np.asarray(f.T)).ray(np.c_[np.full(n, .8), Y.ravel(), H.ravel()], np.tile([-1., 0, 0], (n, 1)), 1.4)[0]).reshape(H.shape)
    X = np.where(np.isfinite(X) & (np.abs(X) < .7) & (X > c[0] - 1.8 * r), X, c[0] - 1.8 * r); top = float(np.quantile(X, .995))
    for _ in range(4):
        rim = X[(np.abs(np.hypot(Y - c[1], H - c[2]) - 1.02 * r) < .1 * r) & (Y > c[1])]; wall = float(np.clip(np.median(rim), top - 1.1 * r, top - .45 * r)); w = np.maximum(X - (wall + .55 * (top - wall)), 0) * (np.hypot(Y - c[1], H - c[2]) < 1.1 * r); c = np.array([top, (w * Y).sum() / w.sum(), (w * H).sum() / w.sum()])
    return dict(c=c, r=r, wall=wall, parent=parent)


def field(V, q, s):
    """点 V が胸の骨に付いて動く割合 0〜1。s は本人の左 1・右 -1"""
    y, z = V[:, 1] * s - q["c"][1], (V[:, 2] - q["c"][2]) / q["r"]; y = np.where(y < 0, y / min(q["r"], 1.35 * q["c"][1]), y / q["r"]); z = np.where(z > 0, z / 1.15, z)      # 真ん中へは早めに弱める（左右の骨に半分ずつまで）
    return ease((1.02 - np.hypot(y, z)) / .85) * ease((V[:, 0] - q["wall"]) / (.62 * (q["c"][0] - q["wall"])))


def add(b, q=None):
    """人物 b へ、左右の胸の骨と重みを足す → 揺れの列"""
    q = validate(q); r = b.rig
    if any(n in r.b for n in NAMES): raise ValueError("胸の骨は、もう付いています")
    at = place(b); par, old = at["parent"], list(r.names); parts = {id(p): p for p in (b.face, *b.parts.values())}.values()
    for n, s in zip(NAMES, (1, -1)): r.b[n] = dict(head=[at["wall"], s * at["c"][1], float(at["c"][2])], tail=[float(at["c"][0]), s * at["c"][1], float(at["c"][2])], parent=par)
    r.refresh(old)      # 前からある骨の番号は変えない
    for p in parts:
        if not p.W or par not in p.W or getattr(p, "tool", False): continue
        w = np.asarray(p.W[par], float); m = [field(np.asarray(p.V, float), at, s) * q["share"] for s in (1, -1)]
        if max(x.max() for x in m) < .02 or (np.stack(m).max(0) * w).max() < .02: continue
        # 1点に使える骨は4本。胸の骨を足すと、いちばん軽い骨が落ちる。落ちても形が動かないほど軽い点だけに足し、重い点では弱める（真ん中では、左右から同じだけ引く。片方だけ消すと、左右が別々に動いたとき真ん中が裂ける）
        # 腕の骨は大きく動くので、軽くても落ちると形がずれる。5倍の重さとみなす
        A = np.stack([np.asarray(x, float) for x in p.W.values()] + [np.zeros(len(w))] * MOST); far = np.array([1. if n in TRUNK else 5. for n in p.W] + [1.] * MOST); i = np.argsort(-A, 0)[:MOST]; o = np.take_along_axis(A, i, 0) * far[i]; room = lambda k: ease((LIGHT - o[k]) / LIGHT); low = np.minimum(*m)
        m = [(x - low * (1 - room(MOST - 2))) * room(MOST - 1) for x in m]
        W = dict(p.W); W[par] = w * (1 - m[0] - m[1])
        for x, name in zip(m, NAMES): W[name] = w * x
        p.W = W
        if getattr(p, "fitted_skin", None) is not None: p.fitted_skin = None
    w = 2 * np.pi * q["hz"]; feel = dict(back=float(w * w), air=float(2 * q["damp"] * w), gravity=0., r=.01, wind=0., bend=18.)
    return [dict(bones=[n], kind="cloth", feel=dict(feel)) for n in NAMES]


def follow(rig, D, P):
    """胸の骨を足す前の骨で解いた動き（骨の数 × コマ数）へ、胸の骨の行を足す。体に付いて動くだけ"""
    if len(D) == len(rig.names): return D, P
    if len(D) != len(rig.names) - len(NAMES): raise ValueError(f"骨の数が合いません（動き {len(D)}、人物 {len(rig.names)}）")
    k = [rig.i[rig.b[n]["parent"]] for n in NAMES]; at = np.array([P[a] + np.einsum("fij,j->fi", D[a], rig.H[rig.i[n]] - rig.H[a]) for a, n in zip(k, NAMES)]); return np.concatenate([D, D[k]]), np.concatenate([P, at.astype(P.dtype)])
