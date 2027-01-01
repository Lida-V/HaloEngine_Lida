# Copyright (c) 2026 Lida
"""視線の検査。瞳が白目の内側へ沈んでいないかを、見る向きごとに画素（光線）で数える。
  hidden(base) → {"total": 瞳の画素の合計, "lost": 白目に隠れた画素, "gap": 左右を見たとき、目の開きに白目も瞳も無くなった画素, "out": 同じく、肌の外へ出た画素, "worst": …}
  through(base) → 横から見たとき、まぶたと眼球のすき間から頭の奥が見えた画素
  edges(素体の名前) → 視線を全方向へ動かし、19の向きから見て、白目がまぶた・まつ毛を越えた広さと、目の開きに穴があいた広さ mm²。角度ごとの顔の補正も掛けた形で測る

    python -m halo.face.gaze lida_face            edges の結果を、悪い順に出す
    python -m halo.face.gaze projects/lida --out 図.png      組み上がった人物で、視線8方向 × 正面・左右45度・斜め70度を描く"""
import numpy as np
from ..core import roles
from ..core.geom import Tree
STEPS = (0, .25, .5, .75, 1.)                                             # 視線の項目の強さ
VIEWS = ((0, 0), (35, 0), (-35, 0), (60, 0), (-60, 0), (0, 25), (0, -25), (35, 20), (-35, -20))   # 見る向き（左右・上下の度）
PX = .0005                                                                # 画素の間隔 m


def kind(m): return getattr(m, "kind", None) or roles.guess(m.name)
def is_(m, names): return kind(m) in names or m.name.startswith(names)   # names: 役割か、材質名の頭


def through(b, mix=None, views=[(y * s, p) for y in (45, 60, 75, 90) for s in (1, -1) for p in (0, 15, -15)], px=.0004):
    """b: 素体か {名前: Part}。手前の目のまわりを通った光線が、4.5cm より奥の面に当たった数。目を閉じても当たる光線（顔の外側をかすめる物）は除く"""
    P = list(getattr(b, "parts", b).values()); tree = lambda m: Tree(np.concatenate([p.V + sum((v * p.keys[k] for k, v in m.items() if k in p.keys), 0 * p.V) for p in P]), np.concatenate([p.T + o for p, o in zip(P, np.cumsum([0] + [len(p.V) for p in P]))])); tr, shut = tree(mix or {}), tree({"eyeBlinkLeft": 1., "eyeBlinkRight": 1.}); E = np.concatenate([p.V for p in P if any(is_(m, ("sclera", "iris")) for m in p.mats)]); n = 0
    for yaw, pitch in views:
        X = E[E[:, 1] * yaw > 0]; mid, r = (X.min(0) + X.max(0)) / 2, np.ptp(X, axis=0)[1:].max() * .62; t, u = np.radians(yaw), np.radians(pitch); d = np.array([np.cos(t) * np.cos(u), np.sin(t) * np.cos(u), np.sin(u)]); s = np.array([-np.sin(t), np.cos(t), 0]); v = np.cross(d, s); g = np.arange(-r, r, px); a, c = np.meshgrid(g, g); O = (mid + d * .3 + a[..., None] * s + c[..., None] * v).reshape(-1, 3); deep = lambda q: (lambda x: np.isfinite(x) & (x > .345))(q.ray(O, np.broadcast_to(-d, O.shape))[0]); n += int((deep(tr) & ~deep(shut)).sum())
    return n


def hidden(b, steps=STEPS, views=VIEWS, px=PX, parts=("iris", "sclera")):
    """b: 素体（parts を持つ物）か {名前: Part}。肌・まぶたで隠れる所は数えない。parts: (見えるはずの物, 手前に来てはいけない物)"""
    P = getattr(b, "parts", b); f = getattr(b, "face", None); total = lost = gap = out = 0; W = []
    for sd, side in (("L", "Left"), ("R", "Right")):
        at = lambda n: [p for k, p in P.items() if k.endswith("." + sd) and any(is_(m, (n,)) for m in p.mats)]; A, C = at(parts[0]), at(parts[1])
        V0 = np.concatenate([p.V for p in A + C]); mid, r = (V0.min(0) + V0.max(0)) / 2, np.ptp(V0, axis=0)[1:].max() * .62
        if f is not None: rest = {}; far = [p for k, p in P.items() if k.endswith(".R" if sd == "L" else ".L") and any(is_(m, ("sclera",)) for m in p.mats)]   # 反対の目の白目も、奥を隠す物に入れる
        for lr in ("In", "Out"):
            for ud in ("Up", "Down"):
                for x in steps:
                    for y in steps:
                        if (x == 0 and lr == "Out") or (y == 0 and ud == "Down"): continue
                        w = {f"eyeLook{lr}{side}": x, f"eyeLook{ud}{side}": y}; go = lambda p, V=None: p.V + sum((v * p.keys[k] for k, v in w.items() if k in p.keys), 0 * p.V); tree = lambda L: Tree(np.concatenate([go(p) for p in L]), np.concatenate([p.T + o for p, o in zip(L, np.cumsum([0] + [len(p.V) for p in L]))]))
                        a, c = tree(A), tree(C); X = np.concatenate([go(p) for p in A]); I = np.concatenate([p.T + o for p, o in zip(A, np.cumsum([0] + [len(p.V) for p in A]))]); NA = np.cross(X[I[:, 1]] - X[I[:, 0]], X[I[:, 2]] - X[I[:, 0]]); NA /= np.maximum(np.linalg.norm(NA, axis=1, keepdims=True), 1e-18); NA *= np.sign(NA[:, :1].sum() or 1.); k = Tree(np.concatenate([go(f)] + [p.V for p in far]), np.concatenate([f.T] + [p.T + o for p, o in zip(far, len(f.V) + np.cumsum([0] + [len(p.V) for p in far]))])) if f is not None else None
                        for yaw, pitch in views:
                            t, u = np.radians(yaw), np.radians(pitch); d = np.array([np.cos(t) * np.cos(u), np.sin(t) * np.cos(u), np.sin(u)]); s = np.array([-np.sin(t), np.cos(t), 0]); v = np.cross(d, s); g = np.arange(-r, r, px); m, n = np.meshgrid(g, g); O = mid + d * .3 + m[..., None] * s + n[..., None] * v; O = O.reshape(-1, 3); D = np.broadcast_to(-d, O.shape); da, ia = a.ray(O, D)
                            if k is not None and y == 0:   # 休止で目が見えていた画素を基準に、すき間とはみ出しを数える（上下の視線ではまぶたも動くので、左右だけ）
                                e = np.minimum(da, c.ray(O, D)[0]); z = k.ray(O, D)[0]
                                if (yaw, pitch) not in rest: rest[yaw, pitch] = (e < z, e.copy())
                                r0, e0 = rest[yaw, pitch]; gap += int((r0 & (np.minimum(e, z) > e0 + .015)).sum()); out += int((~r0 & (e < z)).sum())
                            j = np.flatnonzero(np.isfinite(da)); j = j[(NA[ia[j]] @ d) > .25]   # 球の縁の向こうへ回り込んだ面は、手前の白目に隠れて正しい
                            O, D, da = O[j], D[j], da[j]
                            if k is not None: ok = k.ray(O, D)[0] > da - .004; O, D, da = O[ok], D[ok], da[ok]
                            h = int((c.ray(O, D)[0] < da - 1e-7).sum()); total += len(da); lost += h
                            if h: W.append((round(h / len(da), 3), sd, {k: v for k, v in w.items() if v}, (yaw, pitch)))
    return dict(total=total, lost=lost, gap=gap, out=out, worst=sorted(W, key=lambda q: -q[0])[:5])


LOOKS = {"左": (1, 0), "右": (-1, 0), "上": (0, 1), "下": (0, -1), "左上": (1, 1), "右上": (-1, 1), "左下": (1, -1), "右下": (-1, -1)}      # 本人の左・上が正
ROUND = [(a * g, 0) for a in (20, 35, 45, 60, 75) for g in (1, -1)] + [(0, 0)] + [(a, p) for a in (0, 45, -45) for p in (22, -22)] + [(60, -15), (-60, -15)]


def ease(X, iris, ring, edge):
    """白目の点 X ごとの、瞳と一緒に回る割合（1〜0）。瞳の下は 1、外へ行くほど弱めて、縁 ring（点の番号）で 0。瞳の上のように、縁が瞳のすぐ外にある向きでは、足した輪 edge で 0。
    白目は無地なので、縁が止まっていても見た目は変わらない。縁まで一緒に回すと、角度ごとの顔の補正（点に付いている）ごと動き、寄り目で白目がまつ毛を越え、横目では目尻に頭の中が見える。
    瞳の下を止めないのは、項目の足し算の途中で、瞳が白目の内側へ沈むため"""
    lo, hi = iris[:, 1:].min(0), iris[:, 1:].max(0); q = (X[:, 1:] - (lo + hi) / 2) / ((hi - lo) / 2); r, t = np.hypot(*q.T), np.arctan2(q[:, 1], q[:, 0])
    def far(k): o = np.argsort(t[k]); return np.interp(t, t[k][o], r[k][o], period=2 * np.pi)
    a, b = far(ring), np.maximum(far(edge), 1.5); u = np.clip((a - 1.25) / .35, 0, 1); end = b + (a - b) * u * u * (3 - 2 * u); k = np.clip((end - r) / np.maximum(end - 1.06, .2), 0, 1); return k * k * (3 - 2 * k)


def roll(X, k, V, D):
    """点 X を、眼球の回転（V が D だけ動く、位置の一次式）の k 倍の角度だけ、球に沿って回したときの動き。動きをただ k 倍にすると、球の内側へ沈む"""
    one = lambda q: np.c_[q, np.ones(len(q))]; M = np.linalg.lstsq(one(V), D, rcond=None)[0]; u, _, v = np.linalg.svd(np.eye(3) + M[:3].T); R = u @ np.diag([1, 1, np.linalg.det(u @ v)]) @ v
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]); n = np.linalg.norm(w)
    if n < 1e-9: return np.zeros_like(X)
    a = np.arctan2(n / 2, (np.trace(R) - 1) / 2); w = w / n; c = np.linalg.lstsq(np.eye(3) - R, M[3], rcond=None)[0]; P = X - c; h = (np.asarray(k, float) * a)[:, None]      # c は回転の軸の上の点
    return P * np.cos(h) + np.cross(w, P) * np.sin(h) + w * (P @ w)[:, None] * (1 - np.cos(h)) - P


def look(x, y, k=1.):
    """視線（本人の左 x・上 y、-1〜1）→ {項目: 量}"""
    return {n: v * k for n, v in {"eyeLookOutLeft": max(x, 0), "eyeLookInRight": max(x, 0), "eyeLookInLeft": max(-x, 0), "eyeLookOutRight": max(-x, 0), **{f"eyeLook{u}{s}": max(y * g, 0) for u, g in (("Up", 1), ("Down", -1)) for s in ("Left", "Right")}}.items() if v}


def edges(name, looks=None, views=None, steps=(.5, 1.), px=.0004, extra=None, body=None):
    """→ {"over": 越えた広さの最大 mm², "hole": 穴の最大 mm², "grow": まっすぐ前を見ているときより増えた穴の最大 mm², "rows": [(広さ, 種類, 目, 視線, 強さ, 見る向き)] 悪い順}
    over: 眼球を動かさなければ、まぶた・まつ毛が手前だった画素に、動かすと白目か瞳が出た広さ
    hole: 目の開き（まぶたの裏の縁）の中で、頭の中（縁から 6mm より奥の、肌の裏側）が見えた広さ。斜めから見えるまぶたのすぐ裏は、穴に数えない。目の奥の壁は、白目の色に塗らない顔でだけ穴に数える
    extra: 一緒に掛ける表情 {項目: 量}。body: style.Body を渡すと、それを測る（直す前の形で試すとき）"""
    from scipy.spatial import Delaunay, cKDTree
    from .fair import posed
    from .style import Body
    b = body or Body(name); f = b.face; eye = np.asarray(b.info["landmarks"]["eye"], float); rows = []; grow = 0; code = {"skin": 0, "lash": 1, "socket": 2, "sclera": 3, "iris": 4}
    V = b.V(f); F = b.T(f); F = F[np.isin(b.kind(f), ("skin", "skin_plain")) & (V[F][:, :, 2].min(1) > eye[2] - .16)]      # 頭の肌の全部。近くだけ切り取ると、切り口の裏側を穴と数える
    parts = [(f, F, 0, 0)] + [(n, b.T(n), code[k], 1 if b.V(n)[:, 1].mean() > b.mid else -1) for k in ("sclera", "iris", "lash", "socket") for n in b.names if n != f and b.kinds(n) == {k}]; kind_ = np.concatenate([np.full(len(T), c) for _, T, c, _ in parts]); side = np.concatenate([np.full(len(T), g) for _, T, _, g in parts])
    off = np.cumsum([0] + [len(b.V(n)) for n, *_ in parts]); I = np.concatenate([T + o for (_, T, _, _), o in zip(parts, off)]); wall = not b.info.get("face_look", {}).get("color", {}).get("socket")
    for yaw, pitch in ROUND if views is None else views:
        t, u = np.radians(yaw), np.radians(pitch); d = np.array([np.cos(t) * np.cos(u), np.sin(t) * np.cos(u), np.sin(u)]); s = np.array([-np.sin(t), np.cos(t), 0]); v = np.cross(d, s); S = np.c_[s, v]; still = {}; hole0 = {}
        for tag, (x, y) in {"正面": (0, 0), **(LOOKS if looks is None else {k: LOOKS[k] for k in looks})}.items():
            for k in steps if (x or y) else (1.,):
                X = [posed(b, n, (yaw, pitch, 0), look(x, y, k) | (extra or {})) for n, *_ in parts]; A = np.concatenate(X); tree = Tree(A, I); face = lambda Q: np.cross(Q[I[:, 1]] - Q[I[:, 0]], Q[I[:, 2]] - Q[I[:, 0]]) @ d; N = face(A)
                if (x, y) == (0, 0): rest = [q if c >= 3 else None for q, (_, _, c, _) in zip(X, parts)]
                lid = y * k      # まぶただけ動かし、眼球は止めた形
                if lid not in still: Q = np.concatenate([q if r is None else r for q, r in zip(X, rest)]); still[lid] = Tree(Q, I), face(Q)
                for sd, g in (("左目", 1), ("右目", -1)):
                    pick = lambda c0: [q for q, (_, _, c, h) in zip(X, parts) if c == c0 and h == g]; mine = np.concatenate(pick(3)); mid = (mine.min(0) + mine.max(0)) / 2; e = np.arange(-.034, .034, px); m, n = np.meshgrid(e, e); O = (mid + d * .2 + m[..., None] * s + n[..., None] * v).reshape(-1, 3); D = np.broadcast_to(-d, O.shape)
                    z, i = tree.ray(O, D)[:2]; i0 = still[lid][0].ray(O, D)[1]; ok = np.isfinite(z); O, z, i, i0 = O[ok], z[ok], i[ok], i0[ok]; c = kind_[i]; rim = np.concatenate([q[:len(q) // 2] for q in pick(2)]); inside = Delaunay(rim @ S).find_simplex(O @ S) >= 0
                    over = int(((c >= 3) & (side[i] == g) & ((kind_[i0] == 1) | ((kind_[i0] == 0) & (still[lid][1][i0] > 0)))).sum())
                    back = np.flatnonzero(inside & (c == 0) & (N[i] < 0)); hole = int((inside & (c == 2) & (side[i] == g) & wall).sum() + (cKDTree(rim).query(O[back] - d * z[back][:, None])[0] > .006).sum())
                    if (x, y) == (0, 0): hole0[sd] = hole
                    grow = max(grow, hole - hole0[sd])
                    rows += [(round(q * (px * 1e3) ** 2, 2), a, sd, tag, k, (yaw, pitch)) for q, a in ((over, "越える"), (hole, "穴")) if q]
    rows.sort(key=lambda q: -q[0]); top = lambda a: max((q[0] for q in rows if q[1] == a), default=0.)
    return dict(over=top("越える"), hole=top("穴"), grow=round(grow * (px * 1e3) ** 2, 2), rows=rows)


def main(argv=None):
    import argparse
    from pathlib import Path
    a = argparse.ArgumentParser(prog="python -m halo.face.gaze", description="視線を全方向へ動かして、白目がまつ毛を越えないか・目の開きに穴があかないかを見る"); a.add_argument("name"); a.add_argument("--out"); a.add_argument("--top", type=int, default=12); q = a.parse_args(argv)
    if q.out:
        from . import sheet
        print(sheet.run(q.name, q.out, ["なし"] + [f"{k}:" + "+".join(f"{n}={v:g}" for n, v in look(*v).items()) for k, v in LOOKS.items()], "顔", [0, 45, -45, 70], wide=150)); return 0
    p = Path(q.name); r = edges(f"{p.resolve().name}_face" if p.is_dir() else q.name); print(f"越える 最大 {r['over']} mm²　穴 最大 {r['hole']} mm²（視線で増えた分 {r['grow']} mm²）"); [print(*x) for x in r["rows"][:q.top]]; return 0


if __name__ == "__main__": raise SystemExit(main())
