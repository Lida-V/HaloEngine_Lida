# Copyright (c) 2026 Lida
"""髪の揺れを、決まった動きで確かめる。保存した人物（halo notes --build）に、今の hair.json の揺れの骨を付けて動かす。
  python -m halo hair <作品> --sway [首振り 歩く …]   動画と、数の表（髪が体や服へ新しく入った量・毛先の遅れ・伸び・折れ）を作る
折れは、揺れる髪が隣の髪を越えて裏返った面の割合。多い動きは「注意」「折れあり」と、組とコマつきで返す（境は FOLD）"""
import copy, re, time
from pathlib import Path
import numpy as np
from ..core.geom import Tree
from ..move import avoid
from ..move.tools import X, Y, Z, deg, ss
FPS = 24
MOVES = {"立つ": (3., {"type": "idle"}), "首振り": (3.4, {"type": "idle"}), "うなずき": (3.6, {"type": "idle"}), "おじぎ": (3.2, {"type": "idle"}),
         "歩く": (3., {"type": "walk", "speed": 1.1}), "走る": (2.4, {"type": "run", "speed": 2.6}), "振り向く": (2.6, {"type": "turn", "angle": 180}), "風": (3.4, {"type": "idle"})}
WIND = {"speed": 3., "yaw": 60., "gust": .5}
FOLD = (3., 12.)      # 揺れる組の面のうち、裏返った割合 %。1つ目を超えたら「注意」（端が一瞬ねじれる）、2つ目を超えたら「折れあり」（束ごと隣を越える）。リダの髪3通りの図と照らして決めた目安


def wave(t, *keys):
    """[(時刻, 値), …] をなめらかにつなぐ"""
    v = np.full(len(t), float(keys[0][1]))
    for (a, x), (b, y) in zip(keys, keys[1:]): v = np.where(t >= a, x + (y - x) * ss(a, b, t), v)
    return v


def head(name, t):
    """頭の動き {骨: (F,3,3)}。骨格の軸（前 +X・左 +Y・上 +Z）"""
    if name == "首振り": a = wave(t, (0, 0), (.35, 0), (.75, 48), (1.05, 48), (1.6, -48), (1.9, -48), (2.35, 0), (3, 0)); return {"Neck": deg(Z, a * .4), "Head": deg(Z, a)}
    if name == "うなずき": p = wave(t, (0, 0), (.3, 0), (.7, 26), (1., 26), (1.45, -18), (1.7, -18), (2.1, 0)); r = wave(t, (2.1, 0), (2.5, 20), (2.8, 20), (3.3, 0)); f = lambda k: deg(X, r * k) @ deg(Y, p * k); return {"Neck": f(.4), "Head": f(1.)}
    if name == "おじぎ": p = wave(t, (0, 0), (.3, 0), (1.1, 1), (1.6, 1), (2.4, 0)); return {n: deg(Y, p * a) for n, a in (("Spine", 16), ("Chest", 30), ("UpperChest", 40), ("Neck", 46), ("Head", 52))}
    return {}


def solve(base, scale, name, fps=FPS):
    """→ (D, P, 秒)。髪以外は、作品の動きと同じ計算"""
    from .. import move
    t0 = time.time(); sec, m = MOVES[name]; wind = WIND if name == "風" else None; rig = base.rig
    q = move.solve(rig, base.chains, [dict(seconds=sec, motion=m)], fps, scale, wind=wind, base=base, do_sway=False); F = q.D.shape[1]; H = head(name, np.arange(F) / fps)
    if H:
        G = {k: v for k, v in q.G.items()}; low = [k for k in ("Spine", "Chest", "UpperChest", "Shoulder", "UpperArm", "Forearm", "Hand", "Neck", "Head")]
        for k in G:      # 上体の動きは、腕にも同じだけ掛ける
            b = k.split(".")[0]; n = b if b in H else "UpperChest" if "UpperChest" in H and b not in ("Pelvis", "UpperLeg", "LowerLeg", "Foot", "Toes") and b not in low[:3] else None
            if n: G[k] = H[n] @ G[k]
        for k, r in H.items():
            if k not in G: i = rig.i[k]; G[k] = r @ q.D[i]
        D, P = rig.fk(G, q.pel)
    else: D = q.D
    w = move.resway(rig, base.chains, q, D, fps, scale, wind, base=base); return w.D, w.P, round(time.time() - t0, 1)


def skin(p, rig, D, P, k=slice(None)):
    V = p.V[k]; o = np.zeros((len(V), 3))
    for n, w in p.W.items():
        w = np.asarray(w[k], float)
        if w.any(): i = rig.i[n]; o += w[:, None] * ((V - rig.H[i]) @ D[i].T + P[i])
    return o


class Probe:
    """髪が体・服へ入った量。休止で入っている分は数えない"""
    def __init__(s, base, hair, n=9000):
        s.b, s.h = base, hair; swing = sum(w for k, w in hair.W.items() if k != "Head"); k = np.flatnonzero(swing > .2); s.k = k[np.random.default_rng(1).permutation(len(k))[:n]]; off = {hair.name, *getattr(base, "helpers", ())}
        far = lambda q: q.name.startswith(("Lash", "Brow", "L1", "L2", "L3", "Mouth", "Teeth", "Tongue", "Cheek", "Nose", "Lip", "Socket", "影", "背中の羽", "頭の羽", "頭の花", "冠"))
        s.body = [q for q in base.parts.values() if q.name not in off and q.W and not far(q) and not all(m.role == "hair" for m in q.mats)]; o = np.cumsum([0] + [len(q.V) for q in s.body]); s.T = np.concatenate([q.T + a for q, a in zip(s.body, o)]); s.part = np.repeat(np.arange(len(s.body)), [len(q.T) for q in s.body])
        I = np.tile(np.eye(3), (len(base.rig.names), 1, 1)); s.rest, _ = s.depth(I, base.rig.H); a = np.isin(hair.T, s.k).any(1); E = hair.T[np.flatnonzero(a)[:: max(1, a.sum() // 20000)]]; s.E = np.concatenate([E[:, :2], E[:, 1:]]); s.L = np.linalg.norm(hair.V[s.E[:, 0]] - hair.V[s.E[:, 1]], axis=1)

    def depth(s, D, P):
        V = np.concatenate([skin(q, s.b.rig, D, P) for q in s.body]); t = Tree(V, s.T); x = skin(s.h, s.b.rig, D, P, s.k); q, f = t.near(x); d = x - q; n = t.normal(f); l = np.linalg.norm(d, axis=1); return np.where(((d * n).sum(1) < 0) & (l < .06), l, 0.), f

    def frame(s, D, P):
        """→ dict(入った点の割合 %, 深さの95% mm, 最大 mm, どの部品か, 伸びの最大)"""
        d, f = s.depth(D, P); more = (d - s.rest) * 1000; bad = more > 3; a = skin(s.h, s.b.rig, D, P, s.E[:, 0]) - skin(s.h, s.b.rig, D, P, s.E[:, 1]); e = np.linalg.norm(a, axis=1) / np.maximum(s.L, 1e-9); e = e[s.L > .002]; who = np.bincount(s.part[f[bad]], minlength=len(s.body)) if bad.any() else np.zeros(len(s.body))
        return dict(割合=float(bad.mean() * 100), 深さ=float(np.percentile(more[bad], 95)) if bad.any() else 0., 最大=float(more.max()), 所={s.body[i].name: int(who[i]) for i in np.argsort(-who)[:3] if who[i]}, 伸び=float(np.percentile(e, 99.9)))


class Fold:
    """揺れる髪の折れ。面ごとに、骨の回転で動くはずの向きと、動いた後の面の向きを比べる。逆を向いた面は、隣の列を越えて裏返っている"""
    def __init__(s, base, hair, n=24000):
        group = lambda k: re.sub(r"\d+(\.[LR])?_\d+$", "", k)[9:]; s.rig = base.rig; W = {k: np.asarray(w, float) for k, w in hair.W.items()}; names = [k for k in W if k.startswith("HairSway_")]; s.groups = list(dict.fromkeys(group(k) for k in names))
        if not names: raise ValueError("髪に揺れの骨がありません")
        g = np.stack([sum(W[k] for k in names if group(k) == a) for a in s.groups], 1)[hair.T].mean(1); T = hair.T[g.max(1) > .1]; g = g[g.max(1) > .1]; k = np.random.default_rng(1).permutation(len(T))[:n]; T, s.g = T[k], g[k].argmax(1)
        u, T = np.unique(T, return_inverse=True); s.T = T.reshape(-1, 3); s.V = hair.V[u]; s.bones = [k for k, w in W.items() if w[u].any()]; s.W = np.stack([W[k][u] for k in s.bones], 1); s.W /= np.maximum(s.W.sum(1, keepdims=True), 1e-9); m = np.cross(s.V[s.T[:, 1]] - s.V[s.T[:, 0]], s.V[s.T[:, 2]] - s.V[s.T[:, 0]]); l = np.linalg.norm(m, axis=1); s.area = l / 2; s.n = m / np.maximum(l, 1e-15)[:, None]; s.w = s.W[s.T].mean(1); s.total = np.bincount(s.g, s.area, len(s.groups))

    def faces(s, D, P):
        """→ 裏返った面 (n,) と、面の3点の今の位置 (n,3,3)"""
        I = [s.rig.i[k] for k in s.bones]; x = sum(s.W[:, j, None] * ((s.V - s.rig.H[i]) @ D[i].T + P[i]) for j, i in enumerate(I)); X = x[s.T]; m = np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]); return (m * np.einsum("tj,jab,tb->ta", s.w, D[I], s.n)).sum(1) < 0, X

    def frame(s, D, P):
        """→ 組ごとの、裏返った面の割合 %"""
        return dict(zip(s.groups, (np.bincount(s.g, s.area * s.faces(D, P)[0], len(s.groups)) / np.maximum(s.total, 1e-12) * 100).tolist()))


def folds(fold, D, P, step=3):
    """動きの全体で、いちばん折れたコマ → dict(割合 %, 組, コマ, 続くコマ, 合否)"""
    q = [(max(r.values()), max(r, key=r.get), f) for f in range(0, D.shape[1], step) for r in [fold.frame(D[:, f], P[:, f])]]; v, g, f = max(q); return dict(割合=round(v, 1), 組=g if v > 0 else "", コマ=f if v > 0 else 0, 続くコマ=sum(a > FOLD[0] for a, *_ in q) * step, 合否="合格" if v <= FOLD[0] else "注意" if v <= FOLD[1] else "折れあり")


def tips(base, D):
    """列ごとの、先の節の向きと頭の向きの差（度）の推移"""
    rig = base.rig; i = rig.i["Head"]; return {c["bones"][0].rsplit("_", 1)[0].replace("HairSway_", ""): np.degrees(np.arccos(np.clip((np.trace(np.swapaxes(D[i], 1, 2) @ D[rig.i[c["bones"][-1]]], axis1=1, axis2=2) - 1) / 2, -1, 1))) for c in base.chains if c["bones"][0].startswith("HairSway_")}


def scene(project, rows=None, style=None, s=None):
    """保存した人物を読み、今の hair.json の揺れの骨（または rows）を付ける。style（見本の名前か、build に渡す辞書）を書くと、髪を見本に替えて動かす。s に前の結果を渡すと、人物を読み直さない。描画は、描く時まで準備しない"""
    from ..notes import Scene
    from . import load, normalize, sway
    if s is None: s = Scene(project)
    else: s.sent = False      # 読み込み済みの人物の、髪だけを替える。描画は作り直す
    b = s.base; h = next((p for p in b.parts.values() if hasattr(p, "pieces") and p.name == "Halo_Hair"), None)
    if h is None: raise ValueError(f"{s.folder.name} の保存した人物に、hair.json の髪がありません。先に: python -m halo notes {s.folder.name} --build")
    old = [c for c in b.chains if c["bones"][0].startswith("HairSway_")]
    if old:      # 保存した時の骨を外して、今の設計値で付け直す
        gone = {n for c in old for n in c["bones"]}; keep = [n for n in b.rig.names if n not in gone]; [b.rig.b.pop(n) for n in gone]; b.rig.refresh(keep); b.chains = [c for c in b.chains if c not in old]
    if style:
        from . import Hair, styles
        from .desk import _bare
        q = style if isinstance(style, dict) else dict(name=style); bare = _bare(b); bare.C = bare.head.C; doc = styles.build(bare, **q); gone = {n for n in b.parts if n.startswith(("冠", "頭の", "背中の羽"))}; k = list(b.parts); h = Hair(b, doc, "Halo_Hair").part(); b.parts["Halo_Hair"] = h; o = getattr(s, "off_", s.off); s.off_ = o; s.off = lambda: set(o()) | gone; rows = doc.get("sway") or [] if rows is None else rows
    if rows is None: rows = normalize(load(s.folder / "hair.json")).get("sway") or []
    else: rows = sway.check(rows, list(dict.fromkeys(n.split("/")[0].replace(" 鏡", "") for n in h.pieces)))
    from ..strand.head import center
    sway.attach(b, h, rows, center(b)); s.hair = h; return s


VIEWS = ((0, 4, 2.6, -.36), (-45, 4, 2.6, -.36), (90, 4, 2.6, -.36), (180, 6, 2.9, -.42))      # 向き・上下・距離 m・頭の中心から見る点までの高さ m


def film(s, D, P, size=(480, 640), views=VIEWS, frames=None, look="toon", yaw=None):
    """コマごとの絵 (F, 高さ, 幅×向き, 3)。見る点は腰と頭の中ほどを追い、体の向きには付いて行かない"""
    i, j = s.base.rig.i["Head"], s.base.rig.i["Pelvis"]; s.look_name = look; C = np.asarray(s.base.landmarks["head_center"]); out = []; at = P[i] * [1, 1, 0] * .5 + P[j] * [1, 1, 0] * .5; at[:, 2] = P[i][:, 2].mean() + C[2] - s.base.rig.H[i][2]
    for f in range(D.shape[1]) if frames is None else frames:
        s.poses["揺れ"] = D[:, f:f + 1], P[:, f:f + 1]; s.pose_name = "揺れ"; W = (s.root @ np.r_[at[f], 1])[:3]; row = []
        for y, p, d, h in views: s.yaw, s.pitch, s.dist, s.target = float(y), float(p), d, W + [0, 0, h]; row.append(s.draw(size))
        out.append(np.concatenate(row, 1))
    return np.array(out)


def save(path, F, fps=FPS):
    """動画にする。幅と高さは偶数"""
    import subprocess
    from ..film.video import ffmpeg
    H, W = F.shape[1:3]; p = subprocess.Popen([ffmpeg(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p", str(path)], stdin=subprocess.PIPE)
    p.stdin.write(np.ascontiguousarray(F, np.uint8).tobytes()); p.stdin.close()
    if p.wait(): raise RuntimeError(f"動画を書けませんでした：{path}")
    return str(path)


def spot(s, fold, D, P, f, path, size=(460, 520)):
    """折れたコマの図。折れた側の3方向から、上はそのまま、下は裏返った面に赤い点を付けた物"""
    import cv2
    from PIL import Image
    from ..core.render import orbit
    bad, X = fold.faces(D[:, f], P[:, f]); W = X[bad].mean(1) @ s.root[:3, :3].T + s.root[:3, 3]; i = s.base.rig.i["Head"]; C = (s.root @ np.r_[P[i, f], 1])[:3]; d = (W.mean(0) - C) * [1, 1, 0]; Y = range(0, 360, 15); best = max(Y, key=lambda y: float((orbit(C, float(y), 0., 1.)[0] - C) @ d)); T = []; h = W[:, 2].mean() - C[2] - (s.base.landmarks["head_center"][2] - s.base.rig.H[i][2]) * s.root[2, 2] + .08
    for y in (best - 45, best, best + 45):
        a = film(s, D, P, size, ((y, 5, 2.7, h),), (f,))[0].copy(); b = a.copy(); q = s.project(W)[0]
        for x in q[np.isfinite(q).all(1)].astype(int): cv2.circle(b, tuple(map(int, x)), 2, (225, 30, 40), -1, cv2.LINE_AA)
        T.append(np.concatenate([a, b]))
    Image.fromarray(np.concatenate(T, 1)).save(path); return str(path)


def report(project, names=(), out=None, rows=None, style=None):
    """動きごとの動画（正面・斜め・横・真後ろ）と、6コマおきの一覧、数の表を作る → dict"""
    from PIL import Image
    names = list(names) or [n for n in MOVES if n != "立つ"]; bad = [n for n in names if n not in MOVES]
    if bad: raise ValueError(f"知らない動き {'・'.join(bad)}（使えるのは {'・'.join(MOVES)}）")
    s = scene(project, rows, style); out = Path(out) if out else s.folder / ("parts/髪の揺れ" if not style else f"parts/髪の揺れ_{style['name'] if isinstance(style, dict) else style}"); out.mkdir(parents=True, exist_ok=True); r = dict(人物=s.built, 古いファイル=s.old(), 列=sum(c["bones"][0].startswith("HairSway_") for c in s.base.chains), 骨=sum(len(c["bones"]) for c in s.base.chains if c["bones"][0].startswith("HairSway_")), 動き={})
    if not r["列"]: raise ValueError(f"{s.folder.name} の hair.json に sway がありません。揺れの骨の書き方は halo/hair/sway.py の先頭にあります")
    if used := avoid.report(s.base, s.base.chains): r["体と服のほかによける物"] = used
    probe, fold = Probe(s.base, s.hair), Fold(s.base, s.hair)
    for n in names:
        D, P, sec = solve(s.base, s.scale, n); F = film(s, D, P); q = [probe.frame(D[:, f], P[:, f]) for f in range(0, D.shape[1], 6)]; w = max(q, key=lambda m: m["割合"]); c = F[::6]; c = c[:len(c) // 2 * 2]
        Image.fromarray(np.concatenate([np.concatenate(c[i:i + 2], 1) for i in range(0, len(c), 2)])).save(out / f"{n}.png")
        r["動き"][n] = dict(動画=save(out / f"{n}.mp4", F), 一覧=str(out / f"{n}.png"), 計算の秒=sec, 服や体へ入った点の割合=dict(最大=round(w["割合"], 2), 平均=round(float(np.mean([m["割合"] for m in q])), 2), 所=w["所"]), 辺の伸びの最大=round(max(m["伸び"] for m in q), 2), 折れ=folds(fold, D, P), 頭からの遅れ度={k: int(v.max()) for k, v in tips(s.base, D).items()})
        if (k := r["動き"][n]["折れ"])["合否"] != "合格": k["図"] = spot(s, fold, D, P, k["コマ"], out / f"折れ_{n}.png")
    bad = [f"{n}（{q['折れ']['合否']}、{q['折れ']['コマ']}コマ目、{q['折れ']['割合']}%）" for n, q in r["動き"].items() if q["折れ"]["合否"] != "合格"]; r["折れ"] = f"{'・'.join(bad)}。髪が隣の髪を越えて裏返っています。折れの図（赤い点が裏返った所）を見て、目立つなら sway の cols（髪を細くしたら減らす）・stay・feel の back と link を直してください" if bad else "なし"; return r
