# Copyright (c) 2026 Lida
"""スカートの揺れを、決まった動きで確かめる。保存した人物（halo notes --build）に、今の models/*.json の揺れの骨を付けて動かす。
  python -m halo sew <作品> --sway [脚上げ しゃがむ …]   動画と、数の表（布を抜けた肌の広さ・立ち姿のずれ・布の伸び）を作る"""
import time
from pathlib import Path
import numpy as np
from ..core.geom import Tree
from ..hair.moves import FPS, save, wave
from ..move.tools import X, Y, Z, deg
MOVES = {"立つ": (2., {"type": "idle"}), "脚上げ": (3.4, {"type": "idle"}), "足を引く": (3., {"type": "idle"}), "歩く": (3., {"type": "walk", "speed": 1.1}), "走る": (2.4, {"type": "run", "speed": 2.6}),
         "回る": (3., {"type": "turn", "angle": 360}), "しゃがむ": (3., "P002"), "蹴る": (2.4, "K001"), "風": (3.4, {"type": "idle"})}
WIND = {"speed": 4., "yaw": 60., "gust": .5}
HIGH = ((-60, 22, 4.4, -.66), (60, 22, 4.4, -.66), (115, 12, 4.4, -.66), (180, 12, 4.4, -.66))      # 脚を大きく動かすとき。スカートの中が写らないよう、上から見る
VIEWS = ((0, 3, 4.4, -.66), (-45, 3, 4.4, -.66), (90, 3, 4.4, -.66), (180, 5, 4.4, -.66))      # 向き・上下・距離 m・頭の中心から見る点までの高さ m


def legs(name, t):
    """脚の動き {骨: (F,3,3)}。左の太もも・すね・足の、骨格の向きに足す回転"""
    up = lambda a: deg(Y, -np.asarray(a))
    if name == "脚上げ": a = wave(t, (0, 0), (.4, 0), (1.2, 88), (1.7, 88), (2.5, 0)); return {"UpperLeg.L": up(a), "LowerLeg.L": up(a * .04), "Foot.L": up(-a * .25), "Toes.L": up(-a * .25)}
    if name == "足を引く": a = wave(t, (0, 0), (.4, 0), (1.1, 1), (1.6, 1), (2.3, 0)); return {"UpperLeg.L": up(-38 * a), "LowerLeg.L": up(-62 * a), "Foot.L": up(-80 * a), "Toes.L": up(-60 * a)}
    return {}


def solve(base, scale, name, fps=FPS, sway=True, chains=None):
    """→ (D, P, 秒)。脚の動きのほかは、作品の動きと同じ計算。chains を省くとスカートの列だけを揺らす（髪は頭に付いたまま。準備が約30秒短い）"""
    from .. import move
    t0 = time.time(); sec, m = MOVES[name]; wind = WIND if name == "風" else None; rig = base.rig; chains = [c for c in base.chains if c["kind"] == "skirt"] if chains is None else chains; q = move.solve(rig, chains, [dict(seconds=sec, motion=m)], fps, scale, wind=wind, base=base, do_sway=False); D = q.D; H = legs(name, np.arange(D.shape[1]) / fps)
    if H: G = dict(q.G); G.update({n: r @ D[rig.i[n]] for n, r in H.items()}); q.G = G; D, _ = rig.fk(G, q.pel)
    if not sway: return D, rig.fk(q.G, q.pel)[1], 0.
    w = move.resway(rig, chains, q, D, fps, scale, wind, base=base); return w.D, w.P, round(time.time() - t0, 1)


class Probe:
    """脚が布を抜けた広さと、布の伸び"""
    def __init__(s, base, names, step=3):
        s.b = base; s.L = [base.parts[n] for n in names if any(m.visible for m in base.parts[n].mats)]; o = np.cumsum([0] + [len(p.V) for p in s.L]); s.T = np.concatenate([p.T + a for p, a in zip(s.L, o)]); s.own = np.repeat(np.arange(len(s.L)), [len(p.T) for p in s.L]); f = base.face
        w = sum(np.asarray(v, float) for k, v in f.W.items() if k.startswith(("UpperLeg", "LowerLeg", "Pelvis"))); s.k = np.flatnonzero((w[f.T] > .6).all(1))[::step]; s.step = step
        E = s.T[::7]; s.E = np.concatenate([E[:, :2], E[:, 1:]]); V = np.concatenate([p.V for p in s.L]); s.len = np.linalg.norm(V[s.E[:, 0]] - V[s.E[:, 1]], axis=1); I = np.tile(np.eye(3), (len(base.rig.names), 1, 1)); s.rest = s.out(I, base.rig.H)[1]

    def out(s, D, P):
        from .sway import posed
        D, P = D[:, None], P[:, None]; key = s.b.drive(D); V = np.concatenate([posed(p, s.b, D, P, key=key)[0] for p in s.L]); f = s.b.face; T = f.T[s.k]; u, j = np.unique(T, return_inverse=True); B = posed(f, s.b, D, P, u, key)[0][j.reshape(T.shape)]; C = B.mean(1); n = np.cross(B[:, 1] - B[:, 0], B[:, 2] - B[:, 0]); A = np.linalg.norm(n, axis=1); n = n / np.maximum(A, 1e-12)[:, None]; t = Tree(V, s.T)
        back, face = t.ray(C - n * 2e-4, -n, .03)[:2]; front = t.ray(C + n * 2e-4, n + 0., .25)[0]; bad = (back < .03) & ~(front < .25); return V, bad, A / 2, face, C, n

    def frame(s, D, P):
        """→ dict(抜けた cm2, 所, 伸び)"""
        V, bad, A, face, C, n = s.out(D, P); bad = bad & ~s.rest; e = np.linalg.norm(V[s.E[:, 0]] - V[s.E[:, 1]], axis=1) / np.maximum(s.len, 1e-9); e = e[s.len > .002]; w = np.bincount(s.own[face[bad]], A[bad], len(s.L)) if bad.any() else np.zeros(len(s.L))
        return dict(広さ=float(A[bad].sum() * s.step * 1e4), 所={s.L[i].name: round(float(w[i] * s.step * 1e4), 1) for i in np.argsort(-w)[:3] if w[i] > 0}, 伸び=float(np.percentile(e, 99.9)), 点=C[bad])


def drift(base, D, P):
    """立ち止まった最後のコマで、列の先が、作った形（腰の骨に固定）から離れた mm"""
    r = base.rig; i = r.i["Pelvis"]; o = []
    for c in base.chains:
        if c["kind"] == "skirt": b = r.i[c["bones"][-1]]; o.append(np.linalg.norm(P[b, -1] + D[b, -1] @ (r.T[b] - r.H[b]) - P[i, -1] - D[i, -1] @ (r.T[b] - r.H[i])) * 1000)
    return np.array(o)


def scene(project, rows=None):
    """保存した人物を読み、今の models/*.json の揺れの骨（または rows）を付ける"""
    from ..notes import Scene
    from . import sway
    s = Scene(project); b = s.base; old = [c for c in b.chains if c["kind"] == "skirt"]
    if old:      # 保存した時の骨を外して付け直す。腰の布の元の重みは、腰の骨へ戻す
        gone = {n for c in old for n in c["bones"]}; keep = [n for n in b.rig.names if n not in gone]
        for p in b.parts.values():
            w = [p.W.pop(n) for n in list(p.W) if n in gone]
            if w: [p.keys.pop(k) for k in list(p.keys) if k.startswith("Pose.hip_fwd")]; p.W["Pelvis"] = p.W.get("Pelvis", 0) + sum(w)
        [b.rig.b.pop(n) for n in gone]; b.rig.refresh(keep); b.chains = [c for c in b.chains if c["kind"] != "skirt"]; b.cloth_proxy = []; b._balls = None
    q = [x for _, x in sway.read(s.folder)] if rows is None else rows; sway.attach(b, None, q); s.cloths = [n for x in q for n in x["of"] + x.get("with", [])]; return s


def film(s, D, P, size=(420, 640), views=VIEWS, frames=None, look="toon"):
    from ..hair import moves
    return moves.film(s, D, P, size, views, frames, look)


def report(project, names=(), out=None, rows=None, movie=True):
    """動きごとの動画（正面・斜め・横・真後ろ）と、6コマおきの一覧、数の表を作る → dict"""
    from PIL import Image
    names = list(names) or list(MOVES); bad = [n for n in names if n not in MOVES]
    if bad: raise ValueError(f"知らない動き {'・'.join(bad)}（使えるのは {'・'.join(MOVES)}）")
    s = scene(project, rows); out = Path(out) if out else s.folder / "parts/服の揺れ"; out.mkdir(parents=True, exist_ok=True); L = [c for c in s.base.chains if c["kind"] == "skirt"]
    if not L: raise ValueError(f"{s.folder.name} の models/*.json に sway がありません。揺れの骨の書き方は halo/sew/sway.py の先頭にあります")
    r = dict(人物=s.built, 古いファイル=s.old(), 列=len(L), 骨=sum(len(c["bones"]) for c in L), 人物の骨=len(s.base.rig.names), 動き={}); probe = Probe(s.base, s.cloths)
    for n in names:
        D, P, sec = solve(s.base, s.scale, n); q = [probe.frame(D[:, f], P[:, f]) for f in range(0, D.shape[1], 3)]; w = max(q, key=lambda m: m["広さ"]); r["動き"][n] = dict(計算の秒=sec, 布を抜けた肌cm2=dict(最大=round(w["広さ"], 1), 平均=round(float(np.mean([m["広さ"] for m in q])), 1), 所=w["所"]), 布の伸びの最大=round(max(m["伸び"] for m in q), 2))
        if n == "立つ": r["動き"][n]["作った形からのずれmm"] = round(float(drift(s.base, D, P).max()), 1)
        if movie: F = film(s, D, P, views=HIGH if n in ("脚上げ", "しゃがむ", "蹴る") else VIEWS); c = F[::6]; c = c[:max(2, len(c) // 2 * 2)]; Image.fromarray(np.concatenate([np.concatenate(c[i:i + 2], 1) for i in range(0, len(c), 2)])).save(out / f"{n}.jpg", quality=90); r["動き"][n] |= dict(動画=save(out / f"{n}.mp4", F), 一覧=str(out / f"{n}.jpg"))
    return r
