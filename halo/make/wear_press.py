# Copyright (c) 2026 Lida
"""腕を上げ下げしたとき、袖のふくらみ・髪・腰の布が押し合ってへこむ姿勢の補正。
袖は腕の側へ（腕の太さまで）、残りは相手が引く：髪は頭の側へ、腰の布は胴の側へ、重なりの順を保ったまま縮む。
量は腕の仰角だけで決める（Pose.wear_up・Pose.wear_down）。揺れる骨で動く所は、動きの物理に任せて触らない。"""
import numpy as np
from ..core.geom import *
GAP, ARM = .004, .0025       # 相手・腕の肌から離す量 m
UP, DOWN = "Pose.wear_up", "Pose.wear_down"
RISE, FALL = (105., 158.), (12., 38.)      # 上げる補正が効き始める仰角と効ききる仰角、下げる補正が効ききる角と消える角（真下から測る度）
FLOOR = .76                  # 袖の太さを縮める下限
LEAST = .30                  # 髪の厚みを縮める下限
TUCK = .40                   # 腰の布の厚み（胴の軸からの半径の外側2割）を縮める下限。エリースの体で腕を80度下げると、.55 は見える交差 37 組、.40 は 7 組。
                             # .36 なら 0 組だが、ベルトの縁が 46 度折れる（.40 は 37 度、.55 は 31 度）。残りは腕が腰に近すぎる姿勢の分なので、形を崩してまで消さない
WAIST = 1.6                  # 腰の布で、腰の骨の重みを見る倍率（1/WAIST より重い所は、動かない布とみなす）
SPREAD = 18                  # 縮める割合のならし
STILL = 7                    # 揺れる髪のまわりで、縮めない幅（格子のます）
SCALP = .009                 # 頭の肌のすぐ外の、縮めない髪の厚み m。薄くすると、髪の粗い面が丸い頭の肌を横切る


class Drive:
    """素体の補正の量に、仰角から決まる押し合いの量を足す"""
    def __init__(s, old, up): s.old, s.up = old, up
    def __call__(s, rig, D):
        o = dict(s.old(rig, D)) if s.old else {}
        for sd in s.up:
            k = rig.i[f"UpperArm.{sd}"]; a = D[k] @ unit(rig.T[k] - rig.H[k])
            t = [np.degrees(np.arccos(np.clip(-(a * D[rig.i[b]][..., 2]).sum(-1), -1, 1))) for b in ("Head", "Pelvis")]        # 頭・腰の真下から測った角
            o[f"{UP}.{sd}"], o[f"{DOWN}.{sd}"] = ss(*RISE, t[0]), 1 - ss(*FALL, t[1])
        return o


def skin(rig, W, V, D, P):
    o = np.zeros_like(V)
    for n, x in W.items(): k = rig.i[n]; h = x > 0; o[h] += x[h, None] * ((V[h] - rig.H[k]) @ D[k].T + P[k])
    return o


def spread(L, low, n):
    """へこませる割合 L をまわりへなだらかに広げる（当たる所は L より大きくしない）"""
    q = L
    for _ in range(n): q = np.minimum(q, L); r = np.pad(q, ((1, 1), (0, 0)), "edge"); q = (r[:-2] + 2 * r[1:-1] + r[2:]) / 4; q = (np.roll(q, 1, 1) + 2 * q + np.roll(q, -1, 1)) / 4
    return np.maximum(np.minimum(q, L), low)


class Round:
    """中心から外を見た格子。ball: 点のまわり（髪）、そうでなければ縦の軸のまわり（腰）。髪や布の厚みを、方向ごとの割合で縮める"""
    def __init__(s, C, ball, lo, hi, nu=180, nv=96):
        s.C, s.ball, s.lo, s.hi = np.asarray(C, float), ball, lo, hi; u = np.linspace(-np.pi, np.pi, nu, endpoint=False); v = np.linspace(lo, hi, nv); s.shape = nu, nv; s.O, s.d = s.rays(*(x.ravel() for x in np.meshgrid(u, v, indexing="ij")))
    def rays(s, u, v):
        if s.ball: return np.broadcast_to(s.C, (len(u), 3)), np.stack([np.cos(v) * np.cos(u), np.cos(v) * np.sin(u), np.sin(v)], 1)
        return np.stack([0 * v + s.C[0], 0 * v + s.C[1], v], 1), np.stack([np.cos(u), np.sin(u), 0 * u], 1)
    def of(s, V):
        q = V - s.C; r = np.linalg.norm(q if s.ball else q[:, :2], axis=1); return np.arctan2(q[:, 1], q[:, 0]), np.arcsin(np.clip(q[:, 2] / np.maximum(r, 1e-9), -1, 1)) if s.ball else V[:, 2], r
    def at(s, G, u, v):
        n, m = s.shape; a = (u + np.pi) / (2 * np.pi) * n; b = np.clip((v - s.lo) / (s.hi - s.lo), 0, 1) * (m - 1); i, j = np.floor(a).astype(int), np.minimum(b.astype(int), m - 2); x, y = a - i, b - j; i, k = i % n, (i + 1) % n; return (G[i, j] * (1 - y) + G[i, j + 1] * y) * (1 - x) + (G[k, j] * (1 - y) + G[k, j + 1] * y) * x
    def out(s, tree, far): h, _ = tree.ray(s.O + s.d * far, -s.d, far); return np.where(np.isfinite(h), far - h, 0.)       # いちばん外の面までの半径


def puff(G, n):
    """格子の値を、まわり n ますの最大に広げてからならす（耳のふちのような段を、髪が追わない）"""
    for f in [np.max] * n + [np.mean] * (n * 2):
        H = np.concatenate([G[-1:], G, G[:1]]); G = f(np.stack([H[:-2], H[1:-1], H[2:]]), 0); H = np.pad(G, ((0, 0), (1, 1)), "edge"); G = f(np.stack([H[:, :-2], H[:, 1:-1], H[:, 2:]]), 0)
    return G


def rigid(p, moving): return np.clip(1 - sum((w for n, w in p.W.items() if n in moving), np.zeros(len(p.V))), 0, 1)


LAP = "Pose.wear_lap"
BEND = 72., 104.             # 太ももを上げた角（真下から前へ測る度）。布のふくらみが効き始める角と、効ききる角
PUFF, CREASE, RIM = .065, .11, .21      # 太ももの太さに対する、布のふくらみ・折れ目が上がる量・腰帯の下の縁が上がる量
PUSH = 1.0                   # 折れ目が上がる量に対する、外へ出る量


class Lift:
    """太ももを前へ上げた角から、裾の付け根をふくらませる量を足す"""
    def __init__(s, old): s.old = old
    def __call__(s, rig, D):
        o = dict(s.old(rig, D)) if s.old else {}; R = D[rig.i["Pelvis"]]
        for sd in "LR":
            k = rig.i[f"UpperLeg.{sd}"]; d = np.einsum("...ji,...j->...i", R, D[k] @ unit(rig.T[k] - rig.H[k])); o[f"{LAP}.{sd}"] = ss(*BEND, np.degrees(np.arctan2(d[..., 0], -d[..., 2])))
        return o


def lap(base):
    """股を深く曲げると、太ももの付け根が腰帯の高さまで上がる。布は腰帯の下から丸くふくらんで越え、折れ目と腰帯の下の縁は押し上げられる。
    裾の骨の1節目は硬い直線なので、骨の向きだけでは腰帯と太ももの間を通れない"""
    from ..move.shape import of
    rig = base.rig; col = [i for n, i in rig.i.items() if n.startswith("HaloSkirt") and n.endswith("_0")]
    if not col or not {"UpperLeg.L", "UpperLeg.R", "Pelvis"} <= set(rig.i): return
    r = of(rig).limb["UpperLeg"]; C = rig.H[col].mean(0); Z = np.array([[0, 0, 1.]]); made = False
    for n in ("Halo_Skirt", "Halo_Petticoat", "Halo_Belt", "Halo_BeltTrim"):
        p = base.parts.get(n)
        if p is None: continue
        q = p.V - C; a = np.degrees(np.arctan2(q[:, 1], q[:, 0])); out = unit(np.c_[q[:, :2], 0 * a])
        if "Belt" in n: b = base.parts["Halo_Belt"].V[:, 2]; u = (b.max() - p.V[:, 2]) / np.ptp(b); amount = Z * (RIM * r * ss(.1, 1., u))[:, None]
        else: u = -q[:, 2] / r; amount = out * (PUFF * r * ss(-.02, .2, u) * (1 - ss(.8, 1.7, u)))[:, None] + (Z + PUSH * out) * (CREASE * r * ss(-.25, -.02, u) * (1 - ss(.03, .2, u)))[:, None]
        for sd, sg in (("L", 1), ("R", -1)):
            d = amount * (ss(4, 26, sg * a) * (1 - ss(62, 92, sg * a)))[:, None]
            if np.abs(d).max() > 1e-4: p.keys[f"{LAP}.{sd}"] = d; made = True
    if made: base._drive = Lift(base._drive)


def press(base):
    """袖のある服に、押し合いの補正のキーを足す。髪まで作った後に呼ぶ"""
    lap(base)
    names = {sd: base.parts.get(f"Halo_Sleeve{sd}") for sd in "LR"}; names = {sd: p for sd, p in names.items() if p is not None and getattr(p, "grid", None)}
    if not names or not {"Head", "Pelvis"} <= set(base.rig.i): return
    from ..quality import pose
    rig, f = base.rig, base.face; T = base.bare[0]; base._drive = Drive(base._drive, tuple(names)); own = Drive(None, tuple(names)); Q = []
    for p in pose.standard(rig):
        D, P = rig.fk(pose.world(rig, p.local), np.zeros((1, 3))); w = own(rig, D); w = {k: float(x[0]) for k, x in w.items()}
        if p.group.startswith("腕") and max(w.values()) > .08: Q.append((D[:, 0], P[:, 0], w))
    moving = {b for c in base.chains for b in c["bones"]}; head = T[f.W["Head"][T].min(1) > .5]; hair = base.parts.get("Halo_Hair"); stay = lambda p: rigid(p, moving); hold = lambda p: p.T[stay(p)[p.T].min(1) > .5]
    waist = [base.parts[n] for n in ("Halo_Belt", "Halo_BeltTrim", "Halo_Skirt", "Halo_Bodice", "Halo_Hip", "Halo_Petticoat") if n in base.parts] or [base.parts[n] for n in ("Halo_Suit", "Halo_Briefs") if n in base.parts]
    soft = lambda p: np.minimum(1, WAIST * rigid(p, moving))      # 腰の布は、揺れる骨へ移る途中の所も縮める。袖は腰帯のすぐ下で当たる
    top = [(f, head)] + ([(hair, hold(hair))] if hair is not None else []);       # 頭・髪・胸の布
    top += [(q, q.T[sum((x for n, x in q.W.items() if n.startswith("UpperArm")), np.zeros(len(q.V)))[q.T].max(1) < .2]) for q in (base.parts.get("Halo_Blouse"),) if q is not None]; low_ = [(p, p.T[soft(p)[p.T].min(1) > .5]) for p in waist]
    ears = [(q.V, q.T) for n, q in base.parts.items() if n.startswith("Ear")]; o = np.cumsum([0, len(f.V)] + [len(v) for v, _ in ears]); core = Tree(np.concatenate([f.V] + [v for v, _ in ears]), np.concatenate([head] + [t + k for (_, t), k in zip(ears, o[1:])]))      # 髪の下に残す形：頭と耳
    def tree_of(parts, D, P):
        Vs, Ts, o = [], [], 0
        for q, tri in parts: Vs.append(skin(rig, q.W, q.V, D, P)); Ts.append(tri + o); o += len(q.V)
        return Tree(np.concatenate(Vs), np.concatenate(Ts))
    for sd, p in names.items():
        n, m = p.grid; k = n * m; V = p.V[:k]; W = {q: w[:k] for q, w in p.W.items()}; a, e, h = (rig.H[rig.i[f"{q}.{sd}"]] for q in ("UpperArm", "Forearm", "Hand")); C, best, at = None, None, None; tot = np.linalg.norm(e - a) + np.linalg.norm(h - e)
        for u, v, s0 in ((a, e, 0.), (e, h, np.linalg.norm(e - a))):      # 腕の軸のいちばん近い点
            d = v - u; t = np.clip((V - u) @ d / (d @ d), 0, 1); x = u + t[:, None] * d; r = np.linalg.norm(V - x, axis=1); s = (s0 + t * np.linalg.norm(d)) / tot
            if C is None: C, best, at = x, r, s
            else: g = r < best; C, best, at = np.where(g[:, None], x, C), np.where(g, r, best), np.where(g, s, at)
        r = np.maximum(best, 1e-4); arm = T[sum(w for q, w in f.W.items() if q.endswith("." + sd) and not q.startswith(("Shoulder", "Eye")))[T].min(1) > .3]; k_, _ = Tree(f.V, arm).ray(C, (V - C) / r[:, None], .3); body = np.where(np.isfinite(k_), k_, .8 * r); low = np.clip((body + ARM) / r, FLOOR, 1); move = ss(.06, .22, at) * (1 - ss(.90, .95, at)); low = 1 - (1 - low) * move; low = -spread(-low.reshape(n, m), np.full((n, m), -1.), 16).ravel()       # へこむ限りも、隣とそろえる（段があると、しわが折れて袖が自分を突き抜ける）
        for key, parts in ((f"{UP}.{sd}", top), (f"{DOWN}.{sd}", low_)):
            use = [(D, P, w[key]) for D, P, w in Q if w[key] > .08]
            if not use or not parts: continue
            E = np.zeros(k)
            for D, P, w in use:      # 袖：腕の軸から外へ見て、相手より手前へ
                X, c = skin(rig, W, V, D, P), skin(rig, W, C, D, P); d = X - c; l = np.maximum(np.linalg.norm(d, axis=1), 1e-4); t = tree_of(parts, D, P); z, i = t.ray(c, d / l[:, None], 1.); hit = np.isfinite(z) & (z < l + GAP); L = np.where(hit, (z - GAP) / l, 1.); hot = np.isfinite(z) & ((t.normal(np.maximum(i, 0)) * d).sum(1) > 0); L = np.where(hot, 0, L)      # 軸が相手の中：腕の太さまで
                E = np.maximum(E, (1 - np.maximum(L, low)) / w)
            E = 1 - spread(np.maximum(1 - E, low).reshape(n, m), low.reshape(n, m), 30).ravel(); d = (np.r_[C, C] - p.V) * np.r_[E, E][:, None]       # 表も裏も軸へ向けて同じ割合。順が入れ替わらない
            if np.abs(d).max() > 1e-4: p.keys[key] = d
            give(rig, key, p, use, *((base.landmarks["head_center"], True, -1.45, 1.5, core, [hair], "Head", LEAST) if key.startswith(UP) else (None, False, None, None, None, waist, "Pelvis", TUCK)), stay if key.startswith(UP) else soft)


def give(rig, key, sleeve, use, C, ball, lo, hi, core, parts, bone, least, stay):
    """袖を縮めても残る重なりの分だけ、相手（髪・腰の布）が内側へ縮む"""
    parts = [q for q in parts if q is not None]
    if not parts: return
    b = rig.i[bone]
    if not ball: z = np.concatenate([q.V[stay(q) > .5, 2] for q in parts]); top = parts[0].V; lo, hi = max(z.min(), top[:, 2].min() - .07), min(z.max(), top[:, 2].max() + .06); C = [(top[:, 0].min() + top[:, 0].max()) / 2, 0., 0.]
    g = Round(C, ball, lo, hi); V, T, o = [], [], 0
    for q in parts: V.append(q.V); T.append(q.T[stay(q)[q.T].min(1) > .5] + o); o += len(q.V)
    outer = g.out(Tree(np.concatenate(V), np.concatenate(T)), .6); inner = np.where(outer > 0, g.out(core, .6) + SCALP, 0) if core is not None else .80 * outer; inner = np.minimum(puff(inner.reshape(g.shape), 3 if ball else 0).ravel(), outer); S = np.ones(len(outer))
    for D, P, w in use:
        X = skin(rig, sleeve.W, sleeve.V + sleeve.keys.get(key, 0) * w, D, P); X = (X - P[b]) @ D[b] + rig.H[b]        # 相手の骨から見た袖の位置
        z, _ = Tree(X, sleeve.T).ray(g.O + g.d * (inner * .9)[:, None], g.d, .5); f = inner * .9 + z; hit = np.isfinite(z) & (f < outer + GAP) & (outer > inner + 1e-4); s = np.where(hit, (f - GAP - inner) / np.maximum(outer - inner, 1e-4), 1.); S = np.minimum(S, 1 - (1 - np.clip(s, 0, 1)) / w)
    S = np.maximum(S, least).reshape(g.shape); q = np.pad(S, ((1, 1), (0, 0)), "wrap"); S0 = S; S = S.T
    for _ in range(SPREAD): S = spread(S, 0 * S + least, 1)
    S = S.T
    if S0.min() > .999: return
    still = np.ones(g.shape)      # 揺れる骨で動く方向では縮めない。割合は点でなく方向で決める（同じ場所の房が別々に動くと、重なりの順が崩れる）
    for q in parts:
        u, v, _ = g.of(q.V); k = (v >= lo) & (v <= hi) if ball else np.zeros(len(u), bool); i, j = ((u[k] + np.pi) / (2 * np.pi) * g.shape[0]).astype(int) % g.shape[0], ((v[k] - lo) / (hi - lo) * (g.shape[1] - 1)).round().astype(int); np.minimum.at(still, (i, j), stay(q)[k])
    still = 1 - puff(1 - still, STILL); S = 1 - (1 - S) * still; inner = inner.reshape(g.shape)
    for q in parts:
        u, v, r = g.of(q.V); R, s = g.at(inner, u, v), g.at(S, u, v); d = np.minimum(0, (r - R) * (s - 1)) * (r > R); edge = 1. if ball else ss(lo - 1e-6, lo + .012, q.V[:, 2]) * (1 - ss(hi - .012, hi, q.V[:, 2])); O, n = g.rays(u, v); D = n * (d * edge * (1. if ball else np.minimum(1, 2 * stay(q))))[:, None]
        if np.abs(D).max() > 1e-4: q.keys[key] = q.keys.get(key, 0) + D
