# Copyright (c) 2026 Lida
"""衣装。体の面を測って、体に沿う写し・筒・ひだを作る。寸法はすべて型紙の座標（wear_pattern.py の DUMMY の上の値）。
build(base, k_outfit) → 足した部品の名前の一覧（type が none なら空）"""
import math
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree
from ..core.base import INNER
from ..core.geom import *
from .wear_parts import shell, shell_part, solid, cut, sew, rim, join, ribbon, drop_flat
from .hair import ARM
from .wear_pattern import Fitting, body_map
TIP = .80                # 折り襟の前の先が、胸に付いて行く割合（残りは襟）。前は幅が狭く、全部を胸に付けると首を回したとき引き伸ばされる
SKIRT = 18              # スカートの骨の列
FINGER = ("Thumb", "Index", "Middle", "Ring", "Little", "Hand")


def hips(base):
    """体が分かれた素体の、腰の肌と短いパンツの部品名。1枚の肌の素体では無い。base.json の hip_skin・underwear で変えられる"""
    return base.info.get("hip_skin", "Body_HipsSkin"), base.info.get("underwear", "Elyse_InnerShorts")


class Body:
    """素体の体の面（同じ位置の点は1つにまとめる）と、測るための光線"""
    def __init__(s, base):
        f = base.face; g = weld(f.V, 1e-5); _, i = np.unique(g, return_index=True); s.P = f.V[i]; s.names = [n for n, w in f.W.items() if w.max() > 0]; W = np.array([f.W[n] for n in s.names]).T; s.W = np.zeros((len(i), len(s.names))); np.add.at(s.W, g, W); s.W /= np.maximum(s.W.sum(1, keepdims=True), 1e-9)
        s.keys = {k: d[i] for k, d in f.keys.items() if k.startswith("Pose.") and np.abs(d).max() > 1e-6}      # 股・ひざなどを曲げたときの肌の補正（素体の単位）
        T = g[f.T]; c = s.P[T].mean(1); mn = np.array([m.name.startswith(INNER) for m in f.mats])[f.mat]; k = (c[:, 2] < base.landmarks["chin"][2] + .0054) & ~mn & (T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2]); s.T = T[k]; s.N = normals(s.P, s.T); s.arm = s.W[:, [n.startswith(ARM) for n in s.names]].sum(1)
        V, F, n = [s.P], [s.T[s.arm[s.T].max(1) < .5]], len(s.P)
        for q in hips(base):
            if q in base.parts: p = base.parts[q]; V.append(p.V); F.append(p.T + n); n += len(p.V)
        s.trunk = Tree(np.concatenate(V), np.concatenate(F)); s.arms = Tree(s.P, s.T[s.arm[s.T].min(1) > .3]); u = np.unique(s.T); s.kd = cKDTree(s.P[u]); s.ku = u; s.rig = base.rig

    def radii(s, tree, O, X, Y, cols, far=.35):
        """軸の点 O[i] のまわりを、面 (X[i],Y[i]) の中で外から測る。無い所は上下から補う。戻り値 (角度, 半径 (行,列))"""
        th = np.linspace(0, 2 * np.pi, cols, endpoint=False); d = X[:, None] * np.cos(th)[None, :, None] + Y[:, None] * np.sin(th)[None, :, None]; h, _ = tree.ray(O[:, None] + d * far, -d, far); R = np.where(np.isfinite(h), far - h, np.nan); y = np.arange(len(O))
        for j in range(cols):
            k = np.isfinite(R[:, j])
            if k.any(): R[:, j] = np.interp(y, y[k], R[k, j])
        return th, np.where(np.isfinite(R), R, np.nanmean(R) if np.isfinite(R).any() else .05)
    def flat(s, x, zs): n = len(zs); O = np.zeros((n, 3)); O[:, 0], O[:, 2] = x, zs; return O, np.tile([1., 0, 0], (n, 1)), np.tile([0, 1., 0], (n, 1))
    def transfer(s, V, k=8, drop=()):
        k = min(k, len(s.ku))
        d, i = s.kd.query(V, k); w = 1 / (d + 1e-4) ** 2; w /= w.sum(1, keepdims=True); W = np.einsum("vk,vkb->vb", w, s.W[s.ku[i]]) if k > 1 else s.W[s.ku[i]]; return {n: W[:, a] for a, n in enumerate(s.names) if W[:, a].max() > 1e-3 and not n.startswith(tuple(drop) or ("\0",))}

    def torso(s, V, W, wide=.055):
        """胴に重なる布の重み：胴着の上の縁より下は胴着と同じ、上へ wide かけて体の重み W へ移る"""
        a = np.arctan2(V[:, 1], V[:, 0] - .055); m = ss(0, wide, V[:, 2] - 1.128 - bodice_edge(a)); T = {k: w * (1 - m) for k, w in chain_weights(BODICE[0], V[:, 2], BODICE[1]).items()}
        for k, w in W.items(): T[k] = T.get(k, 0) + w * m
        return T

    def copy(s, name, pieces, off, mats, depth=None, pose=()):
        """体の面を写して外へ off 浮かせる。pieces: [([切る値の関数…], 材質番号)]。縁は内へ折り込む。重みは体のまま。pose: 肌の補正のうち、同じだけ掛ける名前の頭"""
        ks = [k for k in s.keys if pose and k.startswith(tuple(pose))]; nw = len(s.names); A = np.concatenate([s.W, *(s.keys[k] for k in ks), s.N], 1); out, mi = [], []
        for fs, m in pieces:
            v, t, a = s.P, s.T, A
            for f in fs:
                if len(t): v, t, a = cut(v, t, a, f(v))
            if len(t): out.append((v, t, a)); mi.append(m)
        V, T, a, k = sew(out); N = unit(a[:, -3:]); o = off(V) if callable(off) else np.full(len(V), off); y = V[:, 1]; V = V + N * o[:, None]; past = (y * V[:, 1] < 0) & (np.abs(y) > 1e-5); V[past, 1] = np.copysign(5e-5, y[past])      # 胸の谷のような狭い所で、左右の布が真ん中を越えてすれ違わない
        V, T, a, k, _ = rim(V, T, a, k, N, (depth or off if not callable(off) else depth) + .0012); T, k = drop_flat(V, T, k); W = np.maximum(a[:, :nw], 0); W /= np.maximum(W.sum(1, keepdims=True), 1e-9)
        return Part(name, V, T, list(mats), np.array(mi)[k], W={n: W[:, i] for i, n in enumerate(s.names) if W[:, i].max() > 1e-3}, keys={q: a[:, nw + 3 * i:nw + 3 * i + 3] for i, q in enumerate(ks) if np.abs(a[:, nw + 3 * i:nw + 3 * i + 3]).max() > 1e-6})


BODICE = ["UpperChest", "Chest", "Spine", "Pelvis"], [1.150, 1.085, 1.012, .966]        # 胴着の骨と、その高さ


def bodice_edge(a):
    """胴着の上の縁の高さ（z 1.128 から）。前の中央がとがる"""
    c = np.cos(a); return -.016 * np.maximum(0, c) ** 2 + .012 * np.exp(-(np.sin(a) / .22) ** 2) * (c > 0) + .006 * np.sin(a) ** 2


def level_rows(W, r):
    """重みを行ごとの平均にそろえる（帯が場所ごとに別々に動かない）"""
    n = np.bincount(r); return {k: (np.bincount(r, w) / n)[r] for k, w in W.items()}


def calm(W, k=.4):
    """胸の布：首の骨に付く分を k 倍にして、残りを胸の骨へ"""
    W = dict(W); n = W.get("Neck", 0) + W.get("Head", 0)
    for b in ("Neck", "Head"): W.pop(b, None)
    W["Neck"] = n * k; W["UpperChest"] = W.get("UpperChest", 0) + n * (1 - k); return {a: w for a, w in W.items() if np.max(w) > 0}


def even(p, steep=60., rounds=40):
    """重みが急に変わる所だけを、面のつながりでならす。steep: 1 m あたりの重みの変わり方（60 なら 5 mm で 0.3）。
    肩の骨の重みが首元で急に立ち上がる体（エリース）を写すと、腕を上げたとき、短い辺が3倍に伸びた。なだらかな体では何もしない"""
    g = weld(p.V, 1e-5); _, i = np.unique(g, return_index=True); t = g[p.T]; E = np.unique(np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1), axis=0); E = E[E[:, 0] != E[:, 1]]; names = list(p.W); W = np.stack([p.W[n] for n in names], 1)[i]; L = np.linalg.norm(p.V[i][E[:, 0]] - p.V[i][E[:, 1]], axis=1); n = len(W); done = np.zeros(n, bool)
    for _ in range(rounds):
        hot = np.abs(W[E[:, 0]] - W[E[:, 1]]).max(1) > steep * np.maximum(L, .002)
        if not hot.any(): break
        m = np.zeros(n, bool); m[E[hot]] = True; m[E[m[E].any(1)]] = True; S, c = np.zeros_like(W), np.zeros(n)      # 急な辺の端と、その隣
        for a, b in (E.T, E[:, ::-1].T): np.add.at(S, a, W[b]); np.add.at(c, a, 1.)
        W[m] = .5 * W[m] + .5 * S[m] / c[m, None]; done |= m
    if done.any():
        k = np.argsort(-W, 1)[:, 4:]; np.put_along_axis(W, k, np.where(done[:, None], 0, np.take_along_axis(W, k, 1)), 1); W[done] /= W[done].sum(1, keepdims=True); W = W[g]; p.W = {q: np.where(done[g], W[:, j], p.W[q]) for j, q in enumerate(names)}
    return p


def middle(W):
    """体のまん中の帯：左右の骨に付く分を胸へまとめる（同じ重みが左右に並ぶと、1点4本に収まらない）"""
    o = {k: w for k, w in W.items() if not k.endswith((".L", ".R"))}; o["UpperChest"] = o.get("UpperChest", 0) + sum(w for k, w in W.items() if k.endswith((".L", ".R"))); return o


def smooth_rows(R, n):
    for _ in range(n): R[1:-1] = (R[:-2] + 2 * R[1:-1] + R[2:]) / 4
    return R


def tube(name, P, th, mats, mi, W=None, center=None, col=None, level=False):
    """点の並び (行,列,3) → 厚みのある筒の部品（Part.quads を保持）。mi: 行の間ごとの材質番号。W(点) → 重み"""
    return shell_part(name, P, th, mats, mi=mi, closed=True, center=center, level=level, W=W, col=col)


def rope(path, r, seg=8):
    """閉じた輪の中心線 → 丸ひもの (点, 面)"""
    t = unit(np.roll(path, -1, 0) - np.roll(path, 1, 0)); c = path.mean(0); x = path - c; x = unit(x - (x * t).sum(1)[:, None] * t); y = np.cross(t, x); a = np.linspace(0, 2 * np.pi, seg, endpoint=False); V = (path[:, None] + r * (x[:, None] * np.cos(a)[None, :, None] + y[:, None] * np.sin(a)[None, :, None])).reshape(-1, 3); n = len(path); i, j = np.meshgrid(np.arange(n), np.arange(seg), indexing="ij"); k, l = (i + 1) % n, (j + 1) % seg; return V, np.stack([i * seg + j, k * seg + j, k * seg + l, i * seg + l], -1).reshape(-1, 4)


def _flip_quads(q):
    """四角面・混在面の向きを反転する（tris の対角線 [0,2] を保ったまま三角反転と一致させる）"""
    if q is None: return None
    if isinstance(q, np.ndarray) and q.ndim == 2 and q.shape[1] == 4:
        out = q.copy(); isq = out[:, 3] >= 0
        out[isq] = out[isq][:, [0, 3, 2, 1]]
        out[~isq, :3] = out[~isq, :3][:, [0, 2, 1]]
        return out
    return [[int(f[0])] + [int(x) for x in reversed(f[1:])] if len(f) >= 3 else list(f) for f in q]


def ropes(name, items, mat, W):
    """items: [(中心線, 半径)]"""
    p = join(name, [(*rope(a, r), 0) for a, r in items], [mat]); V = p.V; a, b, c = (V[p.T[:, i]] for i in range(3))
    if (a * np.cross(b, c)).sum() <= 0:
        p.T = p.T[:, ::-1]
        p.quads = _flip_quads(p.quads)
    p.W = W(V); return p


def strip(base):
    """胴着に隠れる腰の切れ端（素体を作ったときの残り）を外す。点は残し、面だけ外す"""
    if hips(base)[0] not in base.parts: return
    for n, lo, hi in ((base.face.name, .90, 1.075), (hips(base)[0], .962, 1.2)):
        p = base.parts.get(n)
        if p is not None: z = p.V[p.T][:, :, 2].mean(1); k = ~((z > lo) & (z < hi)); p.T, p.mat = p.T[k], p.mat[k]


def build(base, k):
    if k["type"] == "none": return []
    if k["type"] == "gown": from . import gown; return gown.build(base, dict(main=k["gown_main"], sub=k["gown_sub"], hem=k["gown_hem"], accent=k["gown_silver"], gem=k["gown_gem"], heel=k["gown_heel"], seed=k["gown_seed"], skirt_flare=k["skirt_flare"]))
    base.bare = base.face.T.copy(), base.face.mat.copy()       # 隠れる肌を外す前の面。髪が体の外側を測るのに使う
    m = body_map(base); foot = base.rig.H[base.rig.i["Foot.L"]]; at = lambda x, y=.060: m.back([x, y, 0.])
    base.sole = dict(heel=at(-.0235)[0] - foot[0], ball=at(.096)[0] - foot[0], tip=at(.1615)[0] - foot[0], half=(at(.096, .1055)[1] - at(.096, .0145)[1]) / 2, floor=float(at(.06)[2]))       # 足首から見た靴底（素体の単位）
    with Fitting(base, m) as f: new = tailor(f, k)
    if (n := hips(base)[1]) in base.parts: reach(base, n)      # もとの部品の形は、型紙の素体では変えられない
    if k["sleeve"] == "none": follow_arm(base)
    if k["sleeve"] == "short": follow_cuff(base); new = [n for n in new if not n.startswith("Halo_CuffTrim")]      # 縁取りは、帯と同じ動きをここで持つ
    return new


def follow_arm(base):
    """袖なしの袖ぐりを、わきの肌と一緒に動かす（動かさないと、腕を下ろした時に肌が縁取りの前へ出る）。
    標準の素体は、腕の補正で首の端が0.5 mm動く。character.pose_regions は頭に付く点が動く補正を外すので、そこで外れる分だけを写す。
    袖のある服にも写すと、襟とブラウスが交わる"""
    from .character import follow_regions, pose_regions
    f = base.face; head = f.W.get("Head", np.zeros(len(f.V))); have = pose_regions(f, .02); more = {}
    for q, d in f.keys.items():
        if not q.startswith("Pose.arm_") or q in have: continue
        s = np.linalg.norm(d, axis=1); m = s > 1e-6
        if m.any() and (s * head).sum() < .5 * s.sum(): more[q] = (d, f.V[m].min(0) - .02, f.V[m].max(0) + .02)      # 動きの大半が頭でない物
    for n in ("Halo_Blouse", "Halo_Suit"):
        if n not in base.parts: continue
        p = base.parts[n]; follow_regions(base, [n], base.bare[0], .02, more)
        for q in more:
            if q in p.keys: p.keys[q] = p.keys[q] * p.hole[:, None]


def follow_cuff(base):
    """半袖の袖口（帯と縁取り）を、中の二の腕と一緒に動かす。ひじを曲げると補正で二の腕の裏が最大5 mm ふくらみ、動かない帯から肌が出る。
    写すのは一周に2山までの大きな形だけ。ふくらんだ袖へは、帯の手前で 0 にする（肩まで写すと袖が破れる）"""
    f, r = base.face, base.rig; keys = {q: d for q, d in f.keys.items() if q.startswith(("Pose.arm_", "Pose.elbow"))}; tree = Tree(f.V, base.bare[0]); th = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    wave = lambda a: np.stack([1 + 0 * a, np.cos(a), np.sin(a), np.cos(2 * a), np.sin(2 * a)], 1)
    for sd in "LR":
        band = [base.parts[n] for n in (f"Halo_Sleeve{sd}", f"Halo_CuffTrim{sd}")]; o, h = r.H[r.i[f"UpperArm.{sd}"]], r.H[r.i[f"Hand.{sd}"]]; u = h - o; L = np.linalg.norm(u); u = u / L; x = unit(np.array([1., 0, 0]) - u[0] * u); y = np.cross(u, x)
        t = (band[1].V - o) @ u; lo, hi = t.min(), t.max(); ts = np.linspace(lo, hi, 5); e = band[1].V[np.abs(t - hi) < .012 * L]; mid = o + np.outer(ts, u) + (e.mean(0) - o - ((e.mean(0) - o) @ u) * u); rad = np.linalg.norm(e - mid[-1] - np.outer((e - mid[-1]) @ u, u), axis=1).mean()      # 帯の輪の中心と半径
        X = mid[:, None] + rad * (np.cos(th)[:, None] * x + np.sin(th)[:, None] * y); X, at = tree.near(X.reshape(-1, 3)); q3 = base.bare[0][at]; A, B, C = (f.V[q3[:, i]] for i in range(3)); N = np.cross(B - A, C - A); s = np.maximum((N * N).sum(1), 1e-18); b1 = (np.cross(A - C, X - C) * N).sum(1) / s; b2 = (np.cross(B - A, X - A) * N).sum(1) / s; w = np.clip(np.stack([1 - b1 - b2, b1, b2], 1), 0, 1); w /= w.sum(1)[:, None]
        for n, d in keys.items():
            c = np.einsum("kc,rcx->rkx", wave(th).T * np.array([1, 2, 2, 2, 2])[:, None] / len(th), (d[q3] * w[..., None]).sum(1).reshape(len(ts), len(th), 3))
            if np.abs(c).max() < 1e-4: continue
            for p in band:
                t = (p.V - o) @ u; g = p.V - np.stack([np.interp(t, ts, mid[:, i]) for i in range(3)], 1); D = np.einsum("vk,kxv->vx", wave(np.arctan2(g @ y, g @ x)), np.stack([[np.interp(t, ts, c[:, a, i]) for i in range(3)] for a in range(5)])); D *= ss(lo - .06 * L, lo, t)[:, None]
                if np.abs(D).max() > 1e-6: p.keys[n] = p.keys.get(n, 0) + D


def tailor(base, k):
    """型紙の座標に写した素体の上で仕立てる"""
    before = set(base.parts); strip(base); b = Body(base); mt = {n: Material(f"Halo {n}", tuple(lin(k[n])), "metal" if n == "accent" else "cloth", ink=.8, vcol=n in ("main", "sub"), rim=.05 if n == "sub" else None) for n in ("main", "sub", "accent", "sock_color", "boot_color")}; dressy = k["type"] == "dress"; rig = base.rig
    waist = bodice(base, b, k, mt, dressy)
    if dressy: skirt(base, b, k, mt, waist)
    top(base, b, k, mt, dressy)
    for sd, sg in (("L", 1), ("R", -1)):
        if k["sleeve"] != "none": sleeve(base, b, k, mt, sd, sg, dressy)
        boot(base, b, k, mt, sd, sg)
    if k["socks"] != "none": socks(base, b, k, mt)
    collar(base, b, k, mt, dressy); hide(base, b, k)
    new = [n for n in base.parts if n not in before]
    for n in new:   # 頂点色を使う材質は、色の無い部品では白
        p = base.parts[n]
        if p.col is None: p.col = np.ones((len(p.V), 3))
    return [n for n in new if not n.startswith("Halo_Boot")]      # 体の姿勢の補正を写す布。靴は固いので写さず、自分の補正を持つ（boot_keys）


def boot_top(k): return .315 if k["boots"] == "short" else .505


def hide(base, b, k):
    """布と靴に完全に隠れる胴・腕・足の肌は描かない（面だけ外す）。首・袖ぐり・袖口の内側は 1.5cm 残す"""
    f = base.face; c = f.V[f.T].mean(1); y = np.abs(c[:, 1]); mn = np.array([m.name.startswith(INNER) for m in f.mats])[f.mat]; end = {"none": .108, "long": .468}.get(k["sleeve"], .235); arm = np.asarray(sum((w for n, w in f.W.items() if n.startswith(ARM)), np.zeros(len(f.V))))[f.T].mean(1)
    low = .90 if hips(base)[1] in base.parts or "Halo_Briefs" not in base.parts else .826; r = np.hypot((c[:, 0] - .036) * np.where(c[:, 0] > .036, 1.6, 1.), y); m = (c[:, 2] > low) & (c[:, 2] < np.where((y > .085) & (k["sleeve"] != "none"), 1.30, np.where(r > .064, 1.262, np.where(r > .041, 1.243, 1.230)))) & ((armhole(b, c, end) > 0 if k["sleeve"] == "none" else y < end) | (c[:, 2] < 1.150) & (y < .20)) & ~mn & ((y < .20) | (arm > .5)) | (c[:, 2] < boot_top(k) - .02); f.T, f.mat = f.T[~m], f.mat[~m]


def armhole(b, v, a=.128):
    """袖なしの袖ぐり。正の側が胴。わきより下は、線の外へ出る脇腹も胴として残す（下がった手は入れない）（胸の厚い体で、袖ぐりが胴着まで縦に切れていた）"""
    if not hasattr(b, "armpit"):
        x = np.linspace(-.03, .12, 31); o = np.array([[u, sg * v, .9] for u in x for v in (.155, .165, .175) for sg in (1, -1)]); d, _ = b.arms.ray(o, np.tile([0., 0, 1], (len(o), 1)), .6); d = d[np.isfinite(d)]; b.armpit = .9 + float(d.min()) - .014 if len(d) else 0.      # 腕の下の面の高さから
    side, under = a - np.abs(v[:, 1]) - .25 * np.maximum(0, 1.215 - v[:, 2]), np.minimum(b.armpit - v[:, 2], a + .03 - np.abs(v[:, 1])); r = .003; return r * np.logaddexp(side / r, under / r)


def top(base, b, k, mt, dressy):
    """ブラウス・胴の布：体の面の写し。袖ぐり・首まわりはまっすぐ切る"""
    sl = k["sleeve"] != "none"; a = .150 if sl else .128; zt = 1.243
    arm = (lambda v: a - np.abs(v[:, 1])) if sl else (lambda v: armhole(b, v, a)); neck = lambda v: np.maximum(zt - v[:, 2], np.minimum(np.hypot((v[:, 0] - .036) * np.where(v[:, 0] > .036, 1.6, 1.), v[:, 1]) - .050, 1.262 - v[:, 2])); low = lambda v: v[:, 2] - 1.112 - bodice_edge(np.arctan2(v[:, 1], v[:, 0] - .055)); base_ = [low, neck, arm]; mats = [mt["sub" if dressy else "main"], mt["accent"]]
    if sl: pcs = [(base_, 0)]
    else: e = lambda v: arm(v) - .007; pcs = [(base_ + [e], 0), (base_ + [lambda v: -e(v)], 1)]
    def bare(v): h = v[:, 2] - 1.128 - bodice_edge(np.arctan2(v[:, 1], v[:, 0] - .055)); return (.0032 if dressy else .0026) + .0030 * ss(.012, .024, h) * (1 - ss(.045, .065, h)) * ss(.06, .09, np.abs(v[:, 1]))      # 袖なし：わきの下は、腕に引かれる肌が動きの小さい布を抜けないよう少し浮かせる
    p = b.copy("Halo_Blouse" if dressy else "Halo_Suit", pcs, bare if not sl else (lambda v: .0032 - .0016 * ss(.122, .148, np.abs(v[:, 1]))) if dressy else .0026, mats, .0032); p = whole(p); z = p.V[:, 2]       # 袖の中へ入る縁は薄く、体に近く
    z = p.V[:, 2]; x = p.V[:, 0]; under = np.exp(-((z - 1.118) / .016) ** 2) * ss(.06, .12, x) * .16; p.col = np.repeat((1 - under)[:, None], 3, 1); far = sl * ss(.07, .11, np.hypot(p.V[:, 0] - .036, p.V[:, 1])); p.W = {q: w * (1 - far) if q in ("Neck", "Head") else w for q, w in p.W.items()}; t = np.maximum(sum(p.W.values()), 1e-6); p.W = {q: w / t for q, w in p.W.items()}      # 肩先まで首に付かない。袖なしは、見えている肩の肌と同じ重みのまま
    p.W = b.torso(p.V, calm(p.W), .055 if sl else .050); p = even(p) if sl else p; p.hole = None if sl else (1 - ss(.02, .05, armhole(b, p.V))) * ss(.012, .036, p.V[:, 2] - 1.128 - bodice_edge(np.arctan2(p.V[:, 1], p.V[:, 0] - .055))); base.add(p)      # hole: 袖ぐりの縁で1。襟元と胴着の境は、相手が動かないので0（腕の補正を写す割合）
    if dressy:   # 前立てとボタン
        zs = np.linspace(1.238, 1.128, 24); y = np.linspace(-.0062, .0062, 5); Y, Z = np.meshgrid(y, zs); O = np.stack([0 * Y + .45, Y, Z], -1); d, _ = b.trunk.ray(O, [-1., 0, 0], .6); X = .45 - np.where(np.isfinite(d), d, np.nan); X = np.nanmax(X, 1) if np.isfinite(X).any() else None
        if X is not None and np.isfinite(X).all():
            for _ in range(4): X[1:-1] = np.maximum(X[1:-1], (X[:-2] + 2 * X[1:-1] + X[2:]) / 4)
            P = np.stack([np.repeat(X[:, None] + .0052, 5, 1) - .0012 * (np.abs(y) > .005), Y, Z], -1); v0, f0, r0, *_ = shell(P, .0024, False); items = [(v0, f0, 0)]; t, u = np.linspace(0, 2 * np.pi, 10, endpoint=False), np.array([.02, .5, .9, 1.25, 1.57])
            for zz in (1.196, 1.168, 1.142): c = np.array([0, 0, zz]); B = c + np.stack([.0022 * np.cos(u)[:, None] * np.ones(10), .0040 * np.sin(u)[:, None] * np.cos(t), .0040 * np.sin(u)[:, None] * np.sin(t)], -1); B[..., 0] += np.interp(-B[..., 2], -zs, X) + .0070; items.append((*solid(B), 1))       # 前立ての傾きに沿わせる
            q = join("Halo_Placket", items, [mt["sub"], mt["accent"]]); c = q.V.copy(); c[:, 1] = 0; w = b.torso(c, middle(b.transfer(c, 24))); w0 = level_rows({k: x[:len(v0)] for k, x in w.items()}, r0); zr = zs[::-1]; q.W = {k: np.interp(q.V[:, 2], zr, x[:len(zs) * 5:5][::-1]) for k, x in w0.items()}; q.rows = zs; base.add(q)


def bodice(base, b, k, mt, dressy):
    """胴着：腰の抜けを覆う。上の縁は胸の下を通り、中央がとがる。戻り値はスカートの付け根の半径"""
    C, n = 96, 34; low = .957 if dressy else .952; zs = np.linspace(1.128, low, n); ze = np.r_[zs, np.linspace(low - .006, .86, 14)]; O, X, Y = b.flat(.055, ze); th, R = b.radii(b.trunk, O, X, Y, C); need = R[:n].copy(); R = R[:n]; O = O[:n]; u = np.linspace(0, 1, n)
    R = smooth_ring(R, 3); cap = R[np.argmin(abs(zs - 1.075))]; bust = ss(1.088, 1.120, zs)[:, None]; R = R * (1 - bust) + np.minimum(R, cap + .050) * bust       # 胸の先までは持ち上げない
    R = smooth_rows(R, 10); pinch = 1 - .105 * np.exp(-((zs - 1.040) / .036) ** 2); ok = (zs < .966) | (zs > 1.09); R = R * pinch[:, None]; R = np.where(ok[:, None], np.maximum(R, smooth_ring(need, 1)), R); R = smooth_rows(smooth_ring(R, 2), 3) + .0068
    edge = bodice_edge(th); lowedge = 0 * th; Z = zs[:, None] + edge * (1 - u[:, None]) ** 2.5 + lowedge * u[:, None] ** 4
    R2 = np.stack([np.interp(-Z[:, j], -zs, R[:, j]) for j in range(C)], 1); P = np.stack([.055 + R2 * np.cos(th), R2 * np.sin(th), Z], -1); seam = sum(np.exp(-((np.angle(np.exp(1j * (th - a)))) / .045) ** 2) for a in np.radians([28, -28, 62, -62, 118, -118, 152, -152])); col = (1 - .22 * seam)[None] * (1 - .10 * np.exp(-((zs - 1.045) / .03) ** 2))[:, None]
    W = lambda V: b.torso(V, b.transfer(V, 24)); mats = [mt["main"], mt["accent"]]; base.add(tube("Halo_Bodice", P, .0022, mats, [0] * (n - 1), W, O, col)); loop = lambda i: P[i]; base.add(ropes("Halo_BodiceTrim", [(loop(0) + np.c_[np.cos(th), np.sin(th), 0 * th] * .0010, .0024)], mt["accent"], W))
    if dressy:   # 前の編み上げ
        items = []; zz = np.linspace(1.092, .998, 7)
        for a, c in zip(zz[:-1], zz[1:]):
            for sg in (1, -1): t = np.linspace(0, 1, 7); y = sg * .013 * (1 - 2 * t); z = a + (c - a) * t; i = np.arctan2(y, .1) % (2 * np.pi); r = np.array([np.interp(q, np.r_[th, 2 * np.pi], np.r_[l, l[0]]) for q, l in zip(i, np.stack([[np.interp(-v, -zs, R[:, j]) for j in range(C)] for v in z]))]); c_ = np.stack([.055 + r * np.cos(i) + .0016 + (.0030 if sg > 0 else 0), y, z], 1); w = np.array([-.0014, 0, .0014]); items.append((*shell(c_[:, None] + np.array([0, .5, .86])[None, None] * w[None, :, None], .0014, False)[:2], 0))
        q = join("Halo_Lacing", items, [mt["accent"]]); q.W = W(q.V); base.add(q)
    briefs(base, b, mt, dressy)
    at = lambda z: np.array([np.interp(-z, -zs, R[:, j]) for j in range(C)]); return th, at(.962) - .0035, at


def rim_ids(V, T):
    """(同じ場所の点をまとめた番号, 開いた縁にある番号)"""
    g = weld(V, 1e-5); t = g[T]; t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]; E, c = np.unique(np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1), axis=0, return_counts=True); return g, np.unique(E[c == 1])


def whole(p, least=.05):
    """体の面を写した布から、離れ小島を外す。首の前のふくらみのように、切る線の外へ少しだけ残った面が、布から浮いた欠片になる。least: いちばん大きい塊の面の数に対する割合"""
    g = weld(p.V, 1e-5); t = g[p.T]; c = components(int(g.max()) + 1, t)[t[:, 0]]; k = np.bincount(c); keep = k[c] >= least * k.max(); p.T, p.mat = p.T[keep], p.mat[keep]; return p


def reach(base, name, over=.0015, near=.012, soft=.025):
    """短いパンツの裾を、肌の切り口より over 下まで下げる。届いていないと、肌と布の間から体の中が見える（エリースの素体で、まわりの半分ほどに高さ約2mmのすき間があった）。上へ soft かけて0へ戻す"""
    p, f = base.parts[name], base.face; g, r = rim_ids(p.V, p.T); _, i = np.unique(g, return_index=True); H = p.V[i[r]]; h, q = rim_ids(f.V, f.T); _, j = np.unique(h, return_index=True); S = f.V[j[q]]
    if not len(H) or not len(S): return
    d, k = cKDTree(S).query(H); H, S, d = H[d < near], S[k[d < near]], d[d < near]
    if not len(H): return
    drop = np.maximum(0, H[:, 2] - S[:, 2] + over)
    if drop.max() < .0002: return      # もう届いている
    e, k = cKDTree(H[:, :2]).query(p.V[:, :2], 4); w = 1 / (e + 1e-4) ** 2; w /= w.sum(1, keepdims=True); z = p.V[:, 2] - (H[k, 2] * w).sum(1); down = (drop[k] * w).sum(1) * (1 - ss(0, soft, z)); p.V = p.V - down[:, None] * [0, 0, 1.]


def briefs(base, b, mt, dressy):
    """腰の下：bodysuit は素体の短いパンツと腰の肌を1枚で覆う。dress は短いパンツを残し、その上端から腰帯の中までを同じ色の布でつなぐ。どちらも腰の肌は外す"""
    skin, name = hips(base); p = base.parts.get(name); under = Material("Halo Under", (.076, .054, .072), "cloth", ink=.6) if dressy else mt["main"]
    C, n = 72, 16; lo = .903 if dressy else .872; zs = np.linspace(.968, lo, n); O, X, Y = b.flat(.070, zs); th, R = b.radii(b.trunk, O, X, Y, C); R = smooth_rows(smooth_ring(R, 2), 3) + np.interp(zs, [lo, lo + .028, .968], [.0012, .0040, .0032])[:, None]; P = np.stack([.070 + R * np.cos(th), R * np.sin(th), np.repeat(zs[:, None], C, 1)], -1)
    if p is None: q = base.add(b.copy("Halo_Briefs", [([lambda v: v[:, 2] - .806, lambda v: .945 - v[:, 2]], 0)], .0022, [under], pose=("Pose.hip", "Pose.knee")))     # 1枚の肌の素体：体の面から短いパンツを写す
    else:
        g = weld(p.V, 1e-5); _, i = np.unique(g, return_index=True); V = p.V[i]; T = g[p.T]; T = T[(T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2])]; N = normals(V, T); q = Part("Halo_Briefs", V + N * .0030, T, [mt["main"]], W={n_: w[i] for n_, w in p.W.items()}); q.T, = drop_flat(q.V, q.T)
        if not dressy: base.add(q)
    tr = cKDTree(q.V)
    def hipw(V):   # 上は腰と背骨、下は下の布と同じ動き
        d, j = tr.query(V, min(24, len(q.V))); w = 1 / (d + 1e-3) ** 2; w /= w.sum(1, keepdims=True); m = (1 - ss(.880, .968, V[:, 2])) * (.7 if dressy else 1.); T = {k: v * (1 - m) for k, v in chain_weights(BODICE[0], V[:, 2], BODICE[1]).items()}
        for k, v in q.W.items(): T[k] = T.get(k, 0) + (v[j] * w).sum(1) * m
        return T
    base.add(tube("Halo_Hip", P, .002, [under], [0] * (n - 1), hipw, O))
    for x in (skin,) + (() if dressy else (name,)): base.parts.pop(x, None)   # すべて布の下。残すと脚を上げたとき布から出る


# 太ももを腰の高さまで上げても（跳躍・蹴り・しゃがみ）、布が脚・靴・腰帯へ入らないと3体型で確かめた範囲。外では何が起きるかを知らせる（tests/eng_skirt_range.py）
SKIRT_BEST = .34, .15        # 丈と広がりの、範囲の中心 m
SKIRT_LIMITS = (("スカート丈", "m", .26, .45, "腰帯の縁が布へ沈んだり、内布が靴下に触れたりすることがあります", "しゃがむと、裾や内布が靴や靴下に入ることがあります"),
                ("すその広がり", "m", .10, .24, "太ももを上げたとき、布の余りが足りず、ひだが裏返ることがあります", "太ももを上げたとき、内布が肌に触れることがあります"),
                ("ひだの数", "", 0, 36, "", "しゃがむと、内布が靴下に触れることがあります"))


def skirt_limits(length, flare, pleats):
    """確かめた範囲の外にある設計値の知らせ。形は作る。丈と広がりを両方変えるほど、使える幅は狭くなる"""
    o = []; far = 0.
    for i, ((name, unit_, lo, hi, small, big), v) in enumerate(zip(SKIRT_LIMITS, (length, flare, pleats))):
        if v < lo - 1e-6 or v > hi + 1e-6: o.append(f"{name} {v:g}{unit_} は、深く曲げる動きで確かめた範囲（{lo:g}〜{hi:g}{unit_}）の外です。{small if v < lo else big}")
        if i < 2: c = SKIRT_BEST[i]; far += math.sqrt(abs(v - c) / (c - lo if v < c else hi - c))
    if not o and far > 1 + 1e-6: o.append(f"スカート丈 {length:g}m と広がり {flare:g}m の組み合わせは、深く曲げる動きで確かめた範囲の外です。太ももを上げたとき、布が肌に触れたり、ひだが裏返ったりすることがあります。どちらかを {SKIRT_BEST[0]:g}m・{SKIRT_BEST[1]:g}m の側へ寄せてください")
    return o


def skirt(base, b, k, mt, waist):
    top_, L, flare = .966, k["skirt_length"], k["skirt_flare"]; n_p = int(round(k["pleats"])); th0, r_w, at = waist
    notes = getattr(base, "notes", None)
    if notes is not None: notes += skirt_limits(L, flare, n_p)
    if n_p: ph = np.array([0, .10, .30, .52, .74, .86, .93]); val = np.array([-1, -.72, -.22, .26, .74, 1., .55]); C = n_p * 7; th = (np.arange(n_p)[:, None] + ph).ravel() / n_p * 2 * np.pi; saw = np.tile(val, n_p)
    else: C = 120; th = np.linspace(0, 2 * np.pi, C, endpoint=False); saw = np.sin(th * 7) * .55 + .25 * np.sin(th * 11 + 1)
    wide = max(0., 1 - n_p / 60) if n_p else 1.; amp = min(.017, 2.2 / max(n_p, 8) * .16) * (.55 + .45 * min(1, L / .3))   # 数が多いほど浅く
    def layer(name, extra, fl, length, mats, trim, bright):
        t = np.unique(np.r_[0, .02, .05, np.linspace(.09, 1, 18), *([1 - (trim[0] + trim[1]) / length, 1 - trim[0] / length] if trim else [])]); n = len(t); zs = top_ - length * t; O, X, Y = b.flat(.055, zs); _, B = b.radii(b.trunk, O, X, Y, 48); B = smooth_ring(B, 2); B = np.stack([np.interp(th, np.linspace(0, 2 * np.pi, 49), np.r_[x, x[0]]) for x in B]); B = np.maximum.accumulate(B, 0) + (.016 * (zs < .50))[:, None]; rw = np.interp(th, np.r_[th0, 2 * np.pi], np.r_[r_w, r_w[0]]); u = t[:, None]
        a = amp * np.minimum(1, u * length / .10) ** .8 * (.45 + .55 * u); hip = fl * (1 - np.exp(-3.2 * u)) / (1 - math.exp(-3.2)) * .55 + fl * u * .45; R = np.maximum(rw + extra + hip, B + .009 + extra + a * 1.0); R = smooth_rows(R, 2); R = np.maximum(R, B + .007 + extra + a * 1.0) + a * saw; R[0] = rw + extra; dz = .010 * u * np.cos(th * 2)
        if not n_p: dz = dz + .006 * u * np.sin(th * 7)
        P = np.stack([.055 + R * np.cos(th), R * np.sin(th), zs[:, None] - dz], -1); shade = 1 - bright * (1 - ss(-1, .35, saw))[None] * np.minimum(1, .35 + u * 3) - .10 * np.exp(-(u * length / .03) ** 2); st = 1 - (trim[0] + trim[1]) / length if trim else 2; mi = [1 if trim and st - 1e-6 <= t[i] and t[i + 1] <= 1 - trim[0] / length + 1e-6 else 0 for i in range(n - 1)]
        def W(V):
            f = (np.arctan2(V[:, 1], V[:, 0] - .055) % (2 * np.pi)) / (2 * np.pi) * SKIRT; a_ = np.floor(f).astype(int) % SKIRT; w = f - np.floor(f); T = {"Pelvis": np.zeros(len(V))}; stops = [*bend, (zz[1] + zz[2]) / 2, (zz[2] + zz[3]) / 2]
            for j in range(SKIRT):
                s = np.where(a_ == j, 1 - w, 0) + np.where((a_ + 1) % SKIRT == j, w, 0)
                for q, x in chain_weights(["Pelvis"] + [f"HaloSkirt{j}_{i}" for i in range(3)], V[:, 2], stops).items(): T[q] = T.get(q, 0) + s * x
            return T
        return base.add(tube(name, P, .0018, mats, mi, W, O, shade, True)), R, zs
    # 骨の列は、ひだの谷の面に沿わせる（当たりは骨の点で決まるので、谷が脚に入らない）
    # 腰から列の骨へ移る帯は、腰帯の陰から始める（遅いと折れ目が鋭くなり、内布が表地と太ももにはさまれる）。回る中心は、その帯の真ん中
    bend = top_ - .012, top_ - .046; hinge = top_ - sum(bend) / 2
    zz = top_ - hinge - (L - hinge) * np.linspace(0, 1, 4); layer_R = []
    for j in range(SKIRT): base.rig.b.update({f"HaloSkirt{j}_{i}": dict(head=[0, 0, 0], tail=[0, 0, 0], parent="Pelvis" if i == 0 else f"HaloSkirt{j}_{i - 1}") for i in range(3)})
    _, R, zs = layer("Halo_Skirt", .0035, flare, L, [mt["main"], mt["accent"]], (.010, .0065) if L > .1 else None, .42)
    for j in range(SKIRT):
        a = 2 * math.pi * j / SKIRT; near = np.abs(np.angle(np.exp(1j * (th - a)))) < math.pi / SKIRT; m = R[:, near].min(1) if near.any() else R.min(1); rr = np.interp(-zz, -zs, m); J = np.stack([.055 + rr * math.cos(a), rr * math.sin(a), zz], 1)
        for i in range(3): base.rig.b[f"HaloSkirt{j}_{i}"].update(head=J[i].tolist(), tail=J[i + 1].tolist())
        base.chains.append(dict(bones=[f"HaloSkirt{j}_{i}" for i in range(3)], kind="skirt"))
    base.rig.refresh()
    # 腰帯：胴着とスカートの継ぎ目を覆う
    zb = np.linspace(.981, .950, 6); rs = np.stack([np.interp(-zb, -zs, R[:, j]) for j in range(len(th))], 1); rb = np.stack([np.interp(th, np.r_[th0, 2 * np.pi], np.r_[v, v[0]]) for v in map(at, zb)]); g = np.linspace(0, 2 * np.pi, 72, endpoint=False); env = np.maximum(rb, np.where(zb[:, None] < .968, rs, 0)); near = np.abs(np.angle(np.exp(1j * (th[None] - g[:, None])))) < math.pi / 14; env = np.stack([[e[m].max(initial=rb.min()) for m in near] for e in env]); e0 = env
    for _ in range(8): env = smooth_ring(np.maximum(env, e0), 6)       # 段のない、外を包む輪にする
    # 布とのすき間は、下の縁ほど布の面に垂直に測る（裾が広いほど布が斜めになり、横へのすき間だけでは薄くなって沈む）
    env = smooth_rows(env, 1); env = env + np.linspace(.0018, .0030, 6)[:, None] * np.hypot(1, np.gradient(env, zb, axis=0)) ** np.linspace(0, 1, 6)[:, None]; P = np.stack([np.c_[.055 + env[i] * np.cos(g), env[i] * np.sin(g), np.full(72, z)] for i, z in enumerate(zb)]); W = lambda V: chain_weights(BODICE[0], V[:, 2], BODICE[1]); base.add(tube("Halo_Belt", P, .003, [mt["sub"]], [0] * 5, W, np.array([[.055, 0, z] for z in zb]))); base.add(ropes("Halo_BeltTrim", [(P[0], .0019), (P[-1], .0019)], mt["accent"], W))
    if L < .62: layer("Halo_Petticoat", -.0035, flare * .90, L + min(.028, L * .09), [mt["sub"], mt["sub"]], None, .30)


def sleeve(base, b, k, mt, sd, sg, dressy):
    """袖：肩でふくらみ、（長袖は）手首の手前でもう一度ふくらんで、袖口で締まる"""
    H = lambda n: b.rig.H[b.rig.i[f"{n}.{sd}"]]; a, e, h = H("UpperArm"), H("Forearm"), H("Hand"); long = k["sleeve"] == "long"; pf = k["sleeve_puff"]; end = .985 if long else .40; tot = np.linalg.norm(h - a); el = np.linalg.norm(e - a) / tot; cz = .055 if long else .045
    s = np.unique(np.r_[np.linspace(-.03, end - cz - .012, 34 if long else 16), end - cz - .006, end - cz, end - cz + .006, end - cz * .5, end - .008, end - .006, end]); n = len(s); q = (s - s[0]) / (s[-1] - s[0]); O = np.where((s < el)[:, None], a + (e - a) * (s / el)[:, None], e + (h - e) * ((s - el) / (1 - el))[:, None]); O[1:-1] = (O[:-2] + 2 * O[1:-1] + O[2:]) / 4; T = unit(np.gradient(O, axis=0)); X = np.tile([1., 0, 0], (n, 1)); X = unit(X - (X * T).sum(1)[:, None] * T); Y = np.cross(T, X); C = 45
    th, R = b.radii(b.arms, O, X, Y, C, .11); lim = np.where(s < .06, .050, .062)[:, None]; R = smooth_rows(smooth_ring(np.minimum(R, lim), 2), 2); cuff = s > end - cz - .001; x = np.clip((s + .03) / (end - cz + .03), 0, 1)
    if long: puff = pf * (1.15 * np.exp(-((s - .15) / .12) ** 2) + 1.0 * np.exp(-((s - .79) / .11) ** 2) + .16)
    else: puff = pf * 1.7 * np.sin(np.pi * np.clip(x, 0, 1) ** .8) ** .75
    puff = puff * ss(0, .07, s + .03) * (1 - ss(end - cz - .035, end - cz, s)); puff[cuff] = 0; low = np.maximum(0, -(Y[:, 2:3] * np.sin(th) + X[:, 2:3] * np.cos(th))); puff = puff[:, None] * (1 - .65 * low); g = np.cos(th * 9 + 1.2 * np.sin(s * 9)[:, None]); pinchy = np.exp(-((s - (end - cz)) / .035) ** 2) + np.exp(-((s - .03) / .035) ** 2); base_ = np.where(cuff, .0062, .0050); wr = pf * .10 * (1 + 1.5 * pinchy)[:, None] * g * (~cuff)[:, None] * (ss(0, .05, s + .02) * (1 - ss(end - cz - .022, end - cz, s)))[:, None]; R = R + base_[:, None] + puff + np.maximum(wr, -puff * .8); R[0] = np.minimum(R[0], .034); R[1] = np.minimum(R[1], .044); R[2] = np.minimum(R[2], .051); R[3] = np.minimum(R[3], .056)
    P = O[:, None] + X[:, None] * (R * np.cos(th))[..., None] + Y[:, None] * (R * np.sin(th))[..., None]; ci = np.flatnonzero(cuff); mi = np.zeros(n - 1, int); mi[ci[0]:] = 1; shade = 1 - .20 * (1 - ss(-1, .2, g)) * np.minimum(1, puff / .010) - .16 * (pinchy * (~cuff))[:, None]
    def W(V):
        t = np.clip(((V - a) @ unit(h - a)) / tot, -.05, 1); c = np.stack([np.interp(t, s, O[:, i]) for i in range(3)], 1); w = b.transfer(c + (V - c) * .55, 14, (*FINGER, "Neck", "Head")); u = np.maximum(sum(w.values()), 1e-6); w = {q: x / u for q, x in w.items()}; m = ss(-.02, .16, t) * (1 - (ss(.86, .95, t) if long else ss(.25, .37, t))); q = chain_weights([f"UpperArm.{sd}", f"ElbowBend.{sd}", f"Forearm.{sd}"], -t, [.13 - el, -el, -.13 - el])
        for g, r in share.items():      # 上腕・前腕の動きを、肌と同じ割合でひねり用の骨へ分ける（肩をひねっても袖が絞られない）
            x = q.pop(g); q |= {n: x * np.interp(t, s, y) for n, y in r.items()}
        return {k: w.get(k, 0) * (1 - m) + q.get(k, 0) * m for k in dict.fromkeys([*w, *q])}
    row = b.transfer(O, 60); share = {}
    for g in (f"UpperArm.{sd}", f"Forearm.{sd}"):
        r = {n: row[n] for n in row if n == g or n.startswith(g[:-2] + "Twist") and n.endswith(sd)}; z = sum(r.values(), np.zeros(n)); own = z > .02; idx = np.arange(n); share[g] = {q: np.interp(idx, idx[own], y[own] / z[own]) for q, y in r.items()} if own.any() else {g: np.ones(n)}
    c0 = 0 if dressy else 1; mats = [mt["sub"] if dressy else mt["main"], mt["main"] if dressy else mt["sub"], mt["accent"]]; thin = .0018 - .0010 * np.maximum(1 - ss(0, .05, s - s[0]), np.exp(-((s - (end - cz)) / .012) ** 2)); base.add(tube(f"Halo_Sleeve{sd}", P, thin[:, None], mats, mi, W, O, shade)).grid = (n, C); base.add(ropes(f"Halo_CuffTrim{sd}", [(P[ci[0]], .0019), (P[-1], .0021)], mt["accent"], W))


def socks(base, b, k, mt):
    z = .705 if k["socks"] == "thigh" else .470; low = lambda v: z - v[:, 2]; band = lambda v: z - .020 - v[:, 2]; foot = lambda v: v[:, 2] - boot_top(k) + .035
    if z < boot_top(k): return       # 靴の中
    off = lambda v: .0016 + .0010 * ss(z - .021, z - .019, v[:, 2]); base.add(b.copy("Halo_Socks", [([low, band, foot], 0), ([low, lambda v: -band(v)], 1)], off, [mt["sock_color"], mt["accent"]], .0026))


def boot_keys(b, leg, zs, O, C, zf):
    """ひざ・足首を曲げたときの靴の筒の動き：すねの肌の補正を、輪ごとに大きな形（一周に2山まで）だけ取り出して、足首で0にする。
    肌の補正をそのまま写すと、履き口の飾りと足首で面が裏返る。戻り値 f(部品)：キーを付ける"""
    th = np.linspace(0, 2 * np.pi, C, endpoint=False); F = np.stack([1 + 0 * th, np.cos(th), np.sin(th), np.cos(2 * th), np.sin(2 * th)], 1); K = {}
    d = np.stack([np.cos(th), np.sin(th), 0 * th], 1); X = O[:, None] + d * .045; j = cKDTree(b.P[leg]).query(X.reshape(-1, 3), 6)[1]
    for q, e in b.keys.items():
        if not q.startswith(("Pose.knee", "Pose.ankle")): continue
        D = e[leg][j].mean(1).reshape(len(zs), C, 3)
        if np.abs(D).max() < 2e-4: continue
        c = np.einsum("kc,rcx->rkx", F.T * np.array([1, 2, 2, 2, 2])[:, None] / C, D)
        for _ in range(3): c[1:-1] = (c[:-2] + 2 * c[1:-1] + c[2:]) / 4
        K[q] = c * ss(zf + .03, zf + .10, zs)[:, None, None]
    def put(p):
        V = p.V; o = np.stack([np.interp(-V[:, 2], -zs, O[:, a]) for a in (0, 1)], 1); t = np.arctan2(V[:, 1] - o[:, 1], V[:, 0] - o[:, 0]); G = np.stack([1 + 0 * t, np.cos(t), np.sin(t), np.cos(2 * t), np.sin(2 * t)], 1); up = V[:, 2] > zf + .03
        for q, c in K.items():
            C_ = np.stack([[np.interp(-V[:, 2], -zs, c[:, h, x]) for x in range(3)] for h in range(5)]); D = np.einsum("vh,hxv->vx", G, C_) * up[:, None]
            if np.abs(D).max() > 1e-6: p.keys[q] = D
        return p
    return put


def boot(base, b, k, mt, sd, sg):
    """靴：ふくらはぎに沿う筒 → 足首でくびれ → 甲 → つま先。底は床 z=0、長さ x -.0235〜.1615（足首の x を .035 として）"""
    H = lambda n: b.rig.H[b.rig.i[f"{n}.{sd}"]]; kn, ft = H("LowerLeg"), H("Foot"); top_ = boot_top(k); zf = ft[2]; zs = np.linspace(top_, .165, 16 if top_ < .4 else 26); O = kn + (ft - kn) * ((kn[2] - zs) / (kn[2] - ft[2]))[:, None]; n = len(zs); C = 40; c = b.P[b.T].mean(1); leg = Tree(b.P, b.T[(b.P[b.T][:, :, 2].max(1) < .62) & (c[:, 1] * sg > 0)]); X, Y = np.tile([1., 0, 0], (n, 1)), np.tile([0, 1., 0], (n, 1)); th = np.linspace(0, 2 * np.pi, C, endpoint=False); d = np.stack([np.cos(th), np.sin(th), 0 * th], 1); h, _ = leg.ray(O[:, None] + d * .085, -d, .085); R = .085 - h; ok = np.flatnonzero(np.isfinite(R).all(1))
    last = ok[-1] if len(ok) else 0; R = np.where(np.isfinite(R), R, np.nanmean(R) if np.isfinite(R).any() else .04); R[last + 1:] = R[last]; R = smooth_rows(smooth_ring(R, 2), 2) + .0066; R += (.0055 * ss(.06, 0, np.arange(n) / (n - 1) * (top_ - .165)))[:, None]; lo = zs < .24; crease = .0016 * np.sin(zs / .0115) * np.exp(-((zs - .175) / .035) ** 2); R += (crease * lo)[:, None]
    P = [O[i] + np.c_[R[i] * np.cos(th), R[i] * np.sin(th), 0 * th] for i in range(n)]; y, hx = sg * .060, 0.; y0 = P[-1][:, 1].mean()      # 靴は型紙の足の位置に置く
    # 足：甲の線 A と、かかと・足裏の線 B を結ぶ断面を、足首からつま先まで扇のように並べる（鍵は x, z と半幅）
    A = np.array([(.067, .165), (.069, .148), (.0725, .132), (.078, .116), (.085, .103), (.092, .092), (.100, .083), (.110, .072), (.122, .061), (.135, .051), (.1465, .0425), (.1545, .034), (.1578, .026)]); B = np.array([(-.007, .165), (-.0085, .142), (-.0125, .114), (-.0175, .084), (-.0195, .056), (-.012, .0315), (.014, .026), (.050, .020), (.086, .0125), (.114, .012), (.137, .0125), (.150, .015), (.1555, .019)]); hw = np.array([.031, .0305, .031, .032, .033, .034, .035, .038, .0415, .042, .0375, .027, .012])
    k0 = np.arange(len(A)); t = np.linspace(0, len(A) - 1, 27); A[0] = P[-1][0][[0, 2]] - [hx, 0]; B[0] = P[-1][C // 2][[0, 2]] - [hx, 0]; hw[0] = np.ptp(P[-1][:, 1]) / 2; key = PchipInterpolator(k0, np.c_[A, B, hw])(t); m = len(t); r = np.clip(t / 5, 0, 1); co, si = np.cos(th), np.sin(th)
    for q, r_ in zip(key[1:], r[1:]):
        c, e = (q[:2] + q[2:4]) / 2, (q[:2] - q[2:4]) / 2; dn = np.maximum(0, -co); bx = 1 - .30 * r_ * dn; u = np.sign(co) * np.abs(co) ** (1 - .25 * r_ * (co < 0)); v = np.sign(si) * np.abs(si) ** bx; toe = ss(.10, .16, c[0]); P.append(np.c_[hx + c[0] + e[0] * u, y0 + (y - y0) * ss(0, 1, r_) + q[4] * v * (1 - .06 * r_ * np.maximum(0, co)) - sg * .004 * toe, c[1] + e[1] * u])
    P = np.array(P)
    for _ in range(3): P[n - 3:n + 4] = (P[n - 4:n + 3] + 2 * P[n - 3:n + 4] + P[n - 2:n + 5]) / 4
    m = len(P) - n; V2 = np.r_[P[n:].reshape(-1, 3), [P[-1].mean(0)]]; i = np.arange(C); T2 = np.r_[tris(grid_faces(m, C))[0], np.stack([0 * i + m * C, (m - 1) * C + i, (m - 1) * C + (i + 1) % C], 1)]; T2 = T2 if (np.cross(V2[T2[:C * 2, 1]] - V2[T2[:C * 2, 0]], V2[T2[:C * 2, 2]] - V2[T2[:C * 2, 0]]) * (V2[T2[:C * 2]].mean(1) - P[n:n + 2].mean((0, 1)))).sum() > 0 else T2[:, ::-1]
    # 底：かかとの台、土踏まずのすき間、前の薄い底を1つの立体で
    x = np.unique(np.r_[-.0235 + .1850 * (1 - np.cos(np.linspace(.12, np.pi - .12, 41))) / 2, .0255, .0285, .0315, .036, .062, .070]); f = lambda a, b: np.interp(x, a, b); wid = PchipInterpolator([-.0235, -.018, -.006, .014, .045, .085, .114, .140, .152, .1615], [.012, .0245, .0325, .0345, .0335, .0415, .0455, .0405, .0290, .0100])(x); hi = PchipInterpolator([-.0235, .014, .050, .086, .137, .1615], [.030, .0285, .0235, .0165, .0165, .0195])(x); lo = f([-.03, .0265, .0305, .045, .068, .125, .1615], [0, 0, .0125, .0125, 0, 0, .006]); a_ = np.linspace(0, 2 * np.pi, 32, endpoint=False); ca, sa = np.cos(a_), np.sin(a_); po = lambda v, e: np.sign(v) * np.abs(v) ** e
    S = np.stack([np.stack([0 * a_ + hx + x[i], y + wid[i] * po(ca, .35) - sg * .004 * ss(.10, .16, x[i]), (hi[i] + lo[i]) / 2 + (hi[i] - lo[i]) / 2 * po(sa, .35)], 1) for i in range(len(x))]); V3, T3 = solid(S); T2 = np.r_[T2, T3 + len(V2)]; m2 = np.r_[np.zeros(len(T2) - len(T3), int), np.ones(len(T3), int)]; V2 = np.r_[V2, V3]; sole = Material("Halo Sole", (.02, .015, .018), "cloth", ink=.8)
    # 筒の外側だけを足の面へ縫う（内側は履き口の折り返し）
    outer = np.r_[tris(grid_faces(n + 1, C))[0]]; A = P[:n + 1].reshape(-1, 3); inn = A[:2 * C] - unit(np.c_[A[:2 * C, :2] - np.repeat(O[:2, :2], C, 0), np.zeros(2 * C)]) * .0062; j = (i + 1) % C; lip = np.r_[np.stack([i, j, len(A) + j], 1), np.stack([i, len(A) + j, len(A) + i], 1), np.stack([len(A) + i, len(A) + j, len(A) + C + j], 1), np.stack([len(A) + i, len(A) + C + j, len(A) + C + i], 1)]; V1 = np.r_[A, inn]; q = V1[outer]; flip = ((q.mean(1) - np.r_[O, [O[-1]]][np.clip((outer.min(1) // C), 0, n)]) * np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])).sum() < 0
    if flip: outer, lip = outer[:, ::-1], lip
    else: lip = lip[:, ::-1]
    V = np.r_[V1, V2]; T = np.r_[outer, lip, T2 + len(V1)]; mat = np.r_[np.zeros(len(outer) + len(lip), int), m2]; g = weld(V, 1e-7); _, ix = np.unique(g, return_index=True); V, T = V[ix], g[T]; T, mat = drop_flat(V, T, mat)
    def W(V): toe = ss(.090, .125, V[:, 0]) * (V[:, 2] < .1); leg_ = ss(zf - .030, zf + .066, V[:, 2]); return {f"LowerLeg.{sd}": leg_, f"Foot.{sd}": (1 - leg_) * (1 - toe), f"Toes.{sd}": (1 - leg_) * toe}
    side = np.flatnonzero((b.P[:, 1] * sg > 0) & (b.P[:, 2] < .62)); put = boot_keys(b, side, zs, O, C, zf)
    base.add(put(Part(f"Halo_Boot{sd}", V, T, [mt["boot_color"], sole], mat, W=W(V)))); items = [(P[0], .0030)]
    strap = lambda zc, o: np.stack([[np.interp(-zc, -P[:n, jj, 2], P[:n, jj, a_]) for a_ in range(3)] for jj in range(C)]) + np.c_[np.cos(th), np.sin(th), 0 * th] * o
    if k["boots"] == "knee": items.append((strap(top_ - .030, .0014), .0016))
    base.add(put(ropes(f"Halo_BootTrim{sd}", items, mt["accent"], W))); B = np.stack([strap(z, .0022) for z in np.linspace(.228, .212, 4)]); p = tube(f"Halo_BootStrap{sd}", B, .003, [mt["boot_color"]], [0] * 3, W, np.repeat(ft[None] * [1, 1, 0], 4, 0)); base.add(p)


def neckline(base, row, zs, th, R, reach=.042):
    """襟の付け根のまわりの布を襟と同じ重みにし、reach 離れるまでに元の重みへ戻す。前立ては、すぐ下のブラウスと同じ動きにする。
    別々の重みだと、首を曲げたとき布が襟や前立てを突き抜ける"""
    p = base.parts.get("Halo_Blouse") or base.parts.get("Halo_Suit")
    if p is None: return
    V = p.V; a = np.arctan2(V[:, 1], V[:, 0] - .040) % (2 * np.pi); out = np.hypot(V[:, 0] - .040, V[:, 1]) - np.interp(a, np.r_[th, 2 * np.pi], np.r_[R, R[0]]); m = 1 - ss(.004, reach, np.hypot(np.maximum(out, 0), np.maximum(zs[0] - V[:, 2], 0)))
    p.W = {q: p.W.get(q, 0) * (1 - m) + (np.interp(V[:, 2], zs, row[q]) if q in row else 0) * m for q in dict.fromkeys([*p.W, *row])}
    q = base.parts.get("Halo_Placket")
    if q is None: return
    z = q.rows; c = np.flatnonzero((np.abs(V[:, 1]) < .012) & (V[:, 0] > .06)); u = q.V[:, 2]
    f = lambda w: np.interp(u, np.sort(z), [np.average(w[c], weights=np.exp(-((V[c, 2] - h) / .005) ** 2) + 1e-9) for h in np.sort(z)]); q.W = {b: f(w) for b, w in p.W.items() if not b.endswith((".L", ".R"))}
    lr = dict.fromkeys(b[:-2] for b in p.W if b.endswith((".L", ".R")))
    for b in lr: x = f(sum((p.W.get(b + e, 0) for e in (".L", ".R")), np.zeros(len(V)))); s = ss(1.204, 1.222, u); q.W |= {b + ".L": x * s / 2, b + ".R": x * s / 2}; q.W["UpperChest"] = q.W.get("UpperChest", 0) + x * (1 - s)       # まん中なので左右は同じだけ。ボタンのある高さでは胸へまとめる（1点4本に収まらないと、ボタンと布がずれる）


def collar(base, b, k, mt, dressy):
    """襟と胸のリボン"""
    n, C = 7, 48; zs = np.linspace(1.238, 1.280, n); O, X, Y = b.flat(.040, zs); th, R = b.radii(b.trunk, O, X, Y, C, .12); u = np.linspace(0, 1, n)[:, None]; R = np.minimum(R, .062); R = np.minimum.accumulate(smooth_rows(smooth_ring(R, 3), 2), 0) + .0046 + .0030 * u ** 2; P = np.stack([.040 + R * np.cos(th), R * np.sin(th), zs[:, None] - .012 * u * np.maximum(0, np.cos(th)) ** 2 - .006 * (1 - u) * np.cos(th)], -1); row = b.transfer(P.reshape(-1, 3), 10); row = calm({k: w.reshape(n, C).mean(1) for k, w in row.items()}, .8); W = lambda V: {k: np.interp(V[:, 2] + .012 * (V[:, 2] - zs[0]) / .042 * np.maximum(0, np.cos(np.arctan2(V[:, 1], V[:, 0] - .040))) ** 2, zs, w) for k, w in row.items()}
    if k["sleeve"] != "none":      # 襟の筒の壁より外に出る肩の肌は、ブラウスの下。動きの差で表へ出るので描かない
        f = base.face; c = f.V[f.T].mean(1); t = np.arctan2(c[:, 1], c[:, 0] - .040) % (2 * np.pi); wall = np.stack([np.interp(t, np.r_[th, 2 * np.pi], np.r_[r, r[0]]) for r in R]); h = np.clip((c[:, 2] - zs[0]) / (zs[1] - zs[0]), 0, n - 1.001); j = h.astype(int); e = np.arange(len(c)); wall = wall[j, e] * (1 - h + j) + wall[j + 1, e] * (h - j); m = (np.hypot(c[:, 0] - .040, c[:, 1]) > wall - .007) & (c[:, 2] > 1.20) & (c[:, 2] < 1.272) & (np.abs(c[:, 1]) > .03) & (np.abs(c[:, 1]) < .15); g = weld(f.V, 1e-7)[f.T[m]]; q = components(g.max() + 1, g)[g[:, 0]] if m.any() else g[:, 0]; m[np.flatnonzero(m)[np.bincount(q)[q] < 12 if len(q) else []]] = False; f.T, f.mat = f.T[~m], f.mat[~m]      # 数面だけの飛び地は残す（穴になる）
    neckline(base, row, zs, th, R[0]); base.add(tube("Halo_Collar", P, .002, [mt["sub"]], [0] * (n - 1), W, O)); base.add(ropes("Halo_CollarTrim", [(P[-1], .0017)], mt["accent"], W)); 
    if dressy:   # 折り襟：首の前から左右へ開く2枚
        items, part = [], []
        for sg in (1, -1):
            a = np.linspace(np.radians(6), np.radians(128), 22) * sg; v = np.linspace(0, 1, 7); w = .036 * np.interp(np.abs(np.degrees(a)), [4, 14, 34, 128], [.55, 1.0, .85, .55]); A, Vv = np.meshgrid(a, v, indexing="ij"); r0 = np.interp(A[:, 0] % (2 * np.pi), np.r_[th, 2 * np.pi], np.r_[R[4], R[4][0]]) + .001; z0 = zs[4] - .008 * np.maximum(0, np.cos(A[:, 0])) ** 2; r = r0[:, None] + Vv * w[:, None] * 1.05; z = z0[:, None] - Vv ** 1.2 * w[:, None] * .55; Q = np.stack([.040 + r * np.cos(A), r * np.sin(A), z], -1); d, _ = b.trunk.ray(Q + [0, 0, .018], [0, 0, -1.], .1); zt = Q[..., 2] + .018 - d; Q[..., 2] = np.where(np.isfinite(d) & (d > .001), np.maximum(Q[..., 2], zt + .0095), Q[..., 2]); v_, f_, _, c_, _ = shell(Q, .0022, False); items.append((v_, f_, 0)); part.append(c_)
        q = join("Halo_CollarFlap", items, [mt["sub"]]); m = np.concatenate(part) / 6; m = ss(0, .7, m) * np.interp(np.abs(np.degrees(np.arctan2(q.V[:, 1], q.V[:, 0] - .040))), [6, 24], [TIP, 1.]); w = calm(b.transfer(q.V, 90), 0); q.W = {k: row[k][4] * (1 - m) if k in row else 0 * m for k in dict.fromkeys([*row, *w])}; q.W = {k: x + w.get(k, 0) * m for k, x in q.W.items()}; base.add(q)     # 付け根は襟、先は胸と動く
    z = 1.226 if dressy else 1.224; d, _ = b.trunk.ray([.4, 0, z], [-1., 0, 0], .6); x = .4 - float(d) if np.isfinite(d) else .1; pos = np.array([x + .008, 0, z]); p = base.add(ribbon("Halo_ChestRibbon", pos, [1, 0, .35], .042, k["ribbon"], "UpperChest", rest=b.trunk, tail=1.0)); p.V = pos + (p.V - pos) * base.squash(pos)
