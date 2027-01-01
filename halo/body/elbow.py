# Copyright (c) 2026 Lida
"""ひじの曲がり方。腕を伸ばした形は変えず、関節の位置・骨の重み・曲げの補正 Pose.elbow… を作り直す。
  {"joint": 42}
    joint   関節を、ひじの後ろ（ひじ頭の側）の面から何 % の所に置くか（35〜50）。人のひじの軸は、両わきの骨の出っ張りを通り、まん中よりわずかに後ろにある
    auto    true なら、ひじの曲げの補正 Pose.elbow… を持たない素体では何もせず、悪くなる服では元のまま残す（kneecap.py と同じ）
作り方は、ひざ（kneecap.py）と同じ：骨と肉の模型（flesh.py）で曲げた形を解く → 上腕と前腕の骨の配分を決め直す → 残った差を曲げの補正にする。違うのは骨の形。
ひざの皿は腱でぶら下がって付いて来るが、ひじの先（ひじ頭）は前腕の骨の一部で、前腕と一緒に固く回る。曲げると両わきの骨の出っ張りの間から下へ出て、角になる。
手袋・袖など、腕に沿う服があるときは、いちばん外の面で解き、中の肌も同じ動きで運ぶ（肌だけを直すと、曲げたとき手袋から出る）"""
import re
from types import SimpleNamespace

import numpy as np

from .cover import seams
from .flesh import Leg, ry, ss
from .kneecap import _back_at, _bent_at, _amounts, _skin, _part, _share, _slide, _ss, whole

KEYS = {"joint", "auto"}
JOINT = 42.
NEAR = "UpperArm", "ElbowBend", "Forearm"
TIGHT = .017       # 腕に沿う服とみなす、肌からの遠さ m
SLEEVE = .05       # 腕を一周おおう長袖なら、ここまで離れていても一緒に解く m（見本のブラウス・旅装の袖は、いちばん離れた所で 2〜4 cm）。着物の袖のように、もっと広く垂れる布は動かさない
FOLD = 120         # 折り目の線を読む角度
CUFF = .6, .8      # ゆとりのある袖で、前腕の長さのこの割合を過ぎた布は動かさない（細い袖口。向かいの二の腕の布が譲る）。手前から動かさないと、二の腕の布だけが大きくへこむ
EASE = 5.          # ゆとりのある袖は、模型の形をここから長くなだらかに弱める（短いと、腕の途中に筋や段が出る）。単位は REACH と同じ
REACH = 15., 18.   # 模型の形を使う範囲（関節から。ひじの前後の厚みを 8.7 とする長さ）
GAP = .0016        # 押し合う内側に残すすき間（同じ単位の m）。補正の角度と角度の間では、線形に混ぜる分だけ互いに近づくので、その分を空けておく
FINE = .016        # 格子の跡を消す長さ（同じ単位の m）
DRAPE = .04        # ゆとりのある布は骨の細かい形をなぞらないので、これより短い凹凸を均す（同じ単位の m）
SPAN, COARSE = .042, .009     # ひじのまわりの、輪を足す範囲と、粗いとみなす輪の間隔 m


def fits(b):
    """この体のひじを作り直せるか（曲げの補正 Pose.elbow… があるか）"""
    return any(re.fullmatch(r"Pose\.elbow\d+\.[LR]", k) for k in b.face.keys)


def validate(q):
    if not isinstance(q, dict) or set(q) - KEYS: raise ValueError(f"elbow に書けるのは {'・'.join(sorted(KEYS))} です")
    try: j = float(q.get("joint", JOINT))
    except (TypeError, ValueError): raise ValueError("elbow の joint は数です") from None
    if not isinstance(q.get("auto", False), bool): raise ValueError("elbow.auto は true か false です")
    if not 35 <= j <= 50: raise ValueError("elbow.joint（関節の前後の位置）は、ひじの後ろの面から 35〜50 % です")
    return j


class Arm(Leg):
    """ひじの肉の模型。x がひじ頭の側、z が肩の側。骨の大きさは、ひじの前後の厚み 8.7 を単位にした割合"""
    def bones(s):
        u, f, z = s.u, s.front, s.K[2]; s.rc = 1.45 * u
        s.tip = np.array([f(z + 1.4 * u) - 1.45 * u, s.K[1], z + 1.4 * u]); s.rim = np.array([f(z - 4 * u) - 1.5 * u, s.K[1], z - 4 * u])      # ひじ頭と、そこから続く前腕の骨の縁（すぐ皮膚の下）。この骨の縁は手首まで皮膚のすぐ下を通るので、曲げても前腕の後ろの線はまっすぐのまま
        e = s.hip - s.K; s.up_ = e / np.linalg.norm(e); s.far = np.array([f(z - 18 * u) - 1.7 * u, s.K[1], z - 18 * u]); s.p0, s.tub = s.tip, s.rim; s.t0 = np.array([0, 0, 1.]); s.d0 = np.linalg.norm(s.tip - s.K); s.LP = 1.
    def _rod(s, q, a, b, rx, ry_):      # 楕円の棒
        v = b - a; L = np.linalg.norm(v); v = v / L; g = q - a; t = g @ v; e = g - np.clip(t, 0, L)[:, None] * v; return np.hypot(np.hypot(e[:, 0], e[:, 2]) / rx, e[:, 1] / ry_) < 1
    def in_tibia(s, q):
        d = (q - s.K) / s.u; w = s.w / s.u; head = (np.abs(d[:, 1]) < .27 * w) & (np.abs(d[:, 0]) < 1.3) & (d[:, 2] < -1.8) & (d[:, 2] > -3.6)
        return head | s._rod(q, s.tip, s.rim, .95 * s.u, 1.4 * s.u) | s._rod(q, s.rim, s.far, 1.05 * s.u, 1.3 * s.u)
    def in_femur(s, q):
        d = (q - s.K) / s.u; w = s.w / s.u; t = d @ s.up_; e = d - np.array([.8, 0, 0]) * ss(.6, 3, t)[:, None]; r = e - (e @ s.up_)[:, None] * s.up_
        shaft = (t > .3) & (np.hypot(r[:, 0] / 1.0, r[:, 1] / (1.2 + (.30 * w - 1.2) * (1 - ss(.5, 6, t)))) < 1); return ((np.hypot(d[:, 0], d[:, 2]) < 1.15) & (np.abs(d[:, 1]) < .30 * w) | shaft) & ~s.in_tibia(q)
    def in_patella(s, q): return np.zeros(len(q), bool)
    def over(s, q): return np.zeros(len(q))
    def egg(s, d): x, z = d[..., 0], d[..., 2]; return np.hypot(x / (1.2 * s.rc), np.where(z > 0, z / 1.6, z) / s.rc)
    def cavity(s, q): d = q - s.K; return (np.hypot(d[:, 0], d[:, 2]) < 2. * s.u) & (np.abs(d[:, 1]) < .36 * s.w) & ~s.in_femur(q) & ~s.in_tibia(q)
    def patella(s, d): return ry(d), s.shank(s.p0[None], d)[0], 0      # ひじ頭は、前腕と一緒に固く回る
    def cords(s):
        """上腕の後ろの腱（ひじ頭の先から、上腕の後ろまで）"""
        u, z = s.u, s.K[2]; s.ends = [(s.tip, s.tip + [0, 0, 1.]), (s.tip + [0, 0, .6 * u], np.array([s.front(z + 10 * u) - 1.5 * u, s.K[1], z + 10 * u]))]; o = np.zeros(len(s.X)); a, b = s.ends[1]; v = b - a; g = s.X - a; k = np.clip(g @ v / (v @ v), 0, 1); e = g - k[:, None] * v; s.cord = [(o > 1, o, np.zeros_like(s.X)), ((np.abs(e[:, 1]) < 1.7 * u) & (np.hypot(e[:, 0], e[:, 2]) < .8 * u) & (k > 0) & (k < 1), k, e)]
    def walls(s):
        """上腕の骨の先（両わきの出っ張り）と、ひじ頭〜前腕の骨の、皮膚の厚みを足した外側の形"""
        u, w = s.u, s.w; c1 = np.array([(s.tip[0] + s.K[0]) / 2, s.K[1], s.K[2] - .9 * u]); f = s.front(c1[2]); s.wall = []
        for c, r in ((s.K, (2.7 * u, 2.4 * u, 3.2 * u, 2.1 * u, .47 * w)), (c1, (f - c1[0], 2. * u, s.tip[2] + 1.45 * u - c1[2], 3.6 * u, .34 * w))):
            r = np.array(r); k = min(1., float(np.percentile(s.shell(s.P1 - c, r)[0], .2))); s.wall.append((c, r * k))
    @staticmethod
    def shell(d, r, p=2.6):
        """だ円に近い形。1 で表面 → (値, 外向き)。両わきの出っ張りは軸の高さにあり、下へは細くなる（角ばった箱にすると、深く曲げた先で両わきがひじ頭より出る）"""
        a = np.where(d[:, 0] > 0, r[0], r[1]); c = np.where(d[:, 2] > 0, r[2], r[3]); e = np.maximum(np.hypot(d[:, 0] / a, d[:, 2] / c), 1e-9); y = np.abs(d[:, 1]) / r[4]; f = np.maximum((e ** p + y ** p) ** (1 / p), 1e-9); g = np.stack([e ** (p - 2) * d[:, 0] / a ** 2, y ** (p - 1) * np.sign(d[:, 1]) / r[4], e ** (p - 2) * d[:, 2] / c ** 2], 1) / f[:, None] ** (p - 1); return f, g


def bent(b, p, sd, deg):
    """ひじだけを deg 度曲げた形"""
    from . import fix
    r = b.rig; D, P = r.fk(fix.pose_G(r, fix.poses()["elbow90"], float(deg), sd), np.zeros((1, 3)))[:2]
    X = p.V + sum((p.keys[k] * float(np.ravel(v)[0]) for k, v in b.drive(D).items() if k in p.keys and abs(float(np.ravel(v)[0])) > 1e-6), np.zeros_like(p.V)); V = np.zeros_like(X)
    for n, w in p.W.items(): j = r.i[n]; w = np.asarray(w, float); q = np.flatnonzero(w > 0); V[q] += w[q, None] * ((X[q] - r.H[j]) @ D[j, 0].T + P[j, 0])
    return V


def arm(b, p, sd):
    """この部品の、ひじの前後にある点（骨の重みで選ぶ）"""
    return sum((np.asarray(w, float) for n, w in p.W.items() if n.endswith(f".{sd}") and n.startswith(NEAR)), np.zeros(len(p.V))) > .5


def sheaths(b):
    """腕に沿っていて、ひじを覆う服（手袋・長袖）。左右が別の部品でもよい"""
    out = _sheaths(b, "L"); return out + [p for p in _sheaths(b, "R") if not any(p is q for q in out)]


def _sheaths(b, sd):
    from ..core.geom import Tree
    from .cover import wraps
    f, r = b.face, b.rig; h = r.H[r.i[f"Forearm.{sd}"]]; out = []; on = arm(b, f, sd) & (np.abs(f.V[:, 1] - h[1]) < .2); T = whole(b, on & (np.abs(f.V[:, 1] - h[1]) < .05)); T = T[on[T].all(1)]
    if not len(T): return out
    tree = Tree(f.V, T)
    for n, p in b.parts.items():
        if p is f or not len(p.V): continue
        i = np.flatnonzero(arm(b, p, sd) & (np.abs(p.V[:, 1] - h[1]) < .05))
        if len(i) <= 8 or len(i) < .9 * ((np.abs(p.V[:, 1] - h[1]) < .05) & (np.linalg.norm((p.V - h)[:, [0, 2]], axis=1) < .45)).sum(): continue      # 着物の袖のように、一部が揺れの骨に付く袖は、上だけ直すと境目で切れる
        d = np.linalg.norm(p.V[i] - tree.near(p.V[i])[0], axis=1)
        if d.max() < TIGHT or (np.percentile(d, 95) < SLEEVE and wraps(b, p, "elbow", sd) is not None): out.append(p)      # 長袖は、腕を一周おおう物だけ（腕に付けた飾りは動かさない）
    return out


HOLD = "ひじを残す"


def hold(b):
    """服の面を減らす前に呼ぶ。腕に沿う服の、ひじのまわりの点が抜けないようにする（立ち姿では平らでも、曲げると要る所。抜くと、いちばん曲がる内側に三角が集まる） → 印を付けた部品。減らした後で release へ渡す"""
    out = []
    for p in sheaths(b):
        v = np.zeros((len(p.V), 3)); g = seams(p); near = np.zeros(len(p.V), bool)
        for sd in "LR": near |= arm(b, p, sd) & (np.abs(p.V[:, 1] - b.rig.H[b.rig.i[f"Forearm.{sd}"]][1]) < SPAN + .01)
        v[near, 0] = np.random.default_rng(3).uniform(1, 2, g.max() + 1)[g[near]]; p.keys[HOLD] = v; out.append(p.name)      # 面を減らす道具は、曲げの補正が両どなりから読めない点を抜かない
    return out


def release(b, names): [b.parts[n].keys.pop(HOLD, None) for n in names if n in b.parts]


def rings(b, p):
    """ひじのまわりの輪が粗い服に、輪の間へ1本ずつ足す（角がカクカクしないように）。元の点は動かさず、足す点は両どなりの面の丸みに合わせる → 足した輪の数"""
    from scipy.spatial import cKDTree
    from ..carry import Carry
    from ..core.geom import normals
    Q = np.array([x for x in (() if p.quads is None else p.quads) if len(x) == 4 and min(x) >= 0], int).reshape(-1, 4)
    if not len(Q): return 0
    E = np.unique(np.sort(np.concatenate([Q[:, [0, 1]], Q[:, [1, 2]], Q[:, [2, 3]], Q[:, [3, 0]]]), 1), axis=0); d = p.V[E[:, 1]] - p.V[E[:, 0]]; mid = p.V[E].mean(1); cuts = []
    for sd in "LR":
        h = b.rig.H[b.rig.i[f"Forearm.{sd}"]]; y = mid[:, 1] - h[1]; k = np.flatnonzero(arm(b, p, sd)[E].all(1) & (np.abs(d[:, 1]) > .8 * np.linalg.norm(d, axis=1)) & (np.abs(y) < SPAN)); k = k[np.argsort(np.abs(y[k]))]
        if len(k) < 8 or np.median(np.abs(d[k, 1])) < COARSE: continue
        cuts += list(zip(mid[k], d[k]))
    if not cuts: return 0
    c, n0, done = Carry(p), len(p.V), 0
    for x, e in cuts:      # 輪が途中で切れている所・重ねた布も、残りなく切る。前の1本が通った辺は飛ばす。along は辺そのものの向き（腕の向きで頼むと、少し傾いた辺の代わりに隣の輪が切られる）
        if np.abs(c.V - x).max(1).min() > 1e-6: c.do("loop_cut", at=x.tolist(), along=e.tolist()); done += 1
    n = c.close(); n.V = n.V.copy(); new = np.arange(n0, len(n.V)); f, i = cKDTree(mid).query(n.V[new]); ok = f < 1e-5; i, new = i[ok], new[ok]; u, v = E[i].T; w = p.V[v] - p.V[u]; N = p.N if p.N is not None else normals(p.V, p.T, seams(p))      # 自動の服（project.json の outfit）は、面の向きを持っていない
    n.V[new] -= ((w * N[u]).sum(1)[:, None] * N[u] - (w * N[v]).sum(1)[:, None] * N[v]) / 8      # 両端の面の向きを通る、なめらかな曲線の真ん中
    if hasattr(p, "lost") and not hasattr(n, "lost"): n.lost = p.lost
    b.parts[p.name] = n; return done


def surface(b, near):
    """左腕の、いちばん外の面（m）。服があれば、肌をその厚みだけふくらませる → (点, 面)"""
    from ..core.geom import Tree, normals
    f, r = b.face, b.rig; h = r.H[r.i["Forearm.L"]]; on = sum((np.asarray(w, float) for n, w in f.W.items() if n.endswith(".L") and n.startswith((*NEAR, "Hand"))), np.zeros(len(f.V))) > .3; c = on & (np.abs(f.V[:, 1] - h[1]) < .012); long = max(.19, 2.3 * float(np.ptp(f.V[c, 0]))) if c.any() else .19; k = on & (np.abs(f.V[:, 1] - h[1]) < long); T = whole(b, k & (np.abs(f.V[:, 1] - h[1]) < .05)); F = T[k[T].all(1)]      # 腕が太い体ほど、長く取る
    if len(F) < 200: raise ValueError("elbow: ひじの肌が見つかりません（服で隠した肌を外した体には使えません）")
    u = np.unique(F); ix = np.zeros(len(f.V), int); ix[u] = np.arange(len(u)); V, F = f.V[u].copy(), ix[F]
    if near:
        N, t = np.array(f.N[u]), np.zeros(len(V)); lost = np.linalg.norm(N, axis=1) < .5
        if lost.any(): N[lost] = normals(V, F, f.weld[u] if f.weld is not None else np.arange(len(u)))[lost]      # 服で隠した肌には、向きが残っていない
        for p in near:
            K = np.asarray(p.T); mine = arm(b, p, "L")[K].any(1)
            if not mine.any(): continue      # 右腕だけの部品
            d = np.ravel(Tree(p.V, K[mine]).ray(V, N, SLEEVE)[0]); far = SLEEVE if np.median(d[(np.abs(V[:, 1] - h[1]) < .05) & np.isfinite(d)]) > .6 * TIGHT else TIGHT; t = np.maximum(t, np.where(np.isfinite(d) & (d < far), d, 0))
        c = np.abs(V[:, 1] - h[1]) < .10; t = np.where(t > 0, t, np.median(t[c & (t > 0)]) if (c & (t > 0)).any() else 0); g = f.weld[u] if f.weld is not None else np.arange(len(u)); g = np.unique(g, return_inverse=True)[1].ravel(); m = g.max() + 1; t = np.bincount(g, t, m) / np.bincount(g, minlength=m); E = g[np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])]
        for _ in range(20): t = (t + (np.bincount(E[:, 0], t[E[:, 1]], m) + np.bincount(E[:, 1], t[E[:, 0]], m)) / np.maximum(np.bincount(E.ravel(), minlength=m), 1)) / 2
        V = V + N * t[g][:, None]
    return V, F


def model(b, joint=JOINT, near=None):
    """左腕から、ひじの模型を作る → (模型, 世界 m → 模型の長さ の倍率, ゆとりのある袖か)"""
    from ..core.geom import Tree
    near = sheaths(b) if near is None else near; r = b.rig; A = turn_("L"); H = lambda n: r.H[r.i[f"{n}.L"]] @ A.T; h = H("Forearm")
    def thick(V, F):
        """ひじの前後の厚み cm"""
        t = Tree(V, F); m = np.abs(V[:, 2] - h[2]) < .01; y = (V[m, 1].max() + V[m, 1].min()) / 2; x = [float(np.ravel(t.ray(np.array([[h[0] + s, y + 1e-5, h[2] + 1e-5]]), np.array([[-np.sign(s), 1e-9, 1e-9]]))[0])[0]) for s in (.3, -.3)]; return 60 - (x[0] + x[1]) * 100
    V, F = surface(b, near); V = V @ A.T; w = thick(V, F)
    loose = False
    if near: q, G = surface(b, []); bare = thick(q @ A.T, G); loose = w - bare > 200 * .6 * TIGHT; w = bare if loose else w      # ゆったりした袖は、中の腕の太さで長さを決める（袖の太さで決めると、骨と合わせる範囲が肩と手首を越える）
    k = 8.7 / w; return Arm(V * k * 100, F, H("UpperArm") * k * 100, h * k * 100, H("Hand") * k * 100, back=joint / 100, size=1. if loose else None), k, loose


def turn_(sd): return np.array([[-1., 0, 0], [0, 0, -1.], [0, -1. if sd == "L" else 1., 0]])      # 世界（x 前・y 左・z 上）→ 模型（x ひじ頭の側・y 横・z 肩の側）。右腕は左右を返す


def shift(b, d):
    """ひじの関節を、前後へ d（m）移す。肩と手首は動かさない"""
    from .hand_form import sync
    r = b.rig
    for sd in "LR":
        h = r.H[r.i[f"Forearm.{sd}"]].copy()
        for i, n in enumerate(r.names):
            if n.endswith(f".{sd}") and n.startswith(NEAR):
                for a in (r.H, r.T):
                    if np.linalg.norm(a[i] - h) < 1e-6 or n.startswith("ElbowBend"): a[i, 0] += d
    sync(r); r.__dict__.pop("_single_pose", None)


def _main(F, m, hot):
    """いちばん広くつながっている布（二重の布・飾りの細片を除く）の点か"""
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]]]); c = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (m, m)), False)[1]; return c == np.bincount(c[hot]).argmax()


def _front(X, K, m, hot, bones):
    """押し合いを決める布の点か。いちばん広くつながった布。表と裏の2枚がある袖（つながっていても、別々でも）は、外の1枚にする"""
    from .cover import _outer, away
    c = _main(K, m, hot); F = K[c[K].all(1)]; o = away(X, bones); inside = (np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]]) * o[F].sum(1)).sum(1) < 0
    if inside.mean() < .35: return c
    use = np.zeros(m, bool); use[K] = True; i = np.flatnonzero(hot & use); return _outer(X, K, m, i, np.linalg.norm(o[i], axis=1), o[i])


def _tidy(p, k, most=4):
    """点 k の骨を、強い順に most 本までにする"""
    n = list(p.W); W = np.stack([np.asarray(p.W[x], float)[k] for x in n], 1); s = W.sum(1); c = np.partition(W, -most, 1)[:, -most][:, None]; W = np.where((W >= c) & (W > 1e-4), W, 0); W *= (s / np.maximum(W.sum(1), 1e-9))[:, None]
    for j, x in enumerate(n):
        if np.abs(W[:, j] - np.asarray(p.W[x], float)[k]).max() > 0: v = np.asarray(p.W[x], float).copy(); v[k] = W[:, j]; p.W[x] = v


def make(b, q):
    from . import fix
    from ..modeling import pair_triangles
    from .cover import crease, press
    from .polish import solve
    from scipy.spatial import cKDTree
    joint = validate(q); r = b.rig; f = b.face; names = sorted({k.rsplit(".", 1)[0] for k in f.keys if re.fullmatch(r"Pose\.elbow\d+\.[LR]", k)}, key=lambda k: int(re.findall(r"\d+", k)[0])); degs = [int(re.findall(r"\d+", k)[0]) for k in names]; out = {}
    if not names: raise ValueError("elbow: この体には、ひじの曲げの補正（Pose.elbow…）がありません")
    near = sheaths(b); L, k, loose = model(b, joint, near); [rings(b, p) for p in near]; parts = [*(b.parts[p.name] for p in near), f]; old = {(p.name, sd, d): bent(b, p, sd, d) for p in parts for sd in "LR" for d in degs}; shift(b, (-L.K[0] / 100 / k) - r.H[r.i["Forearm.L"], 0]); sol = L.solve(degs); cm = 1 / 100
    parts.sort(key=lambda p: p is f); parts.sort(key=lambda p: -int((arm(b, p, "L") & (np.abs(p.V[:, 1] - r.H[r.i["Forearm.L"], 1]) < .06)).sum()) if p is not f else 1); lead = {}      # 押し合いを決める布を先に
    for p in parts:
        g = seams(p); m = g.max() + 1; n = np.maximum(np.bincount(g, minlength=m), 1)[:, None]; mean = lambda X: np.stack([np.bincount(g, X[:, i], m) for i in range(X.shape[1])], 1) / n; F = g[whole(b, sum((arm(b, p, x) & (np.abs(np.abs(p.V[:, 1]) - abs(r.H[r.i["Forearm.L"], 1])) < .05) for x in "LR"), np.zeros(len(p.V), bool))) if p is f else p.T]; F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])]
        for sd in "LR":
            A = turn_(sd) * k; B = turn_(sd); R = SimpleNamespace(i=r.i, H=r.H @ A.T); v = SimpleNamespace(V=p.V @ A.T, W=p.W); X = mean(v.V); on = np.zeros(m, bool); on[g[arm(b, p, sd)]] = True; z = X[:, 2] - L.K[2] * cm; hot = on & (np.abs(z) < REACH[1] * cm); end = .22 * k if loose else (REACH[1] + 5) * cm; near_ = on & (np.abs(z) < end); K = F[near_[F].all(1)]; K = K if sd == "L" else K[:, ::-1]; i = np.flatnonzero(hot)      # 右腕は左右を返して計算するので、面の並びも返す（返さないと表裏が逆になり、向かい合う面を見つけられない）
            if not len(i) or not len(K): continue
            a = np.degrees(np.abs(np.arctan2(X[:, 1] - L.K[1] * cm, X[:, 0] - (L.fr + L.bk) / 2 * cm))); goal, poses, line = {}, {}, None; j, h = r.i[f"Forearm.{sd}"], r.i[f"UpperArm.{sd}"]
            carry = L.carrier(X[i] * 100)      # 運ぶ点は、この部品・側のどの角度でも同じ
            for d in sorted(degs, key=lambda d: abs(d - FOLD)):      # 折り目がはっきり出る角度から。折り目は、どの角度でも布の同じ線にする（角度ごとに決めると、間の角度で布が折り重なる）
                D, P = r.fk(fix.pose_G(r, fix.poses()["elbow90"], float(d), sd), np.zeros((1, 3)))[:2]; D = B @ D @ B.T; P = P @ A.T; rigid = np.where((X[:, 2] > R.H[j, 2])[:, None], X, (X - R.H[j]) @ D[j, 0].T + P[j, 0]); Y = rigid.copy(); y = carry(sol[d]) * cm; e = _ss(EASE if loose else REACH[0], REACH[1], np.abs(z[i]) * 100)[:, None]; Y[i] = y * (1 - e) + rigid[i] * e
                fine = DRAPE if loose else FINE; w = hot * _ss(FINE, 3 * FINE, L.fold(X * 100) * cm); Y = X + solve(X, K, np.full(m, fine), w.astype(float), Y - X); a_, b_ = R.H[h] - R.H[j], D[j, 0] @ (R.H[r.i[f"Hand.{sd}"]] - R.H[j]); a_, b_ = a_ / np.linalg.norm(a_), b_ / np.linalg.norm(b_)
                above = lambda Q, f: Q[:, 2] > np.interp(Q[:, 1], *f[0]) if f else np.ones(len(Q), bool)      # 折り目より肩の側か
                if (sd, d) not in lead:
                    c, f_ = _front(X, K, m, hot, R.H[[h, j, r.i[f"Hand.{sd}"]]]), []; s = c & near_; back = s & (a > 125)
                    if loose: line = line or crease(X / k, Y / k, R.H[j] / k, a_, b_, back); f_ = [(line[0] * k, line[1] * k)]; Z = press(X / k, Y / k, K[c[K].all(1)], R.H[j] / k, a_, b_, _ss(95, 125, a) * s * (1 - _ss(end - .03 * k, end, np.abs(z))), _ss(125, 145, a), line, GAP, _ss(*CUFF, -z / np.linalg.norm(R.H[r.i[f"Hand.{sd}"]] - R.H[j]))) * k      # ゆとりのある袖。布の細かさ・厚みに合わせるので、模型の大きさ（k 倍）でなく、実際の長さで解く
                    else: Z = _part(X, Y, K[c[K].all(1)], R.H[j], a_, b_, back, GAP, .001, f_)
                    q_ = np.flatnonzero(s); u = above(X[q_], f_); lead[sd, d] = f_, [(cKDTree(X[q_[x]]), (Z - Y)[q_[x]]) if x.any() else None for x in (u, ~u)]; Y = np.where(s[:, None], Z, Y); s = near_ & ~c
                else: s = near_
                f_, sides = lead[sd, d]; c = np.flatnonzero(s); u = above(X[c], f_)      # 中の布と肌は、折り目の同じ側の布と同じだけ動かす（反対側の動きが混ざると、折り目から外へ出る）
                for x, tree in zip((u, ~u), sides):
                    if tree and x.any(): q_ = c[x]; w_, o_ = tree[0].query(X[q_], min(3, tree[0].n)); w_, o_ = w_.reshape(len(q_), -1), o_.reshape(len(q_), -1); w_ = 1 / (w_ + 1e-4) ** 2; Y[q_] += (tree[1][o_] * (w_ / w_.sum(1)[:, None])[..., None]).sum(1)
                goal[d] = Y; poses[d] = D, P
            goal, poses = [goal[d] for d in degs], [poses[d] for d in degs]
            _share(v, R, sd, X, K, g, n, goal, poses, hot, ("UpperArm", "Forearm", "ElbowBend")); _tidy(p, np.flatnonzero(hot[g])); go = (near_ if loose else hot)[g]      # 深く曲げると、ゆとりのある袖は手首の近くまで二の腕に触れる
            # 重みの更新後に選び直し、同じ部品・側の曲げ角だけで使い回す。
            at = np.flatnonzero(go)
            skin = _skin(v, R, at)
            ga, rest = g[at], v.V[at]
            offset = rest - X[ga]
            for c, d, (D, P), Y in zip(names, degs, poses, goal):
                e = _back_at(R, D, P, Y[ga] + offset, skin) - rest
                amount = _amounts(b, np.swapaxes(B, 0, 1) @ D @ B)
                me = f"{c}.{sd}"
                e = e @ B / k
                e -= sum((p.keys[key][at] * x for key, x in amount.items()
                          if key != me and key in p.keys and abs(x) > 1e-6), np.zeros_like(e))
                value = np.zeros_like(v.V, dtype=e.dtype)
                value[at] = e / amount[me]
                p.keys[me] = value
                # 実際の骨格で再測定する。左右変換した座標は残さない。
                rot, pos = r.fk(fix.pose_G(r, fix.poses()["elbow90"], float(d), sd), np.zeros((1, 3)))[:2]
                now = _bent_at(p, r, rot, pos, _amounts(b, rot), skin, len(at))
                change = float(np.linalg.norm(now - old[p.name, sd, d][at], axis=1).max())
                out[me] = max(out.get(me, 0), round(change * 1000, 1))
    return out


VEIL, KEEP = .14, .04      # 服の下の肌を描かない範囲（ひじから）と、服の端から残す長さ m


def veil(b, near):
    """ひじを覆う服の下の肌を描かない（点は残す）。前腕が横へねじれる姿では曲げの補正が一部しか効かず、肌と服が別々に動いて、肌が服の外へ出る。透ける服の下は残す → 外した三角の数"""
    from ..core.geom import Tree, normals
    from ..edit import drop
    f = b.face; ok = np.zeros(len(f.V), bool); had = len(f.T); n = normals(f.V, whole(b, np.ones(len(f.V), bool)), seams(f))
    for p in near:
        if not all(m.visible and m.alpha >= 1 and (getattr(m, "model_maps", None) or {}).get("mode") != "BLEND" for m in p.mats): continue
        tree = Tree(p.V, p.T)
        for sd in "LR":
            on = arm(b, p, sd)
            if not on.any(): continue
            y = np.abs(p.V[on, 1]); a, h = np.abs(f.V[:, 1]), abs(b.rig.H[b.rig.i[f"Forearm.{sd}"], 1]); i = np.flatnonzero(arm(b, f, sd) & (np.abs(a - h) < VEIL) & (a > y.min() + KEEP) & (a < y.max() - KEEP))
            if len(i): t = np.ravel(tree.ray(f.V[i] - n[i] * .004, n[i] + 0., SLEEVE)[0]); ok[i[np.isfinite(t) & (t < SLEEVE)]] = True
    if ok.any(): drop(f, ok)
    return had - len(f.T)


def apply(b, q):
    """組み上がった人物へ当てる → 補正ごとの、曲げた形が動いた量の最大 mm"""
    from . import turn
    near = {b.face.name, *(p.name for p in sheaths(b))}; was = {p.name: dict(p.nkeys or {}) for p in b.parts.values() if p.name in near}; loose = [p for p in b.parts.values() if p.name not in near and p.W and len(p.V) and any(((np.abs(p.V[:, 1] - b.rig.H[b.rig.i[f"Forearm.{s}"], 1]) < .03) & arm(b, p, s)).sum() >= 24 for s in "LR")] if len(near) == 1 else []; bare = {n for n in near if b.parts[n].N is None}; out = make(b, q)      # 輪を足した服は、部品ごと替わる
    mine = lambda k: "Pose.elbow" in k
    for n, w in was.items():
        p = b.parts[n]
        if w or p is b.face or n in bare: turn.set(b, part=None if p is b.face else p); p.nkeys = {k: v for k, v in w.items() if not mine(k)} | {k: v for k, v in (p.nkeys or {}).items() if mine(k)}
    for p in loose: w = dict(p.nkeys or {}); turn.set(b, part=p); p.nkeys = {k: v for k, v in w.items() if not mine(k)} | {k: v for k, v in (p.nkeys or {}).items() if mine(k)}      # 広く垂れる袖は骨の動きだけに任せ、関節が動いた分の陰影の向きだけ合わせる。沿う服の上に重ねた飾りは、そのまま
    veil(b, [b.parts[n] for n in near if n != b.face.name]); b.rig.__dict__.pop("_single_pose", None); return out
