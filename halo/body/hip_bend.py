# Copyright (c) 2026 Lida
"""股の曲がり方。立ち姿の形と骨の重みは変えず、股の曲げの補正 Pose.hip_… を、骨と肉の模型（hip_flesh.py）で解いた形から作り直す。outline.json の hip に書く。試験は tests/hip_bend_check.py

  {"hip": {"fine": 1.7}}
    fine    模型の格子の間隔（1.3〜2.2。ももの骨を 38 とした長さ、およそ cm）。小さいほど細かく、時間が掛かる
    only    作り直す動きだけを書く（["前", "後ろ", "横"]）。省くと全部

これまでの補正は、皮膚だけを張る計算だった。肉の量を持たないので、脚を90度上げると、付け根の手前の皮膚が骨のすぐ上まで沈んで、ももの上側がへこんで見えた。横は45度・後ろは25度までしか無く、180度近い開脚では、そこで止まった形が引き伸ばされていた。
作り方：前 45・90・130度（片脚と両脚）、後ろ 25・50度、横 66・88度（開くほど外へ回し、88度では ひざが上を向く）、斜め（しゃがんでひざを開く向き 90・130度、あぐらの向き 90・115度。片脚と両脚）の形を模型で解く → 骨で動かした形との差を、骨の回転を逆にたどって休止の形へ戻し、補正にする。
横は、45度までの形を変えない（crease・straddle で整えた形をそのまま使い、その先だけを模型の形へつなぐ）。横88度と後ろ50度は、これまでに無かった補正（hip_wide88・hip_rear50）。45度・25度の補正に足して使う。これを持たない体の動きは変わらない（rig.deep が印）。
肌に沿う布（下ばき・タイツ）は、同じ肉の動きで一緒に運ぶ。組み上がった体の最後（ひざ・ひじの後）に当てる（halo/person.py）"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..core.geom import follow_normals, normals, unit, weld
from . import hip_flesh as M

ss = M.ss
FINE = 1.7, 1.3, 2.2
MOVES = {"前": "hip_fwd", "後ろ": "hip_back", "横": "hip_out"}
MID = 67, 110, 66         # 両隣の補正の間を埋める角度
NAMED = {("hip_fwd", 67): "hip_mid67", ("hip_fwd", 110): "hip_mid110", ("hip_out", 66): "hip_fan66", ("hip_out", 88): "hip_wide88", ("hip_back", 50): "hip_rear50"}      # fix.deep の名前
SKEW = {"hip_squat": (.15, 20.), "hip_diag": (.5, 45.)}      # 斜めの向き：横の割合（fix.deep の mix の真ん中）と、90度のときに ももを外へ回す角度
PAIR = [(k, d) for k, D in (("hip_fwd", (45, 90, 130)), ("hip_squat", (90, 130)), ("hip_diag", (90, 115))) for d in D]      # 両脚を一緒に曲げたときの分（.LR）を持つ補正
USED = {"mid": "hip_fwd", "fan": "hip_out", "wid": "hip_out", "rea": "hip_back", "squ": "hip_squat", "dia": "hip_diag"}
LIMB = -28., -17.       # 模型の形を使う範囲の下の端。ここから効かせ始め、ここで全部
WAIST = (6., 12.5), (2.5, 7.)      # 上の端（体の前・後ろ）。腰の後ろは骨盤に留めたまま（steady.py）なので、低い所で終える
SOFT = 6.               # 比べる相手の「骨で動かした形」の、重みをならす長さ
SIDE = 1.3              # まん中で、左右の補正を受け渡す幅
CALM = 2.6              # 補正の量をならす長さ（模型の座標）
SPAN = 5., 6.           # 股の底のあたりでならす長さ。5 は肌を横へ開いたときと、布を前後へ曲げたとき（お尻の間も）、6 は布を横へ開いたとき。布は肌の細かい凹みを拾わず、張ってまたぐ
ONTO = .08              # 肌の動きがこの割合を超えた所から、布は下の肌へすっかり載せる
HEM = .8                # 布の、ほかの所でならす長さ。長くすると、裾が肌から離れる
FLANK = 9., (7., 10.), 1., (6., 12.)      # 横や斜めへ開いたとき、腰の外側（もう片方の端）でならす長さと、その範囲：まん中からの遠さ・高さの中心・上下の幅。短いと、縮んだ皮膚がつままれたような鋭い溝になる
PLEAT = (13., 17., 22., 28.), 35., 3.      # 腰の外側で、動かした後の形そのものから消す、折れの細かさ。内へ 35度より深い折れ目が、合わせて 3 より長く残っていれば、次の長さへ強める。ならす相手（骨だけで動かした形）がもう鋭く折れている体でも、溝が残らないように
LEAST = .5              # これより小さい陰影のずれは直さない（度）


def validate(q):
    if not isinstance(q, dict) or set(q) - {"fine", "only"}: raise ValueError("outline の hip に書けるのは fine・only です")
    h = q.get("fine", FINE[0]); o = q.get("only", list(MOVES))
    if isinstance(h, bool) or not isinstance(h, (int, float)) or not FINE[1] <= h <= FINE[2]: raise ValueError(f"outline の hip.fine（格子の間隔）は {FINE[1]}〜{FINE[2]} です（今 {h}）")
    if not isinstance(o, list) or not o or set(o) - set(MOVES): raise ValueError(f"outline の hip.only は {'・'.join(MOVES)} から選びます（今 {o}）")
    return float(h), o


def fits(b):
    """この体で解けるか（股の面と、股の補正を持つか）"""
    from . import groin
    return hasattr(b, "drive") and all(f"Pose.hip_{n}.{s}" in b.face.keys for n in ("fwd45", "fwd90", "fwd130", "back25", "out45") for s in "LR") and groin.crotch(b.face) is not None


class Skin:
    """人物 b の股まわりを、模型の座標（股の関節が原点、ももの骨が 38）にした物"""
    def __init__(s, b):
        from . import groin
        s.b, r, p = b, b.rig, b.face; J, K = (np.asarray(r.H[r.i[n]], float) for n in ("UpperLeg.L", "LowerLeg.L")); s.J, s.u = J, float(np.linalg.norm(J - K)) / 38.; T = getattr(b, "skin_T", None); T = np.asarray(p.T if T is None else T); g = p.weld if p.weld is not None else weld(p.V, 1e-6); first, at = np.unique(g, return_index=True)[1], np.unique(g, return_inverse=True)[1].ravel()
        s.V = (np.asarray(p.V, float)[first] - J) / s.u; F = at[T]; s.F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])]; s.knee, s.mid, s.cr = (K - J) / s.u, -J[1] / s.u, (groin.crotch(p) - J[2]) / s.u; keep = np.abs(s.V[:, 2]) < 45; s.F = s.F[keep[s.F].all(1)]; s.first, s.at = first, at

    def local(s, V): return (np.asarray(V, float) - s.J) / s.u


def twist(deg):
    """横へ deg 度開くとき、ももを外へ回す角度。姿勢の部品（quality/pose.py の apart）と同じ"""
    from ..quality.pose import OPEN
    return float(np.interp(deg, OPEN[0], OPEN[1]))


def path(kind, top):
    """動き kind の道筋。戻り値 t（0〜1）→ (ももの振り, 外回し)"""
    if kind in SKEW: s, tw = SKEW[kind]; return lambda t: (M.rot((s ** .5, -(1 - s) ** .5, 0), t * top), tw * t * top / 90)
    ax, sg = {"hip_fwd": ((0, 1, 0), -1), "hip_back": ((0, 1, 0), 1), "hip_out": ((1, 0, 0), 1)}[kind]
    return lambda t: (M.rot(ax, sg * t * top), twist(t * top) if kind == "hip_out" else 0.)


def pose(b, knee, kind, deg, both, top=None):
    """模型と同じ姿勢 → {骨: 親から見た回転}（左、both なら右も）"""
    R, tw = path(kind, deg)(1.); L = R @ M.rot(knee / np.linalg.norm(knee), -tw); S = np.diag([1., -1, 1]); return {"UpperLeg.L": L, **({"UpperLeg.R": S @ L @ S} if both else {})}


def stand(rig, kind, deg, side):
    """片脚（side が "LR" なら両脚）を、模型と同じ向きへ動かした骨の (回転, 位置)"""
    from ..quality.pose import world
    L = pose(None, np.asarray(rig.H[rig.i["LowerLeg.L"]] - rig.H[rig.i["UpperLeg.L"]], float), kind, deg, False)["UpperLeg.L"]; S = np.diag([1., -1, 1]); return rig.fk(world(rig, {f"UpperLeg.{a}": L if a == "L" else S @ L @ S for a in side}), np.zeros((1, 3)))[:2]


def _mix(p, r, D):
    A = np.zeros((len(p.V), 3, 3))
    for n, w in p.W.items(): w = np.asarray(w, float); i = np.flatnonzero(w); A[i] += w[i, None, None] * D[r.i[n], 0]
    return A


def _bones(p, r, D, P, W=None):
    """骨だけで動かした形。W を書くと、その重みで動かす"""
    V = np.asarray(p.V, float); o = np.zeros_like(V)
    for n, w in (W or p.W).items(): w = np.asarray(w, float); i = np.flatnonzero(w); j = r.i[n]; o[i] += w[i, None] * ((V[i] - r.H[j]) @ D[j, 0].T + P[j, 0])
    return o


def _mesh(p, s, face):
    """ならす計算に使う網目 → (点 m, 面, 部品の点 → まとめた点)。肌は、服で隠して外した面も入れる"""
    if face: return s.V * s.u, s.F, s.at
    g = np.unique(p.weld if p.weld is not None else weld(p.V, 1e-6), return_index=True, return_inverse=True); F = g[2].ravel()[np.asarray(p.T)]; return np.asarray(p.V, float)[g[1]], F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])], g[2].ravel()


def _soft(net, W, w, wave):
    """骨の重みを、網目の上で広くならした物。骨の重みは股の底で左脚と右脚に急に切り替わるので、そのまま動かした形には折り目がある。ならした重みで動かした形は、なめらか"""
    from .polish import solve
    V, F, at = net; n = list(W); q = np.zeros((len(V), len(n))); q[at] = np.stack([np.asarray(W[k], float) for k in n], 1); v = np.zeros(len(V)); v[at] = w; o = np.concatenate([solve(V, F, np.full(len(V), wave), np.clip(v * 4, 0, 1), of=np.pad(q[:, i:i + 3], ((0, 0), (0, max(0, i + 3 - len(n))))))[:, :len(n) - i] for i in range(0, len(n), 3)], 1).clip(0); o /= np.maximum(o.sum(1, keepdims=True), 1e-9); return {k: o[at, i] for i, k in enumerate(n)}


def _calm(net, e, w, wave):
    """動いた量 e（なめらかに動かした形からの差）を、網目の上でならす。格子の跡と、折れ目の奥で細かく折り重なる所を消す。布は長めにならして、股の底をまたいで張る"""
    from .polish import solve
    V, F, at = net; q = np.zeros((len(V), 3)); q[at] = e; v = np.zeros(len(V)); v[at] = w; return solve(V, F, wave, np.clip(v * 4, 0, 1), of=q)[at]


def _creased(net, to, where):
    """動かした形 to の、内へ鋭く折れる辺の長さ m。where が半分より大きい所だけ。立ち姿からある折れは数えない"""
    V, F, at = net; Y, k = np.zeros_like(V), np.zeros(len(V)); Y[at] = to; k[at] = where; F = F[(k[F] > .5).all(1)]; n = len(F)
    if n < 2: return 0.
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); q = np.sort(e, 1); f = np.tile(np.arange(n), 3); far = np.concatenate([F[:, 2], F[:, 0], F[:, 1]]); o = np.lexsort((q[:, 1], q[:, 0])); q, f, far = q[o], f[o], far[o]; i = np.flatnonzero((q[1:] == q[:-1]).all(1)); a, b, c = f[i], f[i + 1], far[i + 1]
    def fold(X): N = unit(np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]])); d = np.degrees(np.arccos(np.clip((N[a] * N[b]).sum(1), -1, 1))); return np.where(((X[c] - X[F[a, 0]]) * N[a]).sum(1) > 0, d, -d)
    x = fold(Y); h = (x > PLEAT[1]) & (x > fold(V) + 20); return float(np.linalg.norm(Y[q[i[h], 0]] - Y[q[i[h], 1]], axis=1).sum())


def _under(s, X):
    """布の点の真下の肌 → (三角の番号, 面の中の割合, 面からの向き)"""
    from ..core.geom import Tree
    q, t = Tree(s.V, s.F).near(X); a, b, c = (s.V[s.F[t, k]] for k in range(3)); u, v, n = b - a, c - a, np.cross(b - a, c - a); d = np.maximum((n * n).sum(1), 1e-12); h = q - a; g2 = (np.cross(u, h) * n).sum(1) / d; g1 = (np.cross(h, v) * n).sum(1) / d; return t, np.clip(np.stack([1 - g1 - g2, g1, g2], 1), 0, 1)


def _over(s, X, near, V):
    """肌が V（m）へ動いたとき、布の点の行き先。真下の面と一緒に回り、面からの遠さは変えない"""
    t, g = near; T = s.F[t]; frame = lambda W: (lambda u, n: np.stack([u, np.cross(n, u), n], -1))(unit(W[T[:, 1]] - W[T[:, 0]]), unit(np.cross(W[T[:, 1]] - W[T[:, 0]], W[T[:, 2]] - W[T[:, 0]]))); A, B = frame(s.V), frame(V); c0, c1 = np.einsum("nk,nkj->nj", g, s.V[T]), np.einsum("nk,nkj->nj", g, V[T]); return c1 + np.einsum("nij,nkj,nk->ni", B, A, X - c0) * s.u


def make(b, q, say=False):
    from ..quality.pose import world
    from . import fix
    from .hips import tight
    h, only = validate(q); r = b.rig; s = Skin(b); flip = np.array([1., -1, 1]); up = lambda X: (X - [0, s.mid, 0]) * flip + [0, s.mid, 0]
    jobs = [j for j in (("hip_fwd", (45, 67, 90, 110, 130), False), ("hip_fwd", (45, 67, 90, 110, 130), True), ("hip_back", (25, 50), False), ("hip_out", (66, 88), True), *((k, d, both) for k, d in (("hip_squat", (90, 130)), ("hip_diag", (90, 115))) for both in (False, True))) if j[0] in {MOVES[k] for k in only} or j[0] in SKEW and {"前", "横"} <= set(only)]
    def one(j): kind, D, both = j; m = M.Hip(s.V, s.F, s.knee, s.mid, s.cr, both, h=h); o = m.solve(path(kind, D[-1]), [d / D[-1] for d in D], say=say); return m, {d: o[d / D[-1]] for d in D}
    with ThreadPoolExecutor(len(jobs)) as ex: done = list(ex.map(one, jobs))
    parts = [b.face, *tight(b)]; old = {id(p): {k: np.asarray(v, float) for k, v in p.keys.items() if k.startswith("Pose.hip")} for p in parts}; r.deep = True; r.__dict__.pop("_single_pose", None); gave = {}; skin = {}
    poses = [(kind, d, both) for kind, degs, both in jobs for d in degs]; at = {j: r.fk(world(r, pose(b, s.knee, *j)), np.zeros((1, 3)))[:2] for j in poses}; sols = {(kind, d, both): (m, sol[d]) for (kind, degs, both), (m, sol) in zip(jobs, done) for d in degs}
    for p in parts:
        X = s.local(p.V); face = p is b.face
        net = _mesh(p, s, face); q_ = s.V if face else s.local(net[0]); floor = 1 - ss(5., 9., np.sqrt((q_[:, 1] - s.mid) ** 2 + (np.maximum(q_[:, 2] - s.cr - 1, 0) * .6) ** 2 + (np.maximum(s.cr - 1.5 - q_[:, 2], 0) * 1.6) ** 2)); coarse = 1.4 * float(np.median(np.linalg.norm(q_[net[1][:, 0]] - q_[net[1][:, 1]], axis=1))); floor = floor if face else np.maximum(floor, 1 - ss(3., 7., np.hypot(q_[:, 1] - s.mid, np.maximum(s.cr - 1.5 - q_[:, 2], 0) * 1.6))); wave = {o: ((CALM if face else HEM) + ((SPAN[0 if face else 1] if o else CALM if face else SPAN[0]) - (CALM if face else HEM)) * floor).clip(coarse if face else 0) * s.u for o in (False, True)}; flank = ss(*FLANK[1], np.abs(q_[:, 1] - s.mid)) * (1 - ss(*FLANK[3], np.abs(q_[:, 2] - FLANK[2]))); wave[True] = np.maximum(wave[True], wave[True] * (1 - flank) + FLANK[0] * s.u * flank) if face else wave[True]      # 布は、ならした肌の上へ載せるだけ。布だけを別にならすと、縁が肌に埋もれる
        if not face: near = _under(s, X)
        z, y = X[:, 2], X[:, 1] - s.mid; front = ss(-9., 9., X[:, 0]); reach = ss(*LIMB, z) * (1 - ss(0, 1, (z - (WAIST[1][0] + (WAIST[0][0] - WAIST[1][0]) * front)) / ((WAIST[1][1] - WAIST[1][0]) + ((WAIST[0][1] - WAIST[0][0]) - (WAIST[1][1] - WAIST[1][0])) * front))); low = 1 - ss(s.cr - 3, s.cr - 1, z); wide = np.maximum(SIDE * (1 - low), 1e-3); left = np.where(np.abs(y) < 1e-4, .5, ss(-1, 1, y / wide)); new = {}; slow = _soft(net, p.W, reach, SOFT * s.u); pleat = ss(*FLANK[1], np.abs(y)) * (1 - ss(*FLANK[3], np.abs(z - FLANK[2])))
        for j in poses:
            kind, d, both = j; m, x = sols[j]; D, P = at[j]; base = _bones(p, r, D, P); A = _mix(p, r, D); amount = {f"Pose.{k}": float(np.ravel(v)[0]) for k, v in fix.drive(r, D).items()}; was = sum((x_ * amount.get(k, 0.) for k, x_ in old[id(p)].items()), np.zeros_like(X))
            even = _bones(p, r, D, P, slow); still = base + np.einsum("nij,nj->ni", A, was)      # 差をならす相手（なめらかな重みで動かした形）と、これまでの形
            # 片脚だけの形は、反対側へ まん中から少し先まで（反対の ももは動かない）。両脚の形は、左半分を左右に返して使う
            w = reach * (1 if both else ss(-4.5, -1.5, y) * np.where(y > -1e-4, 1, (z > s.cr) if face else ss(s.cr - 1.6, s.cr - .6, z))); i = np.flatnonzero(w > 0); to = still.copy()
            if face:
                def go(Q): return m.carry(Q, x)
                Y = X[i].copy()
                if both: a = y[i] >= -1e-6; Y[a] = go(X[i[a]]); Y[~a] = up(go(up(X[i[~a]]))) if (~a).any() else 0
                else: Y = go(X[i])
                Y = Y * s.u + s.J
            else:
                Y = _over(s, X, near, skin[j])[i]; w = np.where(w > 0, ss(0, ONTO, w), 0)      # 肌の側でもう弱めてあるので、布は肌へそのまま載せる。二重に弱めると、上の縁が肌に埋もれる
            to[i] += w[i, None] * (Y - to[i]); to = even + _calm(net, to - even, w, wave[kind == "hip_out" or kind in SKEW])
            if face and (kind == "hip_out" or kind in SKEW):
                raw = to
                for long in PLEAT[0]:
                    to = _calm(net, raw, w * pleat / 4, np.full(len(net[0]), long * s.u))
                    if _creased(net, to, pleat) / s.u <= PLEAT[2]: break
            e = was.copy(); e[i] = np.linalg.solve(A[i], (to[i] - base[i])[..., None])[..., 0]; new[j] = e
            if face: skin[j] = to[s.first]
        from scipy.spatial import cKDTree
        far, mirror = cKDTree(p.V).query(p.V * flip); same = far < 1e-5; side = {"L": left[:, None], "R": 1 - left[:, None]}; p.keys.update({f"Pose.{n}.{a}": np.zeros_like(X) for n, k_ in fix.deep().items() if k_["group"].split("_")[1][:3] in USED and USED[k_["group"].split("_")[1][:3]] in {j[0] for j in poses} for a in (("L", "R", "LR") if "both" in k_ else ("L", "R"))})
        for j in sorted(poses, key=lambda j: (j[0] in SKEW, j[0], j[2] and j[0] != "hip_out", j[1] in MID, j[1])):      # 両隣の補正を先に決めてから、途中の角度の残りを決める。片脚 → 両脚の順
            kind, d, both = j; name = f"Pose.{NAMED.get((kind, d), f'{kind}{d}')}"; amount = {f"Pose.{k}": float(np.ravel(v)[0]) for k, v in fix.drive(r, at[j][0]).items()}; pair = both and (kind == "hip_fwd" or kind in SKEW); mine = [name + ".LR"] if pair else [name + ".L"] if not both else [name + ".L", name + ".R"]; e = new[j] - sum((np.asarray(p.keys[k], float) * v for k, v in amount.items() if k in p.keys and k not in mine), np.zeros_like(X)); v = amount[mine[0]]
            if both: e = np.where(same[:, None], (e + e[mirror] * flip) / 2, e)      # 三角の割り方が左右で違う分の、わずかな差をならす
            if pair: p.keys[mine[0]] = e / v
            elif both: [p.keys.__setitem__(f"{name}.{a}", e / v * f) for a, f in side.items()]
            else: p.keys[name + ".L"] = e / v; p.keys[name + ".R"] = (e / v)[mirror] * flip
        for k in [k for k in p.keys if k.startswith("Pose.hip_")]: p.keys[k] = np.asarray(p.keys[k], np.float32)
        gave[p.name] = round(float(max(np.abs(p.keys[k] - v).max() for k, v in old[id(p)].items() if k in p.keys)) * 1000, 1)
    r.__dict__.pop("_single_pose", None); return gave, {f"{k}{'両脚' if both else ''}": m.info for (k, _, both), (m, _) in zip(jobs, done)}


def shade(nk, w, n):
    """陰影の直し nk を、補正の量 w で効かせた合計（描画と同じ足し方。名前の * は、途中の角度で山になる分）"""
    o = np.zeros((n, 3)); f = lambda k: w.get(k, 0.)
    for k, (i, d) in nk.items():
        a, m, c = k.partition("*"); v = f(a) if not m else 4 * f(a) * (f(c) if c else (1 - f(a)) * (not any(n.startswith(a + "*") and not n.endswith("*") and f(n.partition("*")[2]) > 0 for n in nk)))
        if abs(v) > 1e-4: o[i] += d * v
    return o


def light(b, p):
    """股を動かしたときの、陰影の向きの直し（Part.nkeys）を、新しい形から作り直す"""
    from ..quality.pose import world
    from . import drive, fix, turn
    if p.N is None or getattr(p, "nkeys", None) is None: return
    was = dict(p.nkeys); hip = lambda k: "Pose.hip_" in k; new = dict(turn.set(b, part=None if p is b.face else p)); nk = {k: v for k, v in was.items() if not hip(k)} | {k: v for k, v in new.items() if hip(k)}; g = np.asarray(p.weld if p.weld is not None else weld(p.V, 1e-6)); n0 = normals(p.V, p.T, g); own = lambda X: follow_normals(unit(p.N), n0, normals(X, p.T, g)); s = Skin(b); r = b.rig
    z = s.local(p.V)[:, 2]; moved = np.zeros(len(z), bool)      # 直すのは、股の補正が動かす高さだけ。腰から上（顔や胸）の向きは、形と違う所を見るように決めてあるので触らない
    for k in p.keys:
        if k.startswith("Pose.hip_"): moved |= np.abs(np.asarray(p.keys[k])).max(1) > 2e-4
    top = float(z[moved].max()) if moved.any() else -99.; low = (ss(-34, -30, z) * (1 - ss(top - 5, top, z)))[:, None]
    def full(k): i, d = nk.get(k, (np.zeros(0, int), np.zeros((0, 3)))); o = np.zeros((len(p.V), 3)); o[i] = d; return o
    for n, q in fix.deep().items():
        if "end" in q or "mix" in q: continue      # 途中の角度の陰影は、turn.set が両隣の間の直しとして持つ
        kind = "hip_out" if q["group"] == "hip_wide" else "hip_back"; first = f"{kind}{q['start']}"
        for a in "LR":
            k = f"Pose.{n}.{a}"
            if k not in p.keys: continue
            def at(deg):
                D, P = stand(r, kind, deg, a); w = {x: float(np.ravel(v)[0]) for x, v in drive(r, D).items()}; return turn.gap(p, r, D, P, w, g, own)[0] * low, w
            def put(name, x): i = np.flatnonzero(np.linalg.norm(x, axis=1) > np.radians(LEAST)); nk[name] = i, x[i]
            base = full(f"Pose.{first}.{a}"); put(k, at(q["deg"])[0] - base); x, w = at((q["start"] + q["deg"]) / 2); v = w[k]; put(f"{k}*", (x - base - full(k) * v) / (4 * v * (1 - v)))
    for n, q in fix.deep().items():      # 斜めの向き。前と横の直しを足しても残る分だけ
        for a in "LR" if "mix" in q else ():
            k = f"Pose.{n}.{a}"
            if k not in p.keys: continue
            D, P = stand(r, q["group"], q["deg"], a); w = {x: float(np.ravel(v)[0]) for x, v in drive(r, D).items()}; x = (turn.gap(p, r, D, P, w, g, own)[0] - shade(nk, w, len(p.V))) * low / max(w[k], .5); i = np.flatnonzero(np.linalg.norm(x, axis=1) > np.radians(LEAST)); nk[k] = i, x[i]
    for kind, deg in PAIR:      # 両脚を一緒に曲げたとき。左右それぞれの直しを足しても残る分（股の底と、お尻の間）
        k = f"Pose.{kind}{deg}.LR"
        if k not in p.keys: continue
        D, P = stand(r, kind, deg, "LR"); w = {x: float(np.ravel(v)[0]) for x, v in drive(r, D).items()}; x = (turn.gap(p, r, D, P, w, g, own)[0] - shade(nk, w, len(p.V))) * low / max(w[k], .5); i = np.flatnonzero(np.linalg.norm(x, axis=1) > np.radians(LEAST)); nk[k] = i, x[i]
    p.nkeys = nk


def apply(b, q, say=False):
    """人物 b の股の補正を作り直す。戻り値は {部品: 補正がいちばん変わった量 mm}"""
    if not fits(b): raise ValueError("hip: この体では、股の曲がり方を作り直せません（股の面か、股の曲げの補正 Pose.hip_… がありません）")
    from .hips import tight
    gave, info = make(b, q, say)
    for p in [b.face, *tight(b)]: light(b, p)
    b.rig.__dict__.pop("_single_pose", None); b.hip_info = info; return gave
