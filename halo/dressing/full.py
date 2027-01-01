# Copyright (c) 2027 Lida
"""全身の着替え：長手袋・段スカート・胴着を順に脱ぎ、着る。場面ごとの記録を、作品の人物の上で再生する。

work/dressing/<作品>/take/全身/<場面>.npz に体の動きと布の点、.pkl に足す部品・隠す部品がある。場面どうしは姿勢をつなぎ、手に持った服は脇へ放って床に残す。
動画は scene.py、ゲームは live.py、GLB は glb.py が、ここの Outfit を使う。時刻ごとに何を出すかは look() の1か所で決める"""
import copy, json, pickle
import numpy as np
from scipy.spatial import cKDTree
from ..core.geom import Tree, normals
from ..core.render import ptr
from ..move.tools import slerp, ss5
from . import scene, take as store
OFF = ("offL", "offR", "skirt_off", "bodice_off"); ON = ("bodice_on", "skirt_on", "onL", "onR")
ACTS = {"全部脱ぐ": OFF, "全部着る": ON, "手袋を外す": OFF[:2], "スカートを脱ぐ": OFF[2:3], "胴着を脱ぐ": OFF[3:], "胴着を着る": ON[:1], "スカートを着る": ON[1:2], "手袋をはめる": ON[2:]}
STATE = "インナー"; GAP = .5; PRE = "全身."; INNER = "AFXF_Dress_inner"; ARM = "AFXF_Dress_arm"; FLOOR = -.075
SLOT = dict(offL=(.34, -.40, .13), offR=(.38, .42, .13), bodice_off=(.10, -.62, 1.), bodice_on=(.10, -.62, 1.), onL=(.34, -.40, .13), onR=(.38, .42, .13))      # 床に置く所（前・左 m）と、つぶれる割合
PAIR = dict(onL="offL", onR="offR", bodice_on="bodice_off"); BODY = ("腕の肌", "インナー", "肌の帯")


def home(folder): return store.home(folder) / "全身"


def ready(folder): return all((home(folder) / f"{n}.npz").is_file() for n in OFF + ON)


class Clip:
    """1つの場面"""
    def __init__(s, f):
        Z = np.load(f); i = json.loads(str(Z["info"])); s.fps, s.n, s.bones = i["fps"], i["frames"], i["bones"]; s.D, s.P, s.rest = Z["D"].astype(float), Z["P"].astype(float), Z["rest"].astype(float); s.seconds = (s.n - 1) / s.fps; s.V = {a: (Z[f"V{k}"], Z[f"N{k}"], Z[f"o{k}"].astype("f4")) for a, k in i["parts"].items()}; s.pull = Z["pull"] if "pull" in Z.files else None
        with open(f.with_suffix(".pkl"), "rb") as h: s.__dict__.update(pickle.load(h))

    step = store.Take.step

    def order(s, names):
        """骨の並びをそろえる（場面ごとに、別の時に記録していることがある）"""
        if s.bones == names: return
        k = {n: i for i, n in enumerate(s.bones)}; lost = [n for n in names if n not in k]
        if lost or len(names) != len(k): raise ValueError(f"全身の着替えの記録どうしで、骨が違います（{(lost or [n for n in k if n not in names])[0]}）。全部の場面を記録し直します")
        i = [k[n] for n in names]; s.D, s.P, s.rest, s.bones = s.D[i], s.P[i], s.rest[i], list(names)

    def points(s, n, t):
        V, N, o = s.V[n]; i, u = s.step(t); mix = lambda A: A[i] * np.float32(1 - u) + A[i + 1] * np.float32(u); return mix(V) * np.float32(store.STEP) + o, mix(N) * np.float32(1 / 127)


class Outfit:
    def __init__(s, base, folder, wear=None):
        if not ready(folder): raise ValueError(f"全身の着替えの記録が {home(folder)} にありません。python -m halo dressing {folder} --act 全身 --take で作るか、記録のある端末から take フォルダごと写します")
        s.base, s.rig = base, base.rig; s.wear = wear or scene.Wear(base, folder); s.clips = {n: Clip(home(folder) / f"{n}.npz") for n in OFF + ON}; r = s.rig; C = s.clips["offL"]; H = np.asarray(r.H, float)
        lost = [n for n in C.bones if n not in r.i]; far = [n for k, n in enumerate(C.bones) if n in r.i and np.linalg.norm(H[r.i[n]] - C.rest[k]) > 5e-4]; bad = lost + [n for n in far if not n.startswith(("Halo_", "Hair", "Skirt", "Head_Hair", "Quill", "Wing"))]
        if bad: raise ValueError(f"全身の着替えの記録が、今の人物と合いません：骨 {bad[0]} の位置が違います")
        s.soft = {r.i[n] for n in far}; s.idx = {n: k for k, n in enumerate(C.bones)}; [K.order(C.bones) for K in s.clips.values()]; s.parts, s.move, s.still = {}, {}, {}; s.on, s.hid, seen = None, set(), {}; s.laid, s.last = {}, {}
        for c, K in s.clips.items():
            s.move[c], s.still[c] = {}, {}
            for kind, L in (("move", K.move), ("still", K.still)):
                for n, p in L.items():
                    k = (kind, n, np.asarray(p.V).tobytes(), np.asarray(p.T).tobytes()) if kind == "still" else None
                    if k in seen and k: s.still[c][n] = seen[k]; continue
                    q = s.adopt(p, f"{PRE}{c}.{n}", kind == "move"); s.parts[q.name] = q; getattr(s, kind)[c][n] = q.name
                    if k: seen[k] = q.name
        s.naked(); s.skin()

    def adopt(s, p, name, moving):
        """記録の部品 → 描ける部品。材質は、作品の同じ部品の物を使う"""
        q = copy.copy(p); q.name = name; stem = p.name.split(".")[0]; o = s.base.parts.get(stem)
        if o is not None and len(o.mats) == len(p.mats): q.mats = o.mats
        q.V = np.asarray(q.V, "f4"); q.W = {} if moving else {b: w for b, w in p.W.items() if b in s.rig.i}
        if moving: q.N = None
        return q

    def naked(s):
        """脱いだ姿のインナーと胸元の肌。どの動きにも付いて行けるよう、作品の体から重みと曲げの補正を写す"""
        f = s.base.face; X = np.asarray(f.V, float); tr = cKDTree(X); K = s.clips["bodice_off"]; V1, T1, _, _ = K.tuck; s.bare = []
        for n, V, T in (("インナー", V1 + .0016 * normals(V1, T1, None), T1), ("肌の帯", None, None)):
            p = s.parts[s.move["bodice_off"][n]]; q = copy.copy(p); q.name = f"{PRE}素.{n}"
            if V is None: V, T = s.stand(n), p.T
            d, j = tr.query(np.asarray(V, float), 4); w = 1 / (d + .001) ** 2; w /= w.sum(1)[:, None]; q.V, q.T = V.astype("f4"), np.asarray(T); q.N = normals(q.V, q.T, None).astype("f4"); q.mat = np.zeros(len(T), int) if len(q.mat) != len(T) else q.mat
            q.W = {b: (np.asarray(x)[j] * w).sum(1).astype("f4") for b, x in f.W.items() if np.any(np.asarray(x)[j])}; q.keys = {k: (np.asarray(x)[j] * w[..., None]).sum(1).astype("f4") for k, x in f.keys.items() if k.startswith("Pose") and np.any(x)}; q.nkeys = {}; s.parts[q.name] = q; s.bare.append(q.name)
        s.bare += [s.still["bodice_off"][n] for n in s.still["bodice_off"]]

    def stand(s, n):
        """動く部品の終わりの形を、骨盤に対して立ち姿へ戻した物"""
        K = s.clips["bodice_off"]; V, _ = K.points(n, K.seconds); c = s.idx["UpperChest"]; return (V - K.P[c, -1]) @ K.D[c, -1] + s.rig.H[s.rig.i["UpperChest"]]

    def skin(s):
        """服の下の肌を内側へ引っ込める差。手袋の縁（左右）と、インナーの下"""
        f = s.base.face; X = np.asarray(f.V, float); N = np.asarray(f.N if f.N is not None else normals(f.V, f.T, f.weld), float); N /= np.maximum(np.linalg.norm(N, axis=1), 1e-9)[:, None]; tr = cKDTree(X); K = s.clips["bodice_off"]; V, T, lim, low = K.tuck; z = (X[:, 2] > low + .004) & (X[:, 2] < 1.3) & (abs(X[:, 1]) < .24); i = np.flatnonzero(z); d = np.linalg.norm(Tree(V.astype(float), T).near(X[i])[0] - X[i], axis=1); top = lim[cKDTree(V).query(X[i])[1]]; i = i[(d < .016) & (X[i, 2] < top)]; m = np.zeros_like(X); m[i] = -.014 * N[i]; keys = {INNER: m}
        for c in ("offL", "offR", "onL", "onR"): P, e = s.clips[c].arm; d, j = tr.query(P); k = d < .002; m = np.zeros_like(X); m[j[k]] = e[k]; keys[ARM + c] = m
        f.keys = {**f.keys, **keys}

    # ---- 時間 ----
    def segs(s, act):
        t, L = 0., []
        for c in ACTS[act]: L.append((c, t, s.clips[c].seconds)); t += s.clips[c].seconds + GAP
        return L

    def seconds(s, act): c, t, n = s.segs(act)[-1]; return t + n

    def at(s, act, t):
        """→ (場面, 場面の秒, 次の場面か None, 次へ移る割合)"""
        L = s.segs(act); t = float(np.clip(t, 0, s.seconds(act)))
        for k, (c, a, n) in enumerate(L):
            if t <= a + n or k == len(L) - 1: return c, min(max(t - a, 0.), n), None, 0.
            if t < a + n + GAP: return c, n, L[k + 1][0], (t - a - n) / GAP

    def one(s, c, t):
        K = s.clips[c]; i, u = K.step(t); D = slerp(K.D[:, i], K.D[:, i + 1], np.full(len(K.D), u)); return D, K.P[:, i] * (1 - u) + K.P[:, i + 1] * u

    def pose(s, act, t, D, P):
        """作品の骨の並びでの姿勢。D・P (骨,…)：記録に無い骨のための元の姿勢"""
        c, u, nx, k = s.at(act, t); A, B = s.one(c, u)
        if nx: a, b = s.one(nx, 0.); w = float(ss5(0, 1, np.array([k]))[0]); A, B = slerp(A, a, np.full(len(A), w)), B * (1 - w) + b * w; s.chain(A, B, c)
        D, P, r = D.copy(), P.copy(), s.rig; H = np.asarray(r.H, float)
        for b, n in enumerate(r.names):
            q = r.p[b]
            if n in s.idx:
                D[b] = A[s.idx[n]]; P[b] = B[s.idx[n]] if b not in s.soft or q < 0 else P[q] + D[q] @ (H[b] - H[q])
            elif q >= 0: D[b] = D[q]; P[b] = P[q] + D[q] @ (H[b] - H[q])
        return D, P

    def chain(s, D, P, c):
        """混ぜた姿勢の関節を、親からの長さでつなぎ直す（腰だけは混ぜた位置のまま）"""
        K = s.clips[c]; r = s.rig
        for k, n in enumerate(K.bones):
            q = r.p[r.i[n]]
            if q >= 0 and r.names[q] in s.idx and n not in ("Pelvis", "Hips"): j = s.idx[r.names[q]]; P[k] = P[j] + D[j] @ (K.rest[k] - K.rest[j])

    # ---- 何を出すか ----
    def look(s, act, t):
        """act の t 秒（act が None なら脱いだ姿）→ dict(場面, 秒, 床の服 [(場面, 置いた割合)], スカート, 隠す, 差)"""
        if act is None: return dict(clip=None, u=0., loose=[("offL", 1.), ("offR", 1.), ("bodice_off", 1.)], skirt=("外す", None), still=s.bare, hide=set(s.clips["bodice_off"].hide), w={INNER: 1.})
        c, u, nx, k = s.at(act, t); K = s.clips[c]; L = ACTS[act]; full = act in ("全部脱ぐ", "全部着る"); loose = []
        if c in OFF: loose += [(a, 1.) for a in (OFF if full else L)[:(OFF if full else L).index(c)] if a in SLOT]
        else: loose += [(PAIR[a], 1.) for a in (ON if full else ())[ON.index(c) + 1:] if a in SLOT and a != nx]
        if nx and c in SLOT and c in OFF: loose.append((c, k))
        if nx and nx in SLOT and nx in ON: loose.append((nx, 1 - k))
        gap = bool(nx)
        if gap and nx in ON: c, u = nx, 0.; K = s.clips[c]      # つなぐ間は姿勢が記録から離れる。体に付いて動く部品だけで描く（着る時は、次の場面の始めの姿）
        w = {scene.TUCK: 1.} if c.startswith("skirt") else {INNER: 1.} if c.startswith("bodice") else {}
        if K.pull is not None: i, e = K.step(u); w[ARM + c] = float(K.pull[i] * (1 - e) + K.pull[i + 1] * e)
        sk = (K.skirt[0], u if K.skirt[1] is not None else None) if K.skirt else None; still = list(s.still[c].values())
        if gap and c[-1] in "LR": still.append(s.still["skirt_off"]["腕の肌." + "左右"["LR".index(c[-1])]])
        return dict(clip=None if gap else c, u=u, loose=loose, skirt=sk, still=still, hide=set(K.hide), w=w)

    def put(s, c, k):
        """手に持った服を、床の決まった所へ放る途中の形。k：0 手の中 → 1 床"""
        if k >= 1. and c in s.laid: return s.laid[c]
        K = s.clips[c]; e = K.seconds if c in OFF else 0.; x, y, flat = SLOT[c]; L = {n: K.points(n, e) for n in K.V if not n.startswith(BODY)}; A = np.concatenate([v for n, (v, _) in L.items() if n != "ひも"]); o, z = A.mean(0), float(A[:, 2].min()); f = 1 + (flat - 1) * k ** 2; dz = (FLOOR + .003 - z) * k ** 2 + .08 * np.sin(np.pi * k); m = np.float32([(x - o[0]) * k, (y - o[1]) * k, 0]); out = {}
        for n, (v, q) in L.items():
            v = v + m; v[:, 2] = np.maximum(z + (v[:, 2] - z) * f + dz, FLOOR + .003); q = q / np.float32([1, 1, max(f, .05)]); out[n] = v, q / np.maximum(np.linalg.norm(q, axis=1), 1e-6)[:, None]
        if k >= 1.: s.laid[c] = out
        return out

    def cloth(s, K):
        """look() の結果 → {部品名: (点, 向き)}。骨格の座標。スカートは別"""
        out = {}; c = K["clip"]
        if c:
            for n in s.move[c]: out[s.move[c][n]] = s.clips[c].points(n, K["u"])
        for c, k in K["loose"]: out |= {s.move[c][n]: x for n, x in s.put(c, k).items()}
        return out

    # ---- 描く ----
    def draw(s, R, K, M, w, tolerance=0., floor=None):
        """M: 着替えた場所の、骨格の座標 → 世界。floor: 床の服の場所（省くと M）"""
        W = s.wear; W.ready(R); W.show(R, False, False); W.now = None
        if PRE + "素.インナー" not in R.mesh:
            for p in s.parts.values(): R.add(p, s.rig.i) if p.W else R.add(p); R.show(p.name, False)
            s.on, s.last = set(), {}
        C = s.cloth(K); sk = K["skirt"]; want = set(C) | set(K["still"]) | ({p.name for p in W.parts.values()} if sk else set())
        for n in (s.on or set()) - want: R.show(n, False)
        for n in want: R.show(n, True)
        s.on = want
        for n in set(s.hid) - K["hide"]: R.show(n, True)
        for n in K["hide"]: R.show(n, False)
        s.hid = K["hide"]; R.apply_shapes([s.parts[n] for n in K["still"]], w, tolerance=tolerance); F = M if floor is None else floor
        if sk: W.cloth(R, sk[0], W.takes[sk[0]].seconds if sk[1] is None else sk[1], M if sk[1] is not None else F)
        here = {s.move[K["clip"]][n] for n in s.move[K["clip"]]} if K["clip"] else set()
        for n, (V, N) in C.items():
            G = M if n in here else F; old = s.last.get(n)
            if old and old[0] is V and np.array_equal(old[1], G): continue      # 床に置いたままの服は送り直さない
            s.last[n] = V, np.array(G); A = np.asarray(G[:3, :3], "f4"); Q = A / np.linalg.norm(A[:, 0]); m, a = R.mesh[n]; a["p"] = V @ A.T + G[:3, 3].astype("f4"); a["n"] = a["sn"] = N @ Q.T; R._mesh_cache[n]["moved"] = True; R.d.hr_update(m, ptr(a))

    def clear(s, R):
        """ふだんの姿へ戻す"""
        for n in s.on or (): R.show(n, False)
        for n in s.hid: R.show(n, True)
        s.on, s.hid = set(), set()
