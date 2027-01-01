# Copyright (c) 2026 Lida
"""効果の光を、壁・柱・体の裏へ回さない。影の面を使わず、灯りから16×16の向きに見通せる距離を測って渡す。

動かない背景は、灯りの届く範囲の三角だけで光線の木を作り、範囲から出たとき・物が動いたときだけ作り直す。
骨で動く人物は、骨ごとの太さに合わせた球で近似する。受け取る側の式は engine/shaders.hlsl の lampOpen"""
import numpy as np
from ..core.geom import Tree

SIDE = 16
MAPS = 4                                                # 1枚の表に使う灯りの枠
MOST = 8                                                # 1コマの表の数
SKIP = ("world.ground", "world.lamp", "world.sky")      # 地面は下の面を隠すだけなので数えない


def opened(e):
    """0〜1 の正方形から向きへ。lampOpen と同じ八面体"""
    e = np.asarray(e, float)*2-1
    n = np.concatenate([e, 1-np.abs(e).sum(-1, keepdims=True)], -1)
    low = n[..., 2] < 0
    n[low, :2] = (1-np.abs(n[low, 1::-1]))*np.where(n[low, :2] >= 0, 1, -1)
    return n/np.linalg.norm(n, axis=-1, keepdims=True)


_g = np.arange(SIDE)
CELL = np.stack(np.meshgrid(_g, _g), -1).reshape(-1, 2)              # x が先に進む
MID = opened((CELL+.5)/SIDE)
FINE = opened((CELL[:, None]+.5+np.array([[-.25, -.25], [.25, -.25], [-.25, .25], [.25, .25]]))/SIDE).reshape(-1, 3)


class Scene:
    """場面ごとに1つ。renderer に持たせる"""
    def __init__(self):
        self.box = self.key = self.tree = None
        self.balls = {}

    def world(self, renderer, lo, hi):
        """灯りの届く範囲の背景。戻り値は光線の木か None"""
        parts, marks = [], []
        for name, (k, a) in renderer.mesh.items():
            cache = renderer._mesh_cache.get(name, {})
            faces = cache.get("blocks")
            if faces is None or name.startswith(SKIP) or cache.get("hidden"):
                continue
            parts.append((a, faces))
            marks.append((name, len(a), *(a["p"][[0, len(a)//3, -1]].ravel().tolist() if cache.get("moved") else ())))
        inside = self.box is not None and (lo >= self.box[0]).all() and (hi <= self.box[1]).all()
        if inside and marks == self.key:
            return self.tree
        lo, hi = lo-1.5, hi+1.5
        V, T, n = [], [], 0
        for a, f in parts:
            p = a["p"]
            if (p.max(0) < lo).any() or (p.min(0) > hi).any():
                continue
            near = ((p >= lo) & (p <= hi)).all(1)
            q = p[f]
            use = near[f].any(1) | ((q.max(1) >= lo) & (q.min(1) <= hi)).all(1)
            use &= a["j"][f[:, 0], 0] == 0 if len(a["j"]) else True       # 風に揺れる草や葉は除く
            f = f[use]
            if len(f):
                ids, f = np.unique(f, return_inverse=True)
                V.append(p[ids].astype(float)); T.append(f.reshape(-1, 3)+n); n += len(ids)
        self.tree = Tree(np.concatenate(V), np.concatenate(T)) if V else None
        if self.tree is not None:
            self.tree.face = self.tree.normal(np.arange(len(self.tree.T)))
        self.box, self.key = (lo, hi), marks
        return self.tree

    def body(self, renderer):
        """骨ごとの球を、いまの姿勢へ動かす。戻り値 中心 n×3、半径 n"""
        M = getattr(renderer, "_shade_pose", None)
        if M is None:
            return np.zeros((0, 3)), np.zeros(0)
        cache = renderer._mesh_cache
        names = tuple(n for n in renderer.mesh if "blocks" not in cache.get(n, {}) and not cache.get(n, {}).get("hidden"))
        if self.balls.get("key") != names:
            self.balls = dict(key=names, at=fit([renderer.mesh[n][1] for n in names]))
        bone, c, r = self.balls["at"]
        m = np.asarray(M, float).reshape(len(M), -1, 4)
        ok = bone < len(m)
        return np.einsum("nij,nj->ni", m[bone[ok], :3, :3], c[ok])+m[bone[ok], :3, 3], r[ok]


def fit(arrays):
    """骨ごとに、いちばん重い点の集まりを軸に沿って球で埋める"""
    if not arrays:
        return np.zeros(0, int), np.zeros((0, 3)), np.zeros(0)
    p = np.concatenate([a["p"] for a in arrays]).astype(float)
    top = np.concatenate([a["w"] for a in arrays]).argmax(1)
    j = np.concatenate([a["j"] for a in arrays])[np.arange(len(p)), top]
    out = []
    for b in np.unique(j):
        q = p[j == b]
        if len(q) < 24:
            continue
        mid = q.mean(0)
        way = np.linalg.eigh(np.cov((q-mid).T))[1][:, -1]
        s = (q-mid)@way
        lo, hi = np.percentile(s, [3, 97])
        wide = np.median(np.linalg.norm(q-mid-s[:, None]*way, axis=1))
        if not .015 < wide < .22:                       # 飾りと、広がった裾は数えない
            continue
        n = int(np.clip(np.ceil((hi-lo)/(1.2*wide)), 1, 6))
        out += [(b, *(mid+way*x), wide) for x in (np.linspace(lo+wide*.5, hi-wide*.5, n) if n > 1 else [0.])]
    a = np.array(out).reshape(-1, 5)
    return a[:, 0].astype(int), a[:, 1:4], a[:, 4]


def reach(at, limit, tree, balls, wide=None):
    """灯り L×3 から、向きごとに見通せる距離 m（L×256）。limit は灯りごとの届く距離、wide は集めた灯りの広がり m"""
    n = len(at)
    far = np.repeat(limit[:, None], len(FINE), 1)
    if tree is not None:
        O, D = np.repeat(at, len(FINE), 0), np.tile(FINE, (n, 1))
        d, t = tree.ray(O, D, float(limit.max()))
        hit = np.flatnonzero(t >= 0)
        if len(hit):
            c = (tree.face[t[hit]]*D[hit]).sum(1)
            front = c < -1e-3                            # 裏から当たった面は、灯りが物の中にあるので数えない
            hit, c = hit[front], -c[front]
            slope = np.minimum(np.sqrt(np.maximum(0, 1-c*c))/c, 6)     # 斜めに見る面は、隣の向きとの距離の差が大きい
            f = far.ravel()
            f[hit] = np.minimum(f[hit], d[hit]*(1+.17*slope)+.03)
    far = far.reshape(n, -1, 4).max(2)
    c, r = balls
    for k in range(n if len(c) else 0):
        v = c-at[k]
        dist = np.sqrt((v*v).sum(1))
        # 体の中の灯りと、体を囲んで広がる光は、その部分では遮らない（足もとの輪の光が、足の間の1点から出た影になる）
        use = (dist > r*1.3+(0 if wide is None else 1.2*wide[k])) & (dist-r < limit[k])
        if use.any():
            v, dist, w = v[use]/dist[use, None], dist[use], r[use]
            seen = MID@v.T > np.sqrt(1-np.minimum(w/dist, .999)**2)
            far[k] = np.minimum(far[k], np.where(seen, dist+w+.06, limit[k]).min(1))
    return far


def pack(far, limit):
    v = np.ceil(np.sqrt(np.clip(far/limit[:, None], 0, 1))*63-1e-6).astype(np.int64).reshape(len(far), -1, 4)
    return (v @ np.array([1, 64, 4096, 262144])).astype(np.float32)


def share(p, power, most):
    """近い灯りを集め、見通しを測る所を most か所までに決める。p は L×4（位置と届く距離）。戻り値 測る所 K×4、灯りごとの番号、明るさで重みを付けた広がり K"""
    order = np.argsort(-power, kind="stable")
    apart = np.linalg.norm(p[:, None, :3]-p[None, :, :3], axis=2)
    wide = .11*p[:, 3]
    while True:                                          # 多すぎるときは、集める範囲を広げる
        group, heads = np.full(len(p), -1), []
        for i in order:
            if group[i] < 0:
                group[(group < 0) & (apart[i] < wide[i])] = len(heads)
                heads.append(i)
        if len(heads) <= most:
            break
        wide = wide*1.35
    w = power+1e-9
    total = np.bincount(group, w)
    at = np.stack([np.bincount(group, w*p[:, k])/total for k in range(3)], 1)
    limit = np.zeros(len(heads))
    away = ((p[:, :3]-at[group])**2).sum(1)
    np.maximum.at(limit, group, np.sqrt(away)+p[:, 3])
    return np.column_stack([at, limit]), group, np.sqrt(np.bincount(group, w*away)/total)


def attach(renderer, data, rest):
    """rest 番の灯りへ見通しの表を付ける。近い灯りは1つの表を分け合う"""
    scene = renderer.__dict__.setdefault("_vfx_block", Scene())
    room = min(MOST, (128-len(getattr(renderer, "_lt_lights", ()))-1)//MAPS)
    if room < 1:
        return data
    rest = np.array(rest)
    p, group, wide = share(data["p"][rest].astype(float), data["c"][rest, :3].max(1).astype(float), room)
    tree = scene.world(renderer, (p[:, :3]-p[:, 3:]).min(0), (p[:, :3]+p[:, 3:]).max(0))
    balls = scene.body(renderer)
    more = np.zeros(len(p)*MAPS, data.dtype)
    more["m"] = pack(reach(p[:, :3], p[:, 3], tree, balls, wide), p[:, 3]).reshape(-1, 4, 4)
    more["c"][:, 3] = -3                                 # 灯りではなく表、の印
    data["c"][rest, 3] = -2
    data["m"][rest, 0, 0] = len(data)+group*MAPS
    data["m"][rest, 0, 1:] = p[group, :3]
    data["m"][rest, 1, 0] = p[group, 3]
    return np.concatenate([data, more])
