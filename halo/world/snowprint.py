# Copyright (c) 2026 Lida
"""積もった雪に残る足跡（R25）。踏んだ場所と時刻は footsteps.Trail が記録し、ここは雪の層（snow.py の Cover）をへこませる。

雪の層は網目が粗いので、足跡に触れる三角を層から沈め、同じ三角を細かく割った物を上へ重ねる。
足跡の無い辺では、割った点が元の三角の上にそのまま乗るので、継ぎ目はできない。
形は、いまの深さ・踏んだ時の深さ・その後に降った量だけで決まる。前のコマは使わない。
"""
import numpy as np

from ..core.geom import Material, Part, ss, unit
from .mesh import color

N = 17                                                      # 三角の1辺を割る数
SLOTS, RINGS = 90, 160                                     # 1つの部品に入る、割る三角と、割らずに写す三角の数
REACH = 1.72                                                # 縁の盛り上がりが消える所（靴の輪郭を1とする）
PRESS, THIN = .15, .003                                     # 踏み固めた雪の厚みの割合と、地面が見える分 m
LINES = np.array([.54, .76, 1., 1.24, 1.40, 1.58])        # 壁の折れ目。格子の点をこの線の上へ寄せて、縁のぎざぎざを消す
SNAP = .0082                                                # 寄せてよい距離 m
BLUE = color("#8fa9d6")


def _grid():
    i, j = np.array([(i, j) for i in range(N + 1) for j in range(N + 1 - i)]).T
    at = {(a, b): k for k, (a, b) in enumerate(zip(i, j))}
    F = [(at[a, b], at[a + 1, b], at[a, b + 1]) for a in range(N) for b in range(N - a)]
    F += [(at[a + 1, b], at[a + 1, b + 1], at[a, b + 1]) for a in range(N - 1) for b in range(N - 1 - a)]
    return np.stack([N - i - j, i, j], 1) / N, np.array(F)


BARY, FACES = _grid()
M = len(BARY)
SIZE = SLOTS * M + RINGS * 3                                # 1つの部品の点の数
EPS = .004                                                  # 面の向きを求める時のずらし幅 m


def _radius(dx, dy, sin, cos, length, width):
    """靴の輪郭を1とした中心からの遠さ。くびれは deformation._sole と同じ"""
    v = 2 * (sin * dx + cos * dy) / length
    u = 2 * (cos * dx - sin * dy) / width
    return np.hypot(u / np.maximum(.45, 1 + .18 * v - .30 * np.exp(-((v + .24) / .24) ** 2)), v)


class Prints:
    def __init__(s, cover):
        from scipy.spatial import cKDTree
        s.cover, T = cover, cover.layer.T
        s.T, s.N = T, cover.layer.N
        s.mid = cover.base[T].mean(1)
        s.wide = np.linalg.norm(cover.base[T] - s.mid[:, None], axis=2).max(1)
        # 大きさ別に分けて探す。1つにまとめると、遠くの大きな三角に合わせて、足もとの細かい三角を何万枚も拾う
        size = np.ceil(np.log2(np.maximum(s.wide, .05))).astype(int)
        s.trees = [(q, cKDTree(s.mid[q, :2]), float(s.wide[q].max())) for q in (np.flatnonzero(size == k) for k in np.unique(size))]
        order = np.argsort(T.ravel(), kind="stable")        # 点 → その点を使う三角
        s.uses, s.first = order // 3, np.r_[0, np.cumsum(np.bincount(T.ravel(), minlength=len(cover.base)))]
        s.known, s.shapes = {}, {}
        s.sunk = s.fine = s.ring = np.zeros(0, int)
        s.pair = s.sunk, s.sunk
        s.clear()

    def clear(s):
        """送った物を忘れる（描画器の部品が作り直された時）"""
        s.names, s.free = [], ([], [])
        s.slot = [np.full(len(s.T), -1), np.full(len(s.T), -1)]      # 三角 → 入れ物（部品の番号×点の数＋始めの点）
        s.last = [np.full((len(s.T), 4), np.nan), np.full((len(s.T), 4), np.nan)]

    def touch(s, m):
        """足跡に触れる三角と、足の裏が雪の下の面からどれだけ高いか"""
        key = tuple(m[:6])
        if key in s.known:
            return s.known[key]
        x, y, z, yaw, length, width = key
        half = np.array([width * .5 * REACH * 1.2, length * .5 * REACH])
        near = np.concatenate([np.zeros(0, int), *(q[tree.query_ball_point((x, y), float(np.hypot(*half)) + wide)] for q, tree, wide in s.trees)])
        off = 0.
        if len(near):
            near = np.sort(near[np.abs(s.mid[near, 2] - z) < .13])
        if len(near):
            c, sn = np.cos(yaw), np.sin(yaw)
            P = s.cover.base[s.T[near], :2] - [x, y]
            Q = np.stack([c * P[..., 0] - sn * P[..., 1], sn * P[..., 0] + c * P[..., 1]], -1)      # 靴の向きにそろえる
            hit = ((Q.min(1) < half) & (Q.max(1) > -half)).all(1)
            for a in range(3):                              # 三角の辺の向きでも離れていないか
                e = Q[:, (a + 1) % 3] - Q[:, a]
                n = np.stack([-e[:, 1], e[:, 0]], 1)
                d = (Q * n[:, None]).sum(2)
                r = (np.abs(n) * half).sum(1)
                hit &= (d.min(1) < r) & (d.max(1) > -r)
            k = near[np.argmin(np.hypot(*(s.mid[near, :2] - [x, y]).T))]
            near = near[hit]
            a, b, d = s.cover.base[s.T[k]]
            n = np.cross(b - a, d - a)
            off = float(np.clip(z - (a[2] - ((x - a[0]) * n[0] + (y - a[1]) * n[1]) / n[2]), 0, .12)) if abs(n[2]) > 1e-9 else 0.
        if len(s.known) > 4000:
            s.known.clear()
        s.known[key] = near, off
        return s.known[key]

    def _place(s, R, which, tris):
        """三角に入れ物を割り当てる。要らなくなった所は空ける。戻り値：空いたままの入れ物"""
        slot, free = s.slot[which], s.free[which]
        gone = np.setdiff1d(np.flatnonzero(slot >= 0), tris)
        empty = slot[gone].tolist()
        slot[gone], s.last[which][gone] = -1, np.nan
        free.extend(empty)
        need = tris[slot[tris] < 0]
        while len(free) < len(need):
            s._block(R)
        if len(need):
            slot[need] = free[-len(need):]
            del free[-len(need):]
        return np.setdiff1d(empty, slot[need]).astype(int)

    def _block(s, R):
        k = len(s.names)
        name = f"world.snowtrail{k}"
        T = np.concatenate([(FACES[None] + np.arange(SLOTS)[:, None, None] * M).reshape(-1, 3), np.arange(RINGS * 3).reshape(-1, 3) + SLOTS * M])
        p = Part(name, np.tile([0., 0., -50.], (SIZE, 1)), T, s.cover.layer.mats, col=np.tile(s.cover.white, (SIZE, 1)))
        p.weld = np.arange(SIZE)
        p.N = np.tile([0., 0., 1.], (SIZE, 1))
        if name not in R.mesh:
            R.add(p, recalc_normals=False)
        R.patch(name, 0, SIZE, V=p.V)                       # 全部を1度送る（画面の外を省く範囲を外す。作り直した後は、前の中身を空にする）
        s.names.append(name)
        s.free[0].extend(k * SIZE + i * M for i in range(SLOTS - 1, -1, -1))
        s.free[1].extend(k * SIZE + SLOTS * M + i * 3 for i in range(RINGS - 1, -1, -1))

    def show(s, R, on):
        for n in s.names:
            R.show(n, on)

    def plan(s, marks):
        """いま見える足跡から、割る三角・写す三角・沈める点を決める"""
        pair = [(np.full(len(t), i), t) for i, t in enumerate(s.touch(m)[0] for m in marks)]
        s.pair = tuple(np.concatenate(x) for x in zip(*pair)) if pair else (np.zeros(0, int), np.zeros(0, int))
        o = np.lexsort(s.pair)                              # 三角の順、その中は足跡の順
        s.pair = s.pair[0][o], s.pair[1][o]
        s.fine = np.unique(s.pair[1])
        s.sunk = np.unique(s.T[s.fine])
        a, n = s.first[s.sunk], s.first[s.sunk + 1] - s.first[s.sunk]      # 沈める点を使う三角の全部
        ring = s.uses[np.repeat(a - np.r_[0, np.cumsum(n)[:-1]], n) + np.arange(n.sum())] if len(n) else s.sunk
        s.ring = np.setdiff1d(ring, s.fine)
        keep = set(s.fine.tolist())
        s.shapes = {t: v for t, v in s.shapes.items() if t in keep}

    def draw(s, R, marks, level):
        """marks: (x, y, z, 向き, 長さ, 幅, 踏んだ時の深さ m, その後に積もった深さ m, 残り方 0〜1)、level: 層の点ごとの深さ cm"""
        if s.names and s.names[0] not in R.mesh:
            s.clear()
        fine, ring = s.fine, s.ring
        wipe = [(s._place(R, 0, fine), M), (s._place(R, 1, ring), 3)]
        # 前に送った時と、まわりの深さも足跡も同じ三角は送らない
        seal = np.zeros(len(fine))
        if len(marks):
            np.add.at(seal, np.searchsorted(fine, s.pair[1]), np.array([hash(m) % 1000003 + .5 for m in marks])[s.pair[0]])
        state = np.c_[level[s.T[fine]], seal], np.c_[level[s.T[ring]], np.zeros(len(ring))]
        todo, copy = (q[(s.last[i][q] != state[i]).any(1)] for i, q in enumerate((fine, ring)))
        for i, q in enumerate((fine, ring)):
            s.last[i][q] = state[i]
        out = [(at, np.tile([0., 0., -50.], (len(at), n, 1)), None, None) for at, n in wipe if len(at)]
        if len(copy):
            at = s.T[copy]
            out.append((s.slot[1][copy], s.cover.shape(level[at].ravel(), at.ravel()).reshape(-1, 3, 3), s.N[at], np.broadcast_to(s.cover.white, (*at.shape, 3))))
        if len(todo):
            out.append((s.slot[0][todo], *s.dent(todo, marks, level)))
        span = {}
        for at, V, n, C in out:
            size = V.shape[1]
            for k in np.unique(at // SIZE).tolist():
                q = at // SIZE == k
                a = R.mesh[s.names[k]][1]
                v = (at[q] % SIZE)[:, None] + np.arange(size)
                a["p"][v] = V[q]
                if n is not None:
                    a["n"][v] = a["sn"][v] = n[q]
                    c = a["c"][v]
                    c[..., :3] = C[q]
                    a["c"][v] = c
                lo, hi = span.get(k, (SIZE, 0))
                span[k] = min(lo, int(v.min())), max(hi, int(v.max()) + 1)
        for k, (lo, hi) in sorted(span.items()):            # 部品ごとに、変わった範囲だけを1回で送る
            R.patch(s.names[k], lo, hi)

    def _shape(s, tris, keys):
        """三角を割った点の場所 xy と、足跡ごとのへこみ・縁の形（3か所：その点、x と y へ少しずらした所）。深さによらないので覚えておく。
        tris 三角の番号、keys 三角ごとの足跡 [(x, y, z, 向き, 長さ, 幅), …]。まだ無い物だけをまとめて計算する"""
        new = [i for i, (t, k) in enumerate(zip(tris, keys)) if s.shapes.get(t, (None,))[0] != k]
        if new:
            count = np.array([len(keys[i]) for i in new])
            own, start = np.repeat(np.arange(len(new)), count), np.r_[0, np.cumsum(count)]
            x, y, _, yaw, length, width = np.array([k for i in new for k in keys[i]]).T[:, :, None]
            sin, cos = np.sin(yaw), np.cos(yaw)
            P = np.einsum("ij,njk->nik", BARY, s.cover.base[s.T[[tris[i] for i in new]], :2])
            # いちばん近い足跡の、壁の折れ目の線へ点を寄せる。場所だけで決まるので、となりの三角の点も同じ所へ動く
            X, Y = P[own, :, 0] - x, P[own, :, 1] - y
            first = r = _radius(X, Y, sin, cos, length, width)
            goal = LINES[np.abs(r[..., None] - LINES).argmin(-1)]
            U, V = X, Y
            for _ in range(2):                              # くびれの分だけずれるので、もう1度合わせる
                k = goal / np.maximum(r, 1e-6)
                U, V = U * k, V * k
                r = _radius(U, V, sin, cos, length, width) if _ == 0 else r
            step = np.stack([U - X, V - Y], -1)
            step *= ((first < REACH) & (np.hypot(step[..., 0], step[..., 1]) < SNAP))[..., None]
            near = np.minimum.reduceat(first, start[:-1])
            hit = first == near[own]                        # 三角ごとに、いちばん近い足跡の1つだけを使う
            before = np.cumsum(hit, 0) - hit
            hit &= before == before[start[:-1]][own]
            P = P + np.add.reduceat(step * hit[..., None], start[:-1])
            deep, rim = np.zeros((2, len(own), 3, M), np.float32)
            for a, (dx, dy) in enumerate(((0, 0), (EPS, 0), (0, EPS))):
                r = _radius(P[own, :, 0] - x + dx, P[own, :, 1] - y + dy, sin, cos, length, width)
                deep[:, a] = 1 - ss(.55, 1.24, r)
                rim[:, a] = np.exp(-((r - 1.36) / .18) ** 2) * (1 - ss(1.5, REACH, r))
            for n, i in enumerate(new):
                s.shapes[tris[i]] = keys[i], P[n], deep[start[n]:start[n + 1]], rim[start[n]:start[n + 1]]
        return [s.shapes[t] for t in tris]

    def dent(s, tris, marks, level):
        """割った点の場所・向き・色"""
        corner = s.T[tris]
        plain = s.cover.shape(level[corner].ravel(), corner.ravel()).reshape(-1, 3, 3)
        z = plain[..., 2] @ BARY.T
        thick = (z - s.cover.base[corner][..., 2] @ BARY.T).astype(np.float32)
        nn = unit(np.einsum("ij,njk->nik", BARY, s.N[corner]))
        lo, hi = np.searchsorted(s.pair[1], tris), np.searchsorted(s.pair[1], tris, "right")
        rows = [s.pair[0][a:b] for a, b in zip(lo, hi)]
        where = [tuple(m[:6]) for m in marks]
        held = s._shape(tris.tolist(), [tuple(where[i] for i in r) for r in rows])
        deep, rim = (np.concatenate([h[i] for h in held]) for i in (2, 3))
        q, owner, start = np.concatenate(rows), np.repeat(np.arange(len(tris)), hi - lo), np.r_[0, np.cumsum(hi - lo)[:-1]]
        off = np.array([s.touch(m)[1] for m in marks])
        was, since, k = np.array(marks)[:, 6:9].T
        pressed = was * PRESS - THIN
        floor = (off + np.where(pressed > .002, pressed, -s.cover.sink) + since).astype(np.float32)[q, None]
        k, fresh, here = k.astype(np.float32)[q, None], np.maximum(0, 1 - since / .03).astype(np.float32)[q, None], thick[owner]
        drop = np.minimum(floor - here, 0) * k
        edge = np.where(here > .004, np.minimum(.016, .17 * here), 0) * k * fresh
        low = np.minimum.reduceat(drop[:, None] * deep, start)
        high = np.maximum.reduceat(edge[:, None] * rim, start)
        inside = np.maximum.reduceat(deep * k[:, None], start)
        d = low + high * (1 - inside)                       # ほかの足跡に踏まれた縁は残さない
        P = np.concatenate([np.stack([h[1] for h in held]), (z + d[:, 0])[..., None]], 2)
        up = nn / np.maximum(nn[..., 2:], .2)
        up[..., 0] -= (d[:, 1] - d[:, 0]) / EPS
        up[..., 1] -= (d[:, 2] - d[:, 0]) / EPS
        shade = (.62 * ss(.004, .055, -low[:, 0]))[..., None]
        return P, unit(up), s.cover.white * (1 - shade) + s.cover.white * BLUE / color("#eef3fb") * shade
