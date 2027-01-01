# Copyright (c) 2026 Lida
"""移動物および編集済み静止障害物と局所浅水の相互作用。単位は世界 m・秒。"""
from collections import deque
import math
import numpy as np

from . import tracks
from .mesh import rotz

_SKIP_PARTS = (
    "world.ground",
    "world.path",
    "world.stairs",
    "world.paving",
    "world.grass",
    "world.lawn",
    "world.flowers",
    "world.woods",
    "world.petals",
    "world.foam",
)
_DT = 1.0 / 60.0


def _merge_spans(parts_info):
    """複数の (V, T) を単一メッシュへ結合する。"""
    verts, tris = [], []
    offset = 0
    for v, t in parts_info:
        if not len(v) or not len(t):
            continue
        rows, inv = np.unique(np.asarray(t, dtype=np.int32).ravel(), return_inverse=True)
        verts.append(np.asarray(v[rows], dtype=np.float64))
        tris.append(inv.reshape(-1, 3).astype(np.int32) + offset)
        offset += len(rows)
    if not verts:
        return None
    return np.concatenate(verts, axis=0), np.concatenate(tris, axis=0)


def _rasterize_edges_vertical(V, T, cx, cy, bounds, mask_sub, i0, i1, j0, j1, z_lo_sub, z_hi_sub):
    """水帯と Z 範囲が重なるほぼ垂直な三角形（薄い壁・側面）をセル矩形交差で補完する。"""
    x0, y0, w, h_box = bounds
    n = len(cx)
    dx = w / n
    dy = h_box / n
    tri = V[T]
    p0, p1, p2 = tri[:, 0], tri[:, 1], tri[:, 2]
    area2 = np.abs((p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1])
                   - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0]))
    z_min_t = tri[:, :, 2].min(axis=1)
    z_max_t = tri[:, :, 2].max(axis=1)
    band_lo = float(z_lo_sub.min())
    band_hi = float(z_hi_sub.max())
    # 水平面積がほぼ0で、かつ水帯に重なる三角形の辺だけを調べる。
    vert_sel = (area2 <= 1e-10) & (z_max_t >= band_lo) & (z_min_t <= band_hi)
    if not np.any(vert_sel):
        return
    sub_tri = tri[vert_sel]
    sx = cx[i0:i1]
    sy = cy[j0:j1]
    half_x = 0.5 * dx
    half_y = 0.5 * dy
    for a_i, b_i in ((0, 1), (1, 2), (2, 0)):
        a = sub_tri[:, a_i]
        b = sub_tri[:, b_i]
        d = b - a
        xy_len = np.hypot(d[:, 0], d[:, 1])
        use = xy_len > 1e-9
        if not np.any(use):
            continue
        for pa, pb in zip(a[use], b[use]):
            ex_lo = min(pa[0], pb[0])
            ex_hi = max(pa[0], pb[0])
            ey_lo = min(pa[1], pb[1])
            ey_hi = max(pa[1], pb[1])
            ci0 = max(i0, int(math.floor((ex_lo - x0) / dx)))
            ci1 = min(i1, int(math.floor((ex_hi - x0) / dx)) + 1)
            cj0 = max(j0, int(math.floor((ey_lo - y0) / dy)))
            cj1 = min(j1, int(math.floor((ey_hi - y0) / dy)) + 1)
            if ci0 >= ci1 or cj0 >= cj1:
                continue
            vx, vy = pb[0] - pa[0], pb[1] - pa[1]
            l2 = vx * vx + vy * vy
            for jj in range(cj0, cj1):
                py = sy[jj - j0]
                for ii in range(ci0, ci1):
                    px = sx[ii - i0]
                    u = ((px - pa[0]) * vx + (py - pa[1]) * vy) / l2
                    u = 0.0 if u < 0.0 else (1.0 if u > 1.0 else u)
                    qx = pa[0] + u * vx
                    qy = pa[1] + u * vy
                    if abs(px - qx) <= half_x and abs(py - qy) <= half_y:
                        qz = pa[2] + u * (pb[2] - pa[2])
                        if z_lo_sub[jj - j0, ii - i0] <= qz <= z_hi_sub[jj - j0, ii - i0]:
                            mask_sub[jj - j0, ii - i0] = True


def _edge_inside(ax, ay, bx, by, px, py):
    """共有辺で隣接三角形同士がビット単位で同じ判定になるよう辞書順で正規化した半開内包判定。"""
    if (ax, ay) <= (bx, by):
        e = (bx - ax) * (py - ay) - (by - ay) * (px - ax)
        tl = (by < ay) or (by == ay and bx < ax)
        return (e > 0.0) | ((e == 0.0) & tl)
    # 向きを逆にして計算し、反転して返す。
    e = (ax - bx) * (py - by) - (ay - by) * (px - bx)
    tl = (ay < by) or (ay == by and ax < bx)
    return ~((e > 0.0) | ((e == 0.0) & tl))


def _rasterize_mesh_band(V, T, cx, cy, bounds, surface, water_h, tol):
    """メッシュが高さ帯 [surface - tol, surface + water_h + tol] と交差するセルマスクを返す。"""
    n = len(cx)
    x0, y0, w, h_box = bounds
    dx = w / n
    dy = h_box / n

    xmin, ymin, zmin = V.min(axis=0)
    xmax, ymax, zmax = V.max(axis=0)
    if xmax < x0 or xmin > x0 + w or ymax < y0 or ymin > y0 + h_box:
        return None

    i0 = max(0, int(math.floor((xmin - x0) / dx)))
    i1 = min(n, int(math.ceil((xmax - x0) / dx)))
    j0 = max(0, int(math.floor((ymin - y0) / dy)))
    j1 = min(n, int(math.ceil((ymax - y0) / dy)))
    if i0 >= i1 or j0 >= j1:
        return None

    z_lo_sub = surface[j0:j1, i0:i1] - tol
    z_hi_sub = surface[j0:j1, i0:i1] + np.maximum(water_h[j0:j1, i0:i1], 0.0) + tol
    if zmax < float(z_lo_sub.min()) or zmin > float(z_hi_sub.max()):
        return None

    sub_h = j1 - j0
    sub_w = i1 - i0
    mask_sub = np.zeros((sub_h, sub_w), dtype=bool)
    sx = cx[i0:i1]
    sy = cy[j0:j1]

    # 鉛直レイ交差の Z 値をセルごとに収集する。
    # 閉メッシュの内部判定（ペア区間 [z_k, z_{k+1}] と水帯の重なり）と直接交差を同時に扱える。
    tri = V[T]
    p0, p1, p2 = tri[:, 0].copy(), tri[:, 1].copy(), tri[:, 2].copy()
    det = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])
    non_vert = np.abs(det) > 1e-10
    if np.any(non_vert):
        p0 = p0[non_vert]
        p1 = p1[non_vert]
        p2 = p2[non_vert]
        det = det[non_vert]
        # 必ず CCW（det > 0）へそろえる。
        flip = det < 0.0
        if np.any(flip):
            tmp = p1[flip].copy()
            p1[flip] = p2[flip]
            p2[flip] = tmp
            det[flip] = -det[flip]

        cell_hits = [[[] for _ in range(sub_w)] for _ in range(sub_h)]
        t_xmin = np.minimum(np.minimum(p0[:, 0], p1[:, 0]), p2[:, 0])
        t_xmax = np.maximum(np.maximum(p0[:, 0], p1[:, 0]), p2[:, 0])
        t_ymin = np.minimum(np.minimum(p0[:, 1], p1[:, 1]), p2[:, 1])
        t_ymax = np.maximum(np.maximum(p0[:, 1], p1[:, 1]), p2[:, 1])

        ci0_arr = np.maximum(i0, np.searchsorted(cx, t_xmin, side="left"))
        ci1_arr = np.minimum(i1, np.searchsorted(cx, t_xmax, side="right"))
        cj0_arr = np.maximum(j0, np.searchsorted(cy, t_ymin, side="left"))
        cj1_arr = np.minimum(j1, np.searchsorted(cy, t_ymax, side="right"))

        valid = (ci0_arr < ci1_arr) & (cj0_arr < cj1_arr)
        for k in np.flatnonzero(valid):
            ci0, ci1 = int(ci0_arr[k]), int(ci1_arr[k])
            cj0, cj1 = int(cj0_arr[k]), int(cj1_arr[k])
            ax, ay, az = float(p0[k, 0]), float(p0[k, 1]), float(p0[k, 2])
            bx, by, bz = float(p1[k, 0]), float(p1[k, 1]), float(p1[k, 2])
            cxv, cyv, cz = float(p2[k, 0]), float(p2[k, 1]), float(p2[k, 2])
            inv_det = 1.0 / float(det[k])
            gx = sx[ci0 - i0:ci1 - i0]
            gy = sy[cj0 - j0:cj1 - j0]
            PX, PY = np.meshgrid(gx, gy)
            inside = (
                _edge_inside(ax, ay, bx, by, PX, PY)
                & _edge_inside(bx, by, cxv, cyv, PX, PY)
                & _edge_inside(cxv, cyv, ax, ay, PX, PY)
            )
            if not np.any(inside):
                continue
            r_idx, c_idx = np.nonzero(inside)
            px_h = PX[r_idx, c_idx]
            py_h = PY[r_idx, c_idx]
            w0 = ((by - cyv) * (px_h - cxv) + (cxv - bx) * (py_h - cyv)) * inv_det
            w1 = ((cyv - ay) * (px_h - cxv) + (ax - cxv) * (py_h - cyv)) * inv_det
            w2 = 1.0 - w0 - w1
            zh = w0 * az + w1 * bz + w2 * cz
            for rr, cc, zv in zip(r_idx, c_idx, zh):
                jj_s = (cj0 - j0) + int(rr)
                ii_s = (ci0 - i0) + int(cc)
                cell_hits[jj_s][ii_s].append(float(zv))

        for jj_s in range(sub_h):
            row_hits = cell_hits[jj_s]
            for ii_s in range(sub_w):
                hits = row_hits[ii_s]
                if not hits:
                    continue
                lo = float(z_lo_sub[jj_s, ii_s])
                hi = float(z_hi_sub[jj_s, ii_s])
                hits.sort()
                # 直接交差（薄い板や上下端が水帯に入る場合）。
                hit_inside = False
                for zv in hits:
                    if lo <= zv <= hi:
                        hit_inside = True
                        break
                if hit_inside:
                    mask_sub[jj_s, ii_s] = True
                    continue
                # 閉メッシュのソリッド内部区間ペア [z_a, z_b] と水帯の重なり。
                if len(hits) >= 2:
                    m = len(hits) - (len(hits) % 2)
                    for idx in range(0, m, 2):
                        if hits[idx] <= hi and hits[idx + 1] >= lo:
                            mask_sub[jj_s, ii_s] = True
                            break

    _rasterize_edges_vertical(V, T, cx, cy, bounds, mask_sub, i0, i1, j0, j1, z_lo_sub, z_hi_sub)
    if not np.any(mask_sub):
        return None
    full = np.zeros((n, n), dtype=bool)
    full[j0:j1, i0:i1] = mask_sub
    return full


def _mesh_cell_velocities(V_now, V_prev, dt_eff, mask_obj, cx, cy, bounds, pose_now, pose_prev):
    """オブジェクトの占有セルに対する水平速度 (vx, vy) を返す。"""
    vx = np.zeros(mask_obj.shape, dtype=np.float64)
    vy = np.zeros(mask_obj.shape, dtype=np.float64)
    if dt_eff <= 0.0 or not np.any(mask_obj):
        return vx, vy
    # 並進速度 + Z軸回転による角速度接線成分 (omega x r)
    lin_vx = float(pose_now[0] - pose_prev[0]) / dt_eff
    lin_vy = float(pose_now[1] - pose_prev[1]) / dt_eff
    omega = math.radians(float(pose_now[3] - pose_prev[3])) / dt_eff
    if abs(omega) > 1e-12:
        jj, ii = np.nonzero(mask_obj)
        rx = cx[ii] - float(pose_now[0])
        ry = cy[jj] - float(pose_now[1])
        vx[jj, ii] = lin_vx - omega * ry
        vy[jj, ii] = lin_vy + omega * rx
    else:
        vx[mask_obj] = lin_vx
        vy[mask_obj] = lin_vy
    return vx, vy


def _bfs_nearest_free(mask, vx_map, vy_map):
    """各占有セルから最寄りの非占有セル座標 (nj, ni) を多始点 BFS で求める。"""
    ny, nx = mask.shape
    dist = np.full((ny, nx), -1, dtype=np.int32)
    src_j = np.full((ny, nx), -1, dtype=np.int32)
    src_i = np.full((ny, nx), -1, dtype=np.int32)
    free_j, free_i = np.nonzero(~mask)
    if not len(free_j):
        return None, None
    q = deque()
    for jj, ii in zip(free_j.tolist(), free_i.tolist()):
        dist[jj, ii] = 0
        src_j[jj, ii] = jj
        src_i[jj, ii] = ii
        q.append((jj, ii))
    dirs = ((0, 1), (0, -1), (1, 0), (-1, 0))
    while q:
        jj, ii = q.popleft()
        nd = dist[jj, ii] + 1
        sj, si = src_j[jj, ii], src_i[jj, ii]
        for dj, di in dirs:
            nj, ni = jj + dj, ii + di
            if 0 <= nj < ny and 0 <= ni < nx and dist[nj, ni] == -1:
                dist[nj, ni] = nd
                src_j[nj, ni] = sj
                src_i[nj, ni] = si
                q.append((nj, ni))
    return src_j, src_i


def apply_displacement(h, qx, qy, mask, prev_mask, vx, vy, dx, dt, *, impulse=True):
    """占有セル内の水を進行方向優先で厳密体積保存押し出しし、壁面遮断と運動量インパルスを適用する。"""
    if mask is None or not np.any(mask):
        return
    ny, nx = h.shape
    if np.ndim(vx) == 0:
        vx_map = np.full((ny, nx), float(vx), dtype=np.float64)
    else:
        vx_map = np.asarray(vx, dtype=np.float64)
    if np.ndim(vy) == 0:
        vy_map = np.full((ny, nx), float(vy), dtype=np.float64)
    else:
        vy_map = np.asarray(vy, dtype=np.float64)

    # 1. 占有セル内の水を近傍非占有セルへ厳密体積保存で押し出す。
    occ_j, occ_i = np.nonzero(mask & (h > 0.0))
    if len(occ_j):
        if np.all(mask):
            # 全セルが占有の場合は押し出し先が存在しないため体積を保持して抜ける。
            pass
        else:
            dirs = ((0, 1, 1.0, 0.0), (0, -1, -1.0, 0.0), (1, 0, 0.0, 1.0), (-1, 0, 0.0, -1.0))
            interior = []
            for jj, ii in zip(occ_j.tolist(), occ_i.tolist()):
                vol = float(h[jj, ii])
                ux = float(vx_map[jj, ii])
                uy = float(vy_map[jj, ii])
                spd = math.hypot(ux, uy)
                nbrs = []
                weights = []
                for dj, di, ex, ey in dirs:
                    nj, ni = jj + dj, ii + di
                    if 0 <= nj < ny and 0 <= ni < nx and not mask[nj, ni]:
                        if spd > 1e-8:
                            align = (ex * ux + ey * uy) / spd
                            w = math.exp(1.0 * align)
                        else:
                            w = 1.0
                        nbrs.append((nj, ni))
                        weights.append(w)
                if nbrs:
                    wsum = sum(weights)
                    rem = vol
                    for idx, ((nj, ni), w) in enumerate(zip(nbrs, weights)):
                        if idx == len(nbrs) - 1:
                            share = rem
                        else:
                            share = vol * (w / wsum)
                            rem -= share
                        h[nj, ni] += share
                    h[jj, ii] = 0.0
                else:
                    interior.append((jj, ii, vol))
            if interior:
                src_j, src_i = _bfs_nearest_free(mask, vx_map, vy_map)
                if src_j is not None:
                    for jj, ii, vol in interior:
                        tj, ti = int(src_j[jj, ii]), int(src_i[jj, ii])
                        if tj >= 0 and ti >= 0:
                            h[tj, ti] += vol
                            h[jj, ii] = 0.0

    # 2. 占有セル境界フェイス流量を 0 に固定（非貫通壁面条件）。
    qx[:, 0] = 0.0
    qx[:, -1] = 0.0
    qy[0, :] = 0.0
    qy[-1, :] = 0.0
    qx_block = mask[:, :-1] | mask[:, 1:]
    qy_block = mask[:-1, :] | mask[1:, :]
    qx[:, 1:-1][qx_block] = 0.0
    qy[1:-1, :][qy_block] = 0.0

    # 3. 移動速度に応じた運動量インパルスを壁の外側隣接フェイスへ付与（船首波・航跡）。
    if not impulse or dt <= 0.0 or dx <= 0.0:
        return
    # 急激な単一列スパイクを抑えつつ、滑らかな船首波・航跡を作る運動量係数。
    gain = 0.22
    # +X 側エッジ（セル i が占有、i+1 が非占有、i+2 が非占有 → qx[:, i+2]）
    if nx >= 3:
        edge_r = mask[:, :-2] & (~mask[:, 1:-1]) & (~mask[:, 2:])
        if np.any(edge_r):
            ur = vx_map[:, :-2]
            hr = h[:, 1:-1]
            # 前方押し出しと後方の引き込みの両方で速度に応じた流量を与える。
            dq = np.where(edge_r, gain * ur * hr, 0.0)
            limit = 0.12 * (dx / dt) * hr
            dq = np.clip(dq, -limit, limit)
            qx[:, 2:-1] += np.where(edge_r, dq, 0.0) if qx.shape[1] == nx + 1 and edge_r.shape[1] == nx - 2 else 0.0
        edge_l = mask[:, 2:] & (~mask[:, 1:-1]) & (~mask[:, :-2])
        if np.any(edge_l):
            ul = vx_map[:, 2:]
            hl = h[:, 1:-1]
            dq = np.where(edge_l, gain * ul * hl, 0.0)
            limit = 0.12 * (dx / dt) * hl
            dq = np.clip(dq, -limit, limit)
            qx[:, 1:-2] += np.where(edge_l, dq, 0.0)
    if ny >= 3:
        edge_u = mask[:-2, :] & (~mask[1:-1, :]) & (~mask[2:, :])
        if np.any(edge_u):
            vu = vy_map[:-2, :]
            hu = h[1:-1, :]
            dq = np.where(edge_u, gain * vu * hu, 0.0)
            limit = 0.12 * (dx / dt) * hu
            dq = np.clip(dq, -limit, limit)
            qy[2:-1, :] += np.where(edge_u, dq, 0.0)
        edge_d = mask[2:, :] & (~mask[1:-1, :]) & (~mask[:-2, :])
        if np.any(edge_d):
            vd = vy_map[2:, :]
            hd = h[1:-1, :]
            dq = np.where(edge_d, gain * vd * hd, 0.0)
            limit = 0.12 * (dx / dt) * hd
            dq = np.clip(dq, -limit, limit)
            qy[1:-2, :] += np.where(edge_d, dq, 0.0)


class ShallowMoving:
    """移動物および編集済み静止障害物の physics 形状を浅水格子へ投影する。"""

    def __init__(self, world, bounds, n, meshes=None):
        self.bounds = (float(bounds[0]), float(bounds[1]), float(bounds[2]), float(bounds[3]))
        self.n = int(n)
        x0, y0, w, h_box = self.bounds
        self.dx = w / self.n
        self.dy = h_box / self.n
        self.cx = x0 + (np.arange(self.n, dtype=np.float64) + 0.5) * self.dx
        self.cy = y0 + (np.arange(self.n, dtype=np.float64) + 0.5) * self.dy
        self.moving = []
        self.static = []

        physics_parts = getattr(world, "physics_parts", None) or {}
        part_map = {p.name: p for p in getattr(world, "parts", ())}
        tracked = getattr(world, "tracked", ()) or ()
        objects = getattr(world, "objects", ()) or ()
        platform_names = {
            name
            for o in objects
            if o.get("platform")
            for name, a, b in o.get("spans", ())
            if b > a
        }
        handled_names = set()

        # 1. 移動物（world.tracked の非 platform）。CameraMeshes と同じ変換基準で局所三角形を保持。
        for obj in tracked:
            if obj.get("platform"):
                continue
            base = tracks.rest(obj)
            chunks = []
            obj_names = []
            for name, a, b in obj.get("spans", ()):
                if b <= a:
                    continue
                if name in physics_parts:
                    p = physics_parts[name]
                    handled_names.add(name)
                    lo, hi = 0, len(p.V)
                else:
                    p = part_map.get(name)
                    if p is None:
                        continue
                    lo, hi = a, b
                if hi <= lo or not len(p.T):
                    continue
                tri_mask = (p.T >= lo).all(axis=1) & (p.T < hi).all(axis=1)
                faces = p.T[tri_mask]
                if not len(faces):
                    continue
                local_v = np.asarray(p.V[lo:hi], dtype=np.float64) - base[:3]
                local_t = np.asarray(faces - lo, dtype=np.int32)
                chunks.append((local_v, local_t))
                obj_names.append(name)
            merged = _merge_spans(chunks)
            if merged is None:
                continue
            lv, lt = merged
            radius = float(np.linalg.norm(lv[:, :2], axis=1).max())
            self.moving.append(
                dict(
                    obj=obj,
                    base=base,
                    V=lv,
                    T=lt,
                    radius=radius,
                    z_lo=float(lv[:, 2].min()),
                    z_hi=float(lv[:, 2].max()),
                    name="+".join(obj_names),
                )
            )

        # 2. 編集済み静止障害物（physics_parts にある非 platform・非移動・非植生/水/地面）。
        for name, p in physics_parts.items():
            if name in handled_names or name in platform_names:
                continue
            if name in _SKIP_PARTS or name.startswith("world.water"):
                continue
            if not len(p.V) or not len(p.T):
                continue
            wv = np.asarray(p.V, dtype=np.float64)
            wt = np.asarray(p.T, dtype=np.int32)
            xmin, ymin, zmin = wv.min(axis=0)
            xmax, ymax, zmax = wv.max(axis=0)
            if xmax < x0 or xmin > x0 + w or ymax < y0 or ymin > y0 + h_box:
                continue
            self.static.append(
                dict(
                    V=wv,
                    T=wt,
                    name=name,
                )
            )

        self.active = bool(self.moving or self.static)

    def footprint_at(self, t, surface, water_h, *, tol=1e-4):
        """時刻 t における占有マスク bool(n, n) と水平速度 (vx, vy) float64(n, n) を返す。"""
        mask = np.zeros((self.n, self.n), dtype=bool)
        vx = np.zeros((self.n, self.n), dtype=np.float64)
        vy = np.zeros((self.n, self.n), dtype=np.float64)
        if not self.active:
            return mask, vx, vy

        surf_arr = np.asarray(surface, dtype=np.float64)
        h_arr = np.asarray(water_h, dtype=np.float64)
        x0, y0, w, h_box = self.bounds
        t_now = float(t)
        t_prev = max(0.0, t_now - _DT)
        dt_eff = t_now - t_prev

        # 静止障害物（速度 0）
        for entry in self.static:
            m = _rasterize_mesh_band(
                entry["V"], entry["T"], self.cx, self.cy, self.bounds, surf_arr, h_arr, tol
            )
            if m is not None:
                mask |= m

        # 移動物
        for entry in self.moving:
            obj = entry["obj"]
            base = entry["base"]
            pose = tracks.sample(obj, t_now)
            k = float(pose[4]) / float(base[4])
            if k <= 0.0:
                continue
            r = entry["radius"] * k
            if (
                pose[0] + r < x0
                or pose[0] - r > x0 + w
                or pose[1] + r < y0
                or pose[1] - r > y0 + h_box
            ):
                continue
            R = rotz(float(pose[3]) - float(base[3]))
            v_now = (entry["V"] @ R.T) * k + pose[:3]
            m = _rasterize_mesh_band(
                v_now, entry["T"], self.cx, self.cy, self.bounds, surf_arr, h_arr, tol
            )
            if m is None:
                continue
            mask |= m
            if dt_eff > 0.0:
                pose_prev = tracks.sample(obj, t_prev)
                mvx, mvy = _mesh_cell_velocities(
                    v_now, None, dt_eff, m, self.cx, self.cy, self.bounds, pose, pose_prev
                )
                vx = np.where(m, mvx, vx)
                vy = np.where(m, mvy, vy)

        return mask, vx, vy
