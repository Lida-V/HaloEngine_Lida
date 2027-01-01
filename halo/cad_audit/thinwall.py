"""NS09 任意の薄肉部検出（閉立体メッシュへの内向き法線レイ追跡）。

内部計算は m（`halo.core.coords` 規約）、報告数値・座標は mm。
`halo.core.geom.Tree(V, T).ray()` を第1パスで使用し、同一面・極近傍・
同方向面かすめを起こした光線のみ純 NumPy の Möller–Trumbore で厳密再探索する。
これにより極薄壁（例: 0.15 mm）をオフセットで飛び越えず、かつ高速に計測する。
"""
import numpy as np

from ..core.coords import m_to_mm, mm_to_m
from ..core.geom import Tree, unit, weld


def _edge_stats(shared_tris, vert_count):
    pairs = shared_tris[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    lo, hi = np.sort(pairs, axis=1).astype(np.int64).T
    degen = int(np.sum(lo == hi))
    valid = lo != hi
    lo, hi = lo[valid], hi[valid]
    if len(lo) == 0:
        return 0, 0, degen
    keys = lo * int(vert_count) + hi
    _, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
    boundary = int(np.sum(counts == 1))
    nonmanifold = int(np.sum(counts > 2))
    return boundary, nonmanifold, degen


def _signed_volume_m3(v, t):
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def _moller_trumbore_single(origin, direction, self_idx, v0, e1, e2, face_n,
                            min_t=1e-8, min_opposed_dot=0.15):
    """単一光線に対する厳密 Möller–Trumbore 交差探索（自己面除外＋対向法線優先）。"""
    h = np.cross(direction, e2)
    a = np.einsum("ij,ij->i", e1, h)
    # 平行でない三角形のみ
    # 対向壁（内から外へ貫通するため face_n · direction > 0）を優先
    valid = np.abs(a) > 1e-18
    valid[self_idx] = False
    if not np.any(valid):
        return np.inf, -1, np.nan

    f = np.zeros_like(a)
    f[valid] = 1.0 / a[valid]
    s = origin[None, :] - v0
    u = f * np.einsum("ij,ij->i", s, h)
    valid &= (u >= -1e-7) & (u <= 1.0 + 1e-7)
    if not np.any(valid):
        return np.inf, -1, np.nan

    idx = np.flatnonzero(valid)
    q = np.cross(s[idx], e1[idx])
    v = f[idx] * np.einsum("ij,j->i", q, direction)
    ok = (v >= -1e-7) & (u[idx] + v <= 1.0 + 1e-7)
    if not np.any(ok):
        return np.inf, -1, np.nan

    idx = idx[ok]
    t = f[idx] * np.einsum("ij,ij->i", e2[idx], q[ok])
    ok2 = t > min_t
    if not np.any(ok2):
        return np.inf, -1, np.nan

    idx = idx[ok2]
    t = t[ok2]
    dots = face_n[idx] @ direction

    # まず「内から外へ向かう対向面 (dots > min_opposed_dot)」を優先
    opp = dots > min_opposed_dot
    if np.any(opp):
        j = int(np.argmin(t[opp]))
        ii = int(idx[opp][j])
        return float(t[opp][j]), ii, float(dots[opp][j])

    # 対向面が見つからなければ「外向き exit 面 (dots > 0)」のみ許可
    outward = dots > 0.0
    if np.any(outward):
        j = int(np.argmin(t[outward]))
        ii = int(idx[outward][j])
        return float(t[outward][j]), ii, float(dots[outward][j])

    return np.inf, -1, np.nan


def _extract_mesh(mesh_or_part, unit_in="m"):
    if hasattr(mesh_or_part, "V") and hasattr(mesh_or_part, "T"):
        v = np.asarray(mesh_or_part.V, dtype=np.float64)
        t = np.asarray(mesh_or_part.T, dtype=np.int64)
        n = getattr(mesh_or_part, "N", None)
        shared = getattr(mesh_or_part, "weld", None)
    else:
        v, t = mesh_or_part[0], mesh_or_part[1]
        n = mesh_or_part[2] if len(mesh_or_part) > 2 else None
        v = np.asarray(v, dtype=np.float64)
        t = np.asarray(t, dtype=np.int64)
        shared = None

    if unit_in == "mm":
        v = mm_to_m(v)
    elif unit_in != "m":
        raise ValueError("unit_in は 'm' または 'mm' です")
    if n is not None:
        n = np.asarray(n, dtype=np.float64)
    return v, t, n, shared


def analyze_thinwall(mesh_or_part, *, threshold_mm=0.5, unit_in="m",
                     min_opposed_dot=0.15, use_tree=True, max_reported_thin=200,
                     return_arrays=False):
    """閉立体メッシュの各三角形から内向き法線方向へレイ追跡し肉厚分布を計測する。"""
    v, t, vert_n, shared = _extract_mesh(mesh_or_part, unit_in=unit_in)
    if len(t) == 0:
        raise ValueError("三角形が空です")

    if shared is None:
        shared = weld(v, 1e-9)
    boundary, nonmanifold, degen = _edge_stats(shared[t], len(v))
    is_closed = (boundary == 0 and nonmanifold == 0)

    signed_vol = _signed_volume_m3(v, t) if is_closed else 0.0
    flipped = False
    if is_closed and signed_vol < 0.0:
        t = t[:, ::-1].copy()
        signed_vol = -signed_vol
        flipped = True

    v0 = v[t[:, 0]]
    e1 = v[t[:, 1]] - v0
    e2 = v[t[:, 2]] - v0
    cross = np.cross(e1, e2)
    area2 = np.linalg.norm(cross, axis=1)
    good_tri = area2 > 1e-22
    face_n = np.zeros_like(cross)
    face_n[good_tri] = cross[good_tri] / area2[good_tri, None]

    # 面積ゼロの退化三角形の保護
    centroids = v[t].mean(axis=1)
    bbox_diag = float(np.linalg.norm(v.max(axis=0) - v.min(axis=0)))
    maxd = max(bbox_diag * 2.0, 1e-3)

    # 極薄壁（例: 0.05〜0.15 mm）を絶対に飛び越えないための極小オフセット
    eps = min(max(bbox_diag * 1e-7, 1e-8), 5e-7)  # 0.00001〜0.0005 mm
    dirs = -face_n
    origins = centroids + dirs * eps

    tri_count = len(t)
    dists_m = np.full(tri_count, np.inf, dtype=np.float64)
    hit_tri = np.full(tri_count, -1, dtype=np.int32)
    hit_dot = np.full(tri_count, np.nan, dtype=np.float64)
    fallback_count = 0

    if use_tree:
        try:
            tree = Tree(v, t)
            d_raw, h_raw = tree.ray(origins, dirs, maxd=maxd)
            dists_m = d_raw + eps
            hit_tri = h_raw
            valid_h = (hit_tri >= 0) & np.isfinite(d_raw)
            if np.any(valid_h):
                hit_dot[valid_h] = np.einsum("ij,ij->i", face_n[hit_tri[valid_h]], dirs[valid_h])
            # 自己ヒット・極近傍・裏面でない同方向ヒットを厳密再探索
            need_fb = good_tri & (
                (hit_tri < 0)
                | (hit_tri == np.arange(tri_count))
                | (dists_m <= 1e-7)
                | (~np.isfinite(hit_dot))
                | (hit_dot < min_opposed_dot)
            )
            fb_ids = np.flatnonzero(need_fb)
            # ただしヒット自体は存在し、かつ d > 0 だが法線角度だけ急な場合は、
            # 対向壁探索で別ヒットがあれば採用、なければ NaN（無効）扱いにしてエッジ過大評価を防ぐ。
            for i in fb_ids:
                td, th, td_dot = _moller_trumbore_single(
                    centroids[i], dirs[i], int(i), v0, e1, e2, face_n,
                    min_t=1e-7, min_opposed_dot=min_opposed_dot,
                )
                dists_m[i] = td
                hit_tri[i] = th
                hit_dot[i] = td_dot
                fallback_count += 1
        except (RuntimeError, OSError):
            use_tree = False

    if not use_tree:
        for i in np.flatnonzero(good_tri):
            td, th, td_dot = _moller_trumbore_single(
                centroids[i], dirs[i], int(i), v0, e1, e2, face_n,
                min_t=1e-7, min_opposed_dot=min_opposed_dot,
            )
            dists_m[i] = td
            hit_tri[i] = th
            hit_dot[i] = td_dot
            fallback_count += 1

    thickness_mm = m_to_mm(dists_m)
    # 対向法線が確認できた有効レイ（通常の肉厚統計に使用）
    valid_all = good_tri & (hit_tri >= 0) & np.isfinite(thickness_mm) & (hit_dot > 0.0)
    valid_opp = valid_all & (hit_dot >= min_opposed_dot)
    # 対向ヒットが1件も無ければ一般 exit ヒットを使う
    use_mask = valid_opp if np.any(valid_opp) else valid_all

    if np.any(use_mask):
        vals = thickness_mm[use_mask]
        min_mm = float(vals.min())
        p05_mm = float(np.percentile(vals, 5))
        median_mm = float(np.median(vals))
        p95_mm = float(np.percentile(vals, 95))
        max_mm = float(vals.max())
        mean_mm = float(vals.mean())
    else:
        min_mm = p05_mm = median_mm = p95_mm = max_mm = mean_mm = None

    thin_mask = use_mask & (thickness_mm < float(threshold_mm))
    thin_ids = np.flatnonzero(thin_mask)
    if len(thin_ids):
        order = np.argsort(thickness_mm[thin_ids])
        thin_ids = thin_ids[order]
    thin_count = int(len(thin_ids))
    valid_count = int(use_mask.sum())

    thin_list = []
    for i in thin_ids[:max_reported_thin]:
        c_mm = m_to_mm(centroids[i])
        hp_mm = m_to_mm(centroids[i] + dirs[i] * dists_m[i])
        thin_list.append(dict(
            tri=int(i),
            thickness_mm=float(thickness_mm[i]),
            point_mm=c_mm.tolist(),
            hit_point_mm=hp_mm.tolist(),
            hit_tri=int(hit_tri[i]),
            opposed_dot=float(hit_dot[i]),
        ))

    report = dict(
        is_closed=bool(is_closed),
        boundary_edges=int(boundary),
        nonmanifold_edges=int(nonmanifold),
        degenerate_edges=int(degen),
        signed_volume_mm3=float(signed_vol * 1e9),
        flipped_winding=bool(flipped),
        used_tree=bool(use_tree),
        total_triangles=int(tri_count),
        valid_hits=int(valid_all.sum()),
        opposed_hits=int(valid_opp.sum()),
        fallback_rays=int(fallback_count),
        no_hit_rays=int((good_tri & ~valid_all).sum()),
        threshold_mm=float(threshold_mm),
        min_opposed_dot=float(min_opposed_dot),
        min_mm=min_mm,
        p05_mm=p05_mm,
        median_mm=median_mm,
        p95_mm=p95_mm,
        max_mm=max_mm,
        mean_mm=mean_mm,
        thin_count=thin_count,
        thin_ratio=float(thin_count / valid_count) if valid_count else 0.0,
        has_thin_warning=bool(thin_count > 0),
        thin_triangles=thin_list,
    )
    if return_arrays:
        out_arr = np.where(use_mask, thickness_mm, np.nan)
        report["_arrays"] = dict(
            thickness_per_tri_mm=out_arr,
            valid_mask=use_mask,
            thin_mask=thin_mask,
        )
    return report
