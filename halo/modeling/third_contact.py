# Copyright (c) 2026 Lida
"""休止時・全コマでの布交差と第三部品との同時接触検査および移動保護。

Python 標準ライブラリと NumPy のみで自己完結する（外部 3D ソフト・SciPy・ctypes 不使用）。
"""
from collections.abc import Iterable, Mapping
import math
import numpy as np


def _check_eps(eps):
    if isinstance(eps, bool) or not isinstance(eps, (int, float, np.integer, np.floating)):
        raise ValueError(f"eps は数値である必要があります: {eps!r}")
    val = float(eps)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"eps は 0 以上の有限値である必要があります: {eps!r}")
    return val


def _check_steps(steps):
    if isinstance(steps, bool) or not isinstance(steps, (int, np.integer)):
        raise ValueError(f"steps は正の整数である必要があります: {steps!r}")
    val = int(steps)
    if val < 1:
        raise ValueError(f"steps は 1 以上である必要があります: {steps!r}")
    return val


def _check_area_ratio(min_area_ratio):
    if isinstance(min_area_ratio, bool) or not isinstance(
        min_area_ratio, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"min_area_ratio は数値である必要があります: {min_area_ratio!r}")
    val = float(min_area_ratio)
    if not math.isfinite(val) or val <= 0.0 or val > 1.0:
        raise ValueError(
            f"min_area_ratio は 0 より大きく 1 以下である必要があります: {min_area_ratio!r}"
        )
    return val


def _check_vertices(v, label):
    arr = np.asarray(v)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"{label} の頂点配列は (N, 3) 形状である必要があります: {arr.shape}")
    if arr.dtype == np.bool_ or not (
        np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)
    ):
        raise ValueError(f"{label} の頂点配列は実数または整数型である必要があります: {arr.dtype}")
    out = arr.astype(np.float64, copy=False)
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{label} の頂点配列に非有限値（NaN/Inf）が含まれています")
    return out


def _check_tris(t, num_verts, label):
    arr = np.asarray(t)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"{label} の三角形配列は (M, 3) 形状である必要があります: {arr.shape}")
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"{label} の三角形配列は整数型である必要があります: {arr.dtype}")
    out = arr.astype(np.int64, copy=False)
    if len(out) > 0:
        min_idx = int(out.min())
        max_idx = int(out.max())
        if min_idx < 0 or max_idx >= num_verts:
            raise ValueError(
                f"{label} の三角形インデックスが頂点範囲 [0, {num_verts}) を超えています: "
                f"min={min_idx}, max={max_idx}"
            )
    return out


def _check_mesh(v, t, label):
    vv = _check_vertices(v, label)
    tt = _check_tris(t, len(vv), label)
    return vv, tt


def _check_delta(delta, num_verts, label="delta"):
    arr = np.asarray(delta)
    if arr.ndim != 2 or arr.shape != (num_verts, 3):
        raise ValueError(
            f"{label} の形状は ({num_verts}, 3) である必要があります: {arr.shape}"
        )
    if arr.dtype == np.bool_ or not (
        np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)
    ):
        raise ValueError(f"{label} は実数または整数型である必要があります: {arr.dtype}")
    out = arr.astype(np.float64, copy=False)
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{label} に非有限値（NaN/Inf）が含まれています")
    return out


def _check_third_parts(third_parts):
    if not isinstance(third_parts, Mapping):
        raise ValueError("third_parts は {部品名: (V, T)} の辞書である必要があります")
    checked = {}
    for name in sorted(third_parts.keys()):
        if not isinstance(name, str) or not name:
            raise ValueError(f"third_parts の部品名は非空文字列である必要があります: {name!r}")
        entry = third_parts[name]
        if not isinstance(entry, (tuple, list)) or len(entry) != 2:
            raise ValueError(f"third_parts[{name!r}] は (V, T) の2要素である必要があります")
        checked[name] = _check_mesh(entry[0], entry[1], f"third_parts[{name!r}]")
    return checked


def _aabbs(v, t):
    tri = v[t]
    lo = np.minimum(np.minimum(tri[:, 0], tri[:, 1]), tri[:, 2])
    hi = np.maximum(np.maximum(tri[:, 0], tri[:, 1]), tri[:, 2])
    return lo, hi


def _broadphase_pairs(lo_a, hi_a, lo_b, hi_b, eps):
    """純粋 NumPy による決定論的 AABB ブロードフェーズ候補ペア (i, j) 抽出。"""
    na = len(lo_a)
    nb = len(lo_b)
    if na == 0 or nb == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)

    # 全体 AABB で先に候補を絞る
    b_gmin = lo_b.min(axis=0) - eps
    b_gmax = hi_b.max(axis=0) + eps
    ka = np.flatnonzero(np.all((hi_a >= b_gmin) & (lo_a <= b_gmax), axis=1))
    if len(ka) == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)

    a_gmin = lo_a[ka].min(axis=0) - eps
    a_gmax = hi_a[ka].max(axis=0) + eps
    kb = np.flatnonzero(np.all((hi_b >= a_gmin) & (lo_b <= a_gmax), axis=1))
    if len(kb) == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)

    la = lo_a[ka]
    ha = hi_a[ka]
    lb = lo_b[kb]
    hb = hi_b[kb]

    # 小規模なら直接ベクトル化
    if len(ka) * len(kb) <= 200_000:
        mask = (
            (la[:, None, 0] <= hb[None, :, 0] + eps)
            & (ha[:, None, 0] >= lb[None, :, 0] - eps)
            & (la[:, None, 1] <= hb[None, :, 1] + eps)
            & (ha[:, None, 1] >= lb[None, :, 1] - eps)
            & (la[:, None, 2] <= hb[None, :, 2] + eps)
            & (ha[:, None, 2] >= lb[None, :, 2] - eps)
        )
        ii, jj = np.nonzero(mask)
        return ka[ii], kb[jj]

    # 広がりが最大の軸で Sweep-and-Prune（巨大三角が混ざっても偽陰性ゼロになるよう最大幅で下限を切る）
    spans = np.maximum(ha.max(axis=0), hb.max(axis=0)) - np.minimum(la.min(axis=0), lb.min(axis=0))
    ax = int(np.argmax(spans))
    other = [c for c in (0, 1, 2) if c != ax]

    # A 側を走査、B 側を lo_b[:, ax] でソートして区間内のみ照合
    order_b = np.argsort(lb[:, ax], kind="mergesort")
    lb_s = lb[order_b]
    hb_s = hb[order_b]
    kb_s = kb[order_b]
    lb_ax = lb_s[:, ax]

    # B 側の幅で log2 バケットに分けることで、巨大三角1個による走査劣化を防ぐ
    width_b = np.maximum(hb_s[:, ax] - lb_ax, 0.0)
    max_w = float(width_b.max())
    if max_w <= 0.0:
        bucket_ids = np.zeros(len(kb_s), dtype=np.int64)
    else:
        floor_w = max(max_w * 1e-6, eps, 1e-12)
        bucket_ids = np.floor(np.log2(np.maximum(width_b, floor_w) / floor_w)).astype(np.int64)

    out_i = []
    out_j = []
    for bid in np.unique(bucket_ids):
        bm = np.flatnonzero(bucket_ids == bid)
        sub_lb = lb_s[bm]
        sub_hb = hb_s[bm]
        sub_kb = kb_s[bm]
        sub_lb_ax = sub_lb[:, ax]
        sub_max_w = float((sub_hb[:, ax] - sub_lb_ax).max())

        starts = np.searchsorted(sub_lb_ax, la[:, ax] - sub_max_w - eps, side="left")
        ends = np.searchsorted(sub_lb_ax, ha[:, ax] + eps, side="right")
        counts = np.maximum(ends - starts, 0)
        total = int(counts.sum())
        if total == 0:
            continue

        # メモリ抑止のためバッチで展開
        chunk_rows = max(1, 250_000 // max(1, int(counts.max())))
        for s0 in range(0, len(ka), chunk_rows):
            s1 = min(len(ka), s0 + chunk_rows)
            c_sub = counts[s0:s1]
            c_sum = int(c_sub.sum())
            if c_sum == 0:
                continue
            local_a = np.repeat(np.arange(s0, s1, dtype=np.int64), c_sub)
            base = np.repeat(starts[s0:s1], c_sub)
            # 各 A 要素内のオフセット [0, 1, ..., c-1]
            offsets = np.arange(c_sum, dtype=np.int64) - np.repeat(
                np.cumsum(c_sub) - c_sub, c_sub
            )
            local_b = base + offsets

            # 3軸厳密 AABB 重なり確認
            c0, c1 = other[0], other[1]
            ok = (
                (la[local_a, ax] <= sub_hb[local_b, ax] + eps)
                & (ha[local_a, ax] >= sub_lb[local_b, ax] - eps)
                & (la[local_a, c0] <= sub_hb[local_b, c0] + eps)
                & (ha[local_a, c0] >= sub_lb[local_b, c0] - eps)
                & (la[local_a, c1] <= sub_hb[local_b, c1] + eps)
                & (ha[local_a, c1] >= sub_lb[local_b, c1] - eps)
            )
            if np.any(ok):
                out_i.append(ka[local_a[ok]])
                out_j.append(sub_kb[local_b[ok]])

    if not out_i:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    return np.concatenate(out_i), np.concatenate(out_j)


def _triangle_interval(tri, dist, axis, eps):
    """平面を横切る三角形の交差方向 axis 上での区間 [lo, hi] を返す。"""
    n = len(tri)
    proj = np.einsum("kij,kj->ki", tri, axis)
    on_plane = np.abs(dist) <= eps
    lo = np.full(n, np.inf, dtype=np.float64)
    hi = np.full(n, -np.inf, dtype=np.float64)

    for v in range(3):
        m = on_plane[:, v]
        lo = np.where(m, np.minimum(lo, proj[:, v]), lo)
        hi = np.where(m, np.maximum(hi, proj[:, v]), hi)

    for u, v in ((0, 1), (1, 2), (2, 0)):
        cross = (~on_plane[:, u]) & (~on_plane[:, v]) & (dist[:, u] * dist[:, v] < 0.0)
        denom = np.where(cross, dist[:, u] - dist[:, v], 1.0)
        t = dist[:, u] / denom
        q = proj[:, u] + t * (proj[:, v] - proj[:, u])
        lo = np.where(cross, np.minimum(lo, q), lo)
        hi = np.where(cross, np.maximum(hi, q), hi)

    return lo, hi


def _clip_polygon_2d(poly, edge_a, edge_b, eps):
    """Sutherland-Hodgman 法で凸多角形 poly を半平面 (edge_a -> edge_b 左側) でクリップする。"""
    if len(poly) < 3:
        return []
    ex = edge_b[0] - edge_a[0]
    ey = edge_b[1] - edge_a[1]

    def side(p):
        return ex * (p[1] - edge_a[1]) - ey * (p[0] - edge_a[0])

    out = []
    prev = poly[-1]
    prev_d = side(prev)
    for curr in poly:
        curr_d = side(curr)
        curr_in = curr_d >= -eps
        prev_in = prev_d >= -eps
        if curr_in:
            if not prev_in:
                denom = prev_d - curr_d
                if abs(denom) > 0.0:
                    t = prev_d / denom
                    out.append((prev[0] + t * (curr[0] - prev[0]), prev[1] + t * (curr[1] - prev[1])))
            out.append(curr)
        elif prev_in:
            denom = prev_d - curr_d
            if abs(denom) > 0.0:
                t = prev_d / denom
                out.append((prev[0] + t * (curr[0] - prev[0]), prev[1] + t * (curr[1] - prev[1])))
        prev = curr
        prev_d = curr_d
    return out


def _coplanar_overlap_length(tri_a, tri_b, normal_a, eps):
    """共面三角形どうしが内部で重なる場合の代表交線長（重なりポリゴンの最大径）を返す。"""
    drop_ax = int(np.argmax(np.abs(normal_a)))
    axes = [c for c in (0, 1, 2) if c != drop_ax]
    a2 = [(float(tri_a[k, axes[0]]), float(tri_a[k, axes[1]])) for k in range(3)]
    b2 = [(float(tri_b[k, axes[0]]), float(tri_b[k, axes[1]])) for k in range(3)]

    def signed_area(pts):
        s = 0.0
        for k in range(len(pts)):
            x0, y0 = pts[k]
            x1, y1 = pts[(k + 1) % len(pts)]
            s += x0 * y1 - x1 * y0
        return 0.5 * s

    if signed_area(a2) < 0.0:
        a2.reverse()
    if signed_area(b2) < 0.0:
        b2.reverse()

    clip_eps = max(eps, 1e-18)
    poly = a2
    for k in range(3):
        poly = _clip_polygon_2d(poly, b2[k], b2[(k + 1) % 3], clip_eps)
        if len(poly) < 3:
            return 0.0

    area = abs(signed_area(poly))
    # 縁が触れるだけの退化重なりを除外
    area_floor = max(eps * eps, 1e-24)
    if area <= area_floor:
        return 0.0

    max_d2 = 0.0
    m = len(poly)
    for i in range(m):
        xi, yi = poly[i]
        for j in range(i + 1, m):
            dx = poly[j][0] - xi
            dy = poly[j][1] - yi
            d2 = dx * dx + dy * dy
            if d2 > max_d2:
                max_d2 = d2
    length = math.sqrt(max_d2)
    return length if length > eps else 0.0


def _unit_normals(v, t):
    if len(t) == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros(0, dtype=np.bool_)
    tri = v[t]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    length = np.linalg.norm(cross, axis=1)
    valid = length > 1e-24
    unit = np.zeros_like(cross)
    unit[valid] = cross[valid] / length[valid, None]
    return unit, valid


def mesh_contacts(v_a, t_a, v_b, t_b, *, eps=1e-12):
    """2つの三角形メッシュ間の交差ペア (i, j) と交線長（m）を決定論的に返す。

    戻り値: ``{(i, j): length_m}``（キー昇順）。
    """
    eps_v = _check_eps(eps)
    va, ta = _check_mesh(v_a, t_a, "v_a/t_a")
    vb, tb = _check_mesh(v_b, t_b, "v_b/t_b")
    if len(ta) == 0 or len(tb) == 0:
        return {}

    lo_a, hi_a = _aabbs(va, ta)
    lo_b, hi_b = _aabbs(vb, tb)
    cand_i, cand_j = _broadphase_pairs(lo_a, hi_a, lo_b, hi_b, eps_v)
    if len(cand_i) == 0:
        return {}

    na, valid_a = _unit_normals(va, ta)
    nb, valid_b = _unit_normals(vb, tb)
    valid_pair = valid_a[cand_i] & valid_b[cand_j]
    cand_i = cand_i[valid_pair]
    cand_j = cand_j[valid_pair]
    if len(cand_i) == 0:
        return {}

    contacts = {}
    batch_size = 200_000
    for s in range(0, len(cand_i), batch_size):
        ii = cand_i[s : s + batch_size]
        jj = cand_j[s : s + batch_size]
        ua = na[ii]
        ub = nb[jj]
        tri_a = va[ta[ii]]
        tri_b = vb[tb[jj]]

        da = np.einsum("kij,kj->ki", tri_a - tri_b[:, :1], ub)
        db = np.einsum("kij,kj->ki", tri_b - tri_a[:, :1], ua)

        # 共面重なり判定
        coplanar = (
            (np.abs(da) <= eps_v).all(axis=1)
            & (np.abs(db) <= eps_v).all(axis=1)
            & (np.abs(np.sum(ua * ub, axis=1)) > 0.999999)
        )
        # 非共面 Möller 交差判定（両三角形が相手平面をまたぐ）
        crossing = (
            (~coplanar)
            & (da.max(axis=1) > eps_v)
            & (da.min(axis=1) < -eps_v)
            & (db.max(axis=1) > eps_v)
            & (db.min(axis=1) < -eps_v)
        )

        # 非共面処理
        idx_cr = np.flatnonzero(crossing)
        if len(idx_cr) > 0:
            c_ii = ii[idx_cr]
            c_jj = jj[idx_cr]
            c_a = tri_a[idx_cr]
            c_b = tri_b[idx_cr]
            c_ua = ua[idx_cr]
            c_ub = ub[idx_cr]
            c_da = da[idx_cr]
            c_db = db[idx_cr]

            line_dir = np.cross(c_ua, c_ub)
            line_len = np.linalg.norm(line_dir, axis=1)
            non_par = line_len > 1e-12
            if np.any(non_par):
                c_ii = c_ii[non_par]
                c_jj = c_jj[non_par]
                c_a = c_a[non_par]
                c_b = c_b[non_par]
                c_da = c_da[non_par]
                c_db = c_db[non_par]
                L = line_dir[non_par] / line_len[non_par, None]

                # 桁落ち防止のためペア中点を基準に投影
                origin = 0.5 * (c_a.mean(axis=1) + c_b.mean(axis=1))
                a0, a1 = _triangle_interval(c_a - origin[:, None, :], c_da, L, eps_v)
                b0, b1 = _triangle_interval(c_b - origin[:, None, :], c_db, L, eps_v)
                overlap = np.minimum(a1, b1) - np.maximum(a0, b0)
                hit = np.isfinite(overlap) & (overlap > eps_v)
                if np.any(hit):
                    for fi, fj, length_m in zip(
                        c_ii[hit].tolist(), c_jj[hit].tolist(), overlap[hit].tolist()
                    ):
                        contacts[(int(fi), int(fj))] = float(length_m)

        # 共面処理
        idx_cp = np.flatnonzero(coplanar)
        if len(idx_cp) > 0:
            for k in idx_cp.tolist():
                length_m = _coplanar_overlap_length(tri_a[k], tri_b[k], ua[k], eps_v)
                if length_m > eps_v:
                    contacts[(int(ii[k]), int(jj[k]))] = float(length_m)

    return dict(sorted(contacts.items()))


def _compare_contacts(before, after, eps):
    new_pairs = {}
    resolved_pairs = {}
    worsened_pairs = {}
    max_growth = 0.0

    for key, b_len in before.items():
        if key not in after:
            resolved_pairs[key] = float(b_len)
        else:
            a_len = after[key]
            growth = a_len - b_len
            if growth > eps:
                worsened_pairs[key] = {
                    "before_m": float(b_len),
                    "after_m": float(a_len),
                    "growth_m": float(growth),
                }
                if growth > max_growth:
                    max_growth = float(growth)

    for key, a_len in after.items():
        if key not in before:
            new_pairs[key] = float(a_len)
            if a_len > max_growth:
                max_growth = float(a_len)

    return {
        "new_pairs": dict(sorted(new_pairs.items())),
        "worsened_pairs": dict(sorted(worsened_pairs.items())),
        "resolved_pairs": dict(sorted(resolved_pairs.items())),
        "before_count": len(before),
        "after_count": len(after),
        "before_mm": float(sum(before.values()) * 1000.0),
        "after_mm": float(sum(after.values()) * 1000.0),
        "max_growth_m": float(max_growth),
        "ok": (len(new_pairs) == 0 and len(worsened_pairs) == 0),
    }


def _audit_with_cached_before(
    outer_v,
    outer_t,
    inner_before_v,
    inner_after_v,
    inner_t,
    third_checked,
    eps_v,
    pair_before=None,
    third_before=None,
):
    if pair_before is None:
        pair_before = mesh_contacts(outer_v, outer_t, inner_before_v, inner_t, eps=eps_v)
    pair_after = mesh_contacts(outer_v, outer_t, inner_after_v, inner_t, eps=eps_v)

    parts_report = {}
    new_total = 0
    worsened_total = 0
    resolved_total = 0
    max_growth_total = 0.0
    all_ok = True

    for name, (tv, tt) in third_checked.items():
        if third_before is not None and name in third_before:
            c_before = third_before[name]
        else:
            c_before = mesh_contacts(inner_before_v, inner_t, tv, tt, eps=eps_v)
        c_after = mesh_contacts(inner_after_v, inner_t, tv, tt, eps=eps_v)
        diff = _compare_contacts(c_before, c_after, eps_v)
        parts_report[name] = diff
        new_total += len(diff["new_pairs"])
        worsened_total += len(diff["worsened_pairs"])
        resolved_total += len(diff["resolved_pairs"])
        if diff["max_growth_m"] > max_growth_total:
            max_growth_total = diff["max_growth_m"]
        if not diff["ok"]:
            all_ok = False

    return {
        "ok": all_ok,
        "eps": eps_v,
        "pair_before_count": len(pair_before),
        "pair_after_count": len(pair_after),
        "pair_before_mm": float(sum(pair_before.values()) * 1000.0),
        "pair_after_mm": float(sum(pair_after.values()) * 1000.0),
        "new_count": new_total,
        "worsened_count": worsened_total,
        "resolved_count": resolved_total,
        "max_growth_m": float(max_growth_total),
        "parts": parts_report,
    }


def audit_third_party(
    outer_v, outer_t, inner_before_v, inner_after_v, inner_t, third_parts, *, eps=1e-12
):
    """表地×裏地の補正前後で表地×裏地および各第三部品との接触変化を検査する。"""
    eps_v = _check_eps(eps)
    ov, ot = _check_mesh(outer_v, outer_t, "outer")
    ib, it = _check_mesh(inner_before_v, inner_t, "inner_before")
    ia = _check_vertices(inner_after_v, "inner_after")
    if len(ia) != len(ib):
        raise ValueError(
            f"inner_before と inner_after の頂点数が一致しません: {len(ib)} != {len(ia)}"
        )
    third_checked = _check_third_parts(third_parts)
    return _audit_with_cached_before(ov, ot, ib, ia, it, third_checked, eps_v)


def _contiguous_ranges(frames):
    if not frames:
        return []
    ranges = []
    start = prev = frames[0]
    for f in frames[1:]:
        if f == prev + 1:
            prev = f
        else:
            ranges.append((start, prev))
            start = prev = f
    ranges.append((start, prev))
    return ranges


def audit_third_party_frames(frames_iter, *, eps=1e-12):
    """休止形（-1）および複数姿勢フレーム（0..F-1）にわたり第三部品との接触変化を集計する。

    各フレーム要素は ``frame, outer_v, outer_t, inner_before_v, inner_after_v, inner_t, third_parts``
    を持つ辞書であること。
    """
    eps_v = _check_eps(eps)
    if not isinstance(frames_iter, Iterable):
        raise ValueError("frames_iter は反復可能オブジェクトである必要があります")

    required = (
        "frame",
        "outer_v",
        "outer_t",
        "inner_before_v",
        "inner_after_v",
        "inner_t",
        "third_parts",
    )
    frame_records = {}
    all_part_names = set()

    for idx, item in enumerate(frames_iter):
        if not isinstance(item, Mapping):
            raise ValueError(f"frames_iter[{idx}] は辞書である必要があります")
        missing = [k for k in required if k not in item]
        if missing:
            raise ValueError(f"frames_iter[{idx}] に必須キーがありません: {', '.join(missing)}")
        fno = item["frame"]
        if isinstance(fno, bool) or not isinstance(fno, (int, np.integer)):
            raise ValueError(f"frames_iter[{idx}]['frame'] は整数である必要があります: {fno!r}")
        fno = int(fno)
        if fno < -1:
            raise ValueError(
                f"frames_iter[{idx}]['frame'] は -1（休止形）以上である必要があります: {fno}"
            )
        if fno in frame_records:
            raise ValueError(f"フレーム番号が重複しています: {fno}")

        report = audit_third_party(
            item["outer_v"],
            item["outer_t"],
            item["inner_before_v"],
            item["inner_after_v"],
            item["inner_t"],
            item["third_parts"],
            eps=eps_v,
        )
        report["frame"] = fno
        frame_records[fno] = report
        all_part_names.update(report["parts"].keys())

    if not frame_records:
        raise ValueError("frames_iter が空です")

    ordered_frames = sorted(frame_records.keys())
    frames_out = [frame_records[f] for f in ordered_frames]

    parts_summary = {}
    for name in sorted(all_part_names):
        new_frames = []
        worsened_frames = []
        max_growth = 0.0
        max_growth_frame = None
        for rec in frames_out:
            p = rec["parts"].get(name)
            if p is None:
                continue
            if p["new_pairs"]:
                new_frames.append(rec["frame"])
            if p["worsened_pairs"]:
                worsened_frames.append(rec["frame"])
            if p["max_growth_m"] > max_growth:
                max_growth = p["max_growth_m"]
                max_growth_frame = rec["frame"]
        parts_summary[name] = {
            "ok": (len(new_frames) == 0 and len(worsened_frames) == 0),
            "new_frames": new_frames,
            "new_ranges": _contiguous_ranges(new_frames),
            "worsened_frames": worsened_frames,
            "worsened_ranges": _contiguous_ranges(worsened_frames),
            "max_growth_m": float(max_growth),
            "max_growth_frame": max_growth_frame,
        }

    failed_frames = [rec["frame"] for rec in frames_out if not rec["ok"]]
    global_max_growth = 0.0
    global_max_frame = None
    for rec in frames_out:
        if rec["max_growth_m"] > global_max_growth:
            global_max_growth = rec["max_growth_m"]
            global_max_frame = rec["frame"]

    return {
        "ok": len(failed_frames) == 0,
        "eps": eps_v,
        "frame_count": len(frames_out),
        "failed_frames": failed_frames,
        "max_growth_m": float(global_max_growth),
        "max_growth_frame": global_max_frame,
        "pair_before_count_total": int(sum(r["pair_before_count"] for r in frames_out)),
        "pair_after_count_total": int(sum(r["pair_after_count"] for r in frames_out)),
        "pair_before_mm_total": float(sum(r["pair_before_mm"] for r in frames_out)),
        "pair_after_mm_total": float(sum(r["pair_after_mm"] for r in frames_out)),
        "parts": parts_summary,
        "frames": frames_out,
    }


def _face_area_ratios(base_v, moved_v, tris):
    if len(tris) == 0:
        return np.zeros(0, dtype=np.float64)
    tb = base_v[tris]
    tm = moved_v[tris]
    n0 = np.cross(tb[:, 1] - tb[:, 0], tb[:, 2] - tb[:, 0])
    n1 = np.cross(tm[:, 1] - tm[:, 0], tm[:, 2] - tm[:, 0])
    denom = np.sum(n0 * n0, axis=1)
    valid = denom > 1e-30
    ratios = np.ones(len(tris), dtype=np.float64)
    ratios[valid] = np.sum(n1[valid] * n0[valid], axis=1) / denom[valid]
    return ratios


def _is_better_candidate(cand, best):
    if best is None:
        return True
    # 交差ペア数 → 交線長(mm) → 移動採用率(大が良い)
    c_key = (cand["pair_after_count"], round(cand["pair_after_mm"], 9), -cand["accepted_ratio"])
    b_key = (best["pair_after_count"], round(best["pair_after_mm"], 9), -best["accepted_ratio"])
    return c_key < b_key


def guard_move_against_third(
    outer_v,
    outer_t,
    inner_v,
    inner_t,
    delta,
    third_parts,
    *,
    steps=16,
    min_area_ratio=0.5,
    eps=1e-12,
):
    """第三部品への新規接触・既存悪化と裏地の過圧縮を防ぎながら移動量 delta を制限・調整する。

    戻り値: ``(safe_delta, report)``
    """
    eps_v = _check_eps(eps)
    n_steps = _check_steps(steps)
    area_floor = _check_area_ratio(min_area_ratio)
    ov, ot = _check_mesh(outer_v, outer_t, "outer")
    iv, it = _check_mesh(inner_v, inner_t, "inner")
    dv = _check_delta(delta, len(iv), "delta")
    third_checked = _check_third_parts(third_parts)

    pair_before = mesh_contacts(ov, ot, iv, it, eps=eps_v)
    third_before = {
        name: mesh_contacts(iv, it, tv, tt, eps=eps_v) for name, (tv, tt) in third_checked.items()
    }
    delta_norm = float(np.linalg.norm(dv))
    v_norms = np.linalg.norm(dv, axis=1)

    def evaluate(d_arr):
        moved = iv + d_arr
        ratios = _face_area_ratios(iv, moved, it)
        min_r = float(ratios.min()) if len(ratios) > 0 else 1.0
        audit = _audit_with_cached_before(
            ov, ot, iv, moved, it, third_checked, eps_v,
            pair_before=pair_before, third_before=third_before,
        )
        accepted = 1.0 if delta_norm == 0.0 else float(min(1.0, np.linalg.norm(d_arr) / delta_norm))
        return {
            "delta": d_arr,
            "ratios": ratios,
            "min_area_ratio": min_r,
            "third_ok": audit["ok"],
            "feasible": (audit["ok"] and min_r >= area_floor),
            "accepted_ratio": accepted,
            "pair_before_count": audit["pair_before_count"],
            "pair_after_count": audit["pair_after_count"],
            "pair_before_mm": audit["pair_before_mm"],
            "pair_after_mm": audit["pair_after_mm"],
            "third_report": audit,
        }

    def finalize(cand):
        return cand["delta"].copy(), {
            "accepted_ratio": cand["accepted_ratio"],
            "third_ok": cand["third_ok"],
            "min_area_ratio": cand["min_area_ratio"],
            "min_area_floor": area_floor,
            "pair_before_count": cand["pair_before_count"],
            "pair_after_count": cand["pair_after_count"],
            "pair_before_mm": cand["pair_before_mm"],
            "pair_after_mm": cand["pair_after_mm"],
            "third_report": cand["third_report"],
        }

    # まず全量適用を試す
    full = evaluate(dv)
    if delta_norm == 0.0 or full["feasible"]:
        return finalize(full)

    # 0 移動は常に安全ベースライン
    zero = evaluate(np.zeros_like(dv))
    best = zero

    # 1. 全体スケール探索（格子探索＋最良安全区間での二分精密化）
    scales = np.linspace(1.0, 0.0, n_steps + 1)
    safe_s = 0.0
    unsafe_above = None
    prev_s = 1.0
    for s in scales[1:]:
        cand = evaluate(dv * float(s))
        if cand["feasible"]:
            if _is_better_candidate(cand, best):
                best = cand
            if s > safe_s:
                safe_s = float(s)
                unsafe_above = prev_s
            break
        prev_s = float(s)

    if unsafe_above is not None and unsafe_above > safe_s:
        lo, hi = safe_s, unsafe_above
        for _ in range(n_steps):
            mid = 0.5 * (lo + hi)
            cand = evaluate(dv * mid)
            if cand["feasible"]:
                lo = mid
                if _is_better_candidate(cand, best):
                    best = cand
            else:
                hi = mid

    # 2. 頂点別スケール調整（第三部品に当たる頂点・過圧縮面の頂点だけを安全側へ抑える）
    weights = np.ones(len(iv), dtype=np.float64)
    moving_mask = v_norms > eps_v
    cur = full
    max_iters = max(n_steps, 16)
    for it_no in range(max_iters):
        if cur["feasible"]:
            if _is_better_candidate(cur, best):
                best = cur
            break

        bad_faces = set()
        for part_diff in cur["third_report"]["parts"].values():
            for fi, _ in part_diff["new_pairs"].keys():
                bad_faces.add(fi)
            for fi, _ in part_diff["worsened_pairs"].keys():
                bad_faces.add(fi)
        if len(cur["ratios"]) > 0:
            for fi in np.flatnonzero(cur["ratios"] < area_floor).tolist():
                bad_faces.add(fi)

        if not bad_faces:
            break

        bad_verts = np.unique(it[sorted(bad_faces)].ravel())
        bad_moving = bad_verts[moving_mask[bad_verts] & (weights[bad_verts] > 0.0)]
        if len(bad_moving) == 0:
            break

        # 違反が続く頂点の移動量を段階的に減衰させ、終盤は 0 に固定して確実収束させる
        if it_no >= max_iters - 2:
            weights[bad_moving] = 0.0
        else:
            next_w = weights[bad_moving] * 0.5
            weights[bad_moving] = np.where(next_w < 1.0 / (1 << min(max_iters, 12)), 0.0, next_w)

        cur = evaluate(dv * weights[:, None])

    if cur["feasible"] and _is_better_candidate(cur, best):
        best = cur

    # 念のため、第三部品との新規接触・悪化を起こす移動が 1 件でも残った場合は安全側へ戻す
    if not best["feasible"]:
        best = zero
    return finalize(best)


__all__ = [
    "mesh_contacts",
    "audit_third_party",
    "audit_third_party_frames",
    "guard_move_against_third",
]
