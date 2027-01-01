"""NS09 双方向偏差検査（曲面↔メッシュ最大観測偏差と寸法1/10上限）。

単位: 距離・座標・許容差はすべて mm。
`halo.cad.nurbs.Surface` の内部座標は m のため、境界で `m_to_mm` を通す。
OCCT (OCP) はこのモジュールから import せず、別プロセス抽出データも安全に監査できる。
"""
import numpy as np
from scipy.spatial import cKDTree

from ..core.coords import m_to_mm

LIMITS = {"film": 0.05, "game": 0.25, "collision": 0.5}


def _point_to_tris_batch(p, a, b, c):
    """単一点または同数点 p (N,3) と三角形 (N,3) の厳密最短距離・最近点を返す。

    Ericson (Real-Time Collision Detection) 5.1.5 の7ボロノイ領域判定をベクトル化。
    """
    ab = b - a
    ac = c - a
    ap = p - a

    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)

    bp = p - b
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)

    cp = p - c
    d5 = np.einsum("ij,ij->i", ab, cp)
    d6 = np.einsum("ij,ij->i", ac, cp)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    q = np.empty_like(p)
    done = np.zeros(len(p), dtype=bool)

    def assign(mask, pts):
        if np.any(mask):
            q[mask] = pts[mask]
            done[mask] = True

    # 頂点 A
    m = (d1 <= 0.0) & (d2 <= 0.0)
    assign(m, a)

    # 頂点 B
    m = (~done) & (d3 >= 0.0) & (d4 <= d3)
    assign(m, b)

    # 辺 AB
    m = (~done) & (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    if np.any(m):
        v = d1[m] / np.maximum(d1[m] - d3[m], 1e-30)
        q[m] = a[m] + v[:, None] * ab[m]
        done[m] = True

    # 頂点 C
    m = (~done) & (d6 >= 0.0) & (d5 <= d6)
    assign(m, c)

    # 辺 AC
    m = (~done) & (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    if np.any(m):
        w = d2[m] / np.maximum(d2[m] - d6[m], 1e-30)
        q[m] = a[m] + w[:, None] * ac[m]
        done[m] = True

    # 辺 BC
    m = (~done) & (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    if np.any(m):
        num = d4[m] - d3[m]
        den = num + (d5[m] - d6[m])
        w = num / np.maximum(den, 1e-30)
        q[m] = b[m] + w[:, None] * (c[m] - b[m])
        done[m] = True

    # 面内部
    m = ~done
    if np.any(m):
        denom = np.maximum(va[m] + vb[m] + vc[m], 1e-30)
        v = vb[m] / denom
        w = vc[m] / denom
        q[m] = a[m] + v[:, None] * ab[m] + w[:, None] * ac[m]

    diff = p - q
    dist2 = np.einsum("ij,ij->i", diff, diff)
    return dist2, q


def point_to_mesh_distances(points_mm, tri_verts_mm, candidate_k=24, exact_bruteforce_limit=2500):
    """点群 points_mm (M,3) から三角形群 tri_verts_mm (T,3,3) への厳密最短距離を返す。

    T が小さい場合はチャンク分割した完全全探索。
    T が大きい場合は重心 cKDTree で暫定距離を得たうえで、
    「重心距離 - 外接半径 <= 暫定距離」を満たし得る大三角形を取りこぼさず再検査する。
    """
    pts = np.asarray(points_mm, dtype=np.float64).reshape(-1, 3)
    tris = np.asarray(tri_verts_mm, dtype=np.float64).reshape(-1, 3, 3)
    m, t_count = len(pts), len(tris)
    if m == 0:
        return np.empty(0), np.empty((0, 3)), np.empty(0, dtype=np.int64)
    if t_count == 0:
        raise ValueError("三角形が空です")

    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    best_d2 = np.full(m, np.inf)
    best_q = np.zeros((m, 3), dtype=np.float64)
    best_tri = np.full(m, -1, dtype=np.int64)

    if t_count <= exact_bruteforce_limit:
        chunk = max(1, min(m, int(200_000 / max(t_count, 1))))
        for s in range(0, m, chunk):
            e = min(m, s + chunk)
            pc = np.repeat(pts[s:e], t_count, axis=0)
            ac = np.tile(a, (e - s, 1))
            bc = np.tile(b, (e - s, 1))
            cc = np.tile(c, (e - s, 1))
            d2, q = _point_to_tris_batch(pc, ac, bc, cc)
            d2 = d2.reshape(e - s, t_count)
            idx = np.argmin(d2, axis=1)
            row = np.arange(e - s)
            best_d2[s:e] = d2[row, idx]
            best_tri[s:e] = idx
            best_q[s:e] = q.reshape(e - s, t_count, 3)[row, idx]
        return np.sqrt(np.maximum(best_d2, 0.0)), best_q, best_tri

    centroids = tris.mean(axis=1)
    radii = np.linalg.norm(tris - centroids[:, None, :], axis=2).max(axis=1)
    tree = cKDTree(centroids)
    k = min(candidate_k, t_count)
    far_est, nbrs = tree.query(pts, k=k)
    if k == 1:
        nbrs = nbrs[:, None]
        far_d = far_est
    else:
        far_d = far_est[:, -1]

    # 第1パス: 近傍 k 三角形で暫定最短距離を取得
    pc = np.repeat(pts, k, axis=0)
    flat = nbrs.ravel()
    d2, q = _point_to_tris_batch(pc, a[flat], b[flat], c[flat])
    d2 = d2.reshape(m, k)
    idx = np.argmin(d2, axis=1)
    row = np.arange(m)
    best_d2 = d2[row, idx]
    best_tri = nbrs[row, idx]
    best_q = q.reshape(m, k, 3)[row, idx]

    # 第2パス: 大三角形（外接半径が大きい）を別枠で完全検査し、残り半径で厳密球検索
    # 半径上位の少数三角形が r_max を引き上げて球検索が膨らむのを防ぐ。
    p90_r = float(np.percentile(radii, 90))
    big_thresh = max(p90_r * 1.5, float(np.median(radii)) * 3.0)
    big_mask = radii > big_thresh
    if np.any(big_mask):
        big_ids = np.flatnonzero(big_mask)
        if len(big_ids) <= 800:
            chunk = max(1, min(m, int(150_000 / max(len(big_ids), 1))))
            for s in range(0, m, chunk):
                e = min(m, s + chunk)
                p_sub = np.repeat(pts[s:e], len(big_ids), axis=0)
                b_flat = np.tile(big_ids, e - s)
                d2b, qb = _point_to_tris_batch(p_sub, a[b_flat], b[b_flat], c[b_flat])
                d2b = d2b.reshape(e - s, len(big_ids))
                ib = np.argmin(d2b, axis=1)
                r_sub = np.arange(e - s)
                better = d2b[r_sub, ib] < best_d2[s:e]
                if np.any(better):
                    upd = np.flatnonzero(better)
                    gi = s + upd
                    best_d2[gi] = d2b[upd, ib[upd]]
                    best_tri[gi] = big_ids[ib[upd]]
                    best_q[gi] = qb.reshape(e - s, len(big_ids), 3)[upd, ib[upd]]
            small_r_max = float(radii[~big_mask].max()) if np.any(~big_mask) else 0.0
        else:
            big_tree = cKDTree(centroids[big_ids])
            br_max = float(radii[big_ids].max())
            d_cur = np.sqrt(np.maximum(best_d2, 0.0))
            for i in range(m):
                cand = big_tree.query_ball_point(pts[i], float(d_cur[i]) + br_max)
                if not cand:
                    continue
                cand_arr = big_ids[np.asarray(cand, dtype=np.int64)]
                pi = np.broadcast_to(pts[i], (len(cand_arr), 3)).copy()
                d2c, qc = _point_to_tris_batch(pi, a[cand_arr], b[cand_arr], c[cand_arr])
                j = int(np.argmin(d2c))
                if d2c[j] < best_d2[i]:
                    best_d2[i] = d2c[j]
                    best_tri[i] = cand_arr[j]
                    best_q[i] = qc[j]
            small_r_max = float(radii[~big_mask].max()) if np.any(~big_mask) else 0.0
    else:
        small_r_max = float(radii.max())

    # 暫定 k 近傍の最大距離よりも d_cur + small_r_max が大きい点だけ厳密球検索
    d_cur = np.sqrt(np.maximum(best_d2, 0.0))
    need_check = np.flatnonzero((d_cur + small_r_max) > far_d)
    for i in need_check:
        cand = tree.query_ball_point(pts[i], float(np.sqrt(best_d2[i])) + small_r_max)
        if not cand:
            continue
        cand_arr = np.asarray(cand, dtype=np.int64)
        pi = np.broadcast_to(pts[i], (len(cand_arr), 3)).copy()
        d2c, qc = _point_to_tris_batch(pi, a[cand_arr], b[cand_arr], c[cand_arr])
        j = int(np.argmin(d2c))
        if d2c[j] < best_d2[i]:
            best_d2[i] = d2c[j]
            best_tri[i] = cand_arr[j]
            best_q[i] = qc[j]

    return np.sqrt(np.maximum(best_d2, 0.0)), best_q, best_tri


def _points_in_poly_2d(pts, poly):
    """Ray casting による2D閉折れ線の内外判定（ベクトル化）。"""
    x, y = pts[:, 0], pts[:, 1]
    px, py = poly[:, 0], poly[:, 1]
    x0, y0 = px[:-1], py[:-1]
    x1, y1 = px[1:], py[1:]
    inside = np.zeros(len(pts), dtype=bool)
    for i in range(len(x0)):
        cond = ((y0[i] > y) != (y1[i] > y))
        if not np.any(cond):
            continue
        dy = y1[i] - y0[i]
        if abs(dy) < 1e-30:
            continue
        x_int = x0[i] + (y[cond] - y0[i]) * (x1[i] - x0[i]) / dy
        inside[cond] ^= (x[cond] < x_int)
    return inside


def _filter_trimmed_uv(uv, outer=None, holes=None):
    mask = np.ones(len(uv), dtype=bool)
    if outer is not None:
        mask &= _points_in_poly_2d(uv, np.asarray(outer, dtype=np.float64))
    if holes:
        for h in holes:
            mask &= ~_points_in_poly_2d(uv, np.asarray(h, dtype=np.float64))
    return uv[mask]


def _sample_poly_boundary(poly, seg_div=16):
    p = np.asarray(poly, dtype=np.float64)
    ts = np.linspace(0.0, 1.0, seg_div, endpoint=False)
    pts = []
    for a, b in zip(p[:-1], p[1:]):
        pts.append(a[None, :] + ts[:, None] * (b - a)[None, :])
    return np.vstack(pts) if pts else np.empty((0, 2))


def _axis_samples(knots, base_n):
    k_uniq = np.unique(knots)
    u0, u1 = float(k_uniq[0]), float(k_uniq[-1])
    parts = [np.linspace(u0, u1, base_n), k_uniq]
    spans = np.diff(k_uniq)
    mids = 0.5 * (k_uniq[:-1] + k_uniq[1:])
    parts.append(mids)
    for factor in (1e-6, 1e-4, 1e-2):
        eps = spans * factor
        parts.append(k_uniq[:-1] + eps)
        parts.append(k_uniq[1:] - eps)
    return np.unique(np.clip(np.concatenate(parts), u0, u1))


def _estimate_curvature_refine_uv(surface, us, vs, top_fraction=0.10):
    """2階有限差分から高曲率セルを抽出し、3x3追加標本UVを返す。"""
    ug, vg = np.meshgrid(us, vs, indexing="ij")
    _, du, dv = surface.evaluate(ug, vg)
    du_mm = m_to_mm(du)
    dv_mm = m_to_mm(dv)
    n = np.cross(du_mm, dv_mm)
    n_len = np.linalg.norm(n, axis=-1, keepdims=True)
    valid = n_len[..., 0] > 1e-12
    n_unit = np.where(valid[..., None], n / np.maximum(n_len, 1e-12), 0.0)

    # 隣接点間の法線角変化率で曲率を堅牢に近似（高次数ノット近傍でも安定）
    du_step = np.linalg.norm(np.diff(n_unit, axis=0), axis=-1)
    dv_step = np.linalg.norm(np.diff(n_unit, axis=1), axis=-1)
    # セル (i,j) の曲率スコア
    score = np.maximum(
        np.maximum(du_step[:, :-1], du_step[:, 1:]),
        np.maximum(dv_step[:-1, :], dv_step[1:, :]),
    )
    if score.size == 0 or float(score.max()) < 1e-6:
        return np.empty((0, 2))
    thresh = np.quantile(score, 1.0 - top_fraction)
    thresh = max(float(thresh), float(score.max()) * 0.25)
    ci, cj = np.nonzero(score >= thresh)
    if len(ci) == 0:
        return np.empty((0, 2))
    # 過大にならないよう上限 200 セル
    if len(ci) > 200:
        order = np.argsort(score[ci, cj])[::-1][:200]
        ci, cj = ci[order], cj[order]
    extra = []
    subs = np.array([0.25, 0.5, 0.75])
    for i, j in zip(ci, cj):
        uu = us[i] + subs * (us[i + 1] - us[i])
        vv = vs[j] + subs * (vs[j + 1] - vs[j])
        eu, ev = np.meshgrid(uu, vv, indexing="ij")
        extra.append(np.column_stack([eu.ravel(), ev.ravel()]))
    return np.vstack(extra) if extra else np.empty((0, 2))


def sample_surface_uv(surface, base_u=33, base_v=33, curvature_refine=True,
                      trim_outer=None, trim_holes=None, boundary_div=24):
    """NURBS Surface 上の高密度標本UVを生成（端・ノット近傍・曲率極値付近含む）。"""
    us = _axis_samples(surface.u.t, base_u)
    vs = _axis_samples(surface.v.t, base_v)
    ug, vg = np.meshgrid(us, vs, indexing="ij")
    uv = np.column_stack([ug.ravel(), vg.ravel()])

    extra_list = [uv]
    if curvature_refine:
        hi = _estimate_curvature_refine_uv(surface, us, vs)
        if len(hi):
            extra_list.append(hi)
    uv_all = np.vstack(extra_list)

    if trim_outer is not None or trim_holes:
        uv_all = _filter_trimmed_uv(uv_all, trim_outer, trim_holes)
        bnd = []
        if trim_outer is not None:
            bnd.append(_sample_poly_boundary(trim_outer, boundary_div))
        if trim_holes:
            for h in trim_holes:
                bnd.append(_sample_poly_boundary(h, boundary_div))
        if bnd:
            uv_all = np.vstack([uv_all, *bnd])

    # UVの重複除去
    _, uniq_idx = np.unique(np.round(uv_all, 11), axis=0, return_index=True)
    return uv_all[np.sort(uniq_idx)]


def sample_mesh_points(verts_mm, triangles, uv=None, edge_div=2):
    """メッシュ各三角形の頂点・辺上分割点・重心を抽出する。

    edge_div=2 -> 辺中点 (1/2)
    edge_div=3 -> 辺三等分点 (1/3, 2/3)
    """
    v = np.asarray(verts_mm, dtype=np.float64)
    t = np.asarray(triangles, dtype=np.int64)
    has_uv = uv is not None
    uv_arr = np.asarray(uv, dtype=np.float64) if has_uv else None

    pts_list = [v[np.unique(t)]]
    uv_list = [uv_arr[np.unique(t)]] if has_uv else []

    # 共有辺を重複なく抽出
    edges = np.sort(t[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    edges = np.unique(edges, axis=0)
    if edge_div >= 2:
        for k in range(1, edge_div):
            alpha = k / edge_div
            pts_list.append((1.0 - alpha) * v[edges[:, 0]] + alpha * v[edges[:, 1]])
            if has_uv:
                uv_list.append((1.0 - alpha) * uv_arr[edges[:, 0]] + alpha * uv_arr[edges[:, 1]])

    # 各三角形の重心
    pts_list.append(v[t].mean(axis=1))
    if has_uv:
        uv_list.append(uv_arr[t].mean(axis=1))

    pts = np.vstack(pts_list)
    uvs = np.vstack(uv_list) if has_uv else None
    return pts, uvs


def _gauss_newton_project(points_mm, surface, uv0, u_bounds, v_bounds, max_iter=16):
    """初期UV uv0 (N,2) からダンピング付きガウス・ニュートンで曲面最近点を求める。"""
    uv = np.empty_like(uv0, dtype=np.float64)
    uv[:, 0] = np.clip(uv0[:, 0], u_bounds[0], u_bounds[1])
    uv[:, 1] = np.clip(uv0[:, 1], v_bounds[0], v_bounds[1])

    p_eval, du, dv = surface.evaluate(uv[:, 0], uv[:, 1])
    r = m_to_mm(p_eval) - points_mm
    d2 = np.einsum("ij,ij->i", r, r)
    lam = np.full(len(uv), 1e-6, dtype=np.float64)
    active = np.ones(len(uv), dtype=bool)

    for _ in range(max_iter):
        idx = np.flatnonzero(active)
        if len(idx) == 0:
            break
        su = m_to_mm(du[idx])
        sv = m_to_mm(dv[idx])
        ri = r[idx]
        g11 = np.einsum("ij,ij->i", su, su) + lam[idx]
        g12 = np.einsum("ij,ij->i", su, sv)
        g22 = np.einsum("ij,ij->i", sv, sv) + lam[idx]
        b1 = -np.einsum("ij,ij->i", su, ri)
        b2 = -np.einsum("ij,ij->i", sv, ri)

        det = g11 * g22 - g12 * g12
        good = det > 1e-24
        step_u = np.where(good, (g22 * b1 - g12 * b2) / np.maximum(det, 1e-24), 0.0)
        step_v = np.where(good, (-g12 * b1 + g11 * b2) / np.maximum(det, 1e-24), 0.0)

        # 過大ステップをUV範囲幅の0.25倍に制限
        span_u = max(u_bounds[1] - u_bounds[0], 1e-12)
        span_v = max(v_bounds[1] - v_bounds[0], 1e-12)
        step_norm = np.maximum(np.abs(step_u) / span_u, np.abs(step_v) / span_v)
        scale = np.minimum(1.0, 0.25 / np.maximum(step_norm, 1e-12))
        step_u *= scale
        step_v *= scale

        nu = np.clip(uv[idx, 0] + step_u, u_bounds[0], u_bounds[1])
        nv = np.clip(uv[idx, 1] + step_v, v_bounds[0], v_bounds[1])
        cand_p, cand_du, cand_dv = surface.evaluate(nu, nv)
        cand_r = m_to_mm(cand_p) - points_mm[idx]
        cand_d2 = np.einsum("ij,ij->i", cand_r, cand_r)

        improved = cand_d2 < d2[idx] - 1e-24
        # 改善した点を更新
        if np.any(improved):
            up = idx[improved]
            move = np.hypot(nu[improved] - uv[up, 0], nv[improved] - uv[up, 1])
            uv[up, 0] = nu[improved]
            uv[up, 1] = nv[improved]
            r[up] = cand_r[improved]
            du[up] = cand_du[improved]
            dv[up] = cand_dv[improved]
            d2[up] = cand_d2[improved]
            lam[up] = np.maximum(lam[up] * 0.3, 1e-10)
            active[up[move < 1e-11]] = False

        # 改善しなかった点はダンピング増加（大きくなったら停止）
        not_imp = ~improved
        if np.any(not_imp):
            dn = idx[not_imp]
            lam[dn] *= 10.0
            active[dn[lam[dn] > 1e6]] = False

    pts_out = m_to_mm(surface.evaluate(uv[:, 0], uv[:, 1])[0])
    dists = np.sqrt(np.maximum(d2, 0.0))
    return dists, uv, pts_out


def point_to_surface_distances(points_mm, surface, init_uv=None, ref_u=65, ref_v=65,
                               max_iter=16, trim_outer=None, trim_holes=None, boundary_div=32):
    """点群 points_mm (N,3) から NURBS Surface への最短距離を算出（mm）。"""
    pts = np.asarray(points_mm, dtype=np.float64).reshape(-1, 3)
    n = len(pts)
    if n == 0:
        return np.empty(0), np.empty((0, 2)), np.empty((0, 3))

    u_bounds = (float(surface.u.t[0]), float(surface.u.t[-1]))
    v_bounds = (float(surface.v.t[0]), float(surface.v.t[-1]))

    ref_uv = sample_surface_uv(
        surface, base_u=ref_u, base_v=ref_v, curvature_refine=False,
        trim_outer=trim_outer, trim_holes=trim_holes, boundary_div=boundary_div,
    )
    ref_pts = m_to_mm(surface.evaluate(ref_uv[:, 0], ref_uv[:, 1])[0])
    tree = cKDTree(ref_pts)
    k = min(3, len(ref_pts))
    _, nbrs = tree.query(pts, k=k)
    if k == 1:
        nbrs = nbrs[:, None]

    best_d = np.full(n, np.inf)
    best_uv = np.zeros((n, 2), dtype=np.float64)
    best_p = np.zeros((n, 3), dtype=np.float64)

    has_trim = trim_outer is not None or bool(trim_holes)
    candidates = [ref_uv[nbrs[:, j]] for j in range(k)]
    if init_uv is not None:
        candidates.insert(0, np.asarray(init_uv, dtype=np.float64))

    for uv0 in candidates:
        d, uv_sol, p_sol = _gauss_newton_project(pts, surface, uv0, u_bounds, v_bounds, max_iter=max_iter)
        if has_trim:
            ok = np.ones(n, dtype=bool)
            if trim_outer is not None:
                ok &= _points_in_poly_2d(uv_sol, np.asarray(trim_outer, dtype=np.float64))
            if trim_holes:
                for h in trim_holes:
                    ok &= ~_points_in_poly_2d(uv_sol, np.asarray(h, dtype=np.float64))
            d = np.where(ok, d, np.inf)
        better = d < best_d
        if np.any(better):
            best_d[better] = d[better]
            best_uv[better] = uv_sol[better]
            best_p[better] = p_sol[better]

    # トリム境界外に落ちた点は参照点群（境界含む）との距離でフォールバック
    if has_trim:
        inf_mask = ~np.isfinite(best_d)
        if np.any(inf_mask):
            d_fb, i_fb = tree.query(pts[inf_mask], k=1)
            best_d[inf_mask] = d_fb
            best_uv[inf_mask] = ref_uv[i_fb]
            best_p[inf_mask] = ref_pts[i_fb]

    return best_d, best_uv, best_p


def evaluate_limits(bidirectional_max_mm, *, min_feature_mm=None, sampled_mm=None):
    """film / game / collision および薄肉・小穴の1/10上限に対する合否を判定。"""
    bmax = float(bidirectional_max_mm)
    base_pass = {k: bool(bmax <= lim) for k, lim in LIMITS.items()}
    feature_limit = None
    feature_pass = None
    effective_limits = dict(LIMITS)
    effective_pass = dict(base_pass)
    if min_feature_mm is not None:
        feat = float(min_feature_mm)
        if not np.isfinite(feat) or feat <= 0:
            raise ValueError("min_feature_mm は正の有限値が必要です")
        feature_limit = feat / 10.0
        feature_pass = bool(bmax <= feature_limit)
        effective_limits = {k: min(lim, feature_limit) for k, lim in LIMITS.items()}
        effective_pass = {k: bool(bmax <= lim) for k, lim in effective_limits.items()}

    out = dict(
        bidirectional_max_mm=bmax,
        base_limits_mm=dict(LIMITS),
        pass_base=base_pass,
        min_feature_mm=float(min_feature_mm) if min_feature_mm is not None else None,
        feature_limit_mm=feature_limit,
        pass_feature_limit=feature_pass,
        effective_limits_mm=effective_limits,
        pass_effective=effective_pass,
    )
    if sampled_mm is not None:
        s = float(sampled_mm)
        out["sampled_mm"] = s
        out["delta_vs_sampled_mm"] = bmax - s
        out["ratio_to_sampled"] = (bmax / s) if s > 1e-12 else (None if bmax <= 1e-12 else float("inf"))
    return out


def audit_surface_mesh(surface, verts_mm, triangles, *, uv=None, sampled_mm=None,
                       min_feature_mm=None, base_u=33, base_v=33, edge_div=2,
                       trim_outer=None, trim_holes=None, return_arrays=False):
    """NURBS Surface と三角網の双方向偏差を監査して統計・合否を返す。"""
    v = np.asarray(verts_mm, dtype=np.float64)
    t = np.asarray(triangles, dtype=np.int64)
    tris = v[t]

    # 順方向: 厳密曲面 -> メッシュ
    surf_uv = sample_surface_uv(
        surface, base_u=base_u, base_v=base_v, curvature_refine=True,
        trim_outer=trim_outer, trim_holes=trim_holes,
    )
    surf_pts = m_to_mm(surface.evaluate(surf_uv[:, 0], surf_uv[:, 1])[0])
    fwd_d, fwd_q, fwd_tri = point_to_mesh_distances(surf_pts, tris)

    # 逆方向: メッシュ -> 厳密曲面
    mesh_pts, mesh_uv = sample_mesh_points(v, t, uv=uv, edge_div=edge_div)
    rev_d, rev_uv, rev_q = point_to_surface_distances(
        mesh_pts, surface, init_uv=mesh_uv,
        trim_outer=trim_outer, trim_holes=trim_holes,
    )

    fwd_i = int(np.argmax(fwd_d))
    rev_i = int(np.argmax(rev_d))
    fwd_max = float(fwd_d[fwd_i])
    rev_max = float(rev_d[rev_i])
    bmax = max(fwd_max, rev_max)

    report = dict(
        forward_samples=int(len(surf_pts)),
        reverse_samples=int(len(mesh_pts)),
        forward_max_mm=fwd_max,
        forward_p95_mm=float(np.percentile(fwd_d, 95)),
        forward_median_mm=float(np.median(fwd_d)),
        forward_worst_uv=surf_uv[fwd_i].tolist(),
        forward_worst_point_mm=surf_pts[fwd_i].tolist(),
        forward_worst_mesh_point_mm=fwd_q[fwd_i].tolist(),
        forward_worst_tri=int(fwd_tri[fwd_i]),
        reverse_max_mm=rev_max,
        reverse_p95_mm=float(np.percentile(rev_d, 95)),
        reverse_median_mm=float(np.median(rev_d)),
        reverse_worst_point_mm=mesh_pts[rev_i].tolist(),
        reverse_worst_surface_point_mm=rev_q[rev_i].tolist(),
        reverse_worst_uv=rev_uv[rev_i].tolist(),
        **evaluate_limits(bmax, min_feature_mm=min_feature_mm, sampled_mm=sampled_mm),
    )
    if return_arrays:
        report["_arrays"] = dict(
            surf_pts_mm=surf_pts,
            surf_uv=surf_uv,
            forward_dist_mm=fwd_d,
            forward_tri=fwd_tri,
            mesh_pts_mm=mesh_pts,
            reverse_dist_mm=rev_d,
        )
    return report


def audit_occt_samples(surface_points_mm, verts_mm, triangles, reverse_dists_mm=None, *,
                       sampled_mm=None, min_feature_mm=None):
    """別プロセスで OCCT から抽出した厳密面点列とメッシュの偏差を監査する。"""
    spts = np.asarray(surface_points_mm, dtype=np.float64).reshape(-1, 3)
    v = np.asarray(verts_mm, dtype=np.float64)
    t = np.asarray(triangles, dtype=np.int64)
    fwd_d, fwd_q, fwd_tri = point_to_mesh_distances(spts, v[t])
    fwd_i = int(np.argmax(fwd_d))
    fwd_max = float(fwd_d[fwd_i])

    rev_max = None
    rev_p95 = None
    rev_count = 0
    if reverse_dists_mm is not None:
        rd = np.asarray(reverse_dists_mm, dtype=np.float64).ravel()
        rev_count = int(len(rd))
        if rev_count:
            rev_max = float(rd.max())
            rev_p95 = float(np.percentile(rd, 95))

    bmax = fwd_max if rev_max is None else max(fwd_max, rev_max)
    return dict(
        forward_samples=int(len(spts)),
        reverse_samples=rev_count,
        forward_max_mm=fwd_max,
        forward_p95_mm=float(np.percentile(fwd_d, 95)),
        forward_worst_point_mm=spts[fwd_i].tolist(),
        forward_worst_mesh_point_mm=fwd_q[fwd_i].tolist(),
        forward_worst_tri=int(fwd_tri[fwd_i]),
        reverse_max_mm=rev_max,
        reverse_p95_mm=rev_p95,
        **evaluate_limits(bmax, min_feature_mm=min_feature_mm, sampled_mm=sampled_mm),
    )
