# Copyright (c) 2026 Lida
"""汎用 UV 展開基盤（ENG-28）。

任意の Part（三角面・四角面両対応）に対して投影展開および自動展開を行い、
シーム沿いの頂点分割時に V/T/mat/col/ink/ridge/N/Nk/W/keys/weld/wind/solid_xyz
および quads を整合維持する。外部3Dソフトは使わず numpy / scipy / PIL / cv2 のみで動作する。
"""
from __future__ import annotations

import math
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu

from .core.geom import Part, tris, unit

MODES = ("auto", "planar", "box", "cylinder", "sphere")
AXES = {"x": (1, 2, 0), "y": (2, 0, 1), "z": (0, 1, 2)}


# ---------------------------------------------------------------------------
# 入力検証・基本幾何ヘルパ
# ---------------------------------------------------------------------------

def _validate_part(part: Part) -> None:
    if not isinstance(part, Part):
        raise ValueError("part には halo.core.geom.Part を指定してください")
    if len(part.V) == 0 or len(part.T) == 0:
        raise ValueError(f"{part.name}: 頂点または面が空のため UV 展開できません")
    if part.T.ndim != 2 or part.T.shape[1] != 3:
        raise ValueError(f"{part.name}: T の形状は (t, 3) である必要があります")
    if part.T.min() < 0 or part.T.max() >= len(part.V):
        raise ValueError(f"{part.name}: T に範囲外の頂点番号があります")


def _normalize_seams(seams, n_verts: int) -> set[tuple[int, int]]:
    out: set[tuple[int, int]] = set()
    if seams is None:
        return out
    arr = np.asarray(list(seams) if not isinstance(seams, np.ndarray) else seams)
    if arr.size == 0:
        return out
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError("seams は (k, 2) の頂点番号ペア列で指定してください")
    if not np.issubdtype(arr.dtype, np.integer):
        raise ValueError("seams の頂点番号は整数で指定してください")
    if arr.min() < 0 or arr.max() >= n_verts:
        raise ValueError(f"seams に範囲外の頂点番号があります（0〜{n_verts - 1}）")
    for a, b in arr.tolist():
        if a != b:
            out.add((a, b) if a < b else (b, a))
    return out


def _tri_geom(V: np.ndarray, T: np.ndarray):
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    cr = np.cross(b - a, c - a)
    len2 = np.linalg.norm(cr, axis=1)
    area = 0.5 * len2
    fn = cr / np.maximum(len2, 1e-16)[:, None]
    ctr = (a + b + c) / 3.0
    return fn, area, ctr


def _signed_area_2d(uv: np.ndarray) -> np.ndarray:
    """(t, 3, 2) -> (t,) 符号付き面積"""
    e1 = uv[:, 1] - uv[:, 0]
    e2 = uv[:, 2] - uv[:, 0]
    return 0.5 * (e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])


def _basis_from_normal(n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = unit(n)
    ref = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = unit(np.cross(ref, n))
    v = unit(np.cross(n, u))
    return u, v


def _quad_tri_groups(part: Part) -> tuple[np.ndarray | None, bool]:
    """part.quads が part.T と整合する場合、各三角の元ポリゴン番号配列を返す。"""
    Q = getattr(part, "quads", None)
    if Q is None:
        return None, False
    Tq, src = tris(Q)
    if len(Tq) == len(part.T) and np.array_equal(Tq, part.T):
        return src, True
    return None, False


def _fit_uv_box(corner_uv: np.ndarray, margin: float, scale: float | None = None) -> np.ndarray:
    """UV 群をアスペクト比維持で [margin, 1-margin] に収める（scale 指定時は中央基準で倍率適用）。"""
    out = corner_uv.astype(np.float64, copy=True)
    mn = out.min(axis=(0, 1))
    mx = out.max(axis=(0, 1))
    ctr = 0.5 * (mn + mx)
    span = np.maximum(mx - mn, 1e-12)
    if scale is not None:
        return (out - ctr) * float(scale) + 0.5
    avail = max(1.0 - 2.0 * margin, 1e-6)
    s = avail / float(span.max())
    return (out - ctr) * s + 0.5


def _min_bbox_rotate(U: np.ndarray) -> np.ndarray:
    """2D 点群を最小面積の軸平行矩形へ回転（粗探索＋PCA併用）。"""
    if len(U) < 3:
        return U
    c = U.mean(0)
    P = U - c
    # PCA 主軸も候補に含める
    cov = P.T @ P
    vals, vecs = np.linalg.eigh(cov)
    best_a = math.atan2(vecs[1, -1], vecs[0, -1])
    best_area = float("inf")
    best_R = np.eye(2)
    angles = np.concatenate([np.array([best_a, best_a + math.pi * 0.5]), np.linspace(0.0, math.pi * 0.5, 18, endpoint=False)])
    for a in angles:
        ca, sa = math.cos(a), math.sin(a)
        R = np.array([[ca, sa], [-sa, ca]])
        Q = P @ R.T
        ext = Q.max(0) - Q.min(0)
        area = float(ext[0] * ext[1])
        # 横長にそろえて棚詰め効率を上げる
        if ext[1] > ext[0]:
            area_cmp = area
            if area_cmp < best_area - 1e-12:
                best_area = area_cmp
                best_R = np.array([[0.0, 1.0], [-1.0, 0.0]]) @ R
        else:
            if area < best_area - 1e-12:
                best_area = area
                best_R = R
    return P @ best_R.T


# ---------------------------------------------------------------------------
# シーム沿い頂点分割＆属性整合
# ---------------------------------------------------------------------------

def _split_part_by_corner_uv(
    part: Part,
    corner_uv: np.ndarray,
    face_island: np.ndarray | None = None,
    tol: float = 1e-6,
) -> Part:
    """三角コーナー UV (t,3,2) からシーム沿いの頂点を分割し、全頂点属性と quads を整合維持する。"""
    n_orig = len(part.V)
    n_tris = len(part.T)
    if face_island is None:
        face_island = np.zeros(n_tris, dtype=np.int64)

    # 元の頂点・アイランド・量子化UVで一意化（構造化 NumPy unique で出現順を保持）
    q_uv = np.round(corner_uv / tol).astype(np.int64)
    flat_T = part.T.ravel()
    flat_isl = np.repeat(face_island, 3)
    flat_q = q_uv.reshape(-1, 2)
    flat_uv = corner_uv.reshape(-1, 2)

    keys = np.empty(
        n_tris * 3,
        dtype=[("ov", np.int64), ("isl", np.int64), ("qu", np.int64), ("qv", np.int64)],
    )
    keys["ov"] = flat_T
    keys["isl"] = flat_isl
    keys["qu"] = flat_q[:, 0]
    keys["qv"] = flat_q[:, 1]

    _, first_idx, inv_sorted = np.unique(keys, return_index=True, return_inverse=True)
    order = np.argsort(first_idx, kind="stable")
    first_in_order = first_idx[order]
    rank = np.empty(len(order), dtype=np.int64)
    rank[order] = np.arange(len(order), dtype=np.int64)
    flat_new = rank[inv_sorted]

    new_T = flat_new.reshape(n_tris, 3)
    src = flat_T[first_in_order].astype(np.int64, copy=True)
    new_uv = flat_uv[first_in_order].astype(np.float64, copy=True)

    # 全頂点を網羅していて分割不要・順序も一致できるケースは元順序を温存
    if len(src) == n_orig and np.array_equal(np.sort(src), np.arange(n_orig)):
        inv = np.empty(n_orig, dtype=np.int64)
        inv[src] = np.arange(n_orig, dtype=np.int64)
        new_T = src[new_T]
        ordered_uv = np.zeros((n_orig, 2), dtype=np.float64)
        ordered_uv[src] = new_uv
        src = np.arange(n_orig, dtype=np.int64)
        new_uv = ordered_uv

    split_occurred = (len(src) != n_orig) or not np.array_equal(src, np.arange(n_orig))

    # 全頂点属性の整合コピー
    new_V = part.V[src].copy()
    new_col = part.col[src].copy() if part.col is not None else None
    new_ink = part.ink[src].copy() if part.ink is not None else None
    new_ridge = part.ridge[src].copy() if part.ridge is not None else None
    new_N = part.N[src].copy() if part.N is not None else None
    new_Nk = part.Nk[src].copy() if part.Nk is not None else None
    new_wind = part.wind[src].copy() if part.wind is not None else None
    new_solid_xyz = part.solid_xyz[src].copy() if part.solid_xyz is not None else None
    new_W = {k: np.asarray(w, dtype=float)[src].copy() for k, w in part.W.items()} if part.W else {}
    new_keys = {k: np.asarray(d, dtype=float)[src].copy() for k, d in part.keys.items()} if part.keys else {}
    if part.weld is not None:
        new_weld = np.asarray(part.weld, dtype=np.int64)[src].copy()
    elif split_occurred:
        # シーム分割前の元頂点番号を weld に残し、法線計算の連続性を保つ
        new_weld = src.copy()
    else:
        new_weld = None

    # quads 整合
    new_quads = _remap_quads(part, new_T)

    return Part(
        name=part.name,
        V=new_V,
        T=new_T,
        mats=list(part.mats),
        mat=part.mat.copy(),
        uv=new_uv,
        col=new_col,
        ink=new_ink,
        ridge=new_ridge,
        W=new_W,
        keys=new_keys,
        weld=new_weld,
        N=new_N,
        wind=new_wind,
        Nk=new_Nk,
        quads=new_quads,
        solid_xyz=new_solid_xyz,
    )


def _remap_quads(part: Part, new_T: np.ndarray):
    Q = getattr(part, "quads", None)
    if Q is None:
        return None
    _, ok = _quad_tri_groups(part)
    if not ok:
        return None

    is_arr = isinstance(Q, np.ndarray) and Q.ndim == 2 and Q.shape[1] == 4
    rows = Q if is_arr else Q
    out_rows = []
    o = 0
    max_n = 0
    for f in rows:
        if is_arr:
            verts = f[f >= 0]
        else:
            verts = np.asarray(f, dtype=np.int64)
            verts = verts[verts >= 0]
        m = len(verts)
        if m < 3:
            continue
        nt = m - 2
        if m == 3:
            t0 = new_T[o]
            out_rows.append([int(t0[0]), int(t0[1]), int(t0[2])])
            max_n = max(max_n, 3)
        elif m == 4:
            t0, t1 = new_T[o], new_T[o + 1]
            # 対角線 [0, 2] の両端が同じ新頂点なら四角面を維持、割れたら2三角へ展開
            if t0[0] == t1[0] and t0[2] == t1[1]:
                out_rows.append([int(t0[0]), int(t0[1]), int(t0[2]), int(t1[2])])
                max_n = max(max_n, 4)
            else:
                out_rows.append([int(t0[0]), int(t0[1]), int(t0[2])])
                out_rows.append([int(t1[0]), int(t1[1]), int(t1[2])])
                max_n = max(max_n, 3)
        else:
            intact = True
            poly = [int(new_T[o, 0]), int(new_T[o, 1]), int(new_T[o, 2])]
            for a in range(1, nt):
                ta = new_T[o + a]
                if ta[0] != poly[0] or ta[1] != poly[-1]:
                    intact = False
                    break
                poly.append(int(ta[2]))
            if intact:
                out_rows.append(poly)
                max_n = max(max_n, len(poly))
            else:
                for a in range(nt):
                    ta = new_T[o + a]
                    out_rows.append([int(ta[0]), int(ta[1]), int(ta[2])])
                    max_n = max(max_n, 3)
        o += nt

    if not out_rows:
        return None
    if is_arr or max_n <= 4:
        arr = np.full((len(out_rows), 4), -1, dtype=np.int64)
        for i, r in enumerate(out_rows):
            arr[i, :len(r)] = r
        return arr
    return out_rows


# ---------------------------------------------------------------------------
# アイランド分割・歪み低減・重なり排除・面積比維持パッキング
# ---------------------------------------------------------------------------

def _build_face_adjacency(T: np.ndarray, seams: set[tuple[int, int]]):
    """辺共有で隣接する三角ペアを構築する（seams の辺は遮断）。"""
    n_tris = len(T)
    adj: list[list[int]] = [[] for _ in range(n_tris)]
    if n_tris == 0:
        return adj

    u = T[:, [0, 1, 2]].ravel().astype(np.int64, copy=False)
    v = T[:, [1, 2, 0]].ravel().astype(np.int64, copy=False)
    tri = np.repeat(np.arange(n_tris, dtype=np.int64), 3)
    fwd = u < v
    e0 = np.where(fwd, u, v)
    e1 = np.where(fwd, v, u)

    max_v = int(e1.max()) + 1
    if max_v < (1 << 31):
        stride = np.int64(max_v)
        keys = e0 * stride + e1
        if seams:
            seam_arr = np.asarray(list(seams), dtype=np.int64)
            seam_keys = seam_arr[:, 0] * stride + seam_arr[:, 1]
            keep = ~np.isin(keys, seam_keys)
            keys = keys[keep]
            tri = tri[keep]
            fwd = fwd[keep]
    else:
        keys = np.empty(len(e0), dtype=[("e0", np.int64), ("e1", np.int64)])
        keys["e0"] = e0
        keys["e1"] = e1
        if seams:
            seam_arr = np.asarray(list(seams), dtype=np.int64)
            seam_keys = np.empty(len(seam_arr), dtype=keys.dtype)
            seam_keys["e0"] = seam_arr[:, 0]
            seam_keys["e1"] = seam_arr[:, 1]
            keep = ~np.isin(keys, seam_keys)
            keys = keys[keep]
            tri = tri[keep]
            fwd = fwd[keep]

    if len(keys) < 2:
        return adj

    order = np.argsort(keys, kind="stable")
    keys_s = keys[order]
    tri_s = tri[order]
    fwd_s = fwd[order]

    is_start = np.empty(len(keys_s), dtype=bool)
    is_start[0] = True
    is_start[1:] = keys_s[1:] != keys_s[:-1]
    starts = np.flatnonzero(is_start)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = len(keys_s)
    pairs = starts[(ends - starts) == 2]
    if len(pairs) == 0:
        return adj

    # 向きが反対（通常の多様体共有辺）のときだけ接続
    valid = fwd_s[pairs] != fwd_s[pairs + 1]
    p_ok = pairs[valid]
    for t0, t1 in zip(tri_s[p_ok].tolist(), tri_s[p_ok + 1].tolist()):
        adj[t0].append(t1)
        adj[t1].append(t0)
    return adj


def _segment_islands(part: Part, fn: np.ndarray, area: np.ndarray, angle_deg: float, seams: set[tuple[int, int]]) -> list[np.ndarray]:
    """面法線角度（隣接＋アイランド平均法線の両方）と seams でアイランド分割する。"""
    n_tris = len(part.T)
    adj = _build_face_adjacency(part.T, seams)
    cos_thr = math.cos(math.radians(min(angle_deg, 89.0)))
    cos_step = math.cos(math.radians(angle_deg))

    # quad グルーピング：同じ四角面内の2三角は seams が無い限り極端な折れ以外は同島を優先
    q_src, has_quad = _quad_tri_groups(part)
    q_to_tris: dict[int, list[int]] = {}
    if has_quad and q_src is not None:
        for ti, qi in enumerate(q_src.tolist()):
            q_to_tris.setdefault(qi, []).append(ti)

    assigned = np.full(n_tris, -1, dtype=np.int64)
    # 面積の大きい面から開始すると安定した主アイランドになる
    order = np.argsort(-area)
    islands: list[np.ndarray] = []

    for seed in order.tolist():
        if assigned[seed] >= 0:
            continue
        isl_id = len(islands)
        if area[seed] <= 1e-16:
            assigned[seed] = isl_id
            islands.append(np.array([seed], dtype=np.int64))
            continue

        members = [seed]
        assigned[seed] = isl_id
        n_sum = fn[seed] * area[seed]
        a_sum = float(area[seed])
        stack = [seed]

        # 同じ quad の相方三角を先にチェック
        while stack:
            cur = stack.pop()
            avg_n = n_sum / max(np.linalg.norm(n_sum), 1e-16)

            cand = list(adj[cur])
            if has_quad and q_src is not None:
                siblings = q_to_tris.get(int(q_src[cur]), ())
                for sib in siblings:
                    if sib != cur and sib in adj[cur]:
                        cand.append(sib)

            for nb in cand:
                if assigned[nb] >= 0:
                    continue
                if area[nb] <= 1e-16:
                    assigned[nb] = isl_id
                    members.append(nb)
                    continue
                d_step = float(np.dot(fn[cur], fn[nb]))
                d_avg = float(np.dot(avg_n, fn[nb]))
                # 同 quad で共有辺が seam でない場合は折れ角を少し緩める
                same_q = has_quad and q_src is not None and q_src[cur] == q_src[nb]
                ok = (d_step >= cos_step and d_avg >= cos_thr) or (same_q and d_step >= math.cos(math.radians(min(angle_deg * 1.25, 80.0))) and d_avg >= math.cos(math.radians(min(angle_deg * 1.25, 85.0))))
                if ok:
                    assigned[nb] = isl_id
                    members.append(nb)
                    n_sum = n_sum + fn[nb] * area[nb]
                    a_sum += float(area[nb])
                    stack.append(nb)
        islands.append(np.asarray(members, dtype=np.int64))
    return islands


def _connected_subislands(T: np.ndarray, faces: np.ndarray) -> list[np.ndarray]:
    if len(faces) <= 1:
        return [faces]
    subT = T[faces]
    u, inv = np.unique(subT, return_inverse=True)
    inv = inv.reshape(-1, 3)
    n = len(u)
    r = np.concatenate([inv[:, 0], inv[:, 1], inv[:, 2], inv[:, 1], inv[:, 2], inv[:, 0]])
    c = np.concatenate([inv[:, 1], inv[:, 2], inv[:, 0], inv[:, 0], inv[:, 1], inv[:, 2]])
    g = coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n))
    nc, lbl = connected_components(g, directed=False)
    if nc == 1:
        return [faces]
    fl = lbl[inv[:, 0]]
    return [faces[fl == k] for k in range(nc)]


def _angle_area_metrics(V: np.ndarray, T: np.ndarray, corner_uv: np.ndarray) -> tuple[float, float]:
    """(面積歪み平均>=1, 角度歪み度>=0) を返す。"""
    def tri_angles(P):
        v0 = P[:, 1] - P[:, 0]
        v1 = P[:, 2] - P[:, 1]
        v2 = P[:, 0] - P[:, 2]
        e0 = np.maximum(np.linalg.norm(v0, axis=-1), 1e-16)
        e1 = np.maximum(np.linalg.norm(v1, axis=-1), 1e-16)
        e2 = np.maximum(np.linalg.norm(v2, axis=-1), 1e-16)
        c0 = np.clip((v0 * (-v2)).sum(-1) / (e0 * e2), -1.0, 1.0)
        c1 = np.clip((v1 * (-v0)).sum(-1) / (e1 * e0), -1.0, 1.0)
        c2 = np.clip((v2 * (-v1)).sum(-1) / (e2 * e1), -1.0, 1.0)
        return np.degrees(np.arccos(np.stack([c0, c1, c2], axis=-1)))

    P3 = V[T]
    a3 = 0.5 * np.linalg.norm(np.cross(P3[:, 1] - P3[:, 0], P3[:, 2] - P3[:, 0]), axis=1)
    a2 = np.abs(_signed_area_2d(corner_uv))
    valid = a3 > 1e-15
    if not valid.any():
        return 1.0, 0.0
    s3 = float(a3[valid].sum())
    s2 = float(a2[valid].sum())
    if s2 <= 1e-18:
        return 1e6, 180.0
    ratio = (a2[valid] / s2) / (a3[valid] / s3)
    area_dist = float(np.average(np.maximum(ratio, 1.0 / np.maximum(ratio, 1e-12)), weights=a3[valid]))
    ang3 = tri_angles(P3[valid])
    ang2 = tri_angles(corner_uv[valid])
    ang_dist = float(np.average(np.abs(ang3 - ang2).mean(axis=1), weights=a3[valid]))
    return area_dist, ang_dist


def _flatten_arap(X: np.ndarray, T: np.ndarray, U0: np.ndarray, it: int = 8) -> np.ndarray | None:
    """単一アイランドの UV を局所剛体化（ARAP）で歪み低減する。"""
    n, m = len(X), len(T)
    if n < 3 or m < 2:
        return None
    try:
        a, b, c = X[T[:, 0]], X[T[:, 1]], X[T[:, 2]]
        x = unit(b - a)
        z = unit(np.cross(b - a, c - a))
        y = np.cross(z, x)
        P = np.stack([
            np.zeros((m, 2)),
            np.stack([((b - a) * x).sum(1), np.zeros(m)], 1),
            np.stack([((c - a) * x).sum(1), ((c - a) * y).sum(1)], 1),
        ], axis=1)
        e = P[:, [2, 0, 1]] - P[:, [1, 2, 0]]

        def cot(s, t):
            return (s * t).sum(1) / np.maximum(np.abs(s[:, 0] * t[:, 1] - s[:, 1] * t[:, 0]), 1e-12)

        w = np.stack([cot(P[:, (k + 1) % 3] - P[:, k], P[:, (k + 2) % 3] - P[:, k]) for k in range(3)], 1).clip(0.05, 20.0)
        i, j = T[:, [1, 2, 0]], T[:, [2, 0, 1]]
        L = coo_matrix(
            (np.concatenate([w, w, -w, -w]).ravel(), (np.concatenate([i, j, i, j]).ravel(), np.concatenate([i, j, j, i]).ravel())),
            shape=(n, n),
        ).tocsc()
        L = L + coo_matrix(([1e-6], ([0], [0])), shape=(n, n)).tocsc()
        S = splu(L)
        U = U0.astype(np.float64, copy=True)
        for _ in range(it):
            f = U[j] - U[i]
            C = np.einsum("tk,tka,tkb->tab", w, f, e)
            a_ = C[:, 0, 0] + C[:, 1, 1]
            b_ = C[:, 1, 0] - C[:, 0, 1]
            ln = np.maximum(np.hypot(a_, b_), 1e-15)
            c_, s_ = a_ / ln, b_ / ln
            R = np.stack([np.stack([c_, -s_], 1), np.stack([s_, c_], 1)], 1)
            g = w[..., None] * np.einsum("tab,tkb->tka", R, e)
            B = np.zeros((n, 2), dtype=np.float64)
            np.add.at(B, j, g)
            np.add.at(B, i, -g)
            U = S.solve(B)
        if not np.isfinite(U).all():
            return None
        return U
    except Exception:
        return None


def _tri_overlap_2d(t1: np.ndarray, t2: np.ndarray, eps: float = 1e-9) -> bool:
    """2つの2D三角形が内部で重なるかを分離軸定理（SAT）で判定。"""
    # 高速 AABB 棄却
    if (t1[:, 0].max() <= t2[:, 0].min() + eps or t2[:, 0].max() <= t1[:, 0].min() + eps or
            t1[:, 1].max() <= t2[:, 1].min() + eps or t2[:, 1].max() <= t1[:, 1].min() + eps):
        return False
    for tri in (t1, t2):
        for k in range(3):
            e = tri[(k + 1) % 3] - tri[k]
            axis = np.array([-e[1], e[0]])
            ln = float(np.hypot(axis[0], axis[1]))
            if ln < 1e-14:
                continue
            axis /= ln
            p1 = t1 @ axis
            p2 = t2 @ axis
            if p1.max() <= p2.min() + eps or p2.max() <= p1.min() + eps:
                return False
    return True


def _has_internal_overlap(uv_tris: np.ndarray, local_T: np.ndarray) -> bool:
    """アイランド内の三角同士が内部で重なっていないかを検査。"""
    m = len(uv_tris)
    if m <= 1:
        return False
    # まず裏返りチェック
    sa = _signed_area_2d(uv_tris)
    if (sa <= 1e-14).any():
        return True
    # 頂点境界が重なるかをAABBソートスイープ（高速）
    mn = uv_tris.min(axis=1)
    mx = uv_tris.max(axis=1)
    if m <= 600:
        order = np.argsort(mn[:, 0])
        for ii in range(m):
            a = order[ii]
            ax_max = mx[a, 0]
            va = {int(local_T[a, 0]), int(local_T[a, 1]), int(local_T[a, 2])}
            for jj in range(ii + 1, m):
                b = order[jj]
                if mn[b, 0] >= ax_max - 1e-9:
                    break
                if mn[b, 1] >= mx[a, 1] - 1e-9 or mx[b, 1] <= mn[a, 1] + 1e-9:
                    continue
                vb = (int(local_T[b, 0]), int(local_T[b, 1]), int(local_T[b, 2]))
                # 辺共有の隣接三角は、正面積かつ同一向きなら辺で接するだけ
                shared = sum(1 for x in vb if x in va)
                if shared >= 2:
                    continue
                if _tri_overlap_2d(uv_tris[a], uv_tris[b]):
                    return True
        return False
    # 大規模アイランドは低解像度ラスタで重なり検出
    mn_all = mn.min(0)
    span = np.maximum(mx.max(0) - mn_all, 1e-12)
    res = 256
    norm = (uv_tris - mn_all) / span.max() * (res - 2) + 1.0
    occ = _raster_overlap_count(norm, res, inset=0.05)
    return int((occ > 1).sum()) > 0


def _project_island(V: np.ndarray, T: np.ndarray, faces: np.ndarray, fn: np.ndarray, area: np.ndarray, do_relax: bool = True):
    """1アイランドを最適基底へ投影＋歪み低減＋実面積比スケーリングして返す。"""
    subT = T[faces]
    u_verts, inv = np.unique(subT, return_inverse=True)
    local_T = inv.reshape(-1, 3)
    X = V[u_verts]

    a_f = area[faces]
    n_avg = np.sum(fn[faces] * np.maximum(a_f, 1e-16)[:, None], axis=0)
    if np.linalg.norm(n_avg) < 1e-12:
        n_avg = np.array([0.0, 0.0, 1.0])
    u_ax, v_ax = _basis_from_normal(n_avg)
    P = np.stack([(X - X.mean(0)) @ u_ax, (X - X.mean(0)) @ v_ax], axis=1)
    uv_t = P[local_T]
    if _signed_area_2d(uv_t).sum() < 0:
        P[:, 0] = -P[:, 0]
        uv_t = P[local_T]

    # 曲面パッチのみ歪み低減を試みる（平坦なら1:1のまま維持）
    if do_relax and len(faces) >= 3:
        cos_dev = float((fn[faces] * unit(n_avg)).sum(1).min())
        if cos_dev < 0.995:
            U_rel = _flatten_arap(X, local_T, P, it=10)
            if U_rel is not None:
                uv_rel_t = U_rel[local_T]
                if _signed_area_2d(uv_rel_t).sum() < 0:
                    U_rel[:, 0] = -U_rel[:, 0]
                    uv_rel_t = U_rel[local_T]
                if not _has_internal_overlap(uv_rel_t, local_T):
                    d0 = _angle_area_metrics(X, local_T, uv_t)
                    d1 = _angle_area_metrics(X, local_T, uv_rel_t)
                    # 角度歪みか面積歪みが改善していれば採用
                    if (d1[1] < d0[1] - 0.1 and d1[0] <= d0[0] * 1.15) or (d1[0] < d0[0] - 0.02 and d1[1] <= d0[1] + 0.5):
                        P = U_rel
                        uv_t = uv_rel_t

    return faces, u_verts, local_T, P


def _build_clean_islands(V: np.ndarray, T: np.ndarray, raw_islands: list[np.ndarray], fn: np.ndarray, area: np.ndarray):
    """各アイランドの投影を行い、裏返り・内部重なりがあれば自動再分割して重なり0を保証する。"""
    queue = list(raw_islands)
    out = []
    while queue:
        faces = queue.pop(0)
        if len(faces) == 0:
            continue
        faces, u_verts, local_T, P = _project_island(V, T, faces, fn, area, do_relax=True)
        uv_t = P[local_T]
        sa = _signed_area_2d(uv_t)

        # 単一三角は常に重なりなし
        if len(faces) == 1:
            if abs(sa[0]) <= 1e-18:
                # 退化三角でも最小正三角形へ退避
                P = np.array([[0.0, 0.0], [1e-5, 0.0], [0.0, 1e-5]], dtype=np.float64)
            else:
                if sa[0] < 0:
                    P[:, 0] = -P[:, 0]
            out.append((faces, local_T, P))
            continue

        # まず裏返り三角を分離
        neg = sa <= 1e-14
        if neg.any() and not neg.all():
            for sub in _connected_subislands(T, faces[~neg]):
                queue.append(sub)
            for sub in _connected_subislands(T, faces[neg]):
                queue.append(sub)
            continue

        # 内部自己重なりがあれば法線・位置の主軸で2分割
        if _has_internal_overlap(uv_t, local_T):
            _, _, ctr = _tri_geom(V, T[faces])
            n_f = fn[faces]
            # 法線の分散が大きければ法線PCA、小さければ位置PCAで分割
            n_var = float(np.var(n_f, axis=0).sum())
            feat = n_f if n_var > 0.05 else (ctr - ctr.mean(0))
            cov = (feat - feat.mean(0)).T @ (feat - feat.mean(0))
            _, vecs = np.linalg.eigh(cov)
            proj = (feat - feat.mean(0)) @ vecs[:, -1]
            med = float(np.median(proj))
            m0 = proj <= med
            if m0.all() or (~m0).all():
                m0 = np.zeros(len(faces), dtype=bool)
                m0[: len(faces) // 2] = True
            queue.append(faces[m0])
            queue.append(faces[~m0])
            continue

        out.append((faces, local_T, P))

    # 実面積比（1:1 テクセル密度）にスケーリング＋最小矩形回転＋原点移動
    final = []
    for faces, local_T, P in out:
        P_rot = _min_bbox_rotate(P)
        uv_t = P_rot[local_T]
        a3 = float(area[faces].sum())
        a2 = float(np.abs(_signed_area_2d(uv_t)).sum())
        if a3 > 1e-15 and a2 > 1e-18:
            sc = math.sqrt(a3 / a2)
            P_rot = P_rot * sc
        P_rot = P_rot - P_rot.min(0)
        # 幅・高さが極端に0になる退化ケースの保護
        ext = P_rot.max(0)
        if ext[0] < 1e-6 and ext[1] < 1e-6:
            tri_pts = np.array([[0.0, 0.0], [1e-5, 0.0], [0.0, 1e-5]], dtype=np.float64)
            P_rot = tri_pts[np.arange(len(P_rot)) % 3].copy()
        final.append((faces, local_T, P_rot))
    return final


def _pack_shelf_try(sizes: np.ndarray, order: np.ndarray, s: float, gap: float, border: float):
    """スケール s・隙間 gap・外枠 border で [0,1]^2 内に棚詰めできるかを返す。"""
    avail = 1.0 - 2.0 * border
    if avail <= 1e-6:
        return None
    pos = np.empty((len(sizes), 2), dtype=np.float64)
    x = border
    y = border
    row_h = 0.0
    max_x = border
    for idx in order.tolist():
        w = float(sizes[idx, 0]) * s
        h = float(sizes[idx, 1]) * s
        if w > avail + 1e-12 or h > avail + 1e-12:
            return None
        if x > border and x + w > 1.0 - border + 1e-12:
            x = border
            y += row_h + gap
            row_h = 0.0
        if y + h > 1.0 - border + 1e-12:
            return None
        pos[idx, 0] = x
        pos[idx, 1] = y
        x += w + gap
        max_x = max(max_x, x - gap)
        row_h = max(row_h, h)
    return pos, max_x + border, y + row_h + border


def _pack_islands(islands, margin: float, scale: float | None = None):
    """面積比を維持して [0, 1]^2 に矩形パッキング（margin 余白保証・重なり0）。"""
    n = len(islands)
    sizes = np.array([np.maximum(P.max(0), 1e-6) for _, _, P in islands], dtype=np.float64)
    order = np.argsort(-sizes[:, 1])  # 高さの降順

    # 要求 margin が島数に対して数学的に不可能な場合は比例縮小して [0,1] 内に確実に収める
    cols_est = max(1, int(math.ceil(math.sqrt(n))))
    max_feasible_gap = 0.72 / (cols_est + 1)
    gap = min(float(margin), max_feasible_gap)
    border = gap * 0.5

    total_area = float(np.prod(sizes, axis=1).sum())
    max_dim = float(sizes.max())
    hi = (1.0 - 2.0 * border) / max(max_dim, 1e-12)
    # もし scale が明示指定され、かつ収まる場合はその scale を優先
    if scale is not None and scale <= hi:
        res = _pack_shelf_try(sizes, order, float(scale), gap, border)
        if res is not None:
            pos, _, _ = res
            return pos, float(scale), gap

    # 二分探索で最大の一様スケールを決定
    lo = 0.0
    best = None
    # 上限から下限まで厳密に二分探索（上限テストの2重呼び出しを解消）
    res_hi = _pack_shelf_try(sizes, order, hi, gap, border)
    if res_hi is not None:
        lo = hi
        best = res_hi
    else:
        for _ in range(36):
            mid = 0.5 * (lo + hi)
            res = _pack_shelf_try(sizes, order, mid, gap, border)
            if res is not None:
                lo = mid
                best = res
            else:
                hi = mid

    if best is None:
        # 極端なケースの安全フォールバック：正方形グリッド配置
        g = max(1, int(math.ceil(math.sqrt(n))))
        cell = 1.0 / g
        pad = min(gap * 0.5, cell * 0.15)
        pos = np.empty((n, 2), dtype=np.float64)
        s_min = float("inf")
        for k, idx in enumerate(order.tolist()):
            r, c = divmod(k, g)
            s_min = min(s_min, (cell - 2 * pad) / max(float(sizes[idx].max()), 1e-12))
            pos[idx] = [c * cell + pad, r * cell + pad]
        return pos, s_min, pad * 2

    pos, used_w, used_h = best
    # 全体を使用領域中央へ寄せる
    shift_x = max(0.0, 0.5 * (1.0 - used_w))
    shift_y = max(0.0, 0.5 * (1.0 - used_h))
    pos = pos + np.array([shift_x, shift_y])
    return pos, lo, gap


# ---------------------------------------------------------------------------
# 公開 API: unwrap
# ---------------------------------------------------------------------------

def unwrap(
    part: Part,
    mode: str = "auto",
    *,
    angle: float = 45.0,
    margin: float = 0.02,
    axis: str = "z",
    scale: float | None = None,
    seams=None,
) -> Part:
    """任意の Part を UV 展開して新しい Part を返す。

    Parameters
    ----------
    part : Part
        対象メッシュ（三角面・四角面両対応。元オブジェクトは変更しない）。
    mode : str
        "auto" | "planar" | "box" | "cylinder" | "sphere"。
    angle : float
        auto / cylinder のアイランド分割しきい角度（度, 0 < angle <= 180）。
    margin : float
        パッキング余白（0 <= margin < 0.25）。
    axis : str
        投影基準軸（"x" | "y" | "z"）。
    scale : float | None
        任意の UV スケール倍率（> 0）。
    seams : iterable[(int, int)] | None
        強制的に分割するエッジ集合。
    """
    _validate_part(part)
    if mode not in MODES:
        raise ValueError(f"未対応の UV モード: {mode!r}（選択可能: {', '.join(MODES)}）")
    if axis not in AXES:
        raise ValueError(f"未対応の軸: {axis!r}（選択可能: x, y, z）")
    if not np.isfinite(angle) or angle <= 0.0 or angle > 180.0:
        raise ValueError(f"angle は 0〜180 の有限値で指定してください: {angle!r}")
    if not np.isfinite(margin) or margin < 0.0 or margin >= 0.25:
        raise ValueError(f"margin は 0 以上 0.25 未満で指定してください: {margin!r}")
    if scale is not None and (not np.isfinite(scale) or scale <= 0.0):
        raise ValueError(f"scale は正の有限値で指定してください: {scale!r}")

    seam_set = _normalize_seams(seams, len(part.V))
    V, T = part.V, part.T
    u_i, v_i, n_i = AXES[axis]
    fn, area, _ = _tri_geom(V, T)
    mn, mx = V.min(0), V.max(0)
    ctr = 0.5 * (mn + mx)

    if mode == "planar":
        uv_v = V[:, [u_i, v_i]]
        c_uv = uv_v[T]
        c_uv = _fit_uv_box(c_uv, margin, scale)
        return _split_part_by_corner_uv(part, c_uv, face_island=np.zeros(len(T), np.int64))

    if mode == "box":
        # 6方向の主軸面へ分類し、領域パック
        dom = np.argmax(np.abs(fn), axis=1)
        sgn = np.where(fn[np.arange(len(T)), dom] >= 0, 1, -1)
        face_grp = dom * 2 + (sgn < 0).astype(np.int64)
        # 各方向の接続成分をアイランドに
        raw_islands = []
        for g in range(6):
            idx = np.flatnonzero(face_grp == g)
            if len(idx) == 0:
                continue
            for sub in _connected_subislands(T, idx):
                raw_islands.append(sub)
        islands = _build_clean_islands(V, T, raw_islands, fn, area)
        return _finalize_packed(part, islands, margin, scale)

    if mode == "cylinder":
        # 上下キャップを分離して、胴体側を円筒展開（ラップアラウンド継ぎ目補正付き）
        cap_cos = math.cos(math.radians(min(angle, 55.0)))
        is_cap = np.abs(fn[:, n_i]) >= cap_cos
        barrel = np.flatnonzero(~is_cap)
        caps_pos = np.flatnonzero(is_cap & (fn[:, n_i] >= 0))
        caps_neg = np.flatnonzero(is_cap & (fn[:, n_i] < 0))

        islands = []
        if len(barrel) > 0:
            subT = T[barrel]
            dx = V[:, u_i] - ctr[u_i]
            dy = V[:, v_i] - ctr[v_i]
            dz = V[:, n_i] - ctr[n_i]
            theta = np.arctan2(dy, dx) / (2.0 * math.pi) + 0.5
            r_med = float(np.median(np.hypot(dx[subT], dy[subT])))
            circ = max(2.0 * math.pi * r_med, 1e-6)
            u_tri = theta[subT]
            # 0/1 シーム跨ぎ補正
            cross = (u_tri.max(axis=1) - u_tri.min(axis=1)) > 0.5
            u_tri = u_tri.copy()
            u_tri[cross] = np.where(u_tri[cross] < 0.5, u_tri[cross] + 1.0, u_tri[cross])
            v_tri = dz[subT]
            uv_barrel = np.stack([u_tri * circ, v_tri], axis=-1)
            # 頂点ローカル番号へ詰める（シームで split）
            q = np.round(uv_barrel / 1e-7).astype(np.int64)
            u_map: dict[tuple[int, int, int], int] = {}
            pts: list[np.ndarray] = []
            local_T = np.empty((len(barrel), 3), dtype=np.int64)
            for ti in range(len(barrel)):
                for k in range(3):
                    ov = int(subT[ti, k])
                    key = (ov, int(q[ti, k, 0]), int(q[ti, k, 1]))
                    li = u_map.get(key)
                    if li is None:
                        li = len(pts)
                        u_map[key] = li
                        pts.append(uv_barrel[ti, k])
                    local_T[ti, k] = li
            P_bar = np.asarray(pts, dtype=np.float64)
            if _signed_area_2d(P_bar[local_T]).sum() < 0:
                P_bar[:, 0] = -P_bar[:, 0]
            P_bar -= P_bar.min(0)
            islands.append((barrel, local_T, P_bar))

        raw_caps = []
        for grp in (caps_pos, caps_neg):
            if len(grp) > 0:
                raw_caps.extend(_connected_subislands(T, grp))
        if raw_caps:
            islands.extend(_build_clean_islands(V, T, raw_caps, fn, area))

        if len(islands) == 1 and scale is not None:
            faces, local_T, P = islands[0]
            c_uv = _fit_uv_box(P[local_T], margin, scale)
            return _split_part_by_corner_uv(part, c_uv, face_island=np.zeros(len(T), np.int64))
        return _finalize_packed(part, islands, margin, scale)

    if mode == "sphere":
        rv = unit(V - ctr)
        theta = np.arctan2(rv[:, v_i], rv[:, u_i]) / (2.0 * math.pi) + 0.5
        phi = 0.5 - np.arcsin(np.clip(rv[:, n_i], -1.0, 1.0)) / math.pi
        u_tri = theta[T].copy()
        v_tri = phi[T].copy()
        # 極点付近（u が不定）は他2点の平均にする
        horiz = np.hypot(rv[T, u_i], rv[T, v_i])
        pole = horiz < 1e-5
        for ti in np.flatnonzero(pole.any(axis=1)):
            good = ~pole[ti]
            if good.any():
                gu = u_tri[ti, good]
                if gu.max() - gu.min() > 0.5:
                    gu = np.where(gu < 0.5, gu + 1.0, gu)
                u_tri[ti, ~good] = float(gu.mean()) % 1.0
        # 0/1 シーム跨ぎ補正
        cross = (u_tri.max(axis=1) - u_tri.min(axis=1)) > 0.5
        u_tri[cross] = np.where(u_tri[cross] < 0.5, u_tri[cross] + 1.0, u_tri[cross])
        # 球の極の正則化
        c_uv = np.stack([u_tri, v_tri], axis=-1)
        if _signed_area_2d(c_uv).sum() < 0:
            c_uv[..., 0] = c_uv[..., 0].max() - c_uv[..., 0]
        c_uv = _fit_uv_box(c_uv, margin, scale)
        return _split_part_by_corner_uv(part, c_uv, face_island=np.zeros(len(T), np.int64))

    # mode == "auto"
    raw_islands = _segment_islands(part, fn, area, angle, seam_set)
    islands = _build_clean_islands(V, T, raw_islands, fn, area)
    return _finalize_packed(part, islands, margin, scale)


def _finalize_packed(part: Part, islands, margin: float, scale: float | None = None) -> Part:
    pos, s, _ = _pack_islands(islands, margin, scale)
    n_tris = len(part.T)
    corner_uv = np.zeros((n_tris, 3, 2), dtype=np.float64)
    face_island = np.zeros(n_tris, dtype=np.int64)
    for isl_id, (faces, local_T, P) in enumerate(islands):
        packed = P * s + pos[isl_id]
        corner_uv[faces] = packed[local_T]
        face_island[faces] = isl_id
    return _split_part_by_corner_uv(part, corner_uv, face_island=face_island)


# ---------------------------------------------------------------------------
# 計測 API: measure
# ---------------------------------------------------------------------------

def _raster_overlap_count(uv_tris_px: np.ndarray, res: int, inset: float = 0.02) -> np.ndarray:
    """内部重心座標で重なり回数を厳密計測（共有辺の誤検出を回避）。"""
    occ = np.zeros((res, res), dtype=np.int32)
    if len(uv_tris_px) == 0:
        return occ

    if inset > 0:
        ctr = uv_tris_px.mean(axis=1, keepdims=True)
        tris = ctr + (uv_tris_px - ctr) * (1.0 - inset)
    else:
        tris = uv_tris_px

    a = tris[:, 0]
    b = tris[:, 1]
    c = tris[:, 2]
    b1c1 = b[:, 1] - c[:, 1]
    c0b0 = c[:, 0] - b[:, 0]
    c1a1 = c[:, 1] - a[:, 1]
    a0c0 = a[:, 0] - c[:, 0]
    denom = b1c1 * a0c0 + c0b0 * (a[:, 1] - c[:, 1])

    mn = tris.min(axis=1)
    mx = tris.max(axis=1)
    x0_all = np.maximum(0, np.floor(mn[:, 0]).astype(np.int64))
    x1_all = np.minimum(res - 1, np.ceil(mx[:, 0]).astype(np.int64))
    y0_all = np.maximum(0, np.floor(mn[:, 1]).astype(np.int64))
    y1_all = np.minimum(res - 1, np.ceil(mx[:, 1]).astype(np.int64))

    keep = np.flatnonzero((np.abs(denom) >= 1e-9) & (x1_all >= x0_all) & (y1_all >= y0_all))
    if len(keep) == 0:
        return occ

    # 1D ブロードキャスト演算で meshgrid 割当を削減
    centers = np.arange(res, dtype=np.float64) + 0.5
    for ti in keep.tolist():
        x0 = int(x0_all[ti])
        x1 = int(x1_all[ti])
        y0 = int(y0_all[ti])
        y1 = int(y1_all[ti])
        inv_d = 1.0 / float(denom[ti])
        cx = float(c[ti, 0])
        cy = float(c[ti, 1])
        dx = centers[x0 : x1 + 1] - cx
        dy = centers[y0 : y1 + 1] - cy
        w0 = (float(b1c1[ti]) * dx[None, :] + float(c0b0[ti]) * dy[:, None]) * inv_d
        w1 = (float(c1a1[ti]) * dx[None, :] + float(a0c0[ti]) * dy[:, None]) * inv_d
        inside = (w0 > 1e-5) & (w1 > 1e-5) & (1.0 - w0 - w1 > 1e-5)
        if inside.any():
            occ[y0 : y1 + 1, x0 : x1 + 1][inside] += 1
    return occ


def _measure_internal(
    part: Part,
    *,
    res: int = 512,
    occ: np.ndarray | None = None,
    n_islands: int | None = None,
) -> dict:
    V, T = part.V, part.T
    uv = np.asarray(part.uv, dtype=np.float64)
    c_uv = uv[T]

    # アイランド数（UV頂点番号基準の連結成分）
    if n_islands is None:
        r = np.concatenate([T[:, 0], T[:, 1], T[:, 2], T[:, 1], T[:, 2], T[:, 0]])
        c = np.concatenate([T[:, 1], T[:, 2], T[:, 0], T[:, 0], T[:, 1], T[:, 2]])
        used = np.unique(T)
        remap = np.full(len(V), -1, dtype=np.int64)
        remap[used] = np.arange(len(used), dtype=np.int64)
        g = coo_matrix((np.ones(len(r)), (remap[r], remap[c])), shape=(len(used), len(used)))
        n_islands = int(connected_components(g, directed=False)[0])

    # [0, 1] 逸脱件数（1e-6 の丸め誤差を許容）
    eps = 1e-6
    oob = int(((uv[:, 0] < -eps) | (uv[:, 0] > 1.0 + eps) | (uv[:, 1] < -eps) | (uv[:, 1] > 1.0 + eps)).sum())

    # 面積歪み・角度歪み
    area_dist, ang_dist = _angle_area_metrics(V, T, c_uv)
    sa = _signed_area_2d(c_uv)
    n_pos = int((sa > 1e-15).sum())
    n_neg = int((sa < -1e-15).sum())
    flipped = min(n_pos, n_neg)

    # ラスタ重なり率・使用率
    if occ is None:
        occ = _raster_overlap_count(c_uv * float(res), res, inset=0.02)
    covered = int((occ > 0).sum())
    overlapped = int((occ > 1).sum())
    overlap_pct = float(overlapped * 100.0 / max(covered, 1))
    coverage_pct = float(covered * 100.0 / (res * res))

    # 面積比分布
    _, a3, _ = _tri_geom(V, T)
    a2 = np.abs(sa)
    valid = a3 > 1e-15
    if valid.any() and a2[valid].sum() > 1e-18:
        ratios = (a2[valid] / float(a2[valid].sum())) / (a3[valid] / float(a3[valid].sum()))
        r_min = float(ratios.min())
        r_max = float(ratios.max())
        r_mean = float(np.average(ratios, weights=a3[valid]))
    else:
        r_min = r_max = r_mean = 0.0

    return {
        "islands": int(n_islands),
        "out_of_bounds": oob,
        "overlap_pct": round(overlap_pct, 4),
        "coverage_pct": round(coverage_pct, 3),
        "area_distortion": round(area_dist, 4),
        "area_ratio_min": round(r_min, 4),
        "area_ratio_max": round(r_max, 4),
        "area_ratio_mean": round(r_mean, 4),
        "angle_distortion_deg": round(ang_dist, 3),
        "flipped_tris": int(flipped),
        "vertices": int(len(V)),
        "triangles": int(len(T)),
        "min_uv": [round(float(uv[:, 0].min()), 5), round(float(uv[:, 1].min()), 5)],
        "max_uv": [round(float(uv[:, 0].max()), 5), round(float(uv[:, 1].max()), 5)],
        "tex_res": int(res),
    }


def measure(part: Part, *, res: int = 512) -> dict:
    """UV 展開品質を定量計測する。

    Returns
    -------
    dict
        overlap_pct, out_of_bounds, area_distortion, angle_distortion_deg,
        islands, coverage_pct, flipped_tris, min_uv, max_uv 等。
    """
    _validate_part(part)
    if part.uv is None or np.asarray(part.uv).shape != (len(part.V), 2):
        raise ValueError(f"{part.name}: uv が未設定または形状が不正です")
    if res < 32:
        raise ValueError("res は 32 以上で指定してください")

    uv = np.asarray(part.uv, dtype=np.float64)
    if not np.isfinite(uv).all():
        raise ValueError(f"{part.name}: uv に NaN / Inf が含まれています")

    return _measure_internal(part, res=res)


# ---------------------------------------------------------------------------
# 可視化 API: checker / layout_image
# ---------------------------------------------------------------------------

def checker(size: int = 512, tiles: int = 16) -> np.ndarray:
    """番号・色帯入りの UV 確認用チェッカー画像（uint8 RGB）。"""
    from PIL import Image, ImageDraw, ImageFont

    if size < 16 or tiles < 2:
        raise ValueError("checker は size >= 16, tiles >= 2 で指定してください")

    img = np.empty((size, size, 3), dtype=np.uint8)
    ys = np.arange(size)
    xs = np.arange(size)
    ty = (ys * tiles) // size
    tx = (xs * tiles) // size
    gx, gy = np.meshgrid(tx, ty)

    # 行・列の色帯＋明暗市松
    parity = ((gx + gy) % 2) == 0
    hue_x = gx / max(tiles - 1, 1)
    hue_y = gy / max(tiles - 1, 1)

    # 象限・方向が一目で分かる落ち着いた色帯
    r = np.clip(0.25 + 0.65 * hue_x, 0.0, 1.0)
    g = np.clip(0.30 + 0.55 * (1.0 - hue_y), 0.0, 1.0)
    b = np.clip(0.35 + 0.55 * hue_y, 0.0, 1.0)
    base = np.stack([r, g, b], axis=-1)
    light = np.where(parity[..., None], 1.0, 0.42)
    img[:] = np.clip(np.round((base * light) * 255.0), 0, 255).astype(np.uint8)

    pil = Image.fromarray(img)
    draw = ImageDraw.Draw(pil)
    cell = size / tiles
    try:
        font = ImageFont.load_default(size=max(8, int(cell * 0.34)))
    except TypeError:
        font = ImageFont.load_default()

    for j in range(tiles):
        for i in range(tiles):
            x0, y0 = int(i * cell), int(j * cell)
            x1, y1 = int((i + 1) * cell), int((j + 1) * cell)
            draw.rectangle([x0, y0, x1, y1], outline=(255, 255, 255) if (i + j) % 2 == 0 else (30, 30, 35), width=1)
            # 十字マーカー
            if cell >= 20:
                cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
                col = (240, 240, 240) if (i + j) % 2 == 1 else (35, 35, 45)
                row_ch = chr(ord("A") + (j % 26))
                label = f"{row_ch}{i}"
                draw.text((cx - int(cell * 0.28), cy - int(cell * 0.18)), label, fill=col, font=font)

    return np.asarray(pil, dtype=np.uint8)


def layout_image(part: Part, size: int = 1024) -> np.ndarray:
    """UV 展開図（アイランド色分け・境界シーム強調・重なり赤表示）を描画して返す。"""
    from PIL import Image, ImageDraw, ImageFont

    _validate_part(part)
    if part.uv is None or np.asarray(part.uv).shape != (len(part.V), 2):
        raise ValueError(f"{part.name}: uv が未設定または形状が不正です")
    if size < 64:
        raise ValueError("size は 64 以上で指定してください")

    uv = np.asarray(part.uv, dtype=np.float64)
    T = part.T

    # アイランド識別
    r = np.concatenate([T[:, 0], T[:, 1], T[:, 2], T[:, 1], T[:, 2], T[:, 0]])
    c = np.concatenate([T[:, 1], T[:, 2], T[:, 0], T[:, 0], T[:, 1], T[:, 2]])
    used = np.unique(T)
    remap = np.full(len(part.V), -1, dtype=np.int64)
    remap[used] = np.arange(len(used), dtype=np.int64)
    g = coo_matrix((np.ones(len(r)), (remap[r], remap[c])), shape=(len(used), len(used)))
    n_isl, lbl = connected_components(g, directed=False)
    tri_isl = lbl[remap[T[:, 0]]]

    # 境界エッジ抽出（1三角のみが持つ辺＝シーム・外周）
    edge_cnt: dict[tuple[int, int], int] = {}
    for ti in range(len(T)):
        a, b, d = int(T[ti, 0]), int(T[ti, 1]), int(T[ti, 2])
        for u, v in ((a, b), (b, d), (d, a)):
            k = (u, v) if u < v else (v, u)
            edge_cnt[k] = edge_cnt.get(k, 0) + 1

    # 背景＋[0,1] 補助グリッド
    bg = np.full((size, size, 3), (26, 30, 38), dtype=np.uint8)
    pil = Image.fromarray(bg)
    draw = ImageDraw.Draw(pil, "RGBA")
    for k in range(1, 8):
        p = int(k * size / 8)
        draw.line([(p, 0), (p, size - 1)], fill=(48, 56, 70, 255), width=1)
        draw.line([(0, p), (size - 1, p)], fill=(48, 56, 70, 255), width=1)
    draw.rectangle([0, 0, size - 1, size - 1], outline=(110, 140, 175, 255), width=2)

    # アイランドごとの色（決定論的パレット）
    rng = np.random.default_rng(42)
    palette = rng.integers(85, 225, size=(max(n_isl, 1), 3))

    pts = uv * (size - 1)
    # 塗り＋内部ワイヤ
    for ti in range(len(T)):
        p = [(float(pts[T[ti, k], 0]), float(pts[T[ti, k], 1])) for k in range(3)]
        rgb = palette[tri_isl[ti]]
        draw.polygon(p, fill=(int(rgb[0]), int(rgb[1]), int(rgb[2]), 155), outline=(220, 235, 245, 95))

    # 重なり検出（赤ハイライト）
    occ_res = min(size, 512)
    occ = _raster_overlap_count(uv[T] * occ_res, occ_res, inset=0.02)
    if (occ > 1).any():
        ov = (occ > 1).astype(np.uint8) * 255
        ov_img = Image.fromarray(ov).resize((size, size), resample=Image.NEAREST)
        ov_mask = np.asarray(ov_img) > 0
        arr = np.asarray(pil.convert("RGB"), dtype=np.uint8).copy()
        arr[ov_mask] = (255, 45, 55)
        pil = Image.fromarray(arr)
        draw = ImageDraw.Draw(pil, "RGBA")

    # 境界（シーム）を強調描画
    for (u, v), cnt in edge_cnt.items():
        if cnt == 1:
            draw.line(
                [(float(pts[u, 0]), float(pts[u, 1])), (float(pts[v, 0]), float(pts[v, 1]))],
                fill=(255, 220, 90, 255),
                width=max(2, size // 512),
            )

    # 下部情報バー（既存 occ / n_isl を再利用し2重計測を回避）
    m = _measure_internal(part, res=occ_res, occ=occ, n_islands=int(n_isl))
    text = f"{part.name} | islands={m['islands']} | overlap={m['overlap_pct']:.2f}% | cov={m['coverage_pct']:.1f}% | areaD={m['area_distortion']:.2f} | angD={m['angle_distortion_deg']:.1f}deg | oob={m['out_of_bounds']}"
    try:
        font = ImageFont.load_default(size=max(12, size // 64))
    except TypeError:
        font = ImageFont.load_default()
    draw.rectangle([0, size - 26, size, size], fill=(12, 14, 18, 210))
    draw.text((10, size - 21), text, fill=(235, 240, 248, 255), font=font)

    return np.asarray(pil.convert("RGB"), dtype=np.uint8)
