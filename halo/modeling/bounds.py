# Copyright (c) 2026 Lida
"""2D最小包含円と、編集後の自作背景の歩行用外接円インプレース更新。

Python標準ライブラリと NumPy のみで実装する（MC18依存監査対象）。
座標と長さの単位はすべて m。
"""
import math
from collections.abc import Iterable
import numpy as np

# 決定論的シャッフル用の固定シード（入力順列に依存しない再現性の確保）
_SHUFFLE_SEED = 0x4D433236


def _validate_points_2d(xy):
    """2D点群 (N, 2) を検証し float64 配列で返す。"""
    arr = np.asarray(xy, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"2D点群は (N, 2) の形状が必要です（入力: {arr.shape}）")
    if arr.shape[0] == 0:
        raise ValueError("空の点群からは包含円を計算できません")
    if not np.all(np.isfinite(arr)):
        raise ValueError("2D点群に非有限値（NaN/Inf）が含まれています")
    return arr


def _cross_2d(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _convex_hull_2d(pts):
    """Andrew の単調鎖法で重複除去済みの2D凸包頂点を返す。

    入力 pts は (N, 2) の重複なし・辞書順ソート済み配列を想定する。
    """
    n = len(pts)
    if n <= 2:
        return pts
    # 数値誤差の基準（全体の広がりに比例）
    span = max(float(pts[-1, 0] - pts[0, 0]), float(pts[:, 1].max() - pts[:, 1].min()), 1.0)
    tol = 1e-12 * span * span

    lower = []
    for p in pts:
        while len(lower) >= 2 and _cross_2d(lower[-2], lower[-1], p) <= tol:
            lower.pop()
        lower.append(p)
    upper = []
    for p in pts[::-1]:
        while len(upper) >= 2 and _cross_2d(upper[-2], upper[-1], p) <= tol:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]
    if len(hull) < 2:
        return np.array([pts[0], pts[-1]], dtype=np.float64)
    return np.asarray(hull, dtype=np.float64)


def _circle_from_2(a, b):
    cx = 0.5 * (float(a[0]) + float(b[0]))
    cy = 0.5 * (float(a[1]) + float(b[1]))
    r = math.hypot(float(a[0]) - cx, float(a[1]) - cy)
    return (cx, cy, r)


def _contains(circle, p, tol):
    cx, cy, r = circle
    return math.hypot(float(p[0]) - cx, float(p[1]) - cy) <= r + tol


def _circle_from_3(a, b, c, tol_scale):
    """3点の厳密最小包含円を返す（鈍角・直角・共線を2点円で処理）。"""
    ax, ay = float(a[0]), float(a[1])
    bx, by = float(b[0]), float(b[1])
    cx, cy = float(c[0]), float(c[1])

    # まず2点円のいずれかが第3点を含んでいれば、最小のものを採用する
    # （鈍角・直角・共線の場合、最小包含円は必ず最長辺の2点円になる）
    best = None
    for p, q, other in ((a, b, c), (b, c, a), (c, a, b)):
        cand = _circle_from_2(p, q)
        tol = 1e-12 * max(tol_scale, cand[2], 1.0)
        if _contains(cand, other, tol):
            if best is None or cand[2] < best[2]:
                best = cand
    if best is not None:
        return best

    # 鋭角三角形のため外接円が一意の最小包含円
    d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) <= 1e-15 * max(tol_scale * tol_scale, 1.0):
        # 数値的にほぼ共線な場合の保険として最長辺の2点円を返す
        cands = (_circle_from_2(a, b), _circle_from_2(b, c), _circle_from_2(c, a))
        return max(cands, key=lambda item: item[2])

    a2 = ax * ax + ay * ay
    b2 = bx * bx + by * by
    c2 = cx * cx + cy * cy
    ux = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d
    uy = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d
    r = max(math.hypot(ax - ux, ay - uy), math.hypot(bx - ux, by - uy), math.hypot(cx - ux, cy - uy))
    return (ux, uy, r)


def enclosing_circle_2d(xy):
    """2D点群 (N, 2) の厳密最小包含円 (cx, cy, r) を決定論的に算出する。

    凸包で候補を絞ったうえで、再帰を使わないインクリメンタル法（Welzl法の反復版）
    により期待 O(N) で厳密解を求める。辞書順ソートと固定シード並び替えにより
    入力の順列にも依存せず完全に決定論的。
    """
    pts = _validate_points_2d(xy)
    unique = np.unique(pts, axis=0)
    if len(unique) == 1:
        return (float(unique[0, 0]), float(unique[0, 1]), 0.0)
    if len(unique) == 2:
        return _circle_from_2(unique[0], unique[1])

    # 大きな世界座標での桁落ちを防ぐため重心基準で計算する
    origin = unique.mean(axis=0)
    shifted = unique - origin
    hull = _convex_hull_2d(shifted)
    if len(hull) == 1:
        return (float(hull[0, 0] + origin[0]), float(hull[0, 1] + origin[1]), 0.0)
    if len(hull) == 2:
        cx, cy, r = _circle_from_2(hull[0], hull[1])
        return (cx + float(origin[0]), cy + float(origin[1]), r)

    tol_scale = float(np.max(np.abs(hull))) if len(hull) else 1.0
    order = np.random.default_rng(_SHUFFLE_SEED).permutation(len(hull))
    p = hull[order]

    circle = _circle_from_2(p[0], p[1])
    for i in range(2, len(p)):
        tol = 1e-12 * max(tol_scale, circle[2], 1.0)
        if not _contains(circle, p[i], tol):
            circle = (float(p[i, 0]), float(p[i, 1]), 0.0)
            for j in range(i):
                tol = 1e-12 * max(tol_scale, circle[2], 1.0)
                if not _contains(circle, p[j], tol):
                    circle = _circle_from_2(p[i], p[j])
                    for k in range(j):
                        tol = 1e-12 * max(tol_scale, circle[2], 1.0)
                        if not _contains(circle, p[k], tol):
                            circle = _circle_from_3(p[i], p[j], p[k], tol_scale)

    cx = circle[0] + float(origin[0])
    cy = circle[1] + float(origin[1])
    # 浮動小数点丸め誤差で入力点が円の外にはみ出さないよう最終補正
    dists = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
    r = max(float(circle[2]), float(dists.max()))
    return (cx, cy, r)


def _referenced_xy(vertices, triangles):
    """三角形で実際に参照される頂点のみの XY 座標を返す（孤立頂点を除外）。"""
    v = np.asarray(vertices, dtype=np.float64)
    if v.ndim != 2 or v.shape[1] < 2:
        raise ValueError(f"頂点配列は (V, 2) または (V, 3) の形状が必要です（入力: {v.shape}）")
    if v.shape[0] == 0:
        raise ValueError("頂点配列が空です")

    t_raw = np.asarray(triangles)
    if t_raw.ndim != 2 or t_raw.shape[1] != 3:
        raise ValueError(f"三角形配列は (F, 3) の形状が必要です（入力: {t_raw.shape}）")
    if t_raw.shape[0] == 0:
        raise ValueError("三角形配列が空のため参照頂点がありません")
    if not np.issubdtype(t_raw.dtype, np.integer):
        raise ValueError(f"三角形配列は整数型が必要です（入力: {t_raw.dtype}）")

    t = t_raw.astype(np.int64, copy=False)
    if t.min() < 0 or t.max() >= v.shape[0]:
        raise ValueError(f"三角形の頂点番号が範囲外です（頂点数: {v.shape[0]}）")

    used = np.unique(t.ravel())
    xy = v[used, :2]
    if not np.all(np.isfinite(xy)):
        raise ValueError("参照頂点の XY 座標に非有限値（NaN/Inf）が含まれています")
    return xy


def _collect_meshes_xy(meshes):
    """複数部品 (V, T) から参照頂点の XY 座標をまとめて返す。"""
    if not isinstance(meshes, Iterable) or isinstance(meshes, (str, bytes)):
        raise ValueError("meshes は (V, T) の反復可能列で指定してください")
    chunks = []
    for item in meshes:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise ValueError("meshes の各要素は (vertices, triangles) の2要素である必要があります")
        chunks.append(_referenced_xy(item[0], item[1]))
    if not chunks:
        raise ValueError("meshes が空のため包含円を計算できません")
    return np.concatenate(chunks, axis=0)


def mesh_footprint_2d(vertices, triangles):
    """三角形で実際に参照される頂点のみ（孤立頂点を除外）の最小包含円を返す。"""
    return enclosing_circle_2d(_referenced_xy(vertices, triangles))


def combined_footprint_2d(meshes):
    """複数部品 (V, T) を統合した実形状の最小包含円 (cx, cy, r) を返す。"""
    return enclosing_circle_2d(_collect_meshes_xy(meshes))


def _span_bound_circle(circles):
    """既存円群 (K, 3) の重心と外接半径（max(|c_i - mean| + r_i)）を返す。"""
    center = circles[:, :2].mean(axis=0)
    radius = float(np.max(np.hypot(circles[:, 0] - center[0], circles[:, 1] - center[1]) + circles[:, 2]))
    return (float(center[0]), float(center[1]), radius)


def update_object_circle(space_c, circle_span, meshes):
    """world.space.c の指定スパンを配列オブジェクト差し替えなしでインプレース更新する。

    - circle_span = (start, end) が長さ 1 の場合:
      space_c[start:end] を [cx, cy, r] へそのままインプレース更新する。
    - circle_span が長さ 2 以上の複数円スパンの場合:
      元の各円の重心からの相対オフセットと半径比を保ったまま、
      新実形状の最小包含円中心へ移動・相似伸縮（old_bound_r > 0 時）する。
      さらに新実形状のすべての参照頂点が複数円の和集合に完全に含まれるよう、
      はみ出した頂点は最寄り円の半径を広げて包含を保証する。
      元の複数円が同一点に縮退している場合は、全円を新全体包含円 (cx, cy, r) に揃える。

    halo/world/contacts.py が world.space.c を共有参照しているため、
    配列オブジェクトの id() を絶対に変えない。
    """
    if not isinstance(space_c, np.ndarray) or space_c.ndim != 2 or space_c.shape[1] != 3:
        raise ValueError("space_c は (M, 3) の NumPy 配列である必要があります")
    if not space_c.flags.writeable:
        raise ValueError("space_c が書き込み不可のためインプレース更新できません")
    if not isinstance(circle_span, (tuple, list)) or len(circle_span) != 2:
        raise ValueError(f"circle_span は (start, end) の2要素が必要です（入力: {circle_span!r}）")
    start, end = circle_span
    if type(start) is not int or type(end) is not int:
        raise ValueError(f"circle_span の要素は整数である必要があります（入力: {circle_span!r}）")
    if not (0 <= start < end <= len(space_c)):
        raise ValueError(f"circle_span {circle_span} が配列長 {len(space_c)} に対して不正または空です")

    xy = _collect_meshes_xy(meshes)
    cx, cy, r = enclosing_circle_2d(xy)

    before_arr = space_c[start:end].astype(np.float64, copy=True)
    if not np.all(np.isfinite(before_arr)):
        raise ValueError("更新前の歩行用外接円に非有限値（NaN/Inf）が含まれています")

    span_len = end - start
    if span_len == 1:
        old_circle = (float(before_arr[0, 0]), float(before_arr[0, 1]), float(before_arr[0, 2]))
        space_c[start, 0] = cx
        space_c[start, 1] = cy
        space_c[start, 2] = r
        after_circle = (cx, cy, r)
        mode = "single"
    else:
        old_cx, old_cy, old_bound_r = _span_bound_circle(before_arr)
        old_circle = (old_cx, old_cy, old_bound_r)
        if old_bound_r <= 1e-12:
            # 元の複数円が同一点・半径0に縮退している場合は全体包含円に揃える
            new_centers = np.tile([cx, cy], (span_len, 1))
            new_radii = np.full(span_len, r, dtype=np.float64)
        else:
            # 元の重心からの相対オフセットと半径比を保ちつつ新全体包含円へ移動・伸縮
            scale = r / old_bound_r
            offsets = before_arr[:, :2] - np.array([old_cx, old_cy], dtype=np.float64)
            new_centers = np.array([cx, cy], dtype=np.float64) + offsets * scale
            new_radii = np.maximum(before_arr[:, 2], 0.0) * scale
            # 新実形状の全参照頂点が複数円の和集合に包含されることを保証
            dists = np.hypot(
                xy[:, 0:1] - new_centers[None, :, 0],
                xy[:, 1:2] - new_centers[None, :, 1],
            )
            slack = dists - new_radii[None, :]
            nearest = np.argmin(slack, axis=1)
            need = dists[np.arange(len(xy)), nearest]
            uncovered = need > new_radii[nearest]
            if np.any(uncovered):
                for idx in np.unique(nearest[uncovered]):
                    mask = uncovered & (nearest == idx)
                    new_radii[idx] = max(new_radii[idx], float(need[mask].max()))
        space_c[start:end, 0] = new_centers[:, 0]
        space_c[start:end, 1] = new_centers[:, 1]
        space_c[start:end, 2] = new_radii
        after_circle = _span_bound_circle(space_c[start:end].astype(np.float64, copy=False))
        mode = "multi_offset"

    dx = after_circle[0] - old_circle[0]
    dy = after_circle[1] - old_circle[1]
    return dict(
        span=(start, end),
        count=span_len,
        mode=mode,
        before=old_circle,
        after=after_circle,
        footprint=(cx, cy, r),
        center_delta=(dx, dy),
        center_shift=float(math.hypot(dx, dy)),
        radius_delta=float(after_circle[2] - old_circle[2]),
        circles_before=before_arr,
        circles_after=space_c[start:end].copy(),
    )
