# Copyright (c) 2026 Lida
"""平面多角形（凸・凹）の一般三角化。Python標準ライブラリとNumPyのみに依存。"""
import math
import numpy as np


def _validate_eps(eps):
    eps = float(eps)
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"許容誤差 eps は正の有限値が必要です: {eps}")
    return eps


def _orient2d(a, b, c):
    return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))


def _signed_area2(pts2d):
    x = pts2d[:, 0]
    y = pts2d[:, 1]
    return float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _edge_fan(face):
    return [(face[0], face[i], face[i + 1]) for i in range(1, len(face) - 1)]


def polygon_normal(pts, *, eps=1e-12):
    """Newell法で多角形の単位法線を計算する。縮退・非有限は日本語ValueError。"""
    eps = _validate_eps(eps)
    arr = np.asarray(pts, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 3 or arr.shape[0] < 3:
        raise ValueError(f"法線計算には3点以上の3D座標配列が必要です: shape={arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("多角形の3D座標に非有限値（NaN/Inf）が含まれています")

    # 原点から離れた座標でも桁落ちしにくいよう重心を引く
    centered = arr - arr.mean(axis=0)
    scale = float(np.max(np.linalg.norm(centered, axis=1)))
    if scale == 0.0:
        raise ValueError("多角形が1点に縮退しているため法線を計算できません")

    nxt = np.roll(centered, -1, axis=0)
    nx = float(np.sum((centered[:, 1] - nxt[:, 1]) * (centered[:, 2] + nxt[:, 2])))
    ny = float(np.sum((centered[:, 2] - nxt[:, 2]) * (centered[:, 0] + nxt[:, 0])))
    nz = float(np.sum((centered[:, 0] - nxt[:, 0]) * (centered[:, 1] + nxt[:, 1])))
    normal = np.array([nx, ny, nz], dtype=float)

    if not np.all(np.isfinite(normal)):
        raise ValueError("計算された法線に非有限値（NaN/Inf）が含まれています")
    length = float(np.linalg.norm(normal))
    tol = max(eps * scale * scale, eps * eps)
    if length <= tol:
        raise ValueError(f"多角形が縮退しており面積がほぼゼロです（法線長={length:.3e}）")
    return normal / length


def project_2d(pts, normal):
    """法線に対する右手系直交基底（u×v = n）を作り、3D点群を2Dへ投影する。"""
    arr = np.asarray(pts, dtype=float)
    n = np.asarray(normal, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 3 or arr.shape[0] < 1:
        raise ValueError(f"2D投影には1点以上の3D座標配列が必要です: shape={arr.shape}")
    if n.shape != (3,):
        raise ValueError(f"法線は長さ3のベクトルが必要です: shape={n.shape}")
    if not np.all(np.isfinite(arr)) or not np.all(np.isfinite(n)):
        raise ValueError("2D投影の入力に非有限値（NaN/Inf）が含まれています")
    nlen = float(np.linalg.norm(n))
    if nlen <= 1e-15:
        raise ValueError("法線の長さがほぼゼロのため直交基底を作れません")
    n = n / nlen

    # 法線と最も直交に近い軸を選んで安定した基底を作る
    ax = int(np.argmin(np.abs(n)))
    ref = np.zeros(3, dtype=float)
    ref[ax] = 1.0
    u = np.cross(ref, n)
    u /= np.linalg.norm(u)
    v = np.cross(n, u)  # u × v = n の右手系

    centered = arr - arr.mean(axis=0)
    return np.column_stack((centered @ u, centered @ v))


def _point_on_segment(p, a, b, tol):
    abx = b[0] - a[0]
    aby = b[1] - a[1]
    ab_len = math.hypot(abx, aby)
    if ab_len <= tol:
        return math.hypot(p[0] - a[0], p[1] - a[1]) <= tol
    dist = abs(_orient2d(a, b, p)) / ab_len
    if dist > tol:
        return False
    apx = p[0] - a[0]
    apy = p[1] - a[1]
    proj = (apx * abx + apy * aby) / ab_len
    return -tol <= proj <= ab_len + tol


def _segments_intersect(a, b, c, d, tol):
    """閉線分 [a, b] と [c, d] が交差・接触・重なりを持つか判定する。"""
    if (max(a[0], b[0]) + tol < min(c[0], d[0]) or
            max(c[0], d[0]) + tol < min(a[0], b[0]) or
            max(a[1], b[1]) + tol < min(c[1], d[1]) or
            max(c[1], d[1]) + tol < min(a[1], b[1])):
        return False

    ab_len = math.hypot(b[0] - a[0], b[1] - a[1])
    cd_len = math.hypot(d[0] - c[0], d[1] - c[1])
    if ab_len <= tol:
        return _point_on_segment(a, c, d, tol)
    if cd_len <= tol:
        return _point_on_segment(c, a, b, tol)

    d1 = _orient2d(a, b, c) / ab_len
    d2 = _orient2d(a, b, d) / ab_len
    d3 = _orient2d(c, d, a) / cd_len
    d4 = _orient2d(c, d, b) / cd_len

    if ((d1 > tol and d2 < -tol) or (d1 < -tol and d2 > tol)) and \
       ((d3 > tol and d4 < -tol) or (d3 < -tol and d4 > tol)):
        return True

    if abs(d1) <= tol and _point_on_segment(c, a, b, tol):
        return True
    if abs(d2) <= tol and _point_on_segment(d, a, b, tol):
        return True
    if abs(d3) <= tol and _point_on_segment(a, c, d, tol):
        return True
    if abs(d4) <= tol and _point_on_segment(b, c, d, tol):
        return True
    return False


def _segments_strictly_cross(a, b, c, d, tol):
    """線分 ab と cd が端点接触を除き厳密に交差するか判定する。"""
    if (max(a[0], b[0]) + tol < min(c[0], d[0]) or
            max(c[0], d[0]) + tol < min(a[0], b[0]) or
            max(a[1], b[1]) + tol < min(c[1], d[1]) or
            max(c[1], d[1]) + tol < min(a[1], b[1])):
        return False
    ab_len = math.hypot(b[0] - a[0], b[1] - a[1])
    cd_len = math.hypot(d[0] - c[0], d[1] - c[1])
    if ab_len <= tol or cd_len <= tol:
        return False
    d1 = _orient2d(a, b, c) / ab_len
    d2 = _orient2d(a, b, d) / ab_len
    d3 = _orient2d(c, d, a) / cd_len
    d4 = _orient2d(c, d, b) / cd_len
    return (((d1 > tol and d2 < -tol) or (d1 < -tol and d2 > tol)) and
            ((d3 > tol and d4 < -tol) or (d3 < -tol and d4 > tol)))


def validate_polygon(pts2d, *, eps=1e-12):
    """2D単純多角形としての妥当性を検査する。異常は日本語ValueErrorを送出。"""
    eps = _validate_eps(eps)
    pts = np.asarray(pts2d, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"2D多角形は (N, 2) 配列が必要です: shape={pts.shape}")
    n = pts.shape[0]
    if n < 3:
        raise ValueError(f"多角形は3頂点以上必要です（入力={n}頂点）")
    if not np.all(np.isfinite(pts)):
        raise ValueError("多角形の2D座標に非有限値（NaN/Inf）が含まれています")

    centered = pts - pts.mean(axis=0)
    scale = float(np.max(np.linalg.norm(centered, axis=1)))
    if scale == 0.0:
        raise ValueError("多角形が1点に縮退しています")
    tol = max(eps * scale, eps * eps)
    area_tol = max(eps * scale * scale, eps * eps)

    # 連続重複（先頭・末尾を含む）
    for i in range(n):
        j = (i + 1) % n
        if math.hypot(centered[j, 0] - centered[i, 0], centered[j, 1] - centered[i, 1]) <= tol:
            raise ValueError(f"多角形に連続する重複頂点があります（頂点 {i} と {j}）")

    # 非連続重複（自己接触）
    for i in range(n):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            if math.hypot(centered[j, 0] - centered[i, 0], centered[j, 1] - centered[i, 1]) <= tol:
                raise ValueError(f"多角形に重複頂点があり自己接触しています（頂点 {i} と {j}）")

    # 隣接辺の折り返し（180度重なり）
    for i in range(n):
        prev = centered[(i - 1) % n]
        curr = centered[i]
        nxt = centered[(i + 1) % n]
        ux, uy = curr[0] - prev[0], curr[1] - prev[1]
        vx, vy = nxt[0] - curr[0], nxt[1] - curr[1]
        ulen = math.hypot(ux, uy)
        vlen = math.hypot(vx, vy)
        cross = ux * vy - uy * vx
        dot = ux * vx + uy * vy
        if abs(cross) <= tol * max(ulen, vlen) and dot < 0.0:
            raise ValueError(f"多角形の隣接辺が重なって折り返しています（頂点 {i}）")

    # 非隣接辺の交差・接触・重なり
    for i in range(n):
        i2 = (i + 1) % n
        a, b = centered[i], centered[i2]
        for j in range(i + 2, n):
            j2 = (j + 1) % n
            if j2 == i:
                continue
            c, d = centered[j], centered[j2]
            if _segments_intersect(a, b, c, d, tol):
                raise ValueError(f"多角形が自己交差または非隣接辺で接触しています（辺 {i} と辺 {j}）")

    area2 = abs(_signed_area2(centered))
    if area2 <= area_tol:
        raise ValueError(f"多角形の面積がほぼゼロで縮退しています（倍面積={area2:.3e}）")


def _signed_dist(a, b, p):
    length = math.hypot(b[0] - a[0], b[1] - a[1])
    if length == 0.0:
        return 0.0
    return _orient2d(a, b, p) / length


def _point_in_triangle_inclusive(p, a, b, c, tol):
    """CCW三角形 (a, b, c) の内部または境界辺上に点 p が含まれるか判定する。"""
    return (_signed_dist(a, b, p) >= -tol and
            _signed_dist(b, c, p) >= -tol and
            _signed_dist(c, a, p) >= -tol)


def _point_strictly_inside_or_on_legs(p, a, b, c, tol):
    """CCW三角形 (a, b, c) の内部、または辺 (a,b)/(b,c) 上に点 p があるか判定する。"""
    d_ab = _signed_dist(a, b, p)
    d_bc = _signed_dist(b, c, p)
    d_ca = _signed_dist(c, a, p)
    if d_ab < -tol or d_bc < -tol or d_ca < -tol:
        return False
    # 対角線 c->a 上のみにある場合を除外する
    return d_ca > tol or d_ab <= tol or d_bc <= tol


def _ear_quality(a, b, c):
    """最小角と面積比（正三角形で1.0）から耳の品質指標を計算する。"""
    abx, aby = b[0] - a[0], b[1] - a[1]
    bcx, bcy = c[0] - b[0], c[1] - b[1]
    cax, cay = a[0] - c[0], a[1] - c[1]
    l_ab2 = abx * abx + aby * aby
    l_bc2 = bcx * bcx + bcy * bcy
    l_ca2 = cax * cax + cay * cay
    denom = l_ab2 + l_bc2 + l_ca2
    if denom <= 0.0:
        return 0.0
    area2 = _orient2d(a, b, c)
    mean_ratio = 2.0 * math.sqrt(3.0) * area2 / denom

    def angle(ux, uy, vx, vy):
        ul = math.hypot(ux, uy)
        vl = math.hypot(vx, vy)
        if ul == 0.0 or vl == 0.0:
            return 0.0
        cos_t = max(-1.0, min(1.0, (ux * vx + uy * vy) / (ul * vl)))
        return math.acos(cos_t)

    ang_a = angle(abx, aby, -cax, -cay)
    ang_b = angle(-abx, -aby, bcx, bcy)
    ang_c = angle(-bcx, -bcy, cax, cay)
    min_angle = min(ang_a, ang_b, ang_c)
    return min_angle * mean_ratio


def _is_fan_valid(pts3d, pts2d, normal, face, area2, tol, area_tol):
    """凸判定および既存 _fan(face) の法線向き・面積整合チェック。"""
    n = len(pts2d)
    for i in range(n):
        prev = pts2d[(i - 1) % n]
        curr = pts2d[i]
        nxt = pts2d[(i + 1) % n]
        ulen = math.hypot(curr[0] - prev[0], curr[1] - prev[1])
        vlen = math.hypot(nxt[0] - curr[0], nxt[1] - curr[1])
        cross = _orient2d(prev, curr, nxt)
        if cross < -tol * max(ulen, vlen):
            return False

    fan_area2 = 0.0
    for i in range(1, n - 1):
        a2, b2, c2 = pts2d[0], pts2d[i], pts2d[i + 1]
        tri_a2 = _orient2d(a2, b2, c2)
        if tri_a2 <= area_tol:
            return False
        a3, b3, c3 = pts3d[0], pts3d[i], pts3d[i + 1]
        tri_n = np.cross(b3 - a3, c3 - a3)
        if float(np.dot(tri_n, normal)) <= 0.0:
            return False
        fan_area2 += tri_a2

    return abs(fan_area2 - area2) <= max(area_tol * n, 1e-7 * abs(area2))


def _ear_clip(pts2d, tol, area_tol):
    """CCW単純2D多角形を品質優先の耳切り法で (n-2) 個のローカル三角形へ分割する。"""
    n = len(pts2d)
    rem = list(range(n))
    tris = []

    while len(rem) > 3:
        m = len(rem)
        best_pos = -1
        best_score = -1.0

        # 第1パス: 閉三角形（境界辺含む）内に他頂点が一切入らない厳密耳
        for pos in range(m):
            ia = rem[(pos - 1) % m]
            ib = rem[pos]
            ic = rem[(pos + 1) % m]
            a, b, c = pts2d[ia], pts2d[ib], pts2d[ic]
            if _orient2d(a, b, c) <= area_tol:
                continue
            blocked = False
            for k in range(m):
                ip = rem[k]
                if ip == ia or ip == ib or ip == ic:
                    continue
                if _point_in_triangle_inclusive(pts2d[ip], a, b, c, tol):
                    blocked = True
                    break
            if blocked:
                continue
            score = _ear_quality(a, b, c)
            if score > best_score:
                best_score = score
                best_pos = pos

        # 第2パス: 共線点が対角線上にのみ乗る特殊な単純多角形向けフォールバック
        if best_pos < 0:
            for pos in range(m):
                ia = rem[(pos - 1) % m]
                ib = rem[pos]
                ic = rem[(pos + 1) % m]
                a, b, c = pts2d[ia], pts2d[ib], pts2d[ic]
                if _orient2d(a, b, c) <= area_tol:
                    continue
                blocked = False
                for k in range(m):
                    ip = rem[k]
                    if ip == ia or ip == ib or ip == ic:
                        continue
                    if _point_strictly_inside_or_on_legs(pts2d[ip], a, b, c, tol):
                        blocked = True
                        break
                if blocked:
                    continue
                # 新対角線 c->a が残りの非隣接辺と厳密に交差しないことも確認
                for k in range(m):
                    j1 = rem[k]
                    j2 = rem[(k + 1) % m]
                    if j1 in (ia, ib, ic) or j2 in (ia, ib, ic):
                        continue
                    if _segments_strictly_cross(c, a, pts2d[j1], pts2d[j2], tol):
                        blocked = True
                        break
                if blocked:
                    continue
                score = _ear_quality(a, b, c)
                if score > best_score:
                    best_score = score
                    best_pos = pos

        if best_pos < 0:
            raise ValueError("耳を切り出せません: 自己交差または縮退面の可能性があります")

        ia = rem[(best_pos - 1) % m]
        ib = rem[best_pos]
        ic = rem[(best_pos + 1) % m]
        tris.append((ia, ib, ic))
        rem.pop(best_pos)

    ia, ib, ic = rem
    if _orient2d(pts2d[ia], pts2d[ib], pts2d[ic]) <= area_tol:
        raise ValueError("最後の三角形が縮退しており分割できません")
    tris.append((ia, ib, ic))
    return tris


def triangulate_polygon(vertices, face, *, eps=1e-12):
    """頂点配列 vertices と周回頂点番号 face から (len(face)-2) 個の三角形リストを返す。"""
    eps = _validate_eps(eps)
    verts = np.asarray(vertices, dtype=float)
    if verts.ndim != 2 or verts.shape[1] != 3:
        raise ValueError(f"頂点配列は (N, 3) が必要です: shape={verts.shape}")

    face_idx = tuple(int(i) for i in face)
    n = len(face_idx)
    if n < 3:
        raise ValueError(f"面は3頂点以上必要です（入力={n}頂点）")
    if min(face_idx) < 0 or max(face_idx) >= len(verts):
        raise ValueError(f"面の頂点番号が範囲外です: {face_idx}")

    pts3d = verts[list(face_idx)]
    if not np.all(np.isfinite(pts3d)):
        raise ValueError("面の頂点座標に非有限値（NaN/Inf）が含まれています")

    # 3角形はそのまま返す（audit() によるつぶれ面検出とも互換を保つ）
    if n == 3:
        return [face_idx]

    normal = polygon_normal(pts3d, eps=eps)
    pts2d = project_2d(pts3d, normal)
    validate_polygon(pts2d, eps=eps)

    centered = pts2d - pts2d.mean(axis=0)
    scale = float(np.max(np.linalg.norm(centered, axis=1)))
    tol = max(eps * scale, eps * eps)
    area_tol = max(eps * scale * scale, eps * eps)

    area2 = _signed_area2(centered)
    # project_2d は右手系なので原則 area2 > 0 だが、念のため反転対応
    flipped = area2 < 0.0
    if flipped:
        work2d = centered.copy()
        work2d[:, 1] = -work2d[:, 1]
        work_area2 = -area2
        work_normal = -normal
    else:
        work2d = centered
        work_area2 = area2
        work_normal = normal

    # 凸多角形かつ既存 _fan で法線反転・面積異常がない場合は従来と100%同じ順を返す
    if not flipped and _is_fan_valid(pts3d, work2d, work_normal, face_idx, work_area2, tol, area_tol):
        return _edge_fan(face_idx)

    local_tris = _ear_clip(work2d, tol, area_tol)
    if flipped:
        return [(face_idx[a], face_idx[c], face_idx[b]) for a, b, c in local_tris]
    return [(face_idx[a], face_idx[b], face_idx[c]) for a, b, c in local_tris]
