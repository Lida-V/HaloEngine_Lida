"""NS09　三角と曲面の距離、折れ目のある面の扱い。OCCT内はmm。"""
import numpy as np
from .kernel import explore, BRepAdaptor_Surface, gp_Pnt, gp_Vec, TopoDS
from OCP.GeomAbs import GeomAbs_G1

CREASE = np.radians(1.)


def distances(surface, uv, points, limit):
    """各点から曲面までの距離の上から押さえた値。まず同じUVの点との差を測り、limit を超えた点だけ
    曲面へ下ろした足との距離に置き換える。球の極や重みの違う所では、同じUVの点は面に沿ってずれる。"""
    exact = np.array([surface.Value(u, v).Coord() for u, v in uv])
    out = np.linalg.norm(exact-points, axis=1)
    lo = np.array([surface.FirstUParameter(), surface.FirstVParameter()])
    hi = np.array([surface.LastUParameter(), surface.LastVParameter()])
    loose = np.array([surface.IsUPeriodic(), surface.IsVPeriodic()])
    p, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
    for i in np.flatnonzero(out > limit):
        w = uv[i].astype(float)
        for _ in range(8):
            surface.D1(*w.tolist(), p, du, dv)
            miss = points[i]-p.Coord()
            out[i] = min(out[i], np.linalg.norm(miss))
            move = np.linalg.lstsq(np.stack([du.Coord(), dv.Coord()], 1), miss, rcond=1e-9)[0]
            new = np.where(loose, w+move, np.clip(w+move, lo, hi))
            if out[i] <= limit or np.abs(new-w).max() < 1e-12:
                break
            w = new
    return out


def creased(face):
    """1枚の自由曲面の中に、法線が1度を超えて折れる線があるか。"""
    a = BRepAdaptor_Surface(face)
    if a.GetType().name != "GeomAbs_BSplineSurface":
        return False
    s = a.BSpline()
    box = [(a.FirstUParameter(), a.LastUParameter()), (a.FirstVParameter(), a.LastVParameter())]
    p, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
    for axis, (count, knot, times, degree) in enumerate((
            (s.NbUKnots(), s.UKnot, s.UMultiplicity, s.UDegree()), (s.NbVKnots(), s.VKnot, s.VMultiplicity, s.VDegree()))):
        lo, hi = box[axis]
        for i in range(2, count):
            k = knot(i)
            if times(i) < degree or not lo < k < hi:
                continue
            step = min(k-knot(i-1), knot(i+1)-k)*1e-6
            for t in np.linspace(*box[1-axis], 9)[1:-1]:
                n = []
                for side in (k-step, k+step):
                    a.D1(*((side, t) if axis == 0 else (t, side)), p, du, dv)
                    n.append(du.Crossed(dv))
                if min(x.Magnitude() for x in n) > 1e-12 and n[0].Angle(n[1]) > CREASE:
                    return True
    return False


def split(shape):
    """三角分割に渡す形と、（元の面の番号, 分割に使う面）の列。折れ目が無ければ元の形のまま。
    1枚の面に折れ目があると、角度の条件を満たせずに三角が増え続け、陰影も折れ目をまたいでなめらかになる。"""
    faces = list(explore(shape))
    if not any(creased(f) for f in faces):
        return shape, list(enumerate(faces))
    from OCP.ShapeUpgrade import ShapeUpgrade_ShapeDivideContinuity
    from OCP.TopAbs import TopAbs_FACE
    tool = ShapeUpgrade_ShapeDivideContinuity(shape)
    tool.SetSurfaceCriterion(GeomAbs_G1)
    tool.SetBoundaryCriterion(GeomAbs_G1)
    if not tool.Perform():
        return shape, list(enumerate(faces))
    pairs = []
    for i, f in enumerate(faces):
        new = tool.GetContext().Apply(f, TopAbs_FACE)
        pairs += [(i, TopoDS.Face(x)) for x in explore(new)]
    result = tool.Result()
    if len(pairs) != len(list(explore(result))):
        raise ValueError("折れ目で分けた面を、元の面へ対応させられません")
    return result, pairs


def poles(surface, flip, p, n, uv, t):
    """回転の軸の上など、1辺が1点につぶれた所。1つの点を扇形の三角全部で共有すると、法線とUVが
    1方向だけのものになる。5度を超えてずれる角だけ、三角ごとの点に分ける。位置は変えない。"""
    q, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
    # つぶれた点は、同じ位置に別のUVの点があるか、偏微分の片方が消える点。まず三角の側から候補を絞る
    a, b, c = p[t].transpose(1, 0, 2)
    flat = np.cross(b-a, c-a)
    size = np.linalg.norm(flat, axis=1)
    dot = np.einsum("tij,tj->ti", n[t], flat)
    suspect = np.unique(t[(size > 1e-12)[:, None] & (dot < np.cos(np.radians(5.))*size[:, None])])
    free = {}
    for k in suspect:
        surface.D1(*uv[k].tolist(), q, du, dv)
        x = np.array([du.Magnitude(), dv.Magnitude()])
        if x.min() < 1e-9*max(x.max(), 1e-30):
            free[int(k)] = int(x.argmin())
    if not free:
        return p, n, uv, t
    t = t.copy()
    points, normals, coords = [], [], []
    rows, corners = np.nonzero(np.isin(t, list(free)))
    for i, j in zip(rows, corners):
        k, axis = int(t[i, j]), free[int(t[i, j])]
        near = uv[t[i, [m for m in range(3) if m != j and int(t[i, m]) not in free]]]
        if not len(near) or size[i] <= 1e-12:
            continue
        w = uv[k].copy()
        w[axis] = near[:, axis].mean()
        for step in (1e-4, 1e-3, 1e-2):
            x = w+step*(near.mean(0)-w)
            surface.D1(*x.tolist(), q, du, dv)
            m = du.Crossed(dv)
            if m.Magnitude() > 1e-9*du.Magnitude()*max(dv.Magnitude(), 1e-30) and m.Magnitude() > 1e-14:
                break
        else:
            continue
        m = np.array(m.Coord())/m.Magnitude()*(-1 if flip else 1)
        if m @ n[k] >= np.cos(np.radians(5.)):
            continue
        t[i, j] = len(p)+len(points)
        points.append(p[k])
        normals.append(m)
        coords.append(w)
    if points:
        p, n, uv = np.vstack([p, points]), np.vstack([n, normals]), np.vstack([uv, coords])
    return p, n, uv, t
