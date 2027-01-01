"""リダの歩行試写専用の衣装補正。原本や骨の動きは変更しない。"""

from copy import copy

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from .fit_weights import smooth


def balance(rest, tri, skin, xyz, seed, limit=1.45):
    """同じ4本の骨の配分だけを動かし、サンプル姿勢の面の伸びを抑える。"""
    from scipy.optimize import minimize

    # xyz[姿勢,頂点,影響骨,座標] は骨単独で動かした頂点。
    raw = xyz - xyz[:, :, :1]
    before = (xyz * skin[None, :, :, None]).sum(2)
    edges = rest[tri[:, 1:]] - rest[tri[:, :1]]
    a, b = edges.transpose(1, 0, 2)
    length = np.linalg.norm(a, axis=1)
    if np.any(length < 1e-9):
        raise ValueError("衣装に長さ0の辺があります")
    h = np.linalg.norm(np.cross(a, b), axis=1) / length
    if np.any(h < 1e-9):
        raise ValueError("衣装に潰れた面があります")
    x = (a * b).sum(1) / length
    # 三角形上の局所直交座標の微分係数。
    g = np.zeros((len(tri), 3, 2))
    g[:, 1, 0] = 1 / length
    g[:, 2, 1] = 1 / h
    g[:, 1, 1] = -x / (length * h)
    g[:, 0] = -g[:, 1:].sum(1)

    def loss(z):
        z = z.reshape(skin.shape)
        sums = z.sum(1, keepdims=True)
        w = z / sums
        d = w - skin
        moved = np.einsum("fijk,ij->fik", raw, d)
        u = before + moved
        # 単位円を写した楕円の長軸を微分する。
        f = np.einsum("fnij,nik->fnkj", u[:, tri], g)
        p = f[:, :, 0]
        q = f[:, :, 1]
        angle = 0.5 * np.arctan2(2 * (p * q).sum(2), ((p - q) * (p + q)).sum(2))
        axis = np.stack((np.cos(angle), np.sin(angle)), axis=2)
        long = np.einsum("fnij,fni->fnj", f, axis)
        lengths = np.linalg.norm(long, axis=2)
        over = np.maximum(lengths - limit, 0)
        energy = (over**2).sum() + 180 * (moved**2).sum() + 0.01 * (d**2).sum()
        grad = 180 * moved
        ii, jj = np.nonzero(over)
        direction = long[ii, jj] * (over[ii, jj] / lengths[ii, jj])[:, None]
        deriv = np.einsum("nij,nj->ni", g[jj], axis[ii, jj])
        np.add.at(grad, (ii[:, None], tri[jj]), direction[:, None, :] * deriv[:, :, None])
        dw = np.einsum("fik,fijk->ij", grad, raw) + 0.01 * d
        return energy, (2 * (dw - (dw * w).sum(1, keepdims=True)) / sums).ravel()

    lo = np.maximum(0.0, skin - 0.08)
    hi = np.where(skin > 0, skin + 0.08, 0.0)
    result = minimize(
        loss,
        seed.ravel(),
        jac=True,
        method="L-BFGS-B",
        bounds=list(zip(lo.ravel(), hi.ravel())),
        options={"maxiter": 32},
    )
    w = result.x.reshape(skin.shape)
    if not np.isfinite(result.fun) or result.fun > loss(skin.ravel())[0]:
        raise ValueError("衣装の伸びを改善できません")
    return w / w.sum(1, keepdims=True)


def fit(part, rig, scale, poses):
    names = list(part.W)
    W = np.column_stack(list(part.W.values()))
    _, first, inv = np.unique(part.weld, return_index=True, return_inverse=True)
    inv = inv.ravel()
    if not np.array_equal(W, W[first][inv]) or not np.array_equal(part.V, part.V[first][inv]):
        raise ValueError("継ぎ目の位置か重みが一致しません")
    if (W > 0).sum(1).max() > 4:
        raise ValueError("1頂点の骨は4本までです")
    S = smooth(W, part.T, steps=1, amount=0.15, weld=inv)
    W = W[first]
    k = np.argsort(-W, axis=1, kind="stable")[:, :4]

    def take(a):
        return np.take_along_axis(a, k, axis=1)

    skin = take(W)
    skin /= skin.sum(1, keepdims=True)
    seed = take(S[first])
    jj = np.array([rig.i[n] for n in names])[k]
    xyz = []
    for M, weights in poses:
        v = part.V[first].copy()
        for key, delta in part.keys.items():
            v += weights.get(key, 0) * delta[first]
        m = M[jj]
        xyz.append(np.einsum("nkij,nj->nki", m[:, :, :, :3], v) + m[:, :, :, 3])
    tri = inv[part.T]
    w = balance(part.V[first] * scale, tri, skin, np.array(xyz), seed)
    updated = np.zeros_like(W)
    np.put_along_axis(updated, k, w, axis=1)
    return {name: updated[inv, i] for i, name in enumerate(names)}


def panel(t, other, rig, scale, poses):
    """縫い合わせ付近では元の重みに戻し、段と前身頃のずれを抑える。"""
    weights = fit(t, rig, scale, poses)
    r = cKDTree(other.V).query(t.V)[0]
    a = np.clip((r - 0.004) / 0.013, 0, 1)
    a = a * a * (3 - 2 * a)
    out = copy(t)
    out.W = {n: (1 - a) * w + a * weights[n] for n, w in t.W.items()}
    return out


def envelope(V, T, points):
    """平面の各点を通る三角形のうち、一番手前の高さを返す。"""
    tri = V[T]
    a, b, c = tri.transpose(1, 0, 2)
    u = b - a
    v = c - a
    det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    inv = np.divide(1.0, det, out=np.zeros_like(det), where=np.abs(det) > 1e-14)

    def block(p):
        delta = p[:, None, :2] - a[:, :2]
        x = (delta[:, :, 0] * v[:, 1] - delta[:, :, 1] * v[:, 0]) * inv
        y = (delta[:, :, 1] * u[:, 0] - delta[:, :, 0] * u[:, 1]) * inv
        ok = (inv != 0) & (x >= -1e-7) & (y >= -1e-7) & (x + y <= 1 + 1e-7)
        z = a[:, 2] + x * u[:, 2] + y * v[:, 2]
        return np.max(np.where(ok, z, -np.inf), axis=1)

    return np.concatenate([block(points[i : i + 64]) for i in range(0, len(points), 64)])


def embroidery(base, thread, scale):
    """前身頃の前方は+X。刺しゅうの近くも緩やかに持ち上げる。"""
    p = thread.V[:, [1, 2, 0]]
    z = envelope(base.V[:, [1, 2, 0]], base.T, p)
    if not np.isfinite(z).all():
        raise ValueError("前垂れから外れた刺しゅうがあります")
    offset = z - p[:, 2] + 0.001 / scale
    result = copy(thread)
    result.V = thread.V.copy()
    for i in range(0, len(p), 128):
        distance = cdist(p[i : i + 128, :2], p[:, :2])
        lift = np.maximum(0, (offset - 0.08 * distance).max(axis=1))
        result.V[i : i + 128, 0] += lift
    result.N = None
    return result


def ease(t, steps, amount):
    from scipy.sparse import coo_matrix

    _, first, inv = np.unique(t.weld, return_index=True, return_inverse=True)
    v = t.V[first]
    inv = inv.ravel()
    a = inv[t.T].ravel()
    b = inv[t.T[:, [1, 2, 0]]].ravel()
    g = coo_matrix((np.ones(2 * len(a)), (np.r_[a, b], np.r_[b, a])), shape=(len(v), len(v))).tocsr()
    g.data[:] = 1.0 / np.maximum(
        0.0005,
        np.linalg.norm(v[g.indices] - v[np.repeat(np.arange(len(v)), np.diff(g.indptr))], axis=1),
    )
    deg = np.maximum(1, np.asarray(g.sum(axis=1)))
    # 極端に細い三角形の周囲は元のまま残す。
    tri = t.V[t.T]
    edges = tri[:, 1:] - tri[:, :1]
    height = np.linalg.norm(np.cross(edges[:, 0], edges[:, 1]), axis=1) / np.linalg.norm(
        edges, axis=2
    ).max(1)
    # リダの段4の左右の下端。原寸の座標で端から46 mmの範囲だけを緩める。
    r = np.linalg.norm(np.abs(v) - [0.043, 0.209, 0.426], axis=1)
    k = np.clip((0.046 - r) / 0.024, 0, 1)[:, None] * amount
    if np.any(height < 0.00012):
        d = cKDTree(tri[height < 0.00012].reshape(-1, 3)).query(v)[0]
        k *= np.clip(d / 0.008, 0, 1)[:, None]
    u = v.copy()
    w = np.column_stack(list(t.W.values()))[first].copy()
    for _ in range(steps):
        u += k * (g @ u / deg - u)
        w += k * (g @ w / deg - w)
    np.put_along_axis(w, np.argsort(-w, axis=1, kind="stable")[:, 4:], 0, axis=1)
    w /= w.sum(1, keepdims=True)
    q = copy(t)
    q.V = u[inv]
    q.N = None
    q.W = {n: w[inv, i] for i, n in enumerate(t.W)}
    return q


def change_report(old, new, scale):
    def normal(t):
        edges = t.V[t.T[:, 1:]] - t.V[t.T[:, :1]]
        return np.cross(edges[:, 0], edges[:, 1])

    if np.any((normal(old) * normal(new)).sum(1) <= 0):
        raise ValueError(f"{old.name} の面が反転しました")
    shift = np.linalg.norm(old.V - new.V, axis=1) * scale * 1000
    return dict(
        vertices=len(old.V),
        faces=len(old.T),
        moved=int(np.count_nonzero(shift)),
        max_mm=float(shift.max()),
        reversed=0,
    )


def sample_frames(count):
    """各区間の中央に近い姿勢を使う。96コマでは既存の3,11,...,91を維持。"""
    if count < 1:
        raise ValueError("1コマ以上の動作が必要です")
    n = min(count, 12)
    return [((2 * i + 1) * count - 1) // (2 * n) for i in range(n)]


def prepare(frames):
    """動作ごとに最大12姿勢で共通の重みを解く。全コマで同じ部品を使う。"""
    parts = frames.stage.base.parts
    scale = frames.stage.scale
    if any(parts[n].weld is None for n in ("前", "段3", "段4")):
        raise ValueError("リダの衣装の継ぎ目が必要です")
    sample = sample_frames(frames.plan.F)
    poses = [frames.pose(i) for i in sample]
    changes = {
        a: panel(parts[a], parts[b], frames.rig, scale, poses)
        for a, b in [("前", "段3"), ("段3", "前")]
    }
    changes["段4"] = ease(parts["段4"], 2, 0.25)
    changes["前垂れの刺しゅう"] = embroidery(parts["前垂れ"], parts["前垂れの刺しゅう"], scale)
    report = {name: change_report(parts[name], t, scale) for name, t in changes.items()}
    return changes, dict(sample=sample, parts=report)
