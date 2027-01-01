"""リダの衣装の左右のひだで影響骨の重みを平滑化し、全コマから伸びる面を選んで重みを調整する。"""

from copy import copy
import numpy as np
from scipy.optimize import minimize
from .strain_basis import basis, penalty


def positions(t, rig, poses, first, k):
    names = list(t.W)
    jj = np.asarray([rig.i[n] for n in names])[k]
    xyz = []
    for mat, weights in poses:
        v = t.V[first].copy()
        for key, delta in t.keys.items():
            v += weights.get(key, 0) * delta[first]
        m = mat[jj]
        xyz.append(np.einsum("nkij,nj->nki", m[:, :, :, :3], v) + m[:, :, :, 3])
    return np.array(xyz)


def relax(t, rig, scale, poses, limit, reg, *, width=0.10, passes=4, quartic=20.0):
    """静止形は固定。継ぎ目を共有し、正規化後の重みに対する勾配で動作全体を一度に解く。"""
    if not len(poses) or t.weld is None:
        raise ValueError("姿勢と継ぎ目が必要です")
    _, first, inv = np.unique(t.weld, return_index=True, return_inverse=True)
    inv = inv.ravel()
    original = np.column_stack(list(t.W.values()))
    if not np.array_equal(t.V, t.V[first][inv]) or not np.array_equal(original, original[first][inv]):
        raise ValueError("継ぎ目が一致しません")
    w = original[first]
    if not np.isfinite(w).all() or np.any(w < 0) or np.any(w.sum(1) <= 0):
        raise ValueError("骨の重みが不正です")
    if np.any((w > 0).sum(1) > 4):
        raise ValueError("影響骨は4本までです")
    k = np.argsort(-w, axis=1, kind="stable")[:, :4]
    base = np.take_along_axis(w, k, axis=1)
    base /= base.sum(1, keepdims=True)
    xyz = positions(t, rig, poses, first, k)
    before = np.einsum("fvbc,vb->fvc", xyz, base)
    # 重みの和が1なので共通の移動を引き、元の位置との差だけを求める。
    jac = xyz - xyz[:, :, :1]
    tri = inv[t.T]
    g = basis(t.V[first][tri] * scale)
    skin = base.copy()
    active = np.zeros((len(poses), len(tri)), bool)
    for it in range(passes):
        # 全コマを見直し、前回の調整で新たに強く伸びた面も加える。
        world = before + np.einsum("fvbc,vb->fvc", jac, skin - base)
        current = np.array([penalty(g, v[tri], limit)[0] for v in world])
        extra = (current > limit) & ~active
        if not extra.any():
            break
        active |= extra
        frames, faces = np.nonzero(active)
        ids, local = np.unique(tri[faces], return_inverse=True)
        local = local.reshape(-1, 3)
        rest = base[ids]
        pos = before[:, ids]
        J = jac[:, ids]
        agg = g[faces]

        def evaluate(flat):
            a = flat.reshape(rest.shape)
            total = a.sum(axis=1, keepdims=True)
            w = a / total
            d = w - rest
            change = np.einsum("fvbc,vb->fvc", J, d)
            x = pos + change
            s, energy, dx = penalty(agg, x[frames[:, None], local], limit)
            excess = np.maximum(s - limit, 0.0) ** 2
            energy += quartic * (excess @ excess)
            dx *= 1 + 2 * quartic * excess[:, None, None]
            grad = 2 * reg * change
            np.add.at(grad, (frames[:, None], local), dx)
            dw = np.einsum("fvc,fvbc->vb", grad, J) + 0.02 * d
            dw = (dw - (dw * w).sum(1, keepdims=True)) / total
            return energy + reg * (change**2).sum() + 0.01 * (d**2).sum(), dw.ravel()

        lo = np.maximum(rest - width, 0.0)
        hi = np.where(rest > 0, rest + width, 0.0)
        res = minimize(
            evaluate,
            skin[ids].ravel(),
            jac=True,
            bounds=list(zip(lo.ravel(), hi.ravel())),
            method="L-BFGS-B",
            options={"maxiter": 50},
        )
        if not np.isfinite(res.fun) or not np.isfinite(res.x).all():
            raise ValueError("衣装の重みが求まりません")
        fitted = res.x.reshape(rest.shape)
        skin[ids] = fitted / fitted.sum(1, keepdims=True)
    q = copy(t)
    final = np.zeros_like(w)
    np.put_along_axis(final, k, skin, axis=1)
    q.W = {n: final[inv, i] for i, n in enumerate(t.W)}
    return q


def affine(t, inner=0.026, outer=0.069, slope=0.55):
    """第4段両脇の折り返し。近傍47 mmの重みの傾きを弱め、外側では元へ戻す。"""
    q = copy(t)
    orig = np.column_stack(list(t.W.values()))
    w = orig.copy()
    for side in [-1, 1]:
        center = np.array([-0.041, side * 0.207, 0.432])
        diff = t.V - center
        r = np.linalg.norm(diff, axis=1)
        use = r < outer
        region = r < 0.047
        if not region.any():
            continue
        weights = orig[region]
        design = np.c_[diff[region], np.ones(region.sum())]
        coeff = np.linalg.lstsq(design, weights, rcond=None)[0]
        target = np.maximum(0.0, coeff[3] + slope * diff[use] @ coeff[:3])
        total = target.sum(1, keepdims=True)
        target = np.divide(target, total, out=orig[use].copy(), where=total > 0)
        a = np.clip((outer - r[use]) / (outer - inner), 0, 1)[:, None]
        w[use] += (target - orig[use]) * (a * a * (3 - 2 * a))
    np.put_along_axis(w, np.argsort(-w, axis=1, kind="stable")[:, 4:], 0, axis=1)
    w /= w.sum(1, keepdims=True)
    q.W = {n: w[:, i] for i, n in enumerate(t.W)}
    return q


def refine(items, frames):
    poses = [frames.pose(i) for i in range(frames.plan.F)]
    args = (frames.rig, frames.stage.scale, poses)
    out = dict(items)
    # 走行では折り返しの傾きをさらに弱める。歩行とダンスで同じ値にすると浅い交差が増える。
    slope = 0.40 if frames.plan.shots[0]["motion"]["type"] == "run" else 0.55
    hem = affine(items["段4"], slope=slope)
    out["段4"] = relax(hem, *args, 1.45, 6000.0, width=0.055, passes=3, quartic=0.0)
    out["前"] = relax(items["前"], *args, 1.58, 3500.0)
    out["段3"] = relax(items["段3"], *args, 1.65, 3500.0)
    return out
