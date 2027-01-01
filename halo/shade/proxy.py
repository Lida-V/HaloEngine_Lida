# Copyright (c) 2026 Lida
"""代理形状：中心から見た半径 R(向き) を、なめらかな球面の関数で表した閉じた面。
低い次数だけを使うので、目鼻や房の凹凸を持たない。左右対称は、y について偶の関数だけを使って作りから保証する。"""
import math
import numpy as np
from ..core.geom import unit


def basis(d, deg, sym=True):
    """向き d (n,3) の球面調和関数（直交化済み）。戻り値 (値 (n,m), 次数 (m,))"""
    z = np.clip(d[:, 2], -1, 1); a = np.arctan2(d[:, 1], d[:, 0]); s = np.sqrt(np.maximum(1 - z * z, 0.))
    c1, s1 = np.cos(a), np.sin(a)
    cm, sm = [np.ones_like(z)], [np.zeros_like(z)]
    for m in range(1, deg + 1):
        c_prev, s_prev = cm[-1], sm[-1]
        cm.append(c_prev * c1 - s_prev * s1)
        sm.append(s_prev * c1 + c_prev * s1)
    ncols = (deg + 1) * (deg + 2) // 2 if sym else (deg + 1) ** 2
    out = np.empty((len(z), ncols), float)
    L = np.empty(ncols, int)
    col = 0
    for m in range(deg + 1):
        p_mm = np.ones_like(z) if m == 0 else p_prev_mm * s * math.sqrt((2 * m + 1) / (2 * m))
        p_prev_mm = p_mm
        out[:, col] = p_mm * cm[m]; L[col] = m; col += 1
        if m and not sym:
            out[:, col] = p_mm * sm[m]; L[col] = m; col += 1
        if m < deg:
            p_m1 = math.sqrt(2 * m + 3) * z * p_mm
            out[:, col] = p_m1 * cm[m]; L[col] = m + 1; col += 1
            if m and not sym:
                out[:, col] = p_m1 * sm[m]; L[col] = m + 1; col += 1
            p_l2, p_l1 = p_mm, p_m1
            for l in range(m + 2, deg + 1):
                k = math.sqrt((4 * l * l - 1) / (l * l - m * m))
                c = math.sqrt(((l - 1) ** 2 - m * m) / (4 * (l - 1) ** 2 - 1))
                p_l = k * (z * p_l1 - c * p_l2)
                out[:, col] = p_l * cm[m]; L[col] = l; col += 1
                if m and not sym:
                    out[:, col] = p_l * sm[m]; L[col] = l; col += 1
                p_l2, p_l1 = p_l1, p_l
    return out, L


class Proxy:
    """center: 中心。drop: 中心からこの長さより下では、中心を真下へ下ろす（長い髪は横向きの法線になる）。None なら下ろさない"""
    def __init__(s, center, deg=6, sym=True, drop=None, soft=.03): s.c, s.deg, s.sym, s.drop, s.soft, s.k = np.asarray(center, float), deg, sym, drop, soft, None
    def _q(s, X):
        q = np.asarray(X, float) - s.c
        if s.drop is not None: t = -(q[:, 2] + s.drop) / s.soft; q = q.copy(); q[:, 2] += s.soft * np.logaddexp(0, t)
        return q
    def fit(s, X, w=None, stiff=2e-4, envelope=0):
        """面の点 X へ合わせる。stiff: 細かい起伏への罰。envelope: 外側の点を重く見る繰り返しの回数（房の外形へ寄せる）"""
        q = s._q(X); r = np.linalg.norm(q, axis=1); B, L = basis(q / r[:, None], s.deg, s.sym); w = np.ones(len(r)) if w is None else np.asarray(w, float); w = w / w.sum(); reg = np.diag(stiff * (L * (L + 1.)) ** 2); u = w
        for i in range(envelope + 1):
            Bu = B * u[:, None]
            s.k = np.linalg.solve(Bu.T @ B + reg, Bu.T @ r)
            if i < envelope:
                e = r - B @ s.k; u = np.where(e > 0, w, w * .05); u /= u.sum()
        return s
    def level(s, X):
        """面からの距離のめやす（正で外側）"""
        q = s._q(X); r = np.linalg.norm(q, axis=1); return r - basis(q / np.maximum(r, 1e-9)[:, None], s.deg, s.sym)[0] @ s.k
    def normal(s, X, h=2e-4):
        X = np.asarray(X, float)
        if not len(X):
            return np.empty((0, 3), float)
        q0 = X - s.c
        if s.drop is not None:
            t = -(q0[:, 2] + s.drop) / s.soft
            q = q0.copy(); q[:, 2] += s.soft * np.logaddexp(0., t)
            dqz = np.where(t >= 0., np.exp(-np.abs(t)) / (1. + np.exp(-np.abs(t))), 1. / (1. + np.exp(t)))
        else:
            q = q0; dqz = None
        r = np.linalg.norm(q, axis=1)
        r_safe = np.maximum(r, 1e-9)
        d = q / r_safe[:, None]
        z = np.clip(d[:, 2], -1., 1.)
        s2 = np.maximum(1. - z * z, 0.)
        s_xy = np.sqrt(s2)
        good = (r > 1e-6) & (s_xy >= 1e-4)
        out = np.empty((len(X), 3), float)
        if good.any():
            all_good = bool(good.all())
            dg = d if all_good else d[good]
            zg = z if all_good else z[good]
            s2g = s2 if all_good else s2[good]
            s_xyg = s_xy if all_good else s_xy[good]
            rg = r if all_good else r[good]
            a = np.arctan2(dg[:, 1], dg[:, 0])
            c1, s1 = np.cos(a), np.sin(a)
            cm, sm = [np.ones_like(zg)], [np.zeros_like(zg)]
            for m in range(1, s.deg + 1):
                c_prev, s_prev = cm[-1], sm[-1]
                cm.append(c_prev * c1 - s_prev * s1)
                sm.append(s_prev * c1 + c_prev * s1)
            inv_s2 = 1. / s2g
            dg_dz = np.zeros_like(zg)
            dg_da = np.zeros_like(zg)
            sk = s.k; sym = s.sym; col = 0
            for m in range(s.deg + 1):
                if m == 0:
                    p_mm = np.ones_like(zg); dp_mm = np.zeros_like(zg)
                else:
                    p_mm = p_prev_mm * s_xyg * math.sqrt((2 * m + 1) / (2 * m))
                    dp_mm = (-m * zg * inv_s2) * p_mm
                p_prev_mm = p_mm
                c_m, s_m = cm[m], sm[m]
                kc = sk[col]; col += 1
                dg_dz += kc * dp_mm * c_m
                if m:
                    dg_da -= (kc * m) * p_mm * s_m
                    if not sym:
                        ks = sk[col]; col += 1
                        dg_dz += ks * dp_mm * s_m
                        dg_da += (ks * m) * p_mm * c_m
                if m < s.deg:
                    a1 = math.sqrt(2 * m + 3)
                    p_m1 = a1 * zg * p_mm
                    dp_m1 = a1 * (p_mm + zg * dp_mm)
                    kc = sk[col]; col += 1
                    dg_dz += kc * dp_m1 * c_m
                    if m:
                        dg_da -= (kc * m) * p_m1 * s_m
                        if not sym:
                            ks = sk[col]; col += 1
                            dg_dz += ks * dp_m1 * s_m
                            dg_da += (ks * m) * p_m1 * c_m
                    p_l2, p_l1 = p_mm, p_m1
                    dp_l2, dp_l1 = dp_mm, dp_m1
                    for l in range(m + 2, s.deg + 1):
                        k = math.sqrt((4 * l * l - 1) / (l * l - m * m))
                        c = math.sqrt(((l - 1) ** 2 - m * m) / (4 * (l - 1) ** 2 - 1))
                        p_l = k * (zg * p_l1 - c * p_l2)
                        dp_l = k * (p_l1 + zg * dp_l1 - c * dp_l2)
                        kc = sk[col]; col += 1
                        dg_dz += kc * dp_l * c_m
                        if m:
                            dg_da -= (kc * m) * p_l * s_m
                            if not sym:
                                ks = sk[col]; col += 1
                                dg_dz += ks * dp_l * s_m
                                dg_da += (ks * m) * p_l * c_m
                        p_l2, p_l1 = p_l1, p_l
                        dp_l2, dp_l1 = dp_l1, dp_l
            cz = dg_dz
            ca = dg_da * inv_s2
            inv_r = 1. / rg
            grad_q = np.empty_like(dg)
            grad_q[:, 0] = dg[:, 0] - (cz * (-zg * dg[:, 0]) + ca * (-dg[:, 1])) * inv_r
            grad_q[:, 1] = dg[:, 1] - (cz * (-zg * dg[:, 1]) + ca * dg[:, 0]) * inv_r
            grad_q[:, 2] = dg[:, 2] - (cz * (1. - zg * dg[:, 2])) * inv_r
            if dqz is not None:
                grad_q[:, 2] *= dqz if all_good else dqz[good]
            ng = unit(grad_q)
            if all_good:
                return ng
            out[good] = ng
        if not good.all():
            Xs = X[~good]
            out[~good] = unit(np.stack([s.level(Xs + e) - s.level(Xs - e) for e in np.eye(3) * h], 1))
        return out
    def surface(s, n=48):
        """確認用の網目 (V,T)"""
        from ..core.geom import grid_faces, tris
        e, a = np.meshgrid(np.linspace(-math.pi / 2 + .02, math.pi / 2 - .02, n), np.linspace(-math.pi, math.pi, 2 * n, endpoint=False), indexing="ij"); d = np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], -1).reshape(-1, 3); return s.c + d * (basis(d, s.deg, s.sym)[0] @ s.k)[:, None], tris(grid_faces(n, 2 * n))[0]
