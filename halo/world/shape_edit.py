# Copyright (c) 2026 Lida
"""D38: 場面内の小物・建物の個別形状編集（局所 m 座標系・非破壊）。

対応操作:
  - grab  : 範囲内頂点を move=[dx, dy, dz]（m）で平行移動
  - push  : 範囲内頂点を局所法線方向へ amount（m）だけ膨張・凹ませ
  - smooth: 範囲内頂点を Taubin 方式で平滑化（開いた縁は固定）
  - scale : 範囲内頂点を at 中心に factor（正の数値または [fx, fy, fz]）で拡縮
  - turn  : 範囲内頂点を at 中心に axis 軸まわりに deg（度）回転

任意項目:
  - core  : 半径 r のうち減衰なしで動かす内側半径（m, >= 0）
  - parts : 対象部品名（または Mesh 材質名）の先頭一致リスト
  - mirror: True で局所 X=0 面対称にも同時適用（既定 False）

不変条件:
  - `validate_edits()` は不正入力をすべて `SpecError` で拒否する。
  - `apply_parts()` / `apply_mesh()` は元の配列・共有原型を絶対に書き換えない。
"""
from __future__ import annotations

import copy
import math

import numpy as np

from ..core.geom import Part, follow_normals, normals, unit, weld
from ..spec import SpecError

AXIS = {"x": 0, "y": 1, "z": 2}
OPS = ("grab", "push", "smooth", "scale", "turn")
_BASE_REQ = {"op", "at", "r"}
_BASE_OPT = {"core", "parts", "mirror"}
_OP_KEYS = {
    "grab": (_BASE_REQ | {"move"}, _BASE_OPT),
    "push": (_BASE_REQ | {"amount"}, _BASE_OPT),
    "smooth": (_BASE_REQ, _BASE_OPT | {"amount", "times"}),
    "scale": (_BASE_REQ | {"factor"}, _BASE_OPT),
    "turn": (_BASE_REQ | {"deg"}, _BASE_OPT | {"axis"}),
}


def _is_num(v) -> bool:
    return type(v) in (int, float) and math.isfinite(float(v))


def _check_vec3(v, where: str) -> None:
    if not isinstance(v, list) or len(v) != 3 or not all(_is_num(x) for x in v):
        raise SpecError(f"{where}: [x, y, z] の有限な数値3個が必要です")


def validate_edits(edits, where: str = "配置.edits"):
    """個別形状編集の配列を検証し、不正があれば SpecError を送出する。"""
    if not isinstance(edits, list):
        raise SpecError(f"{where}: 操作オブジェクトの配列が必要です")
    for idx, q in enumerate(edits):
        loc = f"{where}[{idx}]"
        if not isinstance(q, dict):
            raise SpecError(f"{loc}: 操作はオブジェクトで指定してください")
        op = q.get("op")
        if op not in _OP_KEYS:
            raise SpecError(f"{loc}.op: {', '.join(OPS)} のいずれかを指定してください（実際: {op!r}）")
        req, opt = _OP_KEYS[op]
        allowed = req | opt
        bad = set(q.keys()) - allowed
        if bad:
            raise SpecError(f"{loc}: 知らない項目 {', '.join(sorted(bad))}（使用可能: {', '.join(sorted(allowed))}）")
        miss = req - set(q.keys())
        if miss:
            raise SpecError(f"{loc}: 必須項目 {', '.join(sorted(miss))} がありません")

        _check_vec3(q["at"], f"{loc}.at")
        if not _is_num(q["r"]) or float(q["r"]) <= 0.0:
            raise SpecError(f"{loc}.r: 正の有限値（m）が必要です")
        if "core" in q and (not _is_num(q["core"]) or float(q["core"]) < 0.0 or float(q["core"]) > float(q["r"])):
            raise SpecError(f"{loc}.core: 0 以上 r 以下の有限値（m）が必要です")
        if "mirror" in q and not isinstance(q["mirror"], bool):
            raise SpecError(f"{loc}.mirror: true または false を指定してください")
        if "parts" in q:
            ps = q["parts"]
            if not isinstance(ps, list) or not ps or not all(isinstance(s, str) and s.strip() for s in ps):
                raise SpecError(f"{loc}.parts: 空でない文字列の配列を指定してください")

        if op == "grab":
            _check_vec3(q["move"], f"{loc}.move")
        elif op == "push":
            if not _is_num(q["amount"]):
                raise SpecError(f"{loc}.amount: 有限な数値（m）が必要です")
        elif op == "smooth":
            if "amount" in q and (not _is_num(q["amount"]) or not (0.0 < float(q["amount"]) <= 1.0)):
                raise SpecError(f"{loc}.amount: 0 より大きく 1 以下の数値が必要です")
            if "times" in q and (type(q["times"]) is not int or not (1 <= q["times"] <= 64)):
                raise SpecError(f"{loc}.times: 1〜64 の整数が必要です")
        elif op == "scale":
            fac = q["factor"]
            if _is_num(fac):
                if float(fac) <= 0.0:
                    raise SpecError(f"{loc}.factor: 正の有限値が必要です")
            elif isinstance(fac, list) and len(fac) == 3 and all(_is_num(x) and float(x) > 0.0 for x in fac):
                pass
            else:
                raise SpecError(f"{loc}.factor: 正の有限値または [fx, fy, fz]（すべて正）が必要です")
        elif op == "turn":
            if not _is_num(q["deg"]):
                raise SpecError(f"{loc}.deg: 有限な角度（度）が必要です")
            if "axis" in q and q["axis"] not in AXIS:
                raise SpecError(f"{loc}.axis: x, y, z のいずれかを指定してください")
    return edits


def _near_weight(P: np.ndarray, at, r: float, core: float = 0.0) -> np.ndarray:
    """中心から core までは 1、半径 r で 0 に減衰する滑らかな重み。"""
    c = np.asarray(at, dtype=np.float64)
    d = np.linalg.norm(P - c, axis=1)
    t = np.maximum(d - core, 0.0) / max(r - core, 1e-6)
    return np.where(t < 1.0, (1.0 - np.clip(t, 0.0, 1.0) ** 2) ** 2, 0.0)


def _flip_op_x(q: dict) -> dict:
    """局所 X=0 面で鏡映した操作を作る（建物・小物の左右対称軸）。"""
    out = dict(q)
    m = np.array([-1.0, 1.0, 1.0], dtype=np.float64)
    out["at"] = (np.asarray(q["at"], dtype=np.float64) * m).tolist()
    if "move" in q:
        out["move"] = (np.asarray(q["move"], dtype=np.float64) * m).tolist()
    if "face" in q:
        a, b = q["face"]
        out["face"] = (a * m, b * m)
    if q["op"] == "turn" and q.get("axis", "z") != "x":
        out["deg"] = -float(q["deg"])
    return out


def _facing_from_buffers(buffers: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]], q: dict):
    """push 用に操作中心付近の滑らかな代表法線群 (points, normals) を構築する。"""
    c = np.asarray(q["at"], dtype=np.float64)
    r = float(q["r"])
    pref = tuple(q["parts"]) if q.get("parts") else None
    best = None
    for name, V, T, g in buffers:
        if pref and not name.startswith(pref):
            continue
        if not len(V) or not len(T):
            continue
        d = np.linalg.norm(V - c, axis=1)
        idx = int(np.argmin(d))
        cand = (float(d[idx]), idx, V, T, g)
        if best is None or cand[0] < best[0]:
            best = cand
    if best is None:
        return None
    _, idx, V, T, g = best
    N = normals(V, T, g)
    n_seed = N[idx]
    mask = (np.linalg.norm(V - c, axis=1) < max(1.3 * r, 1e-4)) & ((N @ n_seed) > 0.2)
    sel = np.flatnonzero(mask)
    if not len(sel):
        sel = np.array([idx], dtype=np.int64)
    # 密集頂点を粗く間引いて計算負荷を一定に抑える
    step = max(r * 0.15, 1e-5)
    _, uniq = np.unique(np.round(V[sel] / step).astype(np.int64), axis=0, return_index=True)
    sel = sel[uniq]
    return V[sel].copy(), N[sel].copy()


def _field(q: dict, P: np.ndarray, T: np.ndarray, g: np.ndarray) -> np.ndarray:
    """片側の形状操作 q に対する各頂点変位 (n, 3)（m）を計算する。"""
    op = q["op"]
    c = np.asarray(q["at"], dtype=np.float64)
    r = float(q["r"])
    core = float(q.get("core", 0.0))
    w = _near_weight(P, c, r, core)[:, None]
    if not (w > 0.0).any():
        return np.zeros_like(P)

    if op == "grab":
        return w * np.asarray(q["move"], dtype=np.float64)
    if op == "push":
        face = q.get("face")
        if face is None:
            return np.zeros_like(P)
        A, B = face
        hit = np.flatnonzero(w[:, 0] > 0.0)
        D = np.zeros_like(P)
        sigma2 = max(2.0 * (r * 0.45) ** 2, 1e-12)
        acc = np.zeros((len(hit), 3), dtype=np.float64)
        for s0 in range(0, len(hit), 16384):
            sl = hit[s0 : s0 + 16384]
            d2 = ((P[sl, None, :] - A[None, :, :]) ** 2).sum(axis=2)
            acc[s0 : s0 + 16384] = np.exp(-d2 / sigma2) @ B
        D[hit] = w[hit] * unit(acc + 1e-12) * float(q["amount"])
        return D
    if op == "scale":
        fac = q["factor"]
        f_vec = np.asarray([fac, fac, fac] if _is_num(fac) else fac, dtype=np.float64)
        return w * (P - c) * (f_vec - 1.0)
    if op == "turn":
        ang = math.radians(float(q["deg"]))
        ca, sa = math.cos(ang), math.sin(ang)
        e = np.eye(3, dtype=np.float64)[AXIS[q.get("axis", "z")]]
        X = P - c
        return w * (X * ca + np.cross(e, X) * sa + np.outer(X @ e, e) * (1.0 - ca) - X)
    if op == "smooth":
        if not len(T):
            return np.zeros_like(P)
        n = int(g.max()) + 1
        Q = np.zeros((n, 3), dtype=np.float64)
        np.add.at(Q, g, P)
        Q /= np.maximum(np.bincount(g, minlength=n), 1)[:, None]
        u = np.zeros((n, 1), dtype=np.float64)
        np.maximum.at(u, g, w)
        t_sel = T[(u[:, 0] > 0.0)[g[T]].any(axis=1)]
        if not len(t_sel):
            return np.zeros_like(P)
        raw_edges = np.sort(g[np.concatenate([t_sel[:, [0, 1]], t_sel[:, [1, 2]], t_sel[:, [2, 0]]])], axis=1)
        E_u, counts = np.unique(raw_edges, axis=0, return_counts=True)
        # 開いた縁は固定する
        lone = np.zeros(n, dtype=bool)
        lone[E_u[counts == 1].ravel()] = True
        u[lone] = 0.0
        E = E_u[E_u[:, 0] != E_u[:, 1]]
        if not len(E):
            return np.zeros_like(P)
        deg = np.maximum(np.bincount(E.ravel(), minlength=n), 1)[:, None]
        Z = Q.copy()
        s = float(q.get("amount", 0.5))
        iters = 2 * int(q.get("times", 4))
        for i in range(iters):
            A = np.zeros((n, 3), dtype=np.float64)
            np.add.at(A, E[:, 0], Z[E[:, 1]])
            np.add.at(A, E[:, 1], Z[E[:, 0]])
            Z += u * (s if i % 2 == 0 else -s * 0.94) * (A / deg - Z)
        return (Z - Q)[g]
    raise SpecError(f"未対応の形状編集操作です: {op!r}")


def _displacement_for_op(q: dict, V: np.ndarray, T: np.ndarray, g: np.ndarray) -> np.ndarray:
    both = [q] + ([_flip_op_x(q)] if q.get("mirror", False) else [])
    r = float(q["r"])
    if all(np.linalg.norm(V - np.asarray(x["at"], dtype=np.float64), axis=1).min() > r for x in both):
        return np.zeros_like(V)
    on_mid = abs(float(q["at"][0])) < 1e-4
    active = both[:1] if on_mid else both
    Ds = [_field(x, V, T, g) for x in active]
    if len(Ds) == 2:
        core = float(q.get("core", 0.0))
        a = _near_weight(V, active[0]["at"], r, core)[:, None]
        b = _near_weight(V, active[1]["at"], r, core)[:, None]
        return (Ds[0] * a + Ds[1] * b) / np.maximum(a + b, 1e-9)
    return Ds[0]


def _clone_part(p: Part) -> Part:
    """Part を非破壊で複製する（uv / quads / mat / mats / solid_xyz を保持）。"""
    q = copy.copy(p)
    q.V = p.V.copy()
    q.N = p.N.copy() if p.N is not None else None
    q.solid_xyz = p.solid_xyz.copy() if p.solid_xyz is not None else None
    return q


def apply_parts(parts, edits) -> list[Part]:
    """Part の列へ局所形状編集を非破壊で適用して新しい Part 列を返す。"""
    if not edits:
        return [_clone_part(p) for p in parts]
    validate_edits(edits, "edits")

    out = [_clone_part(p) for p in parts]
    # 立体材質（solid）がある場合は変形前の局所座標を solid_xyz に固定する
    for p in out:
        if p.solid_xyz is None and any(m.solid for m in p.mats):
            p.solid_xyz = p.V.astype(np.float32)

    welds = [p.weld if p.weld is not None else weld(p.V, 1e-6) for p in out]
    for q in edits:
        pref = tuple(q["parts"]) if q.get("parts") else None
        q_run = q
        if q["op"] == "push":
            bufs = [(p.name, p.V, p.T, g) for p, g in zip(out, welds)]
            face = _facing_from_buffers(bufs, q)
            if face is None:
                continue
            q_run = dict(q, face=face)
        for p, g in zip(out, welds):
            if pref and not p.name.startswith(pref):
                continue
            if not len(p.V):
                continue
            D = _displacement_for_op(q_run, p.V, p.T, g)
            if float(np.abs(D).max()) < 1e-12:
                continue
            n0 = normals(p.V, p.T, g) if len(p.T) else None
            p.V = p.V + D
            if len(p.T):
                n1 = normals(p.V, p.T, g)
                p.N = follow_normals(unit(p.N), n0, n1) if p.N is not None else n1
    return out


def apply_mesh(mesh, edits):
    """world.mesh.Mesh へ局所形状編集を非破壊で適用し、新しい Mesh を返す。"""
    from .mesh import Mesh

    if edits:
        validate_edits(edits, "edits")

    # 元の Mesh（共有原型）に一切触れないよう配列を独立コピー
    def _cat(key, empty):
        lst = mesh.p[key]
        if not lst:
            return empty
        return np.concatenate(lst).copy() if len(lst) > 1 else lst[0].copy()

    V = _cat("V", np.zeros((0, 3), dtype=np.float64))
    T = _cat("T", np.zeros((0, 3), dtype=np.int64))
    m_arr = _cat("m", np.zeros(0, dtype=np.int64))
    C = _cat("C", np.zeros((0, 3), dtype=np.float64))
    G = _cat("G", np.zeros(0, dtype=np.int64))
    K = _cat("K", np.zeros(0, dtype=np.float64))
    U = _cat("U", np.zeros((0, 2), dtype=np.float64))
    A = _cat("A", np.zeros((0, 4), dtype=np.float64))

    out = Mesh()
    out.names = list(mesh.names)
    out.n = int(len(V))
    out.p = {"V": [V], "T": [T], "m": [m_arr], "C": [C], "G": [G], "K": [K], "U": [U], "A": [A]}
    if hasattr(mesh, "tex"):
        out.tex = dict(mesh.tex)

    if not edits or not len(V):
        return out

    g = G if len(G) == len(V) and len(V) else weld(V, 1e-6)
    for q in edits:
        pref = tuple(q["parts"]) if q.get("parts") else None
        if pref:
            # Mesh では材質名（group 名）に先頭一致する三角形の頂点だけを対象とする
            match_ids = [i for i, nm in enumerate(out.names) if nm.startswith(pref)]
            if not match_ids:
                continue
            t_mask = np.isin(m_arr, match_ids)
            t_sub = T[t_mask]
            if not len(t_sub):
                continue
            v_allow = np.zeros(len(V), dtype=bool)
            v_allow[t_sub.ravel()] = True
        else:
            t_sub = T
            v_allow = None

        q_run = q
        if q["op"] == "push":
            if v_allow is None:
                face = _facing_from_buffers([("mesh", V, T, g)], q)
            else:
                face = _facing_from_buffers([("mesh", V, t_sub, g)], q)
            if face is None:
                continue
            q_run = dict(q, face=face)

        D = _displacement_for_op(q_run, V, t_sub, g)
        if v_allow is not None:
            D[~v_allow] = 0.0
        if float(np.abs(D).max()) >= 1e-12:
            V = V + D
            out.p["V"][0] = V
    return out
