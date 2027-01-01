# Copyright (c) 2026 Lida
"""着脱のカットを含む動画を、動き付きの人物 GLB にする。

スカートは骨では動かないので、撮り置きの全コマを「平均の形＋少数の差」へまとめ、差をモーフ、量をアニメーションとして書く（特別な拡張は使わない）。
作品のスカートと撮り置きの服の出し入れも、1点に畳むモーフで行う。畳むだけなので、見えない間も部品は残る。"""
import copy
import numpy as np
from .. import export
from ..core.glb import Writer
from . import scene
HIDE = "AFXF_Dress_hide"; SHAPES = 64


def fold(p, at, key=None):
    """部品を1点に畳む差を足した写し"""
    q = copy.copy(p); q.keys = {**p.keys, key or HIDE + ("_under" if p.name.startswith(scene.PRE) else ""): np.asarray(at, float) - np.asarray(p.V, float)}; return q


def reduce(X, N, k):
    """(コマ, 点, 3) → 平均、差 (k, 点, 3)、量 (コマ, k)、向きの平均と差、誤差 mm"""
    F = len(X); m = X.mean(0); B = (X - m).reshape(F, -1); e, U = np.linalg.eigh((B @ B.T).astype(float)); k = min(k, F - 1 if F > 1 else 1); U = U[:, ::-1][:, :k]; S = np.sqrt(np.maximum(e[::-1][:k], 1e-12)) / np.sqrt(F); W = (U * np.sqrt(F)).astype("f4"); T = (W.T @ B / F).reshape(k, -1, 3); q = np.linalg.norm((B - W @ T.reshape(k, -1)).reshape(F, -1, 3), axis=2) * 1e3; n = N.mean(0); return m, T, W, n, (W.T @ (N - n).reshape(F, -1) / F).reshape(k, -1, 3), dict(平均=round(float(q.mean()), 2), 上位1パーセント=round(float(np.percentile(q, 99)), 1), 最大=round(float(q.max()), 1))


def write(path, st, P, mode="replay", name="movie", shapes=SHAPES):
    if mode != "replay": raise ValueError("着脱のカットを含む動きは --mode replay（既定）で書き出します。standard は服の出し入れに使う差を落とします")
    if any("look" in r for r in P.dress.rows): return whole(path, st, P, mode, name, shapes)
    b, W, rows = st.base, P.dress.wear, P.dress.rows; F = P.F; hip = b.rig.H[b.rig.i["Pelvis"]]; out = copy.copy(b); hide = set(W.skirt + W.hide); out.parts = {n: fold(p, hip) if n in hide else p for n, p in b.parts.items()} | {p.name: fold(p, hip) for p in W.body}; off = np.zeros(F)
    for r in rows: off[r["a"]:r["b"]] = 1.
    w = dict(P.w) | {HIDE: off, HIDE + "_under": 1 - off}; g = Writer(); info = export.glb(path, out, st.scale, [(name, P.D, P.P, P.fps, w)], mode=mode, writer=g); j = g.j; an = j["animations"][-1]; yz = lambda v: np.asarray(v, float)[..., [1, 2, 0]]; f4 = lambda a: np.ascontiguousarray(a, np.float32); acts = [r for r in rows if r["act"]]
    if acts:
        f = np.concatenate([np.arange(r["a"], r["b"]) for r in acts]); inv = np.linalg.inv(st.root); t = an["samplers"][0]["input"]; mat = export.materials(g); at = np.zeros((F, 4, 4)) + np.eye(4)
        for r in acts: at[r["a"]:r["b"]] = inv @ r["M"]
        names = list(W.parts); L = [[W.takes[r["act"]].points(n, u) for r in acts for u in r["t"]] for n in names]; cut = np.cumsum([0] + [len(W.parts[n].V) for n in names]); X = np.concatenate([np.stack([x[0] for x in q]) for q in L], 1); N = np.concatenate([np.stack([x[1] for x in q]) for q in L], 1); m, T, C, n0, NT, err = reduce(X, N, shapes); k = len(T); w = np.zeros((F, k + 1), "f4"); w[:, k] = 1.; w[f, :k] = C; w[f, k] = 0.; wa = g.acc(w.ravel(), "SCALAR"); s = st.scale
        from scipy.spatial.transform import Rotation
        A = at[:, :3, :3][:, [1, 2, 0]][:, :, [1, 2, 0]]; q = Rotation.from_matrix(A).as_quat(); q *= np.where(q[:, 3:] < 0, -1, 1); qa, ta = g.acc(f4(q), "VEC4"), g.acc(f4(yz(at[:, :3, 3]) * s), "VEC3")
        for i, n in enumerate(names):
            p = W.parts[n]; c = slice(cut[i], cut[i + 1]); u = n0[c] / np.maximum(np.linalg.norm(n0[c], axis=1, keepdims=True), 1e-6); a = dict(POSITION=g.acc(f4(yz(m[c]) * s), "VEC3", 34962, True), NORMAL=g.acc(f4(yz(u)), "VEC3", 34962)); tg = [dict(POSITION=g.acc(f4(yz(T[h][c]) * s), "VEC3", 34962, True), NORMAL=g.acc(f4(yz(NT[h][c])), "VEC3", 34962)) for h in range(k)] + [dict(POSITION=g.acc(f4(yz(hip - m[c]) * s), "VEC3", 34962, True), NORMAL=g.acc(np.zeros((c.stop - c.start, 3), "f4"), "VEC3", 34962))]; prim = []
            if p.uv is not None: a["TEXCOORD_0"] = g.acc(f4(p.uv), "VEC2", 34962)
            for z in np.unique(p.mat):
                d = dict(a)
                if p.mats[z].vcol and p.col is not None: d["COLOR_0"] = g.acc(f4(np.c_[p.col[:, :3], np.ones(len(p.V))]), "VEC4", 34962)
                prim.append(dict(attributes=d, indices=g.acc(np.ascontiguousarray(p.T[p.mat == z].ravel(), np.uint32), "SCALAR", 34963), material=mat(p.mats[z], export.holes(p, p.mats[z])), targets=tg))
            j["meshes"].append(dict(name=p.name, primitives=prim, weights=[0.] * k + [1.], extras=dict(targetNames=[f"AFXF_Cloth_{h:02d}" for h in range(k)] + [HIDE]))); j["nodes"].append(dict(name=p.name, mesh=len(j["meshes"]) - 1)); o = len(j["nodes"]) - 1; j["scenes"][0]["nodes"].append(o)
            for v, where, how in ((wa, "weights", "LINEAR"), (qa, "rotation", "STEP"), (ta, "translation", "STEP")): an["samplers"].append(dict(input=t, output=v, interpolation=how)); an["channels"].append(dict(sampler=len(an["samplers"]) - 1, target=dict(node=o, path=where)))
        info |= dict(服=dict(部品=len(names), モーフ=k, 誤差_mm=err))
    g.save(path); return info | dict(parts=len(j["meshes"]), materials=len(j["materials"]))


def whole(path, st, P, mode, name, shapes):
    """全身の着替え（full.py）を含む動き。場面ごとの布を、それぞれ「平均の形＋少数の差」にする"""
    from scipy.spatial.transform import Rotation
    if any("look" not in r for r in P.dress.rows): raise ValueError("GLB では、全身の着替えと、スカートだけの着脱（外す・留める・脱いだ）を1本に混ぜられません")
    b, o, F, hip, inv, sc = st.base, P.dress.outfit, P.F, st.base.rig.H[st.base.rig.i["Pelvis"]], np.linalg.inv(st.root), st.scale; out = copy.copy(b); hid, vis, cloth, at = {}, {}, {}, np.zeros((F, 4, 4)) + np.eye(4); W = o.wear; group = {n: c for c in o.move for n in o.move[c].values()}
    for r in P.dress.rows:
        at[r["a"]:r["b"]] = inv @ r["M"]
        for f in range(r["a"], r["b"]):
            K = r["look"](f - r["a"])
            for n in K["hide"]: hid.setdefault(n, np.zeros(F))[f] = 1.
            for n in K["still"]: vis.setdefault(n, np.ones(F))[f] = 0.
            G = {}
            for n, x in o.cloth(K).items(): G.setdefault(group[n] + ("" if K["clip"] == group[n] else ".床"), {})[n] = x
            for c, L in G.items(): cloth.setdefault((c, tuple(sorted(L))), []).append((f, id(next(iter(L.values()))[0]) if c.endswith(".床") else f, L))
            if K["skirt"]: a, u = K["skirt"]; u = W.takes[a].seconds if u is None else u; cloth.setdefault(("スカート", tuple(W.parts)), []).append((f, (a, round(u, 4)), None))
    keys, w = {}, dict(P.w)
    for L in (hid, vis):
        for n, v in L.items(): k = keys.setdefault(v.tobytes(), f"{HIDE}_{len(keys)}"); w[k] = v; out.parts = {**out.parts, n: fold(out.parts.get(n, o.parts.get(n)), hip, k)}
    g = Writer(); info = export.glb(path, out, sc, [(name, P.D, P.P, P.fps, w)], mode=mode, writer=g); j = g.j; an = j["animations"][-1]; yz = lambda v: np.asarray(v, float)[..., [1, 2, 0]]; f4 = lambda a: np.ascontiguousarray(a, np.float32); t = an["samplers"][0]["input"]; mat = export.materials(g); A = at[:, :3, :3][:, [1, 2, 0]][:, :, [1, 2, 0]]; q = Rotation.from_matrix(A).as_quat(); q *= np.where(q[:, 3:] < 0, -1, 1); qa, ta = g.acc(f4(q), "VEC4"), g.acc(f4(yz(at[:, :3, 3]) * sc), "VEC3"); note = {}
    for (c, names), rows in cloth.items():
        U, L = {}, []
        for f, k, x in rows:
            if k not in U: U[k] = len(L); L.append([W.takes[k[0]].points(n, k[1]) for n in names] if x is None else [x[n] for n in names])
        parts = [W.parts[n] if c == "スカート" else o.parts[n] for n in names]; cut = np.cumsum([0] + [len(p.V) for p in parts]); X, N = (np.stack([np.concatenate([p[h] for p in q]) for q in L]) for h in (0, 1))
        if len(L) == 1: X, N = np.repeat(X, 2, 0), np.repeat(N, 2, 0)
        m, T, C, n0, NT, err = reduce(X, N, shapes); k = len(T); z = np.zeros((F, k + 1), "f4"); z[:, k] = 1.; fr = [f for f, _, _ in rows]; z[fr, :k] = C[[U[a] for _, a, _ in rows]]; z[fr, k] = 0.; wa = g.acc(z.ravel(), "SCALAR"); note[c] = note.get(c, 0) or dict(部品=len(names), モーフ=k, 誤差_mm=err)
        for i, p in enumerate(parts):
            e = slice(cut[i], cut[i + 1]); u = n0[e] / np.maximum(np.linalg.norm(n0[e], axis=1, keepdims=True), 1e-6); a = dict(POSITION=g.acc(f4(yz(m[e]) * sc), "VEC3", 34962, True), NORMAL=g.acc(f4(yz(u)), "VEC3", 34962)); tg = [dict(POSITION=g.acc(f4(yz(T[h][e]) * sc), "VEC3", 34962, True), NORMAL=g.acc(f4(yz(NT[h][e])), "VEC3", 34962)) for h in range(k)] + [dict(POSITION=g.acc(f4(yz(hip - m[e]) * sc), "VEC3", 34962, True), NORMAL=g.acc(np.zeros((e.stop - e.start, 3), "f4"), "VEC3", 34962))]; prim = []
            if p.uv is not None: a["TEXCOORD_0"] = g.acc(f4(p.uv), "VEC2", 34962)
            for y in np.unique(p.mat):
                d = dict(a)
                if p.mats[y].vcol and p.col is not None: d["COLOR_0"] = g.acc(f4(np.c_[p.col[:, :3], np.ones(len(p.V))]), "VEC4", 34962)
                prim.append(dict(attributes=d, indices=g.acc(np.ascontiguousarray(p.T[np.asarray(p.mat) == y].ravel(), np.uint32), "SCALAR", 34963), material=mat(p.mats[y], export.holes(p, p.mats[y])), targets=tg))
            j["meshes"].append(dict(name=f"{c}.{p.name}", primitives=prim, weights=[0.] * k + [1.], extras=dict(targetNames=[f"AFXF_Cloth_{h:02d}" for h in range(k)] + [HIDE]))); j["nodes"].append(dict(name=f"{c}.{p.name}", mesh=len(j["meshes"]) - 1)); v0 = len(j["nodes"]) - 1; j["scenes"][0]["nodes"].append(v0)
            for v, where, how in ((wa, "weights", "LINEAR"), (qa, "rotation", "STEP"), (ta, "translation", "STEP")): an["samplers"].append(dict(input=t, output=v, interpolation=how)); an["channels"].append(dict(sampler=len(an["samplers"]) - 1, target=dict(node=v0, path=where)))
    g.save(path); return info | dict(服=note, parts=len(j["meshes"]), materials=len(j["materials"]))
