# Copyright (c) 2026 Lida
"""FBX の読み戻しと検査。書き出し（fbx.py）のコードは使わず、ファイルの節から形と動きを作る。

    v = Fbx("リダ.fbx")
    v.check()                 おかしい所の一覧（空なら合格）
    v.pose(clip=0, time=0.5)      その時刻の {部品: (点, 向き)}（ファイルの座標と単位のまま）
    v.rest()                 骨だけの休止 {骨: 4×4}"""
import numpy as np

from ..core.geom import unit
from . import fbx_node as X

TICK = 46186158000


def _rot(e):
    x, y, z = np.radians(e); c, s = np.cos, np.sin; A = np.array([[1, 0, 0], [0, c(x), -s(x)], [0, s(x), c(x)]]); B = np.array([[c(y), 0, s(y)], [0, 1, 0], [-s(y), 0, c(y)]]); D = np.array([[c(z), -s(z), 0], [s(z), c(z), 0], [0, 0, 1]]); return D @ B @ A


class Fbx:
    def __init__(s, path):
        s.version, s.root = X.load(path); O, L = s.root.get("Objects"), s.root.get("Connections")
        if O is None or L is None: raise ValueError(f"{path}: Objects・Connections がありません")
        s.obj = {k.props[0]: k for k in O.kids}; s.name = {i: X.name_of(k.props[1])[0] for i, k in s.obj.items()}; s.kind = {i: (k.name, k.props[2]) for i, k in s.obj.items()}; s.kids, s.up, s.into = {}, {}, {}; s.dangling = []
        for c in L.kids:
            a, b = c.props[1:3]
            if a not in s.obj or (b != 0 and b not in s.obj): s.dangling.append((a, b)); continue
            if c.props[0] == "OO": s.kids.setdefault(b, []).append(a); s.up.setdefault(a, []).append(b)
            else: s.into.setdefault((b, c.props[3]), []).append(a); s.up.setdefault(a, []).append(b)
        s.setting = {k: v[0] for k, v in X.props70(s.root.get("GlobalSettings")).items() if len(v) == 1}; s.models = [i for i, k in s.kind.items() if k[0] == "Model"]; s.bones = [i for i in s.models if s.kind[i][1] == "LimbNode"]; s.meshes = [i for i in s.models if s.kind[i][1] == "Mesh"]; s.parent = {i: next((p for p in s.up.get(i, []) if p in s.obj and s.kind[p][0] == "Model"), 0) for i in s.models}; s.props = {i: X.props70(s.obj[i]) for i in s.models}; s.stacks = [i for i, k in s.kind.items() if k[0] == "AnimationStack"]; s._mesh = {}

    def of(s, i, kind, sub=None): return [k for k in s.kids.get(i, []) if s.kind[k][0] == kind and (sub is None or s.kind[k][1] == sub)]

    def curves(s, stack):
        """{(物, 項目): {軸: (時刻 秒, 値)}}"""
        o = {}
        for layer in s.of(stack, "AnimationLayer"):
            inside = set(s.kids.get(layer, []))
            for (target, prop), L in s.into.items():
                for a in L:
                    if a not in inside or s.kind[a][0] != "AnimationCurveNode": continue
                    q = o.setdefault((target, prop), {})
                    for ax in ("d|X", "d|Y", "d|Z", "d|DeformPercent"):
                        for c in s.into.get((a, ax), []): k = s.obj[c]; q[ax[2:]] = k.value("KeyTime") / TICK, k.value("KeyValueFloat").astype(float)
        return o

    def world(s, anim=None, time=0.):
        """{物: 4×4}"""
        W = {}
        def loc(i):
            p = s.props[i]; v = {}
            for prop, d in (("Lcl Translation", [0, 0, 0]), ("Lcl Rotation", [0, 0, 0]), ("Lcl Scaling", [1, 1, 1])):
                q = np.array(p.get(prop, d), float)
                for ax, (t, x) in (anim or {}).get((i, prop), {}).items(): q["XYZ".index(ax)] = np.interp(time, t, x)
                v[prop] = q
            M = np.eye(4); M[:3, :3] = _rot(p.get("PreRotation", [0, 0, 0])) @ _rot(v["Lcl Rotation"]) @ np.diag(v["Lcl Scaling"]); M[:3, 3] = v["Lcl Translation"]; return M
        def get(i):
            if i not in W: W[i] = (get(s.parent[i]) if s.parent[i] else np.eye(4)) @ loc(i)
            return W[i]
        for i in s.models: get(i)
        return W

    def rest(s): W = s.world(); return {s.name[i]: W[i] for i in s.bones}

    def mesh(s, i):
        """{V, N, T, uv, mats, skin: [(骨, 点, 重み, Transform, Link)], shapes: {名前: (チャンネル, 点, 差, 向きの差)}}"""
        if i in s._mesh: return s._mesh[i]
        g = s.of(i, "Geometry", "Mesh")[0]; q = s.obj[g]; V = q.value("Vertices").reshape(-1, 3); P = q.value("PolygonVertexIndex").copy(); n = q.get("LayerElementNormal"); N = n.value("Normals").reshape(-1, 3); T = np.where(P < 0, -P - 1, P).reshape(-1, 3)
        if not (P.reshape(-1, 3)[:, 2] < 0).all() or (P.reshape(-1, 3)[:, :2] < 0).any(): raise ValueError(f"{s.name[i]}: 三角形でない面")
        if n.value("MappingInformationType") != "ByVertice": raise ValueError("点ごとでない法線は、この読み戻しでは未対応")
        u = q.get("LayerElementUV"); uv = np.zeros((len(V), 2)); uv[T.ravel()] = u.value("UV").reshape(-1, 2)[u.value("UVIndex")]; m = q.get("LayerElementMaterial").value("Materials"); skin, shapes = [], {}
        for d in s.of(g, "Deformer", "Skin"):
            for c in s.of(d, "Deformer", "Cluster"): k = s.obj[c]; skin.append((next(iter(s.of(c, "Model")), None), k.value("Indexes"), k.value("Weights"), k.value("Transform").reshape(4, 4).T, k.value("TransformLink").reshape(4, 4).T))
        for d in s.of(g, "Deformer", "BlendShape"):
            for c in s.of(d, "Deformer", "BlendShapeChannel"): h = s.obj[s.of(c, "Geometry", "Shape")[0]]; shapes[s.name[c]] = c, h.value("Indexes"), h.value("Vertices").reshape(-1, 3), h.value("Normals").reshape(-1, 3)
        s._mesh[i] = dict(V=V, N=N, T=T, uv=uv, mats=np.broadcast_to(m, len(T)) if len(m) == 1 else m, skin=skin, shapes=shapes); return s._mesh[i]

    def pose(s, clip=None, time=0., meshes=None, anim=None):
        a = anim if anim is not None else s.curves(s.stacks[clip]) if clip is not None else {}; W = s.world(a, time); o = {}
        for i in s.meshes:
            if meshes is not None and s.name[i] not in meshes: continue
            m = s.mesh(i); V, N = m["V"].copy(), m["N"].copy()
            for c, v, d, n in m["shapes"].values():
                w = [np.interp(time, t, x) / 100 for t, x in a.get((c, "DeformPercent"), {}).values()]
                if w and abs(w[0]) > 1e-9: V[v] += w[0] * d; N[v] += w[0] * n
            A = np.zeros((len(V), 3, 4))
            for b, v, w, T, _ in m["skin"]: A[v] += w[:, None, None] * (W[b] @ T)[:3]
            o[s.name[i]] = np.einsum("vij,vj->vi", A[:, :, :3], V) + A[:, :, 3], unit(np.einsum("vij,vj->vi", A[:, :, :3], N))
        return o

    def check(s):
        e = []; bad = lambda w, r: e.append(f"{w}: {r}")
        if not s.root.tail.startswith(X.FOOT) or not s.root.tail.endswith(X.FOOT_ID): bad("ファイル", "終わりの印が無い（途中で切れている）")
        for n in ("FBXHeaderExtension", "GlobalSettings", "Documents", "Definitions", "Objects", "Connections"):
            if s.root.get(n) is None: bad("ファイル", f"{n} が無い")
        if s.dangling: bad("つながり", f"無い物を指す線が {len(s.dangling)}本")
        if len(s.obj) != len(s.root.get("Objects").kids): bad("物", "同じ番号の物がある")
        if s.setting.get("UnitScaleFactor") != 1.: bad("単位", f"UnitScaleFactor が {s.setting.get('UnitScaleFactor')}（cm は 1）")
        want = {q.props[0]: q.value("Count") for q in s.root.get("Definitions").all("ObjectType")}; got = {}
        for k in s.root.get("Objects").kids: got[k.name] = got.get(k.name, 0) + 1
        for k, v in got.items():
            if want.get(k) != v: bad("Definitions", f"{k} の数が {want.get(k)}（実際は {v}）")
        names = [s.name[i].lower() for i in s.models]
        if len(set(names)) != len(names): bad("名前", "同じ名前の節がある")
        tops = [i for i in s.bones if not s.parent[i]]
        if len(tops) != 1: bad("骨", f"いちばん上の骨が {len(tops)}本（1本にする）")
        W = s.world(); off = 0.
        for k in s.obj.values():
            if k.name == "Pose":
                for q in k.all("PoseNode"):
                    if q.value("Node") in W: off = max(off, float(np.abs(W[q.value("Node")] - q.value("Matrix").reshape(4, 4).T).max()))
        if off > 1e-3: bad("BindPose", f"休止の姿勢と {off:.4f} 違う")
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        for i in s.meshes:
            n = s.name[i]
            try: m = s.mesh(i)
            except (ValueError, IndexError) as x: bad(n, str(x)); continue
            t = np.zeros(len(m["V"])); lo, hi = np.minimum(lo, m["V"].min(0)), np.maximum(hi, m["V"].max(0))
            for b, v, w, T, L in m["skin"]:
                if b is None: bad(n, "骨につながっていないクラスタ"); continue
                if len(v) != len(w): bad(n, "点と重みの数が違う"); continue
                np.add.at(t, v, w)
                if np.abs(L @ T - W[i]).max() > 1e-3: bad(n, f"{s.name[b]} のクラスタの行列が合わない")
                if np.abs(L - W[b]).max() > 1e-3: bad(n, f"{s.name[b]} の休止がクラスタと違う")
            if np.abs(t - 1).max() > 1e-3: bad(n, f"重みの合計が 1 でない（最大のずれ {np.abs(t - 1).max():.3f}）")
            if m["T"].max() >= len(m["V"]): bad(n, "面の点の番号が範囲外")
            if m["mats"].max() >= len(s.of(i, "Material")): bad(n, "材質の番号が範囲外")
            if not np.isfinite(m["V"]).all(): bad(n, "点に有限でない値")
            for k, (_, v, d, dn) in m["shapes"].items():
                if not len(v) or len(v) != len(d) or len(d) != len(dn) or v.max() >= len(m["V"]): bad(n, f"シェイプ {k} の点が無いか、数が合わない")
        tall = (hi - lo)[s.setting.get("UpAxis", 1)]
        if not 30 < tall < 400: bad("大きさ", f"高さが {tall:.1f}cm")
        for a in s.stacks:
            for (i, prop), q in s.curves(a).items():
                for ax, (t, v) in q.items():
                    if len(t) != len(v) or (np.diff(t) <= 0).any() or not np.isfinite(v).all(): bad(f"動き {s.name[a]}", f"{s.name[i]} の {prop}.{ax} のキーが正しくない"); break
        return e
