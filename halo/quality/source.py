# Copyright (c) 2026 Lida
"""検査する物を読む。Part の一覧・Base・GLB・素体の名前のどれでも受ける。"""
import io, json
from pathlib import Path
import numpy as np
from ..core.geom import Part, Material, ROOT
from ..core.glb import Glb
from ..core.rig import Rig


def read_glb(path):
    """GLB（正面 +Z・左 +X・上 +Y）→ (部品, 骨組み)。重みは直さずそのまま持つ。圧縮された GLB は読めない"""
    from PIL import Image
    g = Glb(path); j = g.j; G, par = g.globals(); N = j["nodes"]; sw = lambda v: np.asarray(v, float)[..., [2, 0, 1]]; parts, bones, tex, mats = {}, {}, {}, {}; owner = {}
    name = lambda i: N[i].get("name") or f"node{i}"
    for sk in j.get("skins", []):
        for a in sk["joints"]: owner[a] = name(a)
    for a, n in owner.items():
        p = par.get(a)
        while p is not None and p not in owner: p = par.get(p)
        bones[n] = dict(head=sw(G[a][:3, 3]).tolist(), tail=None, parent=owner[p] if p is not None else None)
    def material(i):
        if i in mats: return mats[i]
        m = j["materials"][i] if i is not None else {}; b = m.get("pbrMetallicRoughness", {}); x = b.get("baseColorTexture"); im = None
        if x:
            s = j["textures"][x["index"]].get("source")
            if s is not None:
                if s not in tex: tex[s] = np.asarray(Image.open(io.BytesIO(g.image(s))).convert("RGB"))
                im = tex[s]
        c = b.get("baseColorFactor", [.8, .8, .8, 1]); mats[i] = Material(m.get("name", f"mat{i}"), tuple(c[:3]), "skin", texture=im, alpha=c[3] if m.get("alphaMode") == "BLEND" else 1.); return mats[i]
    for i, nd in enumerate(N):
        if "mesh" not in nd: continue
        me = j["meshes"][nd["mesh"]]; kn = me.get("extras", {}).get("targetNames", []); V, T, U, M, W, C, K, ms, o = [], [], [], [], [], [], [], [], 0; joints, JM = [], None
        if "skin" in nd: sk = j["skins"][nd["skin"]]; joints = [name(a) for a in sk["joints"]]; ib = g.acc(sk["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1) if "inverseBindMatrices" in sk else np.repeat(np.eye(4)[None], len(joints), 0); JM = np.array([G[a] @ b for a, b in zip(sk["joints"], ib)])
        up = i
        while up is not None and up not in owner: up = par.get(up)
        for q in me["primitives"]:
            if q.get("mode", 4) != 4: continue
            A = q["attributes"]; v = g.acc(A["POSITION"]).astype(float); n = len(v); t = g.acc(q["indices"]).reshape(-1, 3).astype(int) if "indices" in q else np.arange(n).reshape(-1, 3); w = np.zeros((n, max(len(joints), 1)))
            if JM is not None and "JOINTS_0" in A:
                s = 0
                while f"JOINTS_{s}" in A: x, y = g.acc(A[f"JOINTS_{s}"]).astype(int), g.acc(A[f"WEIGHTS_{s}"]).astype(float); np.add.at(w, (np.repeat(np.arange(n), x.shape[1]), x.ravel()), y.ravel()); s += 1
                z = w / np.maximum(w.sum(1, keepdims=True), 1e-9); B = np.einsum("vj,jab->vab", z, JM); B[w.sum(1) < 1e-9] = G[i]
            else: B = np.repeat(G[i][None], n, 0)
            V.append(sw(np.einsum("vab,vb->va", B[:, :3, :3], v) + B[:, :3, 3])); T.append(t + o); U.append(g.acc(A["TEXCOORD_0"])[:, :2].astype(float) if "TEXCOORD_0" in A else np.zeros((n, 2))); C.append(g.acc(A["COLOR_0"])[:, :3].astype(float) if "COLOR_0" in A else np.ones((n, 3))); W.append(w); m = material(q.get("material")); k = next((a for a, b in enumerate(ms) if b is m), None)
            if k is None: k = len(ms); ms.append(m)
            M.append(np.full(len(t), k)); K.append([sw(np.einsum("vab,vb->va", B[:, :3, :3], g.acc(d["POSITION"]).astype(float))) if "POSITION" in d else np.zeros((n, 3)) for d in q.get("targets", [])]); o += n
        if not V: continue
        W = np.concatenate(W); nk = max(map(len, K)); keys = {(kn[a] if a < len(kn) else f"key{a}"): np.concatenate([x[a] if a < len(x) else np.zeros((len(v), 3)) for x, v in zip(K, V)]) for a in range(nk)}; n = name(i)
        while n in parts: n += "'"
        w = {b: W[:, a] for a, b in enumerate(joints) if W[:, a].any()} if joints else {owner[up]: np.ones(o)} if up is not None else {}; parts[n] = Part(n, np.concatenate(V), np.concatenate(T), ms, np.concatenate(M), uv=np.concatenate(U), col=np.concatenate(C), W=w, keys=keys)
    # 骨の先：子孫がいちばん多い子（補助の骨や親指より、続きの骨を選ぶ）。子が無ければ、その骨で動く点のいちばん遠い所
    kids = {n: [c for c, b in bones.items() if b["parent"] == n] for n in bones}
    def under(n): return 1 + sum(map(under, kids[n]))
    for n, b in bones.items():
        h = np.array(b["head"]); far = [c for c in kids[n] if np.linalg.norm(np.array(bones[c]["head"]) - h) > 1e-4]
        if far: b["tail"] = bones[max(far, key=lambda c: (under(c), np.linalg.norm(np.array(bones[c]["head"]) - h)))]["head"]; continue
        d = h - np.array(bones[b["parent"]]["head"]) if b["parent"] else np.array([0, 0, .1]); d = d / max(np.linalg.norm(d), 1e-9) if np.linalg.norm(d) > 1e-6 else np.array([0, 0, 1.]); L = [((p.V[p.W[n] > .5] - h) @ d).max() for p in parts.values() if n in p.W and (p.W[n] > .5).any()]; b["tail"] = (h + d * max(max(L, default=0), .01)).tolist()
    return parts, Rig(bones) if bones else None


def load(x, rig=None):
    """Part・部品の列・辞書・Base・GLB のパス・素体の名前 → ({名前: Part}, 骨組み)"""
    if isinstance(x, (str, Path)):
        if Path(x).suffix.lower() in (".glb", ".vrm"): p, r = read_glb(x); return p, rig or r
        if (ROOT / "assets/base" / str(x) / "base.json").is_file(): from ..core.base import Base; x = Base(str(x))
        else: raise ValueError(f"{x}: GLB でも素体の名前でもありません")
    if isinstance(x, tuple) and len(x) == 2 and not isinstance(x[1], Part): return load(x[0], rig or x[1])
    if hasattr(x, "parts") and hasattr(x, "rig"): return dict(x.parts), rig or x.rig
    if isinstance(x, Part): x = [x]
    return (dict(x) if isinstance(x, dict) else {p.name: p for p in x}), rig


def driver(x):
    """素体が持つ姿勢の補正 base.drive(D) を correct(rig, D) の形にする。無ければ None（部品の列・GLB・補正の無い素体）"""
    f = getattr(x, "drive", None)
    if not callable(f) or not hasattr(x, "rig"): return None
    return (lambda rig, D: f(D)) if probe(x.rig, lambda rig, D: f(D)) else None


def rule(x, helpers="auto"):
    """補助の表情キー（ほかのキーの量から決まるキー）の決まりを rule({キー: 量}) → {キー: 量} の形にする。
    helpers: "auto" は target.expression か、無ければ映像の側の表情の仕組み。{補助キー: (元のキー, …)} なら元のキーの量の積。関数ならそのまま。None なら決まりなし"""
    if helpers is None: return None
    if callable(helpers): return helpers
    if isinstance(helpers, dict):
        H = {k: (v,) if isinstance(v, str) else tuple(v) for k, v in helpers.items()}; return lambda w: dict(w) | {k: float(np.prod([w.get(a, 0.) for a in v])) for k, v in H.items()}
    if helpers != "auto": raise ValueError('helpers: "auto"・辞書・関数・None のどれか')
    f = getattr(x, "expression", None)
    if callable(f): return f
    from ..film.face import solve; return lambda w: solve({}, look=w)


def probe(rig, correct):
    """補正が使うキーの名前を、骨を1本ずつ（左右のある骨は両方一緒にも）いろいろな向きへ160度まで曲げて集める（補正の形は145度まである）。名前の付け方には頼らない"""
    from .pose import rot
    R = [rot(a, t) for a in ((1, 0, 0), (0, 1, 0), (0, 0, 1)) for t in (-160, -120, -80, -40, 40, 80, 120, 160)]; J = [(n,) for n in rig.names] + [(n, n[:-2] + ".R") for n in rig.names if n.endswith(".L") and n[:-2] + ".R" in rig.i]; F = len(J) * len(R); G = {}
    for a, q in enumerate(J):
        for n in q: G.setdefault(n, np.repeat(np.eye(3)[None], F, 0))[a * len(R):(a + 1) * len(R)] = R
    W, eye = {}, np.repeat(np.eye(3)[None], F, 0); D = [None] * len(rig.names)
    for k, n in enumerate(rig.names):       # 親から見た回転 → 世界の回転
        D[k] = (D[rig.p[k]] if rig.p[k] >= 0 else eye) @ G[n]; W[n] = D[k]
    drop = {n for n in rig.names if n.startswith(("ElbowBend", "KneeBend")) or "Twist" in n}       # 補助の骨は骨組みに決めさせる
    X, _ = rig.fk({n: v for n, v in W.items() if n not in drop}, np.zeros((F, 3))); return {k for k, v in correct(rig, X).items() if np.any(np.abs(np.asarray(v)) > 1e-9)}


def quads(x, parts):
    """素体と一緒に保存された四角面（quads.npz の F と split）。今の三角と一つずつ合うときだけ使う"""
    f = ROOT / "assets/base" / str(getattr(x, "info", {}).get("name", "")) / "quads.npz"
    if not getattr(x, "info", None) or not x.info.get("name") or not f.is_file(): return {}
    z = np.load(f)
    if not {"F", "split"} <= set(z.files): return {}
    F, sp = z["F"], z["split"]
    for n, p in parts.items():
        if len(p.T) == 2 * len(F) and len(p.V) == len(sp):
            a, b = p.T[::2], p.T[1::2]; Q = np.concatenate([a, b[:, 2:]], 1)
            if np.array_equal(sp[Q], F) and np.array_equal(a[:, [0, 2]], b[:, :2]): return {n: Q}
    return {}


def resolve(x):
    """名前で渡された素体を、補正や四角面を持つ Base に開く"""
    if isinstance(x, (str, Path)) and Path(x).suffix.lower() not in (".glb", ".vrm") and (ROOT / "assets/base" / str(x) / "base.json").is_file(): from ..core.base import Base; return Base(str(x))
    return x
