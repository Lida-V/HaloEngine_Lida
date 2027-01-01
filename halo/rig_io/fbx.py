# Copyright (c) 2026 Lida
"""FBX（バイナリ 7.4）の書き出し。Autodesk の FBX SDK は使わず、節を自分で組む（fbx_node.py）。

    fbx.save("リダ.fbx", figure)                     正面 +Z・上 +Y、cm。骨の軸は世界の軸と同じ
    fbx.save("リダ.fbx", figure, up="z", frames=R)     正面 −Y・上 +Z（UE の取り込みで、軸の変換が要らない向き）。R は骨ごとの軸

骨・重み・シェイプキー・材質・画像（埋め込み）・動きを入れる。動きは全部のコマにキーを打ち、姿勢で決まる補正の量も、コマごとの値で入れる"""
import numpy as np

from ..core.geom import unit
from . import fbx_node as X, names as K
from .figure import encode

TICK = 46186158000      # 1秒
AXES = {"y": np.array([[0, 1., 0], [0, 0, 1], [1, 0, 0]]), "z": np.array([[0, 1., 0], [-1, 0, 0], [0, 0, 1]])}      # 骨格の座標（正面 +X・左 +Y・上 +Z）→ ファイルの座標
SETTING = {"y": dict(UpAxis=1, UpAxisSign=1, FrontAxis=2, FrontAxisSign=1, CoordAxis=0, CoordAxisSign=1), "z": dict(UpAxis=2, UpAxisSign=1, FrontAxis=1, FrontAxisSign=-1, CoordAxis=0, CoordAxisSign=1)}
MODE = {120: 1, 100: 2, 60: 3, 50: 4, 48: 5, 30: 6, 24: 11, 25: 10}
CM = 100.


def euler(R):
    """回転 (…,3,3) = Rz·Ry·Rx → 度 (…,3)"""
    y = np.arcsin(np.clip(-R[..., 2, 0], -1, 1)); lock = np.abs(R[..., 2, 0]) > 1 - 1e-9; x = np.where(lock, 0., np.arctan2(R[..., 2, 1], R[..., 2, 2])); z = np.where(lock, np.arctan2(-R[..., 0, 1], R[..., 1, 1]), np.arctan2(R[..., 1, 0], R[..., 0, 0])); return np.degrees(np.stack([x, y, z], -1))


def smooth(E):
    """コマの並び (骨,F,3) の角を、前のコマに近い表し方へそろえる（同じ回転の2通りと、360度の違い）"""
    E = E.copy(); near = lambda a, b: a - 360 * np.round((a - b) / 360)
    for f in range(1, E.shape[1]):
        p = E[:, f - 1]; a = near(E[:, f], p); b = near(np.stack([E[:, f, 0] + 180, 180 - E[:, f, 1], E[:, f, 2] + 180], -1), p); E[:, f] = np.where((np.abs(a - p).sum(1) <= np.abs(b - p).sum(1))[:, None], a, b)
    return E


def _p(kids, name, *v):
    """Properties70 の1行"""
    kind = {"int": ("int", "Integer", ""), "enum": ("enum", "", ""), "bool": ("bool", "", ""), "double": ("double", "Number", ""), "color": ("ColorRGB", "Color", ""), "Color": ("Color", "", "A"), "Number": ("Number", "", "A"), "vector": ("Vector3D", "Vector", ""), "T": ("Lcl Translation", "", "A"), "R": ("Lcl Rotation", "", "A"), "S": ("Lcl Scaling", "", "A"), "str": ("KString", "", ""), "url": ("KString", "Url", ""), "xref": ("KString", "XRefUrl", ""), "time": ("KTime", "Time", ""), "raw": ("Number", "", "A")}[v[0]]
    kids.append(X.Node("P", name, *kind, *[X.T("L", int(a)) if v[0] == "time" else a for a in v[1:]]))


def _props(*rows): k = []; [_p(k, *r) for r in rows]; return X.Node("Properties70", kids=k)
def _matrix(R, t): M = np.eye(4); M[:3, :3] = R; M[:3, 3] = t; return M.T.ravel().copy()      # 行優先・平行移動は最後の行


class _Scene:
    def __init__(s): s.objects, s.links, s.count, s.last = X.Node("Objects"), X.Node("Connections"), {}, 1000000
    def add(s, kind, name, sub, *kids, cls=None):
        s.last += 1; n = s.objects.add(kind, X.T("L", s.last), f"{name}\x00\x01{cls or kind}", sub); n.kids += kids; s.count[kind] = s.count.get(kind, 0) + 1; return s.last
    def link(s, a, b, prop=None): s.links.add("C", "OO" if prop is None else "OP", X.T("L", a), X.T("L", b), *([] if prop is None else [prop]))


def local(f, C, R, D=None, P=None):
    """骨の局所の回転・位置。D (骨,F,3,3)・P (骨,F,3)（骨格の座標、休止からの回転）。省くと休止"""
    if D is None: D, P = np.tile(np.eye(3), (len(f.bones), 1, 1, 1)), f.H[:, None]
    W = C @ D @ C.T @ R[:, None]; x = P @ C.T * CM; L, t = W.copy(), x.copy(); k = np.flatnonzero(f.parent >= 0); p = f.parent[k]; up = np.swapaxes(W[p], -1, -2); L[k] = up @ W[k]; t[k] = np.einsum("bfij,bfj->bfi", up, x[k] - x[p]); return L, t


def save(path, f, *, up="y", frames=None, bones=None, title=None):
    """f: figure.Figure。frames (骨,3,3): 骨の休止の軸（ファイルの座標、列が x y z）。bones: 書く骨の名前。戻り値は要約"""
    C = AXES[up]; nb = len(f.bones); R0 = np.tile(np.eye(3), (nb, 1, 1)) if frames is None else np.asarray(frames, float); s = _Scene(); names = list(bones or K.rename(f.bones, "halo", [[f.bones[k] for k in c["bones"]] for c in f.chains], K.parts([m.name for m in f.meshes]).values())); part = K.parts([m.name for m in f.meshes]); key = K.parts(f.morph_names()); mat = K.parts(list(dict.fromkeys(m.name for m in f.mats))); H = f.H @ C.T * CM; L0, t0 = local(f, C, R0); E0 = euler(L0[:, 0]); fps = f.clips[0].fps if f.clips else 30.; end = max((c.D.shape[1] - 1) / c.fps for c in f.clips) if f.clips else 0.
    if len({n.lower() for n in names}) != len(names): raise ValueError("骨の名前が重なっています")
    ids = []
    for k, n in enumerate(names):
        i = s.add("Model", n, "LimbNode", X.Node("Version", 232), _props(("RotationActive", "bool", 1), ("InheritType", "enum", 1), ("Lcl Translation", "T", *map(float, t0[k, 0])), ("Lcl Rotation", "R", *map(float, E0[k])), ("Lcl Scaling", "S", 1., 1., 1.)), X.Node("Shading", True), X.Node("Culling", "CullingOff")); a = s.add("NodeAttribute", n, "LimbNode", _props(("Size", "double", 1.)), X.Node("TypeFlags", "Skeleton")); s.link(a, i); ids.append(i)
    for k in range(nb): s.link(ids[k], ids[f.parent[k]] if f.parent[k] >= 0 else 0)
    # 材質と画像
    texture, mats = {}, []
    for k, m in enumerate(f.mats):
        n = f"{mat[m.name]}_{k:03d}"; rows = [("DiffuseColor", "Color", *map(float, m.color)), ("DiffuseFactor", "Number", 1.), ("AmbientColor", "Color", 0., 0., 0.), ("SpecularColor", "Color", .2, .2, .2), ("SpecularFactor", "Number", float(.5 * (1 - m.rough))), ("Shininess", "Number", float(2 + 98 * (1 - m.rough) ** 2)), ("ShininessExponent", "Number", float(2 + 98 * (1 - m.rough) ** 2)), ("ReflectionFactor", "Number", float(m.metal)), ("EmissiveColor", "Color", *map(float, m.glow)), ("EmissiveFactor", "Number", 1. if max(m.glow) > 0 else 0.), ("TransparentColor", "Color", 1., 1., 1.), ("TransparencyFactor", "Number", float(1 - m.alpha)), ("Opacity", "Number", float(m.alpha))]
        i = s.add("Material", n, "", X.Node("Version", 102), X.Node("ShadingModel", "phong"), X.Node("MultiLayer", 0), _props(*rows)); mats.append(i)
        if m.tex is None: continue
        if id(m.tex) not in texture:
            b, kind = encode(m.tex); file = f"tex_{len(texture):02d}.{'png' if kind.endswith('png') else 'jpg'}"; v = s.add("Video", file, "Clip", X.Node("Type", "Clip"), _props(("Path", "xref", file)), X.Node("UseMipMap", 0), X.Node("Filename", file), X.Node("RelativeFilename", file), X.Node("Content", b)); t = s.add("Texture", file, "", X.Node("Type", "TextureVideoClip"), X.Node("Version", 202), X.Node("TextureName", f"{file}\x00\x01Texture"), _props(("UVSet", "str", "map1"), ("UseMaterial", "bool", 1)), X.Node("Media", f"{file}\x00\x01Video"), X.Node("FileName", file), X.Node("RelativeFilename", file), X.Node("ModelUVTranslation", 0., 0.), X.Node("ModelUVScaling", 1., 1.), X.Node("Texture_Alpha_Source", "None"), X.Node("Cropping", 0, 0, 0, 0)); s.link(v, t); texture[id(m.tex)] = t
        s.link(texture[id(m.tex)], i, "DiffuseColor")
        if m.mask: s.link(texture[id(m.tex)], i, "TransparentColor")
    # 網目
    models, channel = [], {}
    link = np.array([_matrix(R0[k], H[k]) for k in range(nb)]); inverse = np.array([_matrix(R0[k].T, -R0[k].T @ H[k]) for k in range(nb)])
    for m in f.meshes:
        n = part[m.name]; P = m.T.astype(np.int32).copy(); P[:, 2] = -P[:, 2] - 1; slots = np.unique(m.mat); layer = lambda kind, version, how, ref, *kids: X.Node(kind, 0, kids=[X.Node("Version", version), X.Node("Name", "map1" if kind == "LayerElementUV" else ""), X.Node("MappingInformationType", how), X.Node("ReferenceInformationType", ref), *kids]); els = ("LayerElementNormal", "LayerElementUV", "LayerElementSmoothing", "LayerElementMaterial"); uv = np.stack([m.uv[:, 0], 1 - m.uv[:, 1]], 1)
        g = s.add("Geometry", n, "Mesh", X.Node("Vertices", (m.V @ C.T * CM).ravel()), X.Node("PolygonVertexIndex", P.ravel()), X.Node("GeometryVersion", 124), layer(els[0], 101, "ByVertice", "Direct", X.Node("Normals", unit(m.N @ C.T).ravel())), layer(els[1], 101, "ByPolygonVertex", "IndexToDirect", X.Node("UV", uv.ravel()), X.Node("UVIndex", m.T.astype(np.int32).ravel())), layer(els[2], 102, "ByPolygon", "Direct", X.Node("Smoothing", np.ones(len(m.T), np.int32))), layer(els[3], 101, *(("AllSame", "IndexToDirect", X.Node("Materials", np.zeros(1, np.int32))) if len(slots) == 1 else ("ByPolygon", "IndexToDirect", X.Node("Materials", np.searchsorted(slots, m.mat).astype(np.int32))))), X.Node("Layer", 0, kids=[X.Node("Version", 100)] + [X.Node("LayerElement", kids=[X.Node("Type", e), X.Node("TypedIndex", 0)]) for e in els]))
        i = s.add("Model", n, "Mesh", X.Node("Version", 232), _props(("RotationActive", "bool", 1), ("InheritType", "enum", 1), ("Lcl Translation", "T", 0., 0., 0.), ("Lcl Rotation", "R", 0., 0., 0.), ("Lcl Scaling", "S", 1., 1., 1.)), X.Node("Shading", True), X.Node("Culling", "CullingOff")); s.link(i, 0); s.link(g, i); models.append(i); [s.link(mats[k], i) for k in slots]
        skin = s.add("Deformer", n, "Skin", X.Node("Version", 101), X.Node("Link_DeformAcuracy", 50.), X.Node("SkinningType", "Linear")); s.link(skin, g)
        for b in np.unique(m.J[m.W > 0]):
            v, c = np.nonzero((m.J == b) & (m.W > 0)); w = np.bincount(v, m.W[v, c], len(m.V)); v = np.flatnonzero(w > 0); q = s.add("Deformer", names[b], "Cluster", X.Node("Version", 100), X.Node("UserData", "", ""), X.Node("Indexes", v.astype(np.int32)), X.Node("Weights", w[v].astype(float)), X.Node("Transform", inverse[b]), X.Node("TransformLink", link[b]), cls="SubDeformer"); s.link(q, skin); s.link(ids[b], q)
        if m.morphs:
            blend = s.add("Deformer", f"shapes of {n}", "BlendShape", X.Node("Version", 100)); s.link(blend, g)
            for k, (v, d, dn) in m.morphs.items(): c = s.add("Deformer", key[k], "BlendShapeChannel", X.Node("Version", 100), X.Node("DeformPercent", 0.), X.Node("FullWeights", np.array([100.])), cls="SubDeformer"); q = s.add("Geometry", key[k], "Shape", X.Node("Version", 100), X.Node("Indexes", v.astype(np.int32)), X.Node("Vertices", (d @ C.T * CM).ravel()), X.Node("Normals", (dn @ C.T).ravel())); s.link(q, c); s.link(c, blend); channel.setdefault(k, []).append(c)
    s.add("Pose", "BIND_POSES", "BindPose", X.Node("Type", "BindPose"), X.Node("Version", 100), X.Node("NbPoseNodes", nb + len(models))); node = s.objects.kids[-1]; node.kids += [X.Node("PoseNode", kids=[X.Node("Node", X.T("L", i)), X.Node("Matrix", _matrix(np.eye(3), np.zeros(3)))]) for i in models] + [X.Node("PoseNode", kids=[X.Node("Node", X.T("L", i)), X.Node("Matrix", link[k])]) for k, i in enumerate(ids)]
    takes = [_clip(s, f, c, C, R0, t0, E0, ids, channel) for c in f.clips]
    # 全体
    g = SETTING[up]; settings = X.Node("GlobalSettings", kids=[X.Node("Version", 1000), _props(*[(k, "int", v) for k, v in g.items()], ("OriginalUpAxis", "int", g["UpAxis"]), ("OriginalUpAxisSign", "int", 1), ("UnitScaleFactor", "double", 1.), ("OriginalUnitScaleFactor", "double", 1.), ("AmbientColor", "color", 0., 0., 0.), ("DefaultCamera", "str", "Producer Perspective"), ("TimeMode", "enum", MODE.get(round(fps, 3), 14)), ("TimeSpanStart", "time", 0), ("TimeSpanStop", "time", round(end * TICK)), ("CustomFrameRate", "double", float(fps) if round(fps, 3) not in MODE else -1.))])
    stamp = X.Node("CreationTimeStamp", kids=[X.Node(k, v) for k, v in dict(Version=1000, Year=1970, Month=1, Day=1, Hour=10, Minute=0, Second=0, Millisecond=0).items()]); maker = "LidaHaloEngine"
    head = X.Node("FBXHeaderExtension", kids=[X.Node("FBXHeaderVersion", 1003), X.Node("FBXVersion", 7400), X.Node("EncryptionType", 0), stamp, X.Node("Creator", maker), X.Node("SceneInfo", "GlobalInfo\x00\x01SceneInfo", "UserData", kids=[X.Node("Type", "UserData"), X.Node("Version", 100), X.Node("MetaData", kids=[X.Node("Version", 100), X.Node("Title", title or f.name), X.Node("Subject", ""), X.Node("Author", ""), X.Node("Keywords", ""), X.Node("Revision", ""), X.Node("Comment", "")]), _props(("DocumentUrl", "url", ""), ("SrcDocumentUrl", "url", ""), ("Original|ApplicationName", "str", maker), ("LastSaved|ApplicationName", "str", maker))])])
    doc = X.Node("Documents", kids=[X.Node("Count", 1), X.Node("Document", X.T("L", 999999), "", "Scene", kids=[_props(("ActiveAnimStackName", "str", takes[0]["name"] if takes else "")), X.Node("RootNode", X.T("L", 0))])]); s.count["GlobalSettings"] = 1
    define = X.Node("Definitions", kids=[X.Node("Version", 100), X.Node("Count", sum(s.count.values()))] + [X.Node("ObjectType", k, kids=[X.Node("Count", v)]) for k, v in s.count.items()])
    take = X.Node("Takes", kids=[X.Node("Current", takes[0]["name"] if takes else "")] + [X.Node("Take", t["name"], kids=[X.Node("FileName", f"{t['name']}.tak"), X.Node("LocalTime", X.T("L", 0), X.T("L", t["stop"])), X.Node("ReferenceTime", X.T("L", 0), X.T("L", t["stop"]))]) for t in takes])
    size = X.save(path, [head, X.Node("FileId", X.FILE_ID), X.Node("CreationTime", X.CREATED), X.Node("Creator", maker), settings, doc, X.Node("References"), define, s.objects, s.links, take]); return dict(path=str(path), up=up, bones=nb, bone_names=dict(zip(f.bones, names)), parts=len(f.meshes), triangles=int(sum(len(m.T) for m in f.meshes)), materials=len(f.mats), images=len(texture), shapes=len(key), shape_names={k: v for k, v in key.items() if k != v}, clips=[dict(name=t["name"], frames=t["frames"], fps=t["fps"], curves=t["curves"]) for t in takes], mb=round(size / 1e6, 1))


def _clip(s, f, c, C, R0, t0, E0, ids, channel):
    n = c.D.shape[1]; name = K.parts([c.name])[c.name]; stop = round((n - 1) / c.fps * TICK); time = np.round(np.arange(n) / c.fps * TICK).astype(np.int64); span = [("LocalStart", "time", 0), ("LocalStop", "time", stop), ("ReferenceStart", "time", 0), ("ReferenceStop", "time", stop)]; stack = s.add("AnimationStack", name, "", _props(*span), cls="AnimStack"); layer = s.add("AnimationLayer", "BaseLayer", "", cls="AnimLayer"); s.link(layer, stack); L, t = local(f, C, R0, c.D, c.P); E = smooth(euler(L)); curves = 0
    def curve(v, to, axis):
        nonlocal curves
        i = s.add("AnimationCurve", "", "", X.Node("Default", float(v[0])), X.Node("KeyVer", 4009), X.Node("KeyTime", time), X.Node("KeyValueFloat", np.asarray(v, np.float32)), X.Node("KeyAttrFlags", np.array([4], np.int32)), X.Node("KeyAttrDataFloat", np.zeros(4, np.float32)), X.Node("KeyAttrRefCount", np.array([n], np.int32)), cls="AnimCurve"); s.link(i, to, axis); curves += 1
    def track(kind, prop, values, target):
        a = s.add("AnimationCurveNode", kind, "", _props(*[(f"d|{x}", "raw", float(v[0])) for x, v in values.items()]), cls="AnimCurveNode"); s.link(a, layer); s.link(a, target, prop); [curve(v, a, f"d|{x}") for x, v in values.items()]
    for k, i in enumerate(ids):
        if np.abs(t[k] - t0[k]).max() > 1e-5: track("T", "Lcl Translation", dict(zip("XYZ", t[k].T)), i)
        if np.abs(E[k] - E0[k]).max() > 1e-5: track("R", "Lcl Rotation", dict(zip("XYZ", E[k].T)), i)
    for key, w in c.w.items():
        for i in channel.get(key, []): track("DeformPercent", "DeformPercent", {"DeformPercent": np.asarray(w) * 100}, i)
    return dict(name=name, stop=stop, frames=n, fps=c.fps, curves=curves)
