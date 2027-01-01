# Copyright (c) 2026 Lida
"""制作設計 → 共通のSurfaceとHistory → 材質・骨・変形付きGLB。"""
import base64
from io import BytesIO
import math
from pathlib import Path

import numpy as np

from ..core.coords import world_to_glb, R_WORLD_GLB
from ..core.glb import Glb, Writer
from .maps import channels, uv_name, write_maps
from ..modeling import skin_weights
from ..modeling.weights import MIN_WEIGHT
from ..modelkit import evaluate, geometry


class CheckedWriter(Writer):
    def __init__(self):
        super().__init__()
        self.arrays = []
        self.images = []

    def acc(self, a, *args, **kwargs):
        if not np.isfinite(a).all():
            raise ValueError("GLBの数値が有限ではありません")
        self.arrays.append(a)
        return super().acc(a, *args, **kwargs)

    def save_checked(self, path):
        self.save(path)
        back = Glb(path)
        if back.j != {k: v for k, v in self.j.items() if v != []}:
            raise ValueError("GLBの構成が一致しません")
        for i, a in enumerate(self.arrays):
            if not np.array_equal(back.acc(i).reshape(a.shape), a):
                raise ValueError(f"GLBの配列 {i} が一致しません")
        for i, raw in enumerate(self.images):
            if back.image(i) != raw:
                raise ValueError(f"GLBの画像 {i} が一致しません")


def fields(data, allowed, what):
    if not isinstance(data, dict) or set(data)-set(allowed.split()):
        raise ValueError(f"{what} は {allowed} だけを持つオブジェクトです")


def names(data, what):
    if not isinstance(data, dict) or any(not k.strip() for k in data):
        raise ValueError(f"{what} は空でない名前をキーにしてください")
    return data


def number(v):
    return type(v) in (int, float) and math.isfinite(v)


def array(values, shape, what):
    if not isinstance(values, list):
        raise ValueError(f"{what} は配列です")
    a = np.asarray(values, dtype=object)
    if a.shape != shape or not all(map(number, a.flat)):
        raise ValueError(f"{what} は {shape} の有限な数値です")
    return a.astype(float)


def texture(ref, folder):
    from PIL import Image
    if not isinstance(ref, str) or not ref:
        raise ValueError("texture は画像の相対パスまたはデータURIです")
    if ref.startswith("data:"):
        header, _, encoded = ref.partition(",")
        if header not in ("data:image/png;base64", "data:image/jpeg;base64"):
            raise ValueError("PNGかJPEGのデータURIを指定してください")
        raw = base64.b64decode(encoded, validate=True)
    else:
        path = (folder/ref).resolve()
        if Path(ref).is_absolute() or not path.is_relative_to(folder.resolve()):
            raise ValueError("画像は設計フォルダ内を指定してください")
        raw = path.read_bytes()
    with Image.open(BytesIO(raw), formats=["PNG", "JPEG"]) as image:
        image.load()
        return raw, Image.MIME[image.format]


def palette(w, materials, folder):
    cache = {}
    for name, m in names(materials, "palette").items():
        fields(m, "color roughness metallic texture maps emissive double_sided alpha alpha_mode cutoff extensions", name)
        rgb = array(m.get("color", [1, 1, 1]), (3,), name)
        rough, metal = m.get("roughness", .7), m.get("metallic", 0.)
        if not all(number(x) and 0 <= x <= 1 for x in [*rgb.tolist(), rough, metal]):
            raise ValueError(f"{name} の色・粗さ・金属度は0〜1です")
        both = m.get("double_sided", False)
        if type(both) is not bool:
            raise ValueError("double_sided は真偽値です")
        alpha, mode, cutoff = m.get("alpha", 1.), m.get("alpha_mode", "OPAQUE"), m.get("cutoff", .5)
        if (not number(alpha) or not 0 <= alpha <= 1 or mode not in ("OPAQUE", "BLEND", "MASK")
                or not number(cutoff) or cutoff < 0):
            raise ValueError(f"{name} の透明度・合成方法・しきい値が不正です")
        pbr = dict(baseColorFactor=[*rgb.tolist(), alpha], roughnessFactor=rough, metallicFactor=metal)
        material = dict(name=name, pbrMetallicRoughness=pbr, doubleSided=both)
        write_maps(w, m, folder, cache, material)
        w.j["materials"].append(material)
        if mode != "OPAQUE":
            w.j["materials"][-1]["alphaMode"] = mode
        if mode == "MASK":
            w.j["materials"][-1]["alphaCutoff"] = cutoff
    if not materials:
        raise ValueError("palette に材質が必要です")
    return {name: i for i, name in enumerate(materials)}


def skeleton(w, bones):
    """関節位置は世界座標、休止時の回転は親に対するxyzw。"""
    lookup, points = {}, {}
    names(bones, "bones")
    if len(bones) > 65535:
        raise ValueError("骨が多すぎます")
    for name, bone in bones.items():
        fields(bone, "position parent rotation scale", name)
        points[name] = world_to_glb(array(bone.get("position"), (3,), name))
        if bone.get("parent") is not None and bone["parent"] not in bones:
            raise ValueError(f"{name} の親骨がありません")
    # JSONの記載順に関係なく、親が子より前になるように登録する。
    waiting = list(bones)
    while waiting:
        ready = [n for n in waiting if bones[n].get("parent") is None or bones[n]["parent"] in lookup]
        if not ready:
            raise ValueError("親骨の指定が循環しています")
        for name in ready:
            parent = bones[name].get("parent")
            delta = points[name].copy()
            lookup[name] = len(lookup)
            if parent is None:
                w.j["scenes"][0]["nodes"].append(lookup[name])
            else:
                delta -= points[parent]
                w.j["nodes"][lookup[parent]].setdefault("children", []).append(lookup[name])
            w.j["nodes"].append(dict(name=name, translation=delta.tolist()))
            if "scale" in bones[name]:
                scale = array(bones[name]["scale"], (3,), name)
                if np.any(abs(scale) < 1e-12):
                    raise ValueError(f"{name} の休止時の拡縮がゼロです")
                w.j["nodes"][-1]["scale"] = (abs(R_WORLD_GLB) @ scale).tolist()
            if "rotation" in bones[name]:
                q = array(bones[name]["rotation"], (4,), name)
                norm = np.linalg.norm(q)
                if norm < 1e-12 or not np.isfinite(norm):
                    raise ValueError(f"{name} の休止回転が不正です")
                q /= norm
                q[:3] = world_to_glb(q[:3])
                w.j["nodes"][-1]["rotation"] = q.tolist()
            waiting.remove(name)
    if lookup:
        if len(w.j["scenes"][0]["nodes"]) != 1:
            raise ValueError("共有骨格の根は1本にしてください")
        world, parents = Glb.globals(w)
        for name, i in lookup.items():
            if i in parents:
                local = np.linalg.solve(world[parents[i]][:3, :3], points[name]-points[bones[name]["parent"]])
                w.j["nodes"][i]["translation"] = local.tolist()
            world[i][:3, 3] = points[name]
        inv = np.linalg.inv(np.stack(world)).transpose(0, 2, 1)
        acc = w.acc(inv.astype("f4").reshape(-1, 16), "MAT4")
        w.j["skins"] = [dict(joints=list(lookup.values()), skeleton=0, inverseBindMatrices=acc)]
    return lookup


def skin_index(w, bones, custom):
    if not custom:
        return 0
    if set(names(custom, "inverse_binds"))-bones.keys():
        raise ValueError("逆バインド行列に未知の骨があります")
    base = w.j["skins"][0]
    data = w.arrays[base["inverseBindMatrices"]].copy()
    change = np.eye(4)
    change[:3,:3] = R_WORLD_GLB
    for name, values in custom.items():
        m = array(values, (4,4), name)
        if not np.allclose(m[3], [0,0,0,1]):
            raise ValueError("逆バインド行列の最終行が不正です")
        data[bones[name]] = (change @ m @ change.T).T.ravel()
    for i, skin in enumerate(w.j["skins"]):
        if np.array_equal(data, w.arrays[skin["inverseBindMatrices"]]):
            return i
    w.j["skins"].append(dict(base, inverseBindMatrices=w.acc(data, "MAT4")))
    return len(w.j["skins"])-1


def part(w, name, p, spec, slots, bones, target, cursor):
    fields(p, "vertices faces materials uv uv1 uv2 uv3 uv4 uv5 uv6 uv7 weld weights bone morphs steps cursor normals tangents morph_normals morph_tangents colors inverse_binds", name)
    v = p.get("vertices")
    if not isinstance(v, list) or not v:
        raise ValueError("頂点が必要です")
    n = len(v)
    mats = p.get("materials")
    if not isinstance(mats, list) or any(m not in slots for m in mats):
        raise ValueError("materials は各面の材質名です")
    attrs = {}
    if "normals" in p:
        attrs["normal"] = array(p["normals"], (n, 3), "normals")
    if "tangents" in p:
        tangent = array(p["tangents"],(n,4),"tangents")
        if "normal" not in attrs or not np.all(abs(tangent[:,3])==1):
            raise ValueError("接線には法線と±1の向きが必要です")
        attrs["tangent"] = tangent
    if "colors" in p:
        attrs["color"] = array(p["colors"], (n, 4), "colors")
        if ((attrs["color"] < 0) | (attrs["color"] > 1)).any():
            raise ValueError("頂点色は0〜1のRGBAです")
    for i in range(8):
        key = uv_name(i)
        if key in p:
            if i and uv_name(i-1) not in p:
                raise ValueError("UVは0から連番で指定してください")
            attrs[key] = array(p[key],(n,2),key)
    for mat in set(mats):
        for channel,ref in channels(spec["palette"][mat]):
            key = uv_name(ref.get("transform",{}).get("texCoord",ref.get("uv",0)))
            if key not in attrs:
                raise ValueError(f"{mat} の {channel} 画像には {key} が必要です")
    weld = p.get("weld")
    if weld is not None and (not isinstance(weld, list) or len(weld) != n or
                             any(type(i) is not int or i < 0 for i in weld)):
        raise ValueError("weld は頂点数ぶんの非負の整数です")
    deform = []
    if "bone" in p:
        if p["bone"] not in bones or "weights" in p:
            raise ValueError("固定する骨名を確認してください。weightsとの併用はできません")
        weights = {p["bone"]: [1]*n}
    else:
        weights = names(p.get("weights", {}), "weights")
    if bool(bones) != bool(weights) or set(weights)-bones.keys():
        raise ValueError("共有骨格と対応するboneまたはweightsが必要です")
    if weights:
        skin = np.column_stack([array(vs, (n,), k) for k, vs in weights.items()])
        total = skin.sum(1, keepdims=True)
        if (skin < 0).any() or (total <= 0).any():
            raise ValueError("骨の重みは非負、各頂点の合計は正にしてください")
        deform.append(skin/total)
    keys = names(p.get("morphs", {}), "morphs")
    deform.extend(array(d, (n, 3), k) for k, d in keys.items())
    vectors = {}
    for field in ("normal","tangent"):
        deltas = names(p.get("morph_"+field+"s",{}),field)
        if set(deltas)-keys.keys() or deltas and field not in attrs:
            raise ValueError("変形キーと法線・接線の名前を確認してください")
        for key,d in deltas.items():
            tag = f"{field}_{len(vectors)}"
            attrs[tag] = array(d,(n,3),tag)
            vectors[key,field] = tag
    steps = p.get("steps", [])
    if not isinstance(steps, list):
        raise ValueError("steps は配列です")
    at = p.get("cursor", len(steps)) if cursor is None else min(cursor, len(steps))
    base = dict(vertices=v, faces=p.get("faces"), materials=[slots[m] for m in mats],
                palette=[s.get("color", [1, 1, 1]) for s in spec["palette"].values()], steps=steps)
    shape, colors, info = evaluate(base, target, at, weld=weld, attributes=attrs,
                                   deformation=np.column_stack(deform) if deform else None)
    attributes, targets = {}, []
    for i in range(8):
        key = uv_name(i)
        if key in attrs:
            attributes[f"TEXCOORD_{i}"] = w.acc(shape.data[key].astype("f4"), "VEC2", 34962)
    if "normal" in attrs:
        normals = world_to_glb(shape.data["normal"])
        lengths = np.linalg.norm(normals, axis=1, keepdims=True)
        if (lengths < 1e-12).any():
            raise ValueError("長さ0の頂点法線です。法線を削除するか修正してください")
        attributes["NORMAL"] = w.acc((normals/lengths).astype("f4"), "VEC3", 34962)
    if "tangent" in attrs:
        t = shape.data["tangent"]
        tan = world_to_glb(t[:,:3])
        tl = np.linalg.norm(tan,axis=1,keepdims=True)
        if (tl<1e-12).any() or (abs(t[:,3])<1e-8).any():
            raise ValueError("接線の長さか向きがゼロです")
        attributes["TANGENT"] = w.acc(np.column_stack([tan/tl,np.sign(t[:,3])]).astype("f4"),"VEC4",34962)
    if "color" in attrs:
        attributes["COLOR_0"] = w.acc(shape.data["color"].astype("f4"), "VEC4", 34962)
    if weights:
        columns = {k: shape.values[:, i+3] for i, k in enumerate(weights)}
        joints, vals = skin_weights(columns, bones, len(shape.values))
        if not np.allclose(vals.sum(1), 1):
            raise ValueError("GLBの4本の重みが空になります")
        attributes["JOINTS_0"] = w.acc(joints.astype("u2"), "VEC4", 34962)
        attributes["WEIGHTS_0"] = w.acc(vals.astype("f4"), "VEC4", 34962)
        top = np.sort(shape.values[:, 3:3+len(weights)], axis=1)[:, -4:]
        info["max_dropped_weight"] = float(np.maximum(0, 1-np.where(top >= MIN_WEIGHT, top, 0).sum(1)).max())
    for i,key in enumerate(keys):
        col = 3+len(weights)+3*i
        delta = world_to_glb(shape.values[:, col:col+3])
        targets.append(dict(POSITION=w.acc(delta.astype("f4"), "VEC3", 34962, mm=True)))
        for field in ("normal","tangent"):
            if (key,field) in vectors:
                d = world_to_glb(shape.data[vectors[key,field]])/(lengths if field=="normal" else tl)
                targets[-1][field.upper()] = w.acc(d.astype("f4"),"VEC3",34962)
    primitives, report = geometry(w, shape, colors, attributes, targets)
    mesh = dict(name=name, primitives=primitives)
    if keys:
        mesh.update(weights=[0.]*len(keys), extras=dict(targetNames=list(keys)))
    node = dict(name=name, mesh=len(w.j["meshes"]))
    if weights:
        node["skin"] = skin_index(w, bones, p.get("inverse_binds", {}))
    elif "inverse_binds" in p:
        raise ValueError("逆バインドには骨が必要です")
    w.j["scenes"][0]["nodes"].append(len(w.j["nodes"]))
    w.j["nodes"].append(node)
    w.j["meshes"].append(mesh)
    return dict(info, **report, morphs=list(keys), uv="uv" in attrs)


def animation(w, name, clip, bones, parts):
    if "tracks" in clip:
        from .tracks import write_tracks
        return write_tracks(w, name, clip, bones, parts)
    fields(clip, "times rotations translations morphs", name)
    times = clip.get("times")
    if not isinstance(times, list) or not times:
        raise ValueError(f"{name} に時刻が必要です")
    n = len(times)
    t = array(times, (n,), "times").astype("f4")
    if t[0] < 0 or not (np.diff(t) > 0).all():
        raise ValueError("時刻は単精度で非負の昇順にしてください")
    clock = w.acc(t, "SCALAR", mm=True)
    channels, samplers = [], []

    def track(node, path, values, kind):
        out = w.acc(values.astype("f4"), kind)
        channels.append(dict(sampler=len(samplers), target=dict(node=node, path=path)))
        samplers.append(dict(input=clock, output=out, interpolation="LINEAR"))

    rotations = names(clip.get("rotations", {}), "rotations")
    translations = names(clip.get("translations", {}), "translations")
    morphs = names(clip.get("morphs", {}), "morphs")
    if (set(rotations) | set(translations))-bones.keys() or set(morphs)-parts.keys():
        raise ValueError(f"{name} に未登録の骨か部品があります")
    for bone, i in bones.items():
        q = np.tile(w.j["nodes"][i].get("rotation", [0., 0., 0., 1.]), (n, 1))
        if bone in rotations:
            q = array(rotations[bone], (n, 4), bone)
            norm = np.linalg.norm(q, axis=1, keepdims=True)
            if (norm < 1e-12).any():
                raise ValueError("長さ0の四元数です")
            q /= norm
            q[:, :3] = world_to_glb(q[:, :3])
            for j in range(1, n):
                if q[j-1] @ q[j] < 0:
                    q[j] *= -1
        track(i, "rotation", q, "VEC4")
        if bone in translations:
            d = world_to_glb(array(translations[bone], (n, 3), bone))
            track(i, "translation", d + w.j["nodes"][i]["translation"], "VEC3")
    for part_name, data in morphs.items():
        node, keys = parts[part_name]
        if not keys or set(names(data, part_name))-set(keys):
            raise ValueError(f"{part_name} の変形名が不正です")
        values = np.column_stack([array(data.get(k, [0]*n), (n,), k) for k in keys])
        track(node, "weights", values.ravel(), "SCALAR")
    if not channels:
        raise ValueError("動作のチャンネルがありません")
    w.j.setdefault("animations", []).append(dict(name=name, channels=channels, samplers=samplers))


def write(spec, folder, path, target="film", cursor=None):
    fields(spec, "parts palette bones clips scene scenes cameras", "設計")
    parts = names(spec.get("parts"), "parts")
    if not parts:
        raise ValueError("部品が必要です")
    w = CheckedWriter()
    slots = palette(w, spec.get("palette"), folder)
    bones = skeleton(w, spec.get("bones", {}))
    reports, nodes = {}, {}
    for name, p in parts.items():
        try:
            reports[name] = part(w, name, p, spec, slots, bones, target, cursor)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{name}: {exc}") from exc
        nodes[name] = len(w.j["nodes"])-1, reports[name]["morphs"]
    if cursor is not None and cursor > max(len(p.get("steps", [])) for p in parts.values()):
        raise ValueError("履歴の位置が範囲外です")
    clips = names(spec.get("clips", {}), "clips")
    for name, clip in clips.items():
        animation(w, name, clip, bones, nodes)
    from .exchange import write_layout
    write_layout(w,spec,nodes,bones)
    w.save_checked(path)
    totals = {k: sum(r[k] for r in reports.values()) for k in ("vertices", "faces", "triangles")}
    return dict(target=target, parts=reports, part_count=len(parts), bones=list(bones),
                clips=list(clips), textures=len(w.images), roundtrip=True, **totals,
                max_error_mm=max(r["max_error_mm"] for r in reports.values()))
