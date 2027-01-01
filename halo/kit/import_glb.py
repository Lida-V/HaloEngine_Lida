# Copyright (c) 2026 Lida
"""自己完結GLB 2.0を現在の三角形から編集できる制作設計へ戻す。"""
from pathlib import Path
from .maps import read_maps, uv_name
import numpy as np

from ..core.coords import glb_to_world, R_GLB_WORLD
from .compression import open_glb
from .scene import array


def item(items, index, label):
    if type(index) is not int or not 0 <= index < len(items):
        raise ValueError(f"{label} の番号が不正です {index}")
    return items[index]


def unique(used, key, fallback):
    key = key if isinstance(key, str) and key.strip() else fallback
    name, suffix = key, 2
    while name in used:
        name = f"{key}_{suffix}"
        suffix += 1
    return name


def faces(g, p, n):
    ids = g.acc(p["indices"]) if "indices" in p else np.arange(n, dtype=np.uint32)[:, None]
    if ids.dtype.kind != "u" or ids.shape[1] != 1 or len(ids) < 3 or ids.max() >= n:
        raise ValueError("三角形の頂点番号が不正です")
    ids = ids.ravel().astype(np.int64)
    mode = p.get("mode", 4)
    if mode == 4 and len(ids) % 3 == 0:
        return ids.reshape(-1, 3)
    if mode not in (5, 6):
        raise ValueError("三角形・三角形ストリップ・ファンのみ対応しています")
    tri = np.stack([ids[:-2], ids[1:-1], ids[2:]], axis=1)
    if mode == 6:
        tri[:, 0] = ids[0]
    else:
        tri[1::2, :2] = tri[1::2, 1::-1]
    return tri[np.all(tri != np.roll(tri, 1, axis=1), axis=1)]


def material(g, index, palette, cache, notes):
    src = {} if index is None else item(g.j.get("materials", []), index, "材質")
    if index in cache:
        return cache[index]
    name = unique(palette, src.get("name"), f"material_{len(palette)}")
    pbr = src.get("pbrMetallicRoughness", {})
    color = array(pbr.get("baseColorFactor", [1]*4), (4,), name)
    data = dict(color=color[:3].tolist(), roughness=pbr.get("roughnessFactor", 1),
                metallic=pbr.get("metallicFactor", 1), double_sided=src.get("doubleSided", False))
    if color[3] != 1 or "alphaMode" in src:
        data.update(alpha=float(color[3]), alpha_mode=src.get("alphaMode", "OPAQUE"),
                    cutoff=src.get("alphaCutoff", .5))
    read_maps(g, src, pbr, data, notes, item)
    palette[name] = data
    cache[index] = name
    return name


def graph(g):
    nodes = g.j["nodes"]
    parents = {}
    for i, node in enumerate(nodes):
        for c in node.get("children", []):
            item(nodes, c, "子ノード")
            if c in parents:
                raise ValueError("1つのノードに複数の親があります")
            parents[c] = i
        if "matrix" in node:
            matrix = array(node["matrix"], (16,), "matrix")
            if not np.allclose(matrix[3::4], [0,0,0,1]) or set(node) & {"translation","rotation","scale"}:
                raise ValueError("ノードの行列が不正です")
        for k, size in (("translation",3), ("scale",3), ("rotation",4)):
            if k in node:
                values = array(node[k], (size,), k)
                if k == "rotation":
                    norm = np.linalg.norm(values)
                    if not np.isclose(norm, 1., atol=1e-4):
                        raise ValueError("ノードの回転が単位四元数ではありません")
                    node[k] = (values/norm).tolist()
    roots = [i for i in range(len(nodes)) if i not in parents]
    scenes = g.j.get("scenes",[])
    active = []
    if scenes:
        item(scenes,g.j.get("scene",0),"シーン")
        for scene in scenes:
            group = scene.get("nodes",[])
            if len(set(group))!=len(group):
                raise ValueError("シーンの先頭に重複があります")
            active.extend(group)
        active = list(dict.fromkeys(active))
    else:
        active = roots
    if any(i in parents for i in active):
        raise ValueError("シーンの先頭に子ノードがあります")
    seen = set()
    for i in active:
        node = item(nodes, i, "ノード")
        if i in seen:
            raise ValueError("ノードが重複しています")
        seen.add(i)
        active.extend(node.get("children", []))
    world, _ = g.globals()
    if not all(np.isfinite(m).all() for m in world):
        raise ValueError("ノード変換が有限ではありません")
    return world, parents, active


def rest_transform(node):
    if "matrix" not in node:
        return node.get("rotation"), node.get("scale")
    m = np.array(node["matrix"]).reshape(4,4).T[:3,:3]
    scale = np.linalg.norm(m, axis=0)
    if np.linalg.det(m) < 0:
        scale[0] *= -1
    if np.any(abs(scale) < 1e-12):
        raise ValueError("骨の行列がつぶれています")
    r = m / scale
    if not np.allclose(r.T @ r, np.eye(3), atol=1e-6):
        raise ValueError("せん断のある骨の行列には未対応です")
    return quaternion(r), scale


def quaternion(r):
    # 4 q q^T から最も大きい成分の列を選ぶ。180度の回転にも対応。
    qq = np.eye(4)
    qq[:3,:3] = r + r.T + np.eye(3)*(1-np.trace(r))
    qq[3,3] = 1+np.trace(r)
    qq[:3,3] = qq[3,:3] = [r[2,1]-r[1,2], r[0,2]-r[2,0], r[1,0]-r[0,1]]
    q = qq[:,np.argmax(qq.diagonal())]
    return q/np.linalg.norm(q)


def rig(g, world, parents, active, mesh_nodes, notes):
    """スキン共通の逆バインドと休止姿勢から制作座標の位置を決める。"""
    nodes = g.j["nodes"]
    used, bindings, slots, custom = set(), {}, {}, {}
    for i in mesh_nodes:
        if "skin" not in nodes[i]:
            continue
        skin = item(g.j.get("skins", []), nodes[i]["skin"], "スキン")
        joints = skin["joints"]
        if not joints or len(joints) != len(set(joints)):
            raise ValueError("骨の重複か空の骨格です")
        for j in joints:
            item(nodes, j, "骨")
            used.add(j)
        inv = np.tile(np.eye(4), (len(joints),1,1))
        if "inverseBindMatrices" in skin:
            data = g.acc(skin["inverseBindMatrices"])
            if data.shape != (len(joints),16):
                raise ValueError("逆バインド行列数が骨格と一致しません")
            inv = data.reshape(-1,4,4).transpose(0,2,1)
        basis = np.stack([world[j] for j in joints]) @ inv
        if not np.allclose(inv[:,3], [0,0,0,1]) or not np.isfinite(inv).all():
            raise ValueError("逆バインド行列が不正です")
        slots[i] = joints
        if np.allclose(basis, basis[0], atol=2e-7, rtol=1e-7):
            bindings[i] = basis[0]
        else:
            bindings[i] = np.eye(4)
            change = np.eye(4)
            change[:3,:3] = R_GLB_WORLD
            custom[i] = change @ inv @ change.T
    for a in g.j.get("animations", []):
        for c in a["channels"]:
            target = c["target"]
            if target["path"] in ("translation", "rotation", "scale"):
                if "matrix" in item(nodes, target["node"], "動作"):
                    raise ValueError("動作の対象ノードは行列をTRSに分けてください")
                used.add(target["node"])
            elif target["path"] != "weights":
                raise ValueError(f"動作 {target['path']} は未対応です")
    for i in list(used):
        while i in parents:
            i = parents[i]
            used.add(i)
    if used-set(active):
        raise ValueError("選択シーン外の骨または動作があります")
    rigid = {}
    for i in mesh_nodes:
        if i in bindings:
            continue
        k = i
        while k not in used and k in parents:
            k = parents[k]
        rigid[i] = k if k in used else None
    bones, mapping = {}, {}
    if used:
        extra = sum(i not in parents for i in used) != 1 or None in rigid.values()
        if extra:
            bones["root"] = dict(position=[0,0,0])
        for i in active:
            if i not in used:
                continue
            node = nodes[i]
            helper = None
            if "matrix" in node:
                basis = np.array(node["matrix"]).reshape(4,4).T[:3,:3]
                lengths = np.linalg.norm(basis, axis=0)
                if np.any(lengths < 1e-12):
                    raise ValueError("骨の行列がつぶれています")
                if not np.allclose((basis/lengths).T @ (basis/lengths),np.eye(3),atol=1e-6):
                    # 非標準入力を2つの正規TRSへ変換。反転は倍率側に寄せる。
                    u, d, vt = np.linalg.svd(basis)
                    if d.min() < 1e-12:
                        raise ValueError("骨の行列がつぶれています")
                    if np.linalg.det(u)<0:
                        u[:,2] *= -1
                        d[2] *= -1
                    if np.linalg.det(vt)<0:
                        vt[2] *= -1
                        d[2] *= -1
                    helper = unique(bones, f"shear_{i}", "shear")
                    q = quaternion(u)
                    bones[helper] = dict(position=glb_to_world(world[i][:3,3]).tolist(),
                                         rotation=[*glb_to_world(q[:3]).tolist(),float(q[3])],
                                         scale=(abs(R_GLB_WORLD) @ d).tolist())
                    if i in parents or extra:
                        bones[helper]["parent"] = mapping[parents[i]] if i in parents else "root"
                    rotation,scale = quaternion(vt),None
                    notes.add(f"せん断を補助骨 {helper} に分解しました")
            if helper is None:
                rotation, scale = rest_transform(node)
            name = unique(bones, node.get("name"), f"joint_{i}")
            mapping[i] = name
            bones[name] = dict(position=glb_to_world(world[i][:3,3]).tolist())
            if helper:
                bones[name]["parent"] = helper
            elif i in parents or extra:
                bones[name]["parent"] = mapping[parents[i]] if i in parents else "root"
            if rotation is not None:
                bones[name]["rotation"] = [*glb_to_world(rotation[:3]).tolist(), float(rotation[3])]
            if scale is not None:
                bones[name]["scale"] = (abs(R_GLB_WORLD) @ scale).tolist()
    return bones, mapping, bindings, slots, rigid, custom


def read_skin(g, attrs, joints, mapping, count):
    dense = {}
    for num in range(2):
        j, w = f"JOINTS_{num}", f"WEIGHTS_{num}"
        if num and not ({j,w} & attrs.keys()):
            continue
        indices, weights = g.acc(attrs[j]), g.acc(attrs[w])
        if (indices.shape != (count,4) or weights.shape != (count,4) or indices.dtype.kind != "u"
                or indices.max() >= len(joints) or not np.isfinite(weights).all() or (weights < 0).any()):
            raise ValueError("骨番号または頂点の重みが不正です")
        for slot in np.unique(indices[weights>0]):
            name = mapping[joints[slot]]
            if name not in dense:
                dense[name] = np.zeros(count)
            dense[name] += np.where(indices == slot, weights, 0).sum(1)
    if not dense:
        raise ValueError("骨の重みが空です")
    return {k:v.tolist() for k,v in dense.items()}

def mesh_parts(g, node_id, matrix, mesh, parts, palette, cache, notes, skin, mapping, rigid):
    node = g.j["nodes"][node_id]
    groups = {}
    for p in mesh["primitives"]:
        attrs = p["attributes"]
        if p.get("extensions"):
            raise ValueError("圧縮・拡張付きプリミティブは読み込めません")
        group = (tuple(sorted(attrs.items())), tuple(tuple(sorted(t.items())) for t in p.get("targets", [])))
        groups.setdefault(group, []).append(p)
    result = {}
    linear = matrix[:3,:3]
    determinant = np.linalg.det(linear)
    if abs(determinant) < 1e-18:
        raise ValueError("つぶれたノード変換です")
    for batch in groups.values():
        name = unique(parts, node.get("name") or mesh.get("name"), f"part_{node_id}")
        first = batch[0]
        attrs = first["attributes"]
        pos = g.acc(attrs["POSITION"]).astype(float)
        n = len(pos)
        if pos.shape != (n, 3) or not n:
            raise ValueError(f"{name} の位置が不正です")
        def attribute(key, dims):
            a = g.acc(attrs[key]).astype(float)
            if a.shape != (n, dims) or not np.isfinite(a).all():
                raise ValueError(f"{name} の {key} が不正です")
            return a
        part = dict(faces=[], materials=[], steps=[])
        for p in batch:
            tri = faces(g, p, n)
            if determinant < 0:
                tri = tri[:, [0,2,1]]
            part["faces"].extend(tri.tolist())
            slot = material(g, p.get("material"), palette, cache, notes)
            part["materials"].extend([slot]*len(tri))
        for k in attrs:
            if k.startswith("TEXCOORD_"):
                part[uv_name(int(k[9:]))] = attribute(k,2).tolist()
        if "NORMAL" in attrs:
            part["normals"] = glb_to_world(attribute("NORMAL", 3) @ np.linalg.inv(linear)).tolist()
        if "TANGENT" in attrs:
            tangent = attribute("TANGENT",4)
            part["tangents"] = np.column_stack([glb_to_world(tangent[:,:3]@linear.T),
                                                tangent[:,3]*np.sign(determinant)]).tolist()
        if "COLOR_0" in attrs:
            color = g.acc(attrs["COLOR_0"])
            if color.shape == (n,3):
                color = np.column_stack([color,np.ones(n)])
            if color.shape != (n,4):
                raise ValueError("頂点色はRGBまたはRGBAです")
            part["colors"] = color.tolist()
        extra = set(attrs)-{"POSITION","TEXCOORD_0","NORMAL","TANGENT","COLOR_0","JOINTS_0","WEIGHTS_0","JOINTS_1","WEIGHTS_1"}
        extra = {k for k in extra if not k.startswith("TEXCOORD_")}
        if extra:
            notes.add("保持しない頂点属性 " + ", ".join(sorted(extra)))
        if skin is not None:
            part["weights"] = read_skin(g, attrs, skin, mapping, n)
        elif mapping:
            part["bone"] = mapping.get(rigid, "root")
        targets = first.get("targets", [])
        keys = mesh.get("extras", {}).get("targetNames", [f"shape_{i}" for i in range(len(targets))])
        if len(keys) != len(targets) or len(set(keys)) != len(keys):
            raise ValueError("変形名の数または重複を確認してください")
        base = array(node.get("weights", mesh.get("weights", [0.]*len(keys))), (len(keys),), "weights")
        if np.any(base):
            notes.add("初期の変形量を頂点に焼き込み、係数を相対値に変更しました")
        for key, t, value in zip(keys, targets, base):
            for channel,field in (("NORMAL","normals"),("TANGENT","tangents")):
                if channel not in t:
                    continue
                delta = g.acc(t[channel]).astype(float)
                if field not in part or delta.shape!=pos.shape or not np.isfinite(delta).all():
                    raise ValueError(f"{key} の{channel}と元の属性が一致しません")
                delta = glb_to_world(delta@(linear.T if channel=="TANGENT" else np.linalg.inv(linear)))
                normals = np.array(part[field])
                normals[:,:3] += value*delta
                part[field] = normals.tolist()
                part.setdefault("morph_"+field,{})[key] = delta.tolist()
            d = g.acc(t["POSITION"]).astype(float) if "POSITION" in t else np.zeros_like(pos)
            if d.shape != pos.shape:
                raise ValueError("変形キーの頂点数が合いません")
            pos += value*d
            part.setdefault("morphs", {})[key] = glb_to_world(d @ linear.T).tolist()
        part["vertices"] = glb_to_world(pos @ linear.T+matrix[:3,3]).tolist()
        parts[name] = part
        result[name] = (keys, base)
    return result


def resample(times, values, at, rotation):
    if rotation:
        norm = np.linalg.norm(values, axis=1, keepdims=True)
        if (norm < 1e-12).any():
            raise ValueError("動作に長さ0の回転があります")
        values = values/norm
        for i in range(1,len(values)):
            if values[i-1] @ values[i] < 0:
                values[i] *= -1
    if len(times) == 1:
        return np.repeat(values, len(at), axis=0)
    idx = np.clip(np.searchsorted(times, at), 1, len(times)-1)
    a,b = values[idx-1], values[idx]
    u = np.clip((at-times[idx-1])/(times[idx]-times[idx-1]), 0, 1)[:,None]
    out = a*(1-u)+b*u
    if rotation:
        angle = np.arccos(np.clip((a*b).sum(1, keepdims=True), -1., 1.))
        out = np.where(angle < 1e-5, out, a*np.sin((1-u)*angle)+b*np.sin(u*angle))
        out /= np.linalg.norm(out, axis=1, keepdims=True)
    return out


def clips(g, mapping, meshes):
    result = {}
    for a in g.j.get("animations", []):
        name = unique(result, a.get("name"), f"clip_{len(result)}")
        tracks = {}
        for c in a["channels"]:
            s = item(a["samplers"], c["sampler"], "動作サンプラー")
            mode = s.get("interpolation", "LINEAR")
            index, path = c["target"]["node"], c["target"]["path"]
            item(g.j["nodes"], index, "動作ノード")
            if (index,path) in tracks:
                raise ValueError("動作チャンネルが重複しています")
            clock = g.acc(s["input"])
            if clock.shape[1] != 1 or clock.dtype.kind != "f":
                raise ValueError("動作の時刻には実数の列が必要です")
            t = clock.ravel().astype(float)
            if not len(t) or not np.isfinite(t).all() or t[0] < 0 or (np.diff(t) <= 0).any():
                raise ValueError("動作時刻が不正です")
            v = g.acc(s["output"]).astype(float)
            if not np.isfinite(v).all():
                raise ValueError("動作値が有限ではありません")
            tracks[index,path] = (t,v,mode)
        if not tracks:
            raise ValueError("動作のチャンネルがありません")
        if any(mode != "LINEAR" or path == "scale" for (_,path), (_,_,mode) in tracks.items()):
            from .tracks import read_tracks
            result[name] = read_tracks(g, tracks, mapping, meshes)
            continue
        times = np.unique(np.concatenate([t for t,v,mode in tracks.values()]))
        clip = dict(times=times.tolist(), rotations={}, translations={}, morphs={})
        for (i,path), (t,v,mode) in tracks.items():
            v = v.reshape(len(t), -1)
            q = resample(t, v, times, path == "rotation")
            if path == "weights":
                for part, (keys, base) in meshes[i].items():
                    if q.shape[1] != len(keys):
                        raise ValueError("動作の変形数が不一致です")
                    clip["morphs"][part] = {key:(q[:,j]-base[j]).tolist() for j,key in enumerate(keys)}
            elif path == "translation" and q.shape[1] == 3:
                delta = q - g.j["nodes"][i].get("translation", [0,0,0])
                clip["translations"][mapping[i]] = glb_to_world(delta).tolist()
            elif path == "rotation" and q.shape[1] == 4:
                q[:,:3] = glb_to_world(q[:,:3])
                clip["rotations"][mapping[i]] = q.tolist()
            else:
                raise ValueError("動作の配列が不正です")
        result[name] = clip
    return result


def load_glb(path):
    """全シーンを共有部品とカメラの設計へ戻す。"""
    from .exchange import SUPPORTED,read_layout,restore_camera_parents
    g = open_glb(path)
    g.folder, g.image_cache = Path(path).resolve().parent, {}
    try:
        if g.j["asset"]["version"] != "2.0" or set(g.j.get("extensionsRequired",[]))-SUPPORTED:
            raise ValueError("対応する拡張のみのGLB 2.0を指定してください")
        if len(g.j["buffers"]) != 1 or "uri" in g.j["buffers"][0]:
            raise ValueError("単一の内蔵バッファが必要です")
        world, parents, active = graph(g)
        restore_camera_parents(g,parents,active)
        mesh_nodes = sorted(i for i in active if "mesh" in g.j["nodes"][i])
        notes = set()
        bones, mapping, bindings, joints, rigid, custom = rig(g, world, parents, active, mesh_nodes, notes)
        parts, palette, cache, meshes = {}, {}, {}, {}
        if any(n.get("extensions") for n in g.j["nodes"]):
            notes.add("ノード拡張は保持しません")
        for i in mesh_nodes:
            mesh = item(g.j["meshes"], g.j["nodes"][i]["mesh"], "網目")
            meshes[i] = mesh_parts(g, i, bindings.get(i,world[i]), mesh, parts, palette,
                                   cache, notes, joints.get(i), mapping, rigid.get(i))
            if i in custom:
                for name in meshes[i]:
                    parts[name]["inverse_binds"] = {mapping[j]:m.tolist() for j,m in zip(joints[i], custom[i])}
        if not parts:
            raise ValueError("シーンに編集できる面がありません")
        anim = clips(g, mapping, meshes)
        return dict(parts=parts, palette=palette, bones=bones, clips=anim,
                    **read_layout(g,world,parents,active,meshes,mapping)), sorted(notes)
    except (KeyError, IndexError, TypeError, AttributeError, RecursionError, np.linalg.LinAlgError) as exc:
        raise ValueError(f"GLBの構造または参照が不正です {exc}") from exc
