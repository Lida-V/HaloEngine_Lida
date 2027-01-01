# Copyright (c) 2026 Lida
"""MC37。相対バッファの内蔵化とシーン・カメラの所属。"""
import base64
import json
from pathlib import Path
import struct
from urllib.parse import unquote, urlsplit

import numpy as np

from ..core.coords import R_GLB_WORLD
from ..core.glb import Writer

TRANSFORM = "KHR_texture_transform"
UNLIT = "KHR_materials_unlit"
STRENGTH = "KHR_materials_emissive_strength"
IOR = "KHR_materials_ior"
SUPPORTED = {TRANSFORM,UNLIT,STRENGTH,IOR}
BASIS = np.eye(4)
BASIS[:3,:3] = R_GLB_WORLD


def local_file(folder,uri):
    link = urlsplit(uri)
    name = unquote(link.path,errors="strict")
    if (link.scheme or link.netloc or link.query or link.fragment or not name or name.startswith("/")
            or "\\" in name or ":" in name or ".." in name.split("/") or any(ord(c)<32 for c in name)):
        raise ValueError("外部バッファは同じフォルダ内の相対パスで指定してください")
    file = (folder/name).resolve()
    if not file.is_relative_to(folder.resolve()) or not file.is_file():
        raise ValueError("外部バッファの参照先が不正です")
    return file


def internalize(path,out):
    from .compression import header,integer,LIMIT,MESH,KHR
    path = Path(path)
    chunks = []
    with path.open("rb") as f:
        if path.suffix.lower()==".gltf":
            j = json.load(f)
        else:
            j,total = header(f)
        buffers = j["buffers"]
        w = Writer()
        for i,b in enumerate(buffers):
            length = integer(b["byteLength"],1)
            if length+w.b.tell()>LIMIT:
                raise ValueError("バッファの合計が256 MiBを超えます")
            if "uri" not in b:
                if i or path.suffix.lower()==".gltf":
                    chunks.append(None)  # meshoptの仮想バッファ
                    continue
                size,kind = struct.unpack("<II",f.read(8))
                if kind!=0x004E4942 or not length<=size<=length+3 or f.tell()+size>total:
                    raise ValueError("BINの範囲が不正です")
                data = f.read(length)
            elif b["uri"].startswith(("data:application/octet-stream;base64,","data:application/gltf-buffer;base64,")):
                data = base64.b64decode(b["uri"].split(",",1)[1],validate=True)
            else:
                file = local_file(path.parent,b["uri"])
                with file.open("rb") as src:
                    data = src.read(length)
            if len(data)!=length:
                raise ValueError("外部バッファの長さが一致しません")
            w.b.write(bytes(-w.b.tell()%4))
            chunks.append(w.b.tell())
            w.b.write(data)
    virtual = []
    def remap(view,compressed=False):
        i = integer(view["buffer"])
        offset = integer(view.get("byteOffset",0))
        if offset+integer(view["byteLength"],1)>buffers[i]["byteLength"]:
            raise ValueError("外部バッファの範囲外です")
        if chunks[i] is None:
            if not compressed:
                raise ValueError("参照先のバッファがありません")
            if i not in virtual:
                virtual.append(i)
            view["buffer"] = 1+virtual.index(i)
        else:
            view.update(buffer=0,byteOffset=offset+chunks[i])
    for v in j["bufferViews"]:
        ex = v.get("extensions",{})
        remap(v, bool({MESH,KHR}&ex.keys()))
        for key in (MESH,KHR):
            if key in ex:
                remap(ex[key])
    j["buffers"] = [{}]+[buffers[i] for i in virtual]
    w.j = j
    w.save(out)


def restore_camera_parents(g,parents,active):
    """シーン専用の枝を再読込で骨に増やさない。外部で姿勢やキーを変えた枝は残す。"""
    j = g.j
    nodes = j["nodes"]
    joints = {i for s in j.get("skins",[]) for i in s["joints"]}
    tracks = {}
    for a,anim in enumerate(j.get("animations",[])):
        for c in anim["channels"]:
            target = c["target"]
            tracks.setdefault(target["node"],[]).append((a,c["sampler"],target["path"]))
    copies = set()
    for i in active:
        node = nodes[i]
        if "camera" not in node or not isinstance(node.get("extras"),dict):
            continue
        source = node["extras"].get("haloCameraParent")
        if type(source)!=int or source not in joints or i in tracks:
            continue
        child,orig = i,source
        branch = set()
        while child in parents and orig is not None:
            k = parents[child]
            if (k in joints or nodes[k].get("children")!=[child] or set(nodes[k])-{
                    "name","children","translation","rotation","scale"} or
                    any(nodes[k].get(key)!=nodes[orig].get(key) for key in ("translation","rotation","scale")) or
                    tracks.get(k)!=tracks.get(orig)):
                break
            branch.add(k)
            child,orig = k,parents.get(orig)
        if branch and child not in parents and orig is None:
            copies.update(branch)
            parents[i] = source
    if copies:
        for anim in j.get("animations",[]):
            anim["channels"] = [c for c in anim["channels"] if c["target"]["node"] not in copies]


def read_layout(g,world,parents,active,meshes,mapping):
    from .import_glb import item,unique
    j = g.j
    if len(j.get("scenes",[]))<=1 and not j.get("cameras") and not (j.get("scenes") or [{}])[0].get("name"):
        return {}
    cameras,instances = {},{}
    for i in active:
        n = j["nodes"][i]
        if "camera" not in n:
            continue
        desc = item(j["cameras"],n["camera"],"カメラ")
        key = unique(cameras,n.get("name") or desc.get("name"),f"camera_{i}")
        instances[i] = key
        camera = dict(lens=desc)
        root = i
        while root not in mapping and root in parents:
            root = parents[root]
        matrix = world[i]
        if root in mapping:
            camera["bone"] = mapping[root]
            matrix = np.linalg.solve(world[root],matrix)
        camera["matrix"] = (BASIS@matrix@BASIS.T).tolist()
        cameras[key] = camera
    scenes = []
    for s in j.get("scenes") or [dict(nodes=[i for i in active if i not in parents])]:
        nodes = list(s.get("nodes",[]))
        for i in nodes:
            nodes.extend(j["nodes"][i].get("children",[]))
        row = dict(parts=[key for i in nodes for key in meshes.get(i,{})],
                   cameras=[instances[i] for i in nodes if i in instances])
        if "name" in s:
            row["name"] = s["name"]
        scenes.append(row)
    return dict(scenes=scenes,scene=j.get("scene",0),cameras=cameras)


def write_layout(w,spec,nodes,bones):
    from .scene import array,number,fields,names
    if not any(k in spec for k in ("scenes","scene","cameras")):
        return
    cams = {}
    for key,cam in names(spec.get("cameras",{}),"cameras").items():
        fields(cam,"lens matrix bone",key)
        lens = cam.get("lens")
        if not isinstance(lens,dict):
            raise ValueError("カメラには lens が必要です")
        typ = lens.get("type")
        if typ not in ("perspective","orthographic"):
            raise ValueError("カメラの投影方式を確認してください")
        props = lens.get(typ)
        if not isinstance(props,dict):
            raise ValueError("カメラの投影設定がありません")
        required = ("znear","yfov") if typ=="perspective" else ("znear","zfar","xmag","ymag")
        if not all(number(props.get(k)) for k in required) or props["znear"]<0:
            raise ValueError("カメラの投影範囲が不正です")
        if typ=="perspective" and (not 0<props["yfov"]<np.pi or props["znear"]<=0
                                   or not number(props.get("aspectRatio",1)) or props.get("aspectRatio",1)<=0):
            raise ValueError("画角・縦横比を確認してください")
        if typ=="orthographic" and min(props["xmag"],props["ymag"])<=0:
            raise ValueError("平行投影の倍率を確認してください")
        if "zfar" in props and (not number(props["zfar"]) or props["zfar"]<=props["znear"]):
            raise ValueError("カメラの遠端を確認してください")
        m = array(cam.get("matrix"),(4,4),key)
        if not np.allclose(m[3],[0,0,0,1]) or abs(np.linalg.det(m))<1e-12:
            raise ValueError("カメラの姿勢が不正です")
        i = len(w.j["nodes"])
        cams[key] = i
        pool = w.j.setdefault("cameras",[])
        w.j["nodes"].append(dict(name=key,camera=len(pool),matrix=(BASIS.T@m@BASIS).T.ravel().tolist()))
        pool.append(lens)
        if "bone" in cam:
            if not isinstance(cam["bone"],str) or cam["bone"] not in bones:
                raise ValueError("カメラの親骨がありません")
    rows = spec.get("scenes",[dict(parts=list(nodes),cameras=list(cams))])
    default = spec.get("scene",0)
    if not isinstance(rows,list) or type(default)!=int or not 0<=default<len(rows):
        raise ValueError("既定シーンが範囲外です")
    roots = [i for i in w.j["scenes"][0]["nodes"] if i in bones.values()]
    scenes = []
    for row in rows:
        fields(row,"name parts cameras","シーン")
        parts,cameras = row.get("parts",[]),row.get("cameras",[])
        for values,pool in ((parts,nodes),(cameras,cams)):
            if (not isinstance(values,list) or not all(isinstance(k,str) and k in pool for k in values)
                    or len(set(values))!=len(values)):
                raise ValueError("シーンの部品かカメラが不正です")
        ids = roots+[nodes[key][0] for key in parts]

        out = dict(nodes=ids)
        if "name" in row:
            if not isinstance(row["name"],str):
                raise ValueError("シーンの名前は文字列で指定してください")
            out["name"] = row["name"]
        scenes.append(out)
    for key,i in cams.items():
        selected = [s for s,row in zip(scenes,rows) if key in row.get("cameras",[])]
        if not selected:
            raise ValueError(f"カメラ {key} の所属シーンがありません")
        bone = spec["cameras"][key].get("bone")
        if bone and len(selected)==len(rows):
            w.j["nodes"][bones[bone]].setdefault("children",[]).append(i)
            continue
        # 共有骨に直接付けると非選択のシーンにもカメラが現れる。
        # 指定したシーンにだけ親までの変換列と同じ動作を持つ枝を作る。
        if bone:
            w.j["nodes"][i]["extras"] = dict(haloCameraParent=bones[bone])
        while bone:
            source = bones[bone]
            node = w.j["nodes"][source]
            child = i
            i = len(w.j["nodes"])
            w.j["nodes"].append(dict(node,children=[child],name=key+" / "+bone))
            for anim in w.j.get("animations",[]):
                extra = [dict(c,target=dict(c["target"],node=i)) for c in anim["channels"]
                         if c["target"]["node"]==source]
                anim["channels"].extend(extra)
            bone = spec["bones"][bone].get("parent")
        for s in selected:
            s["nodes"].append(i)
    w.j.update(scenes=scenes,scene=default)
