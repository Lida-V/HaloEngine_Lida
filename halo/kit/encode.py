# Copyright (c) 2026 Lida
"""単体版が検査済みのGLBを圧縮し、復号した配列と面順を照合。"""
import ctypes as ct
from pathlib import Path
import numpy as np

from ..core.glb import Glb, Writer
from .compression import MESH, KHR, DRACO, meshopt, draco, open_glb

FORMATS = {"meshopt":MESH,"khr":KHR,"draco":DRACO}


def encode_buffer(lib, data, index):
    n, width = len(data), data.strides[0]
    if index:
        data = data.astype("u4",copy=False)
    elif width%4 or not 4<=width<=256:
        raise ValueError("圧縮できない属性幅です")
    # 三角形の先頭点も変えない。面ID、選択位置と再生時の頂点順を維持。
    name = "IndexSequence" if index else "VertexBuffer"
    bound = getattr(lib,"meshopt_encode"+name+"Bound")
    bound.argtypes = [ct.c_size_t,ct.c_size_t]
    bound.restype = ct.c_size_t
    buffer = ct.create_string_buffer(bound(n,int(data.max())+1 if index else width))
    fn = getattr(lib,"meshopt_encode"+name)
    fn.argtypes = [ct.c_void_p,ct.c_size_t,ct.c_char_p,ct.c_size_t]+([] if index else [ct.c_size_t])
    fn.restype = ct.c_size_t
    size = fn(buffer,len(buffer),data.tobytes(),n,*([] if index else [width]))
    if not size:
        raise ValueError("meshoptimizerの圧縮に失敗しました")
    return buffer.raw[:size]


def pack_meshopt(g, w, ext):
    lib = meshopt()
    lib.meshopt_encodeVertexVersion.argtypes = [ct.c_int]
    lib.meshopt_encodeVertexVersion.restype = None
    lib.meshopt_encodeVertexVersion(int(ext==KHR))
    refs = {a["bufferView"]:i for i,a in enumerate(g.j["accessors"])}
    fallback = 0
    for i,view in enumerate(g.j["bufferViews"]):
        if i not in refs:
            w.blob(g.view(i)[0])
            continue
        data = np.ascontiguousarray(g.acc(refs[i]))
        index = view.get("target")==34963
        raw = encode_buffer(lib,data,index)
        w.blob(raw)
        ref = w.j["bufferViews"].pop()
        ref.update(count=len(data),byteStride=data.strides[0],mode="INDICES" if index else "ATTRIBUTES")
        w.j["bufferViews"].append(dict(view,buffer=1,byteOffset=fallback,extensions={ext:ref}))
        fallback += view["byteLength"]
    w.j["buffers"].append(dict(byteLength=fallback,extensions={ext:dict(fallback=True)}))


def pack_draco(g,w):
    mod = draco()
    packed = set()
    for mesh in w.j["meshes"]:
        for p in mesh["primitives"]:
            pos,ind = p["attributes"]["POSITION"],p["indices"]
            vertices = g.acc(pos).astype(float)
            triangles = g.acc(ind).reshape(-1,3).astype("u4")
            data = mod.encode(vertices,triangles,quantization_bits=20,preserve_order=True)
            decoded = mod.decode(data)
            if decoded.points.shape!=vertices.shape or not np.array_equal(decoded.faces,triangles):
                raise ValueError("Dracoで頂点数または面順が変わりました")
            uid = next(a["unique_id"] for a in decoded.attributes if a["attribute_type"]==0)
            p["extensions"] = {DRACO:dict(bufferView=w.blob(data),attributes={"POSITION":uid})}
            packed.update((pos,ind))
            acc = w.j["accessors"][pos]
            acc.update(min=decoded.points.min(0).tolist(),max=decoded.points.max(0).tolist())
    for i,acc in enumerate(w.j["accessors"]):
        old = acc.pop("bufferView")
        if i not in packed:
            acc["bufferView"] = w.blob(g.view(old)[0],g.j["bufferViews"][old].get("target"))
    for image in w.j.get("images",[]):
        image["bufferView"] = w.blob(g.view(image["bufferView"])[0])


def compress(path, kind):
    from copy import deepcopy
    path = Path(path)
    if kind not in FORMATS:
        raise ValueError("圧縮はmeshopt・khr・dracoから指定してください")
    ext = FORMATS[kind]
    g,w = Glb(path), Writer()
    w.j = deepcopy(g.j)
    w.j.update(bufferViews=[],buffers=[{}],extensionsUsed=[*g.j.get("extensionsUsed",[]),ext],
               extensionsRequired=[*g.j.get("extensionsRequired",[]),ext])
    if kind=="draco":
        pack_draco(g,w)
    else:
        pack_meshopt(g,w,ext)
    dst = path.with_suffix(".packed.glb")
    w.save(dst)
    check = open_glb(dst)
    peak = 0.
    for i,acc in enumerate(g.j["accessors"]):
        if kind=="draco" and "bufferView" not in w.j["accessors"][i]:
            continue
        if not np.array_equal(g.acc(i),check.acc(i)):
            raise ValueError(f"圧縮後に配列 {i} が変化しました")
    for src,back in zip(g.j["meshes"],check.j["meshes"],strict=True):
        for p,q in zip(src["primitives"],back["primitives"],strict=True):
            a,b = g.acc(p["attributes"]["POSITION"]),check.acc(q["attributes"]["POSITION"])
            tri = g.acc(p["indices"]).reshape(-1,3)
            if not np.array_equal(tri,check.acc(q["indices"]).reshape(-1,3)):
                raise ValueError("圧縮後に面順が変わりました")
            delta = np.linalg.norm(a.astype(float)-b,axis=1).max()
            peak = max(peak,float(delta))
            if delta:
                def normals(v):
                    x,y,z = v[tri].astype(float).transpose(1,0,2)
                    return np.cross(y-x,z-x)
                if (np.sum(normals(a)*normals(b),axis=1)<=0).any():
                    raise ValueError("Dracoの量子化で面がつぶれるか反転します。meshoptを選んでください")
    for i in range(len(g.j.get("images",[]))):
        if g.image(i)!=check.image(i):
            raise ValueError("圧縮後に画像が変化しました")
    result = dict(format=kind,original_bytes=path.stat().st_size,bytes=dst.stat().st_size,
                  max_position_mm=peak*1000,verified=True)
    dst.replace(path)
    return result
