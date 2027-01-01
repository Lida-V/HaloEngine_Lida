# Copyright (c) 2026 Lida
"""XR07。世界座標mの三角形列と、Haloが書き出したGLBの読戻し。"""
import json
from pathlib import Path
import numpy as np
from ..core.coords import glb_to_world, skel_to_world


def mesh(v,t):
    v,t = np.asarray(v,float),np.asarray(t)
    if (v.ndim!=2 or v.shape[1]!=3 or not np.isfinite(v).all() or t.ndim!=2
            or t.shape[1]!=3 or not len(t) or t.dtype.kind not in 'iu' or t.min()<0 or t.max()>=len(v)):
        raise ValueError("頂点または三角形が不正")
    return v,t.astype(np.int64,copy=False)


def snapshot(path,scene):
    values = {"names":np.array(list(scene))}
    for i,(v,t) in enumerate(scene.values()):
        values[f"v{i}"],values[f"t{i}"] = mesh(v,t)
    np.savez_compressed(path,**values)


def load_npz(path):
    with np.load(path,allow_pickle=False) as f:
        names = f["names"].tolist()
        if not names or not all(isinstance(n,str) and n for n in names) or len(set(names))!=len(names):
            raise ValueError("部品名の欠落または重複")
        return {n:mesh(f[f"v{i}"],f[f"t{i}"]) for i,n in enumerate(names)}


def static_glb(g):
    scene = {}
    for node in g.j["nodes"]:
        if set(node)-{"mesh","name"}:
            raise ValueError("静止物はportable出力の単位変換なしノードのみ")
        m = g.j["meshes"][node["mesh"]]
        name = m["name"]
        prim = m["primitives"]
        idx = prim[0]["attributes"]["POSITION"]
        if not name or name in scene or any(p["attributes"]["POSITION"]!=idx or p.get("mode",4)!=4
                                           or p.get("targets") for p in prim):
            raise ValueError("未対応の静止物GLB")
        scene[name] = mesh(glb_to_world(g.acc(idx)),np.vstack([g.acc(p["indices"]).reshape(-1,3) for p in prim]))
    return scene


class Source:
    def __init__(self,path):
        self.times = None
        self.excluded = []
        ext = path.suffix.lower()
        if ext==".npz":
            self.static = load_npz(path)
        elif ext==".json":
            from ..portable import build
            parts = build(json.loads(path.read_text("utf-8-sig")))
            self.static = {p.name:mesh(skel_to_world(p.V),p.T) for p in parts}
        elif ext==".glb":
            from ..core.glb import Glb
            g = Glb(path)
            self.excluded = [m["name"] for m in g.j["meshes"] if any(
                g.j["materials"][p["material"]].get("alphaMode","OPAQUE")!="OPAQUE"
                for p in m["primitives"] if "material" in p)]
            if g.j.get("animations"):
                from ..core.replay import Replay
                self.clip = Replay(path)
                self.times = self.clip.times
            else:
                self.static = static_glb(g)
                for name in self.excluded:
                    self.static.pop(name,None)
        else:
            raise ValueError("入力はnpz、portableのjson、またはHaloのglb")

    def frame(self,i):
        if self.times is None:
            return self.static
        return {n:mesh(v,self.clip.parts[n].T) for n,v in self.clip.vertices(i).items() if n not in self.excluded}
