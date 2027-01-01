# Copyright (c) 2026 Lida
"""単体版の書き出し結果を再生。正投影で最前面とクリック先を共有する。"""
from copy import deepcopy
from io import BytesIO
import math

import numpy as np
from PIL import Image

from ..core.coords import glb_to_world
from .compression import open_glb
from .maps import sample_map


def sample(g, channel, anim, time):
    s = anim["samplers"][channel["sampler"]]
    t = g.acc(s["input"]).ravel().astype(float)
    mode = s.get("interpolation", "LINEAR")
    cubic = mode == "CUBICSPLINE"
    rows = g.acc(s["output"]).reshape(len(t), 3 if cubic else 1, -1).astype(float)
    v = rows[:,int(cubic)]
    # つまみの0.10秒と単精度キーの0.10000000149秒を同じ境界として扱う。
    at = np.float32(time) if mode == "STEP" else time
    j = int(np.searchsorted(t, at, side="right"))
    if j == 0 or j == len(t):
        return v[0 if j == 0 else -1]
    if mode == "STEP":
        return v[j-1]
    dt = t[j]-t[j-1]
    r = (time-t[j-1]) / dt
    a, b = v[j-1], v[j]
    if cubic:
        h = r*r*(3-2*r)
        q = a*(1-h)+b*h + dt*r*(1-r)*((1-r)*rows[j-1,2]-r*rows[j,0])
        if channel["target"]["path"] != "rotation":
            return q
        length = np.linalg.norm(q)
        if length < 1e-12:
            raise ValueError("補間した回転がゼロです")
        return q/length
    if channel["target"]["path"] != "rotation":
        return a*(1-r)+b*r
    if a@b < 0:
        b = -b
    angle = math.acos(np.clip(a@b, -1., 1.))
    q = a*(1-r)+b*r if angle < 1e-4 else a*math.sin(angle*(1-r))+b*math.sin(angle*r)
    return q/np.linalg.norm(q)


class Pose(dict):
    def __init__(self):
        super().__init__()
        self.normals = {}
        self.tangents = {}


class Preview:
    def coords(self,info):
        from .maps import coordinates
        if id(info) not in self._coords:
            self._coords[id(info)] = coordinates(self.uv_sets,info)
        return self._coords[id(info)]

    def __init__(self, file, scene=None):
        self.g = g = open_glb(file)
        self.fine = None
        self.nodes = deepcopy(g.j["nodes"])
        self._coords,self.direction_keys,self.mips = {},{},{}
        self.scene = g.j.get("scene",0) if scene is None else scene
        if type(self.scene)!=int or not 0<=self.scene<len(g.j["scenes"]):
            raise ValueError("シーン番号が範囲外です")
        active = list(g.j["scenes"][self.scene].get("nodes",[]))
        seen = set()
        for i in active:
            if i in seen:
                raise ValueError("シーンに重複するノードがあります")
            seen.add(i)
            active.extend(self.nodes[i].get("children",[]))
        self.clips = {a["name"]: a for a in g.j.get("animations", [])}
        self.times = {name: np.unique(np.concatenate([g.acc(i).ravel() for i in
                      {s["input"] for s in a["samplers"]}])) for name, a in self.clips.items()}
        self.images, self.alphas = [], []
        for i in range(len(g.j.get("images", []))):
            with Image.open(BytesIO(g.image(i))) as im:
                self.images.append(np.asarray(im.convert("RGB")))
                self.alphas.append(np.asarray(im.convert("RGBA").getchannel("A")))
        self.parts, self.tri, self.material, self.uv, self.pick = {}, [], [], [], []
        self.colors = []
        offset = 0
        for i, node in enumerate(self.nodes):
            if i not in seen or "mesh" not in node:
                continue
            mesh = g.j["meshes"][node["mesh"]]
            first = mesh["primitives"][0]
            attrs = {k: g.acc(index) for k, index in first["attributes"].items()}
            keys = [g.acc(m["POSITION"]) for m in first.get("targets", [])]
            self.parts[i] = (attrs, keys)
            self.direction_keys[i] = [{k:g.acc(m[k]) for k in ("NORMAL","TANGENT") if k in m}
                                      for m in first.get("targets",[])]
            count = len(attrs["POSITION"])
            self.colors.extend(attrs.get("COLOR_0", np.ones((count, 4)))[:, :3])
            self.uv.extend(attrs.get("TEXCOORD_0", np.zeros((count, 2))))
            for batch, p in enumerate(mesh["primitives"]):
                tri = g.acc(p["indices"]).astype(np.int64).reshape(-1, 3)
                self.tri.extend(tri+offset)
                self.material.extend([p["material"]]*len(tri))
                self.pick.extend((mesh.get("name"), batch, j) for j in range(len(tri)))
            offset += count
        if not self.tri:
            self.center,self.radius = np.zeros(3),1.
            self.inv,self.live,self.batch = [],None,False
            return
        self.uv, self.tri, self.material = map(np.asarray, (self.uv, self.tri, self.material))
        self.uv_sets = {0:self.uv}
        for i in range(1,8):
            key = f"TEXCOORD_{i}"
            if any(key in a for a,_ in self.parts.values()):
                self.uv_sets[i] = np.vstack([a.get(key,np.zeros((len(a["POSITION"]),2))) for a,_ in self.parts.values()])
        self.colors = np.asarray(self.colors)
        self.opacity = np.vstack([a["COLOR_0"][:,3:4] if "COLOR_0" in a and a["COLOR_0"].shape[1]==4
                                  else np.ones((len(a["POSITION"]),1)) for a,_ in self.parts.values()])
        self.batch = len(self.tri) >= 2048
        self.live = None
        if self.batch:
            from .live import Live
            self.live = Live(self)
        self.rigid = {}
        for i,(a,_) in self.parts.items():
            if "skin" not in self.nodes[i]:
                continue
            w,j = a["WEIGHTS_0"],a["JOINTS_0"]
            if len(w) and np.all(w[:,0]==1) and not w[:,1:].any() and np.all(j[:,0]==j[0,0]):
                self.rigid[i] = j[0,0]
        self.inv = [g.acc(s["inverseBindMatrices"]).reshape(-1,4,4).transpose(0,2,1)
                    for s in g.j.get("skins", [])]
        # 動く部品に視点が追従しないよう、中心と倍率は休止姿勢で固定する。
        rest = np.vstack(list(self.pose().values()))[np.unique(self.tri)]
        self.center = (rest.max(0)+rest.min(0))*.5
        self.radius = max(1e-12, np.linalg.norm(rest-self.center, axis=1).max())

    def pose(self, clip=None, time=0., directions=True):
        if not math.isfinite(time):
            raise ValueError("時刻は有限値です")
        nodes = deepcopy(self.nodes)
        if clip is not None:
            if clip not in self.clips:
                raise ValueError(f"動作名を確認してください {clip}")
            anim = self.clips[clip]
            for c in anim["channels"]:
                k = c["target"]
                nodes[k["node"]][k["path"]] = sample(self.g, c, anim, time)
        self.g.j["nodes"] = nodes
        if self.inv:
            matrices, _ = self.g.globals()
            transforms = [np.stack([matrices[i] for i in skin["joints"]]) @ inv
                          for skin, inv in zip(self.g.j["skins"], self.inv)]
        result = Pose()
        for i, (a, keys) in self.parts.items():
            v = a["POSITION"].astype(float)
            for weight, delta in zip(nodes[i].get("weights", []), keys):
                v += weight*delta
            def direction(key):
                x = np.array(a[key][:,:3],dtype=float,order="C",copy=True)
                for weight,delta in zip(nodes[i].get("weights",[]),self.direction_keys[i]):
                    if key in delta:
                        x += weight*delta[key]
                return x
            n = tangent = sign = None
            if directions and "NORMAL" in a:
                n = direction("NORMAL")
                if "TANGENT" in a:
                    tangent = direction("TANGENT")
                    sign = a["TANGENT"][:,3].astype(float)
            fast = None
            if "skin" in nodes[i]:
                skin = transforms[nodes[i]["skin"]]
                if i in self.rigid:
                    t = skin[self.rigid[i]]
                    v = np.einsum("ij,nj->ni",t[:3,:3],v)+t[:3,3]
                else:
                    if self.batch:
                        from .live import deform
                        fast = deform(v,a,skin,n,tangent,sign)
                    if fast is None:
                        t = np.einsum("ij,ijab->iab", a["WEIGHTS_0"], skin[a["JOINTS_0"]])
                        v = np.einsum("nij,nj->ni", t[:, :3, :3], v)+t[:, :3, 3]
                    else:
                        v = fast
            name = nodes[i].get("name")
            result[name] = glb_to_world(v)
            if n is not None:
                if fast is not None:
                    result.normals[name] = glb_to_world(n)
                    if tangent is not None:
                        result.tangents[name] = np.column_stack([glb_to_world(tangent),sign])
                    continue
                if "skin" in nodes[i]:
                    # 逆転置を余因子から求める。潰れた軸のゼロ法線は描画時に面法線で補う。
                    x,y,z = np.moveaxis(t[...,:3,:3],-2,0)
                    rows = np.stack([np.cross(y,z),np.cross(z,x),np.cross(x,y)],axis=-2)
                    det_sign = np.sign(np.sum(x*rows[...,0,:],axis=-1))
                    n = np.einsum("...ij,...j->...i",rows,n)
                    n *= det_sign[...,None]
                    n /= np.maximum(1e-15,np.linalg.norm(n,axis=1,keepdims=True))
                n /= np.maximum(1e-15,np.linalg.norm(n,axis=1,keepdims=True))
                result.normals[name] = glb_to_world(n)
                if tangent is not None:
                    if "skin" in nodes[i]:
                        tangent = np.einsum("...ij,...j->...i",t[...,:3,:3],tangent)
                        sign *= np.sign(np.linalg.det(t[...,:3,:3]))
                    tangent -= n*np.sum(tangent*n,axis=1,keepdims=True)
                    tangent /= np.maximum(1e-15,np.linalg.norm(tangent,axis=1,keepdims=True))
                    result.tangents[name] = np.column_stack([glb_to_world(tangent),sign])
        return result

    def render(self, pose, yaw, size, clay=False, pitch=12., zoom=1., quality=False):
        if not pose:
            return Image.new("RGB",(size,size),(238,241,244)),np.full((size,size),-1,int)
        v = next(iter(pose.values())) if len(pose)==1 else np.vstack(list(pose.values()))
        y, p = np.radians([yaw, pitch])
        right = np.array([np.cos(y), np.sin(y), 0])
        front = np.array([np.sin(y)*np.cos(p), -np.cos(y)*np.cos(p), np.sin(p)])
        basis = np.stack([right, np.cross(right, front), front], axis=1)
        v = (v-self.center) @ basis
        scale = .454*size*zoom / self.radius
        xyz = v
        xyz *= scale
        xyz[:,0] += (size-1)*.5
        xyz[:,1] += (size-1)*.5
        if quality and not clay and 0<size<=1024:
            from .fine import Fine
            if self.fine is None or self.fine.source!=Fine.settings(self):
                self._coords.clear()
                self.fine = Fine(self)
            result = self.fine.render(pose,basis,xyz,size)
            if result is not None:
                return result
        if self.batch and self.live is not None and (clay or not quality):
            result = self.live.render(xyz,size,clay)
            if result is not None:
                return result
        pixels, depth = np.full((size, size), -1, int), np.full((size, size), -np.inf)
        bary = np.zeros((size, size, 3))
        mats = self.g.j["materials"]
        a, b, c = xyz[self.tri].transpose(1, 0, 2)
        normals = -np.cross(b-a, c-a)
        normals /= np.maximum(1e-15, np.linalg.norm(normals, axis=1, keepdims=True))
        if not clay and (quality or any(m.get("alphaMode","OPAQUE")!="OPAQUE" or m.get("extensions") for m in mats)):
            from .finish import render
            return render(self,pose,basis,xyz,normals,size,pixels,depth,bary,quality)
        line = np.arange(size)
        if self.batch:
            from .raster import raster
            both = np.array([m.get("doubleSided",False) for m in mats])[self.material]
            raster(a,b,c,normals,both,size,pixels,depth,bary)
        for i, (origin, ab, ac) in enumerate(() if self.batch else zip(a, b-a, c-a)):
            if normals[i, 2] < 0:
                if not mats[self.material[i]].get("doubleSided"):
                    continue
                normals[i] *= -1
            det = ab[0]*ac[1]-ab[1]*ac[0]
            if abs(det) < 1e-12:
                continue
            corners = xyz[self.tri[i], :2]
            l, t = np.maximum(0, np.ceil(corners.min(0)).astype(int))
            r, d = np.minimum(size, np.floor(corners.max(0)).astype(int)+1)
            if r <= l or d <= t:
                continue
            x, z = line[l:r]-origin[0], line[t:d, None]-origin[1]
            u, w = (x*ac[1]-z*ac[0])/det, (ab[0]*z-ab[1]*x)/det
            dist = origin[2]+u*ab[2]+w*ac[2]
            hit = (u >= -1e-9) & (w >= -1e-9) & (u+w <= 1+1e-9) & (dist > depth[t:d, l:r])
            depth[t:d, l:r][hit] = dist[hit]
            pixels[t:d, l:r][hit] = i
            bary[t:d, l:r][hit] = np.stack([1-u[hit]-w[hit], u[hit], w[hit]], axis=1)
        mask = pixels >= 0
        ids = pixels[mask]
        paint = np.tile([.67, .71, .76], (len(ids), 1))
        light = np.array([-.45,-.57,.685])
        shade = .32+.68*np.clip(normals[ids] @ light, 0, 1)
        emission = np.zeros_like(paint)
        if not clay:
            for i, mat in enumerate(mats):
                keep = self.material[ids] == i
                if not keep.any():
                    continue
                pbr = mat["pbrMetallicRoughness"]
                faces = ids[keep]
                def sample_tex(info):
                    return sample_map(self.g,self.images,self.uv_sets,info,self.tri[faces],bary[mask][keep])/255.
                paint[keep] = pbr["baseColorFactor"][:3]
                if "baseColorTexture" in pbr:
                    paint[keep] *= sample_tex(pbr["baseColorTexture"])**2.2
                if "normalTexture" in mat:
                    info = mat["normalTexture"]
                    uv = self.coords(info)[self.tri[faces]]
                    du,dv = uv[:,1]-uv[:,0],uv[:,2]-uv[:,0]
                    det = du[:,0]*dv[:,1]-dv[:,0]*du[:,1]
                    tangent = ((b[faces]-a[faces])*dv[:,1,None]-(c[faces]-a[faces])*du[:,1,None])
                    tangent *= np.sign(det)[:,None]/np.maximum(np.linalg.norm(tangent,axis=1,keepdims=True),1e-15)
                    normal = normals[faces]
                    bitangent = -np.cross(normal,tangent)*np.sign(det)[:,None]
                    local = 2*sample_tex(info)-1
                    local[:,:2] *= info.get("scale",1.)
                    n = tangent*local[:,0,None]+bitangent*local[:,1,None]+normal*local[:,2,None]
                    n /= np.maximum(1e-15,np.linalg.norm(n,axis=1,keepdims=True))
                    shade[keep] = np.where(abs(det)<1e-12,shade[keep],.32+.68*np.clip(n@light,0,1))
                if "metallicRoughnessTexture" in pbr:
                    mr = sample_tex(pbr["metallicRoughnessTexture"])
                    rough = mr[:,1]*pbr.get("roughnessFactor",1.)
                    metal = mr[:,2]*pbr.get("metallicFactor",1.)
                    shade[keep] += (.05+.45*metal)*(1-rough)*shade[keep]**8
                if "occlusionTexture" in mat:
                    info = mat["occlusionTexture"]
                    shade[keep] *= 1+info.get("strength",1)*(sample_tex(info)[:,0]-1)
                emission[keep] = mat.get("emissiveFactor",[0,0,0])
                if "emissiveTexture" in mat:
                    emission[keep] *= sample_tex(mat["emissiveTexture"])**2.2
            paint *= np.einsum("ni,nij->nj", bary[mask], self.colors[self.tri[ids]])
        rgb = np.full((size, size, 3), [238, 241, 244], dtype=np.uint8)
        rgb[mask] = np.rint(255*np.clip(paint*shade[:, None]+emission,0,1)**(1/2.2))
        return Image.fromarray(rgb), pixels


def sheet(file, clip=None, time=0., quality=False):
    preview = Preview(file)
    pose = preview.pose(next(iter(preview.clips), None) if clip is None else clip or None, time)
    result = Image.new("RGB", (1280, 640))
    for row in range(2):
        for i, yaw in enumerate((0, 45, 90, 180)):
            im, _ = preview.render(pose, yaw, 640, clay=bool(row), quality=quality)
            result.paste(im.reduce(2), (320*i, 320*row))
    return result
