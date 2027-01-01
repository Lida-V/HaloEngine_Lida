# Copyright (c) 2026 Lida
"""複製ごとの配置キー。時刻は作品先頭からの秒、移動は世界座標、回転は累積角。"""
import math
import numpy as np
from ..spec import SpecError
from .mesh import rotz


def time_value(t):
    if type(t) not in (int, float) or not 0 <= t <= 86400 or not math.isfinite(t):
        raise SpecError("配置の時刻は0〜86400秒で指定してください")
    return float(t)


def check(keys, where):
    from .placement import check_pose
    if not isinstance(keys, list): raise SpecError(f"{where}.keys: 配列が必要です")
    last = -1.
    for i, k in enumerate(keys):
        name = f"{where}.keys[{i}]"
        if not isinstance(k, dict) or "t" not in k or "keys" in k or len(k) < 2:
            raise SpecError(f"{name}: 時刻 t と配置を指定してください")
        t = time_value(k["t"])
        if np.float32(t) <= np.float32(last):
            raise SpecError(f"{name}: 時刻は重複させず、昇順に並べてください")
        last = t
        check_pose({a: v for a, v in k.items() if a != "t"}, name, key=True)


def rest(o):
    return np.array([o["x"], o["y"], o["z"], o["turn"], o["scale"]], float)


def prepare(w):
    w.tracked = [o for o in w.objects if o.get("keys")]
    if not w.tracked: return
    w.track_parts = {p.name: p for p in w.parts}
    w.rest_lights = list(w.lights)
    for o in w.tracked:
        # キーの位置で接地高を決め、区間はGLBと同じ直線で結ぶ。
        base = rest(o)
        ground = float(w.ground.surface(*base[:2]))
        frames = [] if o["keys"][0]["t"] == 0 else [[0., *base]]
        x, y, _, turn, scale = base
        lift = o["lift"]
        for k in o["keys"]:
            x, y = k.get("at", [x, y])
            lift, turn, scale = k.get("lift", lift), k.get("turn", turn), k.get("scale", scale)
            z = base[2] + (float(w.ground.surface(x, y)) - ground) + lift - o["lift"]
            frames.append([k["t"], x, y, z, turn, scale])
        o["frames"] = np.array(frames, float)


def sample(o, t):
    """[x, y, z, 角度, 倍率]。前の描画結果に依存しない。"""
    if t is None or "frames" not in o: return rest(o)
    f = o["frames"]
    j = np.searchsorted(f[:, 0], t, side="right")
    if j == 0: return f[0, 1:]
    if j == len(f): return f[-1, 1:]
    a, b = f[j-1], f[j]
    return a[1:] + (b[1:] - a[1:]) * ((t - a[0]) / (b[0] - a[0]))


def state(w, o, t):
    if t is None or "frames" not in o: return o
    x, y, z, turn, scale = sample(o, t)
    lift = o["lift"] + z - o["z"] - float(w.ground.surface(x, y) - w.ground.surface(o["x"], o["y"]))
    return dict(o, x=x, y=y, z=z, turn=float(turn), scale=float(scale), lift=float(lift))


def _regions(v,area,rgb):
    """細長い部品や離れた面を面積の大きい順に分ける。広い一枚板は面内も標本化する。"""
    # 各面に3点。細い支柱の間やアーチの中央を一つの発光点にしない。
    centers=v.mean(1)
    points=(.65*v+.35*centers[:,None]).reshape(-1,3)
    weights=np.repeat(area/3,3)
    colors=np.repeat(rgb,3,0)
    groups=[np.arange(len(points))]
    def geometry(ids):
        p=points[ids]
        w=weights[ids]
        c=np.average(p,axis=0,weights=w)
        d=p-c
        cov=(d*w[:,None]).T@d/w.sum()
        axes,M=np.linalg.eigh(cov)
        extent=np.sqrt(max(axes[-1],0))
        return c,M[:,-1],extent
    while len(groups)<10:
        split=None
        for k,ids in enumerate(groups):
            if len(ids)<2:continue
            c,d,e=geometry(ids)
            if e<.14:continue
            priority=e*weights[ids].sum()
            if split is None or priority>split[0]:split=(priority,k,c,d)
        if split is None:break
        _,k,c,d=split
        ids=groups.pop(k)
        mask=(points[ids]-c)@d<0
        groups.extend([ids[mask],ids[~mask]])
    for ids in groups:
        w=weights[ids]
        center=np.average(points[ids],axis=0,weights=w)
        tint=np.average(colors[ids],axis=0,weights=w)
        yield center,np.sqrt(w.sum()/(4*np.pi)),np.clip(tint,0,1)


class DiffuseObjects:
    """受光に使う面のまとまりと遮蔽用の原形。毎コマの転送は代表点と逆変換のみ。"""
    def __init__(self,w):
        self.procedural=[fn.bounce for _,fn in w._move if hasattr(fn,"bounce")]
        self.items=[]
        self.world=w
        for obj in w.tracked:
            samples=[]
            for name,start,end in obj["spans"]:
                p=w.track_parts[name]
                mask=(p.T[:,0]>=start)&(p.T[:,0]<end)
                tri=p.T[mask]
                if not len(tri):continue
                v=p.V[tri]
                area=.5*np.linalg.norm(np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0]),axis=1)
                index=p.mat[mask] if p.mat is not None else np.zeros(len(tri),int)
                area*=np.array([m.alpha if m.visible and m.role!="water" else 0 for m in p.mats])[index]
                rgb=np.array([m.color[:3] for m in p.mats])[index]
                if p.col is not None:rgb=rgb*p.col[tri,:3].mean(1)
                valid=area>1.e-9
                if valid.any():samples.append((v[valid],area[valid],rgb[valid]))
            if samples:
                v,a,c=[np.concatenate(x) for x in zip(*samples)]
                self.items.append((obj,list(_regions(v,a,c))))

    def _trees(self):
        from ..core.geom import Tree
        groups=[[] for _ in range(min(len(self.items),16)+1)]
        spans={}
        for i,(o,_) in enumerate(self.items,1):
            for name,lo,hi in o["spans"]:spans.setdefault(name,[]).append((lo,hi,i))
        moving={name for name,_ in self.world._move}
        for p in self.world.parts:
            if p.name in moving or not len(p.T):continue
            opaque=np.array([m.visible and m.shadow and m.alpha>=1 and not m.cutout
                             and m.role not in ("water","flat") and m.name not in ("blade","leaf","leafsolid","puff")
                             for m in p.mats])
            if not opaque.any():continue
            tri=p.T[opaque[p.mat]] if p.mat is not None else p.T
            if p.wind is not None:tri=tri[~(p.wind[tri,:2]>0).any(axis=(1,2))]
            if not len(tri):continue
            owners=np.zeros(len(tri),np.int32)
            for lo,hi,i in spans.get(p.name,()):
                owners[(tri[:,0]>=lo)&(tri[:,0]<hi)]=i
            for i in np.unique(owners):
                if i>=len(groups):continue
                faces=tri[owners==i]
                # 枝先の細片は省く。建物と地形は穴・開口部も含めて原形を保つ。
                if p.name.startswith("world.riverside.trees"):
                    v=p.V[faces]
                    faces=faces[np.linalg.norm(np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0]),axis=1)>.007]
                if len(faces):groups[i].append(p.V[faces])
        result=[]
        for parts in groups:
            if not parts:result.append(None);continue
            vertices=np.concatenate(parts).reshape(-1,3)
            result.append(Tree(vertices,np.arange(len(vertices),dtype=np.int32).reshape(-1,3)))
        return result

    def __call__(self,time,focus):
        rows=[[*fn(time)[:7],0.] for fn in self.procedural]
        self.inverse=np.empty((min(len(self.items),16),3,4),np.float32)
        for i,(o,regions) in enumerate(self.items,1):
            b=sample(o,time)
            ratio=b[4]/o["scale"]
            turn=rotz(b[3]-o["turn"])
            origin=rest(o)[:3]
            if i<=16:
                inv=turn.T/ratio
                self.inverse[i-1,:,:3]=inv
                self.inverse[i-1,:,3]=origin-inv@b[:3]
            for center,base_radius,rgb in regions:
                pos=b[:3]+turn@(center-origin)*ratio
                radius=min(3.,base_radius*ratio)
                if radius>.015:rows.append([*pos,radius,*rgb,i])
        if len(rows)>48:
            rows.sort(key=lambda q:np.linalg.norm(np.subtract(q[:3],focus))/q[3])
        return np.array(rows[:48],np.float32)

    def bind(self,renderer,records):
        import ctypes as ct
        from ..core.geom import ptr
        if getattr(renderer,"_bounce_owner",None) is not self:
            trees=self._trees()
            if hasattr(renderer.d,"hg_bounce_tree"):
                # SDL_GPU 版は計算ライブラリの木を共有しないので、頂点と面を渡す
                def table(kind,values):return (kind*len(trees))(*values)
                sizes=[table(ct.c_int,(len(getattr(t,k)) if t else 0 for t in trees)) for k in "VT"]
                rows=[table(ct.c_void_p,(getattr(t,k).ctypes.data if t else None for t in trees)) for k in "VT"]
                sent=renderer.d.hg_bounce_tree(len(trees),sizes[0],rows[0],sizes[1],rows[1])
            else:
                handles=(ct.c_void_p*len(trees))(*(t.h if t else None for t in trees))
                upload=renderer.d.hr_bounce_meshes
                upload.argtypes=[ct.c_int,ct.c_void_p]
                sent=upload(len(trees),handles)
            if not sent:raise RuntimeError(renderer._err())
            renderer._bounce_owner=self
        send=renderer.d.hr_bounce_regions
        send.argtypes=[ct.c_int,ct.c_void_p,ct.c_int,ct.c_void_p]
        if not send(len(records),ptr(records),1+len(self.inverse),ptr(self.inverse)):
            raise RuntimeError(renderer._err())


def update(w, t, vertices):
    if not w.tracked: return
    w.lights = list(w.rest_lights)
    for o in w.tracked:
        a, b = rest(o), sample(o, t)
        ratio = b[4] / a[4]
        M = rotz(b[3] - a[3]).T * ratio
        for n, start, end in o["spans"]:
            V = w.track_parts[n].V
            if n not in vertices: vertices[n] = V.copy()
            vertices[n][start:end] = (V[start:end] - a[:3]) @ M + b[:3]
        if "light" in o:
            i = o["light"]
            x, y, z, col, power, radius = w.rest_lights[i]
            point = (np.array([x, y, z]) - a[:3]) @ M + b[:3]
            w.lights[i] = (*point, col, power, radius * ratio)
