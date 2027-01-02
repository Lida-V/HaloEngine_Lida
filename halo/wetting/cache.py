# Copyright (c) 2027 Lida
"""1コマ単位の独立ブロック。流体の再計算なしにランダムアクセス可能。"""
from dataclasses import dataclass,field
from pathlib import Path
from zipfile import ZipFile, ZIP_STORED, ZIP_DEFLATED
import json
import sys
import numpy as np


@dataclass
class Frame:
    # SI、角度は度。下り方向は世界座標。air=1 は球の中心、0 は接触面の中心。
    center: np.ndarray
    normal: np.ndarray
    down: np.ndarray
    mass: np.ndarray
    radius: np.ndarray
    height: np.ndarray
    front: np.ndarray
    back: np.ndarray
    stretch: np.ndarray
    air: np.ndarray
    oscillation: np.ndarray
    vertices: np.ndarray
    film: np.ndarray
    bridges: np.ndarray = field(default_factory=lambda:np.empty((0,0,4)))


CORE = tuple(k for k in Frame.__annotations__ if k!="bridges")


def bridge_block(value):
    a = np.asarray(value,dtype="<f4")
    if (a.ndim!=3 or a.shape[2]!=4 or not 3<=a.shape[1]<=4096 or not 1<=a.shape[0]<=4096
            or not np.isfinite(a).all() or (a[:,:,3]<0).any()):
        raise ValueError("液柱の断面")
    return a


def codec():
    directory = Path(__file__).resolve().parents[2]/"work/Wetting/lib"
    if directory.is_dir() and str(directory) not in sys.path:
        sys.path.append(str(directory))
    try:
        import lz4.block
        return lz4.block
    except ImportError:
        return None


def geometry(t,n):
    t = np.asarray(t)
    if (t.ndim!=2 or t.shape[1]!=3 or t.dtype.kind not in "iu" or
        (t.size and (t.min()<0 or t.max()>=n))):
        raise ValueError("三角面の頂点番号が範囲外です")
    return np.ascontiguousarray(t,dtype="<i4")


def schema(n,v,f):
    if not (0<=n<=1000000 and 0<=v<=2000000 and 0<=f<=4000000):
        raise ValueError("水分キャッシュの要素数を確認してください")
    return [(n,3)]*3+[(n,)]*8+[(v,3),(f,)]


def entry(i):
    return f"frame/{i:08d}"


class Recorder:
    def __init__(self,path,fps,credit=None,*,compression="auto"):
        if not np.isfinite(fps) or not 0<fps<=100000: raise ValueError("fps")
        self.path,self.fps,self.credit = Path(path),float(fps),credit
        if compression=="auto": compression = "lz4" if codec() else "zip"
        if compression not in ("raw","zip","lz4"): raise ValueError("compression")
        self.block = codec() if compression=="lz4" else None
        if compression=="lz4" and not self.block: raise RuntimeError("lz4 を導入してください")
        self.compression = compression
        self.count = 0
        self.sections = 0

    def __enter__(self):
        self.file = ZipFile(self.path,"x",compression=ZIP_DEFLATED if self.compression=="zip" else ZIP_STORED)
        return self

    def append(self,frame,tri):
        dims = len(frame.mass),len(frame.vertices),len(frame.film)
        shapes = schema(*dims)
        if self.count==0:
            self.dims = dims
            self.tri = geometry(tri,dims[1]).copy()
            if len(self.tri)!=dims[2]: raise ValueError("水膜の面数")
            self.file.writestr("mesh",self.tri.tobytes())
        elif self.dims!=dims or not np.array_equal(self.tri,tri):
            raise ValueError("焼き込み中のトポロジー変更")
        arrays = [np.asarray(getattr(frame,k),dtype="<f4") for k in CORE]
        if any(a.shape!=shape for a,shape in zip(arrays,shapes,strict=True)):
            raise ValueError("水分配列の形状")
        data = np.concatenate([a.ravel() for a in arrays],dtype="<f4")
        if not np.isfinite(data).all(): raise ValueError("水分配列の非有限値")
        raw = data.tobytes()
        if self.block: raw = self.block.compress(raw,store_size=False)
        if frame.bridges is not None and np.size(frame.bridges):
            a = bridge_block(frame.bridges)
            header = np.array(a.shape[:2],dtype="<i4").tobytes()
            self.file.writestr(f"neck/{self.count:08d}",header+a.tobytes())
            self.sections += 1
        self.file.writestr(entry(self.count),raw)
        self.count += 1

    def sweat(self,layer):
        d = layer.drops
        c,n,r = layer.centers,layer.normals,layer.radii
        line = getattr(d,"interface",None)
        z = np.zeros(len(r))
        air = (d.free>0).copy()
        if d.pendant: air[d.pendant.j] = True
        down = d.force-n*(d.force*n).sum(1,keepdims=True)
        frame = Frame(c,n,down,d.mass,r,d.height,getattr(line,"front",z+84),
                      getattr(line,"back",z+84),getattr(line,"stretch",d.stretch),air,
                      getattr(d,"oscillation",None) if getattr(d,"oscillation",None) is not None else z,
                      d.last,d.film.kg)
        tip = d.pendant
        if tip and getattr(tip,"sections",None) is not None and d.mass[tip.j]>0:
            frame.radius = r.copy()
            frame.radius[tip.j] = 0.
            frame.bridges = tip.sections[None]
        if getattr(layer,"tears",None):
            samples = frame.bridges.shape[1] or (97 if d.mode=="bake" else 33)
            rings = [layer.tear_view.meniscus(d.last,k,samples)
                     for k,mg in enumerate(layer.tears.volume) if mg>.001]
            if rings: frame.bridges = np.stack([*frame.bridges,*rings])
        self.append(frame,d.tri)

    def __exit__(self,typ,value,tb):
        try:
            if typ is None:
                if not self.count: raise ValueError("水分キャッシュが空です")
                self.file.writestr("index.json",json.dumps(dict(version=2 if self.sections else 1,
                    sections=self.sections,frames=self.count,
                    fps=self.fps,dims=self.dims,codec=self.compression,credit=self.credit)))
        finally:
            self.file.close()


class Replay:
    def __init__(self,path):
        self.file = ZipFile(path)
        try:
            meta = json.loads(self.read("index.json",16384))
            if meta["version"] not in (1,2) or meta["codec"] not in ("raw","zip","lz4"):
                raise ValueError("水分キャッシュの版")
            self.count,self.fps,self.credit = meta["frames"],meta["fps"],meta["credit"]
            if (type(self.count)!=int or not 0<self.count<=1000000 or
                    not 0<self.fps<=100000 or not 0<=meta.get("sections",0)<=self.count
                    or len(self.file.infolist())!=self.count+2+meta.get("sections",0)):
                raise ValueError("水分キャッシュの時間軸")
            n,v,f = meta["dims"]
            if any(type(k)!=int for k in (n,v,f)): raise ValueError("要素数")
            self.shapes = schema(n,v,f)
            self.block = codec() if meta["codec"]=="lz4" else None
            if meta["codec"]=="lz4" and not self.block: raise RuntimeError("lz4 を導入してください")
            self.size = sum(int(np.prod(s)) for s in self.shapes)*4
            t = np.frombuffer(self.read("mesh",12*f),"<i4").reshape(f,3)
            self.tri = geometry(t,v)
        except BaseException:
            self.file.close()
            raise

    def read(self,key,limit):
        if self.file.getinfo(key).file_size>limit: raise ValueError("ブロックが大きすぎます")
        return self.file.read(key)

    def __getitem__(self,i):
        if not 0<=i<self.count: raise IndexError(i)
        raw = self.read(entry(i),self.size+self.size//255+32)
        if self.block: raw = self.block.decompress(raw,uncompressed_size=self.size)
        if len(raw)!=self.size: raise ValueError("コマサイズ")
        data = np.frombuffer(raw,"<f4")
        if not np.isfinite(data).all(): raise ValueError("非有限値")
        a,offset = [],0
        for shape in self.shapes:
            end = offset+int(np.prod(shape))
            a.append(data[offset:end].reshape(shape))
            offset = end
        frame = Frame(*a)
        key = f"neck/{i:08d}"
        if key in self.file.NameToInfo:
            buf = self.read(key,4096*4096*16+8)
            k,s = np.frombuffer(buf,"<i4",2).tolist()
            if len(buf)!=8+k*s*16: raise ValueError("液柱の断面数")
            frame.bridges = bridge_block(np.frombuffer(buf,"<f4",offset=8).reshape(k,s,4))
        return frame

    def at(self,seconds):
        return self[min(self.count-1,max(0,int(seconds*self.fps+1.e-8)))]

    def __enter__(self): return self
    def __exit__(self,*args): self.file.close()
