"""正距円筒の線形HDR → 粗さごとに積分した6面。外部依存は変換時だけ。"""
import sys
from pathlib import Path
import numpy as np
from ..core.geom import ROOT,unit

def read(path):
    src=Path(path)
    if src.suffix.lower()=='.exr':
        try:
            sys.path.insert(0,str(ROOT/'work/lighting/python'))
            import OpenEXR
        finally:
            sys.path.pop(0)
        with OpenEXR.File(str(src)) as f:
            channels=f.channels()
            rgb=channels.get('RGB',channels.get('RGBA'))
            if rgb is None: raise ValueError('RGBチャンネルが必要です')
            image=rgb.pixels[:,:,:3].astype(np.float32)
    elif src.suffix.lower()=='.hdr':
        import cv2
        image=cv2.imdecode(np.fromfile(src,np.uint8),cv2.IMREAD_UNCHANGED)
        if image is None: raise ValueError('HDRを読めません')
        image=image[:,:,::-1].astype(np.float32)
    else:
        raise ValueError('照明には線形RGBの .exr または .hdr を指定してください')
    if image.shape[1]!=2*image.shape[0] or not np.isfinite(image).all():
        raise ValueError('有限値の横2対縦1の画像が必要です')
    return np.maximum(image,0)

def sample(rgb,d,yaw):
    h,w=rgb.shape[:2]
    x=(np.arctan2(d[...,0],-d[...,1])/(2*np.pi)+.5-yaw/360)*w-.5
    y=np.clip((.5-np.arcsin(np.clip(d[...,2],-1,1))/np.pi)*h-.5,0,h-1)
    u=np.floor(x).astype(int)
    v=np.floor(y).astype(int)
    a=(x-u)[...,None]
    b=(y-v)[...,None]
    def row(i):
        return (1-a)*rgb[i,u%w]+a*rgb[i,(u+1)%w]
    return row(v)*(1-b)+row(np.minimum(v+1,h-1))*b

def normals(face,n):
    # Direct3Dのキューブ座標は世界座標の(x,z,y)
    y,x=np.mgrid[:n,:n].astype(float)
    x,y=(x+.5)*2/n-1,(y+.5)*2/n-1
    z=np.ones_like(x)
    xyz=[(z,-x,-y),(-z,x,-y),(x,y,z),(x,-y,-z),(x,z,-y),(-x,-z,-y)][face]
    return unit(np.stack(xyz,-1)).reshape(-1,3)

def bake(rgb,yaw=0,samples=64):
    # 第0段は鏡。第1〜5段はGGX半角ベクトルを重点標本化、第6段から拡散反射。
    if not 8<=samples<=2048 or not np.isfinite(yaw): raise ValueError('標本数8〜2048、回転は有限値')
    result=[]
    j=np.arange(samples)+.5
    phi=j*2.399963229728653
    for level in range(9):
        n=256>>level
        rough=min(1,(level/6.2)**2)
        u=j/samples
        cos=1-2*rough**4*u/(1-u+rough**4*u) if level<6 else np.sqrt(1-u)
        weight=np.maximum(cos,0) if level<6 else np.ones_like(cos)
        weight/=weight.sum()
        sin=np.sqrt(np.maximum(0,1-cos*cos))
        for face in range(6):
            N=normals(face,n)
            if not level:
                colors=sample(rgb,N,yaw)
            else:
                colors=np.empty_like(N)
                for offset in range(0,len(N),512):
                    b=N[offset:offset+512]
                    x=unit(np.cross(b,np.where(abs(b[:,2:])<.99,[0,0,1],[0,1,0])))
                    y=np.cross(b,x)
                    rays=b[:,None]*cos[:,None]+x[:,None]*(sin*np.cos(phi))[:,None]+y[:,None]*(sin*np.sin(phi))[:,None]
                    colors[offset:offset+len(b)]=np.einsum('ijk,j->ik',sample(rgb,rays,yaw),weight)
            result.append(np.column_stack([colors,np.ones(len(N))]))
    return np.ascontiguousarray(np.minimum(np.vstack(result),65504),np.float16)

def convert(source,target,yaw,samples):
    target=Path(target)
    if target.suffix.lower()!='.npy': raise ValueError('出力は .npy')
    env=bake(read(source),yaw,samples)
    with target.open('xb') as f:
        np.save(f,env,allow_pickle=False)
    return dict(file=str(target),size=256,levels=9,peak=float(env[:,:3].max()))

def asset(folder,name):
    root=Path(folder).resolve()
    path=(root/name).resolve()
    if not path.is_relative_to(root) or path.suffix.lower()!='.npy':
        raise ValueError('lighting.json environment: 作品内の .npy を指定してください')
    a=np.load(path,mmap_mode='r',allow_pickle=False)
    if a.shape!=(6*sum((256>>i)**2 for i in range(9)),4) or a.dtype!=np.float16 or not a.flags.c_contiguous or not np.isfinite(a).all() or a.min()<0:
        raise ValueError('lighting.json environment: 6面9段の線形HDRを指定してください')
    return a

class Rooms:
    """取得位置を中心とする箱。配列は読込専用で保持。変更があったときだけ全室を入れ替える。"""
    def __init__(self,folder,rooms,interval):
        self.folder=Path(folder)
        self.rooms=rooms
        self.interval=interval
        self.last=None
        self.boxes=np.array([[*r["center"],r.get("blend",.25),*r["half"],r.get("mip",1)] for r in rooms],np.float32)
        self.update()

    def stamps(self):
        return tuple((self.folder/r["map"]).stat().st_mtime_ns for r in self.rooms)

    def update(self):
        # Windows の再保存を阻害しないよう、更新対象の入力は mmap を保持しない。
        maps=[]
        for room in self.rooms:
            data=asset(self.folder,room["map"])
            maps.append(np.array(data,copy=True) if self.interval else data)
        self.stamp=self.stamps()
        self.maps=maps
        self.ptrs=np.array([a.ctypes.data for a in maps],dtype=np.uintp)

    def refresh(self,t):
        if self.interval and (self.last is None or t<self.last or t-self.last>=self.interval):
            if self.stamps()!=self.stamp: self.update()
            self.last=t
        return self.maps
