"""NS09 三角網の肉厚。B-Repと同じ測線を使い、内側と外側を別々に照合する。"""
import ctypes as ct
import numpy as np
from ..core.coords import m_to_mm


def intervals(triangles,lines,backend):
    tri,lines = [np.require(a,dtype=np.float64,requirements=["C","A"]) for a in (triangles,lines)]
    if tri.shape[1:]!=(3,3) or lines.shape[1:]!=(2,3) or not len(tri) or not len(lines):
        raise ValueError("肉厚検査の三角網か測線が不正です")
    if not np.isfinite(tri).all() or not np.isfinite(lines).all():
        raise ValueError("肉厚検査の座標が非有限です")
    out = np.empty((len(lines),2))
    if backend=="rust":
        from .edges import library
        try:
            fn = library().ns_intervals_v1
        except AttributeError as exc:
            raise RuntimeError("肉厚検査には python engine/build_cad_edges.py で再ビルドしてください") from exc
        fn.restype = ct.c_int32
        fn.argtypes = [ct.c_void_p,ct.c_size_t,ct.c_void_p,ct.c_size_t,ct.c_void_p]
        if fn(tri.ctypes.data,len(tri),lines.ctypes.data,len(lines),out.ctypes.data)!=0:
            raise RuntimeError("Rust版の肉厚検査に失敗しました")
        return out
    if backend!="numpy":
        raise ValueError("肉厚検査にはnumpyかrustを選択してください")
    a,b,c = tri.transpose(1,0,2)
    e,f = b-a,c-a
    def dot(x,y):
        return np.einsum("...i,...i->...",x,y)
    # 一度に展開する測線と面の組数を制限する。
    chunk = max(1,65536//len(tri))
    for i in range(0,len(lines),chunk):
        p,s = lines[i:i+chunk].transpose(1,0,2)[:,:,None,:]
        d,v = s-p,p-a
        h,q = np.cross(d,f),np.cross(v,e)
        det = dot(e,h)
        hit = abs(det)>=1e-14
        det[~hit] = 1
        u,w = dot(v,h)/det,dot(d,q)/det
        hit &= (u>=-1e-10)&(u<=1.0000000001)&(w>=-1e-10)&(u+w<=1.0000000001)
        t = dot(f,q)/det
        out[i:i+chunk,0] = np.max(t,axis=1,where=hit&(t<.5),initial=-np.inf)
        out[i:i+chunk,1] = np.min(t,axis=1,where=hit&(t>=.5),initial=np.inf)
    return out


def verify(part,info,backend):
    lines = np.array(info["lines_mm"])
    t = intervals(m_to_mm(part.V[part.T]),lines,backend)
    if not np.isfinite(t).all():
        raise ValueError("分割後に片側の壁が消えました")
    length = np.linalg.norm(lines[:,1]-lines[:,0],axis=1)
    deviation = abs(t-[0.,1.])*length[:,None]
    thickness = length*(t[:,1]-t[:,0])
    worst = float(deviation.max())
    return dict(samples=len(t),minimum_mm=float(thickness.min()),endpoint_error_mm=worst,
                thickness_error_mm=float(abs(thickness-length).max()),backend=backend)

