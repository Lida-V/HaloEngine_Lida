"""meshoptimizer の簡略化だけを呼ぶ。描画用の面を作り、元の頂点番号を返す。"""
import ctypes as C
from functools import lru_cache
import numpy as np
from . import backend, SETUP


@lru_cache(maxsize=1)
def _function():
    try:
        fn = backend("meshoptimizer").meshopt_simplifyWithAttributes
    except (OSError, AttributeError) as e:
        raise ValueError(SETUP) from e
    ptr, size = C.c_void_p, C.c_size_t
    fn.argtypes = [ptr,ptr,size,ptr,size,size,ptr,size,ptr,size,ptr,size,C.c_float,C.c_uint,ptr]
    fn.restype = size
    return fn


def simplify(v,t,owner,locked,ratio):
    # ネイティブ呼び出し前に範囲とバッファ長を検証する。
    pts = np.ascontiguousarray(v,dtype=np.float32)
    if (pts.ndim!=2 or pts.shape[1]!=3 or not np.isfinite(pts).all() or len(pts)>=2**32
            or t.ndim!=2 or t.shape[1]!=3 or not t.size or t.dtype.kind not in "iu"
            or t.min()<0 or t.max()>=len(pts) or owner.shape!=(len(t),) or owner.dtype.kind not in "iu"
            or locked.shape!=(len(v),) or not 0<ratio<1):
        raise ValueError("簡略化の入力が不正です")
    lock = np.ascontiguousarray(locked,dtype=np.bool_).copy()
    groups = np.unique(owner)
    # 材質・部品の境界と、取り付け位置を残す。
    if len(groups)>1:
        seen = np.zeros(len(pts),bool)
        for k in groups:
            ids = np.unique(t[owner==k])
            lock[ids] |= seen[ids]
            seen[ids] = True
    fn = _function()
    faces, labels = [], []
    for k in groups:
        src = np.ascontiguousarray(t[owner==k],dtype=np.uint32)
        dest = np.empty_like(src)
        goal = max(4,int(np.ceil(len(src)*ratio)))
        # v1.3 LockBorder | RegularizeLight。細長い三角への偏りを抑える。
        flags = 1 | (1 << 6)
        count = fn(dest.ctypes.data,src.ctypes.data,src.size,pts.ctypes.data,len(pts),12,
                   None,0,None,0,lock.ctypes.data,min(goal*3,src.size),1.,flags,None)
        if count%3 or count>src.size or count==0:
            raise ValueError("部品が消失または面数が不正です")
        faces.append(dest[:count//3])
        labels.append(np.full(count//3,k,owner.dtype))
    kept,indices = np.unique(np.vstack(faces),return_inverse=True)
    if kept.max()>=len(pts) or not np.isin(np.intersect1d(t,np.flatnonzero(lock)),kept).all():
        raise ValueError("固定した頂点を維持できませんでした")
    return kept,indices.reshape(-1,3),np.concatenate(labels)


def static_copy(poly, ratio, angle):
    """静止物用。折れ線・材質境界を固定し、組み立て前の原形は保つ。"""
    from ..poly import Poly
    from ..core.geom import tris, unit, components
    if type(ratio) not in (int,float) or not 0<ratio<1:
        raise ValueError("lod_ratio は0より大きく1未満です")
    v = poly.V
    t, source = tris(poly.F)
    if not len(t) or t.min()<0 or t.max()>=len(v):
        raise ValueError("簡略化する面が空または範囲外です")
    mat = np.asarray(poly.m)[source]

    def topology(v,t):
        a,b,c = v[t].transpose(1,0,2)
        n = np.cross(b-a,c-a)
        edge = t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2)
        edges,idx,count = np.unique(np.sort(edge,axis=1),axis=0,return_inverse=True,return_counts=True)
        if (np.any(count!=2) or np.any(np.linalg.norm(n,axis=1)<1e-14)
                or len(np.unique(edge,axis=0))!=len(edge)
                or len(np.unique(np.sort(t,axis=1),axis=0))!=len(t)):
            raise ValueError("lod_ratio には閉じた立体が必要です。削減率と面の向きを確認してください")
        pairs = np.argsort(idx.ravel()).reshape(-1,2)//3
        return edges,pairs,unit(n),len(np.unique(components(len(v),t)[t]))

    edges,pairs,n,shells = topology(v,t)
    lock = np.zeros(len(v),bool)
    crease = (n[pairs[:,0]]*n[pairs[:,1]]).sum(1)<np.cos(np.radians(angle))
    lock[edges[crease]] = True
    ids,faces,labels = simplify(v,t,mat,lock,ratio)
    if len(faces)>=len(t) or topology(v[ids],faces)[-1]!=shells:
        raise ValueError("部品の塊を維持したまま簡略化できません")
    result = Poly(v[ids],faces)
    result.m = labels.tolist()
    return result
