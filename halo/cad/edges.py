"""共有点へ戻した三角形の配列から境界辺を数える。"""
import ctypes as ct
from functools import lru_cache
import platform
from pathlib import Path
import sys
import numpy as np


@lru_cache(maxsize=1)
def library():
    name = {"win32":"cad_edges.dll","darwin":"libcad_edges.dylib","linux":"libcad_edges.so"}[sys.platform]
    path = Path(__file__).resolve().parents[2]/"work/NS09"/(sys.platform+"-"+platform.machine().lower())/name
    if not path.is_file():
        raise RuntimeError("Rust版がありません。python engine/build_cad_edges.py")
    dll = ct.CDLL(str(path))
    dll.ns_version.restype = ct.c_uint32
    if dll.ns_version()!=1:
        raise RuntimeError("辺検査のABIが一致しません")
    return dll


@lru_cache(maxsize=1)
def native():
    fn = library().ns_boundary
    fn.restype = ct.c_int64
    fn.argtypes = [ct.c_void_p,ct.c_size_t,ct.c_size_t]
    return fn


def boundary(t, count, backend="numpy"):
    if t.ndim!=2 or t.shape[1]!=3 or t.dtype.kind not in "iu" or not count or not t.size:
        raise ValueError("三角形の配列が不正です")
    if t.min()<0 or t.max()>=count:
        raise ValueError("点番号が不正です")
    if backend=="rust":
        buf = np.require(t,dtype=np.int64,requirements=["C","A"])
        n = native()(buf.ctypes.data,buf.size,count)
    elif backend=="numpy":
        pairs = t[:, [[0,1],[1,2],[2,0]]].reshape(-1,2)
        lo,hi = np.sort(pairs,axis=1).astype(np.int64).T
        if np.any(lo==hi):
            n = -1
        else:
            if count > 3037000499:
                raise ValueError("点数が大きすぎます")
            keys,ids,counts = np.unique(lo*count+hi,return_inverse=True,return_counts=True)
            balance = np.bincount(ids.ravel(),weights=np.where(pairs[:,0]>pairs[:,1],1.,-1.))
            bad = np.any(counts>2) or np.any((counts==2)&(balance!=0))
            n = -2 if bad else int(np.sum(counts==1))
    else:
        raise ValueError("backend は numpy または rust です")
    if n==-1:
        raise ValueError("つぶれた辺があります")
    if n==-2:
        raise ValueError("3面以上の共有辺または面の反転があります")
    if n<0:
        raise RuntimeError(f"辺検査に失敗しました {n}")
    return n
