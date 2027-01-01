# Copyright (c) 2026 Lida
"""MP25・26。同じ網目を何度も調べる交差の計算。engine/halo_pierce.cpp（Windowsは engine/build_pierce.cmd、ほかは engine/build_native.py）を使い、
無い環境では quality/cross.py の numpy 版で同じ組を返す。Windows と WSL Ubuntu で確認。"""
import ctypes as ct
import os
import numpy as np
from ..core.native import Absent, load, path

NAME = path("pierce")
_lib = None


def native():
    global _lib
    if _lib is None:
        _lib = False
        if not os.environ.get("HALO_PIERCE_NUMPY"):
            try:
                d = load("pierce",NAME)
            except Absent:
                return None
            P,I = ct.c_void_p,ct.c_int
            d.hp_new.restype = P
            d.hp_new.argtypes = [I,P,P,I,P,I,P]
            d.hp_free.argtypes = [P]
            d.hp_run.restype = I
            d.hp_run.argtypes = [P,P,I,I,P,P]
            if hasattr(d,"hp_many_wide"):         # 前の版の DLL では、1コマずつ調べる
                d.hp_many.restype = I
                d.hp_many.argtypes = [P,I,I,P,I,P,I,I,P]
                d.hp_many_wide.restype = I
                d.hp_many_wide.argtypes = [P,I,I,P,I,P,I,I,P]
                d.hp_take.argtypes = [P,P,P]
            if hasattr(d,"hp_live"):
                d.hp_live.restype = I
                d.hp_live.argtypes = [P,P]
            _lib = d
    return _lib or None


FEW = 40000         # これより面の少ない網目は、選別せずに全部調べる
CELL = .06          # 選別に使う升の大きさ m


class Near:
    """相手になれる面が近くに無い面を、先に外す。面を領域と場所で小さなまとまりに分け、まとまりを囲む箱が、
    調べてよい相手の箱と同じ升に入るかを見る。コマの間は両端の箱を合わせて囲むので、触れる可能性のある面は外れない"""
    def __init__(self,faces,v):
        tri,group,allow = faces.tri,faces.group,faces.allow.astype(bool)
        at = v[tri[:,0]]
        grid = np.floor((at-at.min(0))/.04).astype(np.int64)
        order = np.lexsort((grid[:,0],grid[:,1],grid[:,2],group))
        g = group[order]
        first = np.flatnonzero(np.r_[True,g[1:]!=g[:-1]])
        rank = np.arange(len(g))-np.repeat(first,np.diff(np.r_[first,len(g)]))
        which = np.cumsum((rank%64==0))-1
        self.block = np.empty(len(tri),np.int64)
        self.block[order] = which
        n = len(faces.weld)
        pair = np.unique((which[:,None]*n+tri[order]).ravel())
        self.ids = pair%n
        self.start = np.flatnonzero(np.r_[True,np.diff(pair//n)>0])
        g = g[rank%64==0]
        _,self.row = np.unique(allow[g],axis=0,return_inverse=True)         # 相手の表が同じ領域は、まとめて見る
        self.row = self.row.ravel()
        self.mates = [np.flatnonzero(allow[g[np.flatnonzero(self.row==k)[0]]][g]) for k in range(self.row.max()+1)]

    def boxes(self,v):
        x = v.take(self.ids,axis=0)
        return np.minimum.reduceat(x,self.start),np.maximum.reduceat(x,self.start)

    def pick(self,lo,hi):
        """→ まとまりごとの、調べる必要があるか"""
        base = lo.min(0)-CELL
        size = np.floor((hi.max(0)-base)/CELL).astype(int)+2
        cell = np.maximum(CELL,(hi.max(0)-base+CELL)/160)                   # 広い場面では升を大きくして、表の大きさを抑える
        size = np.floor((hi.max(0)-base)/cell).astype(int)+2
        a,b = np.floor((lo-1e-5-base)/cell).astype(int),np.floor((hi+1e-5-base)/cell).astype(int)+1
        out = np.zeros(len(lo),bool)
        for k,mate in enumerate(self.mates):
            mine = np.flatnonzero(self.row==k)
            if not len(mate):
                continue
            t = np.zeros(size+1,np.int32)
            p,q = a[mate],b[mate]
            for m in range(8):                                              # 箱の中の升に1を足す（8つの角の差から求める）
                c = [(q if m>>d&1 else p)[:,d] for d in range(3)]
                np.add.at(t,tuple(c),-1 if bin(m).count("1")%2 else 1)
            t = t.cumsum(0).cumsum(1).cumsum(2)>0
            s = np.zeros(size+2,np.int64)                                   # 箱の中の、相手がいる升の数
            s[1:,1:,1:] = t.cumsum(0,dtype=np.int64).cumsum(1).cumsum(2)
            p,q = a[mine],b[mine]
            n = 0
            for m in range(8):
                c = [(p if m>>d&1 else q)[:,d] for d in range(3)]
                n = n+s[tuple(c)]*(-1 if bin(m).count("1")%2 else 1)
            out[mine] = n>0
        return out

    def faces(self,path,jobs):
        """→ jobs のどこかで調べる必要のある面の番号（小さい順）"""
        from .pierce_state import spread
        use = list(dict.fromkeys(k for a,b,n in jobs for k in ((a,b) if n else (a,))))
        box = dict(zip(use,spread(lambda k:self.boxes(path[k]),use)))
        def one(j):
            a,b,n = j
            lo,hi = box[a]
            if n:
                lo,hi = np.minimum(lo,box[b][0]),np.maximum(hi,box[b][1])
            return self.pick(lo,hi)
        return np.flatnonzero(np.logical_or.reduce(spread(one,jobs))[self.block])


class Faces:
    """tri(面,3)・group(面) と、調べてよい領域の表 allow(領域,領域)。weld は同じ位置とみなす頂点の番号"""
    def __init__(self,tri,group,allow,weld=None,threads=None):
        self.tri = np.ascontiguousarray(tri,np.int32)
        self.group = np.ascontiguousarray(group,np.int32)
        allow = np.asarray(allow,bool)
        self.allow = np.ascontiguousarray(allow|allow.T,np.uint8)
        n = len(self.allow)
        if self.tri.ndim!=2 or self.tri.shape[1]!=3 or len(self.group)!=len(self.tri) or not len(self.tri):
            raise ValueError("交差を調べる面がありません")
        if n>256 or self.group.min()<0 or self.group.max()>=n:
            raise ValueError("領域は256個までです")
        self.nv = int(self.tri.max())+1
        self.weld = np.ascontiguousarray(np.arange(self.nv) if weld is None else np.asarray(weld)[:self.nv],np.int32)
        self.threads = threads or min(8,max(1,(os.cpu_count() or 2)//2))
        self.lib,self.h,self.cap = native(),None,4096
        self.near,self.live = None,None
        if self.lib:
            self.h = self.lib.hp_new(len(self.tri),self.tri.ctypes.data,self.group.ctypes.data,n,self.allow.ctypes.data,self.nv,self.weld.ctypes.data)
            if not self.h:
                raise MemoryError("交差計算の作業領域を確保できません")

    def __del__(self):
        if getattr(self,"h",None):
            self.lib.hp_free(self.h)
            self.h = None

    def run(self,v):
        """→ dict(i,j,p0,p1,length,depth)。i<j は面の番号、長さは m"""
        v = np.ascontiguousarray(v,np.float64)
        if v.ndim!=2 or v.shape[1]!=3 or len(v)<self.nv or not np.isfinite(v).all():
            raise ValueError("交差を調べる頂点を確認してください")
        if not self.h:
            return self.slow(v)
        while True:
            ij,val = np.empty((self.cap,2),np.int32),np.empty((self.cap,8))
            n = self.lib.hp_run(self.h,v.ctypes.data,self.threads,self.cap,ij.ctypes.data,val.ctypes.data)
            if n<0:
                raise RuntimeError("交差の計算に失敗しました")
            if n<=self.cap:
                break
            self.cap = int(n*1.25)
        ij,val = ij[:n],val[:n]
        return dict(i=ij[:,0].copy(),j=ij[:,1].copy(),p0=val[:,:3].copy(),p1=val[:,3:6].copy(),length=val[:,6].copy(),depth=val[:,7].copy())

    def among(self,path,jobs,live):
        """many と同じ。live（面ごとの真偽）の面が関わる組だけを返す"""
        live = np.ascontiguousarray(live,np.uint8)
        if live.shape!=(len(self.tri),):
            raise ValueError("調べ直す面の印の数が合いません")
        if self.h and hasattr(self.lib,"hp_live"):
            if self.lib.hp_live(self.h,live.ctypes.data):
                raise RuntimeError("調べ直す面を設定できません")
            self.live = live
            try:
                return self.many(path,jobs)
            finally:
                self.live = None
                self.lib.hp_live(self.h,None)
        out = self.many(path,jobs)          # 前の版の DLL と numpy 版は、全部調べてから選ぶ
        for q in out:
            for h in q:
                m = (live[h["i"]]|live[h["j"]]).astype(bool)
                for k in h:
                    h[k] = h[k][m]
        return out

    def many(self,path,jobs):
        """何コマもまとめて調べる。path は {時刻の印: 頂点} か並び（float32 か float64。同じ精度で補間する）、jobs は (コマ a, コマ b, 刻み n)。
        n=0 は a の静止。n>1 は a から b への直線補間の k/n（k=1〜n-1）。→ job ごとの [run と同じ辞書]"""
        jobs = [(a,b,int(n)) for a,b,n in jobs if n!=1]
        if not jobs:
            return []
        if not self.h or not hasattr(self.lib,"hp_many_wide"):
            return [[self.run(path[a])] if not n else [self.run(path[a]+(path[b]-path[a])*(k/n)) for k in range(1,n)] for a,b,n in jobs]
        use = list(dict.fromkeys(k for a,b,n in jobs for k in ((a,b) if n else (a,))))
        at = {k:i for i,k in enumerate(use)}
        wide = any(np.asarray(path[k]).dtype!=np.float32 for k in use)
        keep = [np.ascontiguousarray(path[k],np.float64 if wide else np.float32) for k in use]
        nv = len(keep[0])
        if nv<self.nv or any(v.shape!=(nv,3) or not np.isfinite(v).all() for v in keep):
            raise ValueError("交差を調べる頂点を確認してください")
        table = np.array([(at[a],at[b] if n else at[a],n) for a,b,n in jobs],np.int32)
        size = [n-1 if n else 1 for _,_,n in jobs]
        if len(self.tri)>FEW and self.sift:
            return self.some(path,jobs,size)
        count = np.zeros(sum(size),np.int32)
        ptr = (ct.c_void_p*len(keep))(*[v.ctypes.data for v in keep])
        got = (self.lib.hp_many_wide if wide else self.lib.hp_many)(self.h,nv,len(keep),ptr,len(jobs),table.ctypes.data,self.threads,len(count),count.ctypes.data)
        if got!=len(count):
            raise RuntimeError("交差の計算に失敗しました")
        ij,val = np.empty((count.sum(),2),np.int32),np.empty((count.sum(),8))
        self.lib.hp_take(self.h,ij.ctypes.data,val.ctypes.data)
        end = np.r_[0,np.cumsum(count)]
        flat = [dict(i=ij[x:y,0].copy(),j=ij[x:y,1].copy(),p0=val[x:y,:3].copy(),p1=val[x:y,3:6].copy(),length=val[x:y,6].copy(),depth=val[x:y,7].copy()) for x,y in zip(end,end[1:])]
        out,k = [],0
        for n in size:
            out.append(flat[k:k+n])
            k += n
        return out

    sift = True         # False なら選別しない（試験で、結果が同じことを確かめる）

    def some(self,path,jobs,size):
        """many と同じ結果を、触れる可能性のある面だけの小さい網目で求める"""
        if self.near is None:
            self.near = Near(self,np.asarray(path[jobs[0][0]]))
        use = self.near.faces(path,jobs)
        if self.live is not None and len(use):
            use = use if self.live[use].any() else use[:0]
        none = lambda: dict(i=np.empty(0,np.int32),j=np.empty(0,np.int32),p0=np.empty((0,3)),p1=np.empty((0,3)),length=np.empty(0),depth=np.empty(0))
        if len(use)<2:
            return [[none() for _ in range(n)] for n in size]
        ids,tri = np.unique(self.tri[use],return_inverse=True)
        small = Faces(tri.reshape(-1,3),self.group[use],self.allow,self.weld[ids],self.threads)
        small.sift = False
        keys = dict.fromkeys(k for a,b,n in jobs for k in ((a,b) if n else (a,)))
        part = {k:np.asarray(path[k]).take(ids,axis=0) for k in keys}
        got = small.many(part,jobs) if self.live is None else small.among(part,jobs,self.live[use])
        for q in got:
            for h in q:
                h["i"],h["j"] = use[h["i"]].astype(np.int32),use[h["j"]].astype(np.int32)
        return got

    def slow(self,v):
        from ..quality.cross import crossing
        h = crossing(v,self.tri,GA=self.weld[self.tri])
        swap = h["i"]>h["j"]
        i,j = np.where(swap,h["j"],h["i"]),np.where(swap,h["i"],h["j"])
        keep = ~h["flat"]&self.allow[self.group[i],self.group[j]].astype(bool)
        order = np.flatnonzero(keep)
        order = order[np.lexsort((j[order],i[order]))]
        return dict(i=i[order],j=j[order],**{k:h[k][order] for k in ("p0","p1","length","depth")})
