# Copyright (c) 2026 Lida
"""靴の周りだけを細分化し、残存する足跡から毎回元の地面に対する変位を決める。"""
from copy import copy
import ctypes
from functools import lru_cache
import weakref
import numpy as np
from scipy.spatial import cKDTree
from ..core import native
from ..core.calc import Absent
from ..core.geom import Tree, dll, ptr, ss


def _profile(x, y, mark):
    """靴の中心、+Y から +X 向きの角、靴長、幅、深さ（m）。重なりは深い方。"""
    cx, cy, yaw, length, width, amount = mark[:6]
    r = max(length, width)*.6
    idx = np.flatnonzero((abs(x-cx)<r) & (abs(y-cy)<r))
    dx, dy = x[idx]-cx, y[idx]-cy
    sin, cos = np.sin(yaw), np.cos(yaw)
    h = _sole(dx,dy,sin,cos,length,width,amount)
    keep = h>0
    return idx[keep], h[keep]


def _sole(dx,dy,sin,cos,length,width,amount):
    v = 2*(sin*dx+cos*dy)/length
    u = 2*(cos*dx-sin*dy)/width
    u /= np.maximum(.45, 1+.18*v-.30*np.exp(-((v+.24)/.24)**2))
    return amount * (1 - ss(.64,1,np.hypot(u,v)))


def _profiles(d,cache,xy,box,marks):
    """長い足跡列では歩いた距離の長い軸で候補を絞り、同じ点を全歩で調べない。"""
    x,y = xy.T
    def sequential():
        points,heights = zip(*(_profile(x,y,m) for m in marks))
        return np.concatenate(points),np.concatenate(heights),np.array([len(i) for i in points])
    if len(marks)<=8 or not cache: return sequential()
    axis = int(box[3]-box[2]>box[1]-box[0])
    boxes = np.empty((len(marks),3))
    boxes[:,:2] = marks[:,:2]
    boxes[:,2] = marks[:,3:5].max(axis=1)*.6
    # 足跡が極端に重なったときも一時領域を制限し、超えた分は従来の1歩ずつの計算に戻す。
    owner,window = np.empty((2,min(200000,len(xy)*2)),np.int32)
    n = d.hf_windows(cache,len(xy),ptr(xy),axis,box[2*axis],box[2*axis+1],
                     len(marks),ptr(boxes),len(owner),ptr(owner),ptr(window))
    if n<0: return sequential()
    owner,window = owner[:n],window[:n]
    dx,dy = x[window]-marks[owner,0], y[window]-marks[owner,1]
    sin,cos = np.sin(marks[:,2]),np.cos(marks[:,2])
    h = _sole(dx,dy,sin[owner],cos[owner],marks[owner,3],marks[owner,4],marks[owner,5])
    keep = h>0
    window,h = window[keep],h[keep]
    count = np.bincount(owner[keep],minlength=len(marks))
    return window,h,count


def depth(x, y, prints):
    """任意の時刻の押し込み量（非負、m）。流体格子用。描画順に依存しない。"""
    x, y = np.broadcast_arrays(np.asarray(x,float),np.asarray(y,float))
    out = np.zeros(x.size)
    xx,yy = x.ravel(),y.ravel()
    for row in prints:
        idx, h = _profile(xx,yy,row)
        out[idx] = np.maximum(out[idx],h*row[7])
    return out.reshape(x.shape)


def _split(T, mat, middle):
    """分割する辺が同じ配置になるよう三角形を回し、切る辺が0〜3本の4通りを処理する。"""
    triangles, materials = [], []
    count = (middle>=0).sum(1)
    for n in range(4):
        mask = count == n
        if not mask.any(): continue
        tri, mid = T[mask], middle[mask]
        if n in (1,2):
            first = mid.argmax(1) if n == 1 else mid.argmin(1)+1
            order = (first[:,None]+np.arange(3)) % 3
            tri = np.take_along_axis(tri,order,axis=1)
            mid = np.take_along_axis(mid,order,axis=1)
        a,b,c = tri.T
        d,e,f = mid.T
        if n == 0: parts = [tri]
        elif n == 1: parts = [np.c_[a,d,c],np.c_[d,b,c]]
        elif n == 2: parts = [np.c_[a,d,c],np.c_[d,e,c],np.c_[d,b,e]]
        else: parts = [np.c_[a,d,f],np.c_[d,b,e],np.c_[f,e,c],np.c_[d,e,f]]
        triangles.extend(parts)
        materials.extend([mat[mask]]*len(parts))
    return np.concatenate(triangles),np.concatenate(materials)


def _region(marks, centers, extent, limits):
    """両側の三角形が同じ辺を同時に分割する。遠景と静的な切削面は元の形を保つ。"""
    # かかと・中央・つま先の3つの円で細分化範囲を絞る。
    step = np.c_[np.sin(marks[:,2]),np.cos(marks[:,2])]*marks[:,3:4]/3
    xy = np.vstack((marks[:,:2], marks[:,:2]-step, marks[:,:2]+step))
    tree = cKDTree(xy)
    radius = np.hypot(marks[:,3]/6,.6*marks[:,4]).max()
    spacing = max(.003, .19*marks[:,4].min())
    lo, hi = xy.min(0)-radius, xy.max(0)+radius
    xmin,ymin,xmax,ymax = limits
    near = (xmin<=hi[0]) & (xmax>=lo[0]) & (ymin<=hi[1]) & (ymax>=lo[1])
    near[near] = tree.query(centers[near])[0] <= radius+2*extent[near]
    return near,tree,radius,spacing


def _refine(base, near, tree, radius, spacing):
    T, mat = base.T[near],base.mat[near]
    V = base.V
    layers, done, paints = [], [], []
    while len(T):
        edges = T[:,[[0,1],[1,2],[2,0]]].reshape(-1,2)
        a,b = V[edges,:2].transpose(1,0,2)
        lengths = np.hypot(*(b-a).T)
        cut = lengths > spacing
        if not cut.any(): break
        # 一度分割不要と決まった辺は隣の三角を分けても残る。両側の面で判定を共有する。
        ids = np.sort(edges[cut],axis=1)
        key = ids[:,0]*len(V)+ids[:,1]
        _, first, inverse = np.unique(key,return_index=True,return_inverse=True)
        query = np.flatnonzero(cut)[first]
        take = tree.query((a[query]+b[query])*.5)[0] <= radius+.5*lengths[query]
        if not take.any(): break
        pairs = ids[first[take]]
        middle = np.full(len(edges),-1,np.int64)
        unique = np.full(len(take),-1,np.int64)
        unique[take] = len(V)+np.arange(len(pairs))
        middle[cut] = unique[inverse]
        pending = (middle.reshape(-1,3)>=0).any(1)
        done.append(T[~pending])
        paints.append(mat[~pending])
        T, mat = _split(T[pending],mat[pending],middle.reshape(-1,3)[pending])
        V = np.vstack((V,V[pairs].mean(1)))
        layers.append(pairs)
    return near,np.concatenate([*done,T]),np.concatenate([*paints,mat]),V,layers


@lru_cache(None)
def _native():
    d = dll()
    if not hasattr(d,"hf_refine"):      # Linux・macOS は別の部品。無い端末は NumPy で同じ地面を作る
        try: d = native.load("footprint")
        except Absent: return None
    I,P,F = ctypes.c_int,ctypes.c_void_p,ctypes.c_double
    if d.hf_refine.argtypes is None:
        d.hf_refine.argtypes = [I,P,I,P,I,P,F,F,P]
        d.hf_refine.restype = P
        d.hf_emit.argtypes = [P,I]+[P]*9
        d.hf_offset.argtypes = [I]+[P]*7
        d.hf_free.argtypes = [P]
        d.hf_free.restype = d.hf_emit.restype = d.hf_offset.restype = None
    if hasattr(d,"hf_windows") and d.hf_windows.argtypes is None:
        d.hf_workspace.argtypes = []
        d.hf_workspace.restype = P
        d.hf_rebuild.argtypes = [P,P,*d.hf_refine.argtypes]
        d.hf_rebuild.restype = I
        d.hf_untouched.argtypes = [I,P,P,I,P,P,P]
        d.hf_untouched.restype = None
        d.hf_windows.argtypes = [P,I,P,I,F,F,I,P,I,P,P]
        d.hf_windows.restype = I
    return d


def _native_mesh(d, p, b, near, tree, radius, spacing, cache):
    """分割する面の情報だけを渡し、追加後の点数が決まってから各属性を一度ずつ確保する。"""
    selected = np.flatnonzero(near).astype(np.int64,copy=False)
    triangles = np.ascontiguousarray(b.T[selected],np.int64)
    colors = np.ascontiguousarray(b.mat[selected],np.int64)
    xy = np.ascontiguousarray(tree.data,np.float64)
    nv = len(b.V)
    size = np.empty(2,np.int64)
    args = (nv,ptr(np.ascontiguousarray(b.V,np.float64)),len(triangles),ptr(triangles),
            len(xy),ptr(xy),float(radius),float(spacing),ptr(size))
    if cache:
        token = cache if d.hf_rebuild(cache,ptr(selected),*args) else None
    else:
        token = d.hf_refine(*args)
    if not token: raise MemoryError("足跡の分割結果を保持できません")
    try:
        added,count = map(int,size)
        for name,dtype in (("V",float),("col",float),("ink",float),("solid_xyz",np.float32)):
            dst = np.empty((nv+added,) if name=="ink" else (nv+added,3),dtype)
            dst[:nv] = getattr(b,name)
            setattr(p,name,dst)
        start = len(b.T)-len(triangles)
        p.T = np.empty((start+count,3),np.int64)
        p.mat = np.empty(start+count,np.int64)
        if cache:
            d.hf_untouched(len(b.T),ptr(np.ascontiguousarray(b.T,np.int64)),
                           ptr(np.ascontiguousarray(b.mat,np.int64)),len(selected),ptr(selected),
                           ptr(p.T),ptr(p.mat))
        else:
            p.T[:start],p.mat[:start] = b.T[~near],b.mat[~near]
        p.weld = np.arange(nv+added)
        first = np.full(len(triangles),-1,np.int32)
        links = np.empty(count,np.int32)
        d.hf_emit(token,nv,ptr(p.V),ptr(p.col),ptr(p.ink),ptr(p.solid_xyz),
                  ptr(p.T[start:]),ptr(colors),ptr(p.mat[start:]),ptr(first),ptr(links))
    finally:
        if not cache: d.hf_free(token)
    # 元の面番号 → 分割後の最初の子面。近くに足跡の無い面は -1。
    roots = np.full(len(b.T),-1,np.int32)
    roots[selected] = first
    use = np.ones(len(p.V),bool)
    use[:nv] = False
    use[triangles] = True
    return np.flatnonzero(use), (roots,links,p.T[start:])


class Deformation:
    """1場面につき1つ。CPU側は物理の刻みで更新し、GPU側へは描画直前に一度だけ送る。"""
    def __init__(self, world):
        self.part = next(p for p in world.parts if p.name == "world.ground")
        self.base = copy(self.part)
        self.original = world.ground.tri
        self.native = _native()
        self.cache = None
        if hasattr(self.native,"hf_windows"):
            self.cache = self.native.hf_workspace()
            if self.cache: weakref.finalize(self,self.native.hf_free,self.cache)
        coords = self.base.V[self.base.T,:2]
        self.centers = coords.mean(1)
        self.extent = np.linalg.norm(coords-self.centers[:,None], axis=2).max(1)
        self.limits = np.vstack(((self.centers-2*self.extent[:,None]).T,
                                 (self.centers+2*self.extent[:,None]).T))
        self.marks = np.empty((0,6))
        self.active = self.dirty = self.topology = False
        self.patch = None

    def _samples(self,xy):
        return _profiles(self.native,self.cache if self.native is not None else None,
                         xy,self.box,self.marks)

    def _spacing(self,spacing):
        return spacing

    def _mesh(self):
        p, b = self.part,self.base
        self.topology = self.dirty = True
        self.active = bool(len(self.marks))
        if not self.active:
            for name in ("V","T","mat","weld","solid_xyz","col","ink"):
                setattr(p,name,getattr(b,name))
            self.patch = None
            return
        near,tree,radius,spacing = _region(self.marks,self.centers,self.extent,self.limits)
        spacing = self._spacing(spacing)
        if not near.any():
            self.marks = self.marks[:0]
            self._mesh()
            return
        if self.native is not None:
            idx,self.patch = _native_mesh(self.native,p,b,near,tree,radius,spacing,self.cache)
        else:
            idx,self.patch = self._fallback(near,tree,radius,spacing)
        xy = np.ascontiguousarray(p.V[idx,:2],np.float64)
        x,y = xy.T
        self.box = x.min(),x.max(),y.min(),y.max()
        points,h,count = self._samples(xy)
        if self.native is not None:
            # 接地補間には地面の元の点番号を使う。変位の無い点は送信時まで書き直さない。
            self.profiles = idx[points],h,count
            self.delta = np.zeros(len(p.V))
            active = np.zeros(len(idx),bool)
            active[points] = True
            self.idx = idx[active]
        else:
            self.profiles = points,h,count
            self.idx = idx
            self.delta = np.zeros(len(idx))
        self.z0 = p.V[self.idx,2]
        self.cut0 = p.solid_xyz[self.idx,2]

    def _fallback(self, near, tree, radius, spacing):
        """以前の描画DLLでも従来の分割と接地を維持する。"""
        p,b = self.part,self.base
        _,T,mat,V,layers = _refine(b,near,tree,radius,spacing)
        p.T = np.vstack((b.T[~near],T))
        p.mat = np.r_[b.mat[~near],mat]
        p.V = V.copy()
        p.weld = np.arange(len(V))
        for name in ("solid_xyz","col","ink"):
            src = getattr(b,name)
            dst = np.empty((len(V),*src.shape[1:]),src.dtype)
            n = len(src)
            dst[:n] = src
            for pairs in layers:
                dst[n:n+len(pairs)] = dst[pairs].mean(1)
                n += len(pairs)
            setattr(p,name,dst)
        # 衝突用には足元の三角だけを登録。時間で変わるのはzのみなのでXYの木はそのまま使える。
        idx, inv = np.unique(T.ravel(),return_inverse=True)
        return idx,Tree(V[idx],inv.reshape(-1,3))

    def update(self, prints):
        changed = not np.array_equal(prints[:,:6],self.marks)
        if changed:
            self.marks = prints[:,:6].copy()
            self._mesh()
        if not self.active: return
        if not changed and np.array_equal(prints[:,7],self.fade): return
        self.fade = prints[:,7].copy()
        d = self.delta
        d.fill(0)
        idx,h,count = self.profiles
        # 同じ点を複数歩が踏んだ場合も、各歩の残存率を掛けた後で最大値を取る。
        np.maximum.at(d,idx,h*np.repeat(self.fade,count))
        shift = d[self.idx] if self.native is not None else d
        self.part.V[self.idx,2] = self.z0-shift
        self.part.solid_xyz[self.idx,2] = self.cut0-shift
        self.dirty = True

    def upload(self, renderer):
        if self.dirty:
            cfg=getattr(renderer,"_surface_fx",None)
            if (self.active and cfg and cfg[0].get("fluid_resident") and self.native is not None
                    and hasattr(renderer.d,"hr_resident_ground")):
                self._resident(renderer)
            else:
                renderer.replace_ground(self.part,self.topology)
            self.dirty = self.topology = False

    def _resident(self,renderer):
        """衝突のためのCPU側の高さは残し、描画用の高さ・法線はGPUで更新。"""
        run=renderer.d.hr_resident_ground
        if run.argtypes is None:
            run.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p]
            run.restype=ctypes.c_int
        renderer._bind()
        table=None
        if self.topology:
            renderer.replace_ground(self.part,True)
            table=self._records()
        mesh=renderer.mesh[self.part.name][0]
        fade=np.zeros(64,np.float32)
        fade[:len(self.fade)]=self.fade
        if not run(mesh,0 if table is None else table.size,
                   None if table is None else ptr(table),ptr(fade)):
            raise RuntimeError(renderer._err())
        renderer._cube=None
        self.upload_bytes=fade.nbytes+(0 if table is None else table.nbytes)

    def _records(self):
        # 足跡内の頂点と、法線が変わる周囲一環だけを更新。各頂点に靴と隣接辺の範囲を付ける。
        p=self.part
        points,h,count=self.profiles
        if self.native is None: points=self.idx[points]
        active=np.zeros(len(p.V),bool)
        active[points]=True
        ids=np.unique(p.T[active[p.T].any(1)])
        active[ids]=True
        faces=p.T[active[p.T].any(1)]
        edges=np.concatenate([np.roll(faces,j,axis=1) for j in range(3)])
        edges=edges[active[edges[:,0]]]
        owners=np.r_[points,edges[:,0]]
        order=np.argsort(owners,kind="stable")
        pairs=np.empty((len(order),2),np.uint32)
        pairs[:len(points),0]=np.repeat(np.arange(len(count)),count)
        pairs[:len(points),1]=h.astype(np.float32).view(np.uint32)
        pairs[len(points):]=edges[:,1:]
        starts=np.searchsorted(owners[order],ids)
        split=starts+np.bincount(np.searchsorted(ids,points),minlength=len(ids))
        rows=np.empty((len(ids),6),np.uint32)
        rows[:,0]=ids
        origin=np.c_[p.V[ids,2],p.solid_xyz[ids,2]].astype(np.float32)
        use=np.isin(self.idx,ids)
        origin[np.searchsorted(ids,self.idx[use])]=np.c_[self.z0[use],self.cut0[use]]
        rows[:,1:3]=origin.view(np.uint32)
        rows[:,3:]=1+rows.size+2*np.c_[starts,split,np.r_[starts[1:],len(order)]]
        return np.r_[np.uint32(len(rows)),rows.ravel(),pairs[order].ravel()]

    def offset(self, x, y):
        """当たりは押し込み式の近似値ではなく、画面に出す三角形と同じ線形補間で求める。"""
        x,y = np.broadcast_arrays(np.asarray(x,float),np.asarray(y,float))
        lo,hi,bottom,top = self.box
        use = (x>=lo)&(x<=hi)&(y>=bottom)&(y<=top)
        out = np.zeros(x.shape)
        if not use.any(): return out
        xy = np.c_[x[use],y[use]]
        if self.native is not None:
            roots,links,faces = self.patch
            _, parent = self.original.ray(np.c_[xy,np.full(len(xy),1000.)],[0.,0.,-1.])
            first = roots[parent]
            first[parent<0] = -1
            values = np.zeros(len(xy))
            self.native.hf_offset(len(xy),ptr(xy),ptr(first),ptr(links),ptr(faces),
                                  ptr(self.part.V),ptr(self.delta),ptr(values))
            out[use] = values
            return out
        _, tri = self.patch.ray(np.c_[xy,np.full(len(xy),1000.)],[0.,0.,-1.])
        hit = tri>=0
        if hit.any():
            face = self.patch.T[tri[hit]]
            xyz = self.patch.V[face,:2]
            ab = xyz[:,1:]-xyz[:,:1]
            uv = np.linalg.solve(ab.transpose(0,2,1),(xy[hit]-xyz[:,0])[...,None])[...,0]
            d = self.delta[face]
            out.flat[np.flatnonzero(use)[hit]] = d[:,0]+((d[:,1:]-d[:,:1])*uv).sum(1)
        return out
