# Copyright (c) 2026 Lida
"""髪と裾の雨受け。骨の重みと形の補正を一度だけ疎行列にまとめておく。"""
from functools import cached_property

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

HAIR, HEM, ORNAMENT = 4, 5, 6
BLOCK = 64


def part_kind(name):
    """製作部品と既存素体で共有する分類。Hair.Crown は髪そのもの。"""
    n = name.casefold()
    compact = n.replace("_","").replace(".","").replace("-","").replace(" ","")
    if n.startswith("crown_") or any(w in compact for w in
            ("hairornament","hairaccessory","hairclip","hairpin","hairband",
             "hairbow","hairribbon","hairtie","tiara","髪飾り","髪留め","ティアラ")):
        return ORNAMENT
    if n.startswith(("hair.", "hair_", "head_ponytail", "halo_hair")) or n=="hair" or "髪" in n:
        return HAIR
    if any(w in n for w in ("skirt", "gown_tier", "hem_", "_hem", "裾", "スカート")):
        return HEM
    return 0


def cutout(material,name):
    """描画と雨の共通判定。α画像の下位半分は穴とする。"""
    tex = material.texture
    return (tex is not None and tex.ndim==3 and tex.shape[2]==4 and
            (material.role=="hair" or bool(part_kind(name))))


def _faces(part, chains):
    # 旧素材は役割が全て skin のものもある。骨にわずかに連動するだけの
    # 靴などは拾わず、役割や部品名のない服は揺れの骨が支配する面だけを使う。
    kind = part_kind(part.name)
    codes = np.zeros(len(part.T), np.uint32)
    for code, names in chains.items():
        weights = [part.W[name] for name in names if name in part.W]
        if weights:
            codes[np.sum(weights, axis=0)[part.T].mean(1) > .5] = code
    for i, material in enumerate(part.mats):
        mask = part.mat == i
        if not material.visible or material.alpha < .5:
            codes[mask] = 0
        elif kind:
            codes[mask] = kind
        elif material.role == "hair":
            codes[mask] = HAIR
    return codes


class Garment:
    """各行は頂点、各列は骨の行列の列。変形前の座標×重みを保持。"""
    def __init__(self, base):
        self.base = base
        chains = {kind: [b for c in base.chains if c.get("kind")==name for b in c["bones"]]
                  for name,kind in (("hair", HAIR), ("skirt", HEM))}
        parts, faces, codes, verts, masks = [], [], [], [], []
        lookup = {}
        self.masks = []
        self.extra = np.empty(0,np.float64)
        size = 0
        for part in base.parts.values():
            if not part.W or not len(part.T):
                continue
            c = _faces(part, chains)
            if not c.any():
                continue
            ids = np.zeros(len(c),np.uint32)
            for i,mat in enumerate(part.mats):
                if not cutout(mat,part.name) or not c[part.mat==i].any():
                    continue
                key = id(mat.texture),mat.alpha
                if key not in lookup:
                    solid = mat.texture[:,:,3].astype(np.float32)*(np.float32(mat.alpha)/255)>=.5
                    if not solid.any():
                        lookup[key] = -1
                    elif solid.all():
                        lookup[key] = 0
                    else:
                        self.masks.append(solid)
                        lookup[key] = len(self.masks)
                if lookup[key]<0:
                    c[part.mat==i] = 0
                else:
                    ids[part.mat==i] = lookup[key]
            if not c.any():
                continue
            masks.append(ids[c>0])
            idx,t = np.unique(part.T[c>0].ravel(), return_inverse=True)
            faces.append(t.reshape(-1,3)+size)
            codes.append(c[c>0])
            verts.append(part.V[idx])
            parts.append((part,idx,size))
            size += len(idx)
        self.faces = np.empty((0,3),np.int32)
        self.codes = np.empty(0,np.uint32)
        self.keys = {}
        if not size:
            return
        # 近い面を64面ずつまとめ、CPU/GPU で同じ順序を保つ。
        t = np.concatenate(faces)
        v = np.concatenate(verts)
        order = cKDTree(v[t].mean(1),leafsize=BLOCK).indices
        self.faces = t[order].astype(np.int32)
        self.codes = np.concatenate(codes)[order]
        self.mask_ids = np.concatenate(masks)[order]
        self.packed = self.codes | (self.mask_ids<<8)
        if self.masks:
            self.uv = np.zeros((size,2),np.float32)
            for part,idx,offset in parts:
                if part.uv is not None:
                    self.uv[offset:offset+len(idx)] = part.uv[idx]
            self.extra = self._pack()
        rows, cols, data = [], [], []
        for part,idx,offset in parts:
            # 描画側と同じ上位4本とし、元の部品は変更しない。
            w = np.stack([a[idx] for a in part.W.values()],1)
            pick = np.argsort(-w,axis=1)[:,:4]
            w = np.take_along_axis(w,pick,axis=1)
            i,k = np.nonzero(w>0)
            j = np.array([base.rig.i[b] for b in part.W])[pick[i,k]]
            rows.append(np.repeat(i+offset,4))
            cols.append((j[:,None]*4+np.arange(4)).ravel())
            data.append((w[i,k,None]*np.c_[v[i+offset],np.ones(len(i))]).ravel())
            for key,delta in part.keys.items():
                d = delta[idx[i]]
                use = (abs(d)>1e-7).any(1)
                if use.any():
                    r = np.repeat(i[use]+offset,3)
                    c = (j[use,None]*4+np.arange(3)).ravel()
                    a = (w[i[use],k[use],None]*d[use]).ravel()
                    self.keys.setdefault(key,[]).append((r,c,a))
        def sparse(r,c,a):
            m = csr_matrix((np.concatenate(a).astype(np.float32),(np.concatenate(r),np.concatenate(c))),
                           shape=(size,len(base.rig.H)*4))
            m.eliminate_zeros()
            return m
        self.skin = sparse(rows,cols,data)
        self.keys = {key:sparse(*zip(*values)) for key,values in self.keys.items()}

    def _pack(self):
        # GPU の静的領域。UV、枚数、各画像の幅・高さ・開始位置、1画素1ビット。
        meta = np.zeros((len(self.masks),4),np.uint32)
        offset = len(self.uv)+1+2*len(meta)
        bits = []
        for row,mask in zip(meta,self.masks):
            row[:3] = mask.shape[1],mask.shape[0],offset
            b = np.packbits(mask,bitorder="little")
            bits.append(np.pad(b,(0,-len(b)%8)).view(np.float64))
            offset += len(bits[-1])
        return np.concatenate([self.uv.view(np.float64).ravel(),[len(meta)],
                               meta.view(np.float64).ravel(),*bits])

    def solid(self,f,u,v):
        ids = self.mask_ids[f]
        keep = np.ones(len(f),bool)
        for i in np.unique(ids[ids!=0]):
            q = ids==i
            a,b,c = self.uv[self.faces[f[q]]].transpose(1,0,2)
            uv = (a+(b-a)*u[q,None]+(c-a)*v[q,None]).astype(np.float32)
            mask = self.masks[i-1]
            h,w = mask.shape
            x,y = ((uv-np.floor(uv))*np.array([w,h],np.float32)).astype(np.int64).T
            keep[q] = mask[y%h,x%w]
        return keep

    def pose(self,D,P,root,f,weights,drive):
        if not len(self.codes):
            return np.empty((0,3),np.float32)
        matrices = self.base.rig.matrices(D,P,f,root).transpose(0,2,1).reshape(-1,3)
        points = self.skin @ matrices
        for key,delta in self.keys.items():
            def weight(w):
                a = w.get(key,0.)
                return float(a[f] if np.ndim(a) else a)
            value = weight(weights)+weight(drive)
            if abs(value)>1e-4:
                points += value * (delta @ matrices)
        return points


class Surface:
    """1時刻分の世界座標。CPU では鉛直線と重なる区画だけ三角形を展開。"""
    def __init__(self, garment, points):
        self.garment, self.points = garment, points

    @cached_property
    def triangles(self):
        return self.points[self.garment.faces], self.garment.codes

    @cached_property
    def bounds(self):
        ids = self.garment.faces.ravel()
        start = np.arange(0,len(ids),3*BLOCK)
        x,y = (np.take(v,ids) for v in self.points[:,:2].T)
        return (np.minimum.reduceat(x,start),np.maximum.reduceat(x,start),
                np.minimum.reduceat(y,start),np.maximum.reduceat(y,start))

    def apply(self,xy,top,kind,ceiling,previous):
        faces = self.garment.faces
        if not len(faces) or not len(xy):
            return
        x,y = xy.T
        a,b,c,d = self.bounds
        rows = np.flatnonzero((x>=a.min())&(x<=b.max())&(y>=c.min())&(y<=d.max()))
        if not len(rows):
            return
        X,Y = x[rows,None],y[rows,None]
        r,block = np.nonzero((X>=a)&(X<=b)&(Y>=c)&(Y<=d))
        if not len(r):
            return
        ids = (block[:,None]*BLOCK+np.arange(BLOCK)).ravel()
        valid = ids<len(faces)
        f = ids[valid]
        row = np.repeat(rows[r],BLOCK)[valid]
        tri = self.points[faces[f]]
        A,B,C = tri.transpose(1,2,0)
        e,h = B-A,C-A
        det = e[0]*h[1]-h[0]*e[1]
        good = abs(det)>1e-12
        det[~good] = 1.
        dx,dy = x[row]-A[0],y[row]-A[1]
        u,v = (dx*h[1]-dy*h[0])/det,(e[0]*dy-e[1]*dx)/det
        good &= (u>=0)&(v>=0)&(u+v<=1)
        z = A[2]+u*e[2]+v*h[2]
        if ceiling is not None:
            rise = np.maximum(0.,(tri[:,:,2]-previous.points[faces[f],2]).max(1))
            good &= z<=ceiling[1][row]+rise+.00001
        hit = good & (z>top[row])
        if hit.any() and getattr(self.garment,"masks",None):
            hit[hit] = self.garment.solid(f[hit],u[hit],v[hit])
        if hit.any():
            row,f,z = row[hit],f[hit],z[hit]
            # 最高の交点を採用。同じ高さなら面番号の小さい方を優先。
            pick = np.lexsort((-z,row))
            idx = pick[np.r_[True,np.diff(row[pick])!=0]]
            top[row[idx]],kind[row[idx]] = z[idx],self.garment.codes[f[idx]]
