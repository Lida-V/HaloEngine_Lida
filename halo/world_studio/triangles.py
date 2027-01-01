"""人物間の服・髪。変形後の三角形を比較し、姿勢全体を水平に離す。"""
import numpy as np
from . import native

SKIN=np.dtype([("p","f8",3),("w","f8",4),("bone","i4",4)])


class Surface:
    def __init__(self,st):
        from ..modeling.weights import output_skin
        verts,faces=[],[]
        offset=0
        for part in st.base.parts.values():
            if not part.W:continue
            kind=np.array([{"hair":0,"cloth":1}.get(m.role,-1) for m in part.mats])[part.mat]
            keep=kind>=0
            if not keep.any():continue
            j,w=output_skin(part,st.rig.i)
            used,indices=np.unique(part.T[keep],return_inverse=True)
            s=np.empty(len(used),SKIN)
            s["p"],s["w"],s["bone"]=part.V[used],w[used],j[used]
            if not np.allclose(s["w"].sum(1),1,atol=1e-5) or np.any(s["w"]<0):
                raise ValueError("接触面のスキン重みが不正です")
            verts.append(s)
            faces.append(np.column_stack((indices.reshape(-1,3)+offset,kind[keep])))
            offset+=len(used)
        self.v=np.concatenate(verts) if verts else np.empty(0,SKIN)
        self.faces=np.ascontiguousarray(np.vstack(faces),np.int32) if faces else np.empty((0,4),np.int32)
        self.size=len(st.rig.names)
        if (self.v["bone"]>=self.size).any() or (self.v["bone"]<0).any():
            raise ValueError("接触面の骨番号が不正です")
        # 骨ごとの外接箱を変換した包絡には、重み付きの全頂点も含まれる。
        lo=np.full((self.size,3),np.inf)
        hi=-lo
        i,j=np.nonzero(self.v["w"])
        bones=self.v["bone"][i,j]
        np.minimum.at(lo,bones,self.v["p"][i])
        np.maximum.at(hi,bones,self.v["p"][i])
        self.ids=np.unique(bones)
        self.center=(hi[self.ids]+lo[self.ids])*.5
        self.half=(hi[self.ids]-lo[self.ids])*.5

    def bounds(self,m):
        if m.shape!=(self.size,3,4):raise ValueError("接触面と骨数が一致しません")
        q=m[self.ids]
        c=np.einsum("ijk,ik->ij",q[:,:,:3],self.center)+q[:,:,3]
        r=np.einsum("ijk,ik->ij",abs(q[:,:,:3]),self.half)
        return (c-r).min(0)-.0001,(c+r).max(0)+.0001

    def skin(self,m):
        if m.shape!=(self.size,3,4):raise ValueError("接触面と骨数が一致しません")
        if native.LIB:
            m=np.ascontiguousarray(m,np.float32)
            out=np.empty((len(self.v),3))
            native.LIB.ws_skin(len(out),self.v.ctypes.data,m.ctypes.data,out.ctypes.data)
            return out
        q=np.einsum("ij,ijkl->ikl",self.v["w"],m[self.v["bone"]])
        return np.einsum("ijk,ik->ij",q[:,:,:3],self.v["p"])+q[:,:,3]


def overlaps(x,y):
    a,b=np.roll(x,-1,axis=0)-x,np.roll(y,-1,axis=0)-y
    n,m=np.cross(a[0],a[1]),np.cross(b[0],b[1])
    if min(n@n,m@m)<1.e-28:return False
    axes=np.vstack((n,m,np.cross(a[:,None],b).reshape(-1,3),np.cross(n,a),np.cross(m,b)))
    p,q=x@axes.T,y@axes.T
    return np.all(np.maximum(p.min(0),q.min(0))-np.minimum(p.max(0),q.max(0))<=1.e-8*np.linalg.norm(axes,axis=1))


def intersect(x,a,y,b,axis,hits):
    if not len(a) or not len(b):return 0.
    if native.LIB:
        return native.LIB.ws_faces(len(a),x.ctypes.data,a.ctypes.data,len(b),y.ctypes.data,b.ctypes.data,
                                   axis[0],axis[1],hits.ctypes.data)
    from scipy.spatial import cKDTree
    u,v=x[a[:,:3]],y[b[:,:3]]
    lo,hi=v.min(1)-1.e-8,v.max(1)+1.e-8
    tree=cKDTree((lo+hi)*.5)
    size=(hi-lo).max()*.5
    al,ah=u.min(1),u.max(1)
    push=0.
    for i in np.flatnonzero(((al<=hi.max(0))&(ah>=lo.min(0))).all(1)):
        ids=tree.query_ball_point((al[i]+ah[i])*.5,size+(ah[i]-al[i]).max()*.5,p=np.inf)
        for j in ids:
            if np.any(lo[j]>ah[i]) or np.any(hi[j]<al[i]):continue
            if overlaps(u[i],v[j]):
                hits[a[i,3],b[j,3]]+=1
                push=max(push,(v[j]@axis).max()-(u[i]@axis).min()+.00025)
    return push


def separate(a,A,b,B,axis,hits):
    if not len(a.faces) or not len(b.faces):return 0.
    lo,hi=a.bounds(A)
    l,h=b.bounds(B)
    if np.any(lo>h) or np.any(l>hi):return 0.
    x,y=a.skin(A),b.skin(B)
    if np.any(x.min(0)>y.max(0)) or np.any(y.min(0)>x.max(0)):return 0.
    total=0.
    for step in range(4):
        push=intersect(x,a.faces,y,b.faces,axis,hits if not step else np.zeros_like(hits))
        if not push:break
        # 次の面に突き当たる厚い重なりだけ、全頂点の投影範囲で分離を保証。
        if step==3:push=(y@axis).max()-(x@axis).min()+.00025
        delta=axis*(.5*push)
        A[:,:,3]+=delta
        B[:,:,3]-=delta
        total+=push
        x+=delta
        y-=delta
    return total
