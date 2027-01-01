"""他の人物との姿勢接触。体幹は固定し、髪・裾・手足を骨ごとに逃がす。"""
import math
import numpy as np
from . import native

PROBE=np.dtype([("bone","i4"),("kind","i4"),("at","f4",3),("radius","f4")])
KINDS=("body","arm","leg","hair","cloth")


def probes(st):
    from ..modeling.weights import output_skin
    rig=st.rig
    kind=np.zeros(len(rig.names),np.int32)
    for i,name in enumerate(rig.names):
        if name.startswith(("Forearm.","Hand.","UpperArm.","ElbowBend.")):kind[i]=1
        elif name.startswith(("Foot.","Toes.","LowerLeg.","UpperLeg.")):kind[i]=2
    for chain in st.base.chains:
        for name in chain["bones"]:
            if name in rig.i:kind[rig.i[name]]=3 if chain.get("kind")=="hair" else 4
    rows=[]
    # 指先と足先まで連続した小球を置く。手首・足首は実際の末端の骨に従う。
    for i,name in enumerate(rig.names):
        k=kind[i]
        if k not in (1,2):continue
        radius=.036 if k==1 else .048
        if name.startswith(("Hand.","Foot.")):radius=.045
        a,b=rig.H[i],rig.T[i]
        count=max(2,math.ceil(np.linalg.norm(a-b)*st.scale/(radius*1.25))+1)
        for p in np.linspace(a,b,count):
            rows.append((i,k,p,radius))
    for name,radius in (("Head",.108),("Chest",.12),("Pelvis",.12)):
        if name in rig.i:
            i=rig.i[name]
            rows.append((i,0,(rig.H[i]+rig.T[i])*.5,radius))
    # 房・裾・袖は実際の衣装の頂点を小区画に分け、主な骨ごとに代表点を取る。
    chunks=[]
    for part in st.base.parts.values():
        if not part.W or not any(m.role in ("hair","cloth") for m in part.mats):continue
        j,w=output_skin(part,rig.i)
        bone=j[np.arange(len(j)),w.argmax(axis=1)]
        active=kind[bone]>0
        if active.any():chunks.append(np.column_stack((bone[active],part.V[active])))
    if chunks:
        cloud=np.concatenate(chunks)
        b=cloud[:,0].astype(int)
        xyz=cloud[:,1:]
        grid=np.floor(xyz*st.scale/.068)
        groups,inv=np.unique(np.column_stack((b,grid)),axis=0,return_inverse=True)
        inv=inv.ravel()
        centers=np.column_stack([np.bincount(inv,weights=v) for v in xyz.T])/np.bincount(inv)[:,None]
        for i,p in zip(groups[:,0].astype(int),centers):
            rows.append((i,3 if kind[i]==3 else 4,p,.034))
    return np.array(rows,dtype=PROBE)


def positions(a,matrices):
    m=matrices[a["bone"]].astype(float)
    return np.einsum("nij,nj->ni",m[:,:,:3],a["at"])+m[:,:,3]


def pair(a,A,b,B,axis,hits,depth):
    if native.LIB:
        return native.LIB.ws_pair(len(a),a.ctypes.data,A.ctypes.data,len(b),b.ctypes.data,B.ctypes.data,
                                  axis[0],axis[1],hits.ctypes.data,depth.ctypes.data)
    # バイナリのない端末では同じ順番で押し戻す。
    from scipy.spatial import cKDTree
    total=0
    for step in range(4):
        x,y=positions(a,A),positions(b,B)
        pairs=cKDTree(y).query_ball_point(x,.25,return_sorted=True)
        count=0
        for i,near in enumerate(pairs):
            for j in near:
                u,v=a[i],b[j]
                d=x[i]-y[j]
                r=float(u["radius"]+v["radius"])
                if d@d>=r*r:continue
                w,h=[(0,1,1,2,2)[q["kind"]] for q in (u,v)]
                if not w+h:continue
                s=d@axis
                amount=math.sqrt(max(0.,r*r-d@d+s*s))-s
                if amount<.00001:continue
                if not step:
                    hits[u["kind"],v["kind"]]+=1
                    total+=1
                count+=1
                depth[step]=max(depth[step],amount)
                if step==3:continue
                change=axis*(min(.035,amount+.00002)/(w+h))
                for tab,cloud,pose,bone,delta in ((a,x,A,u["bone"],change*w),(b,y,B,v["bone"],-change*h)):
                    pose[bone,:,3]+=delta
                    cloud[tab["bone"]==bone]+=delta
        if not count:break
    return total


class Contacts:
    def __init__(self,actors):
        from .triangles import Surface
        self.surfaces=[Surface(p.st) for p in actors]
        self.faces=np.zeros((2,2),np.int32)
        self.correction=0.
        self.tabs=[probes(p.st) for p in actors]
        self.hits=np.zeros((5,5),np.int32)
        self.depth=np.zeros(4,np.float64)

    def solve(self,actors,poses):
        from .triangles import separate
        self.faces.fill(0)
        self.correction=0.
        pairs=[]
        self.hits.fill(0)
        self.depth.fill(0)
        for i,p in enumerate(actors):
            for j in range(i):
                other=actors[j]
                distance=math.dist(p.pos,other.pos)
                if distance>2.25:continue
                axis=np.array([*(p.pos-other.pos),0.])/distance if distance>.00001 else np.array([1.,0.,0.])
                if i>0 and j>0 and abs(p.z-other.z)>max(p.height,other.height):continue
                if not distance and j==0 and abs(p.z-other.floor_height())>p.height:continue
                if not all(m.dtype==np.float32 and m.flags.c_contiguous and m.shape[1:]==(3,4)
                           for m in (poses[i],poses[j])):raise ValueError("接触用の骨行列の型が不正です")
                pair(self.tabs[i],poses[i],self.tabs[j],poses[j],axis,self.hits,self.depth)
                pairs.append((i,j,axis))
        for _ in range(1 if len(pairs)<2 else 4):
            change=0.
            for i,j,axis in pairs:
                change+=separate(self.surfaces[i],poses[i],self.surfaces[j],poses[j],axis,self.faces)
            self.correction+=change
            if not change:break
        return poses
