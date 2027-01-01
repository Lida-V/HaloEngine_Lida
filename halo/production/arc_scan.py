"""GLBの局所回転を球面補間し、全身の異なる部品間で区間分離を調べる。"""
import ctypes as C
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation
from ..core.glb import Glb
from ..core.replay import Replay
from .execute import save

FIELDS = ("boxes","separated","coarse","inner","unresolved")


def library():
    root = Path(__file__).resolve().parents[2]
    file = root/"work/arcscan"/("halo_arcscan3.dll" if sys.platform=="win32" else
                              "libhalo_arcscan3.dylib" if sys.platform=="darwin" else "libhalo_arcscan3.so")
    if not file.is_file():
        raise FileNotFoundError("先に python engine/build_arcscan.py を実行してください")
    d = C.CDLL(str(file))
    I,P = C.c_int,C.c_void_p
    d.hp_new.argtypes = [I,P,P,I,P,I,P]
    d.hp_new.restype = P
    d.hp_free.argtypes = [P]
    d.hp_free.restype = None
    d.ha_run3.argtypes = [P,I,I,I]+[P]*8+[I,P,P,P]
    return d


class Scanner:
    def __init__(self,tri,group,ng,joint,weight,inv,*,self_pairs=False):
        self.d = library()
        self.ng = ng
        self.joint = np.ascontiguousarray(joint,np.int32)
        self.weight = np.ascontiguousarray(weight,np.float64)
        self.inv = np.ascontiguousarray(inv,np.float64)
        nv = len(joint)
        tri = np.ascontiguousarray(tri,np.int32)
        group = np.ascontiguousarray(group,np.int32)
        if (tri.shape!=(len(tri),3) or group.shape!=(len(tri),) or not 1<=ng<=256 or
            self.joint.shape!=(nv,4) or self.weight.shape!=(nv,4) or self.inv.shape!=(len(inv),3,4)
            or (tri<0).any() or (tri>=nv).any() or (group<0).any() or (group>=ng).any()
            or not np.isfinite(self.weight).all() or not np.isfinite(self.inv).all()):
            raise ValueError("曲線検査のメッシュまたは骨が不正です")
        mask = np.ones((ng,ng),bool) if self_pairs else ~np.eye(ng,dtype=bool)
        self.handle = self.d.hp_new(len(tri),tri.ctypes.data,group.ctypes.data,ng,mask.ctypes.data,nv,None)
        if not self.handle:
            raise ValueError("曲線検査の準備に失敗しました")

    def close(self):
        if self.handle:
            self.d.hp_free(self.handle)
            self.handle = None

    def interval(self,speed,mat,start,end,threads):
        nv,nj,n = len(self.joint),len(self.inv),len(mat)-1
        a = [np.ascontiguousarray(x,np.float64) for x in (speed,mat,start,end)]
        if ([x.shape for x in a]!=[(nj,2),(n+1,nj,3,4),(nv,3),(nv,3)]
            or any(not np.isfinite(x).all() for x in a) or (a[0]<0).any()):
            raise ValueError("曲線検査の区間データが不正です")
        drift = a[1][-1,0,:,3]-a[1][0,0,:,3]
        stats = np.zeros((self.ng,self.ng,8),np.int64)
        error = np.zeros(1)
        args = (self.joint,self.weight,self.inv,*a,drift)
        self.contacts = np.zeros((self.ng,self.ng),np.int64)
        code = self.d.ha_run3(self.handle,nv,nj,n,*(x.ctypes.data for x in args),threads,
                             stats.ctypes.data,error.ctypes.data,self.contacts.ctypes.data)
        if code:
            raise RuntimeError(f"全身の曲線検査に失敗 {code}")
        return stats,float(error[0]*1000)


def matrices(parent,inv,a,b,p,q,n):
    t = np.linspace(0,1,n+1)[:,None,None]
    first = Rotation.from_quat(p)
    delta = (first.inv()*Rotation.from_quat(q)).as_rotvec()
    rot = Rotation.from_rotvec((t*delta).reshape(-1,3)).as_matrix()
    world = np.tile(np.eye(4),(n+1,len(parent),1,1))
    world[:,:,:3,:3] = first.as_matrix()@rot.reshape(n+1,-1,3,3)
    world[:,:,:3,3] = a+t*(b-a)
    # 1区間を単位時間とする。親の角速度による向心項と並進との交差項を合算。
    speed = np.zeros((len(parent),2))
    speed[:,0] = np.linalg.norm(delta,axis=1)
    for i,j in enumerate(parent):
        if j<0:
            continue
        world[:,i] = world[:,j]@world[:,i]
        w,acc = speed[j]
        speed[i,0] += w
        speed[i,1] = acc+w*(w*max(np.linalg.norm(a[i]),np.linalg.norm(b[i]))+2*np.linalg.norm(b[i]-a[i]))
    return speed,(world@inv)[:,:,:3]


def morph(mesh,f):
    values = []
    for k,p in mesh.parts.items():
        v = p.V.astype(np.float64)
        for w,offset in zip(mesh.weights[k][f],p.keys.values()):
            if w:
                v += float(w)*offset.astype(np.float64)
        values.append(v)
    return np.vstack(values)


def scan(source,out,cuts,n=4,threads=6,*,self_pairs=False,frames=None,filename='arcs.json',parts=None):
    if n<2 or n>32 or n%2:
        raise ValueError("分割数は2〜32の偶数です")
    mesh = Replay(source)
    if [a+i for a,m in cuts for i in range(m)]!=list(range(mesh.frames)) or any(m<1 for a,m in cuts):
        raise ValueError("カットの範囲が再生コマと一致しません")
    g = Glb(source)
    anim, = g.j["animations"]
    skin, = g.j["skins"]
    joints = skin["joints"]
    nodes = g.j["nodes"]
    parents = {c:i for i,j in enumerate(joints) for c in nodes[j].get("children",[])}
    parent = [parents.get(j,-1) for j in joints]
    inv = g.acc(skin["inverseBindMatrices"]).reshape(-1,4,4).transpose(0,2,1).astype(float)
    tracks = {}
    for ch in anim["channels"]:
        s = anim["samplers"][ch["sampler"]]
        if s.get("interpolation","LINEAR")!="LINEAR":
            raise ValueError("全身の曲線検査はLINEAR専用です")
        key = ch["target"]["path"]
        if key not in ("rotation","weights","translation"):
            raise ValueError("未対応のアニメーション "+key)
        tracks[ch["target"]["node"],key] = g.acc(s["output"]).reshape(mesh.frames,-1)
    tr = np.stack([tracks.get((j,"translation"),np.tile(nodes[j]["translation"],(mesh.frames,1)))
                   for j in joints],1).astype(float)
    qu = np.stack([tracks[j,"rotation"] for j in joints],1)
    if parts is not None:
        mesh.parts = {k:mesh.parts[k] for k in parts}
        mesh.skin = {k:mesh.skin[k] for k in parts}
    names = list(mesh.parts)
    offsets = np.cumsum([0]+[len(p.V) for p in mesh.parts.values()])
    faces = np.cumsum([0]+[len(p.T) for p in mesh.parts.values()])
    tri = np.vstack([p.T.astype(np.int64)+offsets[i] for i,p in enumerate(mesh.parts.values())])
    group = np.repeat(np.arange(len(names)),np.diff(faces))
    probe = Scanner(tri,group,len(names),*(np.vstack(v) for v in zip(*mesh.skin.values())),inv[:,:3],self_pairs=self_pairs)
    rows = []
    try:
        for cut,size in cuts:
            start = morph(mesh,cut)
            for f in range(cut,cut+size-1):
                if frames is not None:
                    if f not in frames:
                        continue
                    start = morph(mesh,f)
                end = morph(mesh,f+1)
                speed,mat = matrices(parent,inv,tr[f],tr[f+1],qu[f],qu[f+1],n)
                if not np.allclose(mat[::n],mesh.matrices[f:f+2],rtol=0,atol=1e-8):
                    raise ValueError("再生と曲線検査の関節が一致しません")
                stats,error = probe.interval(speed,mat,start,end,threads)
                start = end
                diag = stats[np.arange(len(names)),np.arange(len(names)),:5].sum(0)
                totals = dict(zip(FIELDS,(stats[:,:,:5].sum((0,1))-diag).tolist()))
                own = dict(zip(FIELDS,diag.tolist()))
                if self_pairs:
                    own['touch_only'] = int(probe.contacts.sum())
                pairs = []
                for i,j in zip(*np.where(stats[:,:,0]>stats[:,:,1])):
                    values = stats[i,j].tolist()
                    pair = dict(parts=[names[i],names[j]],**dict(zip(FIELDS,values)))
                    if i==j:
                        pair["touch_only"] = int(probe.contacts[i,j])
                    if pair["inner"]:
                        a,b,t = values[5:]
                        pair["witness"] = [int(a-faces[i]),int(b-faces[j]),f+t/n]
                    pairs.append(pair)
                rows.append(dict(frame=f,max_error_mm=error,pairs=pairs,self_pairs=own,**totals))
                print(f,totals,own,flush=True)
    finally:
        probe.close()
    summary = dict(parts=len(names),triangles=len(tri),segments=len(rows),divisions=n,
                   max_error_mm=max((x["max_error_mm"] for x in rows),default=0.),
                   **{k:sum(x[k] for x in rows) for k in FIELDS})
    if self_pairs:
        summary["self_pairs"] = {k:sum(x["self_pairs"][k] for x in rows) for k in (*FIELDS,"touch_only")}
    save(out/filename,dict(summary=summary,intervals=rows))
    return summary


def check():
    """回転中の1/4でだけ交差する面と、中点までの分割では未確定となる例。"""
    x = np.sqrt(.5)
    v = np.array([[x-.1,x-.1,0],[x+.1,x-.1,0],[x,x+.1,0],
                  [.98,0,-.03],[1.02,0,-.03],[1,0,.03]])
    inv = np.tile(np.eye(4),(2,1,1))
    t = np.zeros((2,3))
    q = np.array([[0,0,0,1],[0,0,0,1]])
    p = np.array([[0,0,0,1],[0,0,1,0]])
    j = np.zeros((6,4),int)
    j[3:,0] = 1
    weight = np.zeros((6,4))
    weight[:,0] = 1.
    probe = Scanner(np.arange(6).reshape(2,3),[0,1],2,j,weight,inv[:,:3])
    try:
        for n,field in ((2,4),(4,3)):
            speed,mat = matrices([-1,0],inv,t,t,q,p,n)
            stats,_ = probe.interval(speed,mat,v,v,2)
            if stats[0,1,field]!=1 or (n==4 and stats[0,1,7]!=1):
                raise ValueError("回転の途中だけの交差を判別できません")
        v[:3,2] += 1
        if probe.interval(speed,mat,v,v,1)[0][0,1,2:5].any():
            raise ValueError("離れた三角形を誤検出しました")
    finally:
        probe.close()

