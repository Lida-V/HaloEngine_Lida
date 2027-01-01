"""EI03 3D・倍精度・決定性を有効にした公式C版。明示選択時にだけロード。"""
import ctypes as ct
from pathlib import Path
import weakref

import numpy as np

from .world import RigidWorld
from .shapes import Contact, quat_to_mat

VERSION = "0.36.1+c.0"
P = ct.c_void_p
D = np.ctypeslib.ndpointer(dtype=np.float64,flags=("C_CONTIGUOUS","ALIGNED"))


def load(path=None, expected=VERSION, *, parallel=False):
    if path is None:
        from ..integration.runtime import bridge
        path=bridge(parallel=parallel)
    path=Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"physics.backend=rapier が未導入です。halo を使用可能です: {path}")
    try:
        lib = ct.CDLL(str(path))
    except OSError as exc:
        raise RuntimeError(f"physics.backend=rapier の依存ファイルまたはCPU形式を確認してください。halo を使用可能です: {path}") from exc
    for name, ret, args in [
        ("ei_version",ct.c_char_p,[]),("ei_error",ct.c_char_p,[]),
        ("ei_free",None,[P]),("ei_new",P,[D,ct.c_int]),
        ("ei_add",ct.c_int,[P,ct.c_int,D,ct.c_bool,ct.c_bool,P,ct.c_size_t,P,ct.c_size_t]),
        ("ei_step",ct.c_int,[P,D,ct.c_size_t]),("ei_divide",ct.c_int,[P,ct.c_int]),
        ("ei_link",ct.c_int,[P,ct.c_size_t,ct.c_size_t,D,D]),
        ("ei_contacts",ct.c_int,[P,D,ct.c_size_t])]:
        if not hasattr(lib,name):
            raise RuntimeError(f"RapierのABI違い。{name} がありません")
        f=getattr(lib,name)
        f.restype, f.argtypes = ret,args
    if lib.ei_version()!=expected.encode():
        raise RuntimeError(f"Rapierの版・ABI・倍精度・決定性を確認してください。必要な版 {expected}")
    return lib


def _rotations(poses):
    """各剛体の回転を一度求め、組の両端を同じ順序で世界座標へ変換する。"""
    q = poses[:, 3:7]
    norm = np.sqrt((q[:, None, :] @ q[:, :, None])[:, 0, 0])
    tiny = norm < 1e-12
    norm[tiny] = 1.
    unit = q / norm[:, None]
    unit[tiny] = (1., 0., 0., 0.)
    w, x, y, z = unit.T
    m = np.empty((len(q), 3, 3))
    m[:, 0, 0], m[:, 0, 1], m[:, 0, 2] = 1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)
    m[:, 1, 0], m[:, 1, 1], m[:, 1, 2] = 2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)
    m[:, 2, 0], m[:, 2, 1], m[:, 2, 2] = 2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)
    return m


def _contact_points(poses, rows, m=None):
    if m is None:
        m=_rotations(poses)
    i, j = rows[:, :2].astype(np.intp).T
    a = poses[i, :3] + (m[i] @ rows[:, 2:5, None])[:, :, 0]
    b = poses[j, :3] + (m[j] @ rows[:, 5:8, None])[:, :, 0]
    return (a+b)*.5


class RapierWorld(RigidWorld):
    @classmethod
    def from_spec(cls,spec):
        unsupported=set(spec)&{"velocity_iterations","position_iterations","baumgarte","slop","ccd_ratio"}
        if unsupported:
            raise ValueError(f"rapier では指定できない halo 専用の項目 {sorted(unsupported)}")
        for name in ("ccd","sleep_enabled"):
            if name in spec and type(spec[name]) is not bool:
                raise ValueError(f"{name} は真偽値で指定してください")
        return super().from_spec(spec)

    def __init__(self, *, workers=0, **kw):
        super().__init__(**kw)
        if self.dt!=1/120 or self.ccd_max_substeps>64:
            raise ValueError("rapierは120 Hz、ccd_max_substepsは1〜64")
        if type(workers)!=int or not 0<=workers<=32:
            raise ValueError("workers は0（ビルドの既定）または1〜32")
        self.lib = load(parallel=workers>1)
        self.handle = self.lib.ei_new(np.ascontiguousarray(self.gravity),self.ccd_max_substeps)
        if not self.handle:
            raise RuntimeError("Rapierの初期化に失敗")
        self._release = weakref.finalize(self,self.lib.ei_free,self.handle)
        self.workers=1
        if hasattr(self.lib,"ei_workers"):
            self.lib.ei_workers.argtypes=[P,ct.c_int]
            self.lib.ei_workers.restype=ct.c_int
            self.workers=self.lib.ei_workers(self.handle,workers)
        if self.workers<1 or (workers and self.workers!=workers):
            self.close()
            raise RuntimeError("指定した並列版を初期化できません。ビルドを確認し、別版とはプロセスを分けてください")
        self._pairs = np.empty((32,13))
        self._poses = np.empty((0,14))
        self._links = []
        self.divisions = 1
        self.contact_samples = []

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.close()

    def _check_owner(self):
        owner=getattr(self,"_stream_thread",None)
        if owner is not None:
            from threading import current_thread
            if owner is not current_thread():
                raise RuntimeError("先行計算中のワールドはストリームから使用してください")

    def close(self):
        self._check_owner()
        self._release()

    def _check(self):
        self._check_owner()
        if not self._release.alive:
            raise RuntimeError("終了済みのRapierです")

    def _fail(self):
        err = self.lib.ei_error()
        self.close()
        raise RuntimeError(f"Rapier: {err!r}")

    def add_body(self, b):
        self._check()
        shape=b.shape
        if shape.kind not in ("sphere","box","plane","mesh","heightfield"):
            raise ValueError(f"rapier未対応の形状 {shape.kind}")
        super().add_body(b)
        try:
            self._insert(b)
        except Exception:
            self.close()
            raise
        return b

    def _insert(self,b):
        s=b.shape
        pos=b.pos
        vertices=faces=None
        if s.kind=="sphere":
            kind,size=0,[s.radius,0,0]
        elif s.kind=="box":
            kind,size=1,s.half_extents
        elif s.kind=="plane":
            kind,size=2,s.normal
            pos=b.pos+quat_to_mat(b.rot)@s.normal*s.offset
        else:
            kind,size=3,[0,0,0]
            if s.kind=="mesh":
                vertices,faces=s.V,s.T
            else:
                if s.grid is None:
                    raise ValueError("rapierの地形は範囲の決まったgridを指定してください")
                y,x=np.indices(s.grid.shape)
                vertices=np.column_stack((s.origin[0]+x.ravel()*s.cell_size,
                                          s.origin[1]+y.ravel()*s.cell_size,s.grid.ravel()))
                w=s.grid.shape[1]
                a=(y[:-1,:-1]*w+x[:-1,:-1]).ravel()
                faces=np.vstack((np.stack([a,a+1,a+w],1),np.stack([a+1,a+w+1,a+w],1)))
            vertices=np.ascontiguousarray(vertices,dtype=np.float64)
            faces=np.ascontiguousarray(faces,dtype=np.uint32)
            if not np.isfinite(vertices).all() or faces.max()>=len(vertices):
                raise ValueError("静止メッシュの頂点または面番号が不正です")
        data=np.r_[pos,b.rot,b.vel,b.ang_vel,size,b.mass,b.restitution,b.friction,
                   b.linear_damping,b.angular_damping,b.gravity_scale].astype(np.float64)
        if data.shape!=(22,) or not np.isfinite(data).all():
            raise ValueError("不正な剛体データ")
        mesh=(vertices.ctypes.data,len(vertices),faces.ctypes.data,len(faces)) if kind==3 else (None,0,None,0)
        if self.lib.ei_add(self.handle,kind,data,self.ccd,self.solver.sleep_enabled,*mesh):
            self._fail()

    def add_joint(self,joint):
        raise ValueError("rapierはlinkで球関節を指定してください")

    def link(self,i,j,a,b):
        self._check()
        if not (0<=i<len(self.bodies) and 0<=j<len(self.bodies) and i!=j):
            raise ValueError("関節の剛体番号")
        a,b=(np.ascontiguousarray(v,dtype=float) for v in (a,b))
        if a.shape!=(3,) or b.shape!=(3,) or not np.isfinite([a,b]).all():
            raise ValueError("関節のローカル座標")
        if self.lib.ei_link(self.handle,i,j,a,b):
            self._fail()
        self._links.append((i,j,a,b))

    def _contact_rows(self):
        n=self.lib.ei_contacts(self.handle,self._pairs,len(self._pairs))
        if n>len(self._pairs):
            self._pairs=np.empty((n,13))
            n=self.lib.ei_contacts(self.handle,self._pairs,n)
        if n<0 or not np.isfinite(self._pairs[:n]).all():
            self._fail()
        return self._pairs[:n]

    def _contacts(self):
        n=len(self._contact_rows())
        # 接触の少ない場面では全身分の回転行列を作らない。
        if n>=16 and n*16>=len(self._poses):
            rows=self._pairs[:n]
            points=_contact_points(self._poses,rows)
            return [Contact(i,j,point,row[8:11].copy(),max(0.,-row[12]),jn=row[11])
                    for (i,j),point,row in zip(rows[:,:2].astype(np.intp).tolist(),points,rows)]
        contacts=[]
        for row in self._pairs[:n]:
            i,j=map(int,row[:2])
            a,b=self._poses[i],self._poses[j]
            p=a[:3]+quat_to_mat(a[3:7])@row[2:5]
            q=b[:3]+quat_to_mat(b[3:7])@row[5:8]
            contacts.append(Contact(i,j,(p+q)*.5,row[8:11].copy(),max(0.,-row[12]),jn=row[11]))
        return contacts

    def _step_fixed(self,dt):
        self._check()
        n=len(self.bodies)
        if len(self._poses)!=n:
            self._poses=np.empty((n,14))
        # 重心が動かない高速回転にも対応。外側の時刻と通知は120 Hz。
        speed=max((float(b.ang_vel @ b.ang_vel) for b in self.bodies
                   if not b.is_static and b.shape.kind=="box"), default=0.)**.5
        divisions=min(self.ccd_max_substeps,max(1,int(np.ceil(speed*dt/.10)))) if self.ccd else 1
        if divisions!=self.divisions:
            if self.lib.ei_divide(self.handle,divisions):
                self._fail()
            self.divisions=divisions
        self.contact_samples=[]
        pairs={}
        for index in range(divisions):
            if self.lib.ei_step(self.handle,self._poses,n) or not np.isfinite(self._poses).all():
                self._fail()
            for c in self._contacts():
                self.contact_samples.append((index/divisions,c))
                key=(c.a_idx,c.b_idx)
                if key not in pairs or pairs[key].jn<c.jn:
                    pairs[key]=c
        self.last_contacts=list(pairs.values())
        if self.contact_listener:
            self.contact_listener.begin(self,self.last_contacts)
        for b,row in zip(self.bodies,self._poses):
            if b.is_static: continue
            b.pos[:],b.rot[:],b.vel[:],b.ang_vel[:]=row[:3],row[3:7],row[7:10],row[10:13]
            b.sleeping=bool(row[13])
        if self.contact_listener:
            self.contact_listener.end(self,self.last_contacts)
        if self.last_contacts:
            self.max_penetration=max(self.max_penetration,max(c.depth for c in self.last_contacts))
        self.step_count+=1
        self.time=self.step_count*self.dt

    def simulate(self,*args,**kwargs):
        result=super().simulate(*args,**kwargs)
        result.update(backend="rapier",ccd_hits=None)
        return result


def _peak_depth(rows):
    """各組で最大力積の最初の接触だけを使う。細分時もContactを全件生成しない。"""
    key=(rows[:,0].astype(np.int64)<<32) | rows[:,1].astype(np.int64)
    # lexsort は安定。力積の符号を反転し、同率なら元の時間順を保つ。
    order=np.lexsort((-rows[:,9],key))
    key=key[order]
    first=np.r_[True,key[1:]!=key[:-1]]
    return rows[order[first],8].max()


class ShardWorld(RapierWorld):
    """大量の破片用。初回のstepで動的剛体の配列を連続領域へ結び直す。
    以後はBodyの配列を差し替えない。読み取りはbody.pos、transforms、contact_rowsから。
    contact_rowsの列は i,j,位置3,法線3,深さ,力積,刻み内の時刻。各刻みを保持できる。
    """
    def __init__(self, **kw):
        super().__init__(**kw)
        self._state = np.empty((0,14))
        self._dynamic = []
        self._static_ids = np.empty(0,np.intp)
        self._box_ids = np.empty(0,np.intp)
        self.contact_rows = np.empty((0,11))
        self._matrices = None

    def prepare(self):
        self._check()
        n = len(self.bodies)
        if len(self._state)==n:
            return
        state = np.empty((n,14))
        boxes, fixed = [], []
        self._dynamic = []
        for i,b in enumerate(self.bodies):
            row = state[i]
            row[:3],row[3:7],row[7:10],row[10:13],row[13] = b.pos,b.rot,b.vel,b.ang_vel,b.sleeping
            if b.is_static:
                fixed.append(i)
                continue
            b.pos,b.rot,b.vel,b.ang_vel = row[:3],row[3:7],row[7:10],row[10:13]
            self._dynamic.append((i,b))
            if b.shape.kind=="box":
                boxes.append(i)
        self._static_ids = np.asarray(fixed,np.intp)
        self._box_ids = np.asarray(boxes,np.intp)
        self._state = state
        self._poses = np.empty_like(state)
        self._pairs = np.empty((max(32,2*n),13))
        self._matrices = None

    def transforms(self, count=None):
        """描画用の位置3・回転行列9。次の刻みで上書きされない写し。"""
        self.prepare()
        if self._matrices is None:
            self._matrices = _rotations(self._state)
        return np.concatenate((self._state[:count,:3],self._matrices[:count].reshape(-1,9)),axis=1)

    def _lists(self):
        if self._samples is not None:
            return
        samples=[]
        pairs={}
        for row in self.contact_rows:
            i,j=int(row[0]),int(row[1])
            c=Contact(i,j,row[2:5].copy(),row[5:8].copy(),row[8],jn=row[9])
            samples.append((float(row[10]),c))
            if (i,j) not in pairs or pairs[i,j].jn<c.jn:
                pairs[i,j]=c
        self._samples=samples
        self._last=list(pairs.values())

    @property
    def contact_samples(self):
        self._lists()
        return self._samples

    @contact_samples.setter
    def contact_samples(self,value):
        self._samples=value

    @property
    def last_contacts(self):
        self._lists()
        return self._last

    @last_contacts.setter
    def last_contacts(self,value):
        self._last=value

    def _step_fixed(self,dt):
        self.prepare()
        omega=self._state[self._box_ids,10:13]
        speed=float((omega[:,None,:]@omega[:,:,None]).max(initial=0.))**.5
        divisions=min(self.ccd_max_substeps,max(1,int(np.ceil(speed*dt/.10)))) if self.ccd else 1
        if divisions!=self.divisions:
            if self.lib.ei_divide(self.handle,divisions):
                self._fail()
            self.divisions=divisions
        blocks=[]
        for k in range(divisions):
            if self.lib.ei_step(self.handle,self._poses,len(self.bodies)) or not np.isfinite(self._poses).all():
                self._fail()
            rows=self._contact_rows()
            block=np.empty((len(rows),11))
            self._matrices=None
            if len(rows):
                self._matrices=_rotations(self._poses)
                block[:,:2]=rows[:,:2]
                block[:,2:5]=_contact_points(self._poses,rows,self._matrices)
                block[:,5:8]=rows[:,8:11]
                block[:,8]=np.maximum(0.,-rows[:,12])
                block[:,9]=rows[:,11]
                block[:,10]=k/divisions
            blocks.append(block)
        self.contact_rows=blocks[0] if divisions==1 else np.concatenate(blocks)
        self._samples=self._last=None
        if self.contact_listener:
            self._matrices=None
            self.contact_listener.begin(self,self.last_contacts)
        # 固定物体の形状原点がネイティブで補正される場合も外部の座標を保つ。
        fixed=self._static_ids
        if len(fixed):
            self._poses[fixed]=self._state[fixed]
            if self._matrices is not None:
                self._matrices[fixed]=_rotations(self._state[fixed])
        self._state[:]=self._poses
        for i,b in self._dynamic:
            b.sleeping=bool(self._state[i,13])
        if self.contact_listener:
            self._matrices=None
            self.contact_listener.end(self,self.last_contacts)
            self._matrices=None
        if len(self.contact_rows):
            if divisions==1:
                depth=self.contact_rows[:,8].max()
            else:
                depth=_peak_depth(self.contact_rows)
            self.max_penetration=max(self.max_penetration,float(depth))
        self.step_count+=1
        self.time=self.step_count*self.dt
