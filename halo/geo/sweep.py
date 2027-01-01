"""2部品間のコマ間検査。頂点を線形補間し、両端の静止交差は別に記録。"""
import numpy as np
from . import backend
from ..quality.cross import crossing
from ..modeling.mesh import triangle_edges


class Sweep:
    def __init__(self, vertices, a, b):
        vertices = np.asarray(vertices,float)
        a,b = np.asarray(a),np.asarray(b)
        if (vertices.ndim!=2 or vertices.shape[1]!=3 or not np.isfinite(vertices).all()
                or any(t.ndim!=2 or t.shape[1]!=3 or not len(t) or t.dtype.kind not in "iu"
                       or t.min()<0 or t.max()>=len(vertices)
                       or np.any(np.diff(np.sort(t,axis=1),axis=1)==0) for t in (a,b))):
            raise ValueError("コマ間検査の頂点・面を確認してください")
        self.shape = vertices.shape
        self.a,self.b = a.copy(),b.copy()
        f = np.vstack([a,b])
        self.ids, t = np.unique(f, return_inverse=True)
        t = t.reshape(-1,3).astype(np.int32)
        labels = np.zeros(len(self.ids), np.int32)
        labels[t[len(a):]] = 1
        if labels[t[:len(a)]].any():
            raise ValueError("頂点を共有する部品は検査できません")
        edges = triangle_edges(t)
        self.ipc = backend("ipctk")
        self.mesh = self.ipc.CollisionMesh(vertices[self.ids], edges, t)
        self.mesh.can_collide = self.ipc.make_vertex_patches_filter(labels)

    def static(self, v):
        return len(crossing(v, self.a, v, self.b)["i"])

    def check(self, start, end, gap=0.):
        if np.shape(start)!=self.shape or np.shape(end)!=self.shape or not np.isfinite(gap) or gap<0:
            raise ValueError("コマ間の頂点数・間隔を確認してください")
        a,b = np.asarray(start,float)[self.ids],np.asarray(end,float)[self.ids]
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError("頂点に非有限値があります")
        return bool(self.ipc.is_step_collision_free(self.mesh, a, b, gap))

    def interval(self,start,end,old,hits,gap=0.):
        """両端に交差があれば、区間の連続判定は未測定にする。"""
        result = dict(start_pairs=old,end_pairs=hits,ccd_clear=None,ok=False)
        if old or hits:
            return result
        free = self.check(start,end,gap)
        if not free:
            # 長い区間で判定が保守的になる場合もある。中点の静止検査と
            # 前半・後半の連続検査をすべて通った場合だけ判定を更新する。
            mid = (np.asarray(start,float)+np.asarray(end,float))*.5
            result["initial_clear"] = False
            result["mid_pairs"] = self.static(mid)
            if not result["mid_pairs"]:
                result["halves"] = [self.check(start,mid,gap),self.check(mid,end,gap)]
                free = all(result["halves"])
        return dict(result,ccd_clear=free,ok=free)


def edge_contact(start,end,edges,lo,hi):
    """直線移動する2辺。4頂点が同一平面に入る時刻を解き、辺の内側の交点だけを返す。"""
    a,b,c,d = np.asarray(start,float)[np.asarray(edges).ravel()]
    e,f,g,h = np.asarray(end,float)[np.asarray(edges).ravel()]
    u,v,w = b-a,d-c,c-a
    du,dv,dw = f-e-u,h-g-v,g-e-w
    n0,n1,n2 = np.cross(u,v),np.cross(du,v)+np.cross(u,dv),np.cross(du,dv)
    coeff = [w@n0,w@n1+dw@n0,w@n2+dw@n1,dw@n2]
    # 恒等的な共面・平行・端点接触は確定せず、連続検査の保留として残す。
    ans = []
    for root in np.polynomial.polynomial.polyroots(coeff):
        t = float(root.real)
        if abs(root.imag)>1.e-10 or not lo<=t<=hi:
            continue
        M = np.column_stack((u+t*du,-v-t*dv))
        if np.linalg.cond(M)>1.e6:
            continue
        rhs = w+t*dw
        frac = np.linalg.lstsq(M,rhs,rcond=None)[0]
        err = float(np.linalg.norm(M@frac-rhs))
        if err<=1.e-10 and np.all((frac>1.e-7)&(frac<1-1.e-7)):
            ans.append(dict(time=t,fractions=frac.tolist(),residual_m=err))
    return ans


def locate_edges(start,end,offset,unresolved):
    """2部品を連結した頂点番号を部品別に戻す。保留範囲内で確認できた辺の接触を併記。"""
    for sample in unresolved:
        edges = (sample.get("candidate") or {}).get("edges")
        if not edges:
            continue
        sample["contacts"] = edge_contact(start,end,edges,*sample["range"])
        sample["local"] = sorted([[int(i>=offset),i-offset if i>=offset else i,
                                    j-offset if j>=offset else j] for i,j in edges])


class PairSweep(Sweep):
    """一つでも未除外の面の組が使う頂点対面・辺対辺の候補は検査に残す。"""
    def __init__(self,vertices,a,b):
        super().__init__(vertices,a,b)
        faces = self.mesh.faces
        if not np.array_equal(self.ids[faces],np.vstack([a,b])):
            raise ValueError("連続検査の面番号が一致しません")
        self.vertex_faces = [[] for _ in self.ids]
        self.edge_faces = [[] for _ in self.mesh.edges]
        edges = {tuple(sorted(e)):i for i,e in enumerate(self.mesh.edges)}
        for i,face in enumerate(faces):
            for j,v in enumerate(face):
                self.vertex_faces[v].append(i)
                self.edge_faces[edges[tuple(sorted((v,face[j-1])))]].append(i)

    def witness(self,c,x,y,gap):
        """連続検査が通らない候補を一つに絞る。接触確定とは扱わない。"""
        subset = self.ipc.Candidates()
        subset.fv_candidates = c.fv_candidates
        if subset.is_step_collision_free(self.mesh,x,y,gap):
            subset.fv_candidates = []
            field = "ee_candidates"
        else:
            field = "fv_candidates"
        candidates = getattr(c,field)
        while len(candidates)>1:
            half = len(candidates)//2
            setattr(subset,field,candidates[:half])
            candidates = (candidates[half:] if subset.is_step_collision_free(self.mesh,x,y,gap)
                          else candidates[:half])
        setattr(subset,field,candidates)
        if not candidates or subset.is_step_collision_free(self.mesh,x,y,gap):
            return None
        t = candidates[0]
        if field=="fv_candidates":
            side = int(t.face_id>=len(self.a))
            return dict(face_side=side,face=t.face_id-side*len(self.a),vertex=int(self.ids[t.vertex_id]))
        return dict(edges=self.ids[self.mesh.edges[[t.edge0_id,t.edge1_id]]].tolist())

    def remaining(self,start,end,excluded,gap,*,depth=1):
        if type(depth) is not int or not 1<=depth<=8:
            raise ValueError("連続検査の分割段数は1〜8です")
        n = len(self.a)
        blocked = {(int(i),n+int(j)) for i,j in excluded}
        if len(blocked)==n*len(self.b):
            return dict(excluded_pairs=len(blocked),ccd_clear=None)
        blocked |= {(j,i) for i,j in blocked}
        x,y = [np.asarray(v,float)[self.ids] for v in (start,end)]
        if not np.isfinite(x).all() or not np.isfinite(y).all() or not np.isfinite(gap) or gap<0:
            raise ValueError("連続検査の頂点・間隔を確認してください")
        c = self.ipc.Candidates()
        c.build(self.mesh,x,y,gap/2)
        fv,ee = c.fv_candidates,c.ee_candidates
        c.fv_candidates = [t for t in fv if any((t.face_id,j) not in blocked
                                                for j in self.vertex_faces[t.vertex_id])]
        c.ee_candidates = [t for t in ee if any((i,j) not in blocked for i in self.edge_faces[t.edge0_id]
                                                for j in self.edge_faces[t.edge1_id])]
        clear = bool(c.is_step_collision_free(self.mesh,x,y,gap))
        result = dict(excluded_pairs=len(excluded),ccd_clear=clear,
                      removed_fv=len(fv)-len(c.fv_candidates),removed_ee=len(ee)-len(c.ee_candidates))
        if not clear:
            # 元区間の候補は両半分を含む。中点で見つかった新しい組は除外しない。
            mid = (np.asarray(start,float)+np.asarray(end,float))*.5
            h = crossing(mid,self.a,mid,self.b)
            extra = set(zip(h["i"],h["j"]))-excluded
            result.update(initial_clear=False,mid_new=len(extra))
            if not extra:
                m = mid[self.ids]
                halves = [bool(c.is_step_collision_free(self.mesh,u,v,gap)) for u,v in ((x,m),(m,y))]
                result.update(halves=halves,ccd_clear=all(halves))
                if depth>1:
                    # 元区間の除外組と候補を固定し、未確定の側だけを再分割する。
                    pending = []
                    def refine(lo,hi,level):
                        u,v = x+(y-x)*lo,x+(y-x)*hi
                        if level>1 and c.is_step_collision_free(self.mesh,u,v,gap):
                            return
                        if level==depth:
                            pending.append(dict(range=[lo,hi],candidate=self.witness(c,u,v,gap)))
                            return
                        center = (lo+hi)*.5
                        points = np.asarray(start,float)*(1-center)+np.asarray(end,float)*center
                        h = crossing(points,self.a,points,self.b)
                        extra = set(zip(h["i"],h["j"]))-excluded
                        if extra:
                            pending.append(dict(range=[lo,hi],sample=center,
                                                pairs=sorted([int(i),int(j)] for i,j in extra)))
                            return
                        refine(lo,center,level+1)
                        refine(center,hi,level+1)
                    for i,ok in enumerate(halves):
                        if not ok:
                            refine(i*.5,(i+1)*.5,1)
                    result.update(unresolved=pending,ccd_clear=not pending)
        return result


class Intervals:
    """1カット中の同じ2部品を検査。既存交差を含む区間には部分検査を併記する。"""
    def __init__(self,a,b,gap,*,pairwise=False,depth=1):
        self.depth = depth
        self.a,self.b,self.gap = a,b,gap
        self.pairwise = pairwise
        self.pair_tool = None
        self.previous = None
        self.excluded = None
        self.tool = None

    def push(self,f,x,y,hits):
        points = np.vstack((x,y))
        i,j = hits["i"],hits["j"]
        prev = self.previous
        self.previous = f,points,i,j
        if prev is None:
            return None
        start,old,u,v = prev
        # 交差済みの三角形を両部品から外す。残した面どうしに限った判定。
        left,right = np.union1d(u,i),np.union1d(v,j)
        key = (left.tobytes(),right.tobytes())
        if key!=self.excluded:
            a,b = np.delete(self.a,left,axis=0),np.delete(self.b,right,axis=0)
            self.tool = Sweep(old,a,b+len(x)) if len(a) and len(b) else None
            self.excluded = key
        if not len(left):
            return dict(start=start,end=f,**self.tool.interval(old,points,0,0,self.gap))
        partial = self.tool.interval(old,points,0,0,self.gap) if self.tool else dict(ccd_clear=None)
        result = dict(start=start,end=f,start_pairs=len(u),end_pairs=len(i),ccd_clear=None,ok=False,
                      partial=dict(excluded=[len(left),len(right)],**partial))
        if self.pairwise:
            if self.pair_tool is None:
                self.pair_tool = PairSweep(old,self.a,self.b+len(x))
            excluded = set(zip(u,v))|set(zip(i,j))
            result["pairwise"] = self.pair_tool.remaining(old,points,excluded,self.gap,depth=self.depth)
            locate_edges(old,points,len(x),result["pairwise"].get("unresolved",[]))
        return result
