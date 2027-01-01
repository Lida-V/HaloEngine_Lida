# Copyright (c) 2026 Lida
"""AP11。肌の複数面のつぶれを、当該姿勢に限って局所補正する。"""
from copy import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

from ..core.coords import mm_to_m,m_to_mm
from ..film import output_match as match
from ..motion_studio import patch
from ..move import audit
from ..quality.cross import _span,crossing,unit,sphere


def _length_gradient(x,ix):
    # 交線を伸ばす勾配の逆向きにだけ押す。共有点は片面ずつずらさない。
    # 2三角形の6点×3軸の差分と元の状態を一括で測る。
    eps=1.e-7
    d=np.eye(19,18).reshape(19,6,3)
    shared=(ix[:,None,:]==ix[:,:,None]).astype(float)
    X=x[:,None]+eps*np.einsum('nij,hjk->nhik',shared,d)
    A,B=np.split(X.reshape(-1,6,3),2,axis=1)
    normal=lambda a:unit(np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0]))
    na,nb=normal(A),normal(B)
    L=unit(np.cross(na,nb))
    a,b=_span(A,np.einsum('ijk,ik->ij',A-B[:,:1],nb),L)
    c,e=_span(B,np.einsum('ijk,ik->ij',B-A[:,:1],na),L)
    lengths=np.maximum(0,np.minimum(b,e)-np.maximum(a,c)).reshape(-1,19)
    return lengths[:,-1],((lengths[:,:-1]-lengths[:,[-1]])/eps).reshape(-1,6,3)


def shorten(x,ix,move,limits):
    lengths,grad=_length_gradient(x,ix)
    excess=lengths-limits
    for j in np.flatnonzero(excess>0):
        cols,first=np.unique(ix[j],return_index=True)
        g=grad[j,first]
        g[cols==len(move)-1]=0
        move[cols]-=g*excess[j]/max(1.e-2,np.sum(g*g))


def candidate(sf,v,desired=.108):
    """面積の補正と交線の短縮を交互に行い、UV境界では位置をそろえる。"""
    t=sf.tri
    n=audit.normals(v,t)
    norm=np.linalg.norm(n,axis=-1)
    skin=np.array([m.role=="skin" for m in sf.part.mats])[sf.part.mat[sf.faces]]
    bad=np.flatnonzero((norm/sf.area<.1)&skin)
    ids=np.unique(t[bad])
    if not len(ids):return v,ids
    weld=sf.part.weld
    if weld is not None:
        ids=np.flatnonzero(np.isin(weld,weld[ids]))
    mask=np.isin(t,ids).any(1)
    if (norm[mask]<1e-13).any():return v,np.array([],int)
    tv=v[t]
    y=tv[mask].reshape(-1,3)
    keep=mask|((tv.max(1)>=y.min(0)-mm_to_m(2)).all(1)&(tv.min(1)<=y.max(0)+mm_to_m(2)).all(1))
    t2=t[keep]
    GA=t2 if weld is None else weld[t2]
    label=np.where(mask[keep],-1,0)
    def hits(z):
        a=crossing(z,t2,GA=GA,labelA=label)
        return {(min(i,j),max(i,j)):l for i,j,l in zip(a['i'],a['j'],a['length'])}
    old=hits(v)
    inter=t2[np.array(list(old),int).reshape(-1,2)].reshape(-1,6)
    limits=np.maximum(0,np.asarray(list(old.values()))-1.e-6)
    # 交差を伸ばす面で最も多く使われた頂点を一つずつ固定して再計算。
    for _ in range(24):
        if not len(ids):break
        x=solve(v,t,ids,n,norm,sf,mask,weld,desired,inter,limits)
        pairs=[k for k,l in hits(x).items() if k not in old or l>old[k]+1e-8]
        over=ids[np.linalg.norm(x[ids]-v[ids],axis=1)>mm_to_m(1)]
        ratio=np.linalg.norm(audit.normals(x,t[mask]),axis=1)/sf.area[mask]
        past=norm[mask]/sf.area[mask]
        worse=t[mask][(ratio<.1)&((past>=.1)|(ratio<past-1e-6))]
        if not pairs and not len(over) and not len(worse):
            return x,ids
        ends=np.r_[over,worse.ravel(),t2[np.asarray(pairs,int)].ravel()]
        ds,counts=np.unique(ends[np.isin(ends,ids)],return_counts=True)
        if not len(ds):break
        bad=np.array([ds[counts.argmax()]])
        if weld is not None:bad=np.flatnonzero(np.isin(weld,weld[bad]))
        ids=np.setdiff1d(ids,bad)
    return v,np.array([],int)


def solve(v,t,ids,n,norm,sf,mask,weld,desired,inter,limits):
    t=t[mask]
    w=ids if weld is None else weld[ids]
    keys,groups=np.unique(w,return_inverse=True)
    ix=np.full(len(v),len(keys));ix[ids]=groups
    # 最後の行は動かせない頂点。勾配も必ず0にする。
    move=np.zeros((len(keys)+1,3))
    normal=n[mask]/norm[mask,None]
    target=np.maximum(np.nan_to_num(sf.area[mask]*desired),norm[mask]*.6)
    for _ in range(18):
        x=v[t]+move[ix[t]]
        p,q,r=x.transpose(1,0,2)
        gap=target-np.einsum('ij,ij->i',normal,np.cross(q-p,r-p))
        if np.max(gap)<1e-10:break
        grad=np.cross(np.roll(x,-1,axis=1)-np.roll(x,1,axis=1),normal[:,None,:])
        grad[ix[t]==len(keys)]=0
        for j in np.flatnonzero(gap>0):
            w=ix[t[j]]
            p,q,r=v[t[j]]+move[w]
            need=target[j]-normal[j]@np.cross(q-p,r-p)
            if need>0:
                np.add.at(move,w,grad[j]*need/max(1.e-10,float(np.sum(grad[j]**2))))
        if len(inter):shorten(v[inter]+move[ix[inter]],ix[inter],move,limits)
    x=v+move[ix]
    return x


def _moves(groups,G,bad,paired):
    """単点で交線が延びるときは、つぶれた面の一辺の両端を連動させる。"""
    if not paired:
        ids,counts=np.unique(G[bad],return_counts=True)
        for i in ids[np.argsort(-counts,kind="stable")]:
            yield (groups==i).astype(float)
        return
    seen=set()
    for tri in G[bad]:
        for i,j in zip(tri,np.roll(tri,-1)):
            if i==j or (j,i) in seen or (i,j) in seen:
                continue
            seen.add((i,j))
            a,b=(groups==i).astype(float),(groups==j).astype(float)
            # 辺を広げる案と、一端にもう一端が半分追従する案。UVの切れ目は同量。
            yield a-b
            yield a+.5*b
            yield b+.5*a


def _directions(sf,v,x,rays,*,paired=False):
    """同じ位置の点を一組ずつ、または辺の両端を一緒に試す。"""

    t=sf.tri
    weld=sf.part.weld if sf.part.weld is not None else np.arange(len(v))
    skin=np.array([m.role=="skin" for m in sf.part.mats])[sf.part.mat[sf.faces]]
    ratio=np.linalg.norm(audit.normals(x,t),axis=1)/sf.area
    bad=(ratio<.1)&skin
    if not bad.any():
        return x
    # 同じ点を含む面と、その点が動ける範囲に届く面だけで交差を予備検査する。
    # 採用前に _verify で他部品も合わせて調べ直す。
    tv=x[t]
    active=np.isin(weld[t],weld[t[bad]]).any(1)
    raw=tv[active].reshape(-1,3)
    keep=active|((tv.max(1)>=raw.min(0)-mm_to_m(3)).all(1)&(tv.min(1)<=raw.max(0)+mm_to_m(3)).all(1))
    ids=np.unique(t[keep])
    T=np.searchsorted(ids,t[keep])
    G=weld[ids][T]
    area=sf.area[keep]
    X=x[ids].copy()
    V=v[ids]
    old=audit.normals(V,T)
    baseline=np.linalg.norm(old,axis=1)/area
    vectors=mm_to_m(np.array([.165,.345,.55,.755,.91,.99]))[:,None,None]*sphere(rays)
    offsets=vectors.reshape(-1,3)
    for _ in range(2):
        current=np.linalg.norm(audit.normals(X,T),axis=1)/area
        changed=False
        for move in _moves(weld[ids],G,(current<.1)&skin[keep],paired):
            moved=move!=0
            mask=moved[T].any(1)
            if not ((current[mask]<.1)&skin[keep][mask]).any():
                continue
            # 一つの三角形について、動かす頂点を共有するすべての方向を一括評価。
            idx=T[mask]
            p,q,r=(X[idx][None]+offsets[:,None,None,:]*move[idx][None,:,:,None]).transpose(2,0,1,3)
            norm=np.cross(q-p,r-p)
            ratios=np.linalg.norm(norm,axis=2)/area[mask]
            valid=((norm*old[mask]).sum(2)>0).all(1)
            valid&=~((ratios<.1)&((baseline[mask]>=.1)|(ratios<baseline[mask]-1.e-6))).any(1)
            delta=offsets[:,None,:]*move[moved][None,:,None]
            valid&=(np.linalg.norm((X-V)[moved][None]+delta,axis=2)<mm_to_m(.996)).all(1)
            score=(ratios<.102).sum(1)
            order=np.flatnonzero(valid&(score<(current[mask]<.1).sum()))
            if not len(order):
                continue
            trials=order[np.argsort(score[order],kind="stable")]
            pick=np.linspace(0,len(trials)-1,min(160,len(trials)),dtype=int)
            i=_safe_shift(V,X,T,G,mask,move,offsets,trials[pick])
            if i is not None:
                X[moved]+=delta[i]
                current[mask]=ratios[i]
                changed=True
        if not changed:
            break
    out=x.copy()
    out[ids]=X
    return out


def _safe_shift(V,X,T,G,mask,move,offsets,trials):
    """変位案ごとに別のグループを使い、交線が延びない最初の案を選ぶ。"""
    points=np.vstack([V[T[mask]].reshape(-1,3),X[T[mask]].reshape(-1,3)])
    tv=X[T]
    keep=mask|((tv.max(1)>=points.min(0)-mm_to_m(2)).all(1)&(tv.min(1)<=points.max(0)+mm_to_m(2)).all(1))
    ids=np.unique(T[keep])
    t=np.searchsorted(ids,T[keep])
    groups=G[keep]
    labels=np.where(mask[keep],-1,0)
    old=crossing(V[ids],t,GA=groups,labelA=labels)
    prev={(min(i,j),max(i,j)):l for i,j,l in zip(old["i"],old["j"],old["length"])}
    for start in range(0,len(trials),32):
        batch=trials[start:start+32]
        y=X[ids]+move[ids][None,:,None]*offsets[batch,None]
        indices=t+np.arange(len(batch))[:,None,None]*len(ids)
        hits=crossing(y.reshape(-1,3),indices.reshape(-1,3),GA=np.tile(groups,(len(batch),1)),
                      labelA=np.tile(labels,len(batch)),group=np.repeat(np.arange(len(batch)),len(t)))
        ok=np.ones(len(batch),bool)
        for a,b,l in zip(hits["i"],hits["j"],hits["length"]):
            i,j=a%len(t),b%len(t)
            if l>prev.get((min(i,j),max(i,j)),-1)+1.e-8:
                ok[a//len(t)]=False
        if ok.any():
            return batch[ok.argmax()]
    return None



def _coupled(sf,v,x):
    """つぶれを戻すと交線が延びる場合、交差相手の肌も含めて同時に解く。"""
    from scipy.optimize import minimize

    t=sf.tri
    weld=sf.part.weld if sf.part.weld is not None else np.arange(len(v))
    skin=np.array([m.role=="skin" for m in sf.part.mats])[sf.part.mat[sf.faces]]
    ratio=np.linalg.norm(audit.normals(x,t),axis=1)/sf.area
    bad=(ratio<.1)&skin
    if not bad.any() or bad.sum()>16:
        return
    # 交差に関わる面を絞り、動く可能性のある点が触れる面を全て残す。
    def region(seed):
        active=np.isin(weld[t],seed).any(1)
        points=v[t[active]].reshape(-1,3)
        tv=v[t]
        keep=active|((tv.max(1)>=points.min(0)-mm_to_m(3)).all(1)&
                     (tv.min(1)<=points.max(0)+mm_to_m(3)).all(1))
        return t[keep],active,np.where(active[keep],-1,0)
    def hits(points):
        c=crossing(points,local,GA=weld[local],labelA=labels)
        return {(min(i,j),max(i,j)):l for i,j,l in zip(c["i"],c["j"],c["length"])}
    local,_,labels=region(weld[t[bad]])
    first=hits(v)
    if not first or len(first)>80:
        return
    linked=local[np.asarray(list(first))]
    keys=np.union1d(weld[linked],weld[t[bad]])
    # 固有の頂点数を制限して、全身の大きな交差で連立計算が膨らまないようにする。
    if len(keys)>40 or np.isin(weld[t[~skin]],keys).any():
        return
    ids=np.flatnonzero(np.isin(weld,keys))
    local,active,labels=region(keys)
    old=hits(v)
    faces=t[active]
    n=len(keys)
    ix=np.full(len(v),n)
    ix[ids]=np.searchsorted(keys,weld[ids])
    normal=audit.normals(v,faces)
    area=np.linalg.norm(normal,axis=1)
    if (area<1e-13).any() or len(old)>128:
        return
    normal=normal/area[:,None]
    base=sf.area[active]
    # 交線の端が別の辺に移ると勾配も切り替わる。歩幅を変えて少数の別案を試す。
    for goal,limit_mm in ((.105,.15),(.105,.10),(.103,.12),(.108,.18)):
        target=np.maximum(np.nan_to_num(base*goal),area*.55)
        step=np.zeros((n,3))
        y=x.copy()
        for _ in range(36):
            current=hits(y)
            normals=audit.normals(y,faces)
            if (not (np.linalg.norm(normals,axis=1)/base<.1).any()
                    and not any(l>old.get(k,-1)+1e-8 for k,l in current.items())):
                # 採用時は逆スキニング後に _verify で全身・輪郭も再検査する。
                if np.max(np.linalg.norm(y[ids]-v[ids],axis=1))<mm_to_m(.998):
                    yield y,np.flatnonzero((y!=v).any(1))
                break
            if len(current)>128:
                break
            # 元の法線方向に投影した面積の下限と、各組の交線長の上限を線形化。
            p=y[faces]
            grad=np.cross(np.roll(p,-1,axis=1)-np.roll(p,1,axis=1),normal[:,None,:])
            A=np.zeros((len(faces),n+1,3))
            np.add.at(A,(np.arange(len(faces))[:,None],ix[faces]),grad)
            gap=target-np.sum(normal*normals,axis=1)
            if current:
                pairs=local[np.asarray(list(current))].reshape(-1,6)
                lengths,g=_length_gradient(y[pairs],weld[pairs])
                limit=np.array([max(0,old[k]-mm_to_m(.005)) if k in old else -mm_to_m(.005)
                                for k in current])
                C=np.zeros((len(current),n+1,3))
                # _length_gradient は共有点をまとめた微分。重複して足さない。
                C[np.arange(len(pairs))[:,None],ix[pairs]]=-g
                A=np.concatenate((A,C))
                gap=np.r_[gap,lengths-limit]
            A=A[:,:n].reshape(len(gap),-1)
            norm=np.linalg.norm(A,axis=1)
            valid=norm>1e-10
            if not valid.any():
                break
            A=A[valid]/norm[valid,None]
            # 長さをmmにそろえて解く。少しだけ初期位置へ戻す力を掛ける。
            bias=.1*step.ravel()
            b=m_to_mm(gap[valid])/norm[valid]+A@bias
            q=minimize(lambda z:.5*(z@z),np.zeros(3*n),jac=lambda z:z,method="SLSQP",
                       constraints=[dict(type="ineq",fun=lambda z:A@z-b,jac=lambda z:A)],
                       options={"maxiter":12})
            # 各ステップは最長0.18 mmに抑え、面積・交線を再計算する。
            delta=(q.x-bias).reshape(n,3)
            peak=np.linalg.norm(delta,axis=1).max()
            if not np.isfinite(peak) or peak<1.e-8:
                break
            step+=delta*min(1.,limit_mm/peak)
            y[ids]=x[ids]+mm_to_m(step[ix[ids]])


def _trials(sf,v,best):
    # 最初に面積と交線を同時に解き、難しい部分だけ動かせる方向を探す。
    # 局所探索案が他部品や輪郭の検査で落ちたときも、探索前の案は試せる。
    for goal,rays in ((.105,512),(.108,768),(.112,384)):
        x,ids=candidate(sf,v,goal)
        y=_directions(sf,v,x,rays)
        if not np.array_equal(x,y):
            yield y,np.flatnonzero((y!=v).any(1))
        yield x,ids
    # 同じコマで全身検査を通った補正を起点に、残る箇所だけ別の方向で解き直す。
    for rays,paired in ((256,False),(512,False),(128,True)):
        accepted=best()
        if accepted is None and not paired:
            continue
        if accepted is not None and not accepted[0]["after"]:
            break
        # 単点では上限を超え、一案も通らなかった場合は元の姿勢から両端を試す。
        x=v if accepted is None else accepted[2]
        y=_directions(sf,v,x,rays,paired=paired)
        if not np.array_equal(x,y):
            yield y,np.flatnonzero((y!=v).any(1))

    accepted=best()
    if accepted is not None and accepted[0]["after"]:
        yield from _coupled(sf,v,accepted[2])


def _verify(frames,sf,trial,f,key,ids,log):
    M,w=frames.pose(f)
    v=sf.vertices(M,w)
    x=trial.vertices(M,{**w,key:1.})
    mask=np.isin(sf.tri,ids).any(1)
    _,a,b=sf.measure(v)
    _,c,d=sf.measure(x)
    log.update(before=int((a<.1).sum()),after=int((c<.1).sum()),
               peak_mm=float(m_to_mm(np.linalg.norm(x[ids]-v[ids],axis=1).max())))
    if log["peak_mm"]>1. or log["after"]>=log["before"]:
        return "1 mmを超える変位またはつぶれの減少なし"
    if ((c<.1)&((a>=.1)|(c<a-1e-5))).any() or ((d>2.5)&((b<=2.5)|(d>b+1e-5))).any():
        return "面積または伸びの悪化"
    if (np.sum(audit.normals(v,sf.tri[mask])*audit.normals(x,sf.tri[mask]),axis=1)<=0).any():
        return "面の反転または消失"
    log["outline_px"]=patch.outline(frames.camera(f),frames.plan.size,sf.tri,mask,v,x)
    if log["outline_px"]!=0:
        return "輪郭の変化または投影不能"
    others=((q,q.vertices(M,w)) for q in frames.person if q.part is not sf.part)
    old,new,worse=patch.intersections(sf,mask,v,x,others)
    log.update(cross_before=old,cross_after=new,cross_worse=worse)
    if worse:
        return "交差の新規発生または交線の延長"
    return None


def apply(s,p,d,report,out):
    """姿勢の検査から部品とコマを選び、別案の出力を確かめて採用する。"""
    result=dict(applied=False,attempts=[])
    events=report["after"]
    protected=set(d.get("protect",()))
    target={}
    for row in events:
        if row["kind"]!="collapse" or row["frame"] in protected:
            continue
        part=s.base.parts.get(row["part"])
        if part is None or part.name in s.base.helpers or not part.W:
            continue
        if part.mats[part.mat[row["face"]]].role=="skin":
            target.setdefault(part.name,[]).append(row["frame"])
    if not target:
        return p,dict(result,skipped=True,reason="保護コマ以外に対象の肌なし")
    frames=match.Frames(s,p)
    name=max(target,key=lambda n:len(target[n]))
    result.update(part=name,protected=sorted(protected))
    sf=next(q for q in frames.person if q.part.name==name)
    keys,tracks={},{}
    log=dict(frames=[],checks=[])
    result["attempts"].append(log)
    for f in sorted(set(target[name])):
        shot=frames.shot(f)
        record=dict(frame=f)
        log["checks"].append(record)
        if p.shots[shot].get("timing") or p.shots[shot].get("foreshorten") or p.props[shot] is not None:
            record["reason"]="時間演出・遠近補正・持ち物あり"
            continue
        key=f"AFXF_AP11_Skin_{f}"
        if key in p.w or key in frames.driven or any(key in part.keys for part in s.base.parts.values()):
            record["reason"]="補正キー名の重複"
            continue
        M,w=frames.pose(f)
        v=sf.vertices(M,w)
        best=None
        for x,ids in _trials(sf,v,lambda:best):
            trial_log={}
            if not len(ids) or sf.unbound[ids].any():
                record["reason"]="自己交差を悪化させずに動かせる点なし"
                continue
            A=(sf.weights[ids]@M.reshape(len(M),12)).reshape(-1,3,4)[:,:,:3]
            if np.linalg.cond(A).max()>1e4:
                record["reason"]="逆スキニングが不安定"
                continue
            delta=np.zeros_like(sf.part.V)
            delta[ids]=np.linalg.solve(A,(x[ids]-v[ids])[...,None])[...,0]
            part=copy(sf.part)
            part.keys={**part.keys,key:delta}
            trial=audit.Surface(part,s.rig,s.scale)
            record["reason"]=_verify(frames,sf,trial,f,key,ids,trial_log)
            if not record["reason"]:
                if best is None or trial_log["after"]<best[0]["after"]:
                    best=(trial_log,delta,x)
                if not trial_log["after"]:
                    break
        if best is None:
            continue
        detail,delta,_=best
        record.update(detail,reason=None)
        keys[key]=delta
        track=np.zeros(p.F)
        track[f]=1.
        tracks[key]=track
        log["frames"].append(f)
    if not keys:
        return p,dict(result,reason="つぶれの減少と安全条件を両立する案なし")
    q=copy(p)
    q.w={**p.w,**tracks}
    sf.part.keys.update(keys)
    try:
        updated=[e for e in audit.scan(s,q,[audit.Surface(sf.part,s.rig,s.scale)]) if e.get("part")==name]
        def other(rows):
            return [r for r in rows if r.get("part")==name and r["kind"]!="collapse"]
        def count(rows):
            return sum(r["count"] for r in rows if r.get("part")==name and r["kind"]=="collapse")
        log.update(before=count(events),after=count(updated))
        if log["after"]>=log["before"] or audit.regressions(other(events),other(updated)):
            return p,dict(result,reason="全コマの再検査で悪化または改善なし")
        with TemporaryDirectory(dir=out) as temp:
            path=Path(temp)/"motion.glb"
            verified=patch.checked(match.Frames(s,q),path)
            if verified["result"]!=match.PASS:
                return p,dict(result,reason="GLBを再読込して一致せず")
            path.rename(out/"motion.glb")
            verified["path"]=str(out/"motion.glb")
            result.update(applied=True,verified=verified,keys=list(keys))
    finally:
        if not result["applied"]:
            for key in keys:
                del sf.part.keys[key]
    after=sorted([r for r in events if r.get("part")!=name]+updated,key=lambda r:r["frame"])
    report.update(after=after,ok=not after and not report.get("short_shots"))
    if s.R is not None:
        s._cleared=True
    return q,result
