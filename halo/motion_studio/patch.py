# Copyright (c) 2026 Lida
"""MP22。最悪面の近傍だけを逆スキニングし、補正キーの採否を決める。"""
from copy import copy
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
from .. import film
from ..core.coords import mm_to_m,m_to_mm
from ..core.geom import Tree
from ..film import output_match as match
from ..move import audit
from ..quality.cross import crossing


def proposals(sf,v,M,face,kind,scale):
    """面積は対辺からの高さを戻す。伸びは長い辺の端点を寄せる。"""
    tri = sf.tri[face]
    _,area,_ = sf.measure(v)
    options = []
    for i,j,k in (np.roll(tri,n) for n in range(3)):
        if kind=="collapse":
            edge = v[k]-v[j]
            if edge@edge<1e-14 or area[face]<1e-7:
                continue
            h = v[i]-v[j]
            h = h-edge*((h@edge)/(edge@edge))
            options.append((i,h*(.108/area[face]-1)))
        else:
            for other in (j,k):
                edge = v[other]-v[i]
                rest = np.linalg.norm(sf.part.V[other]-sf.part.V[i])
                now = np.linalg.norm(edge)
                if rest*scale>=audit.MIN_EDGE and now>2.5*rest*scale:
                    options.append((i,edge*(1-2.45*rest*scale/now)))
    for i,delta in sorted(options,key=lambda x:np.linalg.norm(x[1])):
        if not 0<np.linalg.norm(delta)<=mm_to_m(2):
            continue
        weld = sf.part.weld
        ids = np.flatnonzero(weld==weld[i]) if weld is not None else np.array([i])
        if sf.unbound[ids].any():
            continue
        A = (sf.weights[ids]@M.reshape(len(M),12)).reshape(-1,3,4)[:,:,:3]
        if np.linalg.cond(A).max()>1e4:
            continue
        key = np.zeros_like(sf.part.V)
        key[ids] = np.linalg.solve(A,np.broadcast_to(delta,(len(ids),3))[...,None])[...,0]
        yield ids,key


def outline(camera,size,tri,mask,v,x):
    """変更面を囲む全画素で、部品全体を投影した内外を比較する。"""
    view,proj,_ = camera
    ids = np.unique(tri[mask])
    points = np.vstack((v[ids],x[ids]))
    h = np.c_[points,np.ones(len(points))]@(proj@view).T
    if np.any(h[:,3]<=.03):
        return None
    xy = (h[:,:2]/h[:,3:]+1)*np.asarray(size)/2
    lo = np.maximum(0,np.floor(xy.min(0)).astype(int)-1)
    hi = np.minimum(size,np.ceil(xy.max(0)).astype(int)+1)
    if (hi<=lo).any():
        return 0
    a,b = np.meshgrid(*(np.arange(i,j)+.5 for i,j in zip(lo,hi)))
    o,d = match.rays(view,proj,2*np.column_stack((a.ravel(),b.ravel()))/size-1)
    def hits(y):
        return Tree(y,tri).ray(o,d)[1]>=0
    return int(np.count_nonzero(hits(v)!=hits(x)))


def intersections(sf,mask,v,x,others,*,by_part=None):
    """変更前後の両方を含む箱で絞る。動いた面同士・同じ部品の残り・他部品を検査。"""
    points = np.vstack([v[sf.tri[mask]].reshape(-1,3),x[sf.tri[mask]].reshape(-1,3)])
    lo,hi = points.min(0)-1e-5,points.max(0)+1e-5
    def near(y,tri):
        z = y[tri]
        return (z.max(1)>=lo).all(1)&(z.min(1)<=hi).all(1)
    keep = mask|near(v,sf.tri)
    tri = sf.tri[keep]
    weld = sf.part.weld
    label = np.where(mask[keep],-1,0)
    def check(y):
        h = crossing(y,tri,GA=tri if weld is None else weld[tri],labelA=label)
        return {("self",min(i,j),max(i,j)):length for i,j,length in zip(h["i"],h["j"],h["length"])}
    before,after = check(v),check(x)
    for other,y in others:
        if (y.max(0)<lo).any() or (y.min(0)>hi).any():
            continue
        t = other.tri[near(y,other.tri)]
        if not len(t):
            continue
        for z,table in ((v,before),(x,after)):
            h = crossing(z,sf.tri[mask],y,t)
            table.update({(other.part.name,i,j):length for i,j,length in zip(h["i"],h["j"],h["length"])})
    worse = 0
    for k,length in after.items():
        if k not in before or length>before[k]+1e-8:
            worse += 1
            if by_part is not None:
                by_part[k[0]] = by_part.get(k[0],0)+1
    return len(before),len(after),worse


def shake(v):
    return m_to_mm(np.linalg.norm(np.diff(np.asarray(v,float),n=2,axis=0),axis=2).max(axis=0))


def guard(frames,sf,trial,ids,key,weight,cut,log,video=True):
    start,n = cut
    mask = np.isin(sf.tri,ids).any(1)
    old,new = [],[]
    log.update(cross_before=0,cross_after=0,outline_px=0,peak_mm=0.,before=0,after=0)
    if n<3:
        return "揺れの計測に3コマ必要"
    for f in range(start,start+n):
        M,w = frames.pose(f,video=video)
        v = sf.vertices(M,w)
        old.append(v[ids])
        if not weight[f]:
            new.append(v[ids])
            continue
        x = trial.vertices(M,{**w,key:weight[f]})
        new.append(x[ids])
        log["peak_mm"] = max(log["peak_mm"],float(m_to_mm(np.linalg.norm(x[ids]-v[ids],axis=1).max())))
        if log["peak_mm"]>2.:
            return "変位が2 mm超"
        _,a,b = sf.measure(v)
        _,c,d = sf.measure(x)
        log["before"] += int((a<.1).sum()+(b>2.5).sum())
        log["after"] += int((c<.1).sum()+(d>2.5).sum())
        if ((c<.1)&((a>=.1)|(c<a-1e-5))).any() or ((d>2.5)&((b<=2.5)|(d>b+1e-5))).any():
            return "面積または辺の伸びが悪化"
        if (np.sum(audit.normals(v,sf.tri[mask])*audit.normals(x,sf.tri[mask]),axis=1)<=0).any():
            return "面の反転または消失"
        pixels = outline(frames.camera(f),frames.plan.size,sf.tri,mask,v,x)
        if pixels is None or pixels:
            log["outline_px"] = pixels
            return "輪郭が変化または投影不能"
        others = ((q,q.vertices(M,w)) for q in frames.person if q.part is not sf.part)
        before,after,bad = intersections(sf,mask,v,x,others)
        log["cross_before"] += before
        log["cross_after"] += after
        if bad:
            return "交差の新規発生または交線の延長"
    past,future = shake(old),shake(new)
    log.update(shake_before_mm=float(past.max()),shake_after_mm=float(future.max()))
    if (future>past+.001).any():
        return "揺れが増加"
    if log["after"]>log["before"] or (video and log["after"]==log["before"]):
        return "候補数の改善なし"
    return None


def replay_guard(before,after,name):
    if before["result"]!=match.PASS or after["result"]!=match.PASS:
        return "GLBを再読込して一致せず"
    if name not in before["per_part"] or name not in after["per_part"]:
        return "GLBの部品を照合できない"
    if (after["per_part"][name]["mm"]>before["per_part"][name]["mm"]+1e-5 or
        after["max"]["surface"]["mm"]>before["max"]["surface"]["mm"]+1e-5 or
        any(after["max"][k]>before["max"][k]+1e-9 for k in ("bone_mm","bone_deg","weight"))):
        return "GLBの再読込差が増加"
    return None


def checked(frames,path):
    match.write_glb(frames,path)
    result,_ = match.compare_glb(frames,path)
    return result


def apply(s,p,d,report,out):
    name = d["surface"]
    result = dict(part=name,applied=False,attempts=[])
    frames = match.Frames(s,p)
    sf = next((q for q in frames.person if q.part.name==name),None)
    if sf is None or sf.weights is None or name in s.base.helpers:
        raise ValueError("表面補正には骨で動く可視部品の名前が必要です")
    events = report["after"]
    failures = [e for e in events if e.get("part")==name and e["kind"] in ("collapse","stretch")]
    clock = film.clock(p.shots,p.fps)
    candidates = {}
    for e in failures:
        shot = frames.shot(e["frame"])
        if p.props[shot] is None:
            # MP01は部品ごとに最悪面だけを残す。隣の面の変化も個別に追う。
            M,w = frames.pose(e["frame"])
            _,area,length = sf.measure(sf.vertices(M,w))
            collapse = e["kind"]=="collapse"
            for i in np.flatnonzero(area<.1 if collapse else length>2.5):
                face = int(sf.faces[i])
                candidates.setdefault((shot,e["kind"],face),[]).append(
                    dict(frame=e["frame"],ratio=float(area[i] if collapse else length[i])))
    previous = None
    # 一度に一か所。次の候補を調整する前に、採用した変形後の面を再計測する。
    for (shot,kind,face),group in sorted(candidates.items(),key=lambda item:-len(item[1])):
        if len(result["attempts"])>=12:
            break
        a,n = frames.shots[shot]
        ticks = clock[a:a+n]
        locked = {clock[f] for f in d["protect"] if a<=f<a+n}
        group = [e for e in group if clock[e["frame"]] not in locked]
        if not group:
            continue
        f = max(group,key=lambda e:abs(1-e["ratio"]))["frame"]
        M,w = frames.pose(f)
        v = sf.vertices(M,w)
        weights = np.zeros(p.F)
        weights[a:a+n] = np.isin(ticks,[clock[e["frame"]] for e in group])
        key = f"AFXF_MP22_{shot}_{face}"
        if key in p.w or key in frames.driven or any(key in q.keys for q in s.base.parts.values()):
            raise ValueError("補正キー名が既存のキーと重複しました")
        for ids,delta in proposals(sf,v,M,int(np.searchsorted(sf.faces,face)),kind,s.scale):
            if len(result["attempts"])>=12:
                break
            log = dict(shot=shot,face=face,kind=kind,vertices=ids.tolist(),frames=np.flatnonzero(weights).tolist())
            result["attempts"].append(log)
            part = copy(sf.part)
            part.keys = {**sf.part.keys,key:delta}
            trial = audit.Surface(part,s.rig,s.scale)
            log["reason"] = guard(frames,sf,trial,ids,key,weights,(a,n),log)
            if not log["reason"] and p.shots[shot].get("foreshorten") and any(
                    not np.array_equal(frames.pose(i)[0],frames.pose(i,False)[0]) for i in log["frames"]):
                # GLBには画面向けの誇張が入らない。誇張を外した形でも悪化を防ぐ。
                log["neutral"] = {}
                log["reason"] = guard(frames,sf,trial,ids,key,weights,(a,n),log["neutral"],video=False)
            if log["reason"]:
                continue
            q = copy(p)
            q.w = {**p.w,key:weights}
            # 不変部品の検査結果を保持し、対象部品だけ全コマで置き換える。
            updated = [e for e in audit.scan(s,q,[trial]) if e.get("part")==name]
            spikes = lambda seq:[e for e in seq if e.get("part")==name and e["kind"]=="vertex"]
            if audit.regressions(spikes(events),spikes(updated)):
                log["reason"] = "頂点の急変が増加"
                continue
            with TemporaryDirectory(dir=out) as temp:
                path = Path(temp)/"motion.glb"
                if previous is None:
                    previous = checked(frames,path)
                    result["baseline"] = previous["max"]
                # 元の部品オブジェクトはfaceなどの参照先でもあるので、キーだけを試着する。
                sf.part.keys[key] = delta
                try:
                    candidate = checked(match.Frames(s,q),path)
                    log["replay"] = candidate["max"]
                    log["reason"] = replay_guard(previous,candidate,name)
                    if log["reason"]:
                        continue
                    path.rename(out/"motion.glb")
                    candidate["path"] = str(out/"motion.glb")
                    result.update(applied=True,key=key,verified=candidate)
                finally:
                    if not result["applied"]:
                        del sf.part.keys[key]
            after = sorted([e for e in events if e.get("part")!=name]+updated,key=lambda e:e["frame"])
            report.update(after=after,ok=not after and not report.get("short_shots"))
            if s.R is not None:
                s._cleared = True
            return q,result
    result["reason"] = ("改善と安全条件を両立する案なし" if result["attempts"] else
                        "該当する面なし、保護中、持ち物あり、または逆変換できない面")
    return p,result
