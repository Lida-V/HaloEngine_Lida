"""MC23。曲線と弦のずれを含めて三角形の分離・貫通が続く区間を除く。"""
import numpy as np
from scipy.optimize import minimize_scalar
from .events import FOUR, SPACE, axes, margins, volumes, state, windows
from ..quality.cross import _pairs


def _tests():
    # 辺PQが面ABCを貫く十分条件。面の両側にP,Q、直線PQの回りにABC。
    index,sign = [],[]
    for a,b,c,d,e,f in ((0,1,2,3,4,5),(3,4,5,0,1,2)):
        for p,q in ((d,e),(e,f),(f,d)):
            tests = [(a,b,c,p),(a,b,c,q),(p,q,a,b),(p,q,b,c),(p,q,c,a)]
            index.append([np.flatnonzero((FOUR==sorted(t)).all(1))[0] for t in tests])
            sign.append([(-1)**sum(i>j for k,i in enumerate(t) for j in t[k+1:]) for t in tests])
    return np.array(index),np.array(sign)


INDEX,SIGN = _tests()


def edge_test(x,y,radius):
    """4点の符号付き体積。弦のBernstein係数に頂点誤差による最大変化を足す。"""
    h,i,j,k = volumes(x,y).transpose(2,0,1)
    controls = np.stack((h,h+i/3,h+(2*i+j)/3,h+i+j+k))
    a,b,c,d = FOUR.T
    def edge(v):
        length = np.maximum(np.linalg.norm(x[:,v]-x[:,a],axis=2),
                            np.linalg.norm(y[:,v]-y[:,a],axis=2))
        return length,radius[:,v]+radius[:,a]
    u,du = edge(b)
    v,dv = edge(c)
    w,dw = edge(d)
    # 三重積を1辺ずつ置き換え、各差をノルムの積で押さえる。
    error = du*v*w+(u+du)*dv*w+(u+du)*(v+dv)*dw
    fixed = np.where(controls.min(0)>error,1,np.where(controls.max(0)<-error,-1,0))
    p,q,l,m,n = (fixed[:,INDEX]*SIGN).transpose(2,0,1)
    hit = ((p*q<0)&(l*m>0)&(l*n>0)).any(1)
    # 辺の両端が相手の面の同じ側、または直線の周りの向きに矛盾。
    # 符号0は不明。全6辺を否定できた場合だけ分離を確定する。
    miss = ((p*q>0)|(l*m<0)|(l*n<0)|(m*n<0)).all(1)
    return np.where(hit,1,np.where(miss,0,-1))


def classify(x,y,radius):
    """0 分離、1 交差継続、−1 要細分。固定軸に対する分離は両端で同じ向き。"""
    result = np.full(len(x),-1,np.int8)
    for offset in range(0,len(x),2048):
        part = slice(offset,offset+2048)
        p,q,r = x[part],y[part],radius[part]
        n = axes((p+q)*.5)
        a,b = margins(p,n)
        c,d = margins(q,n)
        gap = r[:,:3].max(1)+r[:,3:].max(1)
        clear = (np.minimum(np.maximum(a,c),np.maximum(b,d)) < -gap[:,None]).any(1)
        block = result[part]
        block[clear] = 0
        keep = np.flatnonzero(~clear)
        if len(keep):
            block[keep] = edge_test(p[keep],q[keep],r[keep])
    return result


def boxes(x,y,r):
    return (np.minimum(x,y)-r[:,:,None]).min(1),(np.maximum(x,y)+r[:,:,None]).max(1)


def probe(sample,ids,brackets,steps):
    """確定できなかった範囲で、両端と異なる状態を探す。極値探索で分離を断定しない。"""
    states = {s for _,a,b in brackets for s in (a,b)}-{ -1 }
    if len(states)!=1:
        return None
    before, = states
    # 元が分離なら投影の重なりを最大化し、交差なら最小化する。
    sign = 1 if before else -1
    def value(t):
        p = sample(float(t))[ids][None]
        n = axes(p)
        a,b = margins(p,n)
        gap = np.where(np.any(n,axis=2),np.minimum(a,b),np.inf)
        return sign*float(gap.min())
    ticks = np.array([i for i,_,_ in brackets])
    best = None
    for run in np.split(ticks,np.flatnonzero(np.diff(ticks)>1)+1):
        lo,hi = run[0]/steps,(run[-1]+1)/steps
        # 関数は単峰とは限らない。既に見つけた境界の標本も残す。
        optimum = minimize_scalar(value,bounds=(lo,hi),method="bounded",options={"xatol":1.e-12})
        candidates = [float(optimum.x),float((lo+hi)/2)]
        for tick,a,b in brackets:
            if run[0]<=tick<=run[-1]:
                if a<0: candidates.append(tick/steps)
                if b<0: candidates.append((tick+1)/steps)
        for t in candidates:
            score = value(t)
            if np.isfinite(score) and (best is None or score<best[0]):
                best = score,t
    if best is None:
        return None
    score,t = best
    label = int(state(sample(t)[ids][None])[0])
    return dict(time=t,margin_m=sign*score,state=label,
                kind="boundary" if label<0 else "same" if label==before else "change")


def refine(sample,ids,acc,brackets,steps,extra):
    """残った時間帯だけさらに二分し、離れた極値を別々に記録する。"""
    from .contact_times import relation
    cache = {}
    def points(t):
        if t not in cache:
            cache[t] = sample(t)[ids]
        return cache[t]
    ticks = np.array([k for k,_,_ in brackets])
    for _ in range(extra):
        steps *= 2
        ticks = np.r_[2*ticks,2*ticks+1]
        x = np.stack([points(k/steps) for k in ticks])
        y = np.stack([points((k+1)/steps) for k in ticks])
        r = np.broadcast_to(acc/(8*steps**2)+SPACE,(len(x),6))
        status = classify(x,y,r)
        ticks = np.sort(ticks[status<0])
        if not len(ticks):
            return []
    groups = []
    for run in np.split(ticks,np.flatnonzero(np.diff(ticks)>1)+1):
        t = np.r_[run,run[-1]+1]/steps
        samples = np.stack([points(s) for s in t])
        labels = state(samples).tolist()
        # 各小区間で両端が同じ場合も確認する。共有する端点の重複を避ける。
        probes = {}
        for k,l,h in zip(run,labels,labels[1:]):
            if l==h and l>=0:
                item = probe(sample,ids,[[int(k),l,h]],steps)
                if item and item["kind"]!="same":
                    probes[item["time"]] = item
        checks = [[float(s),relation(p)] for s,p in zip(t,samples)]
        # 共面の面積重複は3次元の投影では余裕0。正確な2次元の関係で補う。
        if any(label=="overlap" for _,label in checks):
            labels = [{"overlap":1,"separate":0}.get(label,l) for l,(_,label) in zip(labels,checks)]
        for s in probes:
            checks.append([s,relation(points(s))])
        states = dict(zip(t,labels))
        states.update({s:item["state"] for s,item in probes.items()})
        groups.append(dict(range=[float(t[0]),float(t[-1])],samples=sorted(checks),
                           states=[states[s] for s in sorted(states)],probes=list(probes.values())))
    return groups


def inspect(a,b,first,last,acceleration,sample,depth,extra=0):
    """sample(t) は両部品の頂点を結合した配列。時間は1コマを1とする。"""
    ta,tb = a.tri,b.tri+len(first[0])
    p,q = np.vstack(first).astype(float),np.vstack(last).astype(float)
    # 共通の直線移動を引いても加速度と交差は変わらない。
    drift = (q-p).mean(0)
    q = q-drift
    radius = acceleration/8+SPACE
    i,j = _pairs(*boxes(p[ta],q[ta],radius[ta]),*boxes(p[tb],q[tb],radius[tb]),False)
    ids = np.column_stack([ta[i],tb[j]])
    x,y = p[ids],q[ids]
    base = classify(x,y,radius[ids])
    pending = np.flatnonzero(base<0)
    result = dict(total=len(ta)*len(tb),boxes=len(ids),
                  continuous=int((base==1).sum()),evaluations=0,details=[])
    # 初回の分離には箱で除いた組も含める。
    result["separated"] = result["total"]-len(pending)-result["continuous"]
    if extra:
        # 弦との差が厳密に0の面に限る。補間の丸めを避け、元の両端を渡す。
        from .contact_times import planar,slide
        last_vertices = np.vstack(last)
        linear = pending[(acceleration[ids[pending]]==0).all(1)]
        flat = []
        for z in linear:
            timeline = planar(p[ids[z]],last_vertices[ids[z]])
            motion = slide(p[ids[z]],last_vertices[ids[z]])
            if timeline is None and motion is None:
                continue
            flat.append(z)
            detail = dict(triangles=[int(a.faces[i[z]]),int(b.faces[j[z]])],
                          brackets=[],chord=[],probe=None)
            if timeline is not None:
                detail["planar"] = timeline
            if motion is not None:
                detail["slide"] = motion
            result["details"].append(detail)
        if flat:
            pending = np.setdiff1d(pending,flat)
    if not len(pending):
        return result
    i,j,ids,x,y = (v[pending] for v in (i,j,ids,x,y))
    start,end = x,y
    owner = np.arange(len(ids))
    slot = np.zeros(len(ids),int)
    resolved = np.full(len(ids),-1,np.int8)
    for level in range(1,depth+1):
        # 同じ時刻の姿勢を、細分が必要な全組で共有する。
        mid = np.empty_like(x)
        for tick in np.unique(slot):
            t = (tick*2+1)/(2**level)
            pick = slot==tick
            mid[pick] = (sample(float(t))-t*drift)[ids[owner[pick]]]
            result["evaluations"] += 1
        x,y = np.concatenate((x,mid)),np.concatenate((mid,y))
        owner = np.tile(owner,2)
        slot = np.r_[slot*2,slot*2+1]
        r = acceleration[ids[owner]]/(8*4**level)+SPACE
        status = classify(x,y,r)
        resolved[owner[status>=0]] = status[status>=0]
        if level==depth:
            break
        keep = status<0
        if not keep.any():
            break
        x,y,slot,owner = (v[keep] for v in (x,y,slot,owner))
    # 若い段で確定した区間の状態は隣接する保留区間の端と一致する。
    unresolved = np.flatnonzero(status<0)
    open_ids = np.unique(owner[unresolved])
    resolved[open_ids] = -1
    result["continuous"] += int(np.count_nonzero(resolved==1))
    result["separated"] += int(np.count_nonzero(resolved==0))
    if not len(open_ids):
        return result
    order = unresolved[np.lexsort((slot[unresolved],owner[unresolved]))]
    lo,hi = state(x[order]),state(y[order])
    idx,u,v,labels = windows(start[open_ids],end[open_ids])
    for k,z in enumerate(open_ids):
        use = np.flatnonzero(owner[order]==z)
        ticks = slot[order[use]]
        bracket = [[int(tick),int(l),int(h)] for tick,l,h in zip(ticks,lo[use],hi[use])]
        chord = [[float(u[m]),float(v[m]),int(labels[m])] for m in np.flatnonzero(idx==k)]
        result["details"].append(dict(triangles=[int(a.faces[i[z]]),int(b.faces[j[z]])],
            brackets=bracket,chord=chord,probe=probe(sample,ids[z],bracket,2**depth)))
        if extra:
            result["details"][-1]["groups"] = refine(sample,ids[z],acceleration[ids[z]],
                                                     bracket,2**depth,extra)
    result["details"].sort(key=lambda d:d["triangles"])
    return result
