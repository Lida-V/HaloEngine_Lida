# Copyright (c) 2026 Lida
"""Direct3D 11。弧・粒子・軌跡は各区間の端点、気体は格子の密度で渡す。"""
import ctypes
import math
import numpy as np
from ..core.geom import ROOT, lin, ptr
from ..core.render import LAMP, LAMP_SHADOWS, look_at, perspective
from .sim import arc_shape, origin
from .geometry import stroke, shell
from . import light, material, maps, model, solid as shapes
from ..core.gpu import lack


def settings(q):
    params = np.zeros((16,4), np.float32)
    params[1] = len(q["colors"]), q.get("opacity",1), q.get("glow",.75), q["type"]=="gas"
    for i, color in enumerate(q["colors"]):
        params[4+i,:3] = lin(color)
    if q["type"]=="gas":
        params[2] = *origin(q,0), q.get("span",2.)
        params[3] = q.get("density",7), q.get("bands",0), q.get("cells",32), 0
    return params


def arc(q, t):
    axis, radius, width, gain = arc_shape(q,t)
    center = origin(q,t)
    a = axis*(radius-width)[:,None] + center
    b = axis*(radius+.38*width)[:,None] + center
    spans = np.zeros((len(a)-1,4,4), np.float32)
    spans[:,0,:3],spans[:,1,:3] = a[:-1],a[1:]
    spans[:,2,:3],spans[:,3,:3] = b[:-1],b[1:]
    spans[:,2,3] = -1
    spans[:,3,3] = 1
    return spans, gain


def shape(q,t):
    if q["type"]=="stroke":
        parts,gain = stroke(q,t)
        data = np.zeros((len(parts),4,4),np.float32)
        data[:,:2] = parts
        data[:,2,3] = 3
    else:
        faces,_,gain = shell(q,t)
        data = np.zeros((len(faces),4,4),np.float32)
        data[:,:,:3] = faces
        data[:,0,3] = q.get("rim",.92)
        data[:,2,3] = -2
    data[:,3,3] = 1
    return data,gain


def particles(cloud, tick, path, velocity=None):
    if cloud.q.get("petal"):
        from .emit import petal_faces
        faces=petal_faces(cloud,tick)
        if not len(faces):
            return None
        data=np.zeros((len(faces),4,4),np.float32)
        data[:,:3,:3]=faces
        # VfxVS は四隅から2三角を描く。後半を面積0にして原点への帯を防ぐ。
        data[:,3,:3]=data[:,2,:3]
        data[:,2,3]=-2
        data[:,3,3]=1
        return data
    age = (tick-cloud.birth)/cloud.lifetime
    ids = np.flatnonzero((age>=0) & (age<1))
    if not len(ids):
        return None
    p = path[:,ids]
    n, count = p.shape[:2]
    spans = np.zeros((n,count,4,4), np.float32)
    widths = cloud.width[ids]*(1-age[ids]**2)
    spans[-1,:,0,:3] = p[-1]
    spans[-1,:,0,3] = widths
    spans[-1,:,2,3] = np.where(cloud.stars[ids],1,2)
    if "star_axis" in cloud.q:
        spans[-1,:,1,:3] = cloud.q["star_axis"]
    elif cloud.q.get("star_velocity"):
        spans[-1,:,1,:3] = (cloud.v if velocity is None else velocity)[ids]
    spans[-1,:,1,3] = cloud.q.get("star_aspect",2)
    spans[:,:,3,3] = np.minimum(1, 3*(1-age[ids]))
    if n>1:
        w = np.linspace(0,1,n)[:,None]*widths
        spans[:-1,:,0,:3] = p[:-1]
        spans[:-1,:,1,:3] = p[1:]
        spans[:-1,:,0,3] = w[:-1]
        spans[:-1,:,1,3] = w[1:]
        spans[:-1,:,2,3] = 3
    return spans.reshape(-1,4,4)


def strand(q, t):
    """材質つきの線。道のりの割合を、使っていない欄で渡す"""
    parts, gain = stroke(q,t,flow=True)
    data = np.zeros((len(parts),4,4),np.float32)
    data[:,:2] = parts[:,:,:4]
    data[:,2,:2] = parts[:,:,4]
    data[:,2,3] = 3.5
    data[:,3,3] = 1
    if len(parts):
        # 節の向き。つながる区間どうしの平均を八面体で畳み、空いている4つの欄へ入れる
        d = parts[:,1,:3]-parts[:,0,:3]
        d /= np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-12)
        joined = np.linalg.norm(parts[1:,0,:3]-parts[:-1,1,:3],axis=1)<1e-7
        joined &= (d[1:]*d[:-1]).sum(1)>-.5              # 折り返しは平均しない
        a,b = d.copy(),d.copy()
        mean = d[1:]+d[:-1]
        a[1:][joined] = b[:-1][joined] = mean[joined]
        ends = np.stack([a,b],1)
        ends /= np.maximum(np.abs(ends).sum(-1,keepdims=True),1e-12)
        flat = ends[...,:2].copy()
        below = ends[...,2]<0
        flat[below] = (1-np.abs(ends[below][:,1::-1]))*np.where(ends[below][:,:2]>=0,1,-1)
        data[:,2,2],data[:,3,0],data[:,3,1:3] = flat[:,0,0],flat[:,0,1],flat[:,1]
    return data, gain


def ribbon(q, t):
    """材質つきの弧。尾からの割合を両端へ書く"""
    axis, radius, inner, outer, phi, gain = material.ribbon(q,t)
    center = origin(q,t)
    a = axis*(radius-inner)[:,None]+center
    b = axis*(radius+outer)[:,None]+center
    spans = np.zeros((len(a)-1,4,4),np.float32)
    spans[:,0,:3],spans[:,1,:3] = a[:-1],a[1:]
    spans[:,2,:3],spans[:,3,:3] = b[:-1],b[1:]
    spans[:,0,3],spans[:,1,3] = phi[:-1],phi[1:]
    spans[:,2,3] = -1
    spans[:,3,3] = 1
    return spans, gain


def sprites(cloud, tick, path, velocity=None):
    """材質つきの粒。大きさ・濃さ・削れは、粒の一生の割合で決める"""
    age = (tick-cloud.birth)/cloud.lifetime
    ids = np.flatnonzero((age>=0) & (age<1))
    if not len(ids):
        return None
    m, u = cloud.q["material"], age[ids]
    p = path[:,ids]+material.offset(m,ids)
    n, count = p.shape[:2]
    spans = np.zeros((n,count,4,4),np.float32)
    width = cloud.width[ids]*material.life(m,"size",u)
    tip = spans[-1]
    tip[:,0,:3] = p[-1]
    tip[:,0,3] = width
    tip[:,2,3] = 2
    if material.value(m,"align"):
        axis = np.asarray(cloud.q["star_axis"]) if "star_axis" in cloud.q else (cloud.v if velocity is None else velocity)[ids]
        tip[:,1,:3] = axis
        if "pivot" in m:                                     # 根元を発生点に置く。奥へ倒れた分だけ短く見せる
            unit = tip[:,1,:3]/np.maximum(np.linalg.norm(tip[:,1,:3],axis=1,keepdims=True),1e-9)
            tip[:,1,:3] = unit
            tip[:,1,3] = 1
            tip[:,0,:3] += unit*(width*material.value(m,"aspect")*m["pivot"])[:,None]
    seconds = (tick-cloud.birth[ids])/120
    tip[:,2,0] = 1-material.flat(m,ids,seconds)
    tip[:,3,0] = material.angles(m,ids,seconds)
    tip[:,3,1] = material.value(m,"aspect")
    tip[:,3,2] = material.life(m,"wear",u)
    tip[:,2,1] = material.ages(m,ids,u)
    spans[:,:,3,3] = material.life(m,"fade",u)
    if n>1:
        w = np.linspace(0,.6,n)[:,None]*width
        spans[:-1,:,0,:3],spans[:-1,:,1,:3] = p[:-1],p[1:]
        spans[:-1,:,0,3],spans[:-1,:,1,3] = w[:-1],w[1:]
        spans[:-1,:,2,3] = 3
    return spans.reshape(-1,4,4)


def solid(renderer, params):
    """直前の層を立体の粒にする。形は場面ごとに1度だけ送る"""
    d = renderer.d
    if not hasattr(d,"hr_vfx_model"):
        raise RuntimeError(lack("効果（VFX）", "立体の粒には engine/build.cmd で更新したDLLが必要です"))
    p = np.ascontiguousarray(params[16:])
    i = int(p[0,0])
    if i>=shapes.BASE:
        i = _own(renderer,i)
    elif not d.hr_vfx_mesh(i,0,None):
        a = model.template(model.KINDS[i])
        if not d.hr_vfx_mesh(i,len(a),ptr(a)):
            raise RuntimeError(renderer._err())
    if not d.hr_vfx_model(i,ptr(p)):
        raise RuntimeError(renderer._err())
    if len(p)>4:                                         # VX38 質感
        if not hasattr(d,"hr_vfx_finish"):
            raise RuntimeError(lack("効果（VFX）", "透ける立体と質感には engine/build.cmd で更新したDLLが必要です"))
        full = np.zeros((8,4),np.float32)
        full[:len(p)] = p
        if not d.hr_vfx_finish(ptr(full),int(p[4,0]>0)):
            raise RuntimeError(renderer._err())


SLOTS = range(8,16)                                          # 自作モデルの置き場。型の立体は 0〜7


def _own(renderer, number):
    """自作モデルの置き場。足りなくなったら、このコマで使っていない物と入れ替える"""
    d, a = renderer.d, shapes.corners(number)
    have = renderer.__dict__.setdefault("_vfx_solids",{})        # 番号 → 置き場。古く使った順
    slot = have.pop(number,None)
    if slot is None:
        slot = next((s for s in SLOTS if s not in have.values()),None)
        if slot is None:
            old = next((n for n in have if n not in renderer._vfx_used),None)
            if old is None:
                raise ValueError(f"1コマに描ける自作モデルは {len(SLOTS)} 種までです（砕けた形も1種と数えます）")
            slot = have.pop(old)
        if not d.hr_vfx_mesh(slot,len(a),ptr(a)):
            raise RuntimeError(renderer._err())
    elif (number in shapes.MOLTEN or d.hr_vfx_mesh(slot,0,None)!=len(a)) and not d.hr_vfx_mesh(slot,len(a),ptr(a)):
        raise RuntimeError(renderer._err())
    have[number] = slot
    renderer._vfx_used.add(number)
    return slot


def skin(renderer, params):
    """材質の8組を直前の層へ付ける。素材は場面ごとに1度だけ送る"""
    d = renderer.d
    if not hasattr(d,"hr_vfx_skin"):
        raise RuntimeError(lack("効果（VFX）", "VFXの材質には engine/build.cmd で更新したDLLが必要です"))
    if not d.hr_vfx_maps(0,0,None):
        a = maps.upload()
        if not d.hr_vfx_maps(a.shape[1],len(a),ptr(a)):
            raise RuntimeError(renderer._err())
    p = np.ascontiguousarray(params[16:])
    if not d.hr_vfx_skin(ptr(p)):
        raise RuntimeError(renderer._err())


def strips(x, n):
    """弧を幅方向に n 本へ分ける。何本目かは c.w の端数で VfxVS へ渡す"""
    out = np.repeat(x,n,0)
    k = np.tile(np.arange(n),len(x))[:,None]
    a, c = np.repeat(x[:,:2,:3],n,0), np.repeat(x[:,2:,:3],n,0)          # 内側の両端、外側の両端
    out[:,:2,:3] = a+(c-a)*(k/n)[:,:,None]
    out[:,2:,:3] = a+(c-a)*((k+1)/n)[:,:,None]
    out[:,2,3] = -1-(k[:,0]+16*n)/4096
    return np.ascontiguousarray(out,np.float32)


def sliced(layers,view):
    """層をまたいで奥から描くため、奥行きで切り分ける。輪の手前と奥、雲の中の弧のように、
    1つの原点では前後が決まらない組に使う。気体と歪みは切らずに、中心の奥行きへ置く。
    区切りの半分は、別の層どうしが近い所（交点のまわり）の奥行きへ集める"""
    chosen = [[p,x] for p,x in layers if p[3,3]>1]
    if not chosen:
        return layers
    count = int(max(p[3,3] for p,_ in chosen))
    depth, spots, sizes = [], [], []
    for item in chosen:
        p,x = item
        if p[1,3] or p[11,3]>0:
            q, wide = p[2,:3][None], np.zeros(1)
        else:
            if len(p) not in (20,23) and ((x[:,2,3]<=-1) & (x[:,2,3]>-1.5)).all():       # 弧。幅を、長さと同じくらいまで分ける
                w, l = (np.median(np.linalg.norm(x[:,b,:3]-x[:,0,:3],axis=1)) for b in (2,1))
                n = int(np.clip(np.ceil(w/max(l,1e-6)),1,4))
                if n>1:
                    item[1] = x = strips(x,n)
            mode, wide = x[:,2,3], x[:,0,3].copy()       # 線は両端、面は四隅、粒は中心
            q = x[:,0,:3].copy()
            line, face = np.flatnonzero(mode>2.5), np.flatnonzero(mode<0)
            if len(line):
                q[line] = (q[line]+x[line,1,:3])*.5
            if len(face):
                y = x[face]
                q[face] = (y[:,0,:3]+y[:,1,:3]+y[:,2,:3]+y[:,3,:3])*.25
                wide[face] = np.sqrt(((y[:,3,:3]-y[:,0,:3])**2).sum(1))*.5
        spots.append(p[0,:3]+q*p[0,3])
        sizes.append(wide*p[0,3])
        depth.append(spots[-1]@view[2,:3])
    lo, hi = min(d.min() for d in depth), max(d.max() for d in depth)
    close = []
    if len(chosen)>1:                                    # 升目へ分け、別の層と隣り合う升にある物を集める
        base = np.min([q.min(0) for q in spots],0)
        span = float((np.max([q.max(0) for q in spots],0)-base).max())
        side = int(np.clip(span/max(3*max(float(np.median(w)) for w in sizes),1e-6),1,24))
        at = [tuple(np.minimum((q-base)*(side/max(span,1e-6)),side-1).astype(int).T) for q in spots]
        room = np.zeros((len(chosen),side+2,side+2,side+2),np.int8)
        for i,(x,y,z) in enumerate(at):
            room[i,x+1,y+1,z+1] = 1
        for axis in (1,2,3):                             # 隣の升まで広げる
            g = room.copy()
            here, there = [slice(None)]*4, [slice(None)]*4
            here[axis], there[axis] = slice(1,None), slice(None,-1)
            room[tuple(here)] |= g[tuple(there)]
            room[tuple(there)] |= g[tuple(here)]
        full = room.sum(0)
        close = [d[full[x+1,y+1,z+1]-room[i,x+1,y+1,z+1]>0] for i,(d,(x,y,z)) in enumerate(zip(depth,at))]
    crowd = np.concatenate(close) if close else np.empty(0)
    extra = count//2 if len(crowd)>=8 else 0
    edges = np.linspace(lo,hi,count-extra+1)[1:-1]
    if extra:
        edges = np.sort(np.r_[edges,np.quantile(crowd,np.linspace(0,1,extra))])
    # 層ごとに1度だけ奥から並べ、区切りの位置で切る。同じ層の中も奥からになる
    rows, cuts, total = [], [], []
    for (p,x),d in zip(chosen,depth):
        order = np.argsort(d,kind="stable")
        rows.append(x if len(d)==1 else np.ascontiguousarray(x[order]))
        cuts.append(np.r_[0,np.searchsorted(d[order],edges),len(d)])
        total.append(np.r_[0,np.cumsum(d[order])])
    parts = []
    for k in range(len(edges)+1):
        here = [i for i in range(len(chosen)) if cuts[i][k+1]>cuts[i][k]]
        mean = {i:(total[i][cuts[i][k+1]]-total[i][cuts[i][k]])/(cuts[i][k+1]-cuts[i][k]) for i in here}
        for i in sorted(here,key=mean.get):
            p,x = chosen[i][0],rows[i]
            parts.append((p,x if len(depth[i])==1 else x[cuts[i][k]:cuts[i][k+1]]))
    out = []
    for p,x in layers:                                   # 固定順の層の位置は変えない
        if p[3,3]<=1:
            out.append((p,x))
        elif parts:
            out += parts
            parts = []
    return out


def ordered(layers,view):
    # 有効化した層同士を交換し、固定順で合成する層の位置を変えない。
    result = list(sliced(layers,view))
    indices = [i for i,(params,_) in enumerate(result) if params[3,3]==1]
    def depth(item):
        p = item[0]
        return view[2,:3] @ (p[0,:3]+p[2,:3]*p[0,3])
    for i,item in zip(indices,sorted((result[j] for j in indices),key=depth)):
        result[i] = item
    return result


def glow(renderer, rows, focus, radius):
    """灯りを送る形にする。影は場面の灯りが使った残りへ、設計の並び順で割り当てる"""
    rows = list(rows)
    data = np.zeros(len(rows),LAMP)
    used = getattr(renderer,"light_shadows",0)
    c = np.asarray(focus,float)
    for i,(x,y,z,rgb,power,reach,shadow) in enumerate(rows):
        data["p"][i] = x,y,z,reach
        data["c"][i] = [*(np.asarray(rgb)*power),-1]
        dist = float(np.linalg.norm([x,y,z]-c))
        if shadow&1 and used<LAMP_SHADOWS and .3<dist<reach+radius:
            fov = 2*math.degrees(min(math.asin(min(radius*1.15/dist,1.)),1.3))
            data["m"][i] = perspective(fov,1.,.35,reach+1) @ look_at([x,y,z],c)
            data["c"][i,3] = used
            used += 1
    rest = [i for i,r in enumerate(rows) if r[6]&2 and data["c"][i,3]<0]
    if rest:
        from . import block
        data = block.attach(renderer,data,rest)
    return data


def submit(renderer, layers, view=None, focus=(0,0,.8), radius=1.6):
    d = renderer.d
    if not hasattr(d,"hr_vfx_begin"):
        raise RuntimeError(lack("効果（VFX）", "VFX描画には engine/build.cmd で更新したDLLが必要です"))
    path = ctypes.c_wchar_p(str(ROOT/"engine/vfx.hlsl"))
    if not d.hr_vfx_begin(path):
        raise RuntimeError(renderer._err())
    renderer._vfx_used = set()
    try:
        for params, data in (ordered(layers,view) if view is not None else layers):
            gas = bool(params[1,3])
            count, cells = (0,len(data)) if gas else (len(data),0)
            if (params.shape not in ((16,4),(20,4),(23,4),(24,4)) or not params.flags.c_contiguous or params.dtype != np.float32
                or not data.flags.c_contiguous or data.dtype != (np.uint8 if gas else np.float32)
                or data.shape != ((cells,)*3 if gas else (count,4,4))):
                raise ValueError("VFX描画データの形が不正です")
            if not d.hr_vfx_layer(ptr(params),count,cells,ptr(data)):
                raise RuntimeError(renderer._err())
            if len(params)==24:
                skin(renderer,params)
            elif len(params) in (20,23):
                solid(renderer,params)
        rows = glow(renderer,light.limit(getattr(layers,"lamps",())),focus,radius)      # 場面へ置くときと同じ数に絞る。検査や単体の描画も同じ明るさになる
        if len(rows):
            if not hasattr(d,"hr_vfx_lamps"):
                raise RuntimeError("効果の光には engine/build.cmd で更新したDLLが必要です")
            if not d.hr_vfx_lamps(len(rows),ptr(rows)):
                raise RuntimeError(renderer._err())
    except Exception:
        d.hr_vfx_begin(None)
        raise
