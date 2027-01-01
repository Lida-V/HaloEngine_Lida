# Copyright (c) 2026 Lida
"""D3D11に1刻み分の雨・飛沫と衝突面を渡す。長さ・位置の単位はdoubleの要素数。"""
import ctypes as ct
import numpy as np
from ..core.geom import dll, ptr
from . import tracks
from .mesh import rotz

GRID = 16+8*4096


def _prepare(sim, *, tick=None, initial=False):
    from .fluid import DT, G
    s = sim.flow if tick is None else sim._saved[min(sim._saved)]
    t = (s.tick if tick is None else tick)*DT
    count = len(s.rain)+len(s.spray)
    n = sim.n
    m = 0 if sim.obstacle is None else len(sim.obstacle)
    entries = sim.moving.entries
    actor = sim.actor
    bones = 0 if actor is None else len(actor.radius)
    faces = 0 if actor is None else len(actor.garment.faces)
    vertices = 0
    if faces:
        points = actor.surface(t).points
        vertices = len(points)

    # 16語の条件、粒、標高、水深、静止物、移動物、体、移動物の面、髪・裾の面と包囲矩形。
    grid = GRID
    lake = grid+2*n*n+m*m
    objects = lake+(n*n+63)//64
    capsules = objects+11*len(entries)
    start = capsules+9*bones
    cloth = start+9*sum(len(tree.T) for _,_,tree,_,_ in entries)
    masks = cloth+5+2*vertices+2*faces+4*((faces+63)//64)
    words = masks+(len(actor.garment.extra) if faces else 0)
    if words>1<<24:
        raise RuntimeError("雨の衝突面と粒の総量が128MiBを超えています")
    data = getattr(sim,"_rain_buffer",None)
    # 地形の遮蔽、湖、移動物の局所面、人体の面番号は組立後に不変。
    key = (sim.obstacle,sim.lake,sim.moving,actor)
    old = getattr(sim,"_rain_key",())
    refresh = (len(old)!=len(key) or any(x is not y for x,y in zip(key,old))
               or getattr(sim,"_rain_words",None)!=words)
    if data is None or len(data)<words:
        sim._rain_buffer = data = np.empty((words+8191)//8192*8192,np.float64)
        refresh = True
    data[:16] = (count,len(s.rain),*sim.bounds[:3],DT,G*DT,G*DT*DT*.5,
                 n,m,len(entries),objects,bones,capsules,faces,cloth)
    particles = data[16:16+8*count].reshape(count,8)
    if tick is None or initial:
        if tick is not None: data[16:grid].fill(0)
        particles[:len(s.rain),:8] = s.rain
        particles[len(s.rain):,:8] = s.spray
        data[grid:grid+n*n] = s.surface.ravel()
        data[grid+n*n:grid+2*n*n] = s.h.ravel()
    if tick is not None and sim.splash:
        data[0]+=min(1024,len(s.rain))
    if refresh:
        if m:
            data[grid+2*n*n:lake] = sim.obstacle.ravel()
        mask = np.packbits(sim.lake,bitorder="little")
        data[lake:objects] = 0.
        data[lake:objects].view(np.uint8)[:len(mask)] = mask
    for row,(obj,base,tree,radius,z0) in zip(data[objects:capsules].reshape(-1,11),entries):
        pose = tracks.sample(obj,t)
        k = pose[4]/base[4]
        c,sin = rotz(pose[3]-base[3])[:2,0]
        rise = max(0.,pose[2]-tracks.sample(obj,t-DT)[2])
        row[:] = (*pose[:3],k,c,sin,radius*k,z0,rise,start,len(tree.T))
        end = start+9*len(tree.T)
        if refresh:
            data[start:end] = tree.V[tree.T].ravel()
        start = end
    if bones:
        ends = actor.at(t)
        caps = data[capsules:capsules+9*bones].reshape(bones,9)
        caps[:,:6] = ends.reshape(-1,6)
        caps[:,6] = actor.radius
        caps[:,7] = np.maximum(0.,(ends[:,:,2]-actor.at(t-DT)[:,:,2]).max(1))
        caps[:,8] = actor.kinds
    data[cloth:cloth+5] = 0.
    if faces:
        # 頂点・面とも16バイト。前の時刻は上昇幅の計算に使う高さのみ。
        x,y = points[:,:2].T
        data[cloth:cloth+5] = (vertices,x.min(),y.min(),x.max(),y.max())
        start = cloth+5
        end = start+2*vertices
        v = data[start:end].view(np.float32).reshape(vertices,4)
        v[:,:3] = points
        v[:,3] = actor.surface(t-DT).points[:,2]
        if refresh:
            tris = data[end:end+2*faces].view(np.uint32).reshape(faces,4)
            tris[:,:3] = actor.garment.faces
            tris[:,3] = actor.garment.packed
            data[masks:words] = actor.garment.extra
    if refresh:
        sim._rain_ticket = 0
        sim._rain_key = key
        sim._rain_words = words
    return data[:words],particles


def advance(sim, *, apply=False):
    """雨と飛沫を進める。本番では集計・着水も反映、比較試験では衝突一覧を返す。"""
    d = dll()
    run = getattr(d,"hr_rain_step",None)
    if run is None or not hasattr(d,"hr_rain_heights"):
        raise RuntimeError("雨のGPU計算に対応したDLLが必要です")
    if run.argtypes is None:
        run.argtypes = [ct.c_int,ct.c_void_p,ct.c_int,ct.c_void_p]
        run.restype = ct.c_int
    data,particles = _prepare(sim)
    sim._rain_stats = stats = np.empty(12,np.uint32)
    sim._rain_ticket = run(len(data),ptr(data),sim._rain_ticket,ptr(stats))
    if not sim._rain_ticket:
        raise RuntimeError(d.hc_error().decode("utf8","replace"))
    s = sim.flow
    output = data[17:17+5*len(particles)].reshape(-1,5)
    rain = output[:len(s.rain)]
    spray = output[len(s.rain):]
    s.rain[:,2],s.rain[:,6] = rain[:,0],rain[:,1]
    s.spray[:,2],s.spray[:,6] = spray[:,0],spray[:,1]
    s.spray[:,:2] = spray[:,2:4]
    s.spray = s.spray[(spray[:,4].astype(np.uint32)&1)==0]
    meta = rain[:,4].astype(np.intp)
    hit = np.flatnonzero(meta&1)
    if apply:
        if len(hit):
            for name,num in zip(("ground","static","moving","actor","hair","hem","ornament","water"),stats):
                if num and name!="static":
                    s.counts[name] = s.counts.get(name,0)+int(num)
            s.counts["obstacle"] += len(hit)-int(stats[0])-int(stats[7])
            s.added += float(data[16])
            if stats[8]:
                start = GRID+sim.n**2
                s.h[:] = data[start:start+sim.n**2].reshape(s.h.shape)
        return rain[:,2],hit
    j,i = np.divmod(meta>>4,sim.n)
    return rain[:,2],((meta>>1)&7).astype(np.uint8),j,i,hit


def heights(sim, points, *, updated=False):
    """着弾の集計後に一度だけ、直前のGPU上の面と更新した水深から再生成の基準高さを得る。"""
    d = dll()
    run = d.hr_rain_heights
    if run.argtypes is None:
        run.argtypes = [ct.c_int]*3+[ct.c_void_p]*2
        run.restype = ct.c_int
    particles = np.zeros((len(points),8),np.float64)
    particles[:,:2] = points[:,:2]
    h = np.ascontiguousarray(sim.flow.h,np.float64)
    if not run(sim._rain_ticket,len(particles),sim.n,ptr(particles),None if updated else ptr(h)):
        raise RuntimeError(d.hc_error().decode("utf8","replace"))
    sim._rain_stats[9] += 32+64*len(points)+(0 if updated else 8*h.size)
    sim._rain_stats[10] += 8*len(points)
    return particles.ravel()[:len(points)]
