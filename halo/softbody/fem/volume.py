"""ソリッドの動解析とGLBへの境界面の書き出し。"""
import numpy as np
from . import Solid, scalar, array


def boundary(x,t):
    faces = t[:,[[1,2,3],[0,3,2],[0,1,3],[0,2,1]]].reshape(-1,3)
    _,first,count = np.unique(np.sort(faces,axis=1),axis=0,return_index=True,return_counts=True)
    if count.max()>2:
        raise ValueError("3要素以上が同じ面を共有しています")
    i = first[count==1]
    f = faces[i].copy()
    a,b,c = x[f].transpose(1,0,2)
    flip = np.einsum("ij,ij->i",np.cross(b-a,c-a),x[t.ravel()[i]]-a)>0
    f[flip] = f[flip,::-1]
    return f


def build(cfg):
    if "block" in cfg:
        from ...acoustics.elastic import block
        if "points" in cfg or "tets" in cfg:
            raise ValueError("blockと直接入力は併用できません")
        b = cfg["block"]
        if not isinstance(b,dict) or set(b)!={"size","cells"}:
            raise ValueError("blockにはsizeとcellsが必要です")
        size = array(b["size"],(3,),"size")
        cells = b["cells"]
        if size.min()<=0 or not isinstance(cells,(tuple,list)) or len(cells)!=3 or any(type(n)!=int or not 1<=n<=32 for n in cells):
            raise ValueError("寸法と分割数を確認してください")
        x,t = block(size,cells)
    else:
        x,t = cfg["points"],cfg["tets"]
    mat = cfg.get("material",{})
    if not isinstance(mat,dict) or mat.keys()-{"young","poisson","density","fiber","fiber_pa"}:
        raise ValueError("材料設定の項目を確認してください")
    mat = mat.copy()
    if "fiber" in mat and np.shape(mat["fiber"])==(3,):
        mat["fiber"] = np.tile(mat["fiber"],(len(t),1))
    return Solid(x,t,**mat)


def simulate(cfg):
    fps,count = cfg["fps"],cfg["frames"]
    steps = cfg.get("substeps",4)
    if (type(fps)!=int or not 10<=fps<=120 or type(count)!=int or not 2<=count<=600
            or type(steps)!=int or not 1<=steps<=32):
        raise ValueError("fps、frames、substepsを確認してください")
    if cfg.keys()-{"block","points","tets","material","fps","frames","substeps","fixed",
                  "loads","gravity","solver","activation"}:
        raise ValueError("不明なFEM設定があります")
    s = build(cfg)
    x = s.rest
    if count*len(x)>4_000_000:
        raise ValueError("短いカットに分けてください")
    def selection(item):
        if isinstance(item,str) and item in ("-x","+x","-y","+y","-z","+z"):
            a = x[:,"xyz".index(item[1])]
            return np.flatnonzero(a==(a.min() if item[0]=="-" else a.max()))
        if not isinstance(item,list) or any(type(i)!=int or not 0<=i<len(x) for i in item) or len(item)!=len(set(item)):
            raise ValueError("節点番号を確認してください")
        return np.array(item,dtype=int)
    fixed = np.zeros(len(x),bool)
    fixed[selection(cfg.get("fixed",[]))] = True
    gravity = array(cfg.get("gravity",[0.,0.,0.]),(3,),"gravity")
    loads = []
    for load in cfg.get("loads",[]):
        if set(load)!={"nodes","force","curve"}:
            raise ValueError("荷重にはnodes、force、curveを指定してください")
        ids = selection(load["nodes"])
        if not len(ids) or fixed[ids].any():
            raise ValueError("荷重には自由な節点を選択してください")
        loads.append((ids,array(load["force"],(3,),"force")/len(ids),array(load["curve"],(count,),"curve")))
    activation = array(cfg.get("activation",[0]*count),(count,),"activation")
    options = cfg.get("solver",{})
    if not isinstance(options,dict) or options.keys()-{"damping","iterations","tolerance","plane","friction","contact_pa"}:
        raise ValueError("不明なソルバー設定です")
    v = np.zeros_like(x)
    frames = [x]
    stats = []
    stress = 0.
    for i in range(1,count):
        for j in range(1,steps+1):
            t = j/steps
            force = s.mass[:,None]*gravity
            for ids,amount,curve in loads:
                force[ids] += amount*((1-t)*curve[i-1]+t*curve[i])
            active = float((1-t)*activation[i-1]+t*activation[i])
            x,v,row = s.step(x,v,1/(fps*steps),force=force,fixed=fixed,activation=active,**options)
            stats.append(row)
        frames.append(x)
        sigma,_ = s.energy(x,active,stress=True)
        stress = max(stress,float(np.linalg.norm(sigma,axis=(1,2)).max()))
    report = dict(fps=fps,frames=count,physics_hz=fps*steps,points=len(x),tets=len(s.tets),
                  peak_stress_norm_pa=stress, peak_mm=float(np.linalg.norm(np.array(frames)-s.rest,axis=2).max()*1000),
                  **summary(stats))
    return s,np.stack(frames),report


def summary(stats):
    return dict(min_J=min(q["min_J"] for q in stats),max_J=max(q["max_J"] for q in stats),
                max_residual_N=max(q["residual_N"] for q in stats),
                max_volume_change=max(abs(q["volume_ratio"]-1) for q in stats),
                max_penetration_mm=max(q["penetration_mm"] for q in stats))


def solid(source,out):
    from ..studio import Animation, read
    from ...core.coords import world_to_glb
    s,frames,report = simulate(read(source))
    ids,tri = np.unique(boundary(s.rest,s.tets).ravel(),return_inverse=True)
    points = world_to_glb(frames[:,ids])
    anim = Animation("FEM",len(frames),report["fps"])
    targets = [dict(POSITION=anim.w.sparse(row-points[0])) for row in points[1:]]
    node = anim.surface("solid",points[0],tri.reshape(-1,3),targets)
    anim.track(node,"weights",np.eye(len(frames),dtype=np.float32)[:,1:].ravel(),"SCALAR")
    anim.w.save(out)
    return report
