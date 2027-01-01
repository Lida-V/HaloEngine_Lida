"""全身のスキニングに重ねる四面体の二次変形。演算座標は静止姿勢のm。"""
from itertools import permutations
from contextlib import contextmanager

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from . import Solid, scalar
from .volume import summary
from ..actor import Mesh, skin_faces, install
from ..follow import STILL, edges, field, movable, stretch
from ...core.coords import world_to_skel, R_WORLD_SKEL
from ...core.geom import Tree, outward
from ...film.output_match import Frames


def cage(points, faces, pitch):
    """表面が通るセルと内部セルを共有節点で分割。表面の点は四面体座標で拘束。"""
    origin = points.min(0)-.37*pitch
    grid = (points-origin)/pitch
    shape = np.floor(grid.max(0)).astype(int)+1
    if np.prod(shape.astype(float))>2_500_000:
        raise ValueError("格子が大きすぎます。間隔または元モデルの寸法を確認してください")
    cells = np.indices(shape).reshape(3,-1).T
    center = origin+(cells+.5)*pitch
    tree = Tree(points,outward(points,faces))
    near,tri = tree.near(center)
    if (tri<0).any():
        raise ValueError("肌の面を取得できません")
    gap = center-near
    # 表面の穴付近で遠方まで内側扱いになるのを防ぐ。
    inside = (np.einsum("ij,ij->i",gap,tree.normal(tri))<0)&(np.linalg.norm(gap,axis=1)<.24)
    loc = np.floor(grid).astype(int)
    inside[np.ravel_multi_index(loc.T,shape)] = True
    cells = cells[inside]
    if len(cells)>40000:
        raise ValueError("人体の格子が細かすぎます。pitch_mmを大きくしてください")
    index = np.full(shape+1,-1,dtype=int)
    corners = np.indices((2,2,2)).reshape(3,-1).T
    index[tuple((cells[:,None,:]+corners).transpose(2,0,1))] = 0
    nodes = np.argwhere(index==0)
    index[tuple(nodes.T)] = np.arange(len(nodes))
    def chain(base,order):
        steps = np.eye(3,dtype=int)[order]
        return np.concatenate((base[:,None],base[:,None]+steps.cumsum(axis=-2)),axis=1)
    tets = np.concatenate([index[tuple(chain(cells,np.array(p)).transpose(2,0,1))]
                           for p in permutations(range(3))])
    u = grid-loc
    order = np.argsort(-u,axis=1)
    a,b,c = np.take_along_axis(u,order,axis=1).T
    ids = index[tuple(chain(loc,order).transpose(2,0,1))]
    weights = np.column_stack((1-a,a-b,b-c,c))
    transfer = csr_matrix((weights.ravel(),ids.ravel(),np.arange(0,4*len(u)+1,4)),
                          shape=(len(u),len(nodes)))
    rest = origin+nodes*pitch
    if not np.allclose(transfer@rest,points,atol=1e-10,rtol=0):
        raise ValueError("肌の四面体補間が一致しません")
    return rest,tets,transfer


def carrier(stage,skin,x):
    # 内部節点の骨の重みは静止時に近い肌の4点から補間する。
    distance,ids = cKDTree(skin.rest).query(x,k=4)
    weights = 1/np.maximum(distance,1e-6)**2
    weights /= weights.sum(1,keepdims=True)
    link = csr_matrix((weights.ravel(),skin.index[ids].ravel(),np.arange(0,4*len(ids)+1,4)),
                      shape=(len(x),len(skin.s.part.V)))
    bones = link@skin.s.weights
    local = world_to_skel(x,stage.scale)
    def place(pose):
        mat = (bones@pose[0].reshape(-1,12)).reshape(-1,3,4)
        position = np.einsum("ijk,ik->ij",mat[:,:,:3],local)+mat[:,:,3]
        return position,(mat[:,:,:3]@R_WORLD_SKEL)/stage.scale
    return place


@contextmanager
def mounted(stage,plan,cfg,*,capture=None,predict=None):
    if not isinstance(cfg,dict) or cfg.keys()-{"pitch_mm","young","poisson","density","damping",
            "support_hz","substeps","tolerance","iterations","inertia","clothing","layers","tissue","contact","still"}:
        raise ValueError("全身FEM設定の項目を確認してください")
    pitch = scalar(cfg.get("pitch_mm",55),15,120,"pitch_mm")*.001
    hz = scalar(cfg.get("support_hz",11),1,80,"support_hz")
    gain = scalar(cfg.get("inertia",.35),0,2,"inertia")
    sub = cfg.get("substeps",int(np.ceil(120/plan.fps)))
    if type(sub)!=int or not 1<=sub<=24:
        raise ValueError("substepsを確認してください")
    dt = 1/(sub*plan.fps)
    fs = Frames(stage,plan)
    surfaces = {q.part.name:q for q in fs.person}
    skin = Mesh(surfaces[stage.base.face.name],stage.scale,skin_faces(stage))
    names = cfg.get("clothing",[])
    if (not isinstance(names,list) or not all(isinstance(n,str) and n in surfaces and n!=skin.name for n in names)
            or len(set(names))!=len(names)):
        raise ValueError("FEMに追従する衣装の名前を確認してください")
    clothes = [Mesh(surfaces[n],stage.scale) for n in names]
    x,t,transfer = cage(skin.rest,skin.faces,pitch)
    place = carrier(stage,skin,x)
    # 全身で解いても、目・手袋・靴に接する所の見た目は動かさない。
    still = cfg.get("still",list(STILL))
    if not isinstance(still,list) or not all(isinstance(n,str) for n in still):
        raise ValueError("stillは動かさない骨の名前の配列で指定してください")
    shown = movable(stage.rig,skin.s.weights[skin.index],still)[:,None]
    material = {k:cfg[k] for k in ("young","poisson","density") if k in cfg}
    layers = cfg.get("layers",[])
    if not isinstance(layers,list):
        raise ValueError("layersは材料層の配列で指定してください")
    if layers:
        depth = cKDTree(skin.rest).query(x[t].mean(1))[0]*1000
        young = np.full(len(t),scalar(material.get("young",18000),1,1e10,"young"),float)
        for layer in layers:
            if not isinstance(layer,dict) or set(layer)!={"depth_mm","young"}:
                raise ValueError("材料層にはdepth_mmとyoungが必要です")
            young[depth<=scalar(layer["depth_mm"],0,500,"depth_mm")] = scalar(layer["young"],1,1e10,"young")
        material["young"] = young
    tissue = None
    if "tissue" in cfg:
        from .tissue import Tissue,segments
        if layers or "young" in material:
            raise ValueError("tissueの弾性は組織ごとに指定してください")
        tissue = Tissue(x,t,skin,segments(stage),cfg["tissue"],plan.F,material)
    s = tissue.solid if tissue is not None else Solid(x,t,**material)
    tether = s.mass*(2*np.pi*hz)**2
    opts = dict(damping=cfg.get("damping",24.),iterations=cfg.get("iterations",100),
                tolerance=cfg.get("tolerance",.0001),tether=tether,reuse=True)
    # 衣装転写は近接部のみ。厚い層を無理に引かない。
    follow,links = [],[]
    if "contact" in cfg:
        from .tissue import Interface
        if not clothes:
            raise ValueError("接触対象の衣装を選んでください")
        links = [Interface(skin,c,transfer,stage.scale,cfg["contact"]) for c in clothes]
        opts["interfaces"] = links
    elif clothes:
        for cloth in clothes:
            weight = field(skin.rest,cloth.rest)
            if not weight.nnz or weight.max()<=0:
                raise ValueError("衣装に追従点がありません "+cloth.name)
            follow.append((cloth,weight,edges(cloth.faces)))
    if plan.F*sum(len(surface.groups) for surface in [skin,*clothes])>36_000_000:
        raise ValueError("全身FEMの保存対象が多すぎます。短いカットに分けてください")
    data,stats,pull = [],[],{}
    peak = 0.
    if tissue is not None:
        opts["fixed"] = tissue.fixed
    contact = {link.cloth.name:[] for link in links}
    for start,count in fs.shots:
        if count<3:
            raise ValueError("全身FEMにはカットごとに3コマ以上必要です")
        y,v = x,np.zeros_like(x)
        prev = velocity = None
        for f in range(start,start+count):
            pose = fs.pose(f,video=False)
            p,basis = place(pose)
            for link in links:
                link.prepare(pose,f==start)
            accel = np.zeros_like(x)
            if prev is not None:
                speed = (p-prev)*plan.fps
                if velocity is not None:
                    accel = (speed-velocity)*plan.fps
                velocity = speed
            prev = p
            force = -gain*s.mass[:,None]*np.einsum("nji,nj->ni",basis,accel)
            if tissue is not None:
                opts["activation"] = tissue.active(f)
            if predict is not None:
                y = x+predict(tissue,transfer,links,force,f,f==start)
                A = (s.G@y).reshape(-1,3,3)
                J = np.einsum("ij,ij->i",A[:,0],np.cross(A[:,1],A[:,2]))
                if not np.isfinite(y).all() or not np.isfinite(J).all() or J.min()<=.05:
                    raise ValueError("予測結果が不正または過圧縮です")
                stats.append(dict(min_J=float(J.min()),max_J=float(J.max()),
                                  volume_ratio=float(s.volume@J/s.volume.sum())))
            elif f>start or links or tissue is not None:
                for _ in range(sub):
                    y,v,row = s.step(y,v,dt,force=force,**opts)
                    stats.append(row)
            delta = (transfer@(y-x))*shown
            peak = max(peak,float(np.max(np.linalg.norm(delta,axis=1))))
            def key(mesh,move):
                ids = np.flatnonzero((np.linalg.norm(move,axis=1)>1e-9)[mesh.groups])
                return ids,world_to_skel(move[mesh.groups[ids]],stage.scale).astype(np.float32)
            changes = {skin.name:key(skin,delta)}
            for cloth,weight,pairs in follow:
                move = weight@delta
                changes[cloth.name] = key(cloth,move)
                pull[cloth.name] = max(pull.get(cloth.name,1.),stretch(cloth.rest,pairs,move))
            for link in links:
                name = link.cloth.name
                changes[name],info = link.finish(y-x)
                contact[name].append(info)
            if capture is not None:
                capture(tissue,transfer,links,force,y-x,f,f==start)
            data.append(changes)
    report = dict(enabled=True,points=len(x),tets=len(t),skin_points=len(skin.rest),pitch_mm=pitch*1000,
                  peak_mm=peak*1000,clothing=names)
    if predict is None:
        report.update(physics_hz=1/dt,**summary(stats))
    else:
        report.update(prediction="MeshGraphNet",min_J=min(r["min_J"] for r in stats),
                      max_J=max(r["max_J"] for r in stats),
                      max_volume_change=max(abs(r["volume_ratio"]-1) for r in stats))
    if tissue is not None:
        report["tissue"] = tissue.report()
    if links:
        report["contact"] = {name:{k:max(item[k] for item in rows) for k in rows[0]} for name,rows in contact.items()}
    if pull:
        report["cloth_stretch"] = pull
    with install(stage,plan,data) as preview:
        yield preview,report
