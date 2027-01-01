"""AP08。再生成した髪・上衣に古い面番号を当てず、各版を自身の設計に照合する。"""
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ..core.replay import Replay


def topology(points,triangles):
    v,t = points,triangles
    if (len(t)==0 or t.min()<0 or t.max()>=len(v) or not np.isfinite(v).all()
            or len(np.unique(t))!=len(v) or len(np.unique(np.sort(t,axis=1),axis=0))!=len(t)):
        raise ValueError("面・頂点が不正、未使用、または重複")
    a,b,c = v[t].transpose(1,0,2)
    areas = np.linalg.norm(np.cross(b-a,c-a),axis=1)/2
    if areas.min()<1e-12:
        raise ValueError("面積を持たない三角形")
    edges = t[:,[[0,1],[1,2],[2,0]]].reshape(-1,2)
    unique,inverse,counts = np.unique(np.sort(edges,axis=1),axis=0,return_inverse=True,return_counts=True)
    winding = np.bincount(inverse.ravel(),weights=np.sign(edges[:,1]-edges[:,0]))
    if counts.max()>2 or (winding[counts==2]!=0).any():
        raise ValueError("辺を共有する面の数か表裏が不正")
    def groups(e):
        i,j = e.T
        mat = coo_matrix((np.ones(len(e)),(i,j)),shape=(len(v),len(v)))
        return int(connected_components(mat,directed=False,return_labels=False)-(len(v)-len(np.unique(e))))
    boundary = unique[counts==1]
    return dict(vertices=len(v),faces=len(t),area_m2=float(areas.sum()),components=groups(unique),
                boundaries=groups(boundary),euler=len(v)-len(unique)+len(t))


def compare(old,new):
    for key in ("components","boundaries","euler"):
        if old[key]!=new[key]:
            raise ValueError("連結成分・開口・穴の構成が変化")
    if not .8<=new["area_m2"]/old["area_m2"]<=1.2:
        raise ValueError("表面積が20%を超えて変化")


def verify(old,new,stage,scale,keys):
    proof = {}
    for k in keys:
        if k not in ("Halo_Hair","Halo_Blouse") or k not in old.parts or k not in new.parts:
            raise ValueError("自動再照合の対象外 "+k)
        a,b = old.parts[k],new.parts[k]
        part = stage[k]
        if (any(not key.startswith("Pose.wear_up.") for key in set(a.keys)|set(b.keys))
                or set(part.keys)!=set(b.keys) or not np.array_equal(part.T,b.T)
                or b.V.shape!=part.V.shape or len(a.mats)!=1 or len(b.mats)!=1):
            raise ValueError("補正キー、複数材質または設計と異なる面構成 "+k)
        # 制作座標の XYZ をGLB休止形の YZX へ。面の順序も再組立結果と一致させる。
        error = float(np.linalg.norm(part.V[:,[1,2,0]]*scale-b.V,axis=1).max()*1000)
        if not np.isfinite(error) or error>.001:
            raise ValueError("再生成した部品の座標が設計と不一致 "+k)
        for name,delta in b.keys.items():
            expected = part.keys[name][:,[1,2,0]]*scale
            if not np.allclose(expected,delta,atol=1e-6,rtol=0):
                raise ValueError("再生成した補正キーの座標が不一致 "+name)
        joints,weight = new.skin[k]
        if (joints.max()>=len(new.bones) or joints.min()<0 or np.any(weight<0)
                or not np.allclose(weight.sum(1),1,atol=1e-5)):
            raise ValueError("骨の重みが不正 "+k)
        before,after = topology(a.V,a.T),topology(b.V,b.T)
        compare(before,after)
        proof[k] = dict(before=before,after=after,rest_mm=error,frames=new.frames,pose_keys=sorted(b.keys),
                        correspondence="再組立した設計と出力を照合。旧版の面番号は引き継がない")
    return proof


def check(prior,candidate):
    from . import actor
    from ..motion_studio import design
    shape = candidate.get("shape",{})
    keys = shape.get("unmatched",[])
    if not keys or shape["added"] or shape["removed"] or set(keys)-{"Halo_Hair","Halo_Blouse"}:
        return {}
    if any(r["glb"]["result"]!="合格" or r["glb"]["frames"]!=r["frames"] for r in (prior,candidate)):
        raise ValueError("全コマのGLB照合に失敗")
    source = Path(candidate["model"])
    _,parts,scale = actor.measure(source.parent,design.read(source))
    old,new = [Replay(Path(r["glb_file"])) for r in (prior,candidate)]
    return verify(old,new,parts,scale,keys)
