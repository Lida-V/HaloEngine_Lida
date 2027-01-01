"""MC23。線形CCDの候補辺だけを、親に対する回転を補間して再検査する。"""
import numpy as np
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation

from .core.coords import m_to_mm
from .geo.sweep import edge_contact
from .move.audit import local

STEPS = 64


def motion(rig, plan, f):
    """親に対する位置、初期回転、1コマ分の回転ベクトル。"""
    parent = np.asarray(rig.p)
    child = parent >= 0
    d = np.asarray(plan.D[:,f:f+2],float)
    x = np.array(plan.P[:,f:f+2],float,copy=True)
    x[child] = np.einsum("btji,btj->bti",d[parent[child]],x[child]-x[parent[child]])
    r = local(rig,d)
    delta = Rotation.from_matrix(r[:,0].transpose(0,2,1) @ r[:,1]).as_rotvec()
    # カット内で共通の世界変換は最後に適用する。
    root = plan.root[f]
    if not np.array_equal(root,plan.root[f+1]):
        raise ValueError("世界変換が変化する区間は未対応です")
    return x,r[:,0],delta


def bone_path(rig, plan, f, used=None):
    """同じカットの親に対する回転と位置から、指定時刻の骨格内の変換を返す。"""
    parent = np.asarray(rig.p)
    child = parent >= 0
    x,initial,delta = motion(rig,plan,f)
    if used is None:
        used = np.ones(len(parent),bool)
    else:
        used = used.copy()
        for i in np.flatnonzero(used):
            while parent[i]>=0:
                i = parent[i]
                used[i] = True
    order = np.flatnonzero(used & child)

    def evaluate(t):
        rot = initial @ Rotation.from_rotvec(t*delta).as_matrix()
        pos = x[:,0]*(1-t)+x[:,1]*t
        for i in order:
            p = parent[i]
            pos[i] = pos[p]+rot[p]@pos[i]
            rot[i] = rot[p]@rot[i]
        return rot,pos-np.einsum("bij,bj->bi",rot,rig.H)
    return evaluate


def shaped(part, keys, ids=slice(None)):
    """両端で実際に効いた形状差分だけを使う。"""
    points = np.repeat(part.V[ids][None],2,axis=0).astype(float)
    for k,w in enumerate(keys):
        for name,value in w.items():
            if name in part.keys and abs(value)>1.e-4:
                points[k] += part.keys[name][ids].astype(float)*value
    return points


def edge_path(rig, plan, f, surfaces, edges, keys):
    """2姿勢から4頂点の連続軌道を作る。相対位置と適用済みの形状差分は線形。"""
    root = plan.root[f]
    vertices = []
    weights = np.zeros((4,len(rig.p)))
    for side,(s,edge) in enumerate(zip(surfaces,edges,strict=True)):
        ids = np.asarray(edge)
        vertices.append(shaped(s.part,keys,ids))
        if s.weights is not None:
            weights[2*side:2*side+2] = s.weights[ids].toarray()
    rest = np.concatenate(vertices,axis=1)
    bound = weights.sum(1)>=.001
    # 使う骨とその祖先だけを、親から順にたどる。
    bones = bone_path(rig,plan,f,(weights!=0).any(0))

    def evaluate(t):
        rot,offset = bones(t)
        v = rest[0]*(1-t)+rest[1]*t
        transformed = np.einsum("vij,vj->vi",(weights@rot.reshape(len(rot),9)).reshape(4,3,3),v)
        v[bound] = (transformed+weights@offset)[bound]@root[:3,:3].T+root[:3,3]
        return v
    return evaluate


def contacts(path, steps=STEPS):
    """共面の符号が逆転する根を探す。接線、平行、端点、標本間の偶数回の通過は保証しない。"""
    def volume(t):
        a,b,c,d = path(t)
        return np.linalg.det([b-a,c-a,d-a])
    grid = np.linspace(0.,1.,steps+1)
    values = np.array([volume(t) for t in grid])
    if not np.isfinite(values).all():
        raise ValueError("辺の軌道に非有限値があります")
    # 標本ぴったりの交点は両隣を使う。共面のままの区間は確定しない。
    indices = np.flatnonzero(values)
    out = []
    for i,j in zip(indices,indices[1:]):
        if j-i>2 or np.signbit(values[i])==np.signbit(values[j]):
            continue
        t = brentq(volume,grid[i],grid[j],xtol=1.e-13)
        a,b,c,d = path(t)
        matrix = np.column_stack((b-a,c-d))
        if np.linalg.cond(matrix)>1.e6:
            continue
        uv = np.linalg.lstsq(matrix,c-a,rcond=None)[0]
        error = float(np.linalg.norm(matrix@uv-(c-a)))
        if error<=1.e-10 and np.all((uv>1.e-7)&(uv<1-1.e-7)):
            out.append(dict(time=t,fractions=uv.tolist(),residual_m=error,
                            point_m=(a+uv[0]*(b-a)).tolist()))
    return out


def recheck(stage,plan,shot,interval,surfaces,keys,points):
    """合否は変更しない。同じ辺が複数の保留範囲に現れたら元区間で1回だけ調べる。"""
    samples = interval.get("pairwise",{}).get("unresolved",[])
    candidates = {}
    for sample in samples:
        if "local" in sample:
            pair = tuple(tuple(e[1:]) for e in sample["local"])
            candidates.setdefault(pair,set()).update(c["time"] for c in sample["contacts"])
    if not candidates:
        return []
    f = interval["start"]
    result = []
    for edges,linear in candidates.items():
        row = dict(edges=edges,linear_times=sorted(linear),contacts=None,anchored_contacts=None,
                   chord_times=None)
        result.append(row)
        if shot.get("foreshorten") or not np.array_equal(plan.root[f],plan.root[f+1]):
            row["reason"] = "遠近の誇張または世界変換の変化"
            continue
        path = edge_path(stage.rig,plan,f,surfaces,edges,keys)
        reference = [np.vstack([part[list(edge)] for part,edge in zip(frame,edges)]) for frame in points]
        first,last = path(0.),path(1.)
        start,end = reference[0]-first,reference[1]-last
        err = np.linalg.norm([start,end],axis=2).max()
        row["endpoint_mm"] = float(m_to_mm(err))
        if not np.isfinite(err) or row["endpoint_mm"]>.001:
            row["reason"] = "元の両端の姿勢から0.001 mmを超えてずれた"
            continue
        row["contacts"] = contacts(path)
        # 倍精度の両端を直線で結び、精度差と軌道差を分けて比較する。
        row["chord_times"] = sorted(c["time"] for c in edge_contact(first,last,[[0,1],[2,3]],0.,1.))
        # 元の単精度の端点と、倍精度で再構成した端点との差だけを線形に戻す。
        row["anchored_contacts"] = contacts(lambda t:path(t)+(1-t)*start+t*end)
        row["endpoint_sensitive"] = len(row["contacts"])!=len(row["anchored_contacts"])
    return result
