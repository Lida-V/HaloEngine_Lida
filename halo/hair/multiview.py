"""H01。絵の左右の縁を、共通の根元・折り返し・毛先に沿って立体へ戻す。"""
import numpy as np
from ..core.coords import m_to_mm


def edge(line, at, grid):
    xy = np.asarray(line, float)
    if xy.ndim != 2 or xy.shape[1] != 2 or len(xy)<2 or not np.isfinite(xy).all():
        raise ValueError("房の縁には2点以上の座標が必要です")
    if at is None:
        u = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
        if u[-1]<=0:
            raise ValueError("房の縁の長さがありません")
        u /= u[-1]
    else:
        u = np.asarray(at,float)
    if (u.shape!=(len(xy),) or not np.isfinite(u).all() or u[0]<0 or u[-1]>1
            or np.any(np.diff(u)<=0)):
        raise ValueError("at は縁の各点に対応する0〜1の昇順の値です")
    return np.stack([np.interp(grid,u,v) for v in xy.T],1), (grid>=u[0]) & (grid<=u[-1])


def solve(art, views, count=40, limit_mm=12.):
    """各絵の L と R は同じ物理的な縁。反対側からは flip で交換する。"""
    if (not isinstance(views,list) or len(views)<2 or type(limit_mm) not in (int,float)
            or not 0<limit_mm<=50):
        raise ValueError("2視点以上の線と0〜50 mmの許容差が必要です")
    grid = np.linspace(0,1,count)
    cameras, lines, masks, names = [], [], [], []
    for v in views:
        if not isinstance(v,dict) or not all(k in v for k in ("view","L","R")):
            raise ValueError("各視点に view, L, R が必要です")
        if type(v.get("flip",False)) is not bool or not isinstance(v["view"],(list,tuple)) or len(v["view"])!=2:
            raise ValueError("view はシートとコマの組、flip は真偽値です")
        sh,i = v["view"]
        if sh not in art.marks or type(i) is not int or not 0<=i<len(art.cams(sh)):
            raise ValueError("設定画の視点がありません")
        c = art.cams(sh)[i]
        cameras.append(np.stack([c["r"],c["u"]]))
        data = [edge(v[k],v.get("at"),grid) for k in ("RL" if v.get("flip") else "LR")]
        lines.append(np.stack([art.plane(sh,i,xy) for xy,_ in data],-1))
        masks.append(data[0][1]&data[1][1])
        names.append([sh,i])
    A, B, visible = map(np.asarray,(cameras,lines,masks))
    xyz = np.empty((count,3,2))
    errors = [[] for _ in views]
    for j in range(count):
        ids = np.flatnonzero(visible[:,j])
        mat = A[ids].reshape(-1,3)
        if len(ids)<2 or np.linalg.cond(mat)>6:
            raise ValueError(f"房の {grid[j]:.0%} で奥行きを決められません。別角度を追加してください")
        obs = B[ids,j].reshape(-1,2)
        xyz[j] = np.linalg.lstsq(mat,obs,rcond=None)[0]
        err = m_to_mm(np.linalg.norm((mat@xyz[j]-obs).reshape(-1,2,2),axis=1))
        for i,e in zip(ids,err):
            errors[i].append((float(max(e)),j))
    if any(not e for e in errors):
        raise ValueError("縁の指定区間が短すぎます")
    stats = [dict(view=name,max_mm=round(max(e)[0],4),at=round(float(grid[max(e)[1]]),4),
                  samples=len(e)) for name,e in zip(names,errors)]
    if max(max(e)[0] for e in errors)>limit_mm:
        raise ValueError(f"縁の再投影誤差が許容値を超えました。左右と対応点を確認してください {stats}")
    if not np.isfinite(xyz).all() or np.any(np.linalg.norm(np.diff(xyz.mean(2),axis=0),axis=1)<1.e-8):
        raise ValueError("房の中心線に重複点または不正な値があります")
    return [xyz[:,:,0],xyz[:,:,1]], stats
