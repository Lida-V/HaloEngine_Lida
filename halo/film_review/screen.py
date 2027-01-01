"""本番画角で異常面が占める面積を測る。輪郭線、半透明、影は別に確認する。"""
from collections import defaultdict
from pathlib import Path
import numpy as np
from ..core.geom import Tree, unit
from ..core.replay import Replay
from ..film.camera import project
from ..reconsider.history import plan, read
from ..production.execute import save


def cover(tree, face, view, fov, size, samples=4):
    w,h = size
    q = tree.V[tree.T[face]]
    depth = -(q@view[2,:3]+view[2,3])
    if depth.min()<=0:
        return dict(status="outside" if depth.max()<=0 else "unknown")
    t = np.tan(np.deg2rad(fov)/2)
    xy = project(view,13.5/t,w/h,q)*[w,h]
    center = xy.mean(0)
    a,b = np.maximum(0,np.floor(xy.min(0))).astype(int)
    c,d = np.minimum(size,np.ceil(xy.max(0))).astype(int)
    if a>=c or b>=d:
        return dict(status="outside")
    # 画素中心だけでは細長い面を見落とすため、4×4点と面の中心を調べる。
    step = max(1,int(np.ceil(np.sqrt((c-a)*(d-b)/4096))))
    rate = samples/step
    y,x = np.mgrid[0:int(np.ceil((d-b)*rate)),0:int(np.ceil((c-a)*rate))]
    uv = np.column_stack((a+(x.ravel()+.5)/rate,b+(y.ravel()+.5)/rate))
    uv = uv[(uv[:,0]<c)&(uv[:,1]<d)]
    origin = np.linalg.inv(view)[:3,3]
    pts = np.vstack([uv,center])
    rays = np.column_stack(((pts-[w/2,h/2])*[2*t/h,-2*t/h],-np.ones(len(pts))))@view[:3,:3]
    _,hits = tree.ray(origin,unit(rays))
    visible = hits[:-1]==face
    area = float(visible.sum()/rate**2)
    on = hits[-1]==face and bool(((center>=0)&(center<size)).all())
    status = "visible" if area>=1 else "small" if area or on else "unseen"
    point = uv[visible].mean(0) if visible.any() else center
    return dict(status=status,px=round(area,4),xy=point.round(2).tolist(),center_hit=bool(on))


def measure(folder, out):
    folder = Path(folder).resolve()
    job,studio,_ = plan(folder)
    mesh = Replay(Path(job["source"]))
    w,h = studio["camera"]["size"]
    size = [2*round(w*.75),2*round(h*.75)]
    frames = defaultdict(list)
    for item in read(folder/"verified.json"):
        for face in item["faces_after"]:
            frames[item["frame"]].append((item["part"],face))
    names = list(mesh.parts)
    vo = np.cumsum([0]+[len(p.V) for p in mesh.parts.values()])
    fo = np.cumsum([0]+[len(p.T) for p in mesh.parts.values()])
    tri = np.vstack([mesh.parts[k].T+vo[i] for i,k in enumerate(names)])
    solid = np.concatenate([np.array([m.visible and m.alpha>=.999 for m in p.mats])[p.mat]
                            for p in mesh.parts.values()])
    ids = np.cumsum(solid)-1
    tri = tri[solid]
    offsets = dict(zip(names,fo))
    rows = []
    for f,targets in sorted(frames.items()):
        view,fov = studio["camera"]["views"][f]
        vertices = mesh.vertices(f)
        tree = Tree(np.vstack([vertices[k] for k in names]),tri)
        for k,face in targets:
            i = offsets[k]+face
            data = cover(tree,ids[i],np.array(view),fov,size) if solid[i] else dict(status="unknown")
            if data["status"] in ("unseen","small","visible"):
                fine = cover(tree,ids[i],np.array(view),fov,size,samples=16)
                coarse = data
                data = dict(fine,initial=coarse["status"],initial_px=coarse["px"])
                if coarse["status"]!=fine["status"]:
                    data["status"] = "unstable"
            rows.append(dict(part=k,frame=f,face=face,**data))
        del tree
        print(f,len(rows),flush=True)
    if len(rows)!=read(folder/"result.json")["after"]:
        raise ValueError("異常面の件数が検査結果と一致しません")
    result = dict(input=job["input"],studio=job["studio"],size=size,frames=mesh.frames,
                  fps=studio["fps"],cuts=studio["cuts"],rows=rows)
    save(out/"screen.json",result)
    return result
