# Copyright (c) 2026 Lida
"""CV18 watch の保存カメラから、交線の露出と両側の元の面を確認する。"""
import numpy as np
import cv2
from PIL import Image
from .common import rgb,read,number,regions
from ..quality.cross import crossing
from ..core.coords import m_to_mm


def exposed(tree,points,view,proj,width,height):
    """交線の各標本へ近クリップ面から光線を通す。画面外と遮蔽を区別する。"""
    vp = np.asarray(proj)@np.asarray(view)
    if vp.shape!=(4,4) or not np.isfinite(vp).all() or np.linalg.matrix_rank(vp)<4:
        raise ValueError("カメラ行列を確認してください")
    h = np.c_[points,np.ones(len(points))]@vp.T
    xyz = h[:,:3]/np.where(h[:,3:] > 0,h[:,3:],1.)
    uv = (xyz[:,:2]*[.5,-.5]+.5)*[width,height]
    inside = (h[:,3]>0)&(xyz[:,2]>=0)&(xyz[:,2]<=1)&(uv>=0).all(1)&(uv<[width,height]).all(1)
    seen = np.zeros(len(points),bool)
    if np.any(inside):
        clip = np.c_[xyz[inside,:2],np.zeros(inside.sum()),np.ones(inside.sum())]@np.linalg.inv(vp).T
        eye = clip[:,:3]/clip[:,3:]
        d = points[inside]-eye
        dist = np.linalg.norm(d,axis=1)
        first,_ = tree.ray(eye,d/np.maximum(dist[:,None],1e-12))
        seen[inside] = (dist>0)&(first>=dist-1e-5)
    return uv,inside,seen


def intersections(pf,pair):
    if len(pair)!=2 or pair[0]==pair[1] or any(pf.part_names.count(k)!=1 for k in pair):
        raise ValueError(f"表示対象から異なる部品を2つ指定してください {pair}")
    a,b = [np.flatnonzero(pf.tri_part==pf.part_names.index(name)) for name in pair]
    hit = crossing(pf.world_V,pf.T[a],pf.world_V,pf.T[b])
    use = ~hit["flat"]
    hit["faces"] = np.column_stack([a[hit["i"]],b[hit["j"]]])[use]
    for key in ("p0","p1","length","depth"): hit[key] = hit[key][use]
    return hit


def panel_check(pf,hit,panel,image,limit):
    x,y,r,b = panel["rect"]
    w,h = r-x,b-y
    mask = np.zeros((h,w),np.uint8)
    t = np.array([.2,.5,.8])[None,:,None]
    samples = hit["p0"][:,None]*(1-t)+hit["p1"][:,None]*t
    uv,inside,seen = exposed(pf.tree,samples.reshape(-1,3),panel["view"],panel["proj"],w,h)
    ix = np.flatnonzero(seen)
    xy = uv[ix].astype(int)
    mask[xy[:,1],xy[:,0]] = 1
    visible = seen.reshape(-1,3).any(1)
    on = inside.reshape(-1,3).any(1)
    points = []
    for k in np.argsort(-hit["length"]*visible)[:limit]:
        if not visible[k]: break
        j = 3*k+np.flatnonzero(seen[3*k:3*k+3])[0]
        sides = []
        for f in hit["faces"][k]:
            p = pf.tri_part[f]
            local = pf.tri_local[f]
            part = pf.parts[p]
            bones = sorted(((float(np.mean(weight[part.T[local]])),name)
                           for name,weight in (part.W or {}).items()),reverse=True)
            sides.append(dict(part=part.name,face=int(local),bones=[n for val,n in bones[:3] if val>.001]))
        points.append(dict(pixel=(uv[j].astype(int)+[x,y]).tolist(),world=samples[k,j%3],
                           sides=sides,line_mm=m_to_mm(hit["length"][k]),depth_mm=m_to_mm(hit["depth"][k])))
    strong = cv2.dilate(mask,np.ones((5,5),np.uint8))>0
    image[y:b,x:r][strong] = [255,45,35]
    return dict(frame=panel["frame"],rect=panel["rect"],yaw=panel.get("yaw"),
                intersections=len(visible),flat=int(hit["flat"].sum()),outside=int((~on).sum()),
                hidden=int((on&~visible).sum()),visible=int(visible.sum()),pixels=int(mask.sum()),
                regions=list(regions(strong,1,limit)),examples=points)


def clay_panel(tree,panel,image):
    """表示部品を限定したwatchのカメラを使い、全身の遮蔽を調べるため無地で描き直す。"""
    x,y,r,b = panel["rect"]
    target = image[y:b,x:r]
    h,w = target.shape[:2]
    j,i = np.indices((h,w))
    inv = np.linalg.inv(np.asarray(panel["proj"])@np.asarray(panel["view"]))
    def plane(z):
        pos = np.stack([(i+.5)/w*2-1,1-(j+.5)/h*2,np.full_like(i,z),np.ones_like(i)],2)@inv.T
        return pos[:,:,:3]/pos[:,:,3:]
    eye = plane(0)
    ray = plane(1)-eye
    far = np.linalg.norm(ray,axis=2)
    d = ray/far[:,:,None]
    depth,face = tree.ray(eye,d)
    hit = (face>=0)&(depth<far)
    target[:] = 240
    shade = np.abs((tree.normal(face[hit])*d[hit]).sum(1))
    target[hit] = (70+140*shade[:,None]).astype("uint8")


def collisions(q,root,out):
    from .. import pick
    path = (root/q["watch"]).resolve()
    data = read(path)
    pic = path.parent/data["image"]
    image = rgb(pic if pic.is_file() else path.with_suffix(".png"))
    if list(image.shape[1::-1])!=data["size"]: raise ValueError("watchの寸法が異なります")
    project = pick._resolve_project_path(data["project"],path.parent)
    st,folder,spec = pick._load_stage(project,world=bool(data.get("world",False)))
    limit = number(q,"limit",6,1,64)
    fps = number(data,"fps",24,1,1000)
    rows = []
    full = q.get("full_model",False)
    if not isinstance(full,bool): raise ValueError("full_model は真偽値です")
    # 同じ姿勢は別方向でも交線が共通。全コマ分の頂点は保持しない。
    panels = [p for p in data["panels"] if p.get("kind","model")=="model"]
    if not panels: raise ValueError("watchにモデルのコマがありません")
    last = None
    for panel in sorted(panels,key=lambda p:p["frame"]):
        f = panel["frame"]
        x,y,r,b = panel["rect"]
        if not (0<=x<r<=image.shape[1] and 0<=y<b<=image.shape[0]): raise ValueError("枠が画像外です")
        shot = pick._find_shot_spec(spec,panel.get("shot",data.get("shot")))
        only = None if full else panel.get("only")
        key = (f,r-x,b-y,shot,only)
        if key!=last:
            plan = pick._get_plan(st,str(folder),shot,fps,(r-x,b-y))
            if not 0<=f<plan.F: raise ValueError("watchのコマが動きの範囲外です")
            pf = pick.build_frame_from_stage(st,plan,f,only=only,shot_spec=shot,cache_tag=str(folder))
            hit = intersections(pf,q["pair"])
            last = key
        if full: clay_panel(pf.tree,panel,image)
        rows.append(panel_check(pf,hit,panel,image,limit))
    Image.fromarray(image).save(out/"visible.png")
    return dict(panels=rows,summary=dict(panels=len(rows),frames=len({r["frame"] for r in rows}),
                exposed_panels=sum(r["visible"]>0 for r in rows),peak=max(r["visible"] for r in rows)))
