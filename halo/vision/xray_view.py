# Copyright (c) 2026 Lida
"""XR01〜03。固定カメラで両面を測る。奥行きは視軸方向のm。"""
import numpy as np
from scipy.ndimage import binary_erosion
from PIL import Image, ImageDraw
from ..core.coords import m_to_mm


def camera(spec, size):
    from ..core.render import orbit, perspective, ortho
    w, h = size
    if "view" in spec or "proj" in spec:
        if set(spec)!={"view","proj"}:
            raise ValueError("行列指定はviewとprojの組だけです")
        v, p = (np.asarray(spec[k], float) for k in ("view", "proj"))
    else:
        if set(spec)-{"target","yaw","pitch","dist","roll","fov","height"} or spec.get("dist",2)<=0:
            raise ValueError("カメラの指定項目と距離を確認してください")
        if np.shape(spec.get("target",[0,0,0]))!=(3,):
            raise ValueError("注視点は3座標です")
        _, v = orbit(spec.get("target", [0,0,0]), spec["yaw"], spec.get("pitch", 0),
                     spec.get("dist", 2), spec.get("roll", 0))
        if "fov" in spec:
            if not 0 < spec["fov"] < 179 or "height" in spec:
                raise ValueError("縦画角か正投影の高さを指定")
            p = perspective(spec["fov"], w/h)
        else:
            if spec["height"] <= 0:
                raise ValueError("高さは正のm")
            p = ortho(spec["height"], w/h)
    if any(a.shape != (4,4) or not np.isfinite(a).all() or np.linalg.matrix_rank(a)<4 for a in (v,p)):
        raise ValueError("カメラ行列が不正")
    if not (np.allclose(v[:3,:3] @ v[:3,:3].T, np.eye(3), atol=1e-6)
            and np.allclose(v[3],[0,0,0,1]) and np.allclose(p[3,:2],0)
            and np.allclose(p[2,:2],0) and np.linalg.det(v[:3,:3])>0
            and (np.allclose(p[3],[0,0,-1,0]) or np.allclose(p[3],[0,0,0,1]))
            and p[0,0]>0 and p[1,1]>0 and np.allclose([p[0,1],p[1,0]],0)):
        raise ValueError("正規直交のカメラと標準の投影行列が必要")
    return v, p, w, h


def project(points, cam):
    v,p,w,h = cam
    xyz = points @ v[:3,:3].T + v[:3,3]
    clip = xyz @ p[:3,:3].T + p[:3,3]
    scale = xyz @ p[3,:3] + p[3,3]
    ndc = clip / np.where(scale[:,None]>0, scale[:,None], 1)
    return (ndc[:,:2]*[.5,-.5]+.5)*[w,h], -xyz[:,2], scale, ndc[:,2]


def cloud(z, mask, cam):
    """画素中心と軸方向深度から世界点へ戻す。"""
    v,p,w,h = cam
    y,x = np.where(mask)
    a = z[mask]
    ndc = np.stack([(x+.5)*2/w-1, 1-(y+.5)*2/h],1)
    xy = ndc * (p[3,3]-p[3,2]*a[:,None]) + a[:,None]*p[:2,2] - p[:2,3]
    xyz = np.c_[xy @ np.linalg.inv(p[:2,:2]).T, -a]
    return (xyz-v[:3,3]) @ v[:3,:3]


def raster(scene, names, cam):
    """三角形の囲み内を一括評価。深度が同じなら名前順、次に面番号順。"""
    _,_,w,h = cam
    z = np.full(w*h, np.inf)
    ids = np.full(w*h,-1,np.int32)
    face = ids.copy()
    light = np.zeros(w*h)
    for k,name in enumerate(names):
        if name not in scene:
            continue
        vertices,t = scene[name]
        uv,d,s,clip = project(vertices,cam)
        if np.any(s<=0):
            raise ValueError("透視カメラの背後に頂点があります。対象を絞るか視点を離してください")
        q = uv[t]
        lo = np.ceil(np.clip(q.min(1)-.500000001,0,[w,h])).astype(int)
        hi = np.floor(np.clip(q.max(1)-.499999999,-1,[w-1,h-1])).astype(int)
        span = np.maximum(0,hi-lo+1)
        area = span[:,0]*span[:,1]
        area[(clip[t].min(1)>1)|(clip[t].max(1)<0)] = 0
        end = area.cumsum()
        # メモリ量を出力解像度と三角形の重なりから切り離す。
        for start in range(0,int(end[-1]),150000):
            r = np.arange(start,min(start+150000,end[-1]))
            i = np.searchsorted(end,r,side="right")
            off = r-end[i]+area[i]
            x,y = lo[i,0]+off%span[i,0],lo[i,1]+off//span[i,0]
            a,b,c = q[i].transpose(1,2,0)
            u,v = b-a
            j,l = c-a
            ax,ay = x+.5-a[0],y+.5-a[1]
            det = u*l-v*j
            den = np.where(abs(det)>1e-12,det,1)
            beta,gamma = (ax*l-ay*j)/den,(ay*u-ax*v)/den
            weights = np.stack([1-beta-gamma,beta,gamma],1)
            ok = (abs(det)>1e-12)&(weights.min(1)>=-1e-10)
            if not ok.any():
                continue
            i,pix,weights = i[ok],(y*w+x)[ok],weights[ok]
            tri = t[i]
            depth = (weights*clip[tri]).sum(1)
            weights /= s[tri]
            value = (weights*d[tri]).sum(1)/weights.sum(1)
            take = (depth>=0)&(depth<=1)&(value<z[pix])
            pix,i,value = pix[take],i[take],value[take]
            if not len(i):
                continue
            order = np.lexsort((i,value,pix))
            win = order[np.r_[True,np.diff(pix[order])!=0]]
            pix,i = pix[win],i[win]
            ids[pix],face[pix],z[pix] = k,i,value[win]
            a,b,c = vertices[t[i]].transpose(1,0,2)
            n = np.cross(b-a,c-a) @ cam[0][:3,:3].T
            n /= np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-18)
            light[pix] = np.clip((n @ [-.4,.55,.73])*np.sign(n[:,2]),0,1)
    return tuple(a.reshape(h,w) for a in (ids,face,z,light))


def inside(part):
    return binary_erosion(part,np.ones((3,3),bool))


def address(a,b,names,y,x):
    def point(data):
        k = data[0][y,x]
        if k>=0:
            return dict(part=names[k],face=int(data[1][y,x]),z_m=float(data[2][y,x]))
    return dict(xy=[int(x),int(y)],before=point(a),after=point(b))


def difference(a,b,names):
    old,new = a[0],b[0]
    swap = (old!=new)&(old>=0)&(new>=0)
    rows,valid = {},np.zeros_like(swap)
    for k,name in enumerate(names):
        u,v = old==k,new==k
        common = inside(u)&inside(v)
        valid |= common
        row = rows[name] = dict(valid_px=int(common.sum()),outline_px=int((u^v).sum()),
            appeared_px=int((v&(old<0)).sum()),lost_px=int((u&(new<0)).sum()),
            swapped_px=int((swap&(u|v)).sum()),checked=bool(common.any()))
        if common.any():
            mm = m_to_mm(a[2][common]-b[2][common])
            i = np.argmax(abs(mm))
            y,x = np.array(np.where(common))[:,i]
            row.update(median_mm=float(np.median(mm)),p95_mm=float(np.percentile(abs(mm),95)),
                       max_mm=float(abs(mm[i])),worst=address(a,b,names,y,x))
        else:
            row["hold"] = "no_common_interior"
        if (u^v).any():
            y,x = np.unravel_index(np.argmax(u^v),u.shape)
            row["edge"] = address(a,b,names,y,x)
    transitions = []
    if swap.any():
        pairs,n = np.unique(np.c_[old[swap],new[swap]],axis=0,return_counts=True)
        for (i,j),count in zip(pairs,n):
            y,x = np.unravel_index(np.argmax((old==i)&(new==j)),old.shape)
            transitions.append(dict(px=int(count),**address(a,b,names,y,x)))
    return dict(parts=rows,swaps=transitions,background_px=int(((old<0)&(new<0)).sum()),
                boundary_px=int(((old==new)&(old>=0)&~valid).sum())),valid


def panel(a,b,valid,scale,title,marks=()):
    h,w = valid.shape
    y,x = np.indices(valid.shape)
    def shade(data,clay=False):
        ids,_,_,light = data
        base = np.array([[112,182,201],[245,158,97],[164,175,236],[165,209,176],[226,151,185]])
        color = np.array([231,228,218]) if clay else base[ids%len(base)]
        return np.where((ids>=0)[...,None],color*(.46+.54*light[...,None]),[24,33,48]).astype('uint8')
    left,right = shade(a),shade(b)
    heat = shade(b,True).astype(float)*.7
    mm = m_to_mm(a[2][valid]-b[2][valid])
    alpha = np.clip(abs(mm)/scale,0,1)[:,None]
    heat[valid] = heat[valid]*(1-alpha)+np.where(mm[:,None]>0,[249,64,52],[45,144,255])*alpha
    for data,color,dash in [(a,[255]*3,False),(b,[5]*3,True)]:
        for k in np.unique(data[0]):
            if k<0:
                continue
            m = data[0]==k
            edge = m&~inside(m)
            heat[edge&(((x+y)%8<4) if dash else True)] = color
    change = (a[0]!=b[0])&(a[0]>=0)&(b[0]>=0)
    heat[change&((x-y)%6<3)] = [255,205,24]
    for px,py in marks:
        heat[(abs(x-px)<=1)&(abs(y-py)<=1)] = [47,255,175]
    img = Image.fromarray(np.hstack([left,right,heat.astype('uint8'),shade(b,True)]))
    wide = max(w,158)
    img = img.resize((wide*4,round(h*wide/w)),Image.Resampling.NEAREST)
    sheet = Image.new("RGB",(img.width,img.height+58),"#101725")
    sheet.paste(img,(0,33))
    draw = ImageDraw.Draw(sheet)
    for i,name in enumerate(["REFERENCE","CANDIDATE","DEPTH  /  mm","CLAY"]):
        draw.text((wide*i+9,11),name,fill="#bbe3ec")
    draw.text((9,img.height+39),f"{title}   +{scale:g} near / red   -{scale:g} far / blue    yellow: swap   mint: crossing",fill="white")
    return sheet
