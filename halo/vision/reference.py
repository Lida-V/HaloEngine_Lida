# Copyright (c) 2026 Lida
"""CV03 五種の整合性、CV04 既知の立体目印からのカメラ推定。"""
import cv2
import numpy as np
from PIL import Image
from scipy.optimize import least_squares
from .. import maps
from .common import sheet, array, rgb, regions, mark, color_mask


def content(tile):
    valid = maps.solid(tile["parts"],"parts")
    valid = cv2.erode(valid.astype("uint8"), np.ones((7,7),np.uint8)) > 0
    def edge(a):
        return cv2.Canny(cv2.GaussianBlur(a,(3,3),0),45,100) > 0
    def far(a,b):
        return valid & a & (cv2.dilate(b.astype("uint8"), np.ones((7,7),np.uint8)) == 0)
    color, gray, parts = [edge(tile[k]) for k in (None,"gray","parts")]
    z = cv2.GaussianBlur(tile["depth"][:,:,0].astype("float32"),(5,5),1)
    dx,dy = [cv2.Sobel(z,-1,1-i,i,scale=.125) for i in range(2)]
    # 深度は手前ほど明るく、画面の下は法線の -Y。
    nx,ny,nz = (tile["normal"].astype(float)/127.5-1).transpose(2,0,1)
    strength = np.hypot(dx,dy)*np.hypot(nx,ny)
    usable = valid & (nz>.1) & (strength>.2) & (np.hypot(dx,dy)<14)
    reverse = usable & ((-nx*dx+ny*dy) < -.5*strength)
    masks = {"gray_without_color":far(gray,color), "color_without_gray":far(color,gray),
             "parts_without_color":far(parts,color), "depth_without_parts":far(edge(tile["depth"]),parts),
             "normal_depth_opposed":reverse}
    rows = {key:dict(pixels=int(m.sum()), regions=list(regions(m,5,8))) for key,m in masks.items()}
    rows["normal_samples"] = int(usable.sum())
    return rows, np.logical_or.reduce(list(masks.values()))


def audit(q, root, out):
    meta, tiles = sheet(dict(q,height=512), root)
    results = []
    for i,t in tiles.items():
        missing = sorted(set(maps.KINDS)-t.keys())
        aligned = maps.alignment(t)
        row = dict(view=i, yaw=meta["cams"][i]["yaw"], missing=missing, alignment=aligned,
                   hold=missing+[k for k,r in aligned.items() if not r["aligned"]])
        results.append(row)
        if missing:
            continue
        row["content"], mask = content(t)
        if row["content"]["normal_samples"] < 32:
            row["hold"].append("法線と深度の有効点不足")
        row["legend"] = {}
        for label,entry in q.get("legend",{}).items():
            if i not in entry.get("views",tiles):
                continue
            m = color_mask(t["parts"],entry["color"])
            y,x = np.nonzero(m)
            center = float((x.mean()+.5)/m.shape[1]) if len(x) else None
            side = entry.get("side",{}).get(str(i))
            issue = "欠落" if not len(x) else "左右要確認" if (
                side=="left" and center>.5 or side=="right" and center<.5) else None
            row["legend"][label] = dict(px=len(x), center=center, issue=issue)
            if issue:
                row["hold"].append(label+issue)
                mask |= m
        Image.fromarray(np.concatenate([t[None],t["parts"],mark(t["gray"],mask)],1)).save(out/f"{i}.png")
    return dict(views=results, summary=dict(views=len(results), held=sum(bool(r["hold"]) for r in results)))


def fit(x,y,w,h,kind,known=None):
    """ソフトな外れ値抑制。レンズ歪みなし、主点は中央。"""
    if np.linalg.matrix_rank(x-x.mean(0)) < 3 or np.linalg.matrix_rank(y-y.mean(0)) < 2:
        raise ValueError("同一平面にない立体目印と画像上の対応点が必要です")
    center = np.array([w,h])/2
    if kind=="ortho":
        a = np.linalg.lstsq(x-x.mean(0),y-y.mean(0),rcond=None)[0].T
        u,s,v = np.linalg.svd(a,full_matrices=False)
        r,d = u@v
        R = np.array([r,d,np.cross(r,d)])
        init = np.r_[cv2.Rodrigues(R)[0].ravel(),np.log(s.mean()), y.mean(0)-s.mean()*R[:2]@x.mean(0)]
        def project(p):
            return (x@cv2.Rodrigues(p[:3])[0][:2].T)*np.exp(p[3])+p[4:]
        param = least_squares(lambda p:(project(p)-y).ravel(),init,loss="soft_l1").x
        R = cv2.Rodrigues(param[:3])[0]
        scale = np.exp(param[3])
        o = R[:2].T@((center-param[4:])/scale)+R[2]*(R[2]@x.mean(0))
        extra = dict(o=o,h=h/scale,px_per_m=scale)
        predicted = project(param)
    elif kind=="perspective":
        if known is not None and (not np.isfinite(known) or known<=0):
            raise ValueError("focal_px は正の数です")
        def project(p):
            pts = x@cv2.Rodrigues(p[:3])[0].T + p[3:6]
            f = known if known else np.exp(p[6])
            return center + f * pts[:,:2] / np.maximum(pts[:,2:],1e-8)
        best = None
        size = max(w,h)
        for f in ([known] if known else [size*.6,size*1.5,size*4]):
            K = np.array([[f,0,w/2],[0,f,h/2],[0,0,1.]])
            ok,r,t = cv2.solvePnP(x,y,K,None,flags=cv2.SOLVEPNP_EPNP)
            if not ok: continue
            init = np.r_[r.ravel(),t.ravel()]
            bounds = (-np.inf,np.inf)
            if not known:
                init = np.r_[init,np.log(f)]
                bounds = (np.r_[np.full(6,-np.inf),np.log(.2*size)],np.r_[np.full(6,np.inf),np.log(12*size)])
            sol = least_squares(lambda p:(project(p)-y).ravel(),init,bounds=bounds,loss="soft_l1")
            if best is None or sol.cost < best.cost: best = sol
        if best is None: raise ValueError("遠近の推定に失敗しました")
        p = best.x
        R = cv2.Rodrigues(p[:3])[0]
        if np.min(x@R[2]+p[5])<=0: raise ValueError("カメラ後方に目印があります")
        f = known or np.exp(p[6])
        extra = dict(eye=-R.T@p[3:6],focal_px=f,fov_y=np.degrees(2*np.arctan(h/(2*f))))
        predicted = project(p)
    else: raise ValueError("kind は ortho または perspective です")
    n = -R[2]
    err = np.linalg.norm(predicted-y,axis=1)
    return dict(kind=kind,r=R[0],u=-R[1],n=n, yaw=np.degrees(np.arctan2(-n[1],n[0])),
                pitch=np.degrees(np.arcsin(np.clip(n[2],-1,1))), error_px=err,
                rms_px=np.sqrt(np.mean(err**2)), projected=predicted, **extra)


def camera(q,root,out):
    image = rgb(root/q["image"])
    h,w = image.shape[:2]
    x,y = array(q["xyz"],3,6),array(q["xy"],2,6)
    if len(x)!=len(y) or (y<0).any() or (y>=[w,h]).any():
        raise ValueError("目印の数と画像内の座標を確認してください")
    kind = q.get("kind","ortho")
    result = fit(x,y,w,h,kind,q.get("focal_px"))
    for a,b in zip(y,result["projected"]):
        a,b = tuple(np.rint(a).astype(int)),tuple(np.rint(b).astype(int))
        cv2.line(image,a,b,(255,180,0),2)
        cv2.circle(image,a,6,(235,46,45),2)
        cv2.circle(image,b,3,(27,145,255),-1)
    Image.fromarray(image).save(out/"fit.png")
    hold = []
    if result["rms_px"] > .01*h: hold.append("再投影誤差が高さの1%超")
    if np.linalg.cond(x-x.mean(0))>50: hold.append("奥行きの分布が不足")
    if kind=="perspective" and not q.get("focal_px") and not .21<result["focal_px"]/max(h,w)<11.9:
        hold.append("焦点距離が探索範囲の端")
    return dict(camera=result, hold=hold, summary={k:result[k] for k in ("yaw","pitch","rms_px")})
