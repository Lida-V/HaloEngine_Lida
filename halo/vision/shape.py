# Copyright (c) 2026 Lida
"""平行投影のシルエットの共通領域と、色分けした部品の輪郭。"""
import cv2
import numpy as np
from PIL import Image
from .common import sheet, number, color_mask, save
from ..core.coords import R_SKEL_GLB
from ..core.glb import Writer


def glb(path, v, t, uv=None, texture=None, *, groups=None, smooth_normals=None):
    """部品ごとに独立したノード。UVを分けた点にも元の法線を渡せる。"""
    writer = Writer()
    pbr = dict(metallicFactor=0.,roughnessFactor=.85)
    if uv is not None:
        writer.j["images"] = [dict(bufferView=writer.blob(texture.read_bytes()),mimeType="image/png")]
        writer.j["textures"] = [dict(source=0)]
        pbr["baseColorTexture"] = dict(index=0)
    writer.j["materials"].append(dict(pbrMetallicRoughness=pbr))
    for j,(name,faces) in enumerate(groups or [("Hull",slice(None))]):
        if groups:
            vertices,indices = np.unique(t[faces],return_inverse=True)
        else:
            vertices,indices = slice(None),t
        pos = (v[vertices]@R_SKEL_GLB.T).astype("float32")
        attrs = dict(POSITION=writer.acc(pos,"VEC3",34962,mm=True))
        if uv is not None:
            attrs["TEXCOORD_0"] = writer.acc(uv[vertices].astype("float32"),"VEC2",34962)
        if smooth_normals is not None:
            normals = (smooth_normals[vertices]@R_SKEL_GLB.T).astype("float32")
            attrs["NORMAL"] = writer.acc(normals,"VEC3",34962)
        index = writer.acc(indices.astype("uint32").ravel(),"SCALAR",34963)
        writer.j["meshes"].append(dict(name=name,primitives=[dict(attributes=attrs,indices=index,material=0)]))
        writer.j["nodes"].append(dict(mesh=j,name=name))
        writer.j["scenes"][0]["nodes"].append(j)
    writer.save(path)


def cameras(meta,tiles):
    for i,tile in tiles.items():
        c = meta["cams"][i]
        if not all(k in c for k in ("o","n","r","u","h")):
            raise ValueError(f"コマ{i}は固定の平行投影カメラが必要です")
        axes = np.asarray([c[k] for k in ("r","u","n")],float)
        origin = np.asarray(c["o"],float)
        if (axes.shape!=(3,3) or origin.shape!=(3,) or not np.isfinite(origin).all() or
            not np.allclose(axes@axes.T,np.eye(3),atol=1e-4) or np.linalg.det(axes)<0 or
            not np.isfinite(c["h"]) or c["h"]<=0):
            raise ValueError("カメラの座標・倍率・向きが不正です")
        h,w = tile[None].shape[:2]
        yield i,axes,origin,h/c["h"],np.array([w,h])


def pixels(p,cam):
    i,axes,origin,scale,size = cam
    return ((p-origin)@axes[:2].T)*[scale,-scale]+size/2


def hull(q,root,out):
    from .reconstruct import build
    meta,tiles = sheet(q,root)
    return build(q,tiles,list(cameras(meta,tiles)),out)


def trace(q,root,out):
    from .. import poly
    from skimage.morphology import skeletonize
    meta,tiles = sheet(q,root)
    minimum = number(q,"min_area",32,1,10000000)
    eps = float(q.get("epsilon",1.5))
    depth = float(q.get("thickness",.005))
    if not 0<eps<=32 or not 0<depth<=10: raise ValueError("輪郭誤差と厚みを確認してください")
    results = []
    for i,tile in tiles.items():
        pic = tile["parts"]
        h,w = pic.shape[:2]
        scale = float(meta["cams"][i]["h"])/h
        if not np.isfinite(scale) or scale<=0: raise ValueError("カメラの高さが必要です")
        m = color_mask(pic,q["color"],q.get("tolerance",24))
        _,ids,boxes,centers = cv2.connectedComponentsWithStats(m.astype("uint8"))
        strokes = skeletonize(m)
        radius = cv2.distanceTransform(np.pad(m.astype("uint8"),1),cv2.DIST_L2,5)[1:-1,1:-1]
        vis = (pic*.45).astype("uint8")
        parts,shapes = [],[]
        for j in np.flatnonzero(boxes[1:,4]>=minimum)+1:
            piece = ids==j
            contours,tree = cv2.findContours(piece.astype("uint8"),cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
            k = max(range(len(contours)),key=lambda k:cv2.contourArea(contours[k]))
            pts = cv2.approxPolyDP(contours[k],eps,True)[:,0]
            cv2.polylines(vis,[pts],True,(255,216,17),1)
            line = strokes & piece
            vis[line] = (27,232,255)
            y,x = np.nonzero(line)
            info = dict(center=centers[j],xywh=boxes[j,:4],polygon=pts,
                        centerline_xy_width_m=np.column_stack((x,y,2*scale*radius[line])))
            shapes.append(info)
            if tree[0,k,2]>=0 or len(pts)<3:
                info["hold"] = "穴または細線。中心線と輪郭を使用"
                continue
            if cv2.contourArea(pts,oriented=True)>0: pts = pts[::-1]
            points = np.column_stack([np.zeros(len(pts)),pts[:,0]+.5-w/2,h/2-pts[:,1]-.5])*scale
            part = dict(name=f"Shape{j}",steps=[["outline",dict(points=points.tolist())],["solidify",dict(t=depth)]])
            try: poly.build(dict(parts=[part]))
            except (ValueError,RuntimeError,IndexError) as e:
                info["hold"] = str(e)
                continue
            parts.append(part)
        if not shapes: raise ValueError(f"コマ{i}に対象の部品がありません")
        if parts: save(out/f"model{i}.json",dict(parts=parts))
        Image.fromarray(np.concatenate([pic,vis],1)).save(out/f"{i}.png")
        centers = np.array([s["center"] for s in shapes])
        periods = {}
        for ax,key in enumerate(("x","y")):
            if len(shapes)<3: continue
            gaps = np.diff(np.sort(centers[:,ax]))
            if np.median(gaps)>3 and np.std(gaps)<.12*np.mean(gaps):
                periods[key] = float(np.median(gaps)*scale)
        results.append(dict(view=i,shapes=shapes,period_m=periods,parts=len(parts),m_per_px=scale))
    return dict(views=results,summary=dict(parts=sum(r["parts"] for r in results)))
