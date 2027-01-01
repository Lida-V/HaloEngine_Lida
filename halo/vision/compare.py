# Copyright (c) 2026 Lida
"""CV17・21 部品の手前・奥と外形を分け、固定カメラで原画のずれを検査する。"""
import json
import cv2
import numpy as np
from PIL import Image

from .common import sheet,number,save,regions
from .shape import cameras
from .reconstruct import label_image
from ..core.geom import Tree


def mesh(path):
    with np.load(path,allow_pickle=False) as f:
        v,t = f["V"],f["T"]
        groups = json.loads(str(f["groups"])) if "groups" in f else []
        owner = f["owner"] if groups else np.zeros(len(t),int)
        tol = int(f["tolerance"]) if "tolerance" in f else 24
    if (v.ndim!=2 or v.shape[1]!=3 or not np.isfinite(v).all() or t.ndim!=2 or t.shape[1]!=3
        or not len(t) or t.dtype.kind not in "iu" or t.min()<0 or t.max()>=len(v)
        or owner.shape!=(len(t),) or owner.dtype.kind not in "iu"
        or set(np.unique(owner))!=set(range(len(groups) or 1))):
        raise ValueError("立体の頂点・面・部品番号が不正です")
    return v,t,owner,groups,tol


def rays(v,cam):
    _,axes,origin,scale,size = cam
    r,u,d = axes
    y,x = np.indices(size[::-1])
    eye = origin+(((v-origin)@d).max()+1)*d
    return eye+((x+.5-size[0]/2)[...,None]*r-(y+.5-size[1]/2)[...,None]*u)/scale,-d


def overlap(a,b):
    return float(np.count_nonzero(a&b)/max(1,np.count_nonzero(a|b)))


def visibility(q,root,out):
    meta,tiles = sheet(q,root)
    v,t,owner,groups,tol = mesh(root/q["model"])
    if not groups: raise ValueError("groups 付きの mesh.npz を指定してください")
    tree = Tree(v,t)
    targets = [Tree(v,t[owner==k]) for k in range(len(groups))]
    rows = []
    for cam in cameras(meta,tiles):
        i = cam[0]
        tile = tiles[i]
        ref = label_image(tile["parts"],groups,number(q,"tolerance",tol,0,127))
        o,d = rays(v,cam)
        _,face = tree.ray(o,d)
        front = np.where(face<0,-1,owner[face])
        bg = tile["parts"].max(2)<=18
        known = bg|(ref>=0)
        parts = []
        diff = tile[None].copy()
        for k,g in enumerate(groups):
            visible = front==k
            _,alone = targets[k].ray(o,d)
            hidden = (alone>=0)&~visible
            expected = ref==k
            order = hidden&expected
            missing = expected&(alone<0)
            extra = visible&bg
            diff[missing] = [40,135,255]
            diff[extra] = [239,56,38]
            diff[order] = [255,168,0]
            n = int(expected.sum())
            parts.append(dict(name=g["name"],reference=n,visible=int(visible.sum()),
                         occluded=int(hidden.sum()),order_px=int(order.sum()),missing_px=int(missing.sum()),
                         excess_px=int(extra.sum()),visible_iou=overlap(visible&known,expected) if n else None,
                         hold=not n,occluders={h["name"]:int((order&(front==l)).sum())
                               for l,h in enumerate(groups) if np.any(order&(front==l))},
                         attention=list(regions(order|missing,1,4))))
        diff[~known] = [150,150,150]
        model = np.zeros_like(diff)
        for k,g in enumerate(groups):
            model[front==k] = list(bytes.fromhex(g["colors"][0][1:]))
        Image.fromarray(np.concatenate([tile["parts"],model,diff],1)).save(out/f"{i}.png")
        rows.append(dict(view=i,parts=parts,unknown=int((~known).sum()),
                         iou=overlap(front>=0,~bg)))
    return dict(views=rows,summary=dict(views=len(rows),**{key:sum(p[key] for r in rows for p in r["parts"])
                for key in ("occluded","order_px","missing_px","excess_px","hold")}))


def best_shift(ref,mask,limit):
    # 外形の外へ出る候補は平行移動の比較から除く。比較ごとに分母を保つ。
    y,x = np.nonzero(mask)
    if not len(x) or not ref.any(): raise ValueError("外形のない方向があります")
    score = cv2.matchTemplate(np.pad(ref.astype("uint8"),limit),mask.astype("uint8"),cv2.TM_CCORR)
    yy,xx = np.indices(score.shape)-limit
    ok = (xx+x.min()>=0)&(xx+x.max()<ref.shape[1])&(yy+y.min()>=0)&(yy+y.max()<ref.shape[0])
    top = np.rint(score)
    choices = ok&(top==top[ok].max())
    i,j = np.unravel_index(np.argmin(np.where(choices,xx**2+yy**2,np.inf)),score.shape)
    dx,dy = int(xx[i,j]),int(yy[i,j])
    return dx,dy,np.roll(mask,(dy,dx),axis=(0,1))


def align(q,root,out):
    meta,tiles = sheet(q,root)
    v,t,_,_,_ = mesh(root/q["model"])
    tree = Tree(v,t)
    limit = number(q,"search_px",12,1,64)
    cams = list(cameras(meta,tiles))
    if len(cams)<2: raise ValueError("方向間の照合には2コマ以上が必要です")
    heights = {}
    for i,axes,o,scale,size in cams:
        mask = tiles[i]["parts"].max(2)>18
        y = np.nonzero(mask)[0]
        if not len(y): raise ValueError(f"コマ{i}に外形がありません")
        if np.allclose(axes[1],[0,0,1],atol=1e-5):
            heights[i] = o[2]+(size[1]/2-np.array([y.max()+1,y.min()]))/scale
    rows = []
    proposals = {}
    for cam in cams:
        i,axes,o,scale,size = cam
        ref = tiles[i]["parts"].max(2)>18
        _,face = tree.ray(*rays(v,cam))
        m = face>=0
        dx,dy,shifted = best_shift(ref,m,limit)
        before,after = overlap(ref,m),overlap(ref,shifted)
        # 他方向の上下端を基準に、絵の中の高さが合うかも別に測る。
        residual = None
        if i in heights and len(heights)>=3:
            others = np.median([h for j,h in heights.items() if j!=i],axis=0)
            residual = ((heights[i]-others)*scale).tolist()
        at_limit = max(abs(dx),abs(dy))==limit
        clipped = any(x[0].any() or x[-1].any() for x in (ref,m,ref.T,m.T))
        propose = not (at_limit or clipped) and after-before>=.005
        if propose:
            proposals[str(i)] = dict(before=meta["cams"][i],o=(o+(-dx*axes[0]+dy*axes[1])/scale).tolist())
        rows.append(dict(view=i,shift_px=[dx,dy],iou=before,candidate_iou=after,
                         edge_z_delta_px=residual,limit=at_limit,clipped=clipped,proposed=propose))
        def diff(a):
            image = tiles[i][None].copy()
            image[ref&~a] = [40,135,255]
            image[~ref&a] = [245,60,40]
            return image
        Image.fromarray(np.concatenate([tiles[i][None],diff(m),diff(shifted)],1)).save(out/f"{i}.png")
    save(out/"candidates.json",dict(sheet=(root/q["sheet"]).name,views=proposals))
    return dict(views=rows,summary=dict(views=len(rows),proposals=len(proposals),
                held=sum(r["limit"] or r["clipped"] for r in rows)))
