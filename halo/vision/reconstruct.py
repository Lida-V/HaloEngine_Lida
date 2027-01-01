# Copyright (c) 2026 Lida
"""CV08・13・15 部品ごとの輪郭から下地を作り、段差・接点・各方向の誤差を測る。"""
import json
import cv2
import numpy as np
from scipy import ndimage as ndi
from PIL import Image
from .common import array, color_mask, number
from .shape import glb, pixels
from ..core.geom import Tree, unit, components, normals as vertex_normals
from ..core.coords import mm_to_m, m_to_mm


def label_image(pic, groups, tolerance):
    """混色の境目は最も近い色に割り当て、背景は除く。"""
    labels = np.full(pic.shape[:2],-1,np.int16)
    best = np.full(labels.shape,np.inf)
    source = pic.astype(np.int32)
    for k,group in enumerate(groups):
        for code in group["colors"]:
            allowed = color_mask(pic,code,tolerance)
            color = np.array(list(bytes.fromhex(code[1:])))
            dist = np.sum((source-color)**2,axis=2)
            change = allowed & (dist<best) & (pic.max(2)>18)
            best[change] = dist[change]
            labels[change] = k
    return labels


def settings(q,cams):
    views = [cam[0] for cam in cams]
    if "groups" not in q: return []
    groups = q["groups"]
    if "color" in q or not isinstance(groups,list) or not 1<=len(groups)<=32:
        raise ValueError("groups は部品1〜32件。単色の color と併用できません")
    names,used = set(),set()
    for group in groups:
        name,colors = group["name"],group["colors"]
        if not isinstance(name,str) or not name.strip() or name in names:
            raise ValueError("部品名は重複のない文字列です")
        names.add(name)
        if not isinstance(colors,list) or not colors: raise ValueError("部品に colors が必要です")
        for color in colors:
            color_mask(np.zeros((1,1,3),np.uint8),color)
            if color.lower() in used or max(bytes.fromhex(color[1:]))<=18:
                raise ValueError("背景色・色の重複があります")
            used.add(color.lower())
        if not set(group.get("views",views))<=set(views): raise ValueError("部品の向きが全体の対象外です")
    return groups


def signed_distance(mask):
    pad = np.pad(mask.astype("uint8"),1)
    dist = lambda a: cv2.distanceTransform(a,cv2.DIST_L2,5)[1:-1,1:-1]
    return dist(pad)-dist(1-pad)


def intersect(cams, fields, lo, step, n):
    if len(cams)<2 or np.linalg.svd([c[1][2] for c in cams],compute_uv=False)[1]<.15:
        raise ValueError("正面と横など、平行でない2方向以上が必要です")
    field = np.full((n,n,n),np.inf,dtype="float32")
    yz = np.indices((n,n)).reshape(2,-1).T
    for j in range(n):
        p = lo+(np.column_stack((np.full(n*n,j),yz))+.5)*step
        for cam in cams:
            uv = (pixels(p,cam)-.5).reshape(n,n,2).astype("float32")
            # 格子幅が1画素を超えるときも、外周の一定値が厚み補正で立体にならないようにする。
            d = cv2.remap(fields[cam[0]],uv,None,cv2.INTER_LINEAR,
                          borderValue=-max(2.,float(step.max()*cam[3])))
            field[j] = np.minimum(field[j],d/cam[3])
    return field


def surface_stats(v,t):
    a,b,c = v[t].transpose(1,0,2)
    cross = np.cross(b-a,c-a)
    magnitude = np.linalg.norm(cross,axis=1)
    f = unit(cross)
    # 共有辺の両側で法線を比べる。分割の長さの偏りを辺長で補正する。
    edges = np.sort(t[:,[0,1,1,2,2,0]].reshape(-1,2),axis=1)
    pairs,idx,count = np.unique(edges,axis=0,return_inverse=True,return_counts=True)
    fi = np.argsort(idx.ravel())//3
    right = np.cumsum(count)[count==2]-1
    left = right-1
    angle = np.degrees(np.arccos(np.clip((f[fi[left]]*f[fi[right]]).sum(1),-1,1)))
    i,j = pairs[count==2].T
    length = np.linalg.norm(v[i]-v[j],axis=1)
    return dict(bad_edges=int((count!=2).sum()),zero_faces=int((magnitude<1e-14).sum()),
                bend_deg=float(np.average(angle,weights=length)),
                steep_ratio=float(length[angle>35].sum()/length.sum()))


def extract(field,lo,step,minimum,limit):
    from skimage.measure import marching_cubes
    grid = field>0
    if not grid.any(): raise ValueError("共通領域なし。カメラと対象色・遮蔽を確認してください")
    ids,num = ndi.label(grid)
    counts = np.bincount(ids.ravel())
    small = counts<minimum
    if limit:
        small[1+np.argsort(-counts[1:])[limit:]] = True
    small[0] = False
    reject = small[ids]
    field[reject] = -step.min()
    grid[reject] = False
    if not grid.any(): raise ValueError("min_voxels が大きすぎます")
    cut = any(np.take(grid,[0,-1],axis=k).any() for k in range(3))
    v,t,_,_ = marching_cubes(np.pad(field,1,constant_values=-step.max()),0,allow_degenerate=False)
    v = lo+(v-.5)*step
    a,b,c = v[t].transpose(1,0,2)
    if (a*np.cross(b,c)).sum()<0: t=t[:,::-1].copy()
    stats = dict(clipped=cut,volume_m3=float(grid.sum()*step.prod()),islands=int(num-small.sum()),
                 removed_voxels=int(reject.sum()),**surface_stats(v,t))
    return v,t,stats


def preview(tiles,cams,ref,labels,v,t,owner,normals,out):
    tree = Tree(v,t)
    reports = []
    for i,axes,origin,scale,size in cams:
        y,x = np.indices(ref[i].shape)
        r,u,d = axes
        start = ((v-origin)@d).max()+1
        eye = origin+start*d+((x+.5-size[0]/2)[...,None]*r-(y+.5-size[1]/2)[...,None]*u)/scale
        depth,face = tree.ray(eye,-d)
        m = face>=0
        shade = np.full(eye.shape,235,np.uint8)
        tri = t[face[m]]
        p = eye[m]-depth[m,None]*d
        a,b,c = v[tri].transpose(1,0,2)
        n = np.cross(b-a,c-a)
        n /= np.maximum((n*n).sum(1,keepdims=True),1e-30)
        s = (np.cross(b-p,c-p)*n).sum(1)
        w = (np.cross(c-p,a-p)*n).sum(1)
        smooth = unit(np.einsum("ij,ijk->ik",np.stack([s,w,1-s-w],1),normals[tri]))
        lit = (smooth@(d+.5*u-.35*r)).clip(0,1)
        shade[m] = (85+140*lit[:,None]).astype("uint8")
        diff = shade.copy()
        diff[m&~ref[i]] = [238,77,52]
        diff[~m&ref[i]] = [31,120,242]
        row = dict(view=i,iou=float((m&ref[i]).sum()/max(1,(m|ref[i]).sum())))
        if labels:
            wrong = (labels[i]>=0)&m&(labels[i]!=owner[face])
            diff[wrong] = [250,166,23]
            row["wrong_part_px"] = int(wrong.sum())
        Image.fromarray(np.concatenate([tiles[i]["parts"],shade,diff],1)).save(out/f"{i}.png")
        reports.append(row)
    return reports


def soften_band(field,lo,step,band):
    """高さを限定して縦方向の急な段を丸め、元の距離場からのずれを制限する。"""
    low,high = map(float,band["z"])
    width = mm_to_m(float(band["sigma_mm"]))
    limit = mm_to_m(float(band["limit_mm"]))
    z = lo[2]+(np.arange(field.shape[2])+.5)*step[2]
    if not (np.isfinite([low,high,width,limit]).all() and low<high and
            0<width<=step[2]*len(z) and 0<limit<=step.min()):
        raise ValueError("band は高さの範囲、正の平滑幅と1格子以内の補正上限を指定してください")
    weight = np.clip(np.minimum(z-low,high-z)/width,0,1)
    if not weight.any(): raise ValueError("band が生成範囲外です")
    delta = ndi.gaussian_filter1d(field,width/step[2],axis=2,mode="nearest")-field
    field += np.clip(delta,-limit,limit)*(weight**2*(3-2*weight))


def crossings(v,t,other,contacts=(),eps=1e-7):
    """端点で接する辺を除き、辺の途中で相手の面を通るものを数える。"""
    edges = np.unique(np.sort(t[:,[0,1,1,2,2,0]].reshape(-1,2),axis=1),axis=0)
    a,b = v[edges].transpose(1,0,2)
    d = unit(b-a)
    dist,_ = other.ray(a+eps*d,d)
    hit = dist+2*eps<np.linalg.norm(b-a,axis=1)
    p = a[hit]+(dist[hit,None]+eps)*d[hit]
    for anchor in contacts:
        p = p[np.linalg.norm(p-anchor,axis=1)>eps]
    return len(p)


def attach(v,t,parent,options):
    """指定範囲内の最も近い点を親の面に合わせ、同じ塊の根元だけを動かす。"""
    pv,pt = parent
    body = Tree(pv,pt)
    regions = array(options["centers"],3,1)
    radius = mm_to_m(float(options["radius_mm"]))
    blend = mm_to_m(float(options.get("blend_mm",options["radius_mm"])))
    reach = mm_to_m(float(options["max_mm"]))
    if not np.isfinite([radius,reach,blend]).all() or not 0<reach<min(radius,blend):
        raise ValueError("取り付けの上限は正で、検索半径と補正半径より小さくします")
    shells = components(len(v),t)
    original = v.copy()
    joints = []
    for center in regions:
        candidates = np.flatnonzero(np.linalg.norm(v-center,axis=1)<=radius)
        if not len(candidates): raise ValueError("取り付け範囲に頂点がありません")
        p,f = body.near(v[candidates])
        distance = np.linalg.norm(p-v[candidates],axis=1)
        j = distance.argmin()
        if distance[j]>reach: raise ValueError("取り付け先が離れすぎています")
        k = candidates[j]
        # GLBのfloat32丸めで接点が親に潜らないよう、最終桁の分だけ手前に置く。
        margin = 3*np.spacing(np.float32(max(abs(p[j]))))
        delta = (p[j]-v[k])*max(0.,1-margin/max(distance[j],1e-20))
        falloff = np.clip(1-np.linalg.norm(v-v[k],axis=1)/blend,0,1)
        falloff[shells!=shells[k]] = 0
        if any(falloff[m["vertex"]]>0 or k==m["vertex"] for m in joints):
            raise ValueError("取り付け点の補正範囲が重なっています")
        v += (falloff**2*(3-2*falloff))[:,None]*delta
        a,b,c = pv[pt[f[j]]]
        u,w = np.linalg.lstsq(np.stack([b-a,c-a],axis=1),p[j]-a,rcond=None)[0]
        joints.append(dict(vertex=int(k),parent_face=int(f[j]),weights=[1-u-w,u,w],
                           point=p[j],move_mm=m_to_mm(np.linalg.norm(delta)),
                           clearance_mm=m_to_mm(np.linalg.norm(v[k]-p[j]))))
    def normals(x):
        a,b,c = x[t].transpose(1,0,2)
        return np.cross(b-a,c-a)
    contacts = [j["point"] for j in joints]
    if (np.any((normals(original)*normals(v)).sum(1)<=0) or
        np.linalg.norm(v-original,axis=1).max()>reach+1e-10 or
        crossings(v,t,body) or crossings(pv,pt,Tree(v,t),contacts)):
        raise ValueError("取り付けで面の反転・移動超過・交差。範囲と部品間隔を見直してください")
    # GLBは軸の交換・反転と単精度への変換を行う。丸め後にも両方向を照合する。
    gv,gp = (points.astype(np.float32).astype(float) for points in (v,pv))
    if crossings(gv,t,Tree(gp,pt)) or crossings(gp,pt,Tree(gv,t),contacts):
        raise ValueError("GLBの精度で取り付け先と交差します。接点の位置を見直してください")
    return dict(parent=options["parent"],joints=joints)


def build(q,tiles,cams,out):
    lo,hi = array(q["bounds"],3,2)
    if np.any(hi<=lo): raise ValueError("bounds は下限と上限です")
    n = number(q,"resolution",80,16,192)
    step = (hi-lo)/n
    groups = settings(q,cams)
    tol = number(q,"tolerance",24,0,127)
    close = number(q,"close_px",0,0,16)
    minimum = number(q,"min_voxels",1,1,n**3)
    gap = mm_to_m(float(q.get("gap_mm",0)))
    if not np.isfinite(gap) or gap<0: raise ValueError("gap_mm は0以上です")
    sigma = float(q.get("smooth",.55))
    if not 0<=sigma<=2: raise ValueError("smooth は0〜2です")
    offset = mm_to_m(float(q.get("offset_mm",0)))
    if not np.isfinite(offset) or abs(offset)>.5*step.min():
        raise ValueError("offset_mm の絶対値は最も細い格子の半分以内です")
    ref,labels = {},{}
    for i,tile in tiles.items():
        p = tile["parts"]
        if groups:
            labels[i] = label_image(p,groups,tol)
            ref[i] = p.max(2)>18
        else:
            ref[i] = color_mask(p,q["color"],tol) if "color" in q else p.max(2)>18
    verts,tris,nodes,owners,parts = [],[],[],[],[]
    meshes = {}
    base = 0
    occupied = None
    # 部品が隠れる方向も、絵の外形からはみ出さないために使える。
    envelope = intersect(cams,{i:signed_distance(m) for i,m in ref.items()},lo,step,n) if groups else None
    for k,g in enumerate(groups or [dict(name="Hull")]):
        selected = [c for c in cams if c[0] in g.get("views",tiles)]
        fields = {}
        for i,*_ in selected:
            m = labels[i]==k if groups else ref[i]
            if not m.any(): raise ValueError(f"コマ{i}に {g['name']} がありません。隠れる方向は部品の views から外してください")
            if close:
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*close+1,)*2)
                m = cv2.morphologyEx(m.astype("uint8"),cv2.MORPH_CLOSE,kernel)>0
            fields[i] = signed_distance(m)
        field = intersect(selected,fields,lo,step,n)
        if g.get("mirror_y",False):
            if abs(lo[1]+hi[1])>1e-8: raise ValueError("mirror_y は Y=0 を中心にした bounds を指定してください")
            field = np.minimum(field,field[:,::-1,:])
        if envelope is not None:
            slack = mm_to_m(float(g.get("slack_mm",0)))
            if not np.isfinite(slack) or slack<0: raise ValueError("slack_mm は0以上です")
            field = np.minimum(field+slack,envelope)
        if sigma:
            # 距離の鋭い谷が平滑化で広がるのを防ぐ。丸めによる後退は半格子まで。
            raw = field
            filtered = ndi.gaussian_filter(raw,sigma)
            field = np.maximum(filtered,raw-.5*step.min())
        field += offset
        if "band" in g:
            soften_band(field,lo,step,g["band"])
        # 先に指定した部品に優先権を与え、別部品の輪郭を越えた分を取り除く。
        if occupied is not None:
            field = np.minimum(field,-occupied-gap)
        v,t,stats = extract(field,lo,step,minimum,number(g,"max_islands",0,0,n**3))
        spec = g.get("attach")
        if spec is not None:
            if spec["parent"] not in meshes:
                raise ValueError("取り付け先は先に定義した親を指定してください")
            binding = attach(v,t,meshes[spec["parent"]],spec)
            stats.update(attachment=binding,**surface_stats(v,t))
        for previous,(pv,pt) in zip(parts,meshes.values()):
            if (spec is not None and previous["name"]!=spec["parent"] or
                spec is None and "attachment" in previous):
                if crossings(pv,pt,Tree(v,t)) or crossings(v,t,Tree(pv,pt)):
                    raise ValueError("取り付けた部品と別の部品が交差しています")
        meshes[g["name"]] = (v,t)
        occupied = field if occupied is None else np.maximum(occupied,field)
        parts.append(dict(name=g["name"],vertices=len(v),triangles=len(t),**stats))
        nodes.append((g["name"],slice(base,base+len(t))))
        base += len(t)
        owners.append(np.full(len(t),k,np.int16))
        tris.append(t+sum(map(len,verts)))
        verts.append(v)
    v,t,owner = map(np.concatenate,(verts,tris,owners))
    normals = vertex_normals(v,t)
    np.savez_compressed(out/"mesh.npz",V=v,T=t,owner=owner,groups=json.dumps(groups,ensure_ascii=False),
                        tolerance=tol)
    glb(out/"hull.glb",v,t,groups=nodes,smooth_normals=normals)
    reports = preview(tiles,cams,ref,labels,v,t,owner,normals,out)
    return dict(views=reports,parts=parts,summary=dict(vertices=len(v),triangles=len(t),
                clipped=any(s["clipped"] for s in parts),volume_m3=sum(s["volume_m3"] for s in parts)))
