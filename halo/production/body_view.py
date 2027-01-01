"""AP08。見本なしの全身確認。GLBから正面・側面の部品画像と手足の投影軌道を作る。"""
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw

from ..core.replay import Replay
from ..vision import xray_view as xr

LIMBS = ("Hand.L","Hand.R","Foot.L","Foot.R")
TRACKS = LIMBS+("com_m",)
# 試作用の範囲。数値は身長比、髪は虹彩との重なり率、加速度は身長/秒²。
BANDS = {"outline":(0,.05),"leg":(.40,.54),"arm":(.25,.35),"shoulder":(.16,.25),"hair":(0,.10),"hem":(0,.58),
         "gap":(0,2.),"step":(0,5.),"balance":(0,.015),
         **{k:(0.,6. if k.startswith("Hand") else 12. if k.startswith("Foot") else 1.2) for k in TRACKS}}


def parts(mesh,tip):
    # 指も含めた手と、靴を含めた足をスキニングの影響度から分ける。
    names = ("Hand","Index","Middle","Ring","Little","Thumb") if tip.startswith("Hand") else ("Foot","Toes")
    bones = np.array([name.endswith(tip[-2:]) and name.startswith(names) for name in mesh.bones])
    selection = {}
    for name,(joints,weight) in mesh.skin.items():
        mask = (bones[joints]*weight).sum(1)>.55
        if mask.any():
            selection[name] = mask
    if not selection:
        raise ValueError("手足の頂点を特定できません "+tip)
    return selection


def center(vertices,group):
    # 正面と側面に投影した輪郭の左右・上下の端。孤立した頂点を除く。
    p = np.concatenate([vertices[k][mask] for k,mask in group.items()])
    return np.percentile(p,[2,98],axis=0).mean(0)


def accelerations(points,cuts,fps,height):
    """カットをまたぐ差分を作らない。正面・側面のうち大きい急変を記録する。"""
    p = np.array(points)
    values = np.full(len(p),np.nan)
    for start,n in cuts:
        if n<3:
            continue
        a = np.diff(p[start:start+n],n=2,axis=0)*fps**2/height
        values[start+1:start+n-1] = np.hypot(np.maximum(abs(a[:,0]),abs(a[:,1])),a[:,2])
    return [None if np.isnan(v) else round(float(v),5) for v in values]


def peak(values):
    pairs = [(v,i) for i,v in enumerate(values) if v is not None]
    return max(pairs,key=lambda p:p[0],default=(None,None))


def trajectory(points,cuts,fps,height):
    return peak(accelerations(points,cuts,fps,height))


def balance(row,h):
    # 両足支持の水平面に限る。歩行中の片足支持や離陸を静止条件で判定しない。
    if not all(row["sole"][s]["support"] for s in "LR"):
        return None
    feet = np.array([row[k+"."+s][:2] for k in ("Foot","Toes") for s in "LR"])
    com = np.array(row["com_m"][:2])
    delta = np.maximum(0,np.maximum(feet.min(0)-com,com-feet.max(0))-.027*h)
    return float(np.linalg.norm(delta)/h)


def panel(scene,row,h,yaw):
    names = sorted(k for k in scene if "Cornea" not in k and "Glint" not in k)
    cam = xr.camera(dict(target=[*row["Pelvis"][:2],row["Pelvis"][2]-.04*h],yaw=yaw,
                         height=h*1.27,dist=4),(320,384))
    ids = xr.raster(scene,names,cam)[0]
    # 作品固有の段スカートは、単独の「前」や「段1」を別作品の裾と誤認しない。
    tiers = {"段1","段2","段3","段4"}
    layers = tiers|{"前","小フリル"} if tiers.issubset(scene) else set()
    skirt_names = {k for k in names if "Skirt" in k or "Petticoat" in k or "スカート" in k or k in layers}
    colors = []
    for name in names:
        color = (237,180,139)
        if "Hair" in name:
            color = (82,60,112)
        elif "Iris" in name or "Lash" in name:
            color = (24,54,72)
        elif name in skirt_names:
            color = (29,133,131)
        elif "Boot" in name or "Sock" in name or "靴" in name:
            color = (59,78,106)
        elif name.startswith(("Halo_","胴着","袖","長手袋","襟","背中の羽","腕の")):
            color = (109,155,183)
        colors.append(color)
    rgb = np.array([*colors,(246,246,240)],np.uint8)[ids]
    img = Image.fromarray(rgb)
    pen = ImageDraw.Draw(img)
    def point(k):
        return tuple(xr.project(np.array([row[k]]),cam)[0][0])
    for side in "LR":
        for chain in (("UpperArm","Forearm","Hand"),("UpperLeg","LowerLeg","Foot","Toes")):
            pts = [point(k+"."+side) for k in chain]
            pen.line(pts,fill="#213049",width=2)
            for x,y in pts:
                pen.ellipse((x-3,y-3,x+3,y+3),"white","#213049")
    x,y = point("com_m")
    pen.line((x,y,x,383),fill="#ce4029",width=1)
    pen.ellipse((x-5,y-5,x+5,y+5),"#ce4029","white")
    skirt = np.isin(ids,[i for i,k in enumerate(names) if k in skirt_names])
    xx = np.where(skirt)[1]
    width = float((np.ptp(xx)+1)*1.27/384) if xx.size else None
    return img,width


def fringe(scene):
    """正面で虹彩を描いた後、髪を加えた時に手前を覆う画素だけを数える。"""
    if "Halo_Hair" not in scene:
        return None,None
    values = []
    proof = Image.new("RGB",(224,112))
    for i,side in enumerate("RL"):
        key = "L1 | Iris."+side
        if key not in scene:
            return None,None
        cam = xr.camera(dict(target=scene[key][0].mean(0),yaw=0,height=.10),(112,112))
        base = xr.raster(scene,[key],cam)[0]==0
        both = xr.raster(scene,[key,"Halo_Hair"],cam)[0]
        if base.sum()<32:
            return None,None
        hidden = base & (both==1)
        values.append(float(hidden.sum()/base.sum()))
        rgb = np.array([(43,142,142),(82,60,112),(246,246,240)],np.uint8)[both]
        rgb[hidden] = (231,93,50)
        proof.paste(Image.fromarray(rgb),(i*112,0))
    return max(values),proof


def shoulder_skin(mesh):
    """服や髪、羽を含めず、描画される胸から上腕までの肌を選ぶ。"""
    if "Face.Skin" not in mesh.parts:
        return None
    joints,weights = mesh.skin["Face.Skin"]
    body = np.array([k.startswith(("UpperArm","Shoulder","UpperChest","Chest")) for k in mesh.bones])
    ids = np.unique(mesh.parts["Face.Skin"].T)
    return ids[(body[joints[ids]]*weights[ids]).sum(1)>.5]


def shoulder_span(points,row,h):
    if points is None:
        return None
    a,b = np.array(row["UpperArm.L"]),np.array(row["UpperArm.R"])
    length = np.linalg.norm(a-b)
    if length<1e-6:
        return None
    axis = (a-b)/length
    down = np.array(row["Pelvis"])-(a+b)*.5
    down -= axis*(down@axis)
    if np.linalg.norm(down)<1e-6:
        return None
    down /= np.linalg.norm(down)
    # 挙腕したときの上腕を肩の外端に数えない。
    for side,origin in zip("LR",(a,b)):
        arm = np.asarray(row["Forearm."+side])-origin
        if arm@down<.55*np.linalg.norm(arm):
            return None
    spans = []
    for origin,sign in ((a,1),(b,-1)):
        v = points-origin
        select = (abs(v@down)<.014*h)&(np.linalg.norm(v,axis=1)<.057*h)
        edge = sign*(v[select]@axis)
        edge = edge[edge>0]
        if len(edge)<6:
            return None
        spans.append(float(np.percentile(edge,97.5)))
    return (length+sum(spans))/h


def inspect(studio,r,height,out,*,mesh=None):
    mesh = mesh if mesh is not None else Replay(Path(studio)/"motion.glb")
    rows = r["timeline"]
    if mesh.frames!=len(rows) or not rows or len(rows)!=r["frames"]:
        raise ValueError("人物GLBと計測記録のコマ数が違います")
    tracks = {k:[] for k in TRACKS}
    groups = {k:parts(mesh,k) for k in LIMBS}
    stats,at = {},{}
    legs,arms,shoulder,margins = [],[],[],[]
    ids = shoulder_skin(mesh)
    outer = []
    samples = sorted({int(f) for a,n in r["cuts"] for f in np.linspace(a,a+n-1,min(3,n)).round()})
    if len(samples)>24:
        samples = [samples[int(i)] for i in np.linspace(0,len(samples)-1,24)]
    sheet = Image.new("RGB",(864,384*len(samples)),(246,246,240))
    faces,hems = [],[]
    for f,row in enumerate(rows):
        v = mesh.vertices(f)
        for tip in LIMBS:
            tracks[tip].append(center(v,groups[tip]))
        tracks["com_m"].append(row["com_m"])
        distance = balance(row,height)
        if distance is not None:
            margins.append((distance,f))
        for s in "LR":
            leg = np.array([row[k+"."+s] for k in ("UpperLeg","LowerLeg","Foot")])
            legs.append(np.linalg.norm(np.diff(leg,axis=0),axis=1).sum()/height)
            arm = np.array([row[k+"."+s] for k in ("UpperArm","Forearm","Hand")])
            arms.append(np.linalg.norm(np.diff(arm,axis=0),axis=1).sum()/height)
        shoulder.append(np.linalg.norm(np.subtract(row["UpperArm.L"],row["UpperArm.R"]))/height)
        width = shoulder_span(v["Face.Skin"][ids] if ids is not None else None,row,height)
        if width is not None:
            outer.append(width)
        if f not in samples:
            continue
        scene = {k:(p,mesh.parts[k].T) for k,p in v.items() if len(mesh.parts[k].T)}
        # 左右の肩が投影上で逆転する向きや横顔を、正面の前髪検査から除外する。
        offset = 384*samples.index(f)
        front,width = panel(scene,row,height,0)
        side,_ = panel(scene,row,height,90)
        sheet.paste(front,(0,offset))
        sheet.paste(side,(320,offset))
        if width is not None:
            hems.append((width,f))
        if all("L1 | Iris."+s in v for s in "LR"):
            axis = v["L1 | Iris.L"].mean(0)-v["L1 | Iris.R"].mean(0)
            if axis[0]>.85*np.linalg.norm(axis):
                ratio,eye = fringe(scene)
                if ratio is not None:
                    faces.append((ratio,f))
                    sheet.paste(eye,(640,offset+110))
        ImageDraw.Draw(sheet).text((650,offset+60),f"Frame {f}",fill="#213049")
    stats.update(leg=round(float(np.median(legs)),6),arm=round(float(np.median(arms)),6),shoulder=round(float(np.median(outer)),6) if outer else None,
                 gap=r["metrics"].get("sole_gap_mm"),step=r["metrics"].get("sole_step_mm"))
    for k,pairs in (("hair",faces),("hem",hems),("balance",margins)):
        stats[k],at[k] = (round(max(pairs)[0],6),max(pairs)[1]) if pairs else (None,None)
    curves = {}
    for k,pts in tracks.items():
        curves[k] = accelerations(pts,r["cuts"],r["fps"],height)
        stats[k],at[k] = peak(curves[k])
    if not all(value is None or np.isfinite(value) for value in stats.values()):
        raise ValueError("測定値に非有限値があります")
    sheet.save(out)
    shoulder_info = dict(joint_ratio=round(float(np.median(shoulder)),6),samples=len(outer),
                         surface_ratio=stats["shoulder"],method="skin_band")
    return dict(values=stats,frames=at,curves=curves,samples=sorted(samples),sheet=str(out),shoulder=shoulder_info,
                tracks={k:np.round(v,6).tolist() for k,v in tracks.items()})
