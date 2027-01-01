# Copyright (c) 2026 Lida
"""Motion Studioの計測記録だけで読める骨盤・支持・変形の確認図。"""
from functools import lru_cache
import math
import numpy as np
from PIL import Image,ImageDraw
from ..core.fonts import font
from .gait_surface import selection

# 公開定数（外部テスト eng_hm_view.py 互換）
INK = "#17334b"
SOFT = "#536e80"
TEAL = "#007b77"
ORANGE = "#c35422"
PURPLE = "#704aa1"

# HALO CELESTIAL OBSIDIAN — ダーク計器盤専用パレット
_BG = "#0F1115"
_VOID = "#090A0D"
_SURFACE = "#161920"
_BORDER = "#2A2F3B"
_BORDER_HI = "#3D4454"
_HEAD = "#12151C"
_GRID = "#252B37"
_INK = "#EDF0F5"
_DIM = "#969EAD"
_GOLD = "#E2B86B"
_GOLD_DEEP = "#8F7035"
_L = "#8FB8F8"
_L_PALE = "#1B2A42"
_R = "#E59A54"
_R_PALE = "#352418"
_P = "#B89CF6"
_P_PALE = "#251E38"
_HIT = "#F06A82"
_REF = "#5A657A"
_OFF = "#282F3D"

LEFT,RIGHT = 164,1156
WIDTH,HEIGHT = 1200,792
CHANNELS = (("yaw_deg","ひねり",_P),("roll_deg","左右の傾き",_L),("pitch_deg","前後傾",_R))
MODES = ("骨盤","首と頭","左右の肩","頭の傾き","肩甲骨")
TRACES = (CHANNELS,
          (("chest_yaw_deg","胸／腰",_P),("neck_yaw_deg","首／胸",_L),("head_yaw_deg","頭／胸",_R)),
          (("shoulder_line_deg","肩の線",_P),("raise_L_deg","左の挙上",_L),("raise_R_deg","右の挙上",_R)),
          (("head_yaw_deg","ひねり",_P),("head_roll_deg","左右傾斜",_L),("head_pitch_deg","前後傾",_R)),
          (("up_L_deg","左上方回旋",_L),("up_R_deg","右上方回旋",_R)))
LABEL = {"L":"左支持","R":"右支持","LR":"両足支持","":"滞空"}
face_font = lru_cache(maxsize=20)(font)


def chart(result,f,part=None,reference=None,other=None,mode=0,error_ms=None):
    rows = result["timeline"]
    row = rows[f]
    upper = bool(mode)
    if upper and "upper" not in row:
        raise ValueError("首肩の計測がありません。gait を指定して再計測してください")
    if mode==4 and "scapula" not in row:
        raise ValueError("肩甲骨の記録がありません。gait を指定して再計測してください")
    hit = None if mode==4 else selection(result,f,part,upper)
    group = "scapula" if mode==4 else "upper" if upper else "pelvis"
    channels = TRACES[mode]
    im = Image.new("RGB",(WIDTH,HEIGHT),_BG)
    d = ImageDraw.Draw(im)
    def text(x,y,label,size=17,color=_INK,bold=False,anchor="lm"):
        d.text((x,y),str(label),font=face_font(size,bold),fill=color,anchor=anchor)
    def panel(x,y,u,v):
        d.rectangle((x,y,u,v),fill=_SURFACE,outline=_BORDER,width=1)
        d.line((x+1,y+1,u-1,y+1),fill=_BORDER_HI,width=1)
        # 四隅L字アクセント（極細）
        d.line((x,y+10,x,y,x+10,y),fill=_GOLD,width=2)
        d.line((u-10,v,u,v,u,v-10),fill=_L,width=2)
    d.rectangle((0,0,WIDTH,74),fill=_HEAD)
    d.line((0,73,WIDTH,73),fill=_BORDER,width=1)
    d.line((0,73,380,73),fill=_L,width=2)
    d.line((0,73,160,73),fill=_GOLD,width=2)
    d.polygon((22,30,28,36,22,42,16,36),fill=_L)
    text(38,36,("骨盤と支持足","首と頭のひねり","左右の肩","頭の向き","肩甲骨の推定")[mode],25,_INK,True)
    caption = "MOTION STUDIO  /  "+result["main"]
    ref = None
    if reference:
        caption = "B   対応区間なし"
        if other is not None:
            ref = reference["timeline"][other]
            caption = f'B   {other} コマ   {LABEL[ref["foot_contact"]]}   灰色の骨格（腰合わせ）'
            if mode==4:
                caption = f'B   {other} コマ   '+("灰色の輪郭（胸郭合わせ）" if "scapula" in ref else "肩甲骨の記録なし")
            if error_ms is not None:
                caption += f"  丸め {error_ms:+.1f} ms"
    text(260,38,caption,14,_GOLD,False)
    text(1160,36,f'{LABEL[row["foot_contact"]]}     {f:03d}  /  {len(rows)-1}      {f/result["fps"]:.3f} 秒',19,_L,True,"rm")
    panel(20,92,744,482)
    panel(760,92,1180,482)
    if mode==4:
        blades(d,text,rows,row,ref)
    else:
        skeleton(d,text,row,ref,upper,hit)
    panel(20,498,1180,774)
    def tx(i):
        return LEFT+(RIGHT-LEFT)*i/max(len(rows)-1,1)
    for j,sd in enumerate("LR"):
        y = 531+j*24
        text(44,y,("左足支持","右足支持")[j],15,(_L,_R)[j],True)
        d.rectangle((LEFT,y-6,RIGHT,y+6),fill=_VOID,outline=_BORDER)
        for span in result["gait"]["intervals"]:
            if sd in span["support"]:
                d.rectangle((max(LEFT,tx(span["start"]-.5)),y-6,min(RIGHT,tx(span["end"]-.5)),y+6),fill=(_L,_R)[j])
    limit = max(2.,max((abs(r[group][k]) for r in rows for k,_,_ in channels if r[group][k] is not None),default=0.))
    middle = limit/2 if mode==4 else 0.
    limit -= middle
    for a in (-1,0,1):
        y = 658-a*66
        d.line((LEFT,y,RIGHT,y),fill=_GRID)
        text(151,y,f"{middle+a*limit:.1f}°",13,_DIM,False,"rm")
    for j,(key,label,c) in enumerate(channels):
        v = row[group][key]
        text(42,597+j*49,label,14,c,True)
        text(42,618+j*49,"—" if v is None else f"{v:+.2f}°",16,c)
        last = None
        for i,r in enumerate(rows):
            v = r[group][key]
            pt = None if v is None else (tx(i),658-(v-middle)*66/limit)
            if pt and last and rows[i-1]["shot"]==r["shot"]:
                d.line((last,pt),fill=c,width=3)
            last = pt
    hx = tx(f)
    d.line((hx,518,hx,732),_GOLD,2)
    d.polygon((hx,514,hx+5,519,hx,524,hx-5,519),fill=_GOLD,outline=_L)
    for i in sorted(set(round(t) for t in np.linspace(0,len(rows)-1,7))):
        text(tx(i),750,str(i),14,_DIM,False,"mm")
    return im


def blades(d,text,rows,row,ref):
    v = row["scapula"]
    text(40,119,"胸郭に対する動き",19,_INK,True)
    text(494,120,"左",17,_L,True)
    text(544,120,"右",17,_R,True)
    text(595,120,"● 下角   □ 面",15,_DIM)
    text(216,159,"背面",16,_DIM,True,"mm")
    text(556,159,"上から（前が上）",16,_DIM,True,"mm")
    def radius(r):
        for sd in "LR":
            side = r.get("scapula",{}).get(sd,{})
            for k,pt in side.get("local_m",{}).items():
                yield max(map(abs,pt)) if k!="elbow" else 0
            yield max(map(abs,side.get("surface",{}).get("local_m",[0])))
    scale = 108/max(.1,max((x for r in rows for x in radius(r)),default=0),
                    max(radius(ref or {})))
    for cx,axis in ((216,2),(556,0)):
        d.line((cx,183,cx,417),_GRID,2)
        d.line((cx-150,300,cx+150,300),_GRID)
        for sd,color,pale in (("L",_L,_L_PALE),("R",_R,_R_PALE)):
            for sample in ([ref,row] if ref else [row]):
                side = sample.get("scapula",{}).get(sd)
                if not side:
                    continue
                def point(k):
                    q = side["local_m"][k]
                    return cx-scale*q[1],300-scale*q[axis]
                pts = [point(k) for k in ("top","medial","bottom","outer","tip")]
                if sample is not row:
                    d.line(pts+[pts[0]],_REF,3)
                    continue
                d.polygon(pts,pale,color,width=2)
                d.line((point("medial"),point("tip")),color,3)
                x,y = point("bottom")
                d.ellipse((x-5,y-5,x+5,y+5),color)
                x,y = point("joint")
                ex,ey = point("elbow")
                d.line((x,y,x+.24*(ex-x),y+.24*(ey-y)),color,4)
                d.ellipse((x-4,y-4,x+4,y+4),_VOID,_INK,width=2)
                q = side.get("surface",{}).get("local_m")
                if q:
                    x,y = cx-scale*q[1],300-scale*q[axis]
                    d.rectangle((x-5,y-5,x+5,y+5),outline=_HIT,width=2)
    text(42,451,"前方挙上の参考値を全方向に使用。＊は角度が表の範囲外のため端値を使用。",14,_DIM)
    text(782,121,"推定角と追跡面",19,_INK,True)
    for j,title in enumerate(("上腕の挙上","上方回旋","内旋","前傾","首から肩先","棘から上腕","部品","制作面","辺の最大伸び","面積比")):
        text(782,157+j*29,title,15,_DIM)
    for j,sd in enumerate("LR"):
        x,c = (976,_L) if j==0 else (1106,_R)
        text(x,121,("左","右")[j],17,c,True,"mm")
        if sd not in v:
            text(x,157,"欠測",16,_DIM,False,"mm")
            continue
        a = v[sd]
        m = a.get("surface",{})
        values = [f'{a["arm_deg"]:.1f}°'+("＊" if a["clamped"] else ""),
                  f'{v["up_"+sd+"_deg"]:.1f}°',f'{a["internal_deg"]:.1f}°',f'{a["tilt_deg"]:+.1f}°',
                  f'{a["paths"]["neck_tip_mm"]:.1f} mm',f'{a["paths"]["spine_arm_mm"]:.1f} mm',
                  m.get("part","—")[:15],m.get("face","—")]
        values.extend("—" if m.get(k) is None else f'{m[k]:.3f} 倍' for k in ("max","area_ratio"))
        for k,value in enumerate(values):
            text(x,157+k*29,value,13 if k==6 else 16,c,k==1,"mm")
    if v["span_mm"] is not None:
        text(782,454,f'内縁の左右間隔　{v["span_mm"]:.1f} mm',16,_GOLD,True)


def skeleton(d,text,row,ref,upper,hit):
    poses = [row] if not ref else [row,ref]
    high = max(r["Head"][2]-r["Pelvis"][2] for r in poses)
    low = max(r["Pelvis"][2]-min([r["Foot.L"][2],r["Foot.R"][2]]+
              [s["surface_m"][2] for s in r.get("sole",{}).values()]) for r in poses)
    scale = min(188,285/max(.2,high+low))
    origin = 142+scale*high
    if upper:
        radius = max(np.linalg.norm(np.subtract(r[n],r["Pelvis"])[:2]) for r in poses
                     for n in ("Head","UpperArm.L","UpperArm.R","Forearm.L","Forearm.R") if n in r)
        if hit:
            radius = max(radius,np.linalg.norm((np.array(hit["polygon_m"])-row["Pelvis"])[:,:2],axis=1).max())
        scale = min(78/max(radius,.10),247/max(.1,high))
        origin = 166+scale*high
    for i,az in enumerate((0,45,90,180)):
        cx = 112+179*i
        text(cx,117,("正面","斜め","側面","背面")[i],16,_DIM,True,"mm")
        co,si = math.cos(math.radians(az)),math.sin(math.radians(az))
        def project(v):
            x,y,z = np.array(v)-row["Pelvis"]
            return cx+scale*(co*x-si*y),origin-z*scale
        for sd in ("" if upper else "LR"):
            v = row.get("sole",{}).get(sd)
            if v:
                x,y = project(v["surface_m"])
                d.line((x-13,y,x+13,y),fill=(_L if sd=="L" else _R) if v["support"] else _OFF,width=4)
        if ref:
            move = np.array(row["Pelvis"])-ref["Pelvis"]
            for side in "LR":
                for names in (["Pelvis","Spine","Chest","UpperChest","Neck","Head"],
                              ["UpperChest"]+[b+"."+side for b in ("Shoulder","UpperArm","Forearm","Hand")],
                              ["Pelvis"]+[b+"."+side for b in ("UpperLeg","LowerLeg","Foot","Toes")]):
                    pts = [project(ref[n]+move) for n in names if n in ref and
                           (not upper or n.split(".")[0] in ("Pelvis","Spine","Chest","UpperChest","Neck","Head","Shoulder","UpperArm","Forearm"))]
                    if len(pts)>1:
                        d.line(pts,fill=_REF,width=3)
        def chain(names,c,w):
            pts = [project(row[n]) for n in names if n in row]
            if len(pts)>1:
                d.line(pts,fill=c,width=w)
            for x,y in pts:
                d.ellipse((x-3,y-3,x+3,y+3),fill=c)
        chain(["Pelvis","Spine","Chest","UpperChest","Neck","Head"],_INK,4)
        for s in ("RL" if az<180 else "LR"):
            c = _L if s=="L" else _R
            arm = ("Shoulder","UpperArm","Forearm") if upper else ("Shoulder","UpperArm","Forearm","Hand")
            chain(["UpperChest"]+[b+"."+s for b in arm],c,4)
            if not upper:
                chain(["Pelvis"]+[b+"."+s for b in ("UpperLeg","LowerLeg","Foot","Toes")],c,4)
        if upper:
            chain(["UpperChest","Neck","Head"],_P,4)
            x,y = project(row["Head"])
            d.ellipse((x-10,y-19,x+10,y+5),outline=_INK,width=2)
        chain(["UpperLeg.L","UpperLeg.R"],_P,5)
        x,y = project(row["com_m"])
        d.ellipse((x-6,y-6,x+6,y+6),outline=_GOLD,width=2,fill=_VOID)
        d.line((x-4,y,x+4,y),_GOLD,2)
        d.line((x,y-4,x,y+4),_GOLD,2)
        if hit:
            points = [project(x) for x in hit["polygon_m"]]
            x,y = np.mean(points,axis=0)
            d.rectangle((x-5,y-5,x+5,y+5),outline=_HIT,width=2)
    for x,c,v in [(62,_L,"左"),(144,_R,"右"),(229,_P,"首と骨盤" if upper else "骨盤"),(350,_GOLD,"⊕ 重心"),(492,_HIT,"□ 選択した面")]:
        text(x,455,v,16,c,True)
    if upper:
        u = row["upper"]
        text(784,120,"胸郭から見た肩の挙上",19,_INK,True)
        for j,sd in enumerate("LR"):
            v = u["raise_"+sd+"_deg"]
            text(784+j*190,155,("左   " if not j else "右   ")+("—" if v is None else f"{v:+.2f}°"),19,(_L,_R)[j],True)
        text(784,186,f'高さの差　左肩 − 右肩   {u["shoulder_delta_mm"]:+.2f} mm',15,_DIM)
        text(784,210,f'左股関節 − 右股関節   {row["pelvis"]["hip_delta_mm"]:+.2f} mm',15,_DIM)
    else:
        text(784,120,"足裏と床の差",19,_INK,True)
        for j,sd in enumerate("LR"):
            v = row.get("sole",{}).get(sd)
            value = "未測定" if not v else f'{v["gap_mm"]:+.2f} mm'
            text(784+j*190,159,("左   " if not j else "右   ")+value,19,(_L,_R)[j],True)
        text(784,190,"左股関節 − 右  "+f'{row["pelvis"]["hip_delta_mm"]:+.2f} mm',15,_DIM)
        load = row.get("load_estimate",{})
        text(784,212,(f'鉛直力の推定（体重比）   左 {load["L"]:.2f}   右 {load["R"]:.2f}'
                      if load.get("checked") else "鉛直力の推定なし"),14,_DIM)
    d.line((784,224,1156,224),_BORDER_HI)
    text(784,251,"首肩の最大伸び" if upper else "下半身の最大伸び",18,_INK,True)
    if hit:
        if hit.get("area_ratio") is not None:
            text(1155,251,f'面積 {hit["area_ratio"]:.3f} 倍',15,_DIM,False,"rm")
        text(784,286,hit["part"][:24],16,_DIM)
        text(1155,286,f'{hit["ratio"]:.3f} 倍',19,_P,True,"rm")
        text(784,318,f'制作面 {hit["face"]}    辺 {hit["edge"][0]} – {hit["edge"][1]}',16,_GOLD)
        profiles = []
        for j,key in enumerate(("rest_m","polygon_m")):
            if key not in hit:
                continue
            v = np.asarray(hit[key])
            a,b = (hit["vertices"].index(t) for t in hit["edge"])
            e = v[b]-v[a]
            e = e/max(np.linalg.norm(e),1e-12)
            u = v-v[a]
            x = u@e
            y = np.linalg.norm(u-x[:,None]*e,axis=1)
            pts = np.c_[x,-y]
            pts -= (pts.max(0)+pts.min(0))*.5
            profiles.append((j,pts))
        factor = min(min(134/max(np.ptp(t[:,0]),1e-10),74/max(np.ptp(t[:,1]),1e-10)) for _,t in profiles)
        for j,pts in profiles:
            pts *= factor
            pts += [878+188*j,391]
            pp = list(map(tuple,pts))
            d.polygon(pp,fill=_P_PALE,outline=_P,width=2)
            d.line((pp[a],pp[b]),_HIT,4)
            text(878+188*j,454,("休止","変形後")[j],15,_DIM,False,"mm")
    else:
        text(784,294,"測定対象なし",16,_DIM)


def movie(folder,out,mode=0):
    """保存した映像に解析を併記する。別のコマ数やfpsは受け付けない。"""
    import cv2
    from ..film import video
    from .results import load
    r = load(folder)
    if out.exists() or out.suffix.lower()!=".mp4" or "gait" not in r:
        raise ValueError("gait の結果と新しい mp4 出力先が必要です")
    cap = cv2.VideoCapture(str(folder/"preview.mp4"))
    try:
        if (not cap.isOpened() or round(cap.get(cv2.CAP_PROP_FRAME_COUNT))!=r["frames"]
                or abs(cap.get(cv2.CAP_PROP_FPS)-r["fps"])>.001):
            raise ValueError("preview.mp4 のコマ数またはfpsが違います")
        def frames():
            for i,row in enumerate(r["timeline"]):
                ok,img = cap.read()
                if not ok:
                    raise ValueError(f"{i} コマを読めません")
                image = Image.new("RGB",(640+WIDTH,HEIGHT),_HEAD)
                image.paste(chart(r,i,mode=mode),(640,0))
                scene = Image.fromarray(cv2.cvtColor(img,cv2.COLOR_BGR2RGB))
                scene.thumbnail((640,480),Image.Resampling.LANCZOS)
                image.paste(scene,((640-scene.width)//2,74+(480-scene.height)//2))
                d = ImageDraw.Draw(image)
                d.line((0,73,640,73),fill=_BORDER,width=1)
                d.line((0,73,200,73),fill=_GOLD,width=2)
                d.text((26,36),"最終姿勢    /    "+str(r["fps"])+" fps",fill=_INK,font=face_font(22),anchor="lm")
                d.text((26,588),"骨盤の移動   mm",fill=_GOLD,font=face_font(21),anchor="lm")
                for n,(k,title) in enumerate((("forward_mm","前後"),("left_mm","左右"),("up_mm","上下"))):
                    x = 26+200*n
                    d.text((x,632),title,fill=_L,font=face_font(18),anchor="lm")
                    d.text((x,682),f'{row["pelvis"][k]:+.1f}',fill=_INK,font=face_font(36),anchor="lm")
                d.text((26,750),"前後・左右は等速の基準線から、上下はカット先頭からの差",
                       fill=_DIM,font=face_font(16,False),anchor="lm")
                yield np.asarray(image)
        return video.write(out,frames(),r["fps"])
    finally:
        cap.release()


if __name__=="__main__":
    from pathlib import Path
    import argparse
    parser = argparse.ArgumentParser(description=movie.__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--mode",choices=MODES,default=MODES[0])
    args = parser.parse_args()
    movie(args.folder,args.out,MODES.index(args.mode))
