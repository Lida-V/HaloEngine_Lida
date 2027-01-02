# Copyright (c) 2027 Lida
"""肌に触れる面へ水を置き、衣装と同じ二層の拡散を平らな布で観察する。"""
import csv
import json
from dataclasses import asdict,replace
import numpy as np
from .contact import Cloth
from .fabric import Weave,overrides
from .glands import Detail
from .physics import Physics


def sheet(n=81):
    # 縦糸は z 軸。x=0 平面上の一辺80 mmの正方形。端は閉じる。
    axis = np.linspace(-.04,.04,n)
    y,z = np.meshgrid(axis,axis)
    pos = np.column_stack([np.zeros(n*n),y.ravel(),z.ravel()])
    i = np.arange(n*n).reshape(n,n)[:-1,:-1].ravel()
    tri = np.vstack((np.stack((i,i+1,i+n),1),np.stack((i+n,i+1,i+n+1),1)))
    return pos,tri


def experiment(opt,weave,n=81,hz=40,seconds=8,dose_mg=2.):
    if not weave.capacity or not opt.wick:
        raise ValueError("布の保水容量と吸水・浸透を正にしてください")
    v,t = sheet(n)
    cloth = Cloth(v,t,weave.capacity,opt,replace(weave,warp=(0,0,1)))
    x,y = v[:,1:].T*1000
    # 標準偏差4 mmのスポット。一度だけ供給し、保持できなかった量を記録。
    spot = cloth.cap*np.exp(-(x*x+y*y)/32)
    cloth.kg[0] = np.minimum(cloth.cap,spot*(dose_mg*1.e-6/spot.sum()))
    initial = cloth.kg.sum()
    dry = 0.
    for k in range(seconds*hz+1):
        if k: dry += cloth.step(1/hz)
        layers = cloth.kg/cloth.cap
        residual = abs(initial-cloth.kg.sum()-dry)*1.e6
        if not np.isfinite(residual) or residual>1.e-8 or layers.max()>1+1.e-9 or layers.min()<-1.e-9:
            raise ArithmeticError("試験片の飽和度と収支を確認してください")
        inner,outer = cloth.kg.sum(1)*1.e6
        weight = cloth.kg.sum(0)/cloth.kg.sum()
        def sd(coord):
            return np.sqrt(weight@(coord-weight@coord)**2)
        row = dict(time_s=k/hz,inner_mg=inner,outer_mg=outer,dried_mg=dry*1.e6,
                   excess_mg=max(0.,dose_mg-initial*1.e6),error_mg=residual,
                   warp_sd_mm=sd(y),weft_sd_mm=sd(x),
                   inner_peak=layers[0].max(),outer_peak=layers[1].max())
        yield row,layers.reshape(2,n,n)


def chart(name,weave,opt,frames):
    from PIL import Image,ImageDraw
    from ..core.fonts import font
    from .diagnostic import palette
    from .report import INK,SOFT
    canvas = Image.new("RGB",(1580,1040),"#eff4f8")
    d = ImageDraw.Draw(canvas)
    def label(x,y,text,size=22,fill=INK,anchor="la"):
        d.text((x,y),text,font=font(size),fill=fill,anchor=anchor)
    d.rectangle((0,0,1580,96),fill=INK)
    label(44,19,"布の浸透と広がり   /   "+name[:24],36,"white")
    label(1532,36,"LidaHaloEngine     /     SWEAT",21,"#b6d3e6","ra")
    label(44,117,f"80 mm 角    縦糸は上下    厚さ {weave.thickness_mm:g} mm    "
          f"保水容量 {weave.capacity:g} g/m²    縦横比 {weave.ratio:g}    "
          f"浸透 {opt.wick:g}    拡散 {opt.diffusion:g}    乾燥 {opt.drying:g}",23)
    label(43,300,"内側",28)
    label(43,343,"肌側",21,SOFT)
    label(43,668,"外側",28)
    for i,(row,layers) in enumerate(frames):
        x = 148+i*352
        label(x+161,175,f"{row['time_s']:g} 秒",27,INK,"ma")
        for j,side in enumerate(("inner","outer")):
            y = 226+j*365
            colors = palette(np.sqrt(np.clip(layers[j].ravel()*10,0,1)))
            rgb = np.rint(255*(1.055*colors**(1/2.4)-.055)).astype("uint8")
            im = Image.fromarray(rgb.reshape(*layers[j].shape,3))
            canvas.paste(im.resize((322,322),Image.Resampling.BILINEAR),(x,y))
            label(x+161,y+325,f"{row[side+'_mg']:.3f} mg    最大 {row[side+'_peak']:.2%}",21,INK,"ma")
    for i,q in enumerate((0.,.001,.005,.01,.025,.05,.1)):
        c = palette(np.sqrt([q*10]))[0]
        rgb = tuple(np.rint(255*(1.055*c**(1/2.4)-.055)).astype(int))
        d.rectangle((44+112*i,980,80+112*i,1006),fill=rgb)
        label(88+112*i,980,f"{q:.1%}" if i!=6 else "≥10%",18)
    taken = frames[0][0]["inner_mg"]
    label(1532,977,f"初期吸水 {taken:.3f} mg    色は飽和度    絵作り用の数値試験",21,SOFT,"ra")
    return canvas


def run(settings,out,part=None):
    opt = Detail(**settings.get("detail",{}))
    law = Physics(**settings.get("physics",{}))
    if part:
        table = overrides(opt,settings.get("materials",{}))
        if part not in table: raise ValueError("materials の布の部品名を指定してください")
        opt,weave = table[part]
    else:
        weave = Weave(thickness_mm=opt.thickness_mm,ratio=opt.ratio)
    if weave.capacity is None: weave = replace(weave,capacity=law.fabric)
    records,frames = [],[]
    for row,layers in experiment(opt,weave):
        records.append(row)
        if row["time_s"] in (0,.5,2,8): frames.append((row,layers))
    picture = chart(part or "共通設定",weave,opt,frames)
    out.mkdir(parents=True,exist_ok=False)
    picture.save(out/"swatch.png")
    with (out/"swatch.csv").open("x",encoding="utf-8-sig",newline="") as file:
        writer = csv.DictWriter(file,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    meta = dict(part=part,detail=asdict(opt),weave=asdict(weave),dose_mg=2.,
                final=records[-1],error_mg=max(r["error_mg"] for r in records))
    for name,data in (("settings",settings),("summary",meta)):
        (out/(name+".json")).write_text(json.dumps(data,ensure_ascii=False,indent=2),"utf8")
    print(out/"swatch.png")
