# Copyright (c) 2027 Lida
"""人物の同じ画角で膜厚・布・毛束の飽和度を確認する。通常の動画とは別の一枚。"""
from pathlib import Path
import numpy as np
from ..core.geom import Part,Material,normals
from ..core.fonts import font
from .contact import pose,Cloth
from .filmflow import area_of

COLORS = np.array([[.025,.048,.11],[.045,.33,.62],[.08,.76,.70],[.96,.73,.17],[.93,.18,.075]])


def palette(x):
    return np.stack([np.interp(x,np.linspace(0,1,len(c)),c) for c in COLORS.T],axis=1)


def capture(layer,f,index):
    R = layer.s.R
    objects = layer.contact.geometry(R,R._shade_pose)
    v = layer.drops.last
    drops = layer.drops
    thickness = drops.film.thickness
    area = area_of(v[drops.tri])
    def gather(values):
        return np.bincount(drops.tri.ravel(),np.repeat(values,3),len(v))
    depth = gather(thickness*area)/np.maximum(1.e-18,gather(area))
    positions,inner,outer,triangles = [],[],[],[]
    offset = 0
    def mesh(x,t,values,external=None):
        nonlocal offset
        if not len(t): return
        inner.append(palette(np.clip(values,0,1)))
        outer.append(inner[-1] if external is None else palette(np.clip(external,0,1)))
        positions.append(x+.00009*normals(x,t))
        triangles.append(t+offset)
        offset += len(x)
    mesh(v,drops.tri,depth/28.e-6)
    for part,model,a,p,A in objects:
        if isinstance(model,Cloth):
            saturation = model.kg/np.maximum(model.cap,1.e-20)
            mesh(p,model.tri,*saturation)
        else:
            q,_ = pose(a,R._shade_pose,slice(None))
            faces = np.array([m.role=="hair" and m.visible for m in part.mats])[part.mat]
            value = model.kg/np.maximum(model.cap,1.e-20)
            mesh(q+model.shift[model.inv],part.T[faces],value[model.inv])
    return (f,index,layer.stats.copy(),np.vstack(positions),np.vstack(triangles),
            (np.vstack(inner),np.vstack(outer)))


def picture(layer,f,vertices,triangles,colors):
    s = layer.s
    R = s.R
    name = "sweat.diagnostic"
    mat = Material("Saturation",(1.,1.,1.),role="flat",vcol=True,ink=0.,shadow=False,double=True)
    item = Part(name,vertices,triangles,[mat])
    item.col = colors
    R.show(name,False)
    try:
        if name in R.mesh: R.mesh[name][1]["c"][:,:3] = item.col
        R.add(item,skip_weld=True)
        R.show(name,True)
        return s.draw(layer.plan,f)
    finally:
        R.show(name,False)


def save(layer,snapshot,folder,credit):
    f,index,stats,vertices,triangles,colors = snapshot
    from PIL import Image,ImageDraw
    R = layer.s.R
    visible = {name:not R._mesh_cache[name].get("hidden",False)
               for name in R.mesh if name.startswith("sweat.") and name!="sweat.diagnostic"}
    try:
        for name in visible: R.show(name,False)
        size = layer.plan.size
        width = max(960,min(size[0],1440))
        height = round(width*size[1]/size[0])
        sheet = Image.new("RGB",(2*width,110+height+102),"#11243b")
        d = ImageDraw.Draw(sheet)
        d.text((36,12),"水分分布",font=font(32),fill="white")
        d.text((2*width-38,20),f"コマ {index}     /     {credit or 'LidaHaloEngine'}",font=font(22),fill="white",anchor="ra")
        for k,text in enumerate(("衣服の内側","衣服の外側")):
            mass = stats["outer_g" if k else "inner_g"]
            d.text((36+width*k,60),f"{text}     {mass:.3f} g",font=font(24),fill="#b7ddfa")
            d.text((width*(k+1)-34,60),f"毛髪   {stats['locks_g']:.3f} g",
                   font=font(22),fill="#b7ddfa",anchor="ra")
            frame = Image.fromarray(picture(layer,f,vertices,triangles,colors[k]))
            sheet.paste(frame.resize((width,height),Image.Resampling.LANCZOS),(width*k,110))
        y = 110+height
        # 凡例は線形RGBをsRGBに直した目安。映像の露出・色処理によって見え方が変わる。
        c = palette(np.linspace(0,1,540))
        grad = np.rint(255*(1.055*c**(1/2.4)-.055)).astype("uint8")
        sheet.paste(Image.fromarray(np.repeat(grad[None],20,0)),(36,y+20))
        for dx,txt in ((0,"0"),(270,"50%"),(530,"100%")):
            d.text((36+dx,y+46),txt,font=font(18),anchor="ma",fill="#e0eefd")
        d.text((650,y+28),"布と毛髪は保水容量に対する割合。肌は膜厚 28 µm で上限。大きな滴は除外。",
               font=font(23),fill="white")
        sheet.save(Path(folder)/f"wetness_{index}.png")
    finally:
        for name,on in visible.items(): R.show(name,on)
