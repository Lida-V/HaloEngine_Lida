# Copyright (c) 2027 Lida
"""保存した両眼の膜厚分布・涙道の残量・手への移動を同じ時間軸で読む。"""
from pathlib import Path
import csv
import numpy as np
from PIL import Image,ImageDraw
from ..core.fonts import font


def chart(folder,credit=None):
    out = Path(folder)
    h = np.load(out/"cornea_um.npy",mmap_mode="r")
    with np.load(out/"ocular.npz") as grid:
        mask = grid["mask"]
    with (out/"surface.csv").open(encoding="utf-8-sig") as source:
        rows = list(csv.DictReader(source))
    if len(rows)!=len(h): raise ValueError("角膜と動画のコマ数が一致しません")
    def values(key):
        return np.array([float(row[key]) for row in rows])
    t = values("time_s")
    closure = np.maximum(values("tear_left_blink"),values("tear_right_blink"))
    peak = int(np.argmax(closure))
    marks = np.unique([0,peak,len(t)-1] if peak else [0,len(t)//2,len(t)-1])
    bg,fg,hint = "#0d1928","#edf5fc","#9ebcd3"
    im = Image.new("RGB",(1240,790),bg)
    draw = ImageDraw.Draw(im)
    def label(x,y,s,size=20,color=fg,anchor="lm"):
        draw.text((x,y),s,fill=color,font=font(size),anchor=anchor)
    label(46,52,"角膜の涙液膜と水の移動",34)
    label(1190,52,"本人の左右   /   "+str(len(t))+" コマ",20,hint,"rm")
    draw.line((44,92,1196,92),"#384757")
    low = min(3.4,float(h[marks].min(where=mask,initial=4.)))
    high = max(4.1,float(h[marks].max()))
    palette = np.array([[71,64,151],[35,135,176],[62,198,195],[244,235,159]])
    def color(x):
        return np.stack([np.interp(x,np.linspace(low,high,len(c)),c) for c in palette.T],-1).astype("uint8")
    for j,i in enumerate(marks):
        x = 156+j*193
        label(x+79,131,f"{t[i]:.2f} 秒",21,anchor="mm")
        for k,side in enumerate(("left","right")):
            y = 157+227*k
            if not j: label(51,y+80,("左目","右目")[k],24)
            rgb = color(h[i,k])
            rgb[~mask] = (13,25,40)
            im.paste(Image.fromarray(rgb).resize((158,158),Image.Resampling.NEAREST),(x,y))
            mean = float(rows[i]["ocular_"+side+"_mean_um"])
            label(x+79,y+184,f"平均 {mean:.2f} µm",18,hint,"mm")
    bar = color(np.linspace(low,high,542)[None])
    im.paste(Image.fromarray(bar).resize((542,14)),(156,626))
    label(156,665,f"薄い    {low:.2f} µm",18,hint)
    label(698,665,f"{high:.2f} µm    厚い",18,hint,"rm")
    for j,(title,cols,colors) in enumerate([
            ("涙道内の水量",["左","右"],["#56d9d0","#ad98ff"]),
            ("手へ移った累計",["滴から","膜から"],["#ffca74","#58c5ff"])]):
        y = 139+288*j
        label(763,y,title,23)
        for k,c in enumerate(colors):
            label(1050+74*k,y,cols[k],17,c)
        if j==0:
            data = [sum(values("ocular_"+side+"_"+name+"_mg") for name in ("canaliculi","sac","duct"))
                    for side in ("left","right")]
        else: data = [values("tear_wipe_"+src+"_mg") for src in ("drop","film")]
        top = max(.01,np.max(data)*1.1)
        for frac in (0.,.5,1.):
            z = y+205-154*frac
            draw.line((831,z,1185,z),"#304658")
            label(818,z,f"{top*frac:.2f}",16,hint,"rm")
        label(816,y+84,"mg",15,hint,"rm")
        for line,c in zip(data,colors):
            pts = list(zip(831+354*t/max(1.e-6,t[-1]),y+205-154*line/top))
            if len(pts)>1: draw.line(pts,c,width=4)
            x1,y1 = pts[-1]
            draw.ellipse((x1-4,y1-4,x1+4,y1+4),fill=c)
        label(831,y+230,"0 秒",16,hint)
        label(1185,y+230,f"{t[-1]:.2f} 秒",16,hint,"rm")
    draw.line((44,705,1196,705),"#384757")
    label(46,745,"膜厚はまぶたの下も含む球冠全域。涙道内の値は初期状態からの追加量。",18,hint)
    if not credit and (out/"CREDITS.txt").exists():
        credit = (out/"CREDITS.txt").read_text(encoding="utf-8-sig").strip()
    label(1194,745,credit or "LidaHaloEngine",17,hint,"rm")
    im.save(out/"ocular.png")
    if not (out/"lipid_nm.npy").exists(): return

    # 左右と各コマの間で色尺度を固定し、極端な局所値は目盛の端で飽和表示。
    im = Image.new("RGB",(1240,820),bg)
    draw = ImageDraw.Draw(im)
    label(44,50,"脂質層と浸透圧濃度",34)
    label(1190,50,"左右の順は本人基準   /   色は各段で共通",19,hint,"rm")
    draw.line((44,90,1196,90),"#384757")
    indices = np.array([0,peak,len(t)-1])
    for j,i in enumerate(indices):
        label(325+344*j,125,f"{t[i]:.2f} 秒",21,anchor="mm")
        for k in range(2):
            label(245+344*j+160*k,161,("左目","右目")[k],16,hint,"mm")
    for j,(key,title,units) in enumerate([("lipid_nm","脂質厚","nm"),("osmolarity_mOsm_L","濃度","mOsm/L")]):
        data = np.load(out/(key+".npy"),mmap_mode="r")[indices]
        sample = data[:,:,mask]
        low,high = np.percentile(sample,[.2,99.8])
        if high-low<.1: low,high = max(0.,low-.05),high+.05
        y = 183+226*j
        label(45,y+25,title,22)
        label(45,y+58,units,17,hint)
        for a in range(3):
            for k in range(2):
                rgb = color(data[a,k])
                rgb[~mask] = (13,25,40)
                x = 176+344*a+160*k
                im.paste(Image.fromarray(rgb).resize((138,138),Image.Resampling.NEAREST),(x,y))
        im.paste(Image.fromarray(color(np.linspace(low,high,515)[None])).resize((515,12)),(408,y+166))
        label(395,y+172,f"≤ {low:.2f}",17,hint,"rm")
        label(936,y+172,f"≥ {high:.2f}",17,hint)
    draw.line((44,627,1196,627),"#384757")
    for k,side in enumerate(("left","right")):
        pre = "ocular_"+side+"_"
        osm,back = [float(rows[-1][pre+key+"_mg"]) for key in ("osmotic","returned")]
        label(45,676+k*41,("左目","右目")[k],21)
        label(175,676+k*41,f"上皮からの正味の移動    {osm:+.5f} mg",19,"#56d9d0")
        label(685,676+k*41,f"涙点から戻った累計    {back:.5f} mg",19,"#ffca74")
    label(45,779,"角膜の球冠上で計算。逆流の累計は循環した水を含む。",18,hint)
    label(1190,779,credit or "LidaHaloEngine",17,hint,"rm")
    im.save(out/"ocular_surface.png")


if __name__=="__main__":
    import sys
    for folder in sys.argv[1:]: chart(folder)
