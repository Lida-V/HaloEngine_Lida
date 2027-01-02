# Copyright (c) 2027 Lida
"""同じコマの映像と水分台帳を照合する。解析時にシミュレーションを再実行しない。"""
import csv
import json
from functools import lru_cache
from pathlib import Path
import numpy as np
from ..core.fonts import font

INK,SOFT = "#14293f","#546b83"
BLUE,SKY,ORANGE,GREEN = "#2068cb","#148995","#c46129","#508032"


class Ledger:
    def __init__(self,folder):
        self.folder = Path(folder)
        with (self.folder/"surface.csv").open(encoding="utf-8-sig",newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows: raise ValueError("描画したコマがありません")
        self.a = {k:np.array([float(row[k]) for row in rows]) for k in rows[0]}
        self.meta = json.loads((self.folder/"summary.json").read_text("utf8"))
        if len(rows)!=self.meta["frames"]: raise ValueError("動画とCSVのコマ数を確認してください")
        self.count = len(rows)
        a = self.a
        a["film_beads"] = a["film_g"]+a["beads_g"]
        a["fabric"] = a["inner_g"]+a["outer_g"]
        self.error = abs(a["source_g"]+a["preload_g"]-a["film_beads"]-a["fabric"]-
                         a["locks_g"]-a["removed_g"]-a["dried_g"]-a["departed_g"])
        self.end = float(a["time_s"][-1])
        self.pores = {}
        if (self.folder/"pores.csv").is_file():
            with (self.folder/"pores.csv").open(encoding="utf-8-sig",newline="") as f:
                for row in csv.DictReader(f):
                    k = int(row["id"])
                    item = self.pores.setdefault(k,dict(region=row["region"],face=int(row["face"]),
                        rows=[]))
                    item["rows"].append([1.e6*float(row[key]) for key in
                                         ("rate_g_s","secreted_g","held_g","released_g")])
            for item in self.pores.values():
                if len(item["rows"])!=self.count: raise ValueError("汗腺記録のコマ数が合いません")
                rate,total,held,emitted = np.array(item.pop("rows")).T
                burst = np.diff(emitted,prepend=0)/np.maximum(1.e-10,np.diff(a["time_s"],prepend=0))
                item.update(rate=rate,total=total,held=held,emitted=emitted,burst=burst)

    @lru_cache(maxsize=1)
    def sheet(self,pore=None):
        from PIL import Image,ImageDraw
        im = Image.new("RGB",(1440,960),"#eff4f8")
        d = ImageDraw.Draw(im)
        d.rectangle((0,0,1440,99),fill=INK)
        title = "涙と水分の移動" if "tear_left_pool_mg" in self.a else "発汗と水分の移動"
        d.text((42,21),title,font=font(37),fill="white")
        d.text((1396,37),"LidaHaloEngine     /     SWEAT     04",font=font(21),fill="#b6d3e6",anchor="ra")
        heading = "映像の経過時間に沿った描画用の水量" if pore is None else (
            f"汗腺 {pore}    /    {self.pores[pore]['region']}    /    三角面 {self.pores[pore]['face']}")
        d.text((45,117),heading,font=font(23),fill=INK)
        d.text((1396,119),f"全 {self.count:,} コマ     最大収支誤差  {self.error.max():.2e} g",
               font=font(20),fill=SOFT,anchor="ra")
        a = self.a
        plots = [
            ("肌と付着先  /  g",[("肌の膜と滴","film_beads",BLUE),("布の合計","fabric",SKY),
                               ("髪","locks_g",ORANGE)]),
            ("衣服  /  g",[("内層","inner_g",BLUE),("外層","outer_g",ORANGE)]),
            ("活動している汗腺  /  個",[("活動中","active",GREEN)]),
            ("付着  /  箇所",[("髪と肌","skin_links",SKY),("毛束同士","hair_links",ORANGE)])]
        if "floor_g" in a:
            plots[2] = ("床への着水  /  g",[("水たまり","pool_g",BLUE),("飛沫","splash_g",SKY),
                                         ("吸収","soaked_g",ORANGE)])
        if "tear_left_pool_mg" in a:
            plots[1] = ("下まぶたの涙  /  mg",[("左","tear_left_pool_mg",BLUE),("右","tear_right_pool_mg",ORANGE)])
            plots[2] = ("目からあふれた累積量  /  mg",[("左","tear_left_sent_mg",BLUE),("右","tear_right_sent_mg",ORANGE)])
        if pore is not None:
            a = {**a,**self.pores[pore]}
            plots = [
                ("分泌速度  /  µg毎秒",[("腺から","rate",BLUE)]),
                ("表面への放出速度  /  µg毎秒",[("放出","burst",ORANGE)]),
                ("一時保持量  /  µg",[("保持","held",SKY)]),
                ("積算量  /  µg",[("分泌","total",BLUE),("放出","emitted",ORANGE)])]
        self.panels = []
        for j,(title,lines) in enumerate(plots):
            x,y = 40+690*(j%2),175+315*(j//2)
            d.rounded_rectangle((x,y,x+670,y+294),radius=16,fill="white")
            d.text((x+24,y+15),title,font=font(22),fill=INK)
            L,R,U,B = x+110,x+635,y+65,y+217
            top = max(float(a[key].max()) for _,key,_ in lines)
            top = 1. if not top else top*1.05
            for fraction in (0,.5,1):
                yy = B-(B-U)*fraction
                d.line((L,yy,R,yy),fill="#d5e1ed",width=1)
                number = top*fraction
                label = f"{number:,.0f}" if top>=100 else (f"{number:.4f}" if top<.05 else f"{number:.2f}")
                d.text((L-9,yy),label,font=font(16,False),fill=SOFT,anchor="rm")
            for fraction in ((0,.25,.5,.75,1) if self.end else (0,)):
                xx = L+(R-L)*fraction
                d.text((xx,B+4),f"{self.end*fraction:.2f}s",font=font(15,False),fill=SOFT,anchor="ma")
            for name,key,color in lines:
                points = [(L+(R-L)*t/max(1.e-8,self.end),B-(B-U)*v/top)
                          for t,v in zip(a["time_s"],a[key])]
                if len(points)>1: d.line(points,fill=color,width=3,joint="curve")
            self.panels.append((x,y,L,R,U,B,top,lines))
        d.line((42,880,1398,880),fill="#cbdbe7",width=2)
        credit = self.meta.get("credit") or "LidaHaloEngine"
        d.text((1396,903),credit,font=font(19),fill=SOFT,anchor="ra")
        d.text((44,904),"熱計算の部位別総量は regions.csv に記録。グラフは対象メッシュに配分し、演出を反映した値。",
               font=font(17,False),fill=SOFT)
        return im

    def chart(self,index,pore=None):
        from PIL import ImageDraw
        im = self.sheet(pore).copy()
        d = ImageDraw.Draw(im)
        a = self.a
        if pore is not None: a = {**a,**self.pores[pore]}
        t = a["time_s"][index]
        for x,y,L,R,U,B,top,lines in self.panels:
            xx = L+(R-L)*t/max(1.e-8,self.end)
            d.line((xx,U,xx,B),fill=INK,width=2)
            for i,(name,key,color) in enumerate(lines):
                value = a[key][index]
                yy = B-(B-U)*value/top
                d.ellipse((xx-6,yy-6,xx+6,yy+6),fill=color,outline="white",width=2)
                number = f"{value:,.0f}" if key in ("active","skin_links","hair_links") else f"{value:.3f}"
                d.text((x+25+205*i,y+251),name+"   "+number,font=font(18),fill=color)
        row = [f"映像 {t:.2f} 秒",f"熱計算 {a['thermal_s'][index]/60:.2f} 分",
               f"流体 {int(a['free_drops'][index])} 滴",f"粒子 {int(a['particles'][index]):,} 個",
               f"毛束の最大移動 {a['shift_mm'][index]:.2f} mm"]
        d.text((46,822),"     /     ".join(row),font=font(22),fill=INK)
        if "floor_hits" in a:
            d.text((46,850),f"着水 {a['floor_hits'][index]:.0f} 回    /    床に届いた累計 {a['floor_g'][index]:.4f} g",
                   font=font(22),fill=INK)
        return im

    def show(self,parent=None):
        import tkinter as tk
        from tkinter import ttk
        from PIL import Image,ImageTk
        root = tk.Toplevel(parent) if parent else tk.Tk()
        root.title("発汗　映像と水量の照合")
        width = min(1450,int(root.winfo_screenwidth()*.91),int(root.winfo_screenheight()*1.8))
        side = int(width*.39)
        graph = ttk.Label(root)
        graph.grid(row=0,column=1)
        picture = ttk.Label(root)
        picture.grid(row=0,column=0)
        cap = None
        if self.count>1:
            import cv2
            cap = cv2.VideoCapture(str(self.folder/"sweat.mp4"))
        ids = [None,*self.pores]
        mode = ttk.Combobox(root,values=["全体の水分移動"]+
            [f"汗腺 {i}  /  {self.pores[i]['region']}" for i in ids[1:]],state="readonly")
        mode.current(0)
        mode.grid(row=1,column=0,padx=14,sticky="ew")
        def draw(value):
            idx = int(float(value))
            chart = self.chart(idx,ids[mode.current()])
            chart.thumbnail((width-side,width))
            graph.image = ImageTk.PhotoImage(chart)
            graph.configure(image=graph.image)
            if cap is None:
                with Image.open(self.folder/"preview.png") as image: shot = image.convert("RGB")
            else:
                cap.set(cv2.CAP_PROP_POS_FRAMES,idx)
                ok,frame = cap.read()
                if not ok:
                    picture.configure(text="コマを読めません",image="")
                    return
                shot = Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
            shot.thumbnail((side,side))
            picture.image = ImageTk.PhotoImage(shot)
            picture.configure(image=picture.image,text="")
        slide = tk.Scale(root,from_=0,to=self.count-1,orient="horizontal",command=draw,label="コマ番号")
        slide.grid(row=1,column=1,sticky="ew",padx=14,pady=10)
        mode.bind("<<ComboboxSelected>>",lambda _event: draw(slide.get()))
        def close():
            if cap is not None: cap.release()
            root.destroy()
        root.protocol("WM_DELETE_WINDOW",close)
        draw(0)
        if parent is None: root.mainloop()
        return root


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("--save",type=Path,help="グラフを新しいPNGに書き出す")
    parser.add_argument("--frame",type=int,default=-1)
    parser.add_argument("--pore",type=int,help="グラフに保存する汗腺のID")
    args = parser.parse_args()
    ledger = Ledger(args.folder)
    if args.save:
        if args.pore is not None and args.pore not in ledger.pores: parser.error("pores.csv のIDを指定してください")
        with args.save.open("xb") as f: ledger.chart(args.frame,args.pore).save(f,"PNG")
    else: ledger.show()
