# Copyright (c) 2027 Lida
"""制作計算と下見は別プロセスで実行し、画面を止めない。"""
import json
from pathlib import Path
import subprocess
import tempfile
import sys
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from datetime import datetime
from . import Climate, PARTS
from .art import Art
from .physics import Physics
from .__main__ import PRESETS


def open_desk(project=None, *, check=False):
    from PIL import Image, ImageTk
    root = tk.Tk()
    root.title("LidaHaloEngine   /   発汗シミュレーター")
    root.configure(bg="#edf2f6")
    left = ttk.Frame(root,padding=18)
    left.grid(row=0,column=0,sticky="ns")
    right = ttk.Frame(root,padding=18)
    right.grid(row=0,column=1,sticky="nsew")
    root.columnconfigure(1,weight=1)
    root.rowconfigure(0,weight=1)
    path = tk.StringVar(value=project or "projects/lida")
    ttk.Label(left,text="発汗と水滴",font=("",16,"bold")).grid(row=0,columnspan=3,sticky="w")
    ttk.Entry(left,textvariable=path,width=30).grid(row=1,columnspan=2,sticky="ew",pady=8)
    def choose():
        folder = filedialog.askdirectory()
        if folder: path.set(folder)
    ttk.Button(left,text="作品",command=choose,width=6).grid(row=1,column=2)
    names = {"運動":"run","安静":"rest","緊張":"stress","辛味":"spicy"}
    preset = ttk.Combobox(left,values=list(names),state="readonly")
    preset.grid(row=2,columnspan=3,sticky="ew",pady=5)
    fields,areas = {},{}
    tabs = ttk.Notebook(left)
    tabs.grid(row=3,columnspan=3,sticky="ew",pady=5)
    def controls(title,items,group):
        box = ttk.Frame(tabs,padding=9)
        tabs.add(box,text=title)
        for i,(key,label,lo,hi) in enumerate(items):
            v = group[key] = tk.DoubleVar()
            ttk.Label(box,text=label).grid(row=i,column=0,sticky="w",pady=5)
            ttk.Scale(box,from_=lo,to=hi,length=136,variable=v,
                      command=lambda x,v=v:v.set(round(float(x),2))).grid(row=i,column=1,padx=7)
            ttk.Entry(box,width=7,textvariable=v).grid(row=i,column=2)
        return box
    controls("発汗",[
        ("air","気温 °C",5,42),("rh","湿度 %",0,100),("wind","風速 m/s",.05,8),
        ("par","活動倍率 PAR",1,6),("clo","着衣 clo",0,2),("minutes","経過 分",1,120),
        ("stress","緊張",0,1),("taste","辛味",0,1),("manual","加算 g/m²/h",0,2000)],fields)
    controls("物理",[
        ("advancing","前進接触角 °",30,125),("receding","後退接触角 °",10,115),
        ("retention","保持係数",.05,2),("drag","粘性抵抗係数",40,2000),
        ("fabric","布の吸水係数",0,300),("cooling","蒸発補正",0,1),
        ("step","熱計算の刻み 秒",.5,10)],fields)
    controls("演出",[
        ("amount","汗量倍率",0,4),("minimum","最低濡れ量",0,1),
        ("flow","流速倍率",0,3),("shine","反射・集光",0,3),("lens","屈折の変位",0,2),
        ("style","写実 → アニメ",0,1),("gain","粒径倍率",0,5),
        ("framing","顔の画面比",.12,1.2),("yaw","カメラ角度",-90,90)],fields)
    regional = ttk.Frame(tabs,padding=8)
    tabs.add(regional,text="部位")
    ttk.Label(regional,text="表示倍率  0 で隠す ／ 1 が基準 ／ 最大 4").grid(row=0,columnspan=4)
    for i,(key,name) in enumerate(zip(PARTS,"頭 首 胸 背中 骨盤 左肩 左腕 左手 右肩 右腕 右手 左太腿 左すね 左足 右太腿 右すね 右足".split(),strict=True)):
        col,row = 2*(i//9),1+i%9
        areas[key] = tk.DoubleVar(value=1.)
        ttk.Label(regional,text=name).grid(row=row,column=col,padx=6,pady=5,sticky="w")
        ttk.Spinbox(regional,from_=0,to=4,increment=.1,width=6,textvariable=areas[key]).grid(row=row,column=col+1)
    def select(event=None):
        data = PRESETS[names[preset.get()]]
        for k,v in vars(Climate(**data["climate"])).items(): fields[k].set(v)
        fields["minutes"].set(data.get("phases",[{"seconds":900}])[0]["seconds"]/60)
    preset.current(0)
    preset.bind("<<ComboboxSelected>>",select)
    select()
    def reset():
        for k,v in dict(**vars(Art()),**vars(Physics()),yaw=14,framing=.7).items():
            if k in fields: fields[k].set(v)
        for v in areas.values(): v.set(1.)
    reset()
    ttk.Button(left,text="物理・演出・部位を初期値に戻す",command=reset).grid(row=14,columnspan=3,sticky="ew")
    icon = tk.BooleanVar()
    ttk.Checkbutton(left,text="漫画の汗記号も表示",variable=icon).grid(row=15,columnspan=3,sticky="w",pady=6)
    info = tk.StringVar(value="作品を選び、静止画か動画を作成してください")
    ttk.Label(right,textvariable=info,wraplength=490).pack(anchor="w",pady=6)
    preview = tk.Label(right,bg="#172736",fg="#d2edf6",text="3D プレビュー")
    preview.pack(fill="both",expand=True)
    output = tk.StringVar()
    ttk.Entry(right,width=63,textvariable=output,state="readonly").pack(fill="x",pady=6)
    actions = []
    def start(mode):
        out = Path("work/Sweat")/datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        cmd = [sys.executable,"-X","utf8","-m","halo","sweat"]
        if mode: cmd += [path.get()]
        if mode==2: cmd += ["--video"]
        if mode and icon.get(): cmd += ["--symbol"]
        try:
            for key,v in fields.items(): cmd.extend(["--"+key,str(v.get())])
            for key,v in areas.items():
                if v.get()!=1.: cmd.extend(["--region",f"{key}={v.get()}"])
        except tk.TclError:
            return messagebox.showerror("入力","数値を確認してください")
        cmd.extend(["--out",str(out)])
        log = tempfile.TemporaryFile()
        proc = subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,
                                 creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        info.set("計算中…")
        for button in actions: button.state(["disabled"])
        def poll():
            if proc.poll() is None: return root.after(200,poll)
            for button in actions: button.state(["!disabled"])
            log.seek(0)
            text = log.read().decode("utf8","replace")
            log.close()
            if proc.returncode:
                info.set("設定を確認してください")
                return messagebox.showerror("発汗",text[-800:])
            data = json.loads((out/"summary.json").read_text("utf8"))
            info.set("分泌 {:.2f} g　演出 {:.2f} g　蒸発 {:.2f} g\n肌 {:.2f} g　布 {:.2f} g　流下 {:.2f} g".format(
                *(data[k+"_g"] for k in ("thermal","directed","evaporated","skin","fabric","runoff"))))
            output.set(str(out.resolve()))
            if mode:
                with Image.open(out/(f"frame_{data['frames']//2}.png" if mode==2 else "preview.png")) as im:
                    im.thumbnail((480,480))
                    preview.photo = ImageTk.PhotoImage(im)
                preview.configure(image=preview.photo)
            else: preview.configure(image="",text="計算完了　regions.csv に17部位を保存しました")
        poll()
    for mode,label in enumerate(["計算のみ","静止画","動画 3秒"]):
        button = ttk.Button(left,text=label,command=lambda i=mode:start(i))
        button.grid(row=16,column=mode,sticky="ew",pady=6)
        actions.append(button)
    if check:
        root.withdraw()
        root.update_idletasks()
        root.destroy()
    else:
        root.mainloop()
