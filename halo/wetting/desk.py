# Copyright (c) 2027 Lida
"""リアルタイム下見と、独立プロセスによる高精度の焼き込み。"""
from datetime import datetime
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import tkinter as tk
from tkinter import ttk,filedialog,messagebox
from PIL import Image,ImageTk
import numpy as np
from .cache import Replay
from .driven import Driven
from .runtime import MATERIALS,panel
from .view import View


def open_desk(args,scene,*,check=False):
    root = tk.Tk()
    root.title("LidaHaloEngine   /   濡れと界面")
    root.configure(bg="#12232d")
    tools = ttk.Frame(root,padding=18)
    tools.grid(row=0,column=0,sticky="ns")
    size = min(args.size,root.winfo_screenheight()-170,root.winfo_screenwidth()-420)
    screen = tk.Label(root,bg="#12232d",width=size,height=size,bd=0)
    screen.grid(row=0,column=1,sticky="nsew",padx=10,pady=10)
    title = tk.StringVar()
    status = tk.StringVar()
    note = tk.StringVar()
    ttk.Label(tools,text="濡れと界面",font=("",17,"bold")).pack(anchor="w")
    ttk.Label(tools,textvariable=title).pack(anchor="w",pady=(4,12))
    names = {"肌":"skin","ガラス":"glass","撥水面":"wax","金属":"metal"}
    from . import gpu
    from .calibrate import fit,names as labels
    path = getattr(args,"measurements",None)
    measured = getattr(args,"measured",None)
    names.update({f"実測 {label} ({k})":"@"+k for k,label in labels(path).items()})
    choice = ttk.Combobox(tools,values=list(names),state="readonly",width=29)
    choice.current(list(names.values()).index("@"+measured if measured else args.material))
    def selected():
        key = names[choice.get()]
        return (fit(key[1:],path,base=MATERIALS.get(key[1:])).law if key.startswith("@") else key)
    choice.pack(fill="x")
    device = ttk.Combobox(tools,values=["薄膜　自動選択","薄膜　CPU","薄膜　GPU 優先"],state="readonly")
    modes = ("auto","cpu","gpu")
    device.current(modes.index(gpu.status()["mode"]))
    device.pack(fill="x",pady=(4,0))
    device.bind("<<ComboboxSelected>>",lambda *_:gpu.configure(modes[device.current()]))
    def slider(label,initial,lo,hi):
        row = ttk.Frame(tools)
        row.pack(fill="x",pady=(10,1))
        value = tk.DoubleVar(value=initial)
        ttk.Label(row,text=label).pack(side="left")
        text = tk.StringVar()
        ttk.Label(row,textvariable=text).pack(side="right")
        value.trace_add("write",lambda *_:text.set(f"{value.get():.2f}"))
        value.set(initial)
        control = ttk.Scale(tools,from_=lo,to=hi,variable=value)
        control.pack(fill="x")
        return value,control
    tilt,t = slider("傾き °",args.tilt,-180,180)
    feed,g = slider("供給 mg/秒・点",args.feed,0,3)
    yaw,_ = slider("視点 °",args.yaw,-150,150)
    rate,_ = slider("再生倍率",1.,.05,2.)
    gain,_ = slider("滴の表示倍率",1.,.5,5.)
    position,seek = slider("再生コマ",0,0,1)
    running = tk.BooleanVar(value=True)
    ttk.Checkbutton(tools,text="再生",variable=running).pack(anchor="w",pady=5)
    seek.bind("<ButtonPress-1>",lambda e:running.set(False))
    reader,view,process = None,None,None
    clock = perf_counter()
    def change(new):
        nonlocal reader,scene,view,clock
        old = scene.reader if isinstance(scene,Driven) else reader
        if old and old is not new and old is not getattr(new,"reader",None): old.file.close()
        scene = new
        reader = scene if isinstance(scene,Replay) else None
        view = View(scene.tri,(size,size),capacity=64)
        seek.configure(to=max(1,reader.count-1) if reader else 1,
                       state="normal" if reader else "disabled")
        position.set(0.)
        for widget in (t,g,choice):
            widget.configure(state="disabled" if reader else ("readonly" if widget==choice else "normal"))
        title.set(f"焼き込み   /   {reader.count}コマ" if reader else "ライブ   /   40 × 60 mm")
        note.set((reader.credit or "") if reader else "下方向に重力を投影。傾き0°で水平。")
        key = names[choice.get()]
        if not reader and key.startswith("@"):
            law = selected()
            note.set(f"前進 {law.advancing:.2f}°　後退 {law.receding:.2f}°\n未測定の係数は初期値を使用")
        drive.configure(state="normal" if reader else "disabled")
        if isinstance(new,Driven):
            title.set("姿勢を再生・水をライブ計算")
            note.set(new.reader.credit or "先頭の付着滴と水膜を使用")
            choice.configure(state="disabled")
        clock = perf_counter()
    def simulate():
        if not reader: return
        try:
            change(Driven(reader,selected(),"live"))
            tilt.set(0.)
        except ValueError as e:
            messagebox.showerror("水の再計算",str(e))
    def reset(*_):
        change(panel(selected(),"live",args.count,args.seed))
    choice.bind("<<ComboboxSelected>>",reset)
    def load(path=None):
        path = path or filedialog.askopenfilename(filetypes=[("水分キャッシュ","*.hwc"),("すべて","*")])
        if not path: return
        try:
            new = Replay(path)
            try: new[0]
            except Exception:
                new.file.close()
                raise
            change(new)
        except Exception as err: messagebox.showerror("読込",str(err))
    def bake():
        nonlocal process
        dest = Path("work/Wetting")/datetime.now().strftime("%Y%m%d-%H%M%S-%f.hwc")
        dest.parent.mkdir(parents=True,exist_ok=True)
        cmd = [sys.executable,"-X","utf8","-m","halo.wetting","--bake",str(dest),"--quality","bake",
               "--wet-device",modes[device.current()],"--feed",str(feed.get()),"--tilt",str(tilt.get()),
               "--count",str(args.count),"--seed",str(args.seed),"--seconds",str(args.seconds),
               "--fps",str(args.fps)]
        key = names[choice.get()]
        cmd += ["--measured",key[1:]] if key.startswith("@") else ["--material",key]
        if path and key.startswith("@"): cmd += ["--measurements",str(path)]
        process = subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                   creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        button.state(["disabled"])
        note.set("高精度で計算中…")
        def poll():
            if process.poll() is None: return root.after(200,poll)
            button.state(["!disabled"])
            info = process.communicate()[0].decode("utf8","replace")
            if process.returncode: note.set(info[-180:])
            else:
                load(dest)
                note.set(str(dest))
        poll()
    ttk.Button(tools,text="試験片に戻す・初期化",command=reset).pack(fill="x",pady=3)
    button = ttk.Button(tools,text=f"試験片を初期状態から {args.seconds:g} 秒焼く",command=bake)
    button.pack(fill="x",pady=3)
    ttk.Button(tools,text="焼き込みを開く",command=load).pack(fill="x",pady=3)
    drive = ttk.Button(tools,text="記録の姿勢で水を再計算",command=simulate)
    drive.pack(fill="x",pady=3)
    ttk.Label(tools,textvariable=status).pack(anchor="w",pady=7)
    ttk.Label(tools,textvariable=note,wraplength=246).pack(anchor="w")
    change(scene)
    def tick():
        nonlocal clock
        now = perf_counter()
        dt = min(.10,now-clock)*rate.get() if running.get() else 0.
        clock = now
        if reader:
            i = (position.get()+dt*(args.play_fps or (30 if reader.fps>240 else reader.fps)))%reader.count
            position.set(i)
            frame = reader[int(i)]
        else:
            angle = np.radians(tilt.get())
            frame = scene.advance(dt,source=feed.get()*1.e-6,acceleration=(0.,-9.81*np.sin(angle),-9.81*np.cos(angle)))
        image = view.draw(frame,yaw.get(),gain.get())
        screen.image = ImageTk.PhotoImage(Image.fromarray(image))
        screen.configure(image=screen.image)
        elapsed = (perf_counter()-now)*1000
        status.set(f"滴 {frame.mass.sum()*1e6:.2f} mg　膜 {frame.film.sum()*1e6:.2f} mg\n"
                   f"更新・描画 {elapsed:.1f} ms　上限64滴\n"
                   f"薄膜累計 GPU {gpu.status()['used']}回　CPU {gpu.status()['cpu']}回")
        if not check: root.after(max(1,int(16-elapsed)),tick)
    if check: root.withdraw()
    try:
        tick()
        if check: root.update_idletasks()
        else: root.mainloop()
    finally:
        if reader: reader.file.close()
        if isinstance(scene,Driven): scene.reader.file.close()
        if check: root.destroy()
