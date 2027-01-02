"""ベイクと試写の操作。計算はCLIと同じ子プロセスで実行。"""
import os
from pathlib import Path
from queue import Queue, Empty
import subprocess
import sys
import threading


def open_desk(root):
    import tkinter as tk
    from tkinter import ttk, filedialog
    root.title("LidaHaloEngine   /   河川 FLIP")
    root.geometry("780x510")
    root.minsize(680,420)
    panel = ttk.Frame(root,padding=18)
    panel.pack(fill="both",expand=True)
    panel.columnconfigure(1,weight=1)
    panel.rowconfigure(5,weight=1)
    path = tk.StringVar()
    fps = tk.StringVar(value="24")
    look = tk.StringVar(value="real")
    status = tk.StringVar(value="既存カットを選ぶか、見本の新しい保存先を入力してください。")
    ttk.Label(panel,text="河川の計算と試写",font=("TkDefaultFont",16)).grid(row=0,column=0,columnspan=3,sticky="w",pady=8)
    ttk.Label(panel,text="カット").grid(row=1,column=0,padx=(0,12))
    ttk.Entry(panel,textvariable=path).grid(row=1,column=1,sticky="ew")

    def browse():
        selected = filedialog.askdirectory(parent=root)
        if selected:
            path.set(selected)
    ttk.Button(panel,text="選択",command=browse).grid(row=1,column=2,padx=4)
    controls = ttk.Frame(panel)
    controls.grid(row=2,column=0,columnspan=3,sticky="w",pady=12)
    for label,var,values in [("描画",look,("real","toon","clay")),("動画 fps",fps,(24,30,60))]:
        ttk.Label(controls,text=label).pack(side="left")
        ttk.Combobox(controls,textvariable=var,state="readonly",values=values,width=9).pack(side="left",padx=8)
    actions = ttk.Frame(panel)
    actions.grid(row=3,column=0,columnspan=3,sticky="w")
    ttk.Label(panel,textvariable=status,wraplength=620).grid(row=4,column=0,columnspan=3,sticky="w",pady=10)
    log = tk.Text(panel,wrap="word",width=50,height=10,bg="#132936",fg="#def5fb",padx=10,pady=10)
    log.grid(row=5,column=0,columnspan=3,sticky="nsew")
    events = Queue()
    buttons = []

    def run(cmd):
        try:
            with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                  env=dict(os.environ,PYTHONUTF8="1"),text=True,
                                  encoding="utf8",errors="replace") as proc:
                for line in proc.stdout:
                    events.put(line)
                events.put(proc.wait())
        except OSError as exc:
            events.put(str(exc))
            events.put(1)

    def poll():
        try:
            while True:
                item = events.get_nowait()
                if isinstance(item,int):
                    status.set("完了" if item==0 else "実行できませんでした。下の記録を確認してください。")
                    for b in buttons:
                        b.configure(state="normal")
                    return
                log.insert("end",item)
                log.see("end")
        except Empty:
            root.after(150,poll)

    def start(action):
        cmd = [sys.executable,"-u","-m","halo.fluid",action]
        if action not in ("check","doctor"):
            if not path.get().strip():
                status.set("カットの場所を入力してください。")
                return
            cmd.append(str(Path(path.get()).resolve()))
        if action in ("movie","sheet","export"):
            ext = dict(movie=".mp4",sheet=".png",export="")
            out = filedialog.asksaveasfilename(parent=root,defaultextension=ext[action],
                                               title="新しい出力名（再生用は新規フォルダ名）")
            if not out:
                return
            cmd.extend(["--out",out,"--look",look.get(),"--fps",fps.get()])
        for b in buttons:
            b.configure(state="disabled")
        status.set("実行中…")
        log.delete("1.0","end")
        threading.Thread(target=run,args=(cmd,),daemon=True).start()
        poll()

    for action,title in [("doctor","環境診断"),("check","GPU試験"),("demo","見本作成"),("bake","計算再開"),("audit","全コマ検査"),
                         ("sheet","比較図"),("movie","動画"),("export","再生用出力")]:
        b = ttk.Button(actions,text=title,width=9,command=lambda a=action:start(a))
        b.pack(side="left",padx=2)
        buttons.append(b)
    root.protocol("WM_DELETE_WINDOW",lambda: root.destroy() if not buttons[0].instate(["disabled"])
                  else status.set("計算を完了してから閉じてください。"))


def main():
    import tkinter as tk
    root = tk.Tk()
    open_desk(root)
    root.mainloop()
