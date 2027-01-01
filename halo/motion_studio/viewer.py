# Copyright (c) 2026 Lida
"""保存済みの計測と動画を同じ出力コマで読む。"""
from pathlib import Path
import tkinter as tk
from tkinter import ttk,filedialog
from . import results,design,episodes
from ..ui import theme as T
from ..ui.widgets import HaloButton, HaloSegment, HaloSlider, ViewportFrame

LABELS = dict(pierce_left="残る貫通 件",touch_left="残る接触 件",patch_frames="表面補正 コマ",settled="接地補正 足・コマ",episodes="破綻候補 区間",changed_vertices="重み変更 頂点",before="検査前 件",after="残り 件",repaired="手首修正 件",notices="筋・支持の注意 件",
              source_push_bw="元の床反力 / 体重",com_range_mm="重心の上下 mm",sole_gap_mm="支持足と床の差 mm",sole_step_mm="床に対する水平移動 mm/コマ",
              grip_peak_N="運搬に必要な力の最大 N",muscle_peak="筋の最大使用率",key_frame="決めのコマ")


def fmt(value):
    return "—" if value is None else f"{value:.4f}".rstrip("0").rstrip(".")


class Viewer(ttk.Frame):
    def __init__(self,parent):
        super().__init__(parent,padding=(10,0,0,0))
        self.data = None
        self.caps = []
        self.job = None
        self.f = 0
        self.photo = None
        controls = ttk.Frame(self)
        controls.pack(fill="x")
        seg_v = HaloSegment(controls)
        seg_v.pack(side="left")
        for title,cmd,ic in (("結果 A",self.browse,"open"),("B と比較",lambda:self.browse(True),"layers"),
                             ("印象評価",self.blind,"eye"),("再生 / 停止",self.play,"play"),("次の注意",self.next_alert,"next")):
            seg_v.add(title,cmd,icon=ic,padx=8,pady=3)
        self.title = tk.StringVar(self,value="◆ 計測結果  │  0 始まりの出力コマ")
        ttk.Label(self,textvariable=self.title,foreground=T.CRYSTAL_BRIGHT).pack(anchor="w",pady=(5,3))
        self.detail = tk.Label(self,text="◆ 画像と数値は最後に開いた結果に対応します",bg=T.SURFACE,
                               fg=T.RIM,justify="left",anchor="w",padx=10,height=3,
                               highlightthickness=1,highlightbackground=T.BORDER)
        self.detail.pack(side="bottom",fill="x",pady=(4,0))
        self.plot = ttk.Combobox(self,state="readonly",values=[
            "筋の使用率・重心・頭","左足と床 mm","右足と床 mm","左足の相対移動 mm/コマ","右足の相対移動 mm/コマ","運搬に必要な力 N"])
        self.plot.current(0)
        self.plot.bind("<<ComboboxSelected>>",lambda e:self.graph())
        self.plot.pack(side="bottom",fill="x",pady=(2,2))
        self.scale = HaloSlider(self,from_=0,to=1,resolution=1,height=26,command=lambda v:self.seek(round(float(v))))
        self.scale.pack(side="bottom",fill="x",pady=2)
        self.chart = tk.Canvas(self,bg=T.VOID,height=78,highlightthickness=1,highlightbackground=T.BORDER)
        self.chart.pack(side="bottom",fill="x")
        self.chart.bind("<Configure>",lambda e:self.graph())
        self.chart.bind("<Button-1>",self.click)
        tabs = ttk.Notebook(self)
        tabs.pack(fill="both",expand=True)
        self.image = tk.Label(tabs,text="◆ 試算後にここで時系列を確認できます\n\n動画を選ぶとコマ送りで再生できます",
                              fg=T.INK_DIM,bg=T.VOID,width=1,height=1)
        self.image.bind("<Configure>",lambda e:self.preview())
        self.skeleton = tk.Canvas(tabs,bg=T.VOID,width=1,height=1,highlightthickness=0)
        self.skeleton.bind("<Configure>",lambda e:self.draw_pose())
        self.summary = T.styled_text(tabs,width=38,height=10,wrap="word",state="disabled")
        self.details = T.styled_text(tabs,width=38,height=10,wrap="word",state="disabled")
        self.peaks = T.styled_listbox(tabs,width=38,height=10,borderwidth=0)
        self.peaks.bind("<<ListboxSelect>>",self.select_peak)
        self.events = T.styled_listbox(tabs,width=38,height=10,borderwidth=0)
        self.events.bind("<<ListboxSelect>>",self.select_event)
        for w,t in ((self.image,"動画"),(self.skeleton,"骨格"),(self.summary,"評価・比較"),(self.events,"注意の一覧"),(self.details,"コマの数値"),(self.peaks,"位置差")):
            tabs.add(w,text=t)
        self.tabs = tabs
        self.gait = ttk.Frame(tabs)
        from .gait_view import MODES
        top = ttk.Frame(self.gait)
        top.pack(fill="x")
        self.region = ttk.Combobox(top,width=10,state="readonly",values=MODES)
        self.region.current(0)
        self.region.pack(side="left")
        self.region.bind("<<ComboboxSelected>>",lambda e:self.change_region())
        self.sync = ttk.Combobox(top,state="readonly",values=["A のみ","B と同じ時刻","B と支持区間を同期","B と左足の周期を同期","B と右足の周期を同期"])
        self.sync.current(0)
        self.sync.pack(side="left",fill="x",expand=True)
        self.face_peak = HaloButton(top,text="同じ面のピーク",command=self.peak_gait,padx=9,pady=3,parent_bg=T.BG)
        self.face_peak.pack(side="right",padx=(4,0))
        self.sync.bind("<<ComboboxSelected>>",lambda e:self.draw_gait())
        line = ttk.Frame(self.gait)
        line.pack(fill="x",pady=(2,2))
        self.part = ttk.Combobox(line,state="readonly")
        self.part.pack(side="left",fill="x",expand=True)
        self.try_face = HaloButton(line,text="辺の別案を試す",command=self.edit_gait,padx=9,pady=3,parent_bg=T.BG)
        self.try_face.pack(side="right",padx=(4,0))
        self.desk_face = HaloButton(line,text="制作机で面を選ぶ",command=self.open_gait,padx=9,pady=3,parent_bg=T.BG)
        self.desk_face.pack(side="right",padx=(4,0))
        self.part.bind("<<ComboboxSelected>>",lambda e:self.draw_gait())
        self.diagram = tk.Label(self.gait,bg=T.VOID,width=1,height=1)
        self.diagram.pack(fill="both",expand=True)
        self.diagram.bind("<Configure>",lambda e:self.draw_gait())
        self.diagram.bind("<Button-1>",self.pick_gait)
        tabs.add(self.gait,text="骨盤・首肩と変形")
        tabs.bind("<<NotebookTabChanged>>",lambda e:self.draw_gait(),add="+")

    def browse(self,other=False):
        path = filedialog.askdirectory(title="result.json のあるフォルダを選択")
        if path:
            if other:
                if self.data is None:
                    raise ValueError("先に結果 A を開いてください")
                self.show(self.folder,Path(path))
            else:
                self.show(Path(path))

    def blind(self):
        from tkinter import messagebox
        from .blind import prepare
        if self.data is None or not self.second:
            raise ValueError("動画を保存した会話の結果 A と B を開いてください")
        path = filedialog.askdirectory(title="印象評価用の空フォルダ")
        if path:
            result = prepare(self.folder,self.second,Path(path))
            messagebox.showinfo("印象評価",result["page"])

    def release(self):
        if self.job:
            self.after_cancel(self.job)
            self.job = None
        for cap in self.caps:
            cap.release()
        self.caps = []

    def show(self,folder,second=None):
        r = results.load(folder)
        diff = results.compare(folder,second) if second else None
        self.release()
        self.folder,self.data,self.second = folder,r,second
        self.title.set(f"A   {folder.name}     {r['frames']} コマ / {r['fps']} fps"+
                       (f"        B   {second.name}" if second else ""))
        self.scale.configure(to=max(1,r["frames"]-1))
        lines = [f"A   {folder}",r["project"],"主役   "+r["main"],"計測   "+"  ".join(r["tools"]),
                 "確認   "+("、".join(r["warnings"]) or "選択範囲に注意なし。見た目は未確認"),""]
        if "pace" in r:
            lines.insert(2,"動作速度   "+r["pace"]["label"])
        self.peaks.delete(0,"end")
        self.peak_frames = []
        if diff:
            b = results.load(second)
            lines += [f"B   {second}","変更項目   "+"  ".join(diff["different_inputs"]),diff["note"]]
            if not diff["same_project"]:
                lines.append("別の作品との比較です")
            lines.append("B の注意   "+("、".join(b["warnings"]) or "なし"))
            for k,m in diff["metrics"].items():
                delta = m["reason"] or "差 "+fmt(m["change"])
                lines.append(f"{LABELS.get(k,k)}    {fmt(m['A'])} → {fmt(m['B'])}   ({delta})")
            if diff["peak_distance"]:
                lines.append("「位置差」で部位を選ぶと差が最大のコマを表示します")
            for k,v in sorted(diff["peak_distance"].items(),key=lambda kv:-kv[1]["mm"]):
                self.peak_frames.append(v["frame"])
                self.peaks.insert("end",f"  {k}    最大 {v['mm']} mm   RMS {v['rms_mm']} mm    {v['frame']} コマ")
        else:
            lines += [f"{LABELS.get(k,k)}    {fmt(v)}" for k,v in r["metrics"].items()]
        muscle = r.get("muscle",{})
        if "payload" in muscle:
            g = muscle["payload"]
            lines += [f"運搬   {g['side']}   {g['mass_kg']:g} kg   {g['frames']} コマ   {g['model']}",
                      "筋を推定できない部位・方向   "+"、".join(muscle["not_measured"]["joint_muscles"]),
                      muscle["not_measured"]["props"],muscle["not_measured"]["hands"]]
        for k,v in r.get("retake",{}).get("checks",{}).items():
            lines.append(f"{k}   "+("未測定" if v is None else "通過" if v else "要確認"))
        for item in r.get("visibility",{}).get("targets",[]):
            lines.append(f"{item['target']}   {item['result']}    未測定 {item['not_measured']} コマ")
        for q in r.get("visibility",{}).get("responses",[]):
            lines.append(f"{q['listener']}　返答予定 {q['expected']}　動き始め {q['first_motion']}　頂点 {q['peak']}　{q['state']}")
        for k,v in r.get("glb",{}).items():
            lines.append(f"{k} GLB   {v['result']}")
        if r.get("settle",{}).get("applied"):
            corrections = r["settle"]["changes"]
            lines.append(f"接地補正   対象の最大差 {max(abs(q['before_mm']) for q in corrections):.3f} → {max(abs(q['trial_mm']) for q in corrections):.3f} mm")
            lines.append(f"同じ腰位置で再検査した丸め候補   {len(r['settle'].get('rounding',[]))} 件")
        for item in r.get("direct",{}).get("edits",[]):
            lines.append(f"直接編集   {item['id']}   {item['role']} {item['part']}   {item['frames'][0]}〜{item['frames'][1]} コマ   最大 {item['peak_mm']:g} mm・{item['peak_deg']:g} 度")
        if "surface" in r:
            item = r["surface"]
            lines.append("表面補正   "+item["part"]+"   "+("適用" if item["applied"] else item["reason"]))
            for trial in item["attempts"]:
                status = trial["reason"] or f"検査対象の延べ不良数 {trial['before']}→{trial['after']}   GLB照合済み"
                lines.append(f"面 {trial['face']}   "+status)
            if item["applied"]:
                lines.append("部品の最悪面が入れ替わると、以前からの不良も一覧では新規になります")
        changes = r.get("audit",{}).get("changes")
        if changes:
            lines.append(f"修正前後   解消 {len(changes['resolved'])} / 継続 {len(changes['kept'])} / 新規 {len(changes['new'])}")
            lines.append("注意の一覧で区間を選ぶと最悪コマに移動します")
        if "weights" in r.get("audit",{}):
            lines.append("重み   "+str(r["audit"]["weights"]))
        lines.extend(["",*r["notes"]])
        self.summary.configure(state="normal")
        self.summary.delete("1.0","end")
        self.summary.insert("1.0","\n".join(lines))
        self.summary.configure(state="disabled")
        self.events.delete(0,"end")
        self.ids = []
        self.issues = {}
        for event in r.get("audit",{}).get("after",[]):
            self.issues.setdefault(event.get("frame"),[]).append(event)
        self.reference = b if diff and diff["aligned"] else None
        self.sync.current(0)
        self.compare_gait = b if diff and "gait" in b and "gait" in r else None
        self.sync.configure(state="readonly" if self.compare_gait else "disabled")
        self.frame_map = {}
        self.rounding = {}
        if self.compare_gait and results.names(r)==results.names(b):
            from .gait import mapping
            for i,mode in enumerate(("support","cycle","right"),2):
                self.rounding[i] = {}
                self.frame_map[i] = mapping(r["timeline"],b["timeline"],mode,
                    errors_ms=self.rounding[i],fps_b=b["fps"])
            self.frame_map[1] = []
            self.rounding[1] = {}
            for row in r["timeline"]:
                a,_ = r["cuts"][row["shot"]]
                j,n = b["cuts"][row["shot"]]
                delta = round((row["frame"]-a)*b["fps"]/r["fps"])
                self.rounding[1][row["frame"]] = 1000*(delta/b["fps"]-(row["frame"]-a)/r["fps"])
                self.frame_map[1].append(j+delta if delta<n else None)
        from .gait_view import MODES
        has_blades = "gait" in r and all("scapula" in x for x in r["timeline"])
        self.region.configure(values=MODES if has_blades else MODES[:4],
                              state="readonly" if "gait" in r and all("upper" in x for x in r["timeline"]) else "disabled")
        self.region.current(0)
        self.change_region(False)
        for span in r.get("gait",{}).get("intervals",[]):
            self.ids.append(span["start"])
            self.events.insert("end",f'  {span["start"]:5}   支持  {span["support"] or "滞空"}')
        for f,label in episodes.navigation(r):
            self.ids.append(f)
            self.events.insert("end",f"  {f:5}   {label}")
        paths = [folder/"preview.mp4"]
        if diff and diff["aligned"]:
            paths.append(second/"preview.mp4")
        if (not diff or diff["aligned"]) and all(p.is_file() for p in paths):
            import cv2
            self.caps = [cv2.VideoCapture(str(p)) for p in paths]
        self.tabs.select(self.summary if diff else self.gait if "gait" in r else self.preview_tab())
        self.seek(0)

    def select_peak(self,event):
        pick = self.peaks.curselection()
        if pick:
            self.seek(self.peak_frames[pick[0]])
            self.tabs.select(self.skeleton)

    def select_event(self,event):
        pick = self.events.curselection()
        if pick:
            self.seek(self.ids[pick[0]])
            self.tabs.select(self.preview_tab())

    def next_alert(self):
        if self.data and self.ids:
            self.seek(next((f for f in self.ids if f>self.f),self.ids[0]))

    def click(self,e):
        if self.data:
            self.seek(round((self.data["frames"]-1)*e.x/max(self.chart.winfo_width(),1)))

    def graph(self):
        if not self.data:
            return
        c = self.chart
        c.delete("all")
        rows = self.data["timeline"]
        step = (c.winfo_width()-1)/max(1,len(rows)-1)
        mode = self.plot.current()
        if mode:
            self.contact_graph(rows,step,mode)
            return
        vals = [row.get("load",row.get("com_m",row["Head"])[2]) for row in rows]
        low,high = min(vals),max(vals)
        points = []
        for f,(row,v) in enumerate(zip(rows,vals)):
            x = f*step
            points.extend([x,55-31*(v-low)/max(high-low,1e-6)])
            if row["alerts"]:
                c.create_line(x,62,x,72,fill=T.ERR,width=2)
        if len(points)>2:
            c.create_line(*points,fill=T.HALO,width=2)
        c.create_line(step*self.f,0,step*self.f,72,fill=T.INK)
        name = "筋の使用率" if "load" in rows[0] else "重心の高さ m" if "com_m" in rows[0] else "頭の高さ m"
        c.create_text(8,9,text=f"{name}   {fmt(low)} 〜 {fmt(high)}      赤は注意",anchor="w",fill=T.INK_DIM)

    def contact_graph(self,rows,step,mode):
        c = self.chart
        side = "L" if mode in (1,3) else "R"
        key = "gap_mm" if mode<=2 else "step_mm"
        values = []
        for row in rows:
            if mode==5:
                values.append(row.get("grip_N"))
                continue
            hit = row.get("sole",{}).get(side)
            values.append(hit.get(key) if hit and hit["support"] else None)
        available = [v for v in values if v is not None]
        if not available:
            c.create_text(8,18,text="この条件では未測定",anchor="w",fill="white")
            return
        limit = max(2.,max(map(abs,available)))
        mid = 44 if mode<=2 else 65
        scale = (21 if mode<=2 else 42)/limit
        c.create_line(0,mid,c.winfo_width(),mid,fill=T.BORDER_HI)
        if mode<=2:
            for line in (-2,2):
                c.create_line(0,mid-line*scale,c.winfo_width(),mid-line*scale,fill=T.ERR,dash=(4,3))
        prev = None
        for i,v in enumerate(values):
            if v is None or i==0 or rows[i-1]["shot"]!=rows[i]["shot"]:
                prev = None
            if v is None:
                continue
            x,y = step*i,mid-v*scale
            color = T.ERR if mode<=2 and abs(v)>2 else T.HALO
            if prev is not None:
                c.create_line(*prev,x,y,fill=color,width=2)
            c.create_oval(x-1.4,y-1.4,x+1.4,y+1.4,fill=color,outline="")
            prev = x,y
        c.create_line(step*self.f,0,step*self.f,72,fill=T.INK)
        c.create_text(8,10,text=f"{self.plot.get()}   {fmt(values[self.f])}   範囲 {fmt(min(available))} 〜 {fmt(max(available))}",anchor="w",fill=T.INK)

    def seek(self,f):
        if not self.data:
            return
        self.f = min(max(f,0),self.data["frames"]-1)
        if abs(self.scale.get()-self.f)>.5:
            self.scale.set(self.f)
        row = self.data["timeline"][self.f]
        detail = f"出力 {self.f}   {self.f/self.data['fps']:.3f} 秒    元 {row['source_time_frame']:.2f}    支持 {row['foot_contact'] or 'なし'}"
        if "muscle" in row:
            detail += f"    {row['muscle']} {row['load']:.1%}"
        if "grip_N" in row:
            detail += f"    運搬 {row['grip_N']:.3f} N"
        for sd,hit in row.get("sole",{}).items():
            if hit.get("platform") is not None:
                detail += f"   {sd} {hit['platform']} 面{hit['triangle']}"
        pos = row.get("com_m",row["Head"])
        detail += "\n"+("重心" if "com_m" in row else "頭")+" m    "+"    ".join(f"{v:.4f}" for v in pos)
        self.detail.configure(text=detail+"\n"+"   ".join(row["alerts"])[:85])
        self.details.configure(state="normal")
        self.details.delete("1.0","end")
        self.details.insert("1.0",design.encode(dict(A=row,破綻候補=self.issues.get(self.f,[]),
                                 B=self.reference["timeline"][self.f] if self.reference else None)))
        self.details.configure(state="disabled")
        self.graph()
        self.draw_pose()
        self.draw_gait()
        self.preview()

    def change_region(self,draw=True):
        key = "upper_parts" if self.region.current()>0 else "parts"
        parts = self.data.get("gait",{}).get(key,{})
        self.part.configure(values=["左の下角に近い面","右の下角に近い面"] if self.region.current()==4
                            else ["全体の最大",*parts])
        self.part.current(0)
        for button in (self.try_face,self.face_peak):
            button.configure(state="normal" if parts else "disabled")
        self.desk_face.configure(state="normal" if parts and self.data.get("glb",{}).get(
            self.data.get("main"),{}).get("result")=="合格" else "disabled")
        if draw:
            self.draw_gait()

    def peak_gait(self):
        if self.region.current()==4:
            from .gait_surface import pinned_peak
            self.seek(pinned_peak(self.data,self.f,"LR"[self.part.current()]))
            return
        from .gait_surface import occurrences
        spans = occurrences(self.data,self.f,self.part.get() if self.part.current()>0 else None,
                            self.region.current()>0)
        if spans:
            from .gait_surface import selection
            item = selection(self.data,self.f,self.part.get() if self.part.current()>0 else None,
                             self.region.current()>0)
            self.part.set(item["part"])
            self.seek(max(spans,key=lambda x:x["ratio"])["peak"])

    def draw_gait(self):
        if not self.data or self.tabs.select()!=str(self.gait):
            return
        if "gait" not in self.data:
            self.diagram.configure(image="",text="計測項目の「骨盤・首肩・支持周期」を選択して試算してください")
            self.diagram_size = None
            return
        from PIL import ImageTk,Image
        from .gait_view import chart
        mode = self.sync.current()
        other = self.frame_map[mode][self.f] if mode in self.frame_map else None
        im = chart(self.data,self.f,self.part.get() if self.part.current()>0 else None,
                   self.compare_gait if mode else None,other,self.region.current(),
                   self.rounding.get(mode,{}).get(self.f))
        im.thumbnail((max(1,self.diagram.winfo_width()-4),max(1,self.diagram.winfo_height()-4)),Image.Resampling.LANCZOS)
        self.diagram_size = im.size
        self.gait_photo = ImageTk.PhotoImage(im,master=self.diagram)
        self.diagram.configure(image=self.gait_photo,text="")

    def pick_gait(self,event):
        if not getattr(self,"diagram_size",None):
            return
        from .gait_view import LEFT,RIGHT,WIDTH,HEIGHT
        w,h = self.diagram_size
        x = (event.x-(self.diagram.winfo_width()-w)/2)*WIDTH/w
        y = (event.y-(self.diagram.winfo_height()-h)/2)*HEIGHT/h
        if LEFT<=x<=RIGHT and 500<=y<=770:
            self.seek(round((x-LEFT)/(RIGHT-LEFT)*(self.data["frames"]-1)))

    def open_gait(self):
        import subprocess
        import sys
        from tkinter import messagebox
        item = self.gait_item()
        name = (self.part.get() if self.region.current()!=4 and self.part.current()>0
                else item["part"] if item else None)
        if not name:
            messagebox.showinfo("制作机","計測した部品を選んでください",parent=self)
            return
        try:
            subprocess.Popen([sys.executable,"-X","utf8","-m","halo.motion_studio.gait_desk",
                              str(Path(self.folder).resolve()),"--part",name,"--dialog"],
                             creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        except OSError as e:
            messagebox.showerror("制作机",str(e),parent=self)

    def gait_item(self):
        from .gait_surface import selection,pinned
        if self.region.current()==4:
            return pinned(self.data,self.f,"LR"[self.part.current()])
        return selection(self.data,self.f,self.part.get() if self.part.current()>0 else None,
                         self.region.current()>0)

    def edit_gait(self):
        from .gait_edit import dialog
        item = self.gait_item()
        if item:
            dialog(self,self.folder,item)

    def preview_tab(self):
        if self.caps:
            return self.image
        return self.skeleton if "Pelvis" in self.data["timeline"][0] else self.details

    def draw_pose(self):
        """地面に平行な2軸からの正投影。Aの腰を追従し、両案は同じ縮尺。"""
        if not self.data:
            return
        c = self.skeleton
        c.delete("all")
        a = self.data["timeline"][self.f]
        if "Pelvis" not in a:
            c.create_text(12,20,anchor="w",fill="white",text="骨格表示には再試算が必要です")
            return
        w,h = c.winfo_width(),c.winfo_height()
        scale = min(w*.22,max(1,h-60)*.46)
        chains = [["Pelvis","Spine","Chest","UpperChest","Neck","Head"]]
        for side in "LR":
            chains.append(["UpperChest"]+[k+"."+side for k in ("Shoulder","UpperArm","Forearm","Hand")])
            chains.append(["Pelvis"]+[k+"."+side for k in ("UpperLeg","LowerLeg","Foot","Toes")])
        both = self.reference and "Pelvis" in self.reference["timeline"][self.f]
        for axis,label in enumerate(("正面","横")):
            x0,y0 = (.25+.5*axis)*w,h*.52
            c.create_text(x0,17,text=label,fill="white")
            for idx,r in enumerate((self.data,self.reference) if both else (self.data,)):
                row = r["timeline"][self.f]
                color = (T.HALO,T.RIM)[idx]
                def point(key):
                    v = row[key]
                    return x0+(v[axis]-a["Pelvis"][axis])*scale,y0-(v[2]-a["Pelvis"][2])*scale
                for chain in chains:
                    coords = [point(k) for k in chain if k in row]
                    if len(coords)>=2:
                        c.create_line(*coords,fill=color,width=3-idx)
                    for x,y in coords:
                        c.create_oval(x-2,y-2,x+2,y+2,fill=color,outline="")
                if "com_m" in row:
                    x,y = point("com_m")
                    c.create_oval(x-5,y-5,x+5,y+5,outline=color,width=2)
        c.create_text(w/2,h-14,fill=T.INK_DIM,text="A 金   "+("B 蒼   " if both else "")+"○ 重心（人体運動を選択時）   Aの腰を追従")

    def preview(self):
        if not self.data:
            return
        if not self.caps:
            self.image.configure(image="",text="比較可能な動画なし。下のグラフで計測値を確認できます。")
            return
        import cv2
        from PIL import Image,ImageTk
        cells = []
        for cap in self.caps:
            if int(cap.get(cv2.CAP_PROP_POS_FRAMES))!=self.f:
                cap.set(cv2.CAP_PROP_POS_FRAMES,self.f)
            ok,img = cap.read()
            if not ok:
                self.image.configure(image="",text="動画の読み込みに失敗しました")
                return
            cell = Image.fromarray(cv2.cvtColor(img,cv2.COLOR_BGR2RGB))
            cell.thumbnail((max(1,self.image.winfo_width()//len(self.caps)),max(1,self.image.winfo_height())))
            cells.append(cell)
        pic = Image.new("RGB",(sum(c.width for c in cells),max(c.height for c in cells)),T.VOID)
        x = 0
        for cell in cells:
            pic.paste(cell,(x,(pic.height-cell.height)//2))
            x += cell.width
        self.photo = ImageTk.PhotoImage(pic)
        self.image.configure(image=self.photo,text="")

    def play(self):
        if self.job:
            self.after_cancel(self.job)
            self.job = None
        elif self.data:
            self.tabs.select(self.preview_tab())
            if self.f+1>=self.data["frames"]:
                self.seek(0)
            self.tick()

    def tick(self):
        self.job = None
        if self.f+1<self.data["frames"]:
            self.seek(self.f+1)
            self.job = self.after(round(1000/self.data["fps"]),self.tick)
