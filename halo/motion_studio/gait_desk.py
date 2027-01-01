# Copyright (c) 2026 Lida
"""HM05・07。GLBの1部品を制作机へ渡し、選択した元面の伸びから時刻を引く。"""
from pathlib import Path
import argparse
import tempfile
import numpy as np
from .. import modelkit
from ..modeling.strain import FaceProbe,Strain,glb_order,version
from ..move.audit import Surface,frame_data,MIN_EDGE
from . import results,design
from .gait_edit import replay


def split_fans(item):
    """同じ点で向きがそろってつながる扇だけを共有。面番号と頂点属性は保持。"""
    from collections import defaultdict
    tri = np.asarray(item["faces"],dtype=int)
    edges = defaultdict(list)
    for j,face in enumerate(tri):
        for i,a in enumerate(face):
            b = face[(i+1)%3]
            edges[min(a,b),max(a,b)].append((j,i,a))
    cuts = {j for group in edges.values() if len(group)>2 or
            (len(group)==2 and group[0][2]==group[1][2]) for j,_,_ in group}
    parents = list(range(tri.size))
    def find(i):
        while parents[i]!=i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    for group in edges.values():
        if len(group)==2:
            (a,u,_),(b,v,_) = group
            if a in cuts or b in cuts:
                continue
            for k in (0,1):
                parents[find(a*3+(u+k)%3)] = find(b*3+(v+1-k)%3)
    slots,seen = {},set()
    ids = list(range(len(item["vertices"])))
    faces = tri.copy().reshape(-1)
    for i,a in enumerate(tri.ravel()):
        j = find(i)
        if j not in slots:
            slots[j] = len(ids) if a in seen else int(a)
            if a in seen:
                ids.append(int(a))
            seen.add(a)
        faces[i] = slots[j]
    added = len(ids)-len(item["vertices"])
    if added:
        item["faces"] = faces.reshape(-1,3).tolist()
        for k in ("vertices","colors","normals","tangents",*(n for n in item if n.startswith("uv"))):
            if k in item:
                item[k] = [item[k][i] for i in ids]
        for k in ("weights","morphs","morph_normals","morph_tangents"):
            for name,data in item.get(k,{}).items():
                item[k][name] = [data[i] for i in ids]
    return added


class Track:
    def __init__(self,folder,name):
        self.name = name
        r = results.load(folder)
        self.rows = r["timeline"]
        meta = r["gait"].get("upper_parts",{}).get(name) or r["gait"]["parts"].get(name)
        if not meta or r.get("glb",{}).get(r["main"],{}).get("result")!="合格":
            raise ValueError("GLB照合済みの gait の計測部品を指定してください")
        s,p,_,_ = replay(r,read_only=True)
        part = s.base.parts.get(name)
        if part is None or version(part)!=meta["version"]:
            raise ValueError("計測時の部品と版が一致しません")
        from ..film.output_match import Frames,compare_glb,PASS
        source = Path(folder)/"motion.glb"
        if compare_glb(Frames(s,p),source)[0]["result"]!=PASS:
            raise ValueError("GLBと動作の再計算結果が違います")
        spec,_ = modelkit.open_design(source)
        item = spec["parts"].get(name)
        order = glb_order(part.mat)
        if not item or not np.array_equal(part.T[order],item["faces"]):
            raise ValueError("GLBの三角形を制作面に対応付けられません")
        spec["parts"] = {name:item}
        # 装飾などの未使用頂点に長さ0の法線がある場合は表示用の設計だけ再計算する。
        self.normals = "normals" in item and bool(np.any(np.linalg.norm(item["normals"],axis=1)<1e-12))
        if self.normals:
            item.pop("normals")
            for k in ("tangents","morph_normals","morph_tangents"):
                item.pop(k,None)
        self.added = split_fans(item)
        for clip in spec["clips"].values():
            clip["morphs"] = {k:v for k,v in clip.get("morphs",{}).items() if k==name}
        self.spec = spec
        self.s,self.p = s,p
        self.sf = Surface(part,s.rig,s.scale)
        self.model = Strain(part,self.sf.faces,s.scale,MIN_EDGE)
        lookup = np.full(len(order),-1,dtype=int)
        for f,indices in enumerate(self.model.refs):
            lookup[list(indices)] = f
        if (lookup<0).any():
            raise ValueError("制作面に戻せない三角形があります")
        self.faces = lookup[order]
        self.drive = {k:np.broadcast_to(np.ravel(v),(p.F,)) for k,v in s.base.drive(p.D).items()}
        self.cache = {}
        self.spans = {}

    def peak(self,index):
        if type(index) is not int or not 0<=index<len(self.faces):
            raise ValueError("元のGLBに対応する面を選択してください")
        face = int(self.faces[index])
        if face not in self.cache:
            probe = FaceProbe(self.model,face,self.s.scale)
            scores = []
            for row in self.rows:
                f = row["frame"]
                xyz = self.sf.vertices(*frame_data(self.s,self.p,self.p.shots[row["shot"]],f,self.drive))
                q = probe.sample(xyz)
                if q["max"] is not None:
                    scores.append((q["max"],f))
            if not scores:
                raise ValueError("測定できる輪郭辺がありません")
            ratio,f = max(scores,key=lambda v:v[0])
            from .gait_face import episodes
            self.spans[face] = episodes([dict(frame=j,shot=self.rows[j]["shot"],max=value)
                                         for value,j in scores],1.)
            self.cache[face] = face,f,ratio
        return self.cache[face]


def open_part(root,folder,name,temp):
    from ..kit.desk import Desk
    from tkinter import ttk
    track = Track(folder,name)
    path = Path(temp)/"motion.json"
    design.save(path,track.spec)
    desk = Desk(root,path)
    from copy import deepcopy
    source = deepcopy(desk.spec)
    desk.path = path = Path(folder).resolve()/"motion.glb"
    desk.time.configure(resolution=.0000001,digits=10)
    def jump(where="peak"):
        desk.clean()
        desk.stop()
        if desk.path!=path or desk.current!=name or desk.spec!=source:
            raise ValueError("元の部品に戻してから伸びを調べてください")
        face,f,ratio = track.peak(desk.source_face())
        span = next((q for q in track.spans[face] if q["peak"]==f),None)
        dest = f
        text = "1倍超なし"
        if span:
            first,last = span["start"],span["end"]-1
            text = f"1倍超 {first}〜{last}"
            dest = {"start":first,"peak":f,"end":last}[where]
        if desk.clip.current()!=1:
            desk.clip.current(1)
            desk.change_clip()
        desk.time.set(dest/track.p.fps)
        desk.frames.clear()
        desk.draw()
        desk.status.set(f"制作面 {face}　{text}　最大 {ratio:.6f} 倍（{f} コマ）　現在 {dest} コマ")
        return face,f,ratio
    root.bind("<Control-g>",lambda event:desk.attempt(jump))
    line = ttk.Frame(desk.time.master)
    line.pack(before=desk.time)
    for key,label in (("start","伸びの開始"),("peak","最大  Ctrl+G"),("end","終了")):
        ttk.Button(line,text=label,command=lambda k=key:desk.attempt(lambda:jump(k))).pack(side="left")
    desk.status.set(f"面を選び Ctrl+G で最大伸びへ移動。表示用に頂点を{track.added}個分離。"+("法線を再計算。" if track.normals else ""))
    return desk,jump


if __name__=="__main__":
    import tkinter as tk
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    cli.add_argument("--part",required=True)
    cli.add_argument("--dialog",action="store_true")
    args = cli.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        root = tk.Tk()
        root.withdraw()
        try:
            desk,jump = open_part(root,args.folder,args.part,temp)
        except Exception as e:
            if not args.dialog:
                raise
            from tkinter import messagebox
            messagebox.showerror("制作机",str(e),parent=root)
            root.destroy()
            raise SystemExit(1)
        root.deiconify()
        root.mainloop()
