# Copyright (c) 2026 Lida
"""HM07。保存記録から制作面へ戻り、選択した辺の一端を別案で試す。"""
import argparse
from pathlib import Path
import numpy as np
from .. import modifiers
from ..core.coords import mm_to_m,m_to_mm
from ..modeling.history import History
from ..modeling.strain import resolve,version
from ..move.audit import Surface,frame_data
from . import design,results,session,gait_surface


def proposal(part,target,end,delta,blend):
    _,face = resolve(part,target)
    if end not in (0,1) or not 0<=blend<=1 or not np.isfinite(delta).all():
        raise ValueError("辺の端は0または1、重みの混合は0〜1、移動量は有限値で指定します")
    source = modifiers.surface(part)
    u,v = target["edge"][::1 if end==0 else -1]
    step = dict(op="move",id="gait_local",ids=[source.ids[u]],delta=list(map(float,delta)))
    history = History(source)
    first = history.commit(step)
    if not np.array_equal(history.seek(0).values,source.values) or not np.array_equal(history.seek(1).values,first.values):
        raise ValueError("編集の取消・やり直しで形が変化しました")
    spec = dict(source=modifiers.signature(part),steps=history.steps,cursor=history.cursor)
    candidate = modifiers.convert(part,spec,"film",{},fresh=True)
    if blend:
        # 同じ制作頂点に属するUV展開先にも同じ変更を加える。
        same = np.array(source.ids)==source.ids[u]
        for bone,w in candidate.W.items():
            w[same] = (1-blend)*part.W[bone][u]+blend*part.W[bone][v]
        if abs(sum(w[u] for w in candidate.W.values())-1)>.001:
            raise ValueError("重みの合計が1になりません")
    return candidate,dict(face=face,vertex=u,toward=v,blend=blend,history=spec)


def measure(s,p,part,edge):
    sf = Surface(part,s.rig,s.scale)
    driven = {k:np.broadcast_to(np.ravel(v),(p.F,)) for k,v in s.base.drive(p.D).items()}
    a,b = edge
    rest = np.linalg.norm(part.V[a]-part.V[b])*s.scale
    if rest<=1e-9:
        raise ValueError("対象の辺がつぶれました")
    ratio = []
    from ..film import shot_frames
    for shot,(start,n) in zip(p.shots,shot_frames(p.shots,p.fps)):
        for f in range(start,start+n):
            xyz = sf.vertices(*frame_data(s,p,shot,f,driven))
            ratio.append(round(float(np.linalg.norm(xyz[a]-xyz[b])/rest),6))
    return dict(rest_mm=m_to_mm(rest),peak=max(ratio),frame=int(np.argmax(ratio)),ratio=ratio)


def contours(s,p,original,candidate,edge):
    """同一姿勢・同一カメラで、動いた端点周辺の部品の投影輪郭を照合する。"""
    from ..film.output_match import Frames
    from .patch import outline
    a,b = (Surface(q,s.rig,s.scale) for q in (original,candidate))
    if not np.array_equal(a.tri,b.tri):
        raise ValueError("輪郭比較の表示三角形が異なります")
    mask = np.isin(a.tri,edge).any(axis=1)
    if not mask.any():
        return dict(checked=False,reason="選択辺は非表示")
    frames = Frames(s,p)
    pixels = []
    for f in range(p.F):
        M,w = frames.pose(f)
        v,x = a.vertices(M,w),b.vertices(M,w)
        pixels.append(outline(frames.camera(f),p.size,a.tri,mask,v,x))
    return dict(checked=None not in pixels,peak_px=max((i for i in pixels if i is not None),default=None),
                pixels=pixels,scope="選択辺に接する表示面の周囲で部品全体の輪郭を比較")


def replay(r,*,read_only=False):
    path,c,d,_,_ = design.compile_plan(r["project"],r["plan"])
    if any(d[k] for k in ("task","acting","dialogue","repair","surface","weights","daily",
                          "pierce","touch","joints")) or (not read_only and (d["settle"] or r.get("pelvis_trial"))):
        raise ValueError("通常カットまたは直接編集のみの計測結果を指定してください")
    s,plans,main,_ = session.solve(path,c,d,False)
    def edited(plan):
        if not d["edits"]:
            return plan
        from . import derive
        return derive.apply(s,{main:plan},main,d,None,lambda msg:None)[0][main]
    def recalculate():
        p = s.plan(c["movie"]["shots"],c["movie"]["fps"],c["movie"]["size"])
        from ..dance import finish
        if finish.dancing(p):
            p,_ = finish.apply(s,p)
        return edited(p)
    plan = edited(plans[main])
    if d["settle"]:
        from . import measure,settle
        plan,report = measure.inspect(s,plan,d)
        plan,record,_ = settle.apply(s,plan,d,report,measure.timeline(s,plan))
        if record["applied"]!=r["settle"]["applied"]:
            raise ValueError("接地補正の採否が計測時と異なります")
    return s,plan,d,recalculate


def run(folder,f,part,end,move_mm,blend,out,upper=False,check_body=False,blade=None):
    r = results.load(folder)
    if "gait" not in r or not 0<=f<r["frames"]:
        raise ValueError("gait の記録と範囲内のコマを指定してください")
    if blade and "scapula" not in r["timeline"][f]:
        raise ValueError("肩甲骨の記録がありません。gait で再計測してください")
    target = gait_surface.pinned(r,f,blade) if blade else gait_surface.selection(r,f,part,upper)
    if not target:
        raise ValueError("解析対象の面がありません")
    if blade and part and target["part"]!=part:
        raise ValueError("指定した部品と追跡面の部品が一致しません")
    if out.exists():
        raise ValueError("試算は新しいフォルダへ保存します")
    s,p,d,recalculate = replay(r)
    name = target["part"]
    original = s.base.parts[name]
    candidate,info = proposal(original,target,end,mm_to_m(move_mm)/s.scale,blend)
    before = measure(s,p,original,target["edge"])
    if blade:
        index = target["edges"].index(target["edge"])
        saved = [(j,x["edge_ratios"][index]) for j in range(target["start"],r["frames"])
                 if (x:=gait_surface.pinned(r,j,blade)) and x["start"]==target["start"]]
    else:
        hits = [row["upper_strain" if upper else "strain"][name] for row in r["timeline"]]
        saved = [(j,x["max"]) for j,x in enumerate(hits) if x["target"]==hits[f]["target"]]
    if p.F!=r["frames"] or not saved or any(abs(before["ratio"][j]-val)>.0001 for j,val in saved):
        raise ValueError("動作の再現結果が計測時と異なります。再計測してください")
    fixed = measure(s,p,candidate,target["edge"])
    checks = dict(checked=False)
    if check_body:
        from ..move import audit
        baseline = audit.audit(s,p,protect=d["protect"])[0]["after"]
    try:
        s.base.parts[name] = candidate
        trial = recalculate()
        solved = measure(s,trial,candidate,target["edge"])
        if check_body:
            checks = dict(checked=True,before=len(baseline),scope="骨・面積・辺の伸び・頂点の往復")
            for label,plan in (("fixed",p),("solved",trial)):
                events = audit.audit(s,plan,protect=d["protect"])[0]["after"]
                worse = [e for e in events if audit.regressions(baseline,[e])]
                checks[label] = dict(count=len(events),regressions=worse,
                                     outline=contours(s,plan,original,candidate,target["edge"]))
    finally:
        s.base.parts[name] = original
    if version(original)!=target["version"]:
        raise ValueError("元の部品が変わりました")
    out.mkdir(parents=True)
    report = dict(selection=target,edit=info,before=before,fixed=fixed,solved=solved,
                  move_mm=move_mm,source=str(folder),quality="未確認",checked=False,
                  body_check=checks,note="選択辺の試算。衣装の交差は未判定。元の作品には未反映")
    design.save(out/"trial.json",report)
    if not blend:
        design.save(out/"modifiers.json",dict(parts={name:info["history"]}))
    return report


def dialog(parent,folder,target):
    """計測中の別案は別プロセスで作り、表示している計測を変更しない。"""
    import subprocess,sys
    from datetime import datetime
    import tkinter as tk
    from tkinter import ttk
    from ..ui import theme as T
    from ..ui.widgets import HaloButton, HaloSection, telemetry_pill
    win = tk.Toplevel(parent)
    win.title("辺の別案  │  Lida Halo")
    T.style_toplevel(win)
    form = tk.Frame(win, bg=T.BG, padx=16, pady=14)
    form.pack(fill="both", expand=True)
    telemetry_pill(form, text=f'{target["frame"]} コマ  ·  {target["part"]}  ·  面 {target["face"]}').pack(anchor="w", pady=(0, 8))
    sec = HaloSection(form, "頂点移動とウェイト混合", tag="TRIAL", pady=(0, 8))
    ttk.Label(sec.body, text="動かす頂点", background=T.SURFACE).pack(anchor="w", pady=(0, 2))
    end = ttk.Combobox(sec.body, state="readonly", values=target["edge"])
    end.current(0)
    end.pack(fill="x", pady=(0, 6))
    fields = []
    for label in ("前へ mm", "左へ mm", "上へ mm", "反対端の重みを混ぜる割合（0〜1）"):
        row = tk.Frame(sec.body, bg=T.SURFACE)
        row.pack(fill="x", pady=3)
        tk.Label(row, text=label, bg=T.SURFACE, fg=T.INK_DIM, font=T.ui_font(9)).pack(side="left")
        edit = ttk.Entry(row, width=10)
        edit.insert(0, "0")
        edit.pack(side="right")
        fields.append(edit)
    audit_body = tk.BooleanVar(master=win, value=False)
    ttk.Checkbutton(form, text="全身の骨と面も再検査する", variable=audit_body).pack(anchor="w", pady=4)
    status = tk.StringVar(value="保存した案は元の結果フォルダと同じ階層に置きます")
    tk.Label(form, textvariable=status, wraplength=400, bg=T.BG, fg=T.RIM,
             font=T.ui_font(9), justify="left").pack(anchor="w", pady=(4, 10))
    def launch():
        try:
            values = [float(v.get()) for v in fields]
            if not np.isfinite(values).all() or not 0<=values[3]<=1:
                raise ValueError
        except ValueError:
            status.set("有限の数と、0〜1の混合割合を指定してください")
            return
        path = folder.parent/("gait_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        cmd = [sys.executable,"-X","utf8","-m","halo.motion_studio.gait_edit",str(folder),
               "--part",target["part"],"--frame",str(target["frame"]),"--end",str(end.current()),
               "--move-mm",*map(str,values[:3]),"--blend",str(values[3]),"--out",str(path)]
        if target.get("upper"):
            cmd.append("--upper")
        if target.get("blade"):
            cmd.extend(["--blade",target["blade"]])
        if audit_body.get():
            cmd.append("--audit")
        import os,tempfile
        log = tempfile.TemporaryFile()
        try:
            proc = subprocess.Popen(cmd,stdout=subprocess.DEVNULL,stderr=log,
                creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0),env=dict(os.environ,PYTHONIOENCODING="utf-8"))
        except OSError as err:
            log.close()
            status.set(str(err))
            return
        run_button.configure(state="disabled")
        status.set("固定姿勢と再計算の両方を試算中")
        def done():
            if proc.poll() is None:
                win.after(250,done)
                return
            run_button.configure(state="normal")
            log.seek(0)
            error = log.read().decode("utf8",errors="replace")
            log.close()
            if proc.returncode:
                status.set(error.strip().splitlines()[-1] if error.strip() else "試算に失敗しました")
                return
            r = design.read(path/"trial.json")
            checks = r["body_check"]
            summary = ""
            if checks["checked"]:
                summary = "\n全身で悪化した件数　固定・再計算   "+" / ".join(
                    str(len(checks[k]["regressions"])) for k in ("fixed","solved"))
            status.set("全コマの最大伸び　元・固定・再計算\n"+
                       " → ".join(f'{r[k]["peak"]:.4f}' for k in ("before","fixed","solved"))+
                       " 倍"+summary+"\n"+str(path))
        done()
    run_button = HaloButton(form, text="別案を保存して再計測", command=launch,
                            variant="primary", icon="save", padx=14, pady=6)
    run_button.pack(fill="x")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    cli.add_argument("--frame",type=int,required=True)
    cli.add_argument("--part")
    cli.add_argument("--upper",action="store_true")
    cli.add_argument("--blade",choices=("L","R"),help="肩甲骨の下角に近い制作面の最大辺")
    cli.add_argument("--audit",action="store_true",help="形だけを替えた場合と再計算後に全身の骨と面を検査")
    cli.add_argument("--end",type=int,choices=[0,1],default=0)
    cli.add_argument("--move-mm",nargs=3,type=float,default=[0.,0.,0.])
    cli.add_argument("--blend",type=float,default=0.)
    cli.add_argument("--out",type=Path,required=True)
    a = cli.parse_args()
    report = run(a.folder,a.frame,a.part,a.end,a.move_mm,a.blend,a.out,a.upper,a.audit,a.blade)
    print(design.encode({k:report[k]["peak"] for k in ("before","fixed","solved")}))
