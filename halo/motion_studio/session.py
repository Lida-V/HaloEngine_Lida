# Copyright (c) 2026 Lida
"""1案につき1つの場面。動画・確認図・書き出しへ計測済みの解を渡す。"""
from datetime import datetime
from pathlib import Path
import numpy as np
from .. import film
from ..core.geom import ROOT
from ..drawn import Stage
from .design import compile_plan,save
from .measure import inspect,measure
from . import dance


def solve(path,c,d,render,*,motion_resume=None):
    m = c["movie"]
    task,settings = d["task"],d["settings"]
    from ..acting import scene as acting
    cast = acting.check_spec(d,m["fps"])
    if d["daily"]:                          # MP29。座る・取る・渡すをつなぐ
        from ..daily import studio
        return studio.solve(c,path.parent,d,cast,render)
    if d["battle"]:                         # MP30。構え・攻め・受けをつなぐ
        from ..battle import studio
        return studio.solve(c,path.parent,d,render)
    if dance.pair.paired(m):                # MP31。2人で踊る
        return dance.pair.solve(c,path.parent,render)
    if d["dialogue"]:
        from ..dialogue import make
        s,plans,r = make(path,d["dialogue"],task,d["intent"],render,d["style"],config=c,settings=settings,
                         **(dict(acting=cast,protect=d["protect"]) if cast else {}))
        return s,plans,r["main"],r
    direction = None
    if task:
        from ..performance import Performance
        if d["intent"]:
            from ..move.intent import prepare
            task,settings,direction = prepare(task,m,d["style"],d["intent"],settings)
        s = Performance(c,path.parent,task,plan_only=not render)
    else:
        s = Stage(c,path.parent,plan_only=not render)
    try:
        if cast:
            p,row = acting.solo(s,d,cast,task=task,settings=settings,direction=direction)
            p.report["acting"] = {acting.names(d)[0]:row}
            return s,{"main":p},"main",None
        if any(isinstance(q.get("motion"),dict) and q["motion"].get("pelvis",{}).get("strength",1)
               and "pelvis" in q["motion"] for q in m["shots"]):
            from .pelvis import trial
            return s,{"main":trial(s,m,d)},"main",None
        if motion_resume is not None and not task:
            s.motion_resume = motion_resume
        p = (s.retake(d["style"],settings,focus=direction) if task else
             s.plan(m["shots"],m["fps"],m["size"]))
        if motion_resume is not None and not task:
            del s.motion_resume
        from ..dance import finish
        if finish.dancing(p):           # MP31。取り込み素体の髪と裾
            p,_ = finish.apply(s,p)
        return s,{"main":p},"main",None
    except Exception:
        if s.R is not None:
            s.R.clear()
        raise


def views(s,p,f,path):
    from ..core.render import orbit,perspective,save as image
    from ..stage import with_look,grid,label
    s.R.clear()
    for part in s.base.parts.values():
        s.R.add(part,s.rig.i)
    s.R.pose(s.base,p.D,p.P,f,p.root[f],film.frame_of(p.w,f))
    cam_idx = next((k for k, c in enumerate(p.cams) if c.start <= f < c.start + c.n), None)
    if cam_idx is not None and (getattr(p, "stretch", None) or getattr(p, "smear", None)):
        q = p.shots[cam_idx]
        if q.get("stretch") or q.get("smear"):
            M = film.apply_deform(s.rig.matrices(p.D, p.P, f, p.root[f]), s.rig, p, q, f, include_foreshorten=False)
            s.R.bones(M)
    center = p.A["hips"][f].copy()
    size = (316,392)
    def cell(yaw,preset):
        _,v = orbit(center,yaw,4,4.6*s.scale*s.base.height/1.58)
        img = s.R.frame(v,perspective(29,size[0]/size[1]),s.sky,with_look(preset,s.look),
                        size,focus=center).copy()
        return label(img,f"{preset}   {yaw}°   f{f}")
    image(path,grid([[cell(yaw,k) for yaw in (0,45,90,180)] for k in ("toon","clay")]))


def meanwhile(work,frames,most=256*1024*1024):
    """work() を裏で動かし、終わるまでコマを先に描いておく → (work の答え, 先に描いた分も含めた全部のコマ)。
    先に描いた絵は most バイトまで持つ。どちらかで止まったら、裏の仕事が終わるのを待ってから、その理由を返す"""
    from concurrent.futures import ThreadPoolExecutor
    early = []
    with ThreadPoolExecutor(1) as pool:
        job = pool.submit(work)
        while not job.done() and sum(a.nbytes for a in early)<most:
            a = next(frames,None)
            if a is None:
                break
            early.append(np.array(a,copy=True))
        got = job.result()
    def rest():
        while early:                    # 渡した分から手放す
            yield early.pop(0)
        yield from frames
    return got,rest()


def output(s,plans,main,d,out,r,progress):
    p = plans[main]
    if "visibility" in d["tools"]:
        from ..film import output_match as match
        progress("本番視点の遮蔽を計測")
        if d["dialogue"]:
            from . import cast
            vis = cast.measure(s,plans,main,r)
            if any(q["state"] in ("時刻差","応答なし") for q in vis["responses"]):
                r["warnings"].append("台本の応答を確認")
        else:
            vis = match.visibility(match.Frames(s,p))
        r["visibility"] = vis
        for item in vis["targets"]:
            if item["result"] != match.PASS or item["not_measured"]:
                r["warnings"].append(item["target"]+" 遮蔽または未測定")
            for v in item["frames"]:
                if v["state"]!="測定" or v["visible"]<item["minimum"]:
                    message = "遮蔽" if v["state"]=="測定" else v["state"]
                    r["timeline"][v["frame"]]["alerts"].append(item["target"]+" "+message)
    if "glb" not in r and (d["glb"] or r["metrics"].get("changed_vertices") or r["metrics"].get("repaired") or r.get("settle",{}).get("applied") or r.get("handoff",{}).get("applied") or any(t["applied"] for t in r.get("pins",[]))):
        from ..film import output_match as match
        progress("人物GLBの全コマ照合")
        r["glb"] = {}
        for i,(name,q) in enumerate(plans.items()):
            path = out/("motion.glb" if name==main else f"actor{i}.glb")
            frames = match.Frames(dance.pair.view(s,q),q)
            match.write_glb(frames,path)
            data,_ = match.compare_glb(frames,path)
            r["glb"][name] = data
            if data["result"] != match.PASS:
                r["warnings"].append(name+" GLB "+data["result"])
        if d["task"] or getattr(s,"tool",None) is not None:
            from .. import scene_glb
            scene_glb.write(out/"scene.glb",s,motion=True)
    if d["video"]:
        from ..film import video
        progress("映像の描画")
        if len(plans)>1:
            from ..dialogue import Company
            frame = Company(s,plans,main).frame
        else:
            def frame(f):
                return s.draw(p,f)
        r["camera"] = dict(size=list(p.size),views=[
            [c.view[i].tolist(),float(c.fov(i))] for c in p.cams for i in range(c.n)])
        pictures = (frame(f) for f in range(p.F))
        beat = dance.sound(p,out/"beat.wav") if r.get("dance") else None
        if d["battle"]:
            from ..battle import sound
            (beat,r["battle_sound"]),pictures = meanwhile(lambda: sound.write(s,plans,p,out/"beat.wav"),pictures)
        r["video"] = video.write(out/"preview.mp4",pictures,p.fps,beat)
    if d["views"]:
        progress("主役の4方向を描画")
        f = d["view_frame"]
        if f is None:
            f = r["metrics"].get("key_frame",p.F//2)
        views(s,p,f,out/"views.png")
        r["view_frame"] = f


def run(project,plan,out=None,progress=lambda msg: None,*,numpy_surface_audit=False,motion_resume=None):
    path,c,d,authored,pace = compile_plan(project,plan)
    out = Path(out or ROOT/"work"/"MotionStudio"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")).resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError("空の出力先を指定してください。以前の結果は上書きしません")
    save(out/"plan.json",authored)
    progress("姿勢・接触・演技を計算")
    options = dict(motion_resume=motion_resume) if motion_resume is not None else {}
    s,plans,main,dialogue = solve(path,c,d,d["video"] or d["views"],**options)
    try:
        if numpy_surface_audit or d.get("stride_balance") or d.get("handoff"):
            s.numpy_surface_audit = True
        direct = None
        if d["edits"]:                  # MP27。解き終えた動きへ直接編集を重ねてから、同じ検査へ渡す
            from . import derive
            plans,direct = derive.apply(s,plans,main,d,dialogue,progress)
        progress("メッシュと骨の検査" if "audit" in d["tools"] else "姿勢の確定")
        p,report = inspect(s,plans[main],d)
        correction = feet = None
        extra = {}
        if d["pierce"] or d["touch"]:
            from . import corrections
            plans,extra = corrections.run(s,dict(plans,**{main:p}),main,d,report,progress)
            p = plans[main]
        if d["settle"]:
            from . import settle
            from .measure import timeline
            progress("支持足の高さを調整し全身を再検査")
            p,correction,feet = settle.apply(s,p,d,report,timeline(s,p))
        if d.get("support_step"):
            from . import support_step
            p,step_info,feet = support_step.apply(s,p,d,report,timeline(s,p))
        if d.get("ease_tracks"):
            from . import ease_tracks
            p,easing,feet = ease_tracks.apply(s,p,d,report,timeline(s,p))
        if d.get("stride_balance"):
            from . import stride_balance
            progress("足裏の接地と両足・重心の軌道を同時補正")
            p,stride_info,feet,correction = stride_balance.apply(s,p,d,report,timeline(s,p),correction)
        if d.get("handoff") or d.get("pins"):
            from .measure import timeline
            if len(plans)!=1 or any(v is not None for v in p.props):
                raise ValueError("支持点と布の区間補正は持ち物のない単独の動作に対応しています")
            if d.get("handoff"):
                from . import handoff
                progress("支持点の移動と両足の滑りを計測して補正")
                p,transfer,feet = handoff.apply(s,p,d,report,timeline(s,p))
            if d.get("pins"):
                from . import pin_layer
                progress("区間指定の表面追従を検査")
                p,pins = pin_layer.apply(s,p,d,report,timeline(s,p),progress)
                feet = None
        surface = None
        if d.get("skin_repair"):
            from ..production import skin_support
            progress("肌のつぶれを補正し、保護コマと全身、保存した頂点を再検査")
            p,surface = skin_support.apply(s,p,d,report,out)
            if surface["applied"]:
                feet = None
        elif d["surface"]:
            from . import patch
            progress("表面の局所補正と交差・輪郭・揺れ・GLBの比較")
            if isinstance(d["surface"],list):
                from .layers import surfaces
                p,surface = surfaces(s,p,d,report,out)
            else:
                p,surface = patch.apply(s,p,d,report,out)
            if surface["applied"]:
                feet = None
        plans[main] = p
        progress("主役の時系列を計測")
        r = measure(s,p,d,report,out,feet)
        # 部品名から身体の場所を推測しない。顔と全身の肌が同じ部品の場合がある。
        r["skin_collapses"] = [
            {"part":e["part"],"frame":e["frame"]} for e in (report or {}).get("after",[])
            if e.get("kind")=="collapse" and e.get("part") in s.base.parts
            and e["part"] not in getattr(s.base,"helpers",())
            and (part:=s.base.parts[e["part"]]).mats[part.mat[e["face"]]].role=="skin"]
        if d.get("handoff"):
            r["handoff"] = transfer
            if not transfer["applied"]:
                r["warnings"].append(transfer["reason"])
        if d.get("pins"):
            r["pins"] = pins
            r["warnings"].extend(t["id"]+"　"+t["reason"] for t in pins if not t["applied"])
        if getattr(s,"numpy_surface_audit",False):
            r["surface_audit"] = "numpy"
        if d.get("ease_tracks"):
            r["ease_tracks"] = easing
        if d.get("stride_balance"):
            r["stride_balance"] = stride_info
        if d.get("support_step"):
            r["support_step"] = step_info
            if not step_info["applied"]:
                r["warnings"].append("支持足の水平補正を保留　"+step_info["reason"])
        if "pelvis_trial" in p.report:
            r["pelvis_trial"] = p.report["pelvis_trial"]
            if not r["pelvis_trial"]["applied"]:
                r["warnings"].append("骨盤調整を戻しました　"+r["pelvis_trial"]["reason"])
        if dance.shots(c["movie"]):
            dance.note(r,dance.measure(s,p))
            if dance.pair.NAME in plans:
                dance.pair.note(r,s,plans,progress)
        if extra:
            corrections.note(r,extra)
        if surface is not None:
            r["surface"] = surface
            if surface["applied"]:
                r["glb"] = {main:surface.pop("verified")}
                layers = surface.get("layers",[surface])
                r["metrics"]["patch_frames"] = len({f for x in layers for f in x["attempts"][-1]["frames"]})
            else:
                if not surface.get("skipped"):
                    r["warnings"].append("表面補正を保留　"+surface["reason"])
        if correction is not None:
            r["settle"] = correction
            if correction["applied"]:
                r["metrics"]["settled"] = len(correction["changes"])
                for row,drop in zip(r["timeline"],correction["waist_drop_mm"]):
                    row["waist_drop_mm"] = drop
                for change in correction["changes"]:
                    r["timeline"][change["frame"]]["sole"][change["side"]]["before_mm"] = change["before_mm"]
            else:
                r["warnings"].append("接地補正を保留　"+correction["reason"])
        r.update(studio=1,project=str(path),plan=authored,pace=pace,main=main,frames=p.F,fps=p.fps,
                 cuts=film.shot_frames(p.shots,p.fps),quality="未確認",tools=d["tools"],
                 notes=["重心と角度は最終姿勢。人体運動の床反力は演出前の元動作。",
                        "靴底の移動は支持面基準。筋推定の運搬物は握り中心の質点。意図は作者の指定。",
                        "会話の遮蔽は全役。身体の計測と4方向の図は主役。採否は映像と各検査の未測定欄を確認。"])
        if d["daily"]:
            from ..daily import studio
            studio.note(r,s,plans)
        if d["battle"]:
            from ..battle import studio
            studio.note(r,s,plans,progress)
        if pace["rate"]!=1:
            r["effective_plan"] = d
        if direct:
            r["direct"] = direct
            for who,rows in direct["objects"].items():
                for q in rows:
                    r["warnings"].append(f"直接編集で {who} の {q['part']} が {q['object']} と交差　{q['first']}〜{q['last']} コマ")
                    if who==main:
                        for f in range(q["first"],q["last"]+1):
                            r["timeline"][f]["alerts"].append(f"{q['part']} と {q['object']} の新しい交差")
        if d["acting"]:
            from ..acting import ground
            r["acting"] = dialogue.pop("acting") if dialogue else p.report["acting"]
            for who,row in r["acting"].items():
                r["warnings"].extend(f"{who} {q['戻した影響']}を戻した（{'カット'+q['カット']+'、' if q.get('カット') else ''}{'{}〜{}コマだけ、'.format(*q['範囲']) if q.get('範囲') else ''}{q['部位']}）" for q in row["reverted"])
                r["warnings"].extend(f"{who} {q}" for q in ground.notes(row.get("ground"),(d["acting"].get("感情") or {}).get(who,())))
        if dialogue:
            r["dialogue"] = dialogue
            if not dialogue["ok"]:
                r["warnings"].append("会話の拘束を確認")
        from ..core import worn
        from ..dance import finish as swing
        from ..move import contact
        # 設定を骨と形から作った人物は、この動きで実際に計算した時だけ「当たりあり」とする（日常動作のように、揺れを別に解く場面では計算しない）
        guess = not s.base.chains and bool((contact.config(s.base) or {}).get("inferred"))
        held = bool(s.base.chains) or swing.bindings(s.base) and (not guess or "ipc" in p.report)
        r["warnings"].extend(worn.notes(s.base,s.base.chains or swing.rows(s.base),held))
        from ..acting import hands
        got = p.report.get("hands") or {}
        cuts = film.shot_frames(p.shots,p.fps)
        real = np.abs(p.motion_clock-np.arange(p.F)).max()<.5    # 止め・緩急のある映像では、手を止めた区間のコマが合わない
        props = p.props or []
        still = [k for k in range(len(cuts)) if (d["task"] and not d["dialogue"]) or d["daily"] or d["battle"] or k<len(props) and props[k] is not None]
        found = hands.inspect(s.rig,p.D,[(a,b-a) for a,b in cuts],p.fps,still,got.get("touch",()) if real else ())
        r["hands"] = dict(got,found=found)
        r["warnings"].extend(got.get("notes",[])+hands.lines(found))
        skipped = (p.report.get("dance_swing") or {}).get("contact_skipped")
        if skipped:
            r["warnings"].append("布と体の当たりを計算できませんでした　"+skipped)
        if "gait" in r:
            from .gait_view import chart
            from .gait_surface import worst
            actor = c["character"]
            r["gait"].update(base=actor.get("base"),body=actor.get("body"),scale=float(s.scale),
                units=dict(world="m",offset="mm",angles="deg",time="s",load="BW"),
                clock="0起点。source_time_frame は元動作の小数コマ、source は支持を読む最近傍、frame は出力")
            f = d["view_frame"]
            if f is None:
                f = max(range(p.F),key=lambda i:(worst(r["timeline"][i])[1] or {}).get("max",0))
            chart(r,f).save(out/"gait.png")
            r["gait"].update(image="gait.png",frame=f)
            if all("upper" in row for row in r["timeline"]) and any(
                    sd in row["scapula"] for row in r["timeline"] for sd in "LR"):
                peak = max(r["timeline"],key=lambda row:max(row["scapula"]["up_"+sd+"_deg"] or 0 for sd in "LR"))
                chart(r,peak["frame"],mode=4).save(out/"scapula.png")
                r["gait"].update(scapula_image="scapula.png",scapula_frame=peak["frame"])
                r["notes"].append(r["gait"]["scapula_method"])
            r["notes"].extend([r["gait"]["axes"],r["gait"]["load"]])
            if d["views"]:
                d = dict(d,view_frame=f)
        output(s,plans,main,d,out,r,progress)
        if "glb" in r and not d["glb"]:
            r["notes"].append("修正した人物を motion.glb に自動保存し、再読込を行いました。")
        save(out/"result.json",r)
        return dict(out=str(out),frames=p.F,fps=p.fps,pace=pace,metrics=r["metrics"],warnings=r["warnings"],
                    quality="未確認",checked=False,
                    ok=all(x["result"]=="合格" for x in r.get("glb",{}).values()),executed=True)
    finally:
        if s.R is not None:
            s.R.clear()
