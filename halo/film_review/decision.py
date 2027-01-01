"""作品・版・試写が一致した場合に限り、人の判断を再探索へ渡す。"""
from collections import Counter, defaultdict
from pathlib import Path
from ..production.execute import save
from ..reconsider.history import digest, read, plan


def collect(folder):
    job,studio,_ = plan(folder)
    data = read(folder/"result.json")
    source = Path(data["source"])
    if digest(source)!=read(folder/"history.json")["input"]:
        raise ValueError("比較元のGLBが変わりました")
    before = source.with_name("preview.mp4")
    after = folder/"preview.mp4"
    return dict(input=job["input"],studio=job["studio"],project=job["project"],
                history=digest(folder/"history.json"),before=digest(before),after=digest(after)),job,studio


def classify(screen,close,job,extra=()):
    by_part = defaultdict(list)
    for row in screen["rows"]:
        by_part[row["part"]].append(row)
    zoom = {c["wide"]["part"]:c for c in close}
    cuts = {a for a,n in screen.get("cuts",[])}
    targets = {k for f,k in job["surface"]+job["wing"]}|{k for k,w in job["inside"]}
    groups = []
    for k in sorted(set(by_part)|targets|set(extra)):
        rows = by_part[k]
        cases = Counter(r["status"] for r in rows)
        # 同じ面が隣り合うコマでも見えるときだけ、画面で持続する問題として優先する。
        seen = {(r["face"],r["frame"]) for r in rows if r["status"]=="visible"}
        persistent = {t for i,f in seen if (i,f+1) in seen and f+1 not in cuts for t in (f,f+1)}
        auto_frames = sorted(f for f,part in job["surface"] if k==part and f in persistent)
        detail = zoom.get(k)
        reason = "defer"
        if k in job["exclude"]:
            reason = "protected"
        elif cases["unstable"] or cases["unknown"] or (detail and detail["detail"]["status"] in ("unseen","unknown")):
            reason = "uncertain"
        elif k.startswith(("Lash.","Socket.","背中の羽","Halo_Hair")):
            reason = "design"
        elif auto_frames:
            reason = "retry"
        elif seen or (detail and detail["detail"]["status"]=="visible"):
            reason = "inspect"
        groups.append(dict(part=k,total=len(rows),cases=dict(cases),reason=reason,available=k in targets,auto_frames=auto_frames if reason=="retry" else [],
                           peak=max((r.get("px",0) for r in rows),default=0)))
    return groups


def decide(sheet,answer,token):
    if answer.get("version")!=token:
        raise ValueError("別の版への回答です")
    stage = answer.get("direction")
    middle = answer.get("middle")
    final = answer.get("final")
    if stage not in ("wait","keep","revise") or middle not in ("wait","iterate","finish","revise") or final not in ("wait","accept","revise"):
        raise ValueError("採否が不正です")
    if (stage!="keep" and middle!="wait") or (middle!="finish" and final!="wait"):
        raise ValueError("前の段階の判断が必要です")
    choices = answer.get("parts")
    if not isinstance(choices,dict) or set(choices)!={x["part"] for x in sheet["groups"]}:
        raise ValueError("部品の範囲が一致しません")
    selected,locked,automatic = [],[],{}
    for row in sheet["groups"]:
        k = row["part"]
        mode = choices[k]
        if mode not in ("auto","protect","try") or (mode=="try" and (
                not row["available"] or row["reason"]=="protected" or middle!="iterate")):
            raise ValueError("再試行の範囲を確認してください")
        if mode=="protect":
            locked.append(k)
        elif mode=="try" or (mode=="auto" and row["reason"]=="retry" and middle=="iterate"):
            selected.append(k)
            if mode=="auto":
                automatic[k] = row["auto_frames"]
    if "revise" in (stage,middle,final):
        state = "revision_requested"
    elif stage=="wait":
        state = "direction_pending"
    elif middle=="wait":
        state = "middle_pending"
    elif middle=="iterate":
        state = "retry" if selected else "no_target"
    elif final=="wait":
        state = "final_pending"
    else:
        state = "visual_accepted"
    return dict(state=state,targets=selected,protect_parts=locked,automatic=automatic,
                visual_accepted=state=="visual_accepted",technical_ok=sheet["technical_ok"],
                ok=state=="visual_accepted" and sheet["technical_ok"])


def restrict(job,approved,frames):
    scope = set(approved["targets"])-set(job["exclude"])-set(approved["protect_parts"])
    locked = set(job["protect"])|set(frames)
    automatic = approved["automatic"]
    def allowed(k,f):
        return k in scope and f not in locked
    # 今回だけ見送る部品は、次回も引き継ぐ保護指定と分ける。
    result = dict(job,protect=sorted(locked),exclude=sorted(set(job["exclude"])|set(approved["protect_parts"])),
                  surface=[(f,k) for f,k in job["surface"] if allowed(k,f) and (k not in automatic or f in automatic[k])],
                  wing=[(f,k) for f,k in job["wing"] if k not in automatic and allowed(k,f) and allowed(k,f+1)],
                  inside=[(k,w) for k,w in job["inside"] if k not in automatic and (allowed(k,int(w[2])) or allowed(k,int(w[2])+1))])
    for name in job["withdraw"]:
        result[name] = []
    return result


def apply(folder,review,answer,out,execute=False):
    binding,job,record = collect(folder)
    sheet = read(review/"review.json")
    if binding!=sheet["binding"] or any(digest(review/k)!=v for k,v in sheet["evidence"].items()):
        raise ValueError("試写または検査内容が変わりました。再評価してください")
    decision = decide(sheet,answer,digest(review/"review.json"))
    frames = answer.get("protect",[])
    if not isinstance(frames,list) or any(type(f)!=int or not 0<=f<record["frames"] for f in frames):
        raise ValueError("保護コマが範囲外です")
    selection = restrict(job,decision,frames)
    if decision["state"]=="retry" and not any(selection[k] for k in ("surface","wing","inside")):
        decision.update(state="no_target",targets=[])
    if execute and decision["state"]!="retry":
        raise ValueError("自動補正を進める対象がありません")
    out.mkdir(parents=True,exist_ok=False)
    save(out/"response.json",answer)
    save(out/"decision.json",decision)
    save(out/"plan.json",selection)
    if execute:
        from tempfile import TemporaryDirectory
        from ..core.replay import Replay
        from ..production.sweep import Poses
        from ..reconsider import pipeline,report
        from .build import prepare
        dest = out/"candidate"
        dest.mkdir()
        record["plan"]["protect"] = selection["protect"]
        src = Path(job["source"])
        save(dest/"plan.json",selection)
        arcs = read(folder/"arcs.json")
        with TemporaryDirectory(dir=dest) as temp:
            changed = pipeline.solve(Poses(src,Replay(src),Path(temp)),src,dest,record,arcs,selection)
        if not changed:
            decision["state"] = "stalled"
        else:
            pipeline.validate(dest,record,arcs,changed,ignored=selection["ignored"])
            report.render(dest,selection,record)
            result = report.publish(dest,selection,record)
            prepare(dest,out/"review")
            decision["state"] = "candidate_pending" if result["improved"] else "stalled"
        save(out/"decision.json",decision)
    return decision
