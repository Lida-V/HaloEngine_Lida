# Copyright (c) 2026 Lida
"""MP23。同じ課題を複数の体型で解き、正常・故障・未測定を分けて残す。直す前と後は同じ条件のときだけ比べる。

python -m halo motion-bodies suite.json --out work/…      全部の体型×課題
python -m halo motion-bodies --compare 前 後 --out 比較.json
python -m halo motion-bodies --open 結果/体型/課題 --frame 30   編集机の表示でそのコマを開く
"""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from ..core.geom import ROOT
from . import checks,design,faults
from .checks import BAD,NONE,NOTE,OK,OUT

SUITE = ROOT/"projects/motion_bodies/suite.json"
STATES = (OK,NOTE,BAD,NONE,OUT)
CODE = ("move","motion_studio","film","creature")       # 計算が変わったかを知るための記録
NOT_TESTED = ["人物どうし・衣装どうし・背景との貫通（MP25・MP26）","筋の負荷（MP08・MP20 は --plan の muscle で別に調べる）","映像での印象"]


def read(path):
    path = Path(path).resolve()
    q = design.read(path)
    if q.get("版")!=1 or set(q)-{"版","作品","体型","課題"} or not q.get("体型") or not q.get("課題"):
        raise ValueError("試験の設計には 版（1）・作品・体型・課題 が必要です")
    for name,b in q["体型"].items():
        if not isinstance(b,dict) or set(b)-{"素体","身長m","人物"} or not ("素体" in b or "人物" in b):
            raise ValueError(f"体型 {name}：素体（または人物）と身長m を指定してください")
    for name,t in q["課題"].items():
        if not isinstance(t,dict) or set(t)-{"作品","カット","設計","運搬","演技","会話","配置","故障","基準","計測"}:
            raise ValueError(f"課題 {name} の項目を確認してください")
        if ("設計" in t)==("カット" in t):
            raise ValueError(f"課題 {name}：カットか設計のどちらか一つを指定してください")
        if t.get("配置","体格比") not in ("体格比","固定"):
            raise ValueError(f"課題 {name}：配置は 体格比 か 固定")
        for f in t.get("故障",[]):
            kind = f if isinstance(f,str) else f.get("種類")
            if kind not in faults.KINDS:
                raise ValueError(f"課題 {name}：故障の種類 {kind}")
    if any(set(n)&set('\\/:*?"<>|') or not n.strip() for n in [*q["体型"],*q["課題"]]):
        raise ValueError("体型・課題の名前に、ファイル名に使えない記号があります")
    return path,q


def person(body):
    c = deepcopy(body.get("人物") or dict(base=body["素体"],hair=dict(style="none"),outfit=dict(type="none")))
    if "身長m" in body:
        c.setdefault("body",{})["height"] = body["身長m"]
    return c


def fit_world(raw,plan,k):
    """家具・道具・相手の立ち位置を、体格の比 k で置き直す。道具そのものの大きさは変えない。"""
    for item in raw.get("world",{}).get("items",[]):
        for q in [item,*item.get("layout",{}).values()]:
            if "at" in q:
                q["at"] = [round(v*k,6) for v in q["at"]]
            if "lift" in q:
                q["lift"] = round(q["lift"]*k,6)
    if plan.get("task") and plan["task"].get("置き先m"):
        plan["task"]["置き先m"] = [round(v*k,6) for v in plan["task"]["置き先m"]]
    for role in ((plan.get("dialogue") or {}).get("配置") or {}).values():
        role["place"] = [round(v*k,6) for v in role["place"]]


def compose(path,suite,body,task):
    """体型と課題から、作品と設計を作る。元のファイルは読むだけ。"""
    b,t = suite["体型"][body],suite["課題"][task]
    folder = path.parent
    source = (folder/(t.get("作品") or suite["作品"])).resolve()
    raw = design.read(source)
    base_height = ((raw.get("character") or {}).get("body") or {}).get("height",1.58)
    raw["character"] = person(b)
    raw["name"] = "motion-bodies"
    if "設計" in t:
        plan = design.read(folder/t["設計"])
    else:
        plan = deepcopy(design.DEFAULTS)|dict(shots=deepcopy(t["カット"]))
    for k,label in (("task","運搬"),("intent","演技"),("dialogue","会話")):
        if label in t:
            plan[k] = design.read(folder/t[label])
    plan |= dict(tools=t.get("計測",["body","contact","audit"]),video=False,views=False,glb=False)
    for item in raw.get("world",{}).get("items",[]):        # 置き場所を移しても読める形へ
        if item.get("type")=="asset":
            f = Path(item["file"])
            if not f.is_absolute():
                f = next((p for p in (source.parent/f,ROOT/f) if p.is_file()),f)
            item["file"] = str(f)
    k = b.get("身長m",base_height)/base_height
    if t.get("配置","体格比")=="体格比" and abs(k-1)>1e-9:
        fit_world(raw,plan,k)
    # カメラは体格の比で合わせ、どの体型も画面の同じ大きさに写す
    if abs(k-1)>1e-9:
        for shot in plan["shots"]:
            cam = shot.get("camera") or {}
            if isinstance(cam.get("target"),list):
                cam["target"] = [round(v*k,6) for v in cam["target"]]
            if "distance" in cam:
                cam["distance"] = round(cam["distance"]*k,6)
    return raw,plan


def digest(data):
    return hashlib.sha256(json.dumps(data,ensure_ascii=False,sort_keys=True,default=str).encode()).hexdigest()[:16]


def files(paths):
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(p.name.encode()+p.read_bytes())
    return h.hexdigest()[:16]


def conditions(s,p,config,plan,suite,body,task):
    """試験の条件。前後を比べる前に、これが同じかを見る。"""
    from ..move.shape import of
    from .joints import NEEDED,missing
    rig,k = s.rig,s.scale
    H = lambda n: rig.H[rig.i[n]]*k
    far = lambda *n: round(float(sum(np.linalg.norm(H(a)-H(b)) for a,b in zip(n,n[1:]))),4)
    lost = missing(rig)
    build = dict(height_m=round(s.base.height*k,4))
    if not lost:
        build.update(leg_m=far("UpperLeg.L","LowerLeg.L","Foot.L"),arm_m=far("UpperArm.L","Forearm.L","Hand.L"),
                     shoulder_m=far("UpperArm.L","UpperArm.R"),hip_m=far("UpperLeg.L","UpperLeg.R"),
                     sole_m=round((of(rig).tip-of(rig).heel)*k,4),heel_pitch_deg=round(of(rig).pitch,2),guessed=list(of(rig).guessed))
    name = config["character"]["base"]
    data = [f for f in (ROOT/"assets/base"/name).glob("*") if f.suffix in (".npz",".json")]
    wear = sorted(n for n,q in s.base.parts.items() if len(q.T) and any(m.visible for m in q.mats))
    # 後から増えた項目は、使っていなければ以前の記録と同じ条件とみなす
    plan = {k:v for k,v in plan.items() if k not in ("pierce","touch","contacts") or v}
    camera = [[np.round(c.view,6).tolist(),[round(float(c.fov(i)),6) for i in range(c.n)]] for c in p.cams]
    same = dict(体格=build|dict(素体=name,data=files(data)),服=dict(parts=wear,character=digest(config["character"])),
                骨=dict(count=len(rig.names),missing=lost,needed=len(NEEDED),helpers=sorted(n for n in rig.names if n.startswith(("KneeBend","ElbowBend")))),
                カメラ=dict(size=list(p.size),digest=digest(camera)),時間=dict(fps=p.fps,frames=p.F,cuts=checks.cuts(p)),
                課題=dict(name=task,digest=digest([suite["課題"][task],config["world"],plan])))
    code = {n:files((ROOT/"halo"/n).glob("*.py")) for n in CODE}
    return dict(body=body,same=same,code=code)


def reproduce(r,path):
    """保存済みの結果と、全コマの関節の位置・出来事の時刻・カメラを照合する。"""
    if not Path(path).is_file():
        return checks.result(state=NONE,reason=f"基準の結果がありません {path}")
    from ..core.coords import m_to_mm
    ref = design.read(path)
    if (ref["frames"],ref["fps"])!=(r["frames"],r["fps"]):
        return checks.result(state=BAD,reason=f"長さが違う 基準 {ref['frames']}コマ・{ref['fps']}fps")
    keys = [k for k,v in ref["timeline"][0].items() if isinstance(v,list) and len(v)==3 and k in r["timeline"][0]]
    A,B = (np.array([[row[k] for k in keys] for row in q["timeline"]]) for q in (ref,r))
    gap = m_to_mm(np.linalg.norm(A-B,axis=2))
    f,j = np.unravel_index(gap.argmax(),gap.shape)
    events = [] if gap[f,j]<.01 else [dict(kind="reproduce",bone=keys[j],first=0,last=r["frames"]-1,frame=int(f),value=round(float(gap[f,j]),4),
        limit=.01,unit="mm",grade=BAD,text=f"基準から {keys[j]} が {gap[f,j]:.3f}mm ずれる")]
    differ = [k for k in ("events","camera","cuts") if k in ref and k in r and ref[k]!=r[k]]
    if differ:
        events.append(dict(kind="reproduce",bone="全身",first=0,last=r["frames"]-1,frame=0,value=len(differ),limit=0,unit="項目",grade=BAD,text="基準と違う項目 "+"・".join(differ)))
    return checks.result(events,frames=int(len(A)),bones=len(keys),max_mm=round(float(gap.max()),5),reference=str(path))


def matches(found,expect):
    """入れた故障と同じ検査・部位で、コマが重なる物。"""
    a,b = expect["frames"][0],expect["frames"][-1]
    return [e for e in found[expect["check"]]["events"] if e.get("bone")==expect["bone"] and e["first"]<=b+1 and e["last"]>=a-1]


def note(r,found,who=""):
    """編集机の「注意の一覧」から、最悪のコマへ飛べるようにする。"""
    for name,v in found.items():
        for e in v["events"]:
            if name!="体の作り":
                r["timeline"][e["frame"]]["alerts"].append(f"{who}{name}　{e['text']}   [{e['first']}〜{e['last']}]")


def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(design.encode(data),"utf8")


def failed(folder,body,task,reason,seconds):
    """解けなかった組み合わせ。全部を未測定として残す。"""
    found = {k:checks.result(state=NONE,reason=reason) for k in checks.ORDER}
    row = dict(body=body,task=task,state=NONE,solved=False,reason=reason,seconds=round(seconds,1),checks=found,faults=[])
    write(folder/"trial.json",row)
    return row


def run_case(path,suite,body,task,folder,repair=False,images=False,say=lambda m:None,extra=()):
    """1つの体型×課題。結果のフォルダは、そのまま Motion Studio の結果として開ける。"""
    from . import measure,session
    t0 = time.time()
    folder.mkdir(parents=True,exist_ok=True)
    raw,plan = compose(path,suite,body,task)
    write(folder/"project.json",raw)
    write(folder/"plan.json",plan)
    try:
        project,config,d,authored,pace = design.compile_plan(folder/"project.json",plan)
        s,plans,main,dialogue = session.solve(project,config,d,images)
    except ValueError as err:       # 届かない・骨がない等。別の体型の試験は続ける
        return failed(folder,body,task,str(err),time.time()-t0)
    p = first = plans[main]
    say("面の検査")
    p,report = measure.inspect(s,p,d)
    fix = None
    if repair:
        from . import restore
        say("関節と支持の補正")
        p,fix = restore.apply(s,p,protect=d["protect"])
        if fix["applied"]:
            from ..move import audit
            report = dict(report or {},after=audit.audit(s,p)[0]["after"])
    plans[main] = p
    more = {}
    if extra:                       # MP25・26
        from . import corrections
        plans,more = corrections.run(s,plans,main,dict(d,pierce="pierce" in extra,touch="touch" in extra),report,say)
        p = plans[main]
    from . import contact
    rows = measure.timeline(s,p)
    trace = contact.trace(s,p,rows)
    r = measure.measure(s,p,d,report,folder,trace)
    found,_ = checks.judge(s,p,rows,found=report["after"] if report else None,trace=trace)
    others = {}
    for who,q in plans.items():
        if who!=main:
            others[who],_ = checks.judge(s,q,measure.timeline(s,q))
            others[who] |= {k:checks.result(state=NONE,reason="主役以外の面は調べない") for k in ("面の破綻","体の作り")}
    r["camera"] = dict(size=list(p.size),views=[[c.view[i].tolist(),float(c.fov(i))] for c in p.cams for i in range(c.n)])
    r.update(studio=1,project=str(project),plan=authored,pace=pace,main=main,frames=p.F,fps=p.fps,cuts=[[a,n] for _,a,n in checks.cuts(p)],
             quality="未確認",tools=d["tools"],notes=["MP23 体型別の試験。未測定の項目は trial.json に理由があります。"])
    reference = suite["課題"][task].get("基準",{}).get(body)
    if reference and not (fix and fix["applied"]) and not any(q.get("steps") for q in more.values()):      # 直した動きは、直す前の基準とは比べない
        ref = design.read(path.parent/reference) if (path.parent/reference).is_file() else None
        if ref is not None and "events" in ref and "events" not in r:
            r["events"] = p.report["grasp"]["events"]
        found["基準との照合"] = reproduce(r,(path.parent/reference).resolve())
    note(r,found)
    for who,q in others.items():
        note(r,q,who+"：")
    if more:
        corrections.note(r,more)
    write(folder/"result.json",r)
    row = dict(body=body,task=task,state=checks.overall(found),solved=True,frames=p.F,fps=p.fps,
               conditions=conditions(s,p,config,d,suite,body,task),checks=found,others=others,faults=[],not_tested=NOT_TESTED)
    if fix is not None:
        row["repair"] = fix
    row.update(more)
    if any(e["grade"]==BAD for e in (more.get("touch") or {}).get("events",[])):    # 物や背景へ入ったままなら、体の検査が正常でも故障
        row["state"] = BAD
    if images:
        from .bodies_view import safe,strip
        say("故障の図")
        done = set()
        steps = [(e["bone"],e["frame"],e["text"]) for e in fix["steps"]] if fix and fix["applied"] else []
        events = [(e["bone"],e["frame"],e["text"]) for v in found.values() for e in v["events"] if e["grade"]==BAD and "bone" in e and e["bone"] in s.rig.i]
        for bone,f,text in steps:
            strip(s,[("補正前",first,f),("補正後",p,f)],folder/"図"/(safe(f"{f:03} 補正 {text}")+".png"),bone)
        for bone,f,text in events:
            if (bone,f) not in done and len(done)<4:
                done.add((bone,f))
                strip(s,[("この動き",p,f)],folder/"図"/(safe(f"{f:03} {text}")+".png"),bone)
    for spec in suite["課題"][task].get("故障",[]):
        name = spec if isinstance(spec,str) else spec["種類"]
        say("故障例 "+name)
        try:
            q,expect = faults.inject(s,p,spec)
        except ValueError as err:
            row["faults"].append(dict(name=name,state=NONE,reason=str(err)))
            continue
        bad,_ = checks.judge(s,q,measure.timeline(s,q))
        hit = matches(bad,expect)
        extra = [dict(check=e["check"],text=e["text"],frame=e.get("frame")) for e in checks.worse(found,bad) if e["check"] not in (expect["check"],"面の破綻","体の作り")]
        out = dict(name=name,expect=expect,detected=bool(hit),state="検出" if hit else "見逃し",hits=hit,also=extra[:12])
        if repair:
            say("故障例の補正 "+name)
            fixed,info = restore.apply(s,q,protect=d["protect"])
            after,_ = checks.judge(s,fixed,measure.timeline(s,fixed))
            out["repair"] = dict(applied=info["applied"],steps=info["steps"],left=[e for e in matches(after,expect) if e["grade"]==BAD],surface=info.get("surface"),        # 面は restore が直しの前後で数えている
                                 worse=[e for e in checks.veto(found,after) if e["check"] not in ("面の破綻","体の作り")],blocked=info["blocked"],
                                 distance_mm=distance(s,p,fixed),kept=info.get("kept"))
            if images:
                f = expect["frames"][len(expect["frames"])//2]
                strip(s,[("元の動き",p,f),("故障を\n入れた物",q,f),("補正後",fixed,f)],folder/"図"/(safe(f"故障例 {name}")+".png"),expect["bone"])
        elif images:
            f = expect["frames"][len(expect["frames"])//2]
            strip(s,[("元の動き",p,f),("故障を\n入れた物",q,f)],folder/"図"/(safe(f"故障例 {name}")+".png"),expect["bone"])
        row["faults"].append(out)
    row["seconds"] = round(time.time()-t0,1)
    write(folder/"trial.json",row)
    if s.R is not None:
        s.R.clear()
    return row


def distance(s,p,q):
    """故障を入れる前の姿勢から、直した姿勢までの、体の骨の位置の最大の差"""
    from ..core.coords import m_to_mm
    from .joints import NEEDED,label
    ids = [s.rig.i[n] for n in NEEDED if n in s.rig.i]
    gap = m_to_mm(np.linalg.norm(p.P[ids]-q.P[ids],axis=2)*s.scale)
    i,f = np.unravel_index(gap.argmax(),gap.shape)
    return dict(mm=round(float(gap[i,f]),3),bone=label(s.rig.names[ids[i]]),frame=int(f))


def child(path,out,body,tasks,repair,images,extra=()):
    """体型ごとに別の処理で動かす。1つが止まっても、ほかの体型は残る。"""
    cmd = [sys.executable,"-m","halo","motion-bodies",str(path),"--out",str(out),"--one",body,"--tasks",*tasks]
    cmd += ["--joints"]*repair+["--images"]*images+["--"+k for k in extra]
    env = dict(os.environ,PYTHONIOENCODING="utf-8",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",PYTHONPATH=str(ROOT))
    log = (out/body/("記録_"+tasks[0]+".txt"))
    log.parent.mkdir(parents=True,exist_ok=True)
    return subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log.open("wb"),stderr=subprocess.STDOUT,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0)),log


def run(path,out,bodies=None,tasks=None,jobs=3,repair=False,images=False,extra=()):
    path,suite = read(path)
    out = Path(out).resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError("空の出力先を指定してください。以前の結果は上書きしません")
    bodies = list(suite["体型"]) if bodies is None else bodies
    tasks = list(suite["課題"]) if tasks is None else tasks
    for n in bodies:
        if n not in suite["体型"]:
            raise ValueError(f"体型がありません {n}")
    for n in tasks:
        if n not in suite["課題"]:
            raise ValueError(f"課題がありません {n}")
    out.mkdir(parents=True,exist_ok=True)
    write(out/"suite.json",suite)
    # 重い課題（会話・運搬）は1つずつ、軽い課題は体型ごとにまとめる
    heavy = [n for n in tasks if "設計" in suite["課題"][n] or "運搬" in suite["課題"][n]]
    light = [n for n in tasks if n not in heavy]
    waiting = [(b,g) for g in ([light] if light else [])+[[n] for n in heavy] for b in bodies]
    active,logs = [],[]
    while waiting or active:
        while waiting and len(active)<jobs:
            b,g = waiting.pop(0)
            active.append((b,g,*child(path,out,b,g,repair,images,extra)))
        time.sleep(.3)
        for item in [q for q in active if q[2].poll() is not None]:
            active.remove(item)
            b,g,proc,log = item
            for n in g:
                if not (out/b/n/"trial.json").is_file():
                    text = log.read_text("utf8",errors="replace").strip().splitlines()
                    failed(out/b/n,b,n,"計算が途中で止まりました："+(text[-1] if text else f"終了値 {proc.returncode}"),0)
    return summarize(out,bodies,tasks)


def load(out):
    """結果フォルダ → {(体型, 課題): trial}"""
    rows = {}
    for f in sorted(Path(out).glob("*/*/trial.json")):
        r = design.read(f)
        rows[r["body"],r["task"]] = r
    if not rows:
        raise ValueError(f"体型別の試験の結果がありません {out}")
    return rows


def lists(row):
    q = dict(正常=[],注意=[],故障=[],未測定=[],対象外=[])
    for name,v in row["checks"].items():
        q[v["state"]].append(name if v["state"] in (OK,) else dict(check=name,**({} if "reason" not in v else dict(reason=v["reason"])),
            events=[dict(text=e["text"],first=e["first"],last=e["last"],frame=e["frame"],where=e.get("bone",e.get("part"))) for e in v["events"]]))
    return q


def summarize(out,bodies,tasks):
    rows = load(out)
    table = {}
    for b in bodies:
        table[b] = {}
        for n in tasks:
            r = rows[b,n]
            found = [f for f in r["faults"] if f["state"]!=NONE]
            table[b][n] = dict(state=r["state"],folder=f"{b}/{n}",**lists(r),
                faults=dict(tried=len(found),detected=sum(f["detected"] for f in found),missed=[f["name"] for f in found if not f["detected"]],
                            not_tried=[dict(name=f["name"],reason=f["reason"]) for f in r["faults"] if f["state"]==NONE]),
                **({} if r["solved"] else dict(reason=r["reason"])))
    cells = [c for t in table.values() for c in t.values()]
    fixes = [(r,f["name"],f["repair"]) for r in rows.values() for f in r["faults"] if f.get("repair")]
    cured = lambda q:q["applied"] and not q["left"] and not q["worse"]
    total = dict(cases=len(cells),states={k:sum(c["state"]==k for c in cells) for k in (OK,NOTE,BAD,NONE)},
                 faults=dict(tried=sum(c["faults"]["tried"] for c in cells),detected=sum(c["faults"]["detected"] for c in cells),
                             not_tried=sum(len(c["faults"]["not_tried"]) for c in cells)))
    if any("repair" in r for r in rows.values()):
        total["repairs"] = dict(tried=len(fixes),cured=sum(cured(q) for *_,q in fixes),
            left=[dict(body=r["body"],task=r["task"],name=n,reasons=sorted({x for b in q["blocked"] for x in b["reasons"]})) for r,n,q in fixes if not cured(q)],
            own=[dict(body=r["body"],task=r["task"],steps=[f"{x['text']} → {x['how']}" for x in r["repair"]["steps"]],
                      blocked=[dict(text=x["text"],reasons=x["reasons"]) for x in r["repair"]["blocked"]]) for r in rows.values() if r.get("repair") and (r["repair"]["steps"] or r["repair"]["blocked"])])
    result = dict(bodies=bodies,tasks=tasks,total=total,table=table,not_tested=NOT_TESTED,quality="未確認")
    write(Path(out)/"summary.json",result)
    from . import bodies_view
    bodies_view.page(Path(out),result,rows)
    return result


def compare(a,b):
    """直す前 a と後 b。体格・服・骨・カメラ・fps・課題が同じ組だけ比べる。"""
    A,B = load(a),load(b)
    cases = []
    for k in sorted(A.keys()|B.keys()):
        row = dict(body=k[0],task=k[1])
        cases.append(row)
        if k not in A or k not in B:
            row.update(compared=False,reason="片方にしかない")
            continue
        x,y = A[k],B[k]
        if not (x["solved"] and y["solved"]):
            row.update(compared=False,reason=f"解けていない　前 {x.get('reason','解けた')}／後 {y.get('reason','解けた')}")
            if x["solved"]!=y["solved"]:
                row["worse" if x["solved"] else "solved"] = [dict(check="全体",text=row["reason"])] if x["solved"] else True
            continue
        differ = [n for n,v in x["conditions"]["same"].items() if v!=y["conditions"]["same"][n]]
        if differ:
            row.update(compared=False,reason="条件が違う　"+"・".join(differ))
            continue
        worse,better = checks.worse(x["checks"],y["checks"]),checks.worse(y["checks"],x["checks"])
        row.update(compared=True,worse=worse,better=better,state=[x["state"],y["state"]],
                   code=[n for n in x["conditions"]["code"] if x["conditions"]["code"][n]!=y["conditions"]["code"].get(n)])
    return dict(before=str(a),after=str(b),compared=sum(c["compared"] for c in cases),skipped=[c for c in cases if not c["compared"]],
                worse=sum(len(c.get("worse",[])) for c in cases),better=sum(len(c.get("better",[])) for c in cases),cases=cases,
                ok=all(c["compared"] and not c["worse"] for c in cases),quality="未確認")


def register(add):
    x = add("motion-bodies",command,"同じ動きを複数の体型で試験し、正常・故障・未測定を分ける",False)
    x.add_argument("suite",nargs="?",type=Path,default=SUITE,help="体型と課題のJSON（省略時は projects/motion_bodies/suite.json）")
    x.add_argument("--out",type=Path,help="結果の新しいフォルダ")
    x.add_argument("--bodies",nargs="+",help="この体型だけ")
    x.add_argument("--tasks",nargs="+",help="この課題だけ")
    x.add_argument("--jobs",type=int,default=3,help="並べて動かす数（既定3）")
    x.add_argument("--joints",action="store_true",help="MP24 の関節・支持の補正をかけて試験する")
    x.add_argument("--pierce",action="store_true",help="MP25 の貫通の補正をかけて試験する")
    x.add_argument("--touch",action="store_true",help="MP26 の接触の検査と補正をかけて試験する")
    x.add_argument("--images",action="store_true",help="故障のコマと、故障例の4方向の図を描く（時間がかかる）")
    x.add_argument("--compare",nargs=2,type=Path,metavar=("前","後"),help="直す前と後の結果フォルダ")
    x.add_argument("--open",type=Path,metavar="結果",help="体型/課題 のフォルダを編集机の表示で開く")
    x.add_argument("--frame",type=int,help="--open で最初に出すコマ")
    x.add_argument("--one",help="内部用。1つの体型を順に解く")


def command(a):
    if a.compare:
        r = compare(*a.compare)
        if a.out:
            design.save(a.out,r)
        return r
    if a.open:
        from .bodies_view import show
        return show(a.open,a.frame)
    if not a.out:
        raise ValueError("--out に新しいフォルダを指定してください")
    extra = [k for k in ("pierce","touch") if getattr(a,k)]
    if a.one:
        path,suite = read(a.suite)
        done = [run_case(path,suite,a.one,n,a.out/a.one/n,a.joints,a.images,lambda m,n=n:print(n,m,flush=True),extra)["state"] for n in a.tasks]
        return dict(done=done)
    if not 1<=a.jobs<=8:
        raise ValueError("--jobs は 1〜8")
    r = run(a.suite,a.out,a.bodies,a.tasks,a.jobs,a.joints,a.images,extra)
    return dict(out=str(a.out),page=str(a.out/"index.html"),**r["total"],missed={b:{n:c["faults"]["missed"] for n,c in t.items() if c["faults"]["missed"]} for b,t in r["table"].items()},quality="未確認")
