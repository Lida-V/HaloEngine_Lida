"""曲線検査を一つ前のGLBと比較し、隣の区間へ交差を移さない羽の補正を探す。"""
import json
from . import arc_loop,arc_scan,feathers
from .execute import save


def affected(keys,size):
    return sorted({i for k in keys for i in (k-1,k) if 0<=i<size-1})


def costs(row):
    def score(x):
        hits = x["inner"]+x["coarse"]
        return hits,hits+x["unresolved"]
    return tuple(y-x for x,y in zip(score(row["before"]),score(row["after"])))


def select(keys,size,comparison):
    # 隣接しないキーなら両端の移動は各候補を単独で試した場合と同じ。
    if any(k+1 in keys or not 0<=k<size for k in keys):
        raise ValueError("隣り合うキーは同じ組で評価できません")
    rows = {x["frame"]:costs(x) for x in comparison["intervals"]}
    if sorted(rows)!=affected(keys,size):
        raise ValueError("移動の影響を受ける前後の区間が不足しています")
    keep = []
    for k in keys:
        changes = [rows[i] for i in affected([k],size)]
        if all(max(x)<=0 for x in changes) and all(sum(x)<0 for x in zip(*changes)):
            keep.append(k)
    return keep


def rejected(groups,keys):
    failed = {f for group in groups.values() for data in group.values()
              for f in data["worse"]+data["detached"]}
    return [k for k in keys if any(abs(f-k)<=.5 for f in failed)]


def pulse(keys,size,mm):
    return [mm*.001 if k in keys else 0. for k in range(size)]


def compare(arcs,trial,frames):
    prior = dict(arcs,intervals=[x for x in arcs["intervals"] if x["frame"] in frames])
    return arc_loop.compare_intervals(prior,trial)


def probe(source,mesh,out,record,arcs,keys,mm):
    frames = affected(keys,mesh.frames)
    feathers.rotate(source,out/"turned.glb",mesh,0.,0.,0.,pulse=pulse(keys,mesh.frames,mm))
    arc_scan.scan(out/"turned.glb",out,record["cuts"],n=arcs["summary"]["divisions"],
                  frames=frames,filename="local.json",parts=[feathers.HAIR,*feathers.WINGS])
    trial = json.loads((out/"local.json").read_bytes())
    return compare(arcs,trial,frames)


def confirm(source,poses,out,record,report,result):
    motion = feathers.combine(poses,out,record,report)
    result["selected"] = None
    if json.loads((out/"combined.json").read_bytes())["accepted"]:
        audit = arc_loop.audit(source,motion,out,record,result)
        a,b = [json.loads((out/("curve-"+k+".json")).read_bytes()) for k in ("prior","trial")]
        rows = arc_loop.compare_intervals(a,b)["intervals"]
        audit["regressions"] = [x["frame"] for x in rows if max(costs(x))>0]
        audit["improved"] &= not audit["regressions"]
        result["audit"] = audit
        if audit["improved"]:
            result["selected"] = [0,0,0,0]
            result["history"][-1]["accepted"] = True
        else:
            motion = feathers.combine(poses,out,record,None)
    save(out/"loop.json",result)
    return motion


def adjust(source,poses,out,arcs,record):
    size = poses.mesh.frames
    prior = json.loads((source.parent/"hair-all.json").read_bytes())
    if [x["frame"] for x in prior["intervals"]]!=[x["frame"] for x in arcs["intervals"]]:
        raise ValueError("髪と羽の曲線の時刻が不一致")
    prior_loop = source.parent/"loop.json"
    old = json.loads(prior_loop.read_bytes()).get("priority",[]) if prior_loop.exists() else []
    side_report = source.parent/"wing-changes.json"
    side = json.loads(side_report.read_bytes()) if side_report.exists() else []
    priority = sorted(set(priorities(prior,old))|{x["frame"] for x in side if x["delta"]>0})
    result = dict(local=True,priority=priority,history=[],times=[],selected=None)
    # 同時に動かすキーは1コマ以上離す。1回で全てが通らなければ、動かす量を減らす。
    for mm in (.4,.3,.15,.1,.05):
        candidates = []
        for parity in (0,1):
            keys = list(range(parity,size,2))
            if not keys:
                continue
            check = probe(source,poses.mesh,out,record,arcs,keys,mm)
            passed = select(keys,size,check)
            candidates.extend(passed)
            result["history"].append(dict(step=[0,mm,0,0],accepted=False,keys=keys,
                                          passed=passed,intervals=check["intervals"]))
        # 先に肌との干渉を除く。隣り合う候補の片方が失敗しても、他方は残せる。
        for parity in (0,1):
            batch = [k for k in candidates if k%2==parity]
            if batch:
                blocked = screen(source,poses.mesh,out,record,arcs,batch,mm)
                result["history"].append(dict(step=[0,mm,0,0],keys=batch,skin=blocked,accepted=False))
                failed = {x["frame"] for x in blocked}
                candidates = [k for k in candidates if k not in batch or (k not in failed and k-1 not in failed)]
        ordered = sorted(candidates,key=lambda k:(not set(affected([k],size)).intersection(priority),k))
        keys = []
        for k in ordered:
            if k-1 not in keys and k+1 not in keys:
                keys.append(k)
        while keys:
            offsets = pulse(keys,size,mm)
            feathers.inspect(poses,source,out,0.,0.,0.,pulse=offsets)
            report = json.loads((out/"feathers.json").read_bytes())
            totals = feathers.totals(report)
            item = dict(step=[0,0,0,0],pulse=offsets,whole=totals,accepted=False)
            result["history"].append(item)
            failed = rejected(totals,keys)
            if failed:
                keys = [k for k in keys if k not in failed]
                continue
            result["times"] = [i+.5 for i in affected(keys,size)]
            motion = confirm(source,poses,out,record,report,result)
            if result["selected"]:
                return motion
            if "audit" in result:
                item["audit"] = result.pop("audit")
            break
    save(out/"loop.json",result)
    return feathers.combine(poses,out,record,None)


def changes(before,after):
    """左右の合計で相殺される増加と、髪以外の相手の増減も残す。"""
    def hits(row):
        return {tuple(sorted(p["parts"])):p["coarse"]+p["inner"] for p in row["pairs"]
                if p["parts"][0]!=p["parts"][1] and set(feathers.WINGS).intersection(p["parts"])}
    if before["summary"]["divisions"]!=after["summary"]["divisions"]:
        raise ValueError("羽の曲線検査の分割数が不一致")
    rows = []
    for a,b in zip(before["intervals"],after["intervals"],strict=True):
        if a["frame"]!=b["frame"]:
            raise ValueError("羽の曲線検査のコマが不一致")
        left,right = hits(a),hits(b)
        for pair in sorted(set(left)|set(right)):
            u,v = left.get(pair,0),right.get(pair,0)
            if u!=v:
                rows.append(dict(frame=a["frame"],parts=list(pair),before=u,after=v,delta=v-u))
    return rows


def priorities(prior,old):
    # 以前に悪化した区間は、今回変更なしでも次の探索に引き継ぐ。
    pending = set(prior["worse"])
    for row in prior["intervals"]:
        if row["frame"] in old and costs(row)[0]>=0:
            pending.add(row["frame"])
    return sorted(pending)


def body_conflicts(arcs,trial,keys,size):
    frames = affected(keys,size)
    prior = dict(arcs,intervals=[x for x in arcs["intervals"] if x["frame"] in frames])
    if [x["frame"] for x in trial["intervals"]]!=frames:
        raise ValueError("肌の曲線の確認区間が不足しています")
    return [x for x in changes(prior,trial) if "Face.Skin" in x["parts"] and x["delta"]>0]


def screen(source,mesh,out,record,arcs,keys,mm):
    frames = affected(keys,mesh.frames)
    feathers.rotate(source,out/"turned.glb",mesh,0.,0.,0.,pulse=pulse(keys,mesh.frames,mm))
    arc_scan.scan(out/"turned.glb",out,record["cuts"],n=arcs["summary"]["divisions"],
                  frames=frames,filename="skin.json",parts=["Face.Skin",*feathers.WINGS])
    return body_conflicts(arcs,json.loads((out/"skin.json").read_bytes()),keys,mesh.frames)
