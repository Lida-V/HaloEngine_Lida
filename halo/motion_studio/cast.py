# Copyright (c) 2026 Lida
"""MP21。全員を同じ深度で調べ、台本と実際のうなずきの時刻を照合する。"""
import numpy as np
from ..film import output_match as match
from ..move.dialogue import schedule
from ..move.cup_contact import DIGITS


class Cast(match.Scene):
    """同じリグの各役に独立した頂点範囲・遮蔽物番号を割り当てる。背景は共有。"""
    def __init__(self,s,plans,main):
        super().__init__(match.Frames(s,plans[main]))
        self.plans = plans
        parts = len(self.f.person)
        count = sum(len(q.part.V) for q in self.f.person)
        body = self.owner < parts
        people = list(plans)
        extra = len(people)-1
        names = ["face","eyes","hand.L","hand.R"]
        template = match.targets(self,names)
        for sd in "LR":
            ids = [j for j,b in enumerate(s.rig.names) if b.endswith("."+sd) and b.startswith(DIGITS)]
            fingers = self.tri[np.isin(self.bone,ids)]
            template.append(match.Target("fingers."+sd,"hand",fingers))
        shifted = extra*count
        self.targets = []
        self.driven = {}
        self.matrices = {}
        for i,(who,p) in enumerate(plans.items()):
            self.driven[who] = {k:np.broadcast_to(np.ravel(a),(p.F,)) for k,a in s.base.drive(p.D).items()}
            for t in template:
                obj = match.Target(who+"/"+t.name,t.kind,t.tri+i*count,t.all[len(t.tri):]+i*count,t.forward)
                obj.actor = who
                self.targets.append(obj)
        props = list(dict.fromkeys(k for p in plans.values() for k in match.held(match.Frames(s,p))))
        if getattr(s,"tool",None) and s.tool["key"] not in props:
            props.append(s.tool["key"])
        for name in self.parts[parts:]:
            if name in self.offset:
                self.offset[name] += shifted
        if props:
            self.targets.extend(match.targets(self,["prop:"+k for k in props]))
        self.actors = [who for who in people for _ in range(parts)]+[None]*(len(self.parts)-parts)
        self.parts = self.parts[:parts]*len(people)+self.parts[parts:]
        def expand(a,step):
            return np.concatenate([*(a[body]+i*step for i in range(len(people))),a[~body]+extra*step])
        self.tri = expand(self.tri,count)
        self.owner = expand(self.owner,parts)
        self.bone = expand(self.bone,0)
        self.mask = expand(self.mask,0)
        self.uv = np.concatenate([*[self.uv[:count]]*len(people),self.uv[count:]])
        self.back_owner = self.back_owner+extra*parts if self.back_owner is not None else None

    def vertices(self,f):
        result = []
        for who,p in self.plans.items():
            M,w = match.frame_data(self.f.stage,p,p.shots[self.f.shot(f)],f,self.driven[who])
            self.matrices[who] = M
            result.extend(q.vertices(M,w) for q in self.f.person)
        return result


def responses(spec,movie,dialogue,vis,rows):
    profiles,events = schedule({k:spec[k] for k in ("人物","発話")},movie)
    targets = {v["target"]:v for v in vis["targets"]}
    out = []
    for e in events:
        who,start = e["listener"],e["reply"]
        actor = dialogue["actors"][who]
        # 周期の両端は角度0。別の相手への応答を流用しない。
        nod = np.asarray(actor["nod"])
        ids = np.flatnonzero((np.asarray(actor["target"])==e["id"]) & (np.abs(nod)>0))
        first = int(ids[0]) if len(ids) else None
        peak = int(ids[np.argmax(np.abs(nod[ids]))]) if len(ids) else None
        status = ("優先度で除外" if "ignored_by" in e else
                  "割り込み" if e["stop"]<=start+e["nod_frames"] else
                  "うなずき指定なし" if not profiles[who]["うなずき度"] else "応答なし")
        delta = None if first is None else first-1-start
        if first is not None:
            status = "一致" if delta==0 and abs(peak-start-e["nod_frames"]/2)<=.5 else "時刻差"
        face = targets[who+"/face"]
        def seen(f):
            v = face["frames"][f]
            return dict(frame=f,state=v["state"],visible=v.get("visible"),
                        readable=v["visible"]>=face["minimum"] if v["state"]=="測定" else None)
        item = dict(id=e["id"],speaker=e["speaker"],listener=who,expected=start,
                    first_motion=first,peak=peak,delta_frames=delta,state=status,
                    at_reply=seen(start),at_peak=seen(peak) if peak is not None else None)
        out.append(item)
        rows[start].setdefault("responses",[]).append(item)
        if status in ("時刻差","応答なし"):
            rows[start]["alerts"].append(who+" "+status)
    return out


def measure(s,plans,main,report):
    scene = Cast(s,plans,main)
    vis = match.measure_targets(scene,scene.targets,{},(),1,match.GRID)
    plan = report.get("effective_plan",report["plan"])
    vis["responses"] = responses(plan["dialogue"],s.spec["movie"],report["dialogue"],vis,report["timeline"])
    for target in vis["targets"]:
        for sample in target["frames"]:
            row = report["timeline"][sample["frame"]]
            row.setdefault("visibility",{})[target["target"]] = sample
    return vis
