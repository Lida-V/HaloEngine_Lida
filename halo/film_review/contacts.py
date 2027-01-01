"""休止時と動作中の同じ三角形の組を追う。接合の推定は除外指定にしない。"""
from copy import copy
from pathlib import Path
import numpy as np
from ..core.replay import Replay
from ..reconsider.history import exclusions,included
from ..motion_studio.pierce_fast import Faces
from ..production import attachments
from ..production.full_cross import Index
from ..production.execute import save

DEFAULT = (("Body_Nails","Body_NailGems"),("靴","靴の縫い目"),
           ("Face.Skin","背中の羽.L"),("Face.Skin","背中の羽.R"),
           ("Halo_Hair","背中の羽.L"),("Halo_Hair","背中の羽.R"))


def classify(rest,peak,seen,frames,fixed,declared,inner,unknown):
    # 深さは非共面交差の指標。小さな数値差だけで食い込みと断定しない。
    new = rest<0
    growth = peak-np.maximum(rest,0)
    risk = (peak>.5)&(new|(growth>.1))
    stable = (~new)&(seen==frames)&(growth<=.1)&(peak<=.5)
    label = np.full(len(peak),"review",dtype="U24")
    label[stable&fixed] = "likely_attachment"
    if declared:
        label[stable] = "declared_contact"
    label[risk] = "penetration_risk"
    # 途中だけの交差と未確定を集計に残す。連続区間の証明には使わない。
    state = "risk" if risk.any() else "review" if (
        inner or unknown or (label=="review").any()) else "attachment" if len(label) else "clear_samples"
    return state,label


def neighborhoods(keys,depth,ids,nv):
    """同じ毛面・羽面の双方に休止時の接触がある場合に限り、相手の移り変わりを推定。"""
    baseline = np.full(nv,-1.)
    for side in divmod(keys,nv):
        np.maximum.at(baseline,side,depth)
    a,b = divmod(ids,nv)
    return np.minimum(baseline[a],baseline[b])


def evidence(rest,peak,seen,frames,baseline):
    # 両側に履歴があっても深さの増加、短い接触、深い交差を接合とみなさない。
    new = rest<0
    labels = np.full(len(rest),"growth",dtype="U16")
    labels[new] = "new_pair"
    labels[new&(baseline<0)] = "new_region"
    labels[new&(baseline>=0)&(peak<=baseline+.1)&(peak<=1.)&
           (seen>=max(2,frames//4))] = "possible_slide"
    return labels


def inspect(mesh,parts,arcs=None,declared=False):
    local = copy(mesh)
    local.parts = {k:mesh.parts[k] for k in parts}
    local.skin = {k:mesh.skin[k] for k in parts}
    idx = Index(local)
    fixed = attachments.fixed_bones(local)
    probe = Faces(idx.tri,idx.part,[[False,True],[True,False]],threads=4)
    nv = len(idx.tri)
    def scan(verts):
        hit = probe.run(np.vstack([verts[k] for k in parts]))
        if np.any(hit["i"]>=hit["j"]):
            raise ValueError("交差の面順が不正です")
        return hit,idx.ids(hit),hit["depth"]*1000
    hit,keys,depth = scan({k:p.V for k,p in local.parts.items()})
    likely = attachments.candidate_ids(idx,fixed,hit)
    events = []
    for f in range(local.frames):
        _,ids,values = scan(local.vertices(f))
        events.append((ids,values))
    all_ids = np.unique(np.concatenate([ids for ids,_ in events]))
    rest = np.full(len(all_ids),-1.)
    _,a,b = np.intersect1d(all_ids,keys,return_indices=True)
    rest[a] = depth[b]
    seen = np.zeros(len(all_ids),int)
    peak = np.zeros(len(all_ids))
    when = np.zeros(len(all_ids),int)
    masks = np.zeros((len(all_ids),(local.frames+7)//8),np.uint8)
    for f,(ids,values) in enumerate(events):
        pos = np.searchsorted(all_ids,ids)
        seen[pos] += 1
        masks[pos,f//8] |= 1<<(f%8)
        when[pos[values>peak[pos]]] = f
        peak[pos] = np.maximum(peak[pos],values)
    rows = [p for span in (arcs or {}).get("intervals",[]) for p in span["pairs"] if set(p["parts"])==set(parts)]
    inner,unknown = (sum(p[key] for p in rows) if arcs is not None else None for key in ("inner","unresolved"))
    state,label = classify(rest,peak,seen,local.frames,np.isin(all_ids,likely),declared,inner,unknown)
    base = neighborhoods(keys,depth,all_ids,nv)
    cause = evidence(rest,peak,seen,local.frames,base)
    def example(i):
        left,right = divmod(int(all_ids[i]),nv)
        return dict(times=masks[i].tobytes().hex(),triangles=[left,right-int(idx.first[1])],frame=int(when[i]),frames=int(seen[i]),
                    rest_mm=None if rest[i]<0 else round(float(rest[i]),5),peak_mm=round(float(peak[i]),5))
    counts,examples = {},{}
    for k in ("declared_contact","likely_attachment","penetration_risk","review"):
        x = np.flatnonzero(label==k)
        counts[k] = len(x)
        if len(x):
            examples[k] = example(x[peak[x].argmax()])
    # 追加・悪化を合計で相殺しないよう、危険な組を面番号とともに保存。
    risk = label=="penetration_risk"
    reasons = {str(k):int(v) for k,v in zip(*np.unique(cause[risk],return_counts=True))}
    risks = [dict(example(i),cause=str(cause[i])) for i in np.flatnonzero(risk)]
    return dict(parts=list(parts),status=state,declared=declared,total=len(all_ids),counts=counts,
                examples=examples,reasons=reasons,risks=risks,inner=inner,unresolved=unknown,exempt=False)


def scan(path,dest,*,pairs=DEFAULT,declared=(),arcs=None,ignored=()):
    mesh = Replay(Path(path))
    selected = [pair for pair in pairs if included(pair,ignored) and all(k in mesh.parts for k in pair)]
    declared = [pair for pair in declared if included(pair,ignored)]
    if any(len(pair)!=2 or pair[0]==pair[1] for pair in selected):
        raise ValueError("異なる部品の組を指定してください")
    if any(not any(set(p)==set(d) for p in selected) for d in declared):
        raise ValueError("指定した接触を検査できません")
    rows = []
    for pair in selected:
        rows.append(inspect(mesh,pair,arcs,any(set(d)==set(pair) for d in declared)))
        print(pair,rows[-1]["counts"],flush=True)
    save(dest,rows)
    return rows


def worse(old,new,*,ignored=()):
    """動作前後で同じ三角形を照合。合計が減ったときにも、新しい危険箇所を残す。"""
    old,new = ([r for r in rows if included(r["parts"],ignored)] for rows in (old,new))
    prior = {tuple(r["parts"]):r for r in old}
    if set(prior)!={tuple(r["parts"]) for r in new}:
        return [dict(reason="対象部品に差があります")]
    bad = []
    for cur in new:
        ref = prior[tuple(cur["parts"])]
        prev = {tuple(p["triangles"]):p for p in ref["risks"]}
        extra = []
        for row in cur["risks"]:
            p = prev.get(tuple(row["triangles"]))
            shifted = (p and "times" in p and
                       ("times" not in row or len(row["times"])!=len(p["times"]) or
                        int(row["times"],16) & ~int(p["times"],16)))
            if p is None or shifted or row["peak_mm"]>p["peak_mm"]+.1 or row["frames"]>p["frames"]:
                extra.append(row)
        if extra:
            bad.append(dict(parts=cur["parts"],count=len(extra),example=max(extra,key=lambda p:p["peak_mm"])))
    return bad
