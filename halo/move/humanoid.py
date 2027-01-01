"""MP35。休止姿勢の人型骨を照合し、既存の移し替えと同じ名前・座標で使う。"""
import json
import re
from pathlib import Path
import numpy as np
from ..core.geom import ROOT
from ..core.rig import Rig
from ..core.coords import glb_to_skel
from ..spec import _unique_fields
from . import clips

PARENT = {clips.MAP[k]:clips.MAP[v] for k,v in clips.PAR.items()}
ROLES = tuple(clips.MAP.values())
TRUNK = {"Pelvis":["hips","hip"],"Spine":["spine01"],"Chest":["spine1","spine02"],
         "UpperChest":["spine2","spine03"],"Neck":["neck01"],"Head":[]}
LIMBS = {"Shoulder":["clavicle","collar"],"UpperArm":["arm"],"Forearm":["lowerarm"],
         "Hand":["wrist"],"UpperLeg":["thigh","upleg"],"LowerLeg":["leg","calf","shin"],
         "Foot":["ankle"],"Toes":["toe","toebase","ball"]}


def token(name):
    text=re.split(r"[:|]",name)[-1].lower()
    text=re.sub(r"^j_bip_c_","",text)
    return re.sub(r"^(mixamorig[0-9]*|jbip|bip0*1)", "", re.sub("[._ -]","",text))


def aliases():
    names={key:{token(key),*values} for key,values in TRUNK.items()}
    for side,long in (("L","left"),("R","right")):
        for k,values in LIMBS.items():
            names[k+"."+side]={s+b if prefix else b+s
                               for b in [k.lower(),*values] for s in (side.lower(),long)
                               for prefix in (True,False)}
    return names


def inspect(rig, overrides=None):
    """対応は Halo名 → 元の名前。曖昧、左右の矛盾、余分な親をまたぐ誤対応を検出。"""
    manual={} if overrides is None else overrides
    if not isinstance(manual,dict) or any(k not in ROLES or not isinstance(v,str) or v not in rig.i
                                        for k,v in manual.items()):
        raise ValueError("humanoid は Haloの主要骨名から、実在する元の骨名への対応表です")
    if not len(rig.names) or any(x.shape!=(len(rig.names),3) or not np.isfinite(x).all()
                                 for x in (rig.H,rig.T)):
        raise ValueError("骨のhead・tailに有限の3成分を指定してください")
    chosen={}
    problems=[]
    for role,words in aliases().items():
        options=[manual[role]] if role in manual else sorted(n for n in rig.names if token(n) in words)
        if len(options)==1:
            chosen[role]=options[0]
        else:
            problems.append(dict(role=role,reason="候補が複数" if options else "候補なし",candidates=options))
    inverse={v:k for k,v in chosen.items()}
    def head(k): return rig.H[rig.i[chosen[k]]]
    for role,name in chosen.items():
        if inverse[name]!=role or (role in rig.i and name!=role and role not in inverse):
            problems.append(dict(role=role,reason="骨名が重複",bone=name))
        parent=PARENT.get(role)
        if parent in chosen:
            p=rig.b[name]["parent"]
            while p is not None and p not in inverse:
                p=rig.b[p]["parent"]
            if p!=chosen[parent]:
                problems.append(dict(role=role,reason="親子関係が不一致",expected=chosen[parent],actual=p))
            if np.linalg.norm(head(role)-head(parent))<1e-6:
                problems.append(dict(role=role,reason="親との距離がゼロ"))
    for k in LIMBS:
        left,right=k+".L",k+".R"
        if left in chosen and right in chosen and head(left)[1]<=head(right)[1]+1e-6:
            problems.append(dict(role=k,reason="左右の位置が矛盾。骨格座標の左は+Y"))
    for top,bottom in [("Head","Pelvis"),("UpperLeg.L","Foot.L"),("UpperLeg.R","Foot.R")]:
        if top in chosen and bottom in chosen and head(top)[2]<=head(bottom)[2]:
            problems.append(dict(role=top,reason="上下の位置が矛盾。骨格座標の上は+Z"))
    return dict(ok=not problems,checked=True,scope="humanoid",mapping=chosen,problems=problems,
                unused=[n for n in rig.names if n not in inverse],quality="未確認")


def checked_rig(bones):
    if not isinstance(bones,dict) or not bones:
        raise ValueError("bones に骨名ごとの定義が必要です")
    for name,b in bones.items():
        if (not isinstance(name,str) or not name.strip() or not isinstance(b,dict)
                or "parent" not in b or b["parent"] is not None and
                (not isinstance(b["parent"],str) or b["parent"] not in bones)):
            raise ValueError(f"bones.{name}.parent に親の骨名か null が必要です")
        for field in ("head","tail"):
            v=b.get(field)
            if not isinstance(v,(list,tuple,np.ndarray)) or np.shape(v)!=(3,) or np.asarray(v).dtype.kind not in "fiu":
                raise ValueError(f"bones.{name}.{field} に3成分の位置が必要です")
    return Rig(bones)


def normalize(bones,overrides=None):
    rig=checked_rig(bones)
    report=inspect(rig,overrides)
    if not report["ok"]:
        raise ValueError("人型骨の対応を確定できません "+json.dumps(report["problems"],ensure_ascii=False))
    names={v:k for k,v in report["mapping"].items()}
    def rename(n): return names.get(n,n)
    result={rename(n):dict(b,parent=rename(b["parent"])) for n,b in bones.items()}
    return result,names


def adapt(info):
    if not isinstance(info["humanoid"],dict): raise ValueError("humanoid には対応表か {} が必要です")
    bones,names=normalize(info["bones"],info["humanoid"])
    for part in info["parts"]:
        source=part["bones"]
        if len(set(source))!=len(source) or any(n not in info["bones"] for n in source):
            raise ValueError(f'{part["name"]} の重みと骨格の対応を確認してください')
        part["bones"]=[names.get(n,n) for n in source]
    info["bones"]=bones
    return names


def glb_bones(path):
    from ..core.glb import Glb
    g=Glb(path)
    if len(g.j.get("skins",[]))!=1:
        raise ValueError("人型1体、スキン1組のGLBを指定してください")
    nodes=g.j["nodes"]
    joints=g.j["skins"][0]["joints"]
    if not joints or any(type(i)!=int or not 0<=i<len(nodes) for i in joints):
        raise ValueError("GLBの関節番号が不正です")
    names={i:nodes[i].get("name") for i in joints}
    if not all(isinstance(n,str) and n.strip() for n in names.values()) or len(set(names.values()))!=len(joints):
        raise ValueError("GLBの各関節に重複しない名前が必要です")
    try:
        world,parent=g.globals()
    except (RecursionError,IndexError,TypeError) as e:
        raise ValueError("GLBの階層を確認してください") from e
    heads={i:glb_to_skel(world[i][:3,3]) for i in joints}
    parents={}
    for i in joints:
        p=parent.get(i)
        while p is not None and p not in names: p=parent.get(p)
        parents[i]=p
    bones={}
    for i,h in heads.items():
        p=parents[i]
        # 葉の先は直前の節と同じ方向へ延長。関節の対応と移し替えは付け根で測る。
        tail=next((heads[j] for j in joints if parents[j]==i),2*h-heads[p] if p is not None else h)
        bones[names[i]]=dict(parent=names.get(p),head=h.tolist(),tail=tail.tolist())
    return bones


def read(path):
    return json.loads(path.read_text("utf-8-sig"),object_pairs_hook=_unique_fields)


def run(a):
    source=Path(a.source)
    if source.suffix.lower() in (".glb",".vrm"):
        data=dict(bones=glb_bones(source))
    else:
        data=read(source if source.is_file() else ROOT/"assets/base"/source/"base.json")
    if not isinstance(data,dict) or not isinstance(data.get("bones"),dict):
        raise ValueError("bones がある素体または骨格JSONを指定してください")
    manual=read(Path(a.map)) if a.map else data.get("humanoid",{})
    if not isinstance(manual,dict): raise ValueError("humanoid には対応表か {} が必要です")
    original=checked_rig(data["bones"])
    report=inspect(original,manual)
    if not report["ok"]: return report
    if a.motion:
        if not a.bake: raise ValueError("--motion の保存先を --bake で指定してください")
        bones,names=normalize(data["bones"],manual)
        rig=Rig(bones)
        m=clips.load(a.motion)
        times=np.arange(m["frames"])/m["fps"]
        G,pel,_,touch=clips.retarget(rig,m,times,scale=1.)
        D,P=rig.fk(G,pel)
        order=[rig.i[names.get(n,n)] for n in original.names]
        if not np.isfinite(D).all() or not np.isfinite(P).all():
            raise ValueError("移し替えの結果に非有限値があります")
        with Path(a.bake).open("xb") as f:
            np.savez_compressed(f,names=original.names,D=D[order],P=P[order],times=times,
                                left=touch["L"],right=touch["R"],motion=a.motion,
                                non_commercial=bool(m.get("non_commercial")))
        report.update(bake=a.bake,frames=len(times),non_commercial=bool(m.get("non_commercial")))
    elif a.bake:
        raise ValueError("--bake には --motion 素材名 が必要です")
    return report


def register(add):
    p=add("humanoid",run,"人型の骨対応を照合し、動きを元の骨順に保存",False)
    p.add_argument("source",help="素体名 / 骨格JSON / GLB")
    p.add_argument("--map",help="Halo名から元の骨名への補足JSON")
    p.add_argument("--motion",help="移し替えるHaloモーション名")
    p.add_argument("--bake",help="出力先の新規NPZ")
