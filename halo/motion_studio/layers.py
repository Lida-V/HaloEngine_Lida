"""AP08。採用順に表面補正を重ね、最終姿勢を改めて全身とGLBで検査する。"""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..film import output_match as match
from ..move import audit
from . import patch


def face_changes(frames,name,key,previous,current):
    """最悪面の交代が、別の面に異常を移した結果ではないことを同じ頂点で確認。"""
    part = next(s for s in frames.person if s.part.name==name)
    evidence = []
    for event in current:
        if event.get("part")!=name or event["kind"] not in ("collapse","stretch"):
            continue
        f = event["frame"]
        old = next((e for e in previous if e.get("part")==name and e["kind"]==event["kind"]
                    and e["frame"]==f),None)
        if not old or event["face"]==old["face"] or event["count"]>=old["count"]:
            continue
        matrix,weights = frames.pose(f)
        _,a,b = part.measure(part.vertices(matrix,{**weights,key:0.}))
        _,c,d = part.measure(part.vertices(matrix,weights))
        if np.any((c<.1)&((a>=.1)|(c<a-1e-5))) or np.any((d>2.5)&((b<=2.5)|(d>b+1e-5))):
            continue
        if not (weights.get(key,0)>0 and old in list(part.events([(None,a,b)],f))
                and event in list(part.events([(None,c,d)],f))):
            continue
        evidence.append(dict(before=old,after=event))
    return evidence


def surfaces(stage,pose,design,report,out):
    layers = []
    for index,name in enumerate(design["surface"]):
        # 各候補のGLBは中間検査専用。前の候補と同じ名前で保存される。
        previous = list(report["after"])
        with TemporaryDirectory(dir=out) as temp:
            pose,step = patch.apply(stage,pose,dict(design,surface=name),report,Path(temp))
            if not step["applied"] and design.get("drape_search"):
                from . import drape_search
                pose,step = drape_search.apply(stage,pose,design,report,Path(temp),name)
        layers.append(step)
        if not step["applied"]:
            return pose,dict(applied=False,part=name,layers=layers,reason=step["reason"])
        step.pop("verified")
        # MP22のキーはカットと面番号から作るため左右の別部品で重なる。
        old = step["key"]
        new = f"{old}_layer{index}"
        if new in pose.w or any(new in item.keys for item in stage.base.parts.values()):
            raise ValueError("表面補正のキー名が既存のキーと重複しました")
        keys = stage.base.parts[name].keys
        keys[new] = keys.pop(old)
        pose.w[new] = pose.w.pop(old)
        step["key"] = new
        # 先行する補正の頂点差と時系列の強さが後続の再試行で変わらないことを照合する。
        digest = sha256(keys[new].tobytes())
        digest.update(pose.w[new].tobytes())
        step["signature"] = digest.hexdigest()
    checked,_ = audit.audit(stage,pose,protect=design["protect"])
    report.update(after=checked["after"],ok=checked["ok"])
    frames = match.Frames(stage,pose)
    switches = face_changes(frames,name,new,previous,checked["after"])
    verified = patch.checked(frames,out/"motion.glb")
    return pose,dict(applied=True,part=name,layers=layers,face_changes=switches,verified=verified)
