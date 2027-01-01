"""AP11。静止小物の指定部品に、同じ原本から寸法・位置の変更を1段ずつ追加する。"""
from copy import deepcopy
from hashlib import sha256
from itertools import combinations
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

from .. import portable
from ..core.coords import glb_to_skel, m_to_mm, mm_to_m
from ..core.glb import Glb
from . import _unique, assembly, recovery
from .execute import bounds, dimensions, TOL_MM
from .intent import AXES


LOCKS = (*AXES, "position", "material")
ANCHORS = {"min":-.5,"center":0.,"max":.5}
LIMIT = 1_000_000


def describe():
    return dict(
        source="portable の静止小物の設計JSON。例 projects/daily/bottle.json",
        example=dict(operation="model.edit", options=dict(
            part="ふた", target_mm=dict(height=30), offset_mm=dict(z=4),
            lock=["depth","width","material"])),
        multi_example=dict(operation="model.edit", options=dict(edits=[
            dict(part="水筒",target_mm=dict(height=220),anchor=dict(height="min"),lock=["width","depth"]),
            dict(part="ふた",delta_mm=dict(height=-6),anchor=dict(height="min"),offset_mm=dict(z=20))])),
        required_one_of=["part","edits"], optional=["target_mm","delta_mm","offset_mm","anchor","lock","align_with"],
        edits=dict(min_count=1,unique_by="part",items="単体と同じ部品指定の配列。options には edits だけを入れる。"),
        target_mm=dict(axes=list(AXES), exclusive_minimum=0, maximum=LIMIT),
        delta_mm=dict(axes=list(AXES), minimum=-LIMIT, maximum=LIMIT),
        offset_mm=dict(axes=list("xyz"), minimum=-LIMIT, maximum=LIMIT),
        anchor=dict(axes=list(AXES),values=list(ANCHORS),default="center"),
        lock=list(LOCKS), tolerance_mm=TOL_MM,
        constraints=[
            "単体は options に part と変更内容を指定。複数部品は options.edits に列挙。部品名は完全一致で各1件。原本から一括で変更。",
            "部品ごとに target_mm・delta_mm・offset_mm のいずれかが必要。基準と移動量は各部品に独立して設定。",
            "target_mm は変更後の寸法、delta_mm は元寸法からの増減。軸が同じなら併用不可。変更後は0より大きく100万mm以下。",
            "外接寸法 depth・width・height は X・Y・Z。変更軸の anchor に min・center・max で拡縮の基準を指定。底面基準は height=min。",
            "寸法を変えた後に offset_mm で移動。+X前、+Y左、+Z上。lock の position は中心を固定。全材質・面構成・他の部品は維持。",
            "移動だけを行う部品の align_with に同時に寸法だけを変える部品名を指定すると、外接面の一致を保つ拡縮基準を選ぶ。基準が一意でない場合は保留。",
            "align_with は実際の面が編集前後とも接する場合だけ実行。穴の上など外接面しか接しない指定は保留。",
            "assembly_notes は外接面の注意。assembly は実際の三角形の接触 contact・横断 crossing・隙間 gap・許容差内の隙間 near・未確定 unknown。review が真なら比較図を確認。",
            "assembly.below_base は未編集部品全体の最低点より新たに許容差を超えて下に出る部品。before_mm・after_mm は基準からの高さで、負なら下。"])


def choice(request):
    from .routing import Choice
    if (not isinstance(request,dict) or set(request)!={"operation","options"}
            or request["operation"]!="model.edit"):
        raise ValueError("model.edit の operation と options を指定してください")
    opts = request["options"]
    multiple = isinstance(opts,dict) and "edits" in opts
    if multiple and (set(opts)!={"edits"} or not isinstance(opts["edits"],list) or not opts["edits"]):
        raise ValueError("複数部品の options には空でない edits 配列だけを指定してください")
    seen = set()
    for index,edit in enumerate(opts["edits"] if multiple else [opts]):
        try:
            _validate(edit)
            if edit["part"] in seen:
                raise ValueError("同じ部品の指定が重複しています "+edit["part"])
            seen.add(edit["part"])
        except ValueError as exc:
            if not multiple:
                raise
            raise ValueError(f"edits[{index}] {exc}") from exc
    if multiple:
        by_name = {e["part"]:e for e in opts["edits"]}
        for item in opts["edits"]:
            if "align_with" in item:
                target = by_name.get(item["align_with"])
                if not target or "offset_mm" in target:
                    raise ValueError("align_with には同じ依頼で寸法だけを変える部品を指定してください")
    elif "align_with" in opts:
        raise ValueError("align_with は複数部品の指定です")
    return Choice("model.edit",text=deepcopy(request),request=deepcopy(opts),structured=True)


def _validate(opts):
    if (not isinstance(opts,dict) or set(opts)-{"part","target_mm","delta_mm","offset_mm","anchor","lock","align_with"}
            or not isinstance(opts.get("part"),str) or not opts["part"].strip()):
        raise ValueError("静止小物の part、target_mm、delta_mm、offset_mm、anchor、lock を確認してください")
    if "align_with" in opts and (type(opts["align_with"]) is not str or "offset_mm" not in opts
                                 or "target_mm" in opts or "delta_mm" in opts):
        raise ValueError("align_with は移動部品に対して相手を名前で指定してください")
    locks = opts.get("lock",[])
    if (not isinstance(locks,list) or ("lock" in opts and not locks) or any(k not in LOCKS for k in locks)
            or len(locks)!=len(set(locks))):
        raise ValueError("lock に固定項目を重複なく指定してください")
    if not {"target_mm","delta_mm","offset_mm"}.intersection(opts):
        raise ValueError("target_mm、delta_mm、offset_mm の少なくとも一つが必要です")
    for key, axes in (("target_mm",AXES),("delta_mm",AXES),("offset_mm","xyz")):
        if key not in opts:
            continue
        values = opts[key]
        if not isinstance(values,dict) or not values or set(values)-set(axes):
            raise ValueError(key+" は "+", ".join(axes)+" のうち1軸以上を指定してください")
        for value in values.values():
            if (type(value) not in (int,float) or not -LIMIT<=value<=LIMIT
                    or key=="target_mm" and value<=0):
                raise ValueError(key+" の数値または範囲を確認してください")
    target = set(opts.get("target_mm",{}))
    delta = set(opts.get("delta_mm",{}))
    if target & delta:
        raise ValueError("同じ軸の寸法と増減を同時に指定できません")
    anchors = opts.get("anchor",{})
    if (not isinstance(anchors,dict) or "anchor" in opts and not anchors
            or set(anchors)-(target|delta)
            or any(not isinstance(v,str) or v not in ANCHORS for v in anchors.values())):
        raise ValueError("anchor は寸法を変える軸ごとに min・center・max を指定してください")
    moves = "offset_mm" in opts or any(v!="center" for v in anchors.values())
    if set(locks) & (target|delta) or "position" in locks and moves:
        raise ValueError("固定した寸法または位置を同時に変更できません")


def _build(spec):
    try:
        return portable.build(spec)
    except (KeyError,TypeError,IndexError,ArithmeticError,AttributeError) as exc:
        raise ValueError("小物の設計と部品の手順を確認してください") from exc


def _faces(vertices,triangles):
    a,b,c = vertices[triangles].transpose(1,0,2)
    return np.cross(b-a,c-a)


def _plan(part,index,edit):
    size,center = bounds(part.V)
    before = dimensions(size)
    goals = dict(edit.get("target_mm",{}))
    for key,change in edit.get("delta_mm",{}).items():
        goals[key] = before[key]+change
    pivot = center.copy()
    scale = np.ones(3)
    anchors = edit.get("anchor",{})
    for key,value in goals.items():
        axis = AXES.index(key)
        if size[axis]<=0 or not 0<value<=LIMIT:
            raise ValueError(part.name+" の元の厚みと変更後の寸法を確認してください")
        scale[axis] = mm_to_m(value)/size[axis]
        if edit.get("delta_mm",{}).get(key) and abs(scale[axis]-1)<=1.e-12:
            raise ValueError(part.name+" の寸法の増減が小さすぎます")
        pivot[axis] += size[axis]*ANCHORS[anchors.get(key,"center")]
    offsets = [edit.get("offset_mm",{}).get(k,0) for k in "xyz"]
    shift = mm_to_m(offsets)
    if any(value and not distance for value,distance in zip(offsets,shift)):
        raise ValueError(part.name+" の移動量が小さすぎます")
    if not np.isfinite(scale).all() or (np.allclose(scale,1,rtol=0,atol=1.e-12) and not shift.any()):
        raise ValueError(part.name+" の有効な寸法または位置の変化がありません")
    move = dict(at=pivot.tolist(),scale=scale.tolist(),vec=shift.tolist())
    goal_center = (center-pivot)*scale+pivot+shift
    row = dict(part=part.name,index=index,before_mm=before,goal_mm=before|goals,
               center_mm=m_to_mm(center).tolist(),goal_center_mm=m_to_mm(goal_center).tolist(),move=move)
    if anchors:
        row["anchor"] = dict(anchors)
    return row


def _measure(row,vertices,tolerance):
    size,center = bounds(vertices)
    actual = dimensions(size)
    error = [abs(actual[k]-row["goal_mm"][k]) for k in AXES]
    error.extend(abs(m_to_mm(center)-row["goal_center_mm"]).tolist())
    measured = dict(part=row["part"],actual_mm=actual,center_mm=m_to_mm(center).tolist())
    if "anchor" in row:
        points = {}
        for key,anchor in row["anchor"].items():
            axis = AXES.index(key)
            points[key] = float(m_to_mm(center[axis]+size[axis]*ANCHORS[anchor]))
            expected = row["move"]["at"][axis]+row["move"]["vec"][axis]
            error.append(abs(points[key]-float(m_to_mm(expected))))
        measured["anchor_mm"] = points
    if not np.isfinite(error).all() or max(error)>tolerance:
        raise ValueError(row["part"]+" のGLBの実寸、中心または基準の位置が計画と一致しません")
    measured["max_error_mm"] = max(error)
    return measured


def _verify_part(before,after,row):
    # 縦横の比によって陰影用の頂点の分割数が変わる。面ごとの頂点順と材質で照合。
    if before.name!=after.name or before.T.shape!=after.T.shape or not np.array_equal(before.mat,after.mat):
        raise ValueError(before.name+" の面構成または材質区分が維持できません")
    saved = after.V.astype(np.float32).astype(float)
    if row is None:
        if not (np.array_equal(before.T,after.T) and np.array_equal(before.V,after.V)
                and np.array_equal(before.N,after.N)):
            raise ValueError(before.name+" は編集の対象外です")
    else:
        move = row["move"]
        pivot,scale,shift = (np.asarray(move[k]) for k in ("at","scale","vec"))
        expected = (before.V-pivot)*scale+pivot+shift
        if (len(np.unique(after.T))!=len(after.V)
                or not np.allclose(expected[before.T],after.V[after.T],atol=1.e-9,rtol=0)):
            raise ValueError(before.name+" の頂点または面構成が維持できません")
        # 別の軸の変更が残っていても、拡縮や移動が1つでも丸めで消えれば止める。
        edges = np.stack((before.V.min(axis=0),before.V.max(axis=0)))
        sizes,centers = bounds(saved)
        unscaled = bounds((edges+shift).astype(np.float32).astype(float))[0]
        unshifted = bounds(((edges-pivot)*scale+pivot).astype(np.float32).astype(float))[1]
        if (np.any((shift!=0)&(centers==unshifted))
                or np.any((abs(scale-1)>1.e-12)&(sizes==unscaled))
                or np.array_equal(saved[after.T],before.V.astype(np.float32)[before.T])):
            raise ValueError(before.name+" の変更がGLBの座標精度で消えます。移動量や寸法を確認してください")
        _measure(row,saved,TOL_MM)
    dot = np.sum(_faces(before.V,before.T)*_faces(saved,after.T),axis=1)
    if not np.isfinite(dot).all() or (dot<=0).any():
        raise ValueError(before.name+" の面につぶれまたは反転があります")


def _align(parts,names,edits):
    """寸法を変える部品と動かす部品の外接面を、変更前後で同じ位置にそろえる。"""
    by_name = {e["part"]:e for e in edits}
    links = []
    for moving in edits:
        if "align_with" not in moving:
            continue
        name,other = moving["align_with"],moving["part"]
        fixed = by_name[name]
        a,b = parts[names[name]],parts[names[other]]
        sa,ca = bounds(a.V)
        sb,cb = bounds(b.V)
        matches = []
        for i,key in enumerate(AXES):
            shift = moving["offset_mm"].get("xyz"[i])
            if not shift or key not in fixed.get("target_mm",{}) and key not in fixed.get("delta_mm",{}):
                continue
            sign = 1 if cb[i]>ca[i] else -1
            if abs(m_to_mm(cb[i]-ca[i]-sign*(sa[i]+sb[i])*.5))>1.e-5:
                continue
            if any(abs(cb[j]-ca[j])>=(sa[j]+sb[j])*.5 for j in range(3) if j!=i):
                continue
            change = fixed.get("delta_mm",{}).get(key)
            if change is None:
                change = fixed["target_mm"][key]-m_to_mm(sa[i])
            specified = fixed.get("anchor",{}).get(key)
            for anchor,pivot in ANCHORS.items():
                if specified and specified!=anchor:
                    continue
                if abs((sign*.5-pivot)*change-shift)<=1.e-5:
                    matches.append((key,anchor,sign))
        if len(matches)!=1:
            raise ValueError(name+" と "+other+" の外接面をそろえられません。寸法・移動量・固定端を確認してください")
        key,anchor,sign = matches[0]
        fixed.setdefault("anchor",{})[key] = anchor
        _validate(fixed)
        links.append(dict(resized=name,moved=other,axis=key,sign=sign))
    return links


def _gaps(links,items,tolerance):
    by_name = {m["part"]:m for m in items}
    measured = []
    for link in links:
        a,b = by_name[link["resized"]],by_name[link["moved"]]
        axis = link["axis"]
        for i,key in enumerate(AXES):
            gap = abs(a["center_mm"][i]-b["center_mm"][i])-(a["actual_mm"][key]+b["actual_mm"][key])*.5
            if key==axis:
                if abs(gap)>tolerance or (b["center_mm"][i]-a["center_mm"][i])*link["sign"]<=0:
                    raise ValueError("そろえる外接面の位置が計画と一致しません")
                measured.append(dict(link,gap_mm=gap))
            elif gap>=0:
                raise ValueError("指定した2部品の外接面が離れています")
    return measured


def _assembly_notes(rows):
    """編集する2部品の元の接面を比較する。外接箱だけで組付けの意図は決めない。"""
    def gaps(a,b,center,size):
        return [abs(a[center][i]-b[center][i])-(a[size][key]+b[size][key])*.5
                for i,key in enumerate(AXES)]

    notes = []
    for a,b in combinations(sorted(rows,key=lambda r:r["index"]),2):
        before = gaps(a,b,"center_mm","before_mm")
        axis = before.index(max(before))
        if abs(before[axis])>1.e-5 or any(g>=0 for i,g in enumerate(before) if i!=axis):
            continue
        after = gaps(a,b,"goal_center_mm","goal_mm")
        side = b["center_mm"][axis]-a["center_mm"][axis]
        if side*(b["goal_center_mm"][axis]-a["goal_center_mm"][axis])<=0:
            reason = "部品の並び順が変わります"
        elif max(after)>TOL_MM:
            reason = "外接面に隙間ができます"
        elif after[axis]<-TOL_MM:
            reason = "外接面が重なります"
        else:
            continue
        measured = after.index(max(after)) if max(after)>TOL_MM else axis
        notes.append(dict(parts=[a["part"],b["part"]],original_axis=AXES[axis],
                          axis=AXES[measured],gap_mm=after[measured],
                          reason=reason,hint="組み付けを確認してください。面をそろえる場合は anchor または align_with を指定できます。"))
    return notes


def _prepare(source,request):
    opts = choice(request).request
    if not source.is_file():
        raise ValueError("小物の設計JSONを指定してください")
    data = source.read_bytes()
    spec = json.loads(data,object_pairs_hook=_unique)
    parts = _build(spec)
    names = {p.name:i for i,p in enumerate(parts)}
    edits = opts.get("edits",[opts])
    rows = {}
    for edit in edits:
        if edit["part"] not in names:
            raise ValueError(edit["part"]+" が見つかりません。部品名は "+"、".join(names))
    links = _align(parts,names,edits)
    for edit in edits:
        i = names[edit["part"]]
        rows[i] = _plan(parts[i],i,edit)
    # 変更順によって結果を変えない。全部品を調べ終えてから1つの写しに適用。
    changed = deepcopy(spec)
    for i,row in rows.items():
        changed["parts"][i]["steps"].append(["move",row["move"]])
    candidate = _build(changed)
    for i,(before,after) in enumerate(zip(parts,candidate,strict=True)):
        _verify_part(before,after,rows.get(i))
    job = dict(version=1,kind="model.edit",request=deepcopy(request),
               source_sha256=sha256(data).hexdigest(),tolerance_mm=TOL_MM,
               preserved_parts=[name for name,i in names.items() if i not in rows])
    if "edits" in opts:
        job["edits"] = list(rows.values())
        if links:
            job["alignments"] = links
            _gaps(links,[dict(r,actual_mm=r["goal_mm"],center_mm=r["goal_center_mm"]) for r in rows.values()],TOL_MM)
    else:
        job.update(next(iter(rows.values())))
    return job,data,changed,parts,candidate


def _key(value):
    return sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()


def _read(root,name):
    path = root/name
    if not path.is_file() or path.resolve()!=path or path.stat().st_nlink!=1:
        raise ValueError(name+" が欠損またはリンクです")
    return path.read_bytes()


def _prior(root,job,changed,info):
    """保存済みのJSONを手順として実行せず、原本から組み直した設計と比較する。"""
    files = {}
    if root is None or os.environ.get("HALO_FRESH")=="1":
        return files
    try:
        marker = json.loads(_read(root,"checkpoint.json"),object_pairs_hook=_unique)
        if (marker["plan"]!=_key(job)
                or sha256(_read(root,"original.json")).hexdigest()!=job["source_sha256"]):
            raise ValueError("工程または原本の控えが異なります")
        for name in ("model.json","model.glb"):
            data = _read(root,name)
            if sha256(data).hexdigest()!=marker["files"][name]:
                raise ValueError(name+" の内容が変化しました")
            if name=="model.json" and _key(json.loads(data,object_pairs_hook=_unique))!=_key(changed):
                raise ValueError("部品の編集手順が異なります")
            files[name] = data
    except (OSError,ValueError,KeyError,TypeError,RuntimeError) as exc:
        info["reason"] = str(exc)
    return files


def _audit(job,original,parts,path):
    checks = portable.check_glb(parts,path)
    g = Glb(path)
    saved = [glb_to_skel(g.acc(m["primitives"][0]["attributes"]["POSITION"]).astype(float))
             for m in g.j["meshes"]]
    measures = []
    for row in job.get("edits",[job]):
        measures.append(_measure(row,saved[row["index"]],job["tolerance_mm"]))
    report = dict(checked=True,passed=True,glb=checks,preserved_parts=job["preserved_parts"])
    report["assembly"] = assembly.compare(original,parts,job,saved)
    if "edits" in job:
        report.update(edits=measures,max_error_mm=max(m["max_error_mm"] for m in measures))
        if job.get("alignments"):
            report["alignments"] = _gaps(job["alignments"],measures,job["tolerance_mm"])
    else:
        report.update(measures[0])
    return report


def _produce(folder,job,changed,parts,candidate,previous,info):
    files = _prior(previous,job,changed,info)
    model,glb = folder/"model.json",folder/"model.glb"
    if model.name in files:
        model.write_bytes(files[model.name])
        info["reused"].append("model")
    else:
        recovery.save(model,changed)
        info["recomputed"].append("model")
    if _key(json.loads(model.read_bytes(),object_pairs_hook=_unique))!=_key(changed):
        raise ValueError("保存した設計が異なります")
    marker = dict(plan=_key(job),files={model.name:recovery.digest(model)})
    recovery.save(folder/"checkpoint.json",marker)
    if glb.name in files:
        glb.write_bytes(files[glb.name])
        try:
            audit = _audit(job,parts,candidate,glb)
            info["reused"].append("glb")
        except (ValueError,TypeError,KeyError,IndexError,ArithmeticError) as exc:
            info["reason"] = str(exc)
    if "glb" not in info["reused"]:
        portable.save_glb(candidate,glb)
        audit = _audit(job,parts,candidate,glb)
        info["recomputed"].append("glb")
    marker["files"][glb.name] = recovery.digest(glb)
    recovery.save(folder/"checkpoint.json",marker)
    recovery.save(folder/"audit.json",audit)
    frame = np.concatenate([p.V for p in parts+candidate])
    for name,group in (("before",parts),("after",candidate)):
        sheet = portable.views(group,size=300,frame=frame)
        dest = folder/(name+".png")
        sheet.save(dest)
        with Image.open(dest) as saved:
            if saved.size!=(1200,600) or saved.tobytes()!=sheet.tobytes():
                raise ValueError("比較図が一致しません")
    info["recomputed"].append("views")
    return audit


def run(source,request,out=None,*,plan_only=False,resume=None):
    source = Path(source)
    previous = None
    if resume is not None:
        path = Path(resume)
        if request is not None or path.name!="plan.json" or path.is_symlink():
            raise ValueError("再開時は依頼を併用せず、保存した plan.json を指定してください")
        previous = path.resolve().parent
        stored = json.loads(_read(previous,"plan.json"),object_pairs_hook=_unique)
        if not isinstance(stored,dict) or stored.get("kind")!="model.edit":
            raise ValueError("小物編集の計画を指定してください")
        request = stored.get("request")
    job,data,changed,parts,candidate = _prepare(source,request)
    if previous and _key(job)!=_key(stored):
        raise ValueError("原本または計画が変化しました。新しく計画してください")
    if out is None and not plan_only:
        raise ValueError("新しい出力先 --out を指定してください")
    report = dict(ok=True,executed=False,checked=False,scope="plan",plan=job,quality="未確認")
    report["assembly"] = assembly.compare(parts,candidate,job)
    if notes := _assembly_notes(job.get("edits",[])):
        report["assembly_notes"] = notes
    if out is None:
        return report
    folder = Path(out)
    if previous and folder.resolve().is_relative_to(previous):
        raise ValueError("再開先は前回の出力先の外に指定してください")
    folder.mkdir(parents=True,exist_ok=False)
    recovery.save(folder/"plan.json",job)
    (folder/"original.json").write_bytes(data)
    report["folder"] = str(folder)
    if not plan_only:
        info = dict(reused=[],recomputed=[])
        report.update(ok=False,executed=True,scope="model.edit",recovery=info)
        try:
            audit = _produce(folder,job,changed,parts,candidate,previous,info)
            if source.read_bytes()!=data:
                raise ValueError("制作中に原本が更新されました")
            report.update(ok=True,checked=True,audit=audit,model=str(folder/"model.json"),
                          glb=str(folder/"model.glb"),views=str(folder/"after.png"),quality="目視未確認")
        except (OSError,ValueError,RuntimeError,ArithmeticError,ImportError) as exc:
            report["error"] = str(exc)
    recovery.save(folder/"result.json",report)
    return report
