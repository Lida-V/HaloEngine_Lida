# Copyright (c) 2026 Lida
"""作品の最終形。元データを保持し、変更のある部品の配列だけを再評価する。"""
import json
from copy import copy, deepcopy
from pathlib import Path
import numpy as np
from .core import cache
from .core.geom import normals, follow_normals, unit
from .modeling import Mesh, Surface, History
from .modeling.bounds import update_object_circle
from .modeling.history import checked, TARGETS
from .modeling.lod import validate_lod_spec, MultiDistanceLOD
from .modeling.rebind import rebind_steps
from .modeling.weights import weight_loss
from .modeling.zones import (
    validate_zones_spec,
    has_zone_fields,
    checked_zone_steps,
    expand_zone_steps,
)
from .world.terrain_edit import (
    is_editable_world_part,
    has_region_fields,
    checked_world_steps,
    apply_world_part_steps,
    GroundHeightOverlay,
    sync_ground_fluid,
)


def read(folder):
    path = Path(folder)/"modifiers.json"
    if not path.is_file():
        return {}
    def unique(items):
        values = {}
        for k,v in items:
            if k in values:
                raise ValueError(f"modifiers.json: キー重複 {k}")
            values[k] = v
        return values
    doc = json.loads(path.read_text("utf8"),object_pairs_hook=unique)
    if not isinstance(doc,dict) or set(doc)-{"parts","world"}:
        raise ValueError("modifiers.json: parts と world が使えます")
    for group, entries in doc.items():
        if not isinstance(entries,dict):
            raise ValueError(f"modifiers.json {group}: 部品名ごとの指定が必要です")
        for name, spec in entries.items():
            at = f"modifiers.json {group}.{name}"
            fields = {"steps","cursor","source","normals","max_weight_loss"}
            fields.add("fit_skin" if group=="parts" else "lod")
            if group=="parts":
                fields.update(("shot_repair","follow_split","zones"))
                if isinstance(spec,dict) and "shot_repair" in spec:
                    from .cloth_shots import validate
                    validate(spec["shot_repair"],name)
                if isinstance(spec,dict) and "zones" in spec:
                    try:
                        validate_zones_spec(spec["zones"])
                    except ValueError as e:
                        raise ValueError(f"{at}: {e}") from e
            if not name or not isinstance(spec,dict) or set(spec)-fields:
                raise ValueError(f"{at}: 指定できるのは {sorted(fields)} です")
            if type(spec.get("fit_skin",False)) is not bool:
                raise ValueError(f"{at}: fit_skin は真偽値です")
            limit = spec.get("max_weight_loss",1)
            if type(limit) not in (int,float) or not 0<=limit<=1:
                raise ValueError(f"{at}: max_weight_loss は0〜1の割合です")
            if spec.get("normals","geometry") not in ("geometry","follow"):
                raise ValueError(f"{at}: normals は geometry または follow です")
            try:
                raw_steps = spec.get("steps")
                if group == "world" and has_region_fields(raw_steps):
                    steps = checked_world_steps(raw_steps, checked)
                elif has_zone_fields(raw_steps):
                    steps = checked_zone_steps(raw_steps, spec.get("zones"), checked)
                else:
                    steps = checked(raw_steps)
            except ValueError as e:
                raise ValueError(f"{at}: {e}") from e
            if "lod" in spec:
                try:
                    validate_lod_spec(spec["lod"], len(steps))
                except ValueError as e:
                    raise ValueError(f"{at}: {e}") from e
            cursor = spec.get("cursor",len(steps))
            if "follow_split" in spec and not any(s["id"]==spec["follow_split"] and s["op"]=="split_edge"
                                                   and "film" in s.get("targets",TARGETS) for s in steps):
                raise ValueError(f"{at}: follow_split は映像で使う split_edge の操作IDです")
            if type(cursor) is not int or not 0<=cursor<=len(steps):
                raise ValueError(f"{at}: cursor は 0〜{len(steps)} の整数です")
    return doc


def recipes(folder, actor):
    """背景は場面、人物の編集履歴は character.from の参照先から読む。"""
    data = read(folder)
    if actor == folder:
        return data
    if data.get("parts"):
        raise ValueError("modifiers.json の parts は、人物を呼んだ先の作品に書いてください")
    return dict(data, parts=read(actor).get("parts", {}))


def signature(p):
    # 位置の手直しでIDを変えず、番号・面の順・溶接の変更は検出する。
    return cache.digest(p.name,len(p.V),p.T,p.mat,p.quads,p.weld)


def rebind_spec(old_part, new_part, spec, *, pos_tol=1e-4, normal_tol=0.95, area_tol=0.25, strict=True):
    """元部品差し替え時に spec の steps 内 ID を安全に再対応し、新 spec とレポートを返す。"""
    report = rebind_steps(
        surface(old_part), surface(new_part), spec.get("steps", []),
        pos_tol=pos_tol, normal_tol=normal_tol, area_tol=area_tol, strict=strict,
    )
    new_spec = deepcopy(spec)
    new_spec["steps"] = report["steps"]
    if report["ok"]:
        new_spec["source"] = signature(new_part)
    return new_spec, report


def attributes(p):
    return {k:a for k,a in vars(p).items() if k not in
            {"V","T","N","quads","faces","mat","weld"} and
            isinstance(a,np.ndarray) and a.ndim and len(a)==len(p.V)}


def surface(p):
    mesh,_ = Mesh.read(p.V,p.T,p.mat,p.quads)
    blocks = [*p.W.values(),*p.keys.values()]
    return Surface(mesh,weld=p.weld,deformation=np.column_stack(blocks) if blocks else None,
                   attributes=attributes(p))


def evaluate(p, steps, target, normal_mode="geometry", zones_spec=None):
    source = surface(p)
    if zones_spec is not None and has_zone_fields(steps):
        steps = expand_zone_steps(source, steps, zones_spec, keys=p.keys, target=target)
    changed = any(s["op"]!="move" for s in steps)
    follow = changed and p.N is not None and normal_mode=="follow"
    if follow:
        source.data["_shade"] = np.asarray(p.N,float)
        source.data["_rest"] = normals(p.V,p.T,p.weld)
    state = History(source,steps,target).evaluate()
    mesh = state.mesh()
    v = mesh.vertices.copy()
    if changed:
        t,src = mesh.triangulate()
        mat,quads = mesh.materials[src],mesh.polygons()
        weld = np.unique(state.ids,return_inverse=True)[1].ravel()
        g = normals(v,t,weld)
        if follow:
            # 陰影用と元の面の法線を同じ比率で補間。打ち消し合ったら新しい面を使う。
            shade,rest = unit(state.data.pop("_shade")),unit(state.data.pop("_rest"))
            valid = (np.linalg.norm(shade,axis=1)>.999)&(np.linalg.norm(rest,axis=1)>.999)
            if all(len(f)==3 for f in source.faces) and all(
                    s.get("scheme")=="linear" or (s["op"]=="move" and "ids" not in s) for s in steps):
                # 三角面の線形分割では面自体が回らない。頂点の平均法線の変化を掛けない。
                g[valid] = shade[valid]
            else:
                g[valid] = follow_normals(shade[valid],rest[valid],g[valid])
        if not len(t) or not np.all(np.isfinite(state.values)):
            raise ValueError("結果が空または非有限です")
        a,b,c = v[t].transpose(1,0,2)
        if np.any(np.linalg.norm(np.cross(b-a,c-a),axis=1)<1e-15):
            raise ValueError("面がつぶれました。modifiers の --raw --audit で元の網目を確認してください")
    else:
        t,mat,quads,weld = p.T,p.mat,p.quads,p.weld
        g = p.N
        if any("ids" in s for s in steps):
            def flat(x):
                a,b,c = x[t].transpose(1,0,2)
                return np.linalg.norm(np.cross(b-a,c-a),axis=1)<1e-15
            if np.any(flat(v)&~flat(p.V)):
                raise ValueError("頂点の移動で面がつぶれました")
            if p.N is not None:
                g = follow_normals(p.N,normals(p.V,t,weld),normals(v,t,weld))
    w = {k:state.values[:,3+i].copy() for i,k in enumerate(p.W)}
    keys = {}
    for i,k in enumerate(p.keys):
        j = 3+len(w)+i*3
        keys[k] = state.values[:,j:j+3].copy()
    return dict(V=v,T=t,mat=mat,N=g,quads=quads,weld=weld,W=w,keys=keys,**state.data)


def check_weights(p,spec,label):
    if "max_weight_loss" in spec and p.W:
        used = np.unique(p.T)
        lost = weight_loss(np.column_stack(list(p.W.values()))[used])
        if len(lost) and lost.max()>spec["max_weight_loss"]:
            raise ValueError(f"modifiers.json {label}: 頂点{used[lost.argmax()]} の重みの損失 "
                             f"{lost.max():.6%} が max_weight_loss を超えます。--audit で確認してください")
    return p


def convert(p, spec, target, report, *, fresh=False):
    if target not in TARGETS:
        raise ValueError(f"用途が不明です {target}")
    source = signature(p)
    if spec.get("source",source)!=source:
        raise ValueError(f"{p.name}: 元の網目が変わりました。source と選択IDを確認してください")
    steps = [s for s in spec["steps"][:spec.get("cursor")] if target in s.get("targets",TARGETS)]
    label = f"{target}/{p.name}"
    if not steps:
        report[label] = "source"
        return check_weights(p,spec,label)
    # ターゲット別の処理列が同じ場合は安全に共有。材質は常に現在の部品から取る。
    normal_mode = spec.get("normals","geometry")
    zones_spec = spec.get("zones")
    key = cache.digest(source,p.V,p.N,list(p.W.items()),list(p.keys.items()),attributes(p),normal_mode,
                       zones_spec,[{k:v for k,v in s.items() if k!="targets"} for s in steps])
    use_disk = cache.disk_enabled()
    data = None if fresh else cache.CACHE.get("modifiers",key,disk=use_disk)
    if data is None:
        try:
            data = evaluate(p,steps,target,normal_mode,zones_spec=zones_spec)
        except ValueError as e:
            raise ValueError(f"modifiers.json {label}: {e}") from e
        if not fresh:
            cache.CACHE.put("modifiers",key,data,disk=use_disk)
        report[label] = "built"
    else:
        report[label] = "hit"
    result = copy(p)
    vars(result).update(data)
    if hasattr(result,"faces"):
        result.faces = result.quads
    return check_weights(result,spec,label)


def character(b, entries, target, report, partial=False):
    if not entries:
        return
    out = {}
    for name,spec in entries.items():
        if name not in b.parts:
            if partial:
                continue
            raise ValueError(f"modifiers.json parts: 部品 {name} がありません")
        p = character_source(b,name)
        result = convert(p,spec,target,report)
        if target=="film" and "shot_repair" in spec:
            from .cloth_shots import attach
            item = spec["shot_repair"]
            if not partial or item["against"] in b.parts:
                result = attach(b,name,result,item)
        if target=="film" and "follow_split" in spec:
            from .split_pose import attach as split_attach
            result = split_attach(b,p,result,spec)
        if result is not p:
            out[name] = result
    b.parts.update(out)


def character_source(b,name):
    p = b.parts[name]
    if p is b.face and p.quads is None:
        from .quality.source import quads
        original = quads(b,{name:p}).get(name)
        if original is not None:
            p = copy(p)
            p.quads = original
    return p


def has_history(folder, name):
    """部品に編集の履歴があるか。{"steps": []} だけの指定（採用済みの形に替えず、元の形を使う）は、履歴に数えない"""
    spec = read(folder).get("parts",{}).get(name)
    return spec is not None and bool(spec.get("steps") or set(spec)-{"steps","source"})


def cloth_keys(base):
    """撮影と骨の編集後に計算する補正キー。"""
    parts = base.parts.values()
    shots = [k for p in parts for _, k in getattr(p, "shot_repairs", None) or ()]
    split = [k for p in parts for g in getattr(p, "split_pose", None) or () for k in g[2]]
    folds = [k for p in parts for _, k in getattr(p, "fold_curves", None) or ()]
    return shots, split, folds


def correct_cloth(stage, plan, keys):
    """重みが決まった後、カット・分割点・折り目の順に補正する。"""
    shots, split, folds = keys
    if shots:
        from .cloth_shots import apply
        apply(stage, plan)
    if split:
        from .split_pose import apply
        plan.report.pop("follow_split", None)
        apply(stage, plan)
    if folds:
        from .cloth_fold_motion import apply
        apply(stage, plan)


def fit_plan(stage,plan):
    from .modeling.fit import fit_weights
    from .core.coords import m_to_mm
    matrices = np.stack([stage.rig.matrices(plan.D,plan.P,f,plan.root[f]) for f in range(plan.F)])
    drive = stage.base.drive(plan.D)
    curves = {k:np.asarray(plan.w.get(k,0.))+np.asarray(drive.get(k,0.))
              for k in set(plan.w)|set(drive)}
    plan.skins = {}
    stats = {}
    for name in stage.fit_parts:
        p = stage.base.parts[name]
        plan.skins[name],r = fit_weights(p.V,p.W,stage.rig.i,matrices,p.keys,curves)
        for key in ("before","after"):
            r["candidate_"+key+"_mm"] = float(m_to_mm(r.pop(key+"_m")))
        stats[name] = r
    plan.report["skin_fit"] = stats
    apply_skins(stage,plan)


def apply_skins(stage,plan):
    for name,skin in plan.skins.items():
        part = stage.base.parts[name]
        if getattr(part,"fitted_skin",None) is not skin:
            part.fitted_skin = skin
            if stage.R is not None and name in stage.R.mesh:
                stage.R.set_skin(name,skin)


def coarse_positions(spec,far,near):
    """細分後と同じ頂点順で、遠景の三角形上にある位置を返す。"""
    steps = spec["steps"][:spec.get("cursor")]
    film,game = [[s for s in steps if target in s.get("targets",TARGETS)] for target in ("film","game")]
    if film[:-1]!=game or not film or film[-1]["op"]!="subdiv":
        raise ValueError(f"{far.name}: blend は game と同じ操作列の末尾に film 専用の細分が1回必要です")
    state = surface(far)
    faces = state.faces
    if any(len(f)>4 for f in faces):
        raise ValueError(f"{far.name}: blend は三角面と四角面に対応します")
    state.subdivide(film[-1]["id"],"linear")
    if not np.array_equal(state.mesh().triangulate()[0],near.T):
        raise ValueError(f"{far.name}: blend の細分後の面順を確認してください")
    v = state.values[:,:3].copy()
    # 四角の中心は遠景の対角線上に置く。反った四角でも元の2三角を保つ。
    for k,face in enumerate(faces,len(v)-len(faces)):
        if len(face)==4:
            v[k] = (v[face[0]]+v[face[2]])*.5
    return v


class DistanceLOD:
    """ゲームは遠景を基本の形にする。配置の原点までの距離で近景に切り替える。"""
    def __init__(self,obj,near,far,settings,coarse=None):
        self.obj,self.near,self.far = obj,near,far
        self.coarse = coarse
        self.factor = 0.
        self.enter,self.leave = settings["near"],settings["far"]
        self.close = False
        self.switches = 0

    def register(self,renderer):
        renderer.add(self.near)
        renderer.show(self.near.name,False)
        self.close = False
        self.factor = 0.

    def draw(self,renderer,eye,time):
        from .world import tracks
        from .world.mesh import rotz
        pose = tracks.sample(self.obj,time)
        distance = float(np.linalg.norm(np.asarray(eye)-pose[:3]))
        close = distance<self.leave if self.close else distance<=self.enter
        factor = float(close)
        if self.coarse is not None:
            t = min(1.,max(0.,(self.leave-distance)/(self.leave-self.enter)))
            factor = t*t*(3.-2.*t)
            close = factor>0
        active = self.near if close else self.far
        v = active.V
        if close and factor<1.:
            v = self.coarse+(v-self.coarse)*factor
        if self.obj.get("keys"):
            base = tracks.rest(self.obj)
            rotation = rotz(pose[3]-base[3]).T*(pose[4]/base[4])
            renderer.add(active,V=(v-base[:3])@rotation+pose[:3])
        elif self.coarse is not None and close and factor!=self.factor:
            renderer.add(active,V=v)
        self.factor = factor
        if close!=self.close:
            renderer.show(self.far.name,not close)
            renderer.show(self.near.name,close)
            renderer.reset_history()
            self.switches += 1
            self.close = close
        return active


def scene(w, entries, target, report):
    if not entries:
        return
    from .world import tracks, contacts
    parts = {p.name:p for p in w.parts}
    objects = {n:o for o in w.objects for n,a,b in o["spans"]
               if n.startswith(("world.model.", "world.glb.")) and a==0 and b==len(parts[n].V)}
    w.physics_parts = {}
    w.model_lods = {}
    ground_edited = False
    for name,spec in entries.items():
        if name not in objects and not (
            is_editable_world_part(name)
            and name in parts
            and not name.startswith(("world.model.", "world.glb."))
        ):
            raise ValueError(f"modifiers.json world: 独立した自作モデル・直接配置GLBまたは編集可能な地形・草木 {name} がありません")
        source = parts[name]
        if name not in objects:
            p = apply_world_part_steps(source, spec, target, report, convert_fn=convert)
            parts[name] = p
            if name == "world.ground" and p is not source:
                ground_edited = True
            continue
        obj = objects[name]
        if target=="game" and "lod" in spec and "levels" in spec["lod"]:
            lod_cfg = validate_lod_spec(spec["lod"], len(spec.get("steps", ())))
            level_parts = []
            last_idx = len(lod_cfg["levels"]) - 1
            for i, lv in enumerate(lod_cfg["levels"]):
                lv_target = lv.get("target", target)
                lv_spec = {k: v for k, v in spec.items() if k != "lod"}
                if "cursor" in lv:
                    lv_spec["cursor"] = lv["cursor"]
                lv_part = copy(convert(source, lv_spec, lv_target, report))
                if i < last_idx:
                    lv_part.name = f"{name}@lod{i}"
                    if lv_part.name in parts:
                        raise ValueError(f"{name}: lod 名 {lv_part.name} が既存部品と重複しています")
                else:
                    lv_part.name = name
                level_parts.append(lv_part)
            p = level_parts[-1]
            thresholds = [lv["max_distance"] for lv in lod_cfg["levels"][:-1]]
            coarse = None
            if lod_cfg["blend"]:
                coarse_map = {}
                for i in range(last_idx):
                    lv_hi, lv_lo = lod_cfg["levels"][i], lod_cfg["levels"][i + 1]
                    if (lv_hi.get("target", target) == "film" and lv_lo.get("target", target) == "game"
                        and "cursor" not in lv_hi and "cursor" not in lv_lo):
                        try:
                            coarse_map[i] = coarse_positions(spec, level_parts[i + 1], level_parts[i])
                        except ValueError:
                            pass
                if coarse_map:
                    coarse = coarse_map
            w.model_lods[name] = MultiDistanceLOD(
                obj, level_parts, thresholds,
                hysteresis=lod_cfg["hysteresis"], blend=lod_cfg["blend"], lazy=lod_cfg["lazy"],
                coarse=coarse, pose_sampler=tracks.sample, rest_pose=tracks.rest(obj),
            )
        else:
            p = convert(source,spec,target,report)
            if target=="game" and "lod" in spec:
                near = copy(convert(source,spec,"film",report))
                near.name = name+"@near"
                if near.name in parts or len(near.T)<=len(p.T):
                    raise ValueError(f"{name}: lod には game より面数の多い film と空き名 {near.name} が必要です")
                coarse = coarse_positions(spec,p,near) if spec["lod"].get("blend") else None
                w.model_lods[name] = DistanceLOD(obj,near,p,spec["lod"],coarse)
        collision = convert(source,spec,"physics",report)
        w.physics_parts[name] = collision
        if obj.get("platform"):
            p = copy(p)
            p.platform_mesh = (collision.V,collision.T)
        parts[name] = p
        obj["spans"] = [(n,a,len(p.V) if n==name else b) for n,a,b in obj["spans"]]
    w.parts = [parts[p.name] for p in w.parts]
    w.stats["by_part"] = {p.name:len(p.T) for p in w.parts}
    w.stats["triangles"] = sum(w.stats["by_part"].values())
    if ground_edited:
        w.ground = GroundHeightOverlay(w.ground, parts["world.ground"])
        if w.fluid is not None:
            sync_ground_fluid(w.fluid, w.ground)
    for obj in w.objects:
        span = obj.get("circle_span")
        if (span and span[1] > span[0] and not obj.get("platform")
            and any(n in w.physics_parts for n, a, b in obj["spans"] if b > a)):
            meshes = [
                (w.physics_parts[n].V, w.physics_parts[n].T) if n in w.physics_parts else (parts[n].V, parts[n].T)
                for n, a, b in obj["spans"] if b > a
            ]
            if meshes:
                update_object_circle(w.space.c, span, meshes)
    if w.tracked:
        tracks.prepare(w)
        w.contacts = contacts.Contacts(w)
    if w.fluid is not None:
        # 世界のキャッシュは編集前に作る。変更した遮雨面や浅水障害物を描画開始前に反映する。
        w.fluid.refresh_obstacles(w)


def inspect(args):
    """選択用の元の番号、子要素と用途ごとの面数。描画器は起動しない。"""
    from .cli import load
    from .stage import Stage
    folder, config = load(args.project)
    group = "world" if args.world else "parts"
    st = Stage(config,folder,world=args.world,plan_only=True,model_target=None)
    parts = ({p.name:p for p in st.world.parts if is_editable_world_part(p.name)}
             if args.world else st.base.parts if st.base else {})
    if not args.part:
        return dict(group=group,parts=list(parts))
    if args.part not in parts:
        raise ValueError(f"{group}: 部品がありません {args.part}")
    p = parts[args.part] if args.world else character_source(st.base,args.part)
    data = {} if args.raw else read(folder) if args.world else recipes(folder, st.actor)
    spec = data.get(group,{}).get(args.part,{})
    if spec.get("source",signature(p))!=signature(p):
        raise ValueError("元の網目が変わりました。--raw で選択IDを確認してください")
    raw_steps = spec.get("steps",[])
    if args.world and not args.raw and has_region_fields(raw_steps):
        p = apply_world_part_steps(p, spec, args.target, {}, convert_fn=convert)
        hist = History(surface(p), [], args.target)
        result = hist.seek(hist.cursor)
    elif spec.get("zones") and has_zone_fields(raw_steps):
        src = surface(p)
        cursor = spec.get("cursor", len(raw_steps))
        steps_to_run = expand_zone_steps(src, raw_steps[:cursor], spec["zones"], keys=p.keys, target=args.target)
        hist = History(src, steps_to_run, args.target)
        result = hist.seek(hist.cursor)
    else:
        hist = History(surface(p),raw_steps,args.target)
        result = hist.seek(spec.get("cursor",hist.cursor))
    span = slice(args.offset,args.offset+args.limit)
    used = sorted({i for f in result.faces for i in f})
    edges = result.edges()
    report = dict(part=p.name,source=signature(p),cursor=hist.cursor,target=args.target,
                triangles=sum(len(f)-2 for f in result.faces),faces=len(result.faces),
                vertices=[dict(id=result.ids[i],xyz=result.values[i,:3].tolist()) for i in used[span]],
                edges=list(edges)[span], polygons=[dict(id=k,points=[result.ids[i] for i in f])
                for k,f in zip(result.fid[span],result.faces[span])],
                descendants={k:result.resolve(k,True) for k in args.resolve})
    if getattr(args,"audit",False):
        report["audit"] = {name:dict(count=len(ids),ids=ids[span])
                           for name,ids in result.audit(edges).items()}
        if p.W:
            lost = weight_loss(result.values[used,3:3+len(p.W)])
            ranked = np.flatnonzero(lost>0)
            ranked = ranked[np.argsort(-lost[ranked],kind="stable")]
            report["audit"]["weight_loss"] = dict(count=len(ranked),max=float(lost.max(initial=0)),
                vertices=[dict(slot=used[i],id=result.ids[used[i]],loss=float(lost[i])) for i in ranked[span]])
    return report


def register(add):
    from .model_crossings import register as register_crossings
    register_crossings(add)
    p = add("modifiers",inspect,"非破壊編集の部品、点・辺・面のIDと分岐を調べる")
    p.add_argument("--part")
    p.add_argument("--target",choices=TARGETS,default="film")
    p.add_argument("--world",action="store_true")
    p.add_argument("--raw",action="store_true")
    p.add_argument("--audit",action="store_true",help="つぶれた面・三面以上の辺・巻き順の不一致の数とID")
    p.add_argument("--resolve",action="append",default=[])
    p.add_argument("--offset",type=int,default=0)
    p.add_argument("--limit",type=int,default=16)
