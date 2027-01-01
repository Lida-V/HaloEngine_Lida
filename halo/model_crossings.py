# Copyright (c) 2026 Lida
"""仕上げ後の部品同士を、映像の骨・表情・補正で変形してから検査する。"""
import numpy as np
from .core.coords import m_to_mm,mm_to_m


def hits(a,b,va,vb):
    from .quality.cross import crossing
    if a is b:
        weld = a.part.weld
        groups = a.tri if weld is None else weld[a.tri]
        h = crossing(va,a.tri,GA=groups)
    else:
        h = crossing(va,a.tri,vb,b.tri)
    faces = np.column_stack((a.faces[h["i"]],b.faces[h["j"]]))
    if a is b:
        faces.sort(axis=1)
    pairs = [tuple(map(int,row)) for row in faces]
    return pairs,h


def intervals(frames):
    if not frames: return []
    return [[int(g[0]),int(g[-1])] for g in np.split(frames,np.flatnonzero(np.diff(frames)>1)+1)]


def precision_diff(a,b,ids,va,vb,frame):
    """入力の骨・形状・重みは同一。骨の合成と頂点への適用だけを倍精度にする。"""
    other = hits(a,b,va,vb)[0]
    before,after = set(ids),set(other)
    if before==after:
        return None
    return dict(frame=frame,stage_only=sorted(before-after),double_only=sorted(after-before))


def exposure(scene,h,indices):
    """追加された交線を3点ずつ本番カメラから確認。面の重なりだけの場合は除く。"""
    from .film.output_match import rays
    idx = [i for i in indices if not h["flat"][i]]
    if not idx:
        return {}
    t = np.array([.2,.5,.8])[None,:,None]
    points = (h["p0"][idx,None]*(1-t)+h["p1"][idx,None]*t).reshape(-1,3)
    clip = np.c_[points,np.ones(len(points))] @ (scene.proj @ scene.view).T
    w = clip[:,3]
    screen = (w>0)&(clip[:,2]>=0)&(clip[:,2]<=w)&(np.abs(clip[:,:2])<=w[:,None]).all(1)
    seen = np.zeros_like(screen)
    if screen.any():
        xy = clip[screen,:2]/w[screen,None]
        origin,direction = rays(scene.view,scene.proj,xy)
        depth = np.linalg.norm(points[screen]-origin,axis=1)
        first,_,_ = scene.first(origin,direction,xy.min(0)-1e-6,xy.max(0)+1e-6,w[screen].max()+1e-5)
        seen[screen] = first>=depth-1e-5
    return {i:("visible" if vis else "hidden" if inside else "outside")
            for i,vis,inside in zip(idx,seen.reshape(-1,3).any(1),screen.reshape(-1,3).any(1))}


def exposed(scene,h,indices):
    values = list(exposure(scene,h,indices).values())
    return {k:values.count(k) for k in ("visible","hidden","outside")}


def scan(stage,plan,pairs,first=0,last=None,limit=3,visibility=False,rest_details=False,*,
         sweep_mm=None,sweep_pairs=False,sweep_depth=1,sweep_rotation=False,precision_check=False,
         sweep_views=False,sweep_events=False,sweep_curve=None,curve_detail=0):
    if type(curve_detail) is not int or not 0<=curve_detail<=6 or (curve_detail and sweep_curve is None):
        raise ValueError("--curve-detail は --sweep-curve と一緒に追加の二分段数を1〜6で指定してください")
    if sweep_curve is not None:
        if type(sweep_curve) is not int or not 1<=sweep_curve<=8 or any(x==y for x,y in pairs):
            raise ValueError("--sweep-curve は異なる2部品で、二分の段数を1〜8で指定してください")
        from .model_bend import interval as curve_interval,summary as curve_summary
    if sweep_events and any(x==y for x,y in pairs):
        raise ValueError("--sweep-events は異なる2部品で指定してください")
    if sweep_views and not sweep_rotation:
        raise ValueError("--sweep-views は --sweep-rotation と一緒に指定してください")
    visibility = visibility or sweep_views
    if sweep_rotation and (not sweep_pairs or type(sweep_depth) is not int or sweep_depth<2):
        raise ValueError("--sweep-rotation は --sweep-pairs と --sweep-depth 2〜8 が必要です")
    if type(sweep_depth) is not int or not 1<=sweep_depth<=8 or (sweep_depth!=1 and not sweep_pairs):
        raise ValueError("--sweep-depth は --sweep-pairs と一緒に1〜8で指定してください")
    if sweep_pairs and sweep_mm is None:
        raise ValueError("--sweep-pairs は --sweep-mm と一緒に指定してください")
    from .move.audit import Surface, frame_data
    from .film.camera import shot_frames
    end = plan.F-1 if last is None else last
    if not 0<=first<=end<plan.F or not 0<=limit<=100:
        raise ValueError("開始・終了は0始まりで範囲内、limit は0〜100です")
    surfaces = {}
    for name in dict.fromkeys(k for pair in pairs for k in pair):
        if name not in stage.base.parts:
            raise ValueError(f"部品がありません {name}")
        q = Surface(stage.base.parts[name],stage.rig,stage.scale)
        if not len(q.tri):
            raise ValueError(f"表示対象の面がありません {name}")
        surfaces[name] = q
    driven = {k:np.broadcast_to(np.ravel(v),(plan.F,)) for k,v in stage.base.drive(plan.D).items()}
    rest = {k:q.part.V*stage.scale for k,q in surfaces.items()}
    base,ledgers = [],[]
    for x,y in pairs:
        initial = hits(surfaces[x],surfaces[y],rest[x],rest[y])
        base.append(set(initial[0]))
        if rest_details:
            from .cloth_rest import Ledger
            ledgers.append(Ledger(surfaces[x],surfaces[y],initial))
    reports = [dict(parts=list(pair),rest_pairs=len(initial),frames=[]) for pair,initial in zip(pairs,base)]
    if sweep_curve is not None:
        for row in reports:
            row["curve"] = []
    if sweep_events:
        from .geo.events import KINDS, SPACE, TIME, interval as event_interval
        for row in reports:
            row["events"] = dict(scope="linear_interior",space_m=SPACE,time_fraction=TIME,intervals=[])
    if precision_check:
        for row in reports:
            row["precision"] = dict(scope="skin_arithmetic",changes=[],max_mm=0.)
    if sweep_mm is not None:
        from .geo.sweep import Intervals
        if not np.isfinite(sweep_mm) or sweep_mm<0 or any(x==y for x,y in pairs):
            raise ValueError("--sweep-mm は異なる部品と0以上の有限な間隔を指定してください")
        for row in reports:
            row["sweep"] = dict(gap_mm=sweep_mm,intervals=[])
    if visibility:
        from .film.output_match import Frames,Scene
        scene = Scene(Frames(stage,plan))
    for shot,(start,n) in zip(plan.shots,shot_frames(plan.shots,plan.fps)):
        previous = None
        if sweep_events:
            prior = [set() for _ in pairs]
        if sweep_mm is not None:
            tools = [Intervals(surfaces[x].tri,surfaces[y].tri,mm_to_m(sweep_mm),pairwise=sweep_pairs,depth=sweep_depth)
                     for x,y in pairs]
        for f in range(max(first,start),min(end+1,start+n)):
            matrix,keys = frame_data(stage,plan,shot,f,driven)
            v = {k:q.vertices(matrix,keys) for k,q in surfaces.items()}
            if precision_check:
                high = matrix.astype(float)
                wide = {k:q.vertices(high,keys) for k,q in surfaces.items()}
                peak = {k:float(m_to_mm(np.linalg.norm((wide[k]-v[k])[q.used],axis=1).max()))
                        for k,q in surfaces.items()}
            ready = False
            for pos,(row,(x,y),initial) in enumerate(zip(reports,pairs,base)):
                ids,h = hits(surfaces[x],surfaces[y],v[x],v[y])
                if sweep_curve is not None and previous is not None:
                    old,old_keys = previous
                    data = curve_interval(stage.rig,plan,shot,f-1,(surfaces[x],surfaces[y]),
                                          (old_keys,keys),((old[x],old[y]),(v[x],v[y])),sweep_curve,curve_detail)
                    row["curve"].append(dict(start=f-1,end=f,**data))
                if sweep_events:
                    current = set(ids)
                    if previous is not None:
                        old,_ = previous
                        events = event_interval(surfaces[x],surfaces[y],(old[x],old[y]),(v[x],v[y]),
                                                prior[pos]|current)
                        row["events"]["intervals"].append(dict(start=f-1,end=f,**events))
                    prior[pos] = current
                if precision_check:
                    note = row["precision"]
                    note["max_mm"] = max(note["max_mm"],peak[x],peak[y])
                    change = precision_diff(surfaces[x],surfaces[y],ids,wide[x],wide[y],f)
                    if change is not None:
                        note["changes"].append(change)
                if sweep_mm is not None:
                    interval = tools[pos].push(f,v[x],v[y],h)
                    if interval is not None:
                        if sweep_rotation:
                            from .model_arc import recheck
                            old,old_keys = previous
                            interval["rotation"] = recheck(stage,plan,shot,interval,
                                (surfaces[x],surfaces[y]),(old_keys,keys),((old[x],old[y]),(v[x],v[y])))
                            if visibility:
                                from .model_arc_view import inspect
                                inspect(scene,interval,views=sweep_views)
                        row["sweep"]["intervals"].append(interval)
                new = [i for i,key in enumerate(ids) if key not in initial]
                longest = sorted(new,key=lambda i:-h["length"][i])[:limit]
                examples = [dict(triangles=ids[i],length_mm=float(m_to_mm(h["length"][i])),
                                 flat=bool(h["flat"][i]),
                                 segment_m=None if h["flat"][i] else [h["p0"][i].tolist(),h["p1"][i].tolist()])
                            for i in longest]
                row["frames"].append(dict(frame=f,pairs=len(ids),new=len(new),flat=int(h["flat"].sum()),
                                          new_length_mm=float(m_to_mm(h["length"][new].sum())),examples=examples))
                if visibility:
                    if (new or rest_details) and not ready:
                        scene.update(f)
                        ready = True
                    labels = exposure(scene,h,new)
                    row["frames"][-1]["camera"] = {label:sum(x==label for x in labels.values())
                                                   for label in ("visible","hidden","outside")}
                    if rest_details:
                        row["frames"][-1]["visible_triangles"] = [ids[i] for i,x in labels.items() if x=="visible"]
                if rest_details:
                    camera = exposure(scene,h,[i for i,p in enumerate(ids) if p in initial]) if visibility else None
                    ledgers[pos].record(f,ids,h,camera)
            if sweep_rotation or sweep_events or sweep_curve is not None:
                previous = v,keys
    for row,ledger in zip(reports,ledgers):
        row["rest_regions"] = ledger.finish()
    for row in reports:
        frames = row["frames"]
        if sweep_curve is not None:
            row["curve"] = curve_summary(row["curve"],sweep_curve,curve_detail)
        if sweep_events:
            events = row["events"]
            data = events["intervals"]
            for name in ("total","boxes","tested","existing",*KINDS):
                events[name] = sum(r[name] for r in data)
            events["existing_by_kind"] = {k:sum(r["existing_by_kind"][k] for r in data) for k in KINDS}
        if sweep_mm is not None:
            sweep = row["sweep"]
            flags = [v["ccd_clear"] for v in sweep["intervals"]]
            sweep.update(clear=flags.count(True),flagged=flags.count(False),unmeasured=flags.count(None))
            partial = [v["partial"]["ccd_clear"] for v in sweep["intervals"] if "partial" in v]
            sweep["partial"] = dict(clear=partial.count(True),flagged=partial.count(False),
                                    unmeasured=partial.count(None))
            if sweep_pairs:
                if sweep_depth>1:
                    sweep["depth"] = sweep_depth
                checks = [v["pairwise"]["ccd_clear"] for v in sweep["intervals"] if "pairwise" in v]
                sweep["pairwise"] = dict(clear=checks.count(True),flagged=checks.count(False),
                                         unmeasured=checks.count(None))
            if sweep_rotation:
                cases = [q for item in sweep["intervals"] for q in item["rotation"]]
                from .model_arc import STEPS
                sweep["rotation"] = dict(scope="candidate_edges",steps=STEPS,candidates=len(cases),
                    with_contact=sum(bool(q["contacts"]) for q in cases),
                    anchored_with_contact=sum(bool(q["anchored_contacts"]) for q in cases),
                    endpoint_sensitive=sum(q.get("endpoint_sensitive",False) for q in cases),
                    unmeasured=sum(q["contacts"] is None for q in cases))
                if visibility:
                    from .model_arc_view import counts
                    sweep["rotation"]["camera"] = counts(cases)
                    if sweep_views:
                        sweep["rotation"]["around"] = dict(radius_m=1.,yaw_step_deg=15,
                            pitch_deg=[-30,-15,0,15,30],order=["yaw","pitch"])
        if len(frames)!=end-first+1:
            raise ValueError("カットのコマ範囲が一致しません")
        row["new_intervals"] = intervals([v["frame"] for v in frames if v["new"]])
        row["peak_frame"] = (max(frames,key=lambda v:(v["new"],v["new_length_mm"]))["frame"]
                             if row["new_intervals"] else None)
    return dict(fps=plan.fps,first=first,last=end,results=reports,
                new_pairs_found=any(r["new_intervals"] for r in reports),
                skin_fit=plan.report.get("skin_fit",{}))


def command(args):
    from . import cli,stage
    folder,cfg = cli.load(args.project)
    cli.person(cfg)
    movie = cfg.get("movie")
    if not movie or not movie.get("shots"):
        raise ValueError("crossings には movie.shots が必要です")
    if args.guard_motion and args.repair_mm is None:
        raise ValueError("--guard-motion は --repair-mm と一緒に指定してください")
    if args.per_shot and not args.guard_motion:
        raise ValueError("--per-shot は --guard-motion と一緒に指定してください")
    if args.rest_mm is not None and (args.repair_mm is None or not np.isfinite(args.rest_mm) or args.rest_mm<=0):
        raise ValueError("--rest-mm は --repair-mm と一緒に正の有限値を指定してください")
    if args.repair_mm is not None and (len(args.pair)!=1 or args.first!=0 or
        not np.isfinite(args.repair_mm) or args.repair_mm<=0 or args.pair[0][0]==args.pair[0][1]):
        raise ValueError("補正案は異なる2部品の1組、全コマ、正の移動上限（mm）が必要です")
    edge = getattr(args,"shared_edge",None)
    camera = getattr(args,"camera_score",False)
    preserve = getattr(args,"preserve_folds",False)
    if preserve and not camera:
        raise ValueError("--preserve-folds は --camera-score と一緒に指定してください")
    if camera and (edge or args.visible_mm is None):
        raise ValueError("--camera-score は --visible-mm と一緒に、--shared-edge を外して指定してください")
    if edge and args.visible_mm is None:
        raise ValueError("--shared-edge は --visible-mm と一緒に指定してください")
    region = getattr(args,"region_mm",None)
    multi = getattr(args,"folds",False)
    partial = getattr(args,"partial_region",False)
    if partial and not multi:
        raise ValueError("--partial-region は --folds と一緒に指定してください")
    seed,direction,pins = (getattr(args,k,None) for k in ("seed","direction","pin"))
    if region is not None:
        if (not np.isfinite(region) or region<=0 or seed is None or (direction is not None)==multi
            or args.repair_mm is not None or args.visible_mm is not None or args.first!=0
            or args.last is not None or len(args.pair)!=1 or args.pair[0][0]==args.pair[0][1]):
            raise ValueError("--region-mm は正の上限、--seed、--direction または --folds、異なる2部品1組、全コマで指定してください")
        args.rest = args.visibility = True
    elif seed is not None or direction is not None or pins or multi:
        raise ValueError("--seed、--direction、--folds、--pin は --region-mm と一緒に指定してください")
    st = stage.Stage(cfg,folder,plan_only=True,detail="元")
    if args.visible_mm is not None:
        if (not np.isfinite(args.visible_mm) or args.visible_mm<=0 or args.repair_mm is not None
                or args.first!=0 or args.last is not None or len(args.pair)!=1 or args.pair[0][0]==args.pair[0][1]):
            raise ValueError("--visible-mm は正の上限、異なる2部品1組、全コマで単独指定してください")
        args.visibility = args.rest = True
    plan = st.plan(movie["shots"],movie["fps"],movie["size"])
    result = scan(st,plan,args.pair,args.first,args.last,args.limit,args.visibility,args.rest or args.rest_mm is not None,
                  sweep_mm=getattr(args,"sweep_mm",None),sweep_pairs=getattr(args,"sweep_pairs",False),
                  sweep_depth=getattr(args,"sweep_depth",1),sweep_rotation=getattr(args,"sweep_rotation",False),
                  precision_check=getattr(args,"precision_check",False),sweep_views=getattr(args,"sweep_views",False),
                  sweep_events=getattr(args,"sweep_events",False),sweep_curve=getattr(args,"sweep_curve",None),
                  curve_detail=getattr(args,"curve_detail",0))
    if region is not None:
        from . import cloth_region
        result["region_repair"] = cloth_region.suggest(st,plan,args.pair[0],result["results"][0],
                                                       region,seed,direction,pins or [],multi=multi,partial=partial)
    if args.visible_mm is not None:
        params = (st,plan,args.pair[0],result["results"][0],args.visible_mm)
        if camera:
            from . import cloth_camera
            result["visible_repair"] = cloth_camera.suggest(*params,preserve=preserve)
        elif edge:
            from . import cloth_edge
            result["visible_repair"] = cloth_edge.suggest(*params,edge)
        else:
            from . import cloth_patch
            result["visible_repair"] = cloth_patch.suggest(*params)
    if args.repair_mm is not None:
        if result["last"]!=plan.F-1:
            raise ValueError("補正案は1組を全コマで調べてください")
        from .cloth_repair import suggest
        guard = None
        if args.guard_motion:
            extra = cli.load(args.guard_motion)[1].get("movie")
            if not extra or not extra.get("shots"):
                raise ValueError("追加の検査に使う作品に movie.shots が必要です")
            guard = st.plan(extra["shots"],extra["fps"],extra["size"])
        result["repair"] = suggest(st,plan,args.pair[0],args.repair_mm,guard=guard,per_shot=args.per_shot,
                                   rest_mm=args.rest_mm)
    if "shot_repair" in plan.report:
        result["shot_repair"] = plan.report["shot_repair"]
    return result


def register(add):
    cmd = add("crossings",command,"変形後の面の交差と、休止時から増えた組を全コマで調べる")
    cmd.add_argument("--pair",nargs=2,action="append",required=True,metavar=("A","B"))
    cmd.add_argument("--precision-check",action="store_true",help="同じ入力で骨の合成と頂点変換を倍精度にし、交差が変わるコマと面番号を併記")
    cmd.add_argument("--repair-mm",type=float,help="2番目の部品の移動上限（mm）。補正案を返し、作品には書き込まない")
    cmd.add_argument("--per-shot",action="store_true",help="全動作で共有できない補正をカット単位で再検査する")
    cmd.add_argument("--rest",action="store_true",help="休止時の交差の面番号・連続区間も記録する")
    cmd.add_argument("--visible-mm",type=float,help="休止時から交差し映像中に見える組を優先。2番目の部品への追加移動上限（mm）")
    cmd.add_argument("--camera-score",action="store_true",help="--visible-mm の候補を本番カメラの露出と交線長で選び、新たな露出を除く")
    cmd.add_argument("--preserve-folds",action="store_true",help="--camera-score で複数点を同時に動かし投影面積を50%%以上残す")
    cmd.add_argument("--shared-edge",nargs=2,metavar=("始点ID","終点ID"),help="--visible-mm の2番目の部品で共有辺を固定し、両側の自由端を調べる")
    cmd.add_argument("--region-mm",type=float,help="交差領域の一括分離。2番目の部品の移動上限（mm）")
    cmd.add_argument("--seed",nargs=2,type=int,metavar=("面A","面B"),help="休止時の交差領域を指定する面の組")
    cmd.add_argument("--direction",nargs=3,type=float,metavar=("X","Y","Z"),help="休止時の分離方向（骨格座標）")
    cmd.add_argument("--folds",action="store_true",help="--region-mm の各組で分離軸を更新し、共有点を3次元で同時に解く")
    cmd.add_argument("--partial-region",action="store_true",help="--folds で全組を解消できない場合に部分案も探す")
    cmd.add_argument("--pin",action="append",help="2番目の部品で固定する頂点ID。複数指定可")
    cmd.add_argument("--sweep-mm",type=float,help="補正前の異なる2部品をカット内で線形補間して連続検査（間隔mm）")
    cmd.add_argument("--sweep-events",action="store_true",help="既存交差を含む2部品の全表示面から線形補間中の再交差と一時的な交差を探す")
    cmd.add_argument("--sweep-curve",type=int,help="両端の姿勢を固定して骨の回転を全表示面で検査し、接触候補を1〜8段二分する")
    cmd.add_argument("--curve-detail",type=int,choices=range(1,7),default=0,help="曲線候補をさらに1〜6段分割し、複数接触と同一平面内の直線運動を調べる")
    cmd.add_argument("--sweep-pairs",action="store_true",help="両端で交差済みの面の組だけを除いた連続検査を併記")
    cmd.add_argument("--sweep-depth",type=int,default=1,help="面の組ごとの未確定区間だけを二分する段数（1〜8）")
    cmd.add_argument("--sweep-rotation",action="store_true",help="候補辺を親に対する骨の回転で再検査（--sweep-pairs と --sweep-depth 2〜8）")
    cmd.add_argument("--sweep-views",action="store_true",help="--sweep-rotation の接触点を本番カメラと半径1 mの120方向から検査")
    cmd.add_argument("--rest-mm",type=float,help="休止時の4組以下のまとまりも補正する場合の移動上限（mm）")
    cmd.add_argument("--guard-motion",help="指定作品の映像指示も現在の人物で解き、交差が増える補正案を除く")
    cmd.add_argument("--first",type=int,default=0)
    cmd.add_argument("--last",type=int)
    cmd.add_argument("--visibility",action="store_true",help="本番カメラからの露出。--rest 併用で面番号、--sweep-rotation 併用で接触時の遮蔽も記録")
    cmd.add_argument("--limit",type=int,default=3,help="各コマで記載する追加交線の例数")
