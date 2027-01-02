"""既存のStageに必要なカットだけ局所物理を加える。骨の重み、元の表情、原本は変更しない。"""
from contextlib import contextmanager
from copy import copy
import numpy as np

from ..core.coords import rot_skel_to_world, skel_to_world, mm_to_m, m_to_mm
from ..core.geom import weld
from ..film.output_match import Frames
from ..motion_studio.muscle_shape import _array
from . import deform, motion_poses
from .contact import Contact, Volume, clip, number
from .press import prepare
from .hands import Hands
from .follow import edges, field, stretch, worn


def fit(stage, options):
    """胴の水平断面から中心・広がりを求める。基準位置は各素体の付け根。"""
    base, rig, scale = stage.base, stage.rig, stage.scale
    from ..move.shape import filled
    v = skel_to_world(filled(base.face)[0], scale)      # 面を減らした人物は、減らす前の点から測る。残った点だけだと中心と広がりがずれる
    height = base.height*scale
    regions = []
    for key, opt in options.items():
        if opt is False:
            continue
        if not isinstance(opt, dict):
            raise ValueError(f"{key} は設定辞書またはfalseです")
        if key in ("upper_arm","thigh"):
            if opt.keys()-{"gain","damping","inertia","max_mm","hz"}:
                raise ValueError(f"{key} の設定項目が不正です")
            arm = key=="upper_arm"
            for side in ("L","R"):
                joint = ("UpperArm." if arm else "UpperLeg.")+side
                end = ("Forearm." if arm else "LowerLeg.")+side
                if joint not in rig.i or end not in rig.i:
                    raise ValueError(f"必要な骨がありません {joint}, {end}")
                axis = skel_to_world(rig.H[rig.i[end]]-rig.H[rig.i[joint]],scale)
                radius = height*(.037 if arm else .066)
                radii = np.maximum(np.abs(axis)*.45,radius)
                r = dict(preset="skin",hz=6 if arm else 5,damping=.64,gain=.55)
                r.update(opt)
                regions.append(dict(r,joint=joint,center=(axis*.48).tolist(),radii=radii.tolist()))
            continue
        if key == "chest":
            bone, z, side, direction = "UpperChest", -.016, .44, -1
            preset = dict(preset="soft", hz=4.6, damping=.5, gain=.6)
        elif key == "seat":
            bone, z, side, direction = "Pelvis", -.033, .48, 1
            preset = dict(preset="seat", hz=4.5, damping=.62, gain=.5)
        elif key == "waist":
            bone, z, side, direction = "Chest", -.03, 0., -1
            preset = dict(preset="skin", gain=1.)
        else:
            raise ValueError(f"未対応の部位 {key}")
        if bone not in rig.i:
            raise ValueError(f"自動調整には骨 {bone} が必要です")
        anchor = skel_to_world(rig.H[rig.i[bone]], scale)
        p = v-anchor
        band = p[(np.abs(p[:,2]-z*height)<height*.018) & (np.abs(p[:,0])<height*.11)]
        if len(band)<8:
            raise ValueError(f"{key} の断面を測定できません")
        width = np.percentile(abs(band[:,0]), 96)
        edge = np.percentile(direction*band[:,1], 94)
        if width < .01 or edge < .01:
            raise ValueError(f"{key} の幅または厚みが不足しています")
        radii = [width*(.7 if side else 1.06), edge*.94, height*(.069 if side else .06)]
        if opt.keys()-{"gain","damping","inertia","max_mm","hz","chest"} or ("chest" in opt and key!="chest"):
            raise ValueError(f"{key} の設定項目が不正です")
        for sign in ([1,-1] if side else [1]):
            r = dict(preset, **opt)
            if "chest" in r:
                if not isinstance(r["chest"],dict):
                    raise ValueError("chestのNatuPy設定が不正です")
                r["chest"] = dict(r["chest"], side="L" if sign>0 else "R")
            r.update(joint=bone, center=[sign*side*width, direction*edge*.83, z*height], radii=radii)
            regions.append(r)
    return regions


def skin_faces(stage):
    """着衣で消した面を接触用にだけ戻す。元の頂点数と、残る全面の番号・向き・順序を照合。"""
    base = stage.base
    if getattr(base,"bare",None) is not None:
        return base.bare[0]
    # 作品の追加衣装で edit.drop が働くと、bare を持たず頂点だけ残ることがある。
    from ..core.base import ROOT
    skin = base.face
    if len(np.unique(skin.T))==len(skin.V):
        return skin.T
    name = stage.spec["character"]["base"]
    path = ROOT/"assets"/"base"/name/"base.npz"
    parts = getattr(base,"info",{}).get("parts",[])
    index = next((i for i,p in enumerate(parts) if p["name"]==skin.name),None)
    if index is None or not path.is_file():
        return skin.T
    with np.load(path,allow_pickle=False) as data:
        if data[f"{index}_V"].shape!=skin.V.shape:
            return skin.T
        full = data[f"{index}_T"]
    if len(full)<=len(skin.T):
        return skin.T
    # 部分列の検査。違う網目や並べ替えた面には元の番号を適用しない。
    it = iter(map(tuple,full))
    return full if all(tuple(row) in it for row in skin.T) else skin.T


class Mesh:
    """位置の同じUV分割をまとめる。表示用の各点への戻しはそれぞれの骨で行う。"""
    def __init__(self, surface, scale, triangles=None):
        self.s = surface
        p = surface.part
        if surface.weights is None:
            raise ValueError(f"{p.name} に骨の重みがありません")
        _, self.index, self.groups = np.unique(weld(p.V), return_index=True, return_inverse=True)
        self.rest = skel_to_world(p.V[self.index], scale)
        self.faces = self.groups[p.T if triangles is None else triangles]
        self.name = p.name

    def points(self, pose):
        return self.s.vertices(*pose)[self.index].astype(float)

    def key(self, pose, delta):
        ids = np.flatnonzero(np.linalg.norm(delta,axis=1)[self.groups] > 1e-9)
        if not len(ids):
            return ids, np.empty((0,3),np.float32)
        mats = (self.s.weights[ids] @ pose[0].reshape(-1,12)).reshape(-1,3,4)[:,:,:3]
        if self.s.unbound[ids].any() or (np.abs(np.linalg.det(mats))<1e-7).any():
            raise ValueError(f"{self.name} に逆変換できない点があります")
        local = np.linalg.solve(mats, delta[self.groups[ids],:,None])[...,0]
        return ids, local.astype(np.float32)


class Follow:
    """服が、下の肌の揺れになめらかについて行く。食い込みを押し戻す contact とは別の指定。"""
    def __init__(self, skin, clothing):
        self.parts = [(q,field(skin.rest,q.rest),edges(q.faces)) for q in clothing]
        self.stretch = {q.name:1. for q in clothing}

    def apply(self, pose, delta, changes):
        for q,weight,pairs in self.parts:
            move = weight@delta
            changes[q.name] = q.key(pose,move)
            self.stretch[q.name] = max(self.stretch[q.name],stretch(q.rest,pairs,move))


def _mobility(x, poses, regions, presses, hands):
    parts = {f"press.{i}":p.patch.mobility for i,p in enumerate(presses)}
    if hands:
        parts.update(hands.masks)
    for r in regions:
        m = poses[0][r["joint"]]
        local = ((x-m[:3,3]) @ m[:3,:3] - r["center"])/r["radii"]
        t = np.clip((1-np.linalg.norm(local,axis=1))/.4, 0, 1)
        joint = r["joint"]
        parts[joint] = np.maximum(parts.get(joint,0.), t*t*(3-2*t))
    weights = np.array(list(parts.values()))
    mobility = weights.max(axis=0)
    weights = weights[:,mobility>0]
    return mobility, weights/weights.sum(axis=0), list(parts)


def _real_time(plan, start, length):
    """スローや停止のあるカットの、コマごとの動きの時刻（秒）。等速なら None"""
    clock = getattr(plan,"motion_clock",None)
    if clock is None:
        return None
    x = np.asarray(clock,float)[start:start+length]
    if np.abs(x-x[0]-np.arange(length)).max()<1e-6 or (np.diff(x)<0).any() or x[-1]-x[0]<3:
        return None
    return (x-x[0])/plan.fps


def _slowed(frames, start, at, skin, active, regions, cap, rate=60):
    """スローのカットの揺れ。映像の時間でなく、動きの実時間で解いてから、映像のコマへ写す。
    映像の時間で解くと、遅い動きには体がほとんど遅れないので、スローの間だけ揺れが消える。→ (コマごとの変位, 記録)"""
    stage, plan = frames.stage, frames.plan
    n = int(np.ceil(at[-1]*rate))+1
    real = np.arange(n)/rate
    step = np.arange(len(at))+start
    keep = np.r_[True,np.diff(at)>1e-9]                         # 停止している間は、動きの時刻が進まない
    f = np.minimum(np.interp(real,at[keep],step[keep]),start+len(at)-1)
    source, poses = np.empty((n,len(active),3)), []
    joints = {r["joint"] for r in regions}
    for k,x in enumerate(f):
        source[k] = skin.points(frames.pose(x if x!=int(x) else int(x)))[active]
        q,i = (plan,int(x)) if x==int(x) else (frames.middle(x),0)
        row = {}
        for joint in joints:
            j = stage.rig.i[joint]
            m = np.eye(4)
            m[:3,:3] = rot_skel_to_world(q.D[j,i:i+1])[0]
            m[:3,3] = skel_to_world(q.P[j,i:i+1],stage.scale)[0]+q.root[i][:3,3]
            row[joint] = m
        poses.append(row)
    moved, info = deform(source,poses,regions,fps=rate,max_mm=m_to_mm(cap))
    moved -= source
    k = np.clip(at*rate,0,n-1)
    a = np.minimum(k.astype(int),n-2)
    u = (k-a)[:,None,None]
    return moved[a]*(1-u)+moved[a+1]*u, dict(info,slow=dict(frames=len(at),solved=n,rate=rate))


def _cut(frames, start, length, skin, clothing, regions, config, cap, presses, carry=None, *, held=False):
    stage, plan = frames.stage, frames.plan
    motion = copy(plan)
    motion.cuts = [(start,start+length)]
    poses = motion_poses(motion,stage.rig,{r["joint"] for r in regions},scale=stage.scale)
    for i,row in enumerate(poses):
        for mat in row.values():
            mat[:3,3] += plan.root[start+i,:3,3]
    frames_data = [frames.pose(i) for i in range(start, start+length)]
    x0 = skin.points(frames_data[0])
    hands = None
    if config.get("hands",False) is not False:
        hands = Hands(stage,skin,config["hands"],plan.fps)
    mobility, weights, joints = _mobility(x0, poses, regions, presses,hands)
    active = np.flatnonzero(mobility>0)
    faces = skin.faces[(mobility[skin.faces]>0).any(axis=1)]
    if not len(faces):
        raise ValueError("指定した部位に肌の三角形がありません")
    # 大きな素体でも全身の頂点列を保持しない。
    info = {"regions":[]}
    if regions:
        slow = _real_time(plan,start,length)
        if slow is None:
            source = np.array([skin.points(p)[active] for p in frames_data])
            moved, info = deform(source, poses, regions, fps=plan.fps, max_mm=m_to_mm(cap))
            moved = moved-source
        else:
            moved, info = _slowed(frames,start,slow,skin,active,regions,cap)
        if any("hold" in r for r in regions):
            from .support import unflip
            order = np.full(len(x0),-1)
            order[active] = np.arange(len(active))
            near = order[faces]
            unflip(moved, x0[active], near[(near>=0).all(axis=1)])
    contact = None
    if clothing:
        rest = np.concatenate([q.rest for q in clothing])
        borders = np.cumsum([len(q.rest) for q in clothing])[:-1]
        cloth_faces = np.concatenate([q.faces+offset for q,offset in zip(clothing,[0,*borders])])
        contact = Contact(skin.rest, skin.faces, rest, mobility, config["contact"],cloth_faces)
    records, keys = [], []
    for i,pose in enumerate(frames_data):
        x = x0 if i==0 else skin.points(pose)
        auto,events = hands.step(x) if hands else (None,[])
        if hands and not (regions or presses or contact or auto.any()):
            keys.append({skin.name:((),None)})
            records.append(dict(frame=start+i,hits=[],peak_mm=0.,hand_mm=0.,reversed=0,
                                before_ml=0.,after_ml=0.,region_error_ml=0.))
            continue
        delta = np.zeros_like(x)
        if regions:
            delta[active] = moved[i]
        pressure = None
        if presses:
            pressure = np.zeros_like(delta)
            normals = [p.patch.apply(x,pressure,p.depth if held else p.depth_at((start+i)/plan.fps))
                       for p in presses]
            delta = clip(delta+pressure,cap)
        if hands:
            pressure = auto if pressure is None else pressure+auto
            delta = clip(delta+auto,cap)
        # 押し込み単独では動いた点に隣接する面だけが体積・反転に寄与する。
        # 衣装と体積保持ではこの後も移動範囲が広がるため全候補を残す。
        fixed = contact is None and not config.get("volume",False)
        measured = faces
        if fixed and hands:
            measured = faces[np.any(np.any(delta!=0,axis=1)[faces],axis=1)]
        raw = Volume(x, measured, mobility, weights)
        if not fixed:
            before = raw.measure(delta)[0]
        volume = raw if config.get("volume",False) else None
        if volume:
            for _ in range(5):
                volume.project(delta)
                delta = clip(delta, cap)
        sample, changes = {}, {}
        if contact:
            y = np.concatenate([q.points(pose) for q in clothing])
            dy, sample = contact.solve(x,y,delta,volume,cap,pressure)
            sample["cloth_reversed"] = 0
            for q,d,base in zip(clothing,np.split(dy,borders),np.split(y,borders)):
                t = q.faces[(d[q.faces]!=0).any(axis=(1,2))]
                a,b,c = base[t].transpose(1,0,2)
                u,v,w = (base+d)[t].transpose(1,0,2)
                sample["cloth_reversed"] += int((np.sum(np.cross(b-a,c-a)*np.cross(v-u,w-u),axis=1)<0).sum())
                changes[q.name] = q.key(pose,d)
        if presses:
            for j,(p,n) in enumerate(zip(presses,normals)):
                sample[f"press_{j}_mm"] = float(m_to_mm(-delta[p.patch.center]@n))
        if hands:
            sample.update(hits=events,hand_mm=float(m_to_mm(np.linalg.norm(auto,axis=1).max())))
            for event in events:
                ids = event["vertices"]
                event["moved_mm"] = float(m_to_mm(np.linalg.norm(delta[ids],axis=1).max()))
        changes[skin.name] = skin.key(pose,delta)
        if carry:
            carry.apply(pose,delta,changes)
        after, normals, _ = raw.measure(delta)
        if fixed:
            before = after
        sample.update(frame=start+i, before_ml=float(before.sum()*1e6), after_ml=float(after.sum()*1e6),
                      region_error_ml=float(np.max(abs(after))*1e6),
                      peak_mm=m_to_mm(np.linalg.norm(delta,axis=1).max()),
                      reversed=int(((raw.start*normals).sum(axis=1)<0).sum()))
        records.append(sample)
        if (presses or hands) and sample["reversed"]:
            raise ValueError(f"{start+i}コマ目に肌の反転があります。深さを下げるか押す半径を広げてください")
        keys.append(changes)
    if held:
        return keys, sample, delta
    timing = dict(detect_s=hands.detect_s,response_s=hands.response_s) if hands else {}
    return keys, dict(start=start, frames=length, active=len(active), faces=len(faces),**timing,
                      pairs=len(contact.ids) if contact else 0, regions=info["regions"],
                      volume_joints=joints, samples=records)


def _inputs(stage, plan, triangles, specs, names, follow, regions):
    base = stage.base
    fs = Frames(stage,plan)
    surfaces = {q.part.name:q for q in fs.person}
    skin = Mesh(surfaces[base.face.name],stage.scale,triangles)
    presses = prepare(stage,skin,specs)
    if any(n not in surfaces or n == skin.name for n in names):
        raise ValueError(f"衣装の部品名を確認してください {names}")
    if follow and not names:
        if not regions:
            raise ValueError("服の追従には揺れの部位が必要です。押し込みだけのときは clothing を指定してください")
        near = np.zeros(len(skin.rest))
        for r in regions:
            c = skel_to_world(stage.rig.H[stage.rig.i[r["joint"]]],stage.scale)+np.asarray(r["center"],float)
            near = np.maximum(near,1-np.linalg.norm((skin.rest-c)/np.asarray(r["radii"],float),axis=1))
        names = worn(surfaces,skin,near,stage.scale,Mesh)
        if not names:
            raise ValueError("揺れる肌の近くに服がありません。follow を外してください")
    clothing = [Mesh(surfaces[n],stage.scale) for n in names]
    carry = Follow(skin,clothing) if follow else None
    return fs, skin, presses, names, clothing, carry


def solve(stage, plan, config, *, film=False):
    if config is None or config is False:
        return [], dict(enabled=False)
    if not isinstance(config,dict) or config.keys()-{
            "enabled","fit","regions","clothing","contact","follow","volume","max_mm","presses","hands","support"}:
        raise ValueError("軟体設定の項目が不正です")
    for k in ("enabled","volume","follow"):
        if k in config and type(config[k]) is not bool:
            raise ValueError(f"{k} は真偽値です")
    if not config.get("enabled", False):
        return [], dict(enabled=False)
    if not stage.base or not isinstance(config.get("fit",{}), dict) or not isinstance(config.get("regions",[]),list):
        raise ValueError("人物、fit辞書、regions配列を確認してください")
    regions = fit(stage,config.get("fit",{})) + config.get("regions",[])
    held = None
    if config.get("support"):
        from .support import measure
        regions, held = measure(stage,regions,config["support"])
    specs = config.get("presses",[])
    if not isinstance(specs,list):
        raise ValueError("presses は配列です")
    use_hands = config.get("hands",False) is not False
    if not regions and not specs and not use_hands:
        return [], dict(enabled=False)
    if any(not isinstance(r,dict) or not {"joint","center","radii"}<=r.keys() or
           not isinstance(r["joint"],str) or "plane" in r for r in regions):
        raise ValueError("人物用領域はjoint, center, radiiが必須です。平面は単体の変形コマンドで指定します")
    for r in regions:
        _array(r["center"], "center", (3,))
        if (_array(r["radii"], "radii", (3,))<=0).any():
            raise ValueError("半径は正の値です")
    limit = mm_to_m(number(config,"max_mm",8,.01,100))
    names = config.get("clothing", [])
    if not isinstance(names,list) or any(not isinstance(n,str) for n in names) or len(set(names))!=len(names):
        raise ValueError("clothingには衣装部品名の配列を指定してください")
    follow = config.get("follow",False)
    if follow and config.get("contact",False) is not False:
        raise ValueError("服の追従（follow）と食い込みの押し戻し（contact）は、どちらか一方を指定してください")
    if follow:
        pass          # 省くと、揺れる肌の近くの服を自動で選ぶ。
    elif config.get("contact",False) is False:
        names = []
    elif not names:
        raise ValueError("接触を使う場合は対象衣装を指定してください")
    base = stage.base
    bare = getattr(base,"bare",None)
    triangles = skin_faces(stage) if specs or use_hands else (bare[0] if bare is not None else None)
    from ..film.camera import shot_frames
    from . import film_bake
    store = film_bake.prepare(stage,plan,config,regions,triangles,names) if film else None
    fs = None
    used, press_info = names, []
    samples, data, stretch = [], [], {}
    for index,(start,count) in enumerate(shot_frames(plan.shots,plan.fps)):
        key = store.key(index,start,count) if store else None
        result = store.load(key,start,count) if key else None
        if result is None:
            # 全カットを読み込めるときは、人物の面の展開と肌→服の対応付けも省く。
            if fs is None:
                fs, skin, presses, names, clothing, carry = _inputs(
                    stage,plan,triangles,specs,names,follow,regions)
                press_info = [p.info for p in presses]
            if carry:
                carry.stretch = dict.fromkeys(names,1.)
            keys, report = _cut(fs,start,count,skin,[] if carry else clothing,regions,config,limit,presses,carry)
            cut_stretch = carry.stretch if carry else {}
            if key:
                film_bake.save(key,keys,report,names,press_info,cut_stretch)
            used = names
        else:
            keys, report, used, press_info, cut_stretch = result
        for name,ratio in cut_stretch.items():
            stretch[name] = max(stretch.get(name,1.),ratio)
        data.extend(keys)
        samples.append(report)
    extra = dict(cloth_stretch=stretch) if follow else {}
    if held:
        extra["support"] = held
    return data, dict(enabled=True, volume=config.get("volume",False), clothing=used, **extra,
                      settings=regions, presses=press_info, cuts=samples)


@contextmanager
def mounted(stage, plan, config=None, *, film=False):
    """計算した変位は試写の期間だけ登録する。途中で例外が起きても次の描画へ残さない。"""
    data, report = solve(stage,plan,config,film=film)
    with install(stage,plan,data) as preview:
        yield preview, report


@contextmanager
def install(stage,plan,data):
    """動画と静止姿勢の押し試しで同じ変形の登録・復元を行う。"""
    if not data:
        yield plan
        return
    preview = copy(plan)
    preview.w = dict(plan.w)
    restore = {}
    try:
        for name in data[0]:
            part = stage.base.parts[name]
            restore[name] = part.keys
            part.keys = dict(part.keys)
            if stage.R is not None and name in stage.R.mesh:
                stage.R._mesh_cache[name].pop("shape",None)
        for i, changes in enumerate(data):
            if not any(len(ids) for ids,_ in changes.values()):
                continue
            key = f"SB01.{i}"
            if key in preview.w or any(key in p.keys for p in stage.base.parts.values()):
                raise ValueError(f"変形名が重複しています {key}")
            curve = np.zeros(plan.F)
            curve[i] = 1.
            preview.w[key] = curve
            for name, (ids,values) in changes.items():
                if len(ids):
                    part = stage.base.parts[name]
                    delta = np.zeros_like(part.V,dtype=np.float32)
                    delta[ids] = values
                    part.keys[key] = delta
        yield preview
    finally:
        for name, old in restore.items():
            p = stage.base.parts[name]
            if stage.R is not None and name in stage.R.mesh:
                stage.R.apply_shapes([p], {})
                stage.R._mesh_cache[name].pop("shape",None)
            p.keys = old
