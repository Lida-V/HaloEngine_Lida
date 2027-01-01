# Copyright (c) 2026 Lida
"""MP01・02。最終姿勢をカット内で比較し、孤立した手首の回転だけを別案にする。"""
from copy import copy
from collections import deque
import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial.transform import Rotation, Slerp

from .. import film
from ..core.coords import mm_to_m, m_to_mm
from ..pick import _skin_part_vertices

# 制作時の要確認候補。生理的な限界ではない。
ANGLE = 40.
RETURN = 20.
OFFSET = mm_to_m(40.)
MIN_EDGE = mm_to_m(2.)
MIN_AREA2 = mm_to_m(1.) ** 2 * 2


def norm2(x):
    return np.einsum("...i,...i->...", x, x)


def spikes(a, b, c):
    """往復する大きな変位。前後を結ぶ線の中点との差をmで返す。"""
    d = norm2(b - (a + c) * .5)
    return np.where((d > OFFSET**2) & (norm2(c - a) < d), np.sqrt(d), 0.)


def angle(a, b):
    return np.degrees(np.arccos(np.clip((np.einsum("...ij,...ij->...", a, b) - 1) / 2, -1., 1.)))


def local(rig, d):
    p = np.asarray(rig.p)
    out = d.copy()
    child = p >= 0
    out[child] = d[p[child]].swapaxes(-1, -2) @ d[child]
    return out


def bones(rig, D, P, start, scale):
    """親の回転を打ち消してから相対角を比較。世界の付け根位置も別に測る。"""
    if not (np.isfinite(D).all() and np.isfinite(P).all()):
        raise ValueError("骨の回転または位置が有限値ではありません")
    bad = np.argwhere((np.abs(D.swapaxes(-1,-2) @ D - np.eye(3)).max(axis=(-1,-2)) > 1e-4)
                      | (np.linalg.det(D) < .9999))
    for i, f in bad:
        yield dict(kind="invalid_rotation", bone=rig.names[i], frame=start+int(f))
    if len(bad) or D.shape[1] < 3:
        return
    q = local(rig, D)
    step = angle(q[:, :-1], q[:, 1:])
    near = angle(q[:, :-2], q[:, 2:])
    low = np.minimum(step[:, :-1], step[:, 1:])
    for i, f in np.argwhere((low >= ANGLE) & (near <= RETURN)):
        yield dict(kind="rotation", bone=rig.names[i], frame=start+int(f)+1,
                   degrees=round(float(low[i,f]), 3), span_deg=round(float(near[i,f]), 3))
    x = P * scale
    err = spikes(x[:, :-2], x[:, 1:-1], x[:, 2:])
    for i, f in np.argwhere(err):
        yield dict(kind="position", bone=rig.names[i], frame=start+int(f)+1,
                   mm=round(m_to_mm(err[i,f]), 3))


class Surface:
    """一度だけ描画と同じ4本の重みを選び、行列を疎行列で頂点ごとに合成する。"""
    def __init__(self, part, rig, scale):
        self.part = part
        visible = np.array([m.visible for m in part.mats], bool)[part.mat]
        self.faces = np.flatnonzero(visible)
        self.tri = np.asarray(part.T[self.faces], np.int32)
        self.used = np.unique(self.tri)
        self.weights = self.four = None
        if part.W:
            identity = np.broadcast_to(np.eye(4)[:3], (len(rig.names),3,4))
            _, _, w, j = _skin_part_vertices(part, part.V, rig.i, identity)
            if w is not None:
                total = w.sum(1, keepdims=True)
                self.unbound = total[:,0] < .001
                data = (w / np.where(total > 0, total, 1)).astype(np.float32)
                self.four = np.array(data, order="C"), np.array(j, np.int32, order="C")      # 下の疎行列の整理は、渡した配列を書き換えるので写しを持つ
                self.weights = csr_matrix((data.ravel(), j.ravel(), np.arange(0, data.size+1, 4)),
                                          shape=(len(w),len(rig.names)))
                self.weights.eliminate_zeros()
        area, length = self.dimensions(part.V * scale)
        self.area = np.where(area >= MIN_AREA2, area, np.nan)
        self.length = np.where(length >= MIN_EDGE, length, np.nan)

    def vertices(self, M, weights):
        from . import audit_fast
        got = audit_fast.vertices(self, M, weights)
        return got if got is not None else self.vertices_numpy(M, weights)

    def vertices_numpy(self, M, weights):
        p = self.part
        v = np.array(p.V, dtype=np.float32, copy=True)
        for key, value in weights.items():
            if key in p.keys and abs(value) > 1e-4:
                v += p.keys[key] * value
        if self.weights is not None:
            t = (self.weights @ M.reshape(len(M),12)).reshape(-1,3,4)
            x = np.einsum("nij,nj->ni", t[:,:,:3], v) + t[:,:,3]
            x[self.unbound] = v[self.unbound]
            v = x
        if not np.isfinite(v).all():
            raise ValueError(f"{p.name} の変形後の頂点に有限でない値があります")
        return v

    def dimensions(self, v):
        i,j,k = self.tri.T
        a = v[j]-v[i]
        b = v[k]-v[i]
        return np.sqrt(norm2(np.cross(a,b))), np.sqrt(np.stack([norm2(a),norm2(b),norm2(b-a)], 1))

    def measure(self, v):
        area, length = self.dimensions(v)
        return (v, np.nan_to_num(area / self.area, nan=1.),
                np.nan_to_num(length / self.length, nan=1.).max(axis=1))

    def bad(self, v):
        """つぶれた面と伸びた面の数"""
        from . import audit_fast
        n = audit_fast.count(self, v)
        if n is None:
            _, a, s = self.measure(v)
            n = int((a < .1).sum()+(s > 2.5).sum())
        return n

    def events(self, h, f):
        # 最悪の元面番号と該当数を部品ごとに保持する。静的な極値と一瞬の変化を区別。
        v, a, s = h[-1]
        for kind, values, mask, worst in (("collapse", a, a < .1, np.argmin),
                                            ("stretch", s, s > 2.5, np.argmax)):
            if mask.any():
                i = worst(values)
                yield dict(kind=kind, frame=f, part=self.part.name, face=int(self.faces[i]),
                           count=int(mask.sum()), ratio=round(float(values[i]), 5))
        if len(h) == 3:
            d = spikes(*(x[0] for x in h))
            mask = d[self.used] > 0
            if mask.any():
                i = self.used[np.argmax(d[self.used])]
                yield dict(kind="vertex", frame=f-1, part=self.part.name, vertex=int(i),
                           count=int(mask.sum()), mm=round(m_to_mm(d[i]), 3))


def scan(stage, plan, surfaces):
    """全コマの、骨と面の候補。C++ の高速版があれば使う（halo/move/audit_fast.py）。無ければ同じ計算を NumPy で行う"""
    # AP08の歩行は同一原点での局所再検査と同じ演算順で、丸めも含めて比較する。
    if getattr(stage, "numpy_surface_audit", False):
        return scan_numpy(stage, plan, surfaces)
    from . import audit_fast
    got = audit_fast.scan(stage, plan, surfaces)
    return got if got is not None else scan_numpy(stage, plan, surfaces)


def scan_numpy(stage, plan, surfaces):
    rig = stage.rig
    driven = {k: np.broadcast_to(np.ravel(a), (plan.F,)) for k,a in stage.base.drive(plan.D).items()}
    events = []
    cuts = film.shot_frames(plan.shots, plan.fps)
    for shot, (start,n) in zip(plan.shots, cuts):
        frames = slice(start,start+n)
        events.extend(bones(rig, plan.D[:,frames], plan.P[:,frames], start, stage.scale))
        history = [deque(maxlen=3) for _ in surfaces]
        for f in range(start,start+n):
            M,w = frame_data(stage,plan,shot,f,driven)
            for surf, h in zip(surfaces, history):
                h.append(surf.measure(surf.vertices(M,w)))
                events.extend(surf.events(h,f))
    return sorted(events, key=lambda x:x["frame"])


def correct(rig, plan, bone, f):
    """親座標で最短弧の中点に置く。手の全子孫に同じ剛体変換を適用。"""
    i = rig.i[bone]
    parent = rig.p[i]
    ends = [f-1,f+1]
    pair = plan.D[parent,ends].swapaxes(-1,-2) @ plan.D[i,ends]
    mid = Slerp([0,2], Rotation.from_matrix(pair))(1).as_matrix()
    delta = plan.D[parent,f] @ mid @ plan.D[i,f].T
    children = {i}
    for j, p in enumerate(rig.p):
        if p in children:
            children.add(j)
    idx = sorted(children)
    pivot = plan.P[i,f].copy()
    plan.D[idx,f] = delta @ plan.D[idx,f]
    plan.P[idx,f] = pivot + (plan.P[idx,f] - pivot) @ delta.T


def regressions(before, after):
    """新しい異常または既存の異常の悪化を見逃さない。"""
    def key(x):
        return (x["frame"], x["kind"], x.get("bone"), x.get("part"), x.get("vertex"), x.get("face"))
    old = {key(x):x for x in before}
    for x in after:
        y = old.get(key(x))
        if y is None or any(x.get(k,0) > y.get(k,0) for k in ("degrees","mm","count")):
            return True
        if "ratio" in x and abs(1-x["ratio"]) > abs(1-y["ratio"]):
            return True
    return False


def audit(stage, plan, repair=False, protect=()):
    """返すのは報告と別案。元のPlanと作品には書き込まない。"""
    cuts = film.shot_frames(plan.shots,plan.fps)
    if any(type(f) is not int or not 0 <= f < plan.F for f in protect):
        raise ValueError(f"保護するコマ番号は0〜{plan.F-1}")
    surfaces = [Surface(p,stage.rig,stage.scale) for p in stage.base.parts.values() if len(p.T)]
    surfaces = [s for s in surfaces if len(s.tri)]
    if not surfaces:
        raise ValueError("検査できる面がありません")
    before = scan(stage,plan,surfaces)
    targets = []
    blocked = []
    for x in before:
        if x["kind"] != "rotation" or x["bone"] not in ("Hand.L","Hand.R"):
            continue
        f = x["frame"]
        shot_id = next(i for i,(a,n) in enumerate(cuts) if a <= f < a+n)
        shot = plan.shots[shot_id]
        reason = None
        if f in protect:
            reason = "指定した決め"
        elif plan.props[shot_id] is not None or "grip_gap_cm" in plan.report["shots"][shot_id]:
            reason = "持ち物あり"
        elif shot.get("timing") or shot.get("foreshorten"):
            reason = "時間演出または遠近補正あり"
        elif any(v["kind"] == "invalid_rotation" for v in before):
            reason = "回転行列不正"
        elif any(v is not x and v["kind"] == "rotation" and v["bone"] == x["bone"]
                 and abs(f-v["frame"]) <= 1 for v in before):
            reason = "連続する異常"
        if reason:
            blocked.append(dict(**x,reason=reason))
        elif repair:
            targets.append(x)

    after, candidate = before, None
    if targets:
        trial = copy(plan)
        trial.D, trial.P = plan.D.copy(), plan.P.copy()
        for x in targets:
            correct(stage.rig,trial,x["bone"],x["frame"])
        checked = scan(stage,trial,surfaces)
        if regressions(before,checked) or any(v["kind"]=="rotation" and
                any((x["bone"],x["frame"])==(v["bone"],v["frame"]) for x in targets) for v in checked):
            blocked.extend(dict(**x,reason="再検査で悪化または未解消") for x in targets)
        else:
            candidate, after = trial, checked

    short = [i for i,(_,n) in enumerate(cuts) if n < 3]
    return dict(frames=plan.F, fps=plan.fps, bones=len(stage.rig.names), parts=len(surfaces),
                faces=sum(len(s.tri) for s in surfaces), cuts=cuts, short_shots=short,
                checked_centers=sum(max(n-2,0) for _,n in cuts), protected=sorted(set(protect)),
                before=before, after=after, repaired=targets if candidate else [], blocked=blocked,
                not_tested=["カット両端の往復", "面同士の貫通・裏返り", "細小面の面積・短辺の伸び", "目視"],
                ok=not after and not short), candidate

def frame_data(stage, plan, shot, f, driven):
    M = stage.rig.matrices(plan.D,plan.P,f,plan.root[f])
    if shot.get("foreshorten"):
        cam = next(c for c in plan.cams if c.start <= f < c.start+c.n)
        M = film.foreshorten(M,stage.rig,shot["foreshorten"],cam.eye[f-cam.start])
    M = film.apply_deform(M,stage.rig,plan,shot,f,include_foreshorten=False)
    w = film.frame_of(plan.w,f)
    for key, values in driven.items():
        w[key] = w.get(key,0.) + float(values[f])
    return M, w


def normals(v, tri):
    i,j,k = tri.T
    return np.cross(v[j]-v[i],v[k]-v[i])


def smooth_weights(part, edges, gain):
    """短辺の両端を少し近い重みにする。同じ位置・同じ重みのUV境界は一緒に動かす。"""
    from collections import defaultdict
    rows = defaultdict(set)
    for i,j in edges:
        rows[i].add(j)
        rows[j].add(i)
    changed = copy(part)
    changed.W = {k:np.asarray(x,float).copy() for k,x in part.W.items()}
    source = np.stack(list(part.W.values()),axis=1)
    groups = {}
    for i, neighbours in rows.items():
        same = np.flatnonzero((part.V == part.V[i]).all(1))
        twins = tuple(int(v) for v in same if np.array_equal(source[v],source[i]))
        groups.setdefault(twins,set()).update(neighbours)
    for twins, neighbours in groups.items():
        w = source[list(twins)].mean(0)*(1-gain) + source[sorted(neighbours)].mean(0)*gain
        w[w < .001] = 0
        w[np.argsort(-w)[4:]] = 0
        if w.sum() <= 0:
            return None
        for dst, weight in zip(changed.W.values(), w/w.sum()):
            dst[list(twins)] = weight
    return changed


def weight_trial(stage, plan, part, events, protected):
    """指定した部品だけを再検査。全カットに効く重みの変更は保護区間がある場合は行わない。"""
    name = part.name
    failures = [e for e in events if e.get("part")==name]
    count = sum(x["count"] for x in failures if x["kind"]=="collapse")
    if not count or not part.W:
        return None, dict(part=name,reason="重み付きの面積低下なし")
    if protected or any(v is not None for v in plan.props) or any(
            shot.get("timing") or shot.get("foreshorten") for shot in plan.shots):
        return None, dict(part=name,reason="全体に効く重みの変更は保護・持ち物・演出と併用しない")
    original = Surface(part,stage.rig,stage.scale)
    driven = {k:np.broadcast_to(np.ravel(a),(plan.F,)) for k,a in stage.base.drive(plan.D).items()}
    def frames():
        for shot, (start,n) in zip(plan.shots,film.shot_frames(plan.shots,plan.fps)):
            for f in range(start,start+n):
                yield frame_data(stage,plan,shot,f,driven)
    ids = set()
    for M,w in frames():
        metric = original.measure(original.vertices(M,w))
        ids.update(np.flatnonzero(metric[1] < .1))
    if not ids or len(ids)>64:
        return None, dict(part=name,reason="局所補正の対象外（1〜64面）")
    tri = original.tri[sorted(ids)]
    pairs = np.stack([tri,np.roll(tri,1,axis=1)],-1)
    length = norm2(part.V[pairs[:,:,0]]-part.V[pairs[:,:,1]])
    edges = np.unique(np.sort(pairs[np.arange(len(tri)),length.argmin(1)],axis=1),axis=0)
    best = None
    summary = dict(part=name,reason="再検査で改善なし")
    # 最初のコマで危険な場所を切り分け、残った組を全コマで再検査。
    M,w = next(frames())
    v,a,s = original.measure(original.vertices(M,w))
    for gain, fallback in ((.125,.04),(.125,0.),(.25,0.),(.5,0.)):
        subset = edges
        changed = smooth_weights(part,subset,gain)
        if changed is None:
            continue
        probe = Surface(changed,stage.rig,stage.scale)
        x,area,length = probe.measure(probe.vertices(M,w))
        dot = np.einsum("ij,ij->i",normals(v,probe.tri),normals(x,probe.tri))
        bad = (dot<0) | ((area<.1)&(area<a-1e-5)) | ((length>2.5)&(length>s+1e-5))
        if bad.any():
            skip = {tuple(point) for point in part.V[np.unique(probe.tri[bad])]}
            subset = [edge for edge in edges if not any(tuple(part.V[i]) in skip for i in edge)]
            if not subset and not fallback:
                continue
            changed = smooth_weights(part,subset,gain)
            if changed is not None and fallback:
                # 危険な短辺だけは弱い補正を試す。共有頂点を含め全コマを再検査。
                risky = [edge for edge in edges if any(tuple(part.V[i]) in skip for i in edge)]
                changed = smooth_weights(changed,risky,fallback)
        if changed is None:
            continue
        sf = Surface(changed,stage.rig,stage.scale)
        peak, remain = 0., 0
        for M,w in frames():
            v0,a0,s0 = original.measure(original.vertices(M,w))
            v1,a1,s1 = sf.measure(sf.vertices(M,w))
            peak = max(peak,float(np.sqrt(norm2(v1-v0).max())))
            n0,n1 = normals(v0,sf.tri),normals(v1,sf.tri)
            if (peak > mm_to_m(2) or (np.einsum("ij,ij->i",n0,n1)<0).any()
                    or ((a1 < .1) & (a1 < a0-1e-5)).any()
                    or ((s1 > 2.5) & (s1 > s0+1e-5)).any()):
                break
            remain += int((a1<.1).sum())
        else:
            if remain >= count:
                continue
            check = scan(stage,plan,[sf])
            if regressions([x for x in failures if x["kind"]!="collapse"],
                           [x for x in check if x.get("part")==name and x["kind"]!="collapse"]):
                continue
            count = remain
            best = changed
            moved = np.flatnonzero(np.any([x!=part.W[b] for b,x in changed.W.items()],axis=0))
            summary = dict(part=name, gain=gain, fallback=fallback if bad.any() else None,
                           vertices=moved.tolist(), max_mm=round(m_to_mm(peak),4),
                           remaining_faces_frames=remain)
            if not remain:
                break
    return best, summary


def dynamics(stage, plan):
    """最終コマの重心と元の解の力を対応させる。減速後の画面から力を逆算しない。"""
    from .body import Body
    b = Body(stage.rig,stage.scale)
    com = b.com(plan.D,plan.P)
    world = np.einsum("fij,fj->fi",plan.root[:,:3,:3],com) + plan.root[:,:3,3]
    src = film.clock(plan.shots,plan.fps)
    cuts = film.shot_frames(plan.shots,plan.fps)
    # 肩帯と腕がどちらから動いたかを比較する。角度は休止からの親相対角。
    local_d = local(stage.rig,plan.D)
    joint = {name:angle(local_d[i],np.eye(3)) for name,i in stage.rig.i.items()
             if name.partition(".")[0] in {"Shoulder","UpperArm","Forearm","LowerLeg"}}
    result = []
    for index,(a,n) in enumerate(cuts):
        series = plan.motion_series[index]
        for f in range(a,a+n):
            k = int(np.clip(np.rint(src[f]),a,a+n-1))
            support = "".join(side for side in "LR" if plan.touch[side][k])
            row = dict(frame=f, shot=index, source=k, source_time_frame=round(float(src[f]),5),
                       com_m=world[f].round(6).tolist(),
                       relative_deg={name:round(float(v[f]),3) for name,v in joint.items()},
                       foot_contact=support, floor_push_bw=round(float(series["push"][k-a]),4),
                       torque_Nm_kg={key:round(float(v[k-a]),4) for key,v in series["force"].items()},
                       slide_mm={key:round(float(v[k-a]),4) for key,v in series["slide"].items()})
            result.append(row)
    return result


def run(stage, plan, out, repair=False, protect=(), weights=None, clear_hands=False):
    from .. import export
    from ..cli import write
    from ..core.replay import Replay
    if weights and weights not in stage.base.parts:
        raise ValueError(f"部品がありません {weights}")
    report, corrected = audit(stage,plan,repair,protect)
    current = corrected or plan
    if clear_hands:
        from .idle_clearance import clear
        arms,report["hands"] = clear(stage,current,protect,report["after"])
        if arms is not None:
            current = corrected = arms
            report["after"] = audit(stage,current,protect=protect)[0]["after"]
    base = copy(stage.base)
    base.parts = {k:copy(p) for k,p in stage.base.parts.items()}
    changed = None
    if weights:
        changed, info = weight_trial(stage,current,base.parts[weights],report["after"],protect)
        report["weights"] = info
        if changed is not None:
            base.parts[weights] = changed
            verify = copy(stage)
            verify.base = base
            if clear_hands:
                from .idle_clearance import contacts, regions
                meshes = [Surface(p,stage.rig,stage.scale) for p in base.parts.values() if len(p.T)]
                if contacts(verify,current,regions(verify,meshes),first=True):
                    base.parts[weights] = copy(stage.base.parts[weights])
                    report["weights"] = dict(part=weights,reason="重み変更後に手と腰周囲の交差あり")
                    changed = None
            if changed is not None:
                report["after"] = audit(verify,current,protect=protect)[0]["after"]
    out.mkdir(parents=True,exist_ok=True)
    candidate = None
    if corrected or changed is not None:
        path = out/"candidate.glb"
        clip = ("movie",current.D,current.P,current.fps,current.w)
        export.glb(path,base,stage.scale,[clip],mode="replay")
        replay = Replay(path)
        if replay.frames != current.F or not np.isfinite(replay.matrices).all():
            raise ValueError("修正候補GLBの再読込でコマ数または行列が不正")
        candidate = str(path)
    report["dynamics"] = dynamics(stage,current)
    physics = [dict(result=x["result"],issues=x["issues"]) for x in plan.report["shots"]]
    hands = report.get("hands",{})
    result = dict(checked=True,scope="motion-audit",quality="未確認",candidate=candidate,
                  hand_clearance_deg=hands.get("min_angle"),
                  hand_forward_deg=hands.get("forward"),
                  collapsed_before=sum(x["count"] for x in report["before"] if x["kind"]=="collapse"),
                  collapsed_after=sum(x["count"] for x in report["after"] if x["kind"]=="collapse"),
                  frames=plan.F,before_count=len(report["before"]),after_count=len(report["after"]),
                  repaired=report["repaired"],weights=report.get("weights"),source_physics=physics,
                  non_commercial=plan.report.get("non_commercial",[]),
                  ok=not report["after"] and not hands.get("after") and not report["short_shots"]
                  and all(x["result"]=="合格" for x in physics))
    result["report"] = write(out/"audit.json",report | result)
    return result


def command(args):
    from ..cli import load, person
    from ..stage import Stage
    folder,spec = load(args.project)
    movie = person(spec)["movie"]
    if not movie or not movie["shots"]:
        raise ValueError("movie.shots が必要です")
    fps = movie["fps"]
    total = sum(n for _,n in film.shot_frames(movie["shots"],fps))
    if any(f < 0 or f >= total for f in args.protect):
        raise ValueError(f"--protect は0〜{total-1}")
    stage = Stage(spec,folder,plan_only=True)
    plan = stage.plan(movie["shots"],fps,movie["size"])
    return run(stage,plan,folder/"motion"/"audit",args.repair_wrist,args.protect,args.repair_weights,args.clear_hands)


def register(add):
    parser = add("motion-audit",command,"全カットの骨と変形後の面を検査し、指定時だけ修正候補を出力")
    parser.add_argument("--repair-wrist",action="store_true",help="手首だけの孤立回転を補間")
    parser.add_argument("--clear-hands",action="store_true",help="単独の待機で手と腰周りの面の交差を避ける")
    parser.add_argument("--protect",type=int,action="append",default=[],help="保護する通しコマ番号（0始まり、複数可）")
    parser.add_argument("--repair-weights",metavar="PART",help="指定部品の面の潰れに限り重みを局所調整")

