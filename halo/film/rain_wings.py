"""雨の帰り道。肌と羽の交差を部品別に追い、休止時からの変化を比較する。"""
import numpy as np

from ..motion_studio.pierce_fast import Faces
from ..move.audit import Surface, frame_data
from .rain_check import compare
from .wing_intervals import compare as intervals


def overlap(vertices, triangles, lo, hi):
    """対象の箱を通り得る面。全頂点が箱の外でも通る面を残す。"""
    keep = np.ones(len(triangles), bool)
    for dim in range(3):
        column = vertices[:,dim]
        for outside in (column < lo[dim], column > hi[dim]):
            i,j,k = triangles.T
            keep &= ~(outside[i] & outside[j] & outside[k])
    return np.flatnonzero(keep)


class Pair:
    def __init__(self, a, b, scale, *, skin_only=True):
        self.a, self.b = a, b
        self.skin = np.array([not skin_only or m.role == "skin" for m in a.part.mats])[a.part.mat[a.faces]]
        self.ta = a.tri[self.skin]
        self.fa = a.faces[self.skin]
        if not len(self.ta) or not len(b.tri):
            raise ValueError("表示対象の肌と羽の両方が必要です")
        ref, ids = self.hits(a.part.V*scale,b.part.V*scale)
        order = np.argsort(ids)
        self.rest = ids[order], ref["depth"][order]*1000

    def hits(self, va, vb):
        ta, tb = self.ta, self.b.tri
        ai = overlap(va,ta,vb.min(0),vb.max(0))
        if len(ai):
            p = va[ta[ai].ravel()]
            bi = overlap(vb,tb,p.min(0),p.max(0))
        if not len(ai) or not len(bi):
            empty = np.array([],dtype=np.int64)
            return dict(depth=np.array([]),i=empty,j=empty), empty
        ea, ia = np.unique(ta[ai],return_inverse=True)
        eb, ib = np.unique(tb[bi],return_inverse=True)
        tri = np.vstack([ia.reshape(-1,3),ib.reshape(-1,3)+len(ea)])
        probe = Faces(tri,np.repeat([0,1],[len(ai),len(bi)]),[[0,1],[1,0]],threads=2)
        hit = probe.run(np.vstack([va[ea],vb[eb]]))
        hit["i"] = self.fa[ai[hit["i"]]]
        hit["j"] = self.b.faces[bi[hit["j"]-len(ai)]]
        ids = hit["i"].astype(np.int64)*len(self.b.part.T)+hit["j"]
        return hit, ids

    def evaluate(self, va, vb):
        hit, ids = self.hits(va,vb)
        mm = hit["depth"]*1000
        new, growth = compare(self.rest,ids,mm)
        active = np.flatnonzero((mm > .5) & (growth > .1))
        return hit, active, dict(total=len(ids), new=int(new.sum()), candidates=len(active),
                                 peak_mm=float(mm.max(initial=0)),
                                 new_candidates=int(new[active].sum()))


def camera_labels(view, f, hit, ids):
    """本番のカメラで交線を3点検査。画面外なら遮蔽計算を省略する。"""
    from ..model_crossings import exposure
    if not len(ids):
        return {}
    view.view, view.proj, view.eye = view.f.camera(f)
    pts = np.vstack([hit[k][ids] for k in ("p0","p1")])
    clip = np.c_[pts,np.ones(len(pts))] @ (view.proj @ view.view).T
    w = clip[:,3]
    if (np.all(w<=0) or np.all(clip[:,2]<0) or np.all(clip[:,2]>w)
            or any(np.all(clip[:,axis]*sign>w) for axis in (0,1) for sign in (-1,1))):
        return dict.fromkeys(ids,"outside")
    if getattr(view, "_wing_frame", None) != f:
        view.update(f)
        view._wing_frame = f
    return exposure(view, dict(hit,flat=np.zeros(len(hit["i"]),bool)),ids)


def record(pair, va, vb, view, f):
    hit, active, stats = pair.evaluate(va,vb)
    labels = camera_labels(view,f,hit,active)
    visible = [i for i in active if labels[i]=="visible"]
    stats.update(frame=f,visible=len(visible),outside=sum(s=="outside" for s in labels.values()),
                 hidden=sum(s=="hidden" for s in labels.values()))
    if visible:
        i = max(visible,key=lambda j: hit["depth"][j])
        stats["example"] = dict(faces=[int(hit["i"][i]),int(hit["j"][i])],
                                depth_mm=float(hit["depth"][i]*1000),
                                center=((hit["p0"][i]+hit["p1"][i])*.5).tolist())
    return stats


def totals(before,after,cuts):
    if len(before)!=len(after) or any(r["frame"]!=i for rows in (before,after)
                                        for i,r in enumerate(rows)):
        raise ValueError("全コマを先頭から順に指定してください")
    return {k:intervals([r[k] for r in before],[r[k] for r in after],cuts)
            for k in ("total","new","candidates","visible")}


KEY = "Pose.Rain.AnklePlumes"
FEATHER = "足首の羽"
SHIFT_MM = 2.0


def shift(vertices):
    """左右の羽を脚の外側と上に同じだけずらす。単位はモデル座標のm。"""
    delta = np.zeros_like(vertices,dtype=float)
    delta[:,1] = np.sign(vertices[:,1]) * (SHIFT_MM/1000)
    delta[:,2] = SHIFT_MM/1000
    return delta


def scan(stage, plan, wing, ties=()):
    from .output_match import Frames, Scene
    frames = Frames(stage,plan)
    view = Scene(frames)
    parts = {q.part.name:q for q in frames.person}
    pair = Pair(parts[stage.base.face.name],parts[wing],stage.scale)
    links = {k:Pair(parts[k],pair.b,stage.scale,skin_only=False) for k in ties}
    rows = []
    for f in range(plan.F):
        pose = frame_data(stage,plan,plan.shots[frames.shot(f)],f,frames.driven)
        vb = pair.b.vertices(*pose)
        row = record(pair,pair.a.vertices(*pose),vb,view,f)
        for name,link in links.items():
            hit, _ = link.hits(link.a.vertices(*pose),vb)
            side = link.b.part.V[link.b.part.T[hit["j"]],1].mean(axis=1)
            row[name] = [int(sum(side>0)),int(sum(side<0))]
        rows.append(row)
        if f%48 == 47:
            print(wing, f+1, "/", plan.F, flush=True)
    return rows


def apply(stage,plan):
    part = stage.base.parts[FEATHER]
    if KEY in part.keys or KEY in plan.w:
        raise ValueError("足首の羽は補正済みです")
    part.keys = {**part.keys,KEY:shift(part.V)}
    plan.w[KEY] = np.ones(plan.F)


def comparison(path, meshes, target, f):
    """交線が見えたコマを固定し、取り付けと肌を別色で描く。"""
    from PIL import Image, ImageDraw
    from .. import spec
    from ..core.geom import Material, make
    from ..core.render import Renderer, orbit, perspective
    from .video import font
    renderer = Renderer()
    data = spec.normalize({})
    size = (340,300)
    sheet = Image.new("RGB",(1360,724),"#10192a")
    pen = ImageDraw.Draw(sheet)
    title, label = font(22),font(17)
    pen.text((18,12),f"足首の羽    ｜    {f}コマ     肌  ベージュ       ひも  橙       羽  青",font=title,fill="white")
    pieces = []
    for (tri,old,new),color,name in zip(meshes,[(.86,.53,.36),(1.,.24,.035),(.045,.42,.89)],["Skin","Strap","Feathers"],strict=True):
        part = make(name,old,tri,[Material(name,color)],orient=False)
        pieces.append((part,old,new))
    for row in (0,1):
        for part,old,new in pieces:
            renderer.add(part,V=new if row else old)
        for col,(yaw,text) in enumerate([(0,"正面"),(48,"斜め"),(90,"横"),(180,"後ろ")]):
            _, view = orbit(target,yaw,6,.235)
            img = renderer.frame(view,perspective(27,size[0]/size[1]),data["world"]["sky"],
                                 data["look"],size,focus=target,radius=.25,vignette=0.)
            x,y = col*340,50+row*336
            sheet.paste(Image.fromarray(img),(x,y))
            pen.text((x+15,y+305),("補正後" if row else "補正前")+"    "+text,
                     font=label,fill="#91e9c2" if row else "#ffd497")
    sheet.save(path)


CORD = "足首のひも"
TIES = (CORD,"足首の飾り布","靴")


def validate(before, after, cuts):
    result = totals(before,after,cuts)
    for old,row in zip(before,after):
        if row["total"]:
            raise ValueError(f'{row["frame"]}コマで羽と肌の交差が残りました')
        if min(row[CORD]) <= 0:
            raise ValueError(f'{row["frame"]}コマで羽がひもから外れました')
        if any(a>b for name in TIES[1:] for a,b in zip(row[name],old[name])):
            raise ValueError(f'{row["frame"]}コマで靴か飾り布との交差が増えました')
    return result


def proof_sheet(stage, plan, before, path):
    row = max((r for r in before if r["visible"]),key=lambda r:r["example"]["depth_mm"],default=None)
    if row is None:
        return
    f = row["frame"]
    shot = next(s for cam,s in zip(plan.cams,plan.shots) if cam.start<=f<cam.start+cam.n)
    driven = {k:np.broadcast_to(np.ravel(a),(plan.F,)) for k,a in stage.base.drive(plan.D).items()}
    matrix,keys = frame_data(stage,plan,shot,f,driven)
    old = {k:v for k,v in keys.items() if k!=KEY}
    meshes = []
    for name in (stage.base.face.name,CORD,FEATHER):
        q = Surface(stage.base.parts[name],stage.rig,stage.scale)
        tri = q.tri
        if name == stage.base.face.name:
            tri = tri[np.array([m.role=="skin" for m in q.part.mats])[q.part.mat[q.faces]]]
        meshes.append((tri,q.vertices(matrix,old).copy(),q.vertices(matrix,keys)))
    comparison(path,meshes,row["example"]["center"],f)


def correct(stage, plan, *, proof=None):
    from . import shot_frames
    cuts = [int(a) for a,_ in shot_frames(plan.shots,plan.fps)]
    before = scan(stage,plan,FEATHER,TIES)
    part = stage.base.parts[FEATHER]
    original = part.keys
    apply(stage,plan)
    try:
        after = scan(stage,plan,FEATHER,TIES)
        summary = validate(before,after,cuts)
        if proof is not None:
            proof_sheet(stage,plan,before,proof/"ankle.png")
    except BaseException:
        part.keys = original
        plan.w.pop(KEY,None)
        raise
    return dict(wing=FEATHER, outward_mm=SHIFT_MM, up_mm=SHIFT_MM, cuts=cuts,
                before=before,after=after,summary=summary,depth_mm=.5,growth_mm=.1,
                sides=["L","R"])
