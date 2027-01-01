"""雨の帰り道の踏み替え。右足の一歩だけを移し、接地中の変位を一定にする。"""
import numpy as np

from ..move.tools import between, ss5, knee_keys, knee_angles
from ..motion_studio.pierce_fast import Faces


def envelope(touch, start, end, first, last):
    """着地の前後の遊脚でだけ水平変位を変える。"""
    contacts = np.asarray(touch, bool)
    if not 0 <= start <= first <= last < end <= len(contacts):
        raise ValueError("交差区間がカットを越えています")
    events = np.flatnonzero(contacts[start:end]) + start
    on = events[(events >= first) & (events <= last)]
    if not len(on) or not contacts[on[0]:on[-1]+1].all():
        raise ValueError("対象の一歩を特定できません")
    a, b = int(on[0]), int(on[-1])
    while a > start and contacts[a-1]:
        a -= 1
    while b+1 < end and contacts[b+1]:
        b += 1
    before = events[events < a]
    after = events[events > b]
    if not len(before) or not len(after) or before[-1] >= first or after[0] <= last:
        raise ValueError("両側の接地が必要です")
    f = np.arange(len(contacts))
    return ss5(before[-1], min(a, first), f) * (1-ss5(max(b,last), after[0], f))


def knee(hip, joint, foot, target):
    """元の曲げ方向を新しい脚の軸に投影。腿とすねの長さを保つ。"""
    length = lambda x: np.linalg.norm(x, axis=-1, keepdims=True)
    upper, lower = length(joint-hip), length(foot-joint)
    span = length(target-hip)
    if not ((span > np.abs(upper-lower)) & (span < upper+lower)).all():
        raise ValueError("足首が届かない位置です")
    axis = (target-hip)/span
    pole = joint-hip
    pole = pole-axis*np.sum(axis*pole, axis=-1, keepdims=True)
    if not (length(pole) > 1e-8).all():
        raise ValueError("膝の曲げ方向が決まりません")
    along = (upper**2-lower**2+span**2)/(2*span)
    return hip + along*axis + np.sqrt(np.maximum(0.,upper**2-along**2))*pole/length(pole)


def shoes(stage, plan):
    """左右の靴だけの三角形の交差。片側内の縫い合わせとは別に数える。"""
    from ..move.audit import Surface, frame_data
    sf = Surface(stage.base.parts["靴"], stage.rig, stage.scale)
    right = sum(np.asarray(sf.part.W[k]).ravel() for k in ("Foot.R","Toes.R"))
    left = sum(np.asarray(sf.part.W[k]).ravel() for k in ("Foot.L","Toes.L"))
    sides = (right > left)[sf.tri]
    if (sides != sides[:,:1]).any() or len(np.unique(sides)) != 2:
        raise ValueError("靴を左右に分けられません")
    probe = Faces(sf.tri, sides[:,0], [[False,True],[True,False]], threads=1)
    driven = {k:np.broadcast_to(np.ravel(v),(plan.F,)) for k,v in stage.base.drive(plan.D).items()}
    counts, points = [], []
    for f in range(plan.F):
        shot = next(s for c,s in zip(plan.cams,plan.shots) if c.start <= f < c.start+c.n)
        v = sf.vertices(*frame_data(stage,plan,shot,f,driven))
        counts.append(len(probe.run(v)["i"]))
        points.append(v)
    return counts, np.stack(points), right > left


def shift(rig, plan, ix, delta):
    """回転と関節位置を連動させる。靴の角度と腰は元のまま。"""
    D, P = plan.D, plan.P
    u, k, foot = (rig.i[name+".R"] for name in ("UpperLeg","LowerLeg","Foot"))
    hip, old, ankle = (P[i,ix] for i in (u,k,foot))
    target = ankle+delta
    new = knee(hip, old, ankle, target)
    upper, lower = between(old-hip,new-hip), between(ankle-old,target-new)
    for name in ("UpperLeg.R","UpperLegTwist1.R","UpperLegTwist2.R"):
        j = rig.i[name]
        D[j,ix] = upper @ D[j,ix]
    D[k,ix] = lower @ D[k,ix]
    P[k,ix] = new
    helper = rig.i["KneeBend.R"]
    P[helper,ix] = new
    block = D[:,ix].copy()
    rig.helpers(block, {})
    D[helper,ix] = block[helper]
    for name in ("Foot.R","Toes.R"):
        P[rig.i[name],ix] += delta
    for key, value in knee_keys(knee_angles(rig,D)).items():
        if key.startswith("AFXF_KneeR") and key in plan.w:
            plan.w[key][ix] = value[ix]


def comparison(out, tri, right, before, after, frames, counts):
    """同じカメラから両足を色分けして確認する。出力の衣装・材質には触れない。"""
    from PIL import Image, ImageDraw
    from .. import spec
    from ..core.geom import Material, make
    from ..core.render import Renderer, orbit, perspective
    from .video import font
    renderer = Renderer()
    data = spec.normalize({})
    mats = [Material("Left", (.09,.48,.85)), Material("Right", (1.,.39,.11))]
    part = make("Shoes", before[frames[0]], tri, mats, mat=right[tri[:,0]].astype(int), orient=False)
    size = (400,320)
    sheet = Image.new("RGB",(1200,774),"#10192a")
    pen = ImageDraw.Draw(sheet)
    title, label = font(23), font(18)
    pen.text((20,12),"踏み替えの検査    ｜    青  左足       橙  右足", font=title, fill="#ffffff")
    for col,f in enumerate(frames):
        for row, source in enumerate((before,after)):
            renderer.add(part, V=source[f])
            target = (0.,-.01,.09)
            _, view = orbit(target, 30, 78, .68)
            img = renderer.frame(view,perspective(42,1.25),data["world"]["sky"],
                                 data["look"],size,focus=target,radius=.65,vignette=0.)
            x, y = col*400, 54+row*360
            sheet.paste(Image.fromarray(img), (x,y))
            state = "補正後" if row else "補正前"
            pen.text((x+16,y+325), f"{state}    {f}コマ    交差 {0 if row else counts[f]} 組",
                     font=label, fill="#91e9c2" if row else "#ffd497")
    sheet.save(out/"shoes.png")


def correct(stage, plan, *, proof=None):
    from . import shot_frames
    from ..world.rain_contact import Timeline
    counts, original, right = shoes(stage, plan)
    hit = np.flatnonzero(counts)
    result = dict(before=counts, after=counts, changed=[])
    if not len(hit):
        return result
    cuts = shot_frames(plan.shots, plan.fps)
    start, n = cuts[1]
    if plan.shots[1]["motion"]["type"] != "turn":
        raise ValueError("2カット目の振り返り専用です")
    curve = envelope(plan.touch["R"], start, start+n, int(hit[0]), int(hit[-1]))
    ix = np.flatnonzero(curve)
    # この通りの奥行き方向に22 mm。接地中は一定。世界座標から骨格座標へ戻す。
    world = curve[:,None] * np.array([0.,-.022,0.])
    delta = np.linalg.solve(plan.root[ix,:3,:3],world[ix,:,None])[:,:,0]
    shift(stage.rig,plan,ix,delta)
    after, moved, _ = shoes(stage,plan)
    error = moved-original
    error[:,right] -= world[:,None]
    distance = float(np.linalg.norm(error,axis=-1).max()*1000)
    if any(after) or distance > .01:
        raise ValueError(f"左右の靴の再検査で交差{sum(after)}組、目標からのずれ{distance:.4f} mm")
    plan.A["foot_r"][ix] += world[ix]
    plan.A["feet"][ix] += world[ix]*.5
    if getattr(plan, "rain_actor", None) is not None:
        plan.rain_actor = Timeline(stage,plan,cuts)
    if proof is not None:
        from ..move.audit import Surface
        tri = Surface(stage.base.parts["靴"], stage.rig, stage.scale).tri
        comparison(proof, tri, right, original, moved,
                   [int(hit[0]), int(np.argmax(counts)), int(hit[-1])], counts)
    result.update(after=after, changed=ix.tolist(), max_error_mm=distance, offset_mm=[0,-22,0])
    return result
