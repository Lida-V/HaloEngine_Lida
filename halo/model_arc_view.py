"""MC23。接触時刻にカメラと全身を補間し、接触点より手前の面を調べる。"""
from copy import copy

import numpy as np
from scipy.spatial.transform import Rotation

from .core.coords import m_to_mm, mm_to_m
from .core.geom import Tree
from .core.render import fov_of, perspective
from .film.camera import direction
from .film.output_match import rays
from .model_arc import bone_path, shaped


def camera(plan,f,t):
    """同一カット内の最終カメラ。位置とレンズは線形、姿勢は最短回転。"""
    cam = next((c for c in plan.cams if c.start<=f and f+1<c.start+c.n),None)
    if cam is None or not 0<=t<=1:
        raise ValueError("カメラ補間は同じカットの隣接2コマ、時刻は0〜1です")
    i = f-cam.start
    eye = cam.eye[i]*(1-t)+cam.eye[i+1]*t
    lens = cam.lens[i]*(1-t)+cam.lens[i+1]*t
    a,b = cam.view[i:i+2,:3,:3]
    delta = Rotation.from_matrix(a.T@b).as_rotvec()
    view = np.eye(4)
    view[:3,:3] = a@Rotation.from_rotvec(delta*t).as_matrix()
    view[:3,3] = -view[:3,:3]@eye
    return view,perspective(fov_of(lens),plan.size[0]/plan.size[1]),eye


def deform(surface,rest,root,pose):
    if surface.weights is None:
        return rest
    rotation,offset = pose
    blend = (surface.weights@rotation.reshape(len(rotation),9)).reshape(-1,3,3)
    points = np.einsum("vij,vj->vi",blend,rest)+surface.weights@offset
    world = points@root[:3,:3].T+root[:3,3]
    world[surface.unbound] = rest[surface.unbound]
    return world


def subframe(scene,f,t,anchored=False,*,cam=None):
    """離散コマのSceneは変更しない。端点合わせの場合は遮る部品も同じ条件で動かす。"""
    frames = scene.f
    plan = frames.plan
    result = copy(scene)
    result.view,result.proj,result.eye = camera(plan,f,t) if cam is None else cam
    endpoints = [frames.pose(k) for k in (f,f+1)]
    keys = [w for _,w in endpoints]
    bones = bone_path(frames.rig,plan,f)
    pose = bones(t)
    if anchored:
        ends = [bones(0.),bones(1.)]
    parts = []
    for surface in frames.person:
        rest = shaped(surface.part,keys)
        v = deform(surface,rest[0]*(1-t)+rest[1]*t,plan.root[f],pose)
        if anchored:
            for k,weight in enumerate((1-t,t)):
                v += weight*(surface.vertices(*endpoints[k])-deform(surface,rest[k],plan.root[f],ends[k]))
        parts.append(v)
    if frames.moving:
        moved = frames.stage.world.update((f+t)/plan.fps)
        parts.extend(moved.get(p.name,p.V) for p in frames.moving)
    result.V = np.concatenate(parts).astype(float,copy=False)
    result.prepare_rays()
    return result


def project(view,proj,point):
    clip = proj@view@np.append(point,1.)
    if not np.isfinite(clip).all():
        raise ValueError("接触位置の投影に非有限値があります")
    if clip[3]<=0 or not 0<=clip[2]<=clip[3] or (np.abs(clip[:2])>clip[3]).any():
        return None
    return clip[:2]/clip[3],clip[3]


def visibility(scene,point,size):
    """同じ近接面を起点に奥行きを比較。点を通る光線が抜けた場合は未測定。"""
    projection = project(scene.view,scene.proj,point)
    if projection is None:
        return dict(status="outside")
    xy,far = projection
    px = ((xy*[.5,-.5]+.5)*size).tolist()
    origin,direction = rays(scene.view,scene.proj,xy[None])
    depth = float(np.linalg.norm(point-origin[0]))
    eps = mm_to_m(.01)
    first,idx,_ = scene.first(origin,direction,xy-1.e-6,xy+1.e-6,far+eps)
    if idx[0]<0 or not np.isfinite(first[0]) or first[0]>depth+eps:
        return dict(status="unmeasured",pixel=px,reason="接触点までの面を取得できません")
    diff = depth-float(first[0])
    return dict(status="hidden" if diff>eps else "visible",pixel=px,
                first_part=scene.parts[idx[0]],front_mm=m_to_mm(diff))


FIELDS = ("contacts","anchored_contacts")


def around(scene,point):
    """接触点から1 m離れた120方向を調べる。角度は世界の正面からの度数。"""
    yaw,pitch = np.meshgrid(np.arange(0,360,15),[-30,-15,0,15,30])
    d = direction(yaw,pitch)
    eye = point+d
    depth = (Tree(scene.V,scene.tri).ray(eye,-d)[0] if len(scene.tri)
             else np.full(yaw.shape,np.inf))
    if scene.back is not None:
        background,_ = scene.back.ray(eye,-d)
        depth = np.minimum(depth,background)
    diff = m_to_mm(1-depth)
    known = np.isfinite(depth)&(diff>=-.01)
    visible = known&(diff<=.01)
    return dict(visible=int(visible.sum()),hidden=int((known&~visible).sum()),
                unmeasured=int((~known).sum()),angles=np.stack([yaw[visible],pitch[visible]],1).tolist())


def inspect(scene,interval,*,views=False):
    plan = scene.f.plan
    f = interval["start"]
    for row in interval["rotation"]:
        for field in FIELDS:
            for hit in row[field] or ():
                cam = camera(plan,f,hit["time"])
                if not views and project(cam[0],cam[1],hit["point_m"]) is None:
                    hit["camera"] = dict(status="outside")
                    continue
                frame = subframe(scene,f,hit["time"],field=="anchored_contacts",cam=cam)
                hit["camera"] = visibility(frame,hit["point_m"],plan.size)
                if views:
                    hit["around"] = around(frame,hit["point_m"])


def counts(cases):
    out = {}
    for field in FIELDS:
        statuses = [c["camera"]["status"] for row in cases for c in row[field] or ()]
        out[field] = {key:statuses.count(key) for key in ("visible","hidden","outside","unmeasured")}
    return out
