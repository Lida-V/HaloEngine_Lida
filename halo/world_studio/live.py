"""編集中の背景を逐次積算する。DXR は交差・反射・平均を1 dispatchで実行。"""
import ctypes as ct
from time import perf_counter

import numpy as np

from ..core.geom import ROOT, lin, ptr
from ..core.render import fov_of
from ..lighting.tracer import norm
from .optics import scene


def geometry(ed):
    from ..lighting.path_output import surfaces
    from ..pick import PickFrame
    w = ed.world
    q = w.sky
    yaw, pitch = np.radians([q["sun_yaw"], q["sun_pitch"]])
    sun = [np.sin(yaw)*np.cos(pitch), -np.cos(yaw)*np.cos(pitch), np.sin(pitch)]
    data = surfaces(PickFrame(world=w, sky=q, look=ed.look), {},dielectrics=True)
    data.update(sun=sun, solar=lin(q["sun_color"])*q["sun_power"], sky=lin(q["horizon"]))
    from .caustic import bake
    bake(data,getattr(w,"glass_balls",()))
    return data


class Device:
    def __init__(self, data, motion=None):
        path = ROOT/"work/lighting/trace_studio"
        shader = (path/"studio.dxil").read_bytes()
        self.lib = lib = ct.CDLL(str(path/"studio.dll"))
        p, n = ct.c_void_p, ct.c_uint
        lib.dx_error.restype = ct.c_char_p
        lib.dx_open.argtypes = [p, ct.c_int]
        lib.dx_open.restype = p
        lib.dx_close.argtypes = [p]
        lib.dx_close.restype = None
        lib.dx_scene.argtypes = [p,n,p,n,p]
        lib.dx_materials.argtypes = [p,n,p]
        lib.dx_preview.argtypes = [p,p,p]
        self.handle = lib.dx_open(shader,len(shader))
        self.check(self.handle)
        try:
            v = np.ascontiguousarray(data["V"], np.float32)
            t = np.ascontiguousarray(data["T"], np.int32)
            if not len(t) or t.min()<0 or t.max()>=len(v) or not np.isfinite(v).all():
                raise ValueError("光線追跡の面または頂点が不正です")
            self.check(lib.dx_scene(self.handle,len(v),ptr(v),len(t),ptr(t)))
            a,b,c = v[t].transpose(1,0,2)
            m = np.zeros((len(t),12),np.float32)
            m[:,:3] = norm(np.cross(b-a,c-a))
            m[:,3] = np.clip(data["metal"],0,1)
            m[:,4:7] = np.clip(data["albedo"],0,1)
            m[:,7] = np.clip(data["rough"],0,1)
            m[:,8:11] = data["emission"]
            m[:,11] = data.get("ior",0.)
            if motion:
                motion.attach(self,len(t))
                actor=motion.data
                faces=np.zeros((len(actor["T"]),12),np.float32)
                faces[:,3]=actor["metal"]
                faces[:,4:7]=actor["albedo"]
                faces[:,7]=actor["rough"]
                faces[:,8:11]=actor["emission"]
                faces[:,11]=actor["ior"]
                m=np.vstack((m,faces))
            self.constants = np.zeros((8,4),np.float32)
            if data.get("caustics"):
                from .caustic import pack
                grids=data["caustics"]
                self.constants.view(np.uint32)[5:7,3]=len(m),len(grids)
                m[:len(t),7][data["focus"]]=-1.
                m=np.vstack((m,pack(grids)))
            self.check(lib.dx_materials(self.handle,len(m),ptr(m)))
            self.constants[5:,:3] = data["sun"],data["solar"],data["sky"]
        except Exception:
            self.close()
            raise

    def check(self, ok):
        if not ok:
            raise RuntimeError(self.lib.dx_error().decode(errors="replace"))

    def close(self):
        if self.handle:
            self.lib.dx_close(self.handle)
            self.handle = None

    def draw(self, camera, index, depth):
        (w,h),eye,view,fov = camera
        buf = self.constants
        buf.view(np.uint32)[0] = w,h,index,depth
        buf[1,:3] = eye
        buf[1,3] = np.tan(np.radians(fov)/2)
        buf[2:5,:3] = view[0,:3],view[1,:3],-view[2,:3]
        image = np.empty((h,w,4),np.uint8)
        self.check(self.lib.dx_preview(self.handle,ptr(buf),ptr(image)))
        return image


class LivePath:
    def __init__(self, ed, backend="auto", actor=False):
        if backend not in ("auto", "cpu", "dxr"):
            raise ValueError("backend は auto、cpu、dxr で指定してください")
        self.world = ed.world
        self.device = self.cpu = self.reason = self.key = None
        self.count = 0
        data = geometry(ed)
        self.motion=None
        if actor:
            from .motion import Motion
            self.motion=Motion(ed)
        if backend != "cpu":
            try:
                self.device = Device(data,self.motion)
            except (OSError, RuntimeError, AttributeError) as e:
                if backend == "dxr":
                    self.close()
                    raise RuntimeError(f"DXR を初期化できません。engine/build_studio_path.cmd を確認してください。{e}") from e
                self.reason = str(e)
        self.backend = "dxr" if self.device else "cpu"
        if not self.device:
            self.background=data
            try:
                if self.motion:self.motion.skin(None)
                self.cpu = scene(self.motion.combined(data) if actor else data)
            except Exception:
                self.close()
                raise

    def advance(self,keys="",dt=1/60):
        if self.motion is None or not 0<dt<=.1:
            raise ValueError("人物PTの更新刻みは0より大きく0.1秒以下です")
        self.motion.step(keys,dt,self.device)
        self.count=0
        if self.cpu:
            self.cpu.rays.close()
            self.cpu=scene(self.motion.combined(self.background))

    def close(self):
        if self.device:
            self.device.close()
        if self.cpu:
            self.cpu.rays.close()
        if self.motion:
            self.motion.close()
            self.motion=None
        self.cpu = self.device = None

    def draw(self, view, size, depth):
        w,h = size
        if not (1<=w<=4096 and 1<=h<=4096 and 0<=depth<=8):
            raise ValueError("ライブは各辺1〜4096、反射0〜8回です")
        if self.world is not view.ed.world:
            raise ValueError("場面が変更されました。光線追跡を再初期化してください")
        eye, matrix, _ = view.matrices()
        camera = (w,h), eye, matrix, fov_of(view.lens)
        key = (w,h,depth,view.lens,matrix.tobytes(),eye.tobytes())
        if key != self.key:
            self.count = 0
            self.key = key
        if self.device:
            image = self.device.draw(camera,self.count,depth)
        else:
            rgb = self.cpu.sample(*camera,47,self.count,depth)[:,:,0]
            if self.count == 0:
                self.average = rgb.copy()
            else:
                self.average += (rgb-self.average)/(self.count+1)
            x = np.maximum(self.average,0)
            image = np.uint8(255*(x/(1+x))**(1/2.2)+.5)
        self.count += 1
        return image


def run(ed, path, size, backend, frames, depth, actor=0, actions=None):
    from PIL import Image
    from pathlib import Path
    from .render import StudioView
    if not 1<=frames<=4096 or ed.lod:
        raise ValueError("ライブの積算は1〜4096枚。地形LODを解除してください")
    if actions is not None and not isinstance(actions,dict):
        raise ValueError("--actor-input は人物番号をキーにしたJSONです")
    start = perf_counter()
    view = StudioView(ed)
    if not 0<=actor<=3600:
        raise ValueError("人物の歩行は最大3600コマです")
    live = LivePath(ed,backend,actor>0)
    init = perf_counter()-start
    try:
        motion_times=[]
        for _ in range(actor):
            begin=perf_counter()
            live.advance("W" if actions is None else actions)
            image=live.draw(view,size,depth)
            motion_times.append(1000*(perf_counter()-begin))
        times = []
        for _ in range(frames-int(actor>0)):
            begin = perf_counter()
            image = live.draw(view,size,depth)
            times.append((perf_counter()-begin)*1000)
        if not times: times=motion_times[-1:]
        path = Path(path)
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("xb") as f:
            Image.fromarray(image).convert("RGB").save(f,"PNG")
        return dict(image=str(path),backend=live.backend,fallback=live.reason,spp=live.count,
                    bounces=depth,actor_frames=actor,actor_median_ms=float(np.median(motion_times)) if actor else None,
                    init_seconds=round(init,3),median_ms=round(float(np.median(times)),3),
                    p95_ms=round(float(np.percentile(times,95)),3))
    finally:
        live.close()
