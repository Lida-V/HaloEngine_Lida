# Copyright (c) 2026 Lida
"""人物を置かないVFXの実時間確認窓。D3Dの画面をそのまま表示する。"""
import ctypes
import math
import time
import numpy as np
from ..core.render import Renderer, orbit, perspective
from ..core.geom import make, Material
from ..spec import normalize
from ..play import Input
from .scene import Clip
from . import setting


def test_ground():
    from ..stage import Stage
    from .terrain import bind
    stage = Stage(normalize(dict(world=dict(ground=dict(type="sand",hills=0),
                  surfaces=dict(ground_material="terrain",topsoil_mm=85,subsoil_mm=170)))))
    stage.damage = bind(stage,[dict(source="impact",crater=dict(delay=.1))])
    return stage


def ruins(path, *, visible=True,script=None,raw=None):
    import json
    from ..stage import Stage
    from .terrain import bind
    from .scene import Timeline
    if raw is None:
        raw=json.loads(path.read_text(encoding="utf-8-sig"))
    spec=normalize(dict(world=raw.get("world",{}),look=raw.get("look",{}),vfx=raw.get("vfx",[])))
    if not any("demolition" in q for q in spec["vfx"]):
        raise ValueError("作品の vfx に demolition が必要です")
    stage=Stage(spec,path.parent)
    stage.damage=bind(stage,spec["vfx"])
    timeline=Timeline(spec["vfx"],path.parent,live=True)
    if stage.world: timeline.on(stage.world.height)
    damage=stage.damage
    length=damage.start+damage.structure.q["duration"]
    camera=dict(target=damage.origin+[0,.5,.85],height=5.6,yaw=21,pitch=27,
                fps=24,frames=round(length*24))
    return show(camera,visible=visible,script=script,scene=(stage,timeline))


def show(design, *, visible=True, script=None, crater=False,scene=None):
    if scene:
        stage,timeline=scene
        clip=None
        duration=design["frames"]/design["fps"]
        cache=timeline.cache_bytes
    else:
        clip = Clip(design)
        cache = clip.prepare(128*1024**2)
        duration=clip.duration
        stage = test_ground() if crater else None
    spec = normalize({})
    sky = dict(spec["world"]["sky"], clouds=0, top="#090e21", horizon="#111931")
    look = dict(spec["look"], outline_mm=0, contact=0, bounce=0, bloom=.34)
    renderer = stage.R if stage else Renderer()
    if stage:
        look["preset"]="real"
    if scene:
        sky,look=stage.sky,dict(stage.look)
    mode=look["preset"]
    inside=False
    d = renderer.d
    from ..window import choose
    win = choose("native",d)
    title = "Halo VFX    Space 再生/停止    ← → コマ送り    V 最初    B 遮蔽板    C 無地    Esc 閉じる"
    if not stage:
        title += "    L 床・柱・玉"
    if scene and stage.damage.vault:
        title += "    U 地下/地上"
    if clip and clip.backend=="cuda-fluid":
        title += "    F/G 左右の風"
    if not win.open(960,640,title,int(visible)):
        raise RuntimeError("VFX確認窓を開けません")
    try:
        i = Input()
        yaw,pitch = design["yaw"],design["pitch"]
        target = np.array(design["target"])
        height = design["height"]
        dist = height/(2*math.tan(math.radians(18)))
        wall = make("遮蔽板", [[-.11,0,-.45],[.11,0,-.45],[.11,0,.45],[-.11,0,.45]],
                    [[0,1,2,3]], [Material("slate",(.039,.06,.104),role="flat",ink=0,shadow=False)])
        blocked = False
        placed = None
        if not stage and setting.wanted(design):
            placed = setting.props(height/3)
            for part in placed:
                renderer.add(part)
        shown = placed is not None
        playing = True
        frames = 0
        t = 0.
        last = time.perf_counter()
        while True:
            win.poll(i)
            if i.closed or i.hit[27]:
                break
            if script and script(frames,i) is False:
                break
            if win.minimized():
                time.sleep(.03)
                last=time.perf_counter()
                continue
            now=time.perf_counter()
            if playing and frames:
                t=(t+(1/60 if script else now-last))%duration
            last=now
            if i.hit[32]:
                playing=not playing
            if i.hit[37] or i.hit[39]:
                playing=False
                idx=int(t*design["fps"]+1e-6)+int(i.hit[39])-int(i.hit[37])
                t=(idx%design["frames"])/design["fps"]
            if i.hit[ord("V")]:
                t=0.
                playing=True
            if i.hit[ord("C")]:
                look["preset"]=mode if look["preset"]=="clay" else "clay"
            if scene and stage.damage.vault and i.hit[ord("U")]:
                inside=not inside
            if i.hit[ord("B")]:
                blocked=not blocked
                if wall.name in renderer.mesh:
                    renderer.show(wall.name,blocked)
                elif blocked:
                    renderer.add(wall,V=wall.V*height+target)
                if not blocked and not stage and placed is None:
                    renderer.clear()
            if i.hit[ord("L")] and not stage:
                shown=not shown
                if placed is None:
                    placed=setting.props(height/3)
                    for part in placed:
                        renderer.add(part)
                for part in placed:
                    renderer.show(part.name,shown)
            if i.left:
                yaw-=i.dx*.32
                pitch=float(np.clip(pitch+i.dy*.3,-89,89))
            dist=float(np.clip(dist*.88**i.wheel,.1*height,10*height))
            view=orbit(target,yaw,pitch,dist)[1]
            w,h=max(64,i.w),max(64,i.h)
            layers=timeline.layers(t) if scene else clip.sample(t,np.zeros(3),1.)
            if clip and (i.hit[70] or i.hit[71]):
                clip.gust(view[0,:3]*(-9 if i.hit[70] else 9))
            if stage:
                stage.damage.seek(t)
                stage.damage.upload(renderer)
            if inside:
                room=stage.damage
                aim=room.center-[0,0,.5*(room.size[2]+room.opening[2])]
                reach=min(min(room.size[:2])*.42,(room.size[2]-room.opening[2])*.46)
                view=orbit(aim,yaw,max(-88,pitch-45),reach)[1]
            def draw(read):
                return renderer.frame(view,perspective(82 if inside else 36,w/h,min(.03,height*.005),max(200,20*height)),
                                      sky,look,(w,h),ss=1,read=read,time=t,vfx=layers)
            if not win.present(draw,visible)[0]:
                raise RuntimeError("VFX確認窓に表示できません")
            frames+=1
        if scene:
            return dict(frames=frames,cache_bytes=cache,broken=int(stage.damage.structure.broken.sum()))
        return dict(frames=frames, cache_bytes=cache,
                    particle_backend="cuda" if clip.backend=="cuda" else "cpu",
                    fluid_backend="cuda" if clip.backend=="cuda-fluid" else "cpu")
    finally:
        win.close()
