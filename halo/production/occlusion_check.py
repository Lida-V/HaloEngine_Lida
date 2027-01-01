"""同じ撮影位置で、遮蔽物の有無と左右を入れ替える対照試験。"""
from copy import copy
import numpy as np
from PIL import Image,ImageDraw
from .. import spec
from ..core.replay import Replay
from ..core.geom import Material,Part
from ..core.render import Renderer,orbit,perspective
from . import visual,eye_visibility
from .execute import save


def render(source,out):
    mesh = Replay(source)
    original = mesh.vertices(0)
    eyes = {s:original["L1 | Iris."+s].mean(0) for s in "RL"}
    focus = np.mean(list(eyes.values()),axis=0)
    sky = dict(spec.normalize({})["world"]["sky"],top="#d2dfe9",horizon="#ecf1f6",clouds=0.,stars=0.)
    look = dict(spec.normalize({})["look"],preset="toon")
    engine = Renderer()
    size = (360,360)
    images = Image.new("RGB",(4*360,3*360),"white")
    rows = []
    for col,hidden in enumerate(("","R","L","RL")):
        m = copy(mesh)
        m.parts = mesh.parts.copy()
        points = original.copy()
        engine.clear()
        for s in hidden:
            k = "screen."+s
            v = eyes[s]+np.array([[-1,0,-1],[1,0,-1],[1,0,1],[-1,0,1]])*.021-[0,.115,0]
            m.parts[k] = Part(k,v,np.array([[0,1,2],[0,2,3]]),[Material(k,(.045,.17,.26),"flat")])
            points[k] = v
        for k,v in points.items():
            engine.add(m.parts[k],V=v)
        tree = eye_visibility.occluders(m,points)
        for i,d in enumerate((1.25,3.4,7.)):
            _,view = orbit(focus,0,0,d)
            def sample(fov):
                frame = engine.frame(view,perspective(fov,1),sky,look,size,head=focus,vignette=0.)
                rgb = np.asarray(frame)[:,:,:3].copy()
                cam = dict(camera=dict(size=size,views=[[view,fov]]))
                row,_ = visual.read_pose(rgb,m,0,cam,vertices=points,tree=tree)
                return row["pose"],rgb
            wide,_ = sample(24.)
            close,rgb = sample(np.rad2deg(2*np.arctan(.26/d)))
            result = eye_visibility.paired(wide,close)
            expect = [s for s in "RL" if s not in hidden]
            rows.append(dict(dist=d,covered=hidden,expected=expect,wide=wide,close=close,result=result,
                             correct=expect==result["eyes"]))
            tile = Image.fromarray(rgb)
            ImageDraw.Draw(tile).text((8,8),f'{d} m / covered {hidden or "-"} / seen {"".join(result["eyes"]) or "-"}',fill="#183a4c")
            images.paste(tile,(col*360,i*360))
    images.save(out/"occlusion.png")
    save(out/"occlusion.json",rows)
    return rows
