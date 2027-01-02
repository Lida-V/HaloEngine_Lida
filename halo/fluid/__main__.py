import argparse
import json
from pathlib import Path

import numpy as np
from . import River, bake
from .bake import example, worker


def render(river, out, fps, preset, sheet):
    from .. import film, spec
    from ..core.render import Renderer, orbit, perspective
    from PIL import Image
    cfg = spec.normalize({"name":"River"})
    sky = dict(cfg["world"]["sky"],clouds=0.,stars=0.,sun_yaw=-45.)
    center = np.array([0.,0.,river.scene["level"]])
    center[:2] = np.mean([river.scene["hi"],river.scene["lo"]],axis=0)[:2]
    size = np.subtract(river.scene["hi"],river.scene["lo"])
    span = min(size[:2])
    r = Renderer()
    ground = river.ground()

    def draw(t,yaw,mode,wh):
        r.clear()
        r.add(ground,skip_weld=True)
        for part in river.parts(t,show_body=True):
            r.add(part,skip_weld=True)
        return r.frame(orbit(center,yaw,44,span*(.96 if wh[0]==960 else .94))[1],perspective(37,wh[0]/wh[1]),
                       sky,dict(cfg["look"],preset=mode,bloom=0.),wh,ss=1,
                       head=center,focus=center,radius=span,time=t,vignette=0.)

    duration = river.last/river.hz
    if sheet:
        rows = [np.hstack([draw(duration*.38,yaw,m,(320,240)) for yaw in (0,42,90,180)])
                for m in (preset,"clay")]
        Image.fromarray(np.vstack(rows)).save(out)
    else:
        film.write(out,(draw(i/fps,60,preset,(960,540)) for i in range(round(duration*fps))),fps,new=True)


def main():
    parser = argparse.ArgumentParser(description="河川FLIPの計算と再生")
    parser.add_argument("action",choices=["doctor","desk","export","check","demo","bake","audit","sheet","movie"])
    parser.add_argument("folder",nargs="?",type=Path)
    parser.add_argument("--coarse",action="store_true")
    parser.add_argument("--hz",type=int,default=24)
    parser.add_argument("--fps",type=int,default=24,choices=(24,30,60))
    parser.add_argument("--look",default="real",choices=("real","toon","clay"))
    parser.add_argument("--out",type=Path)
    a = parser.parse_args()
    if a.action=="doctor":
        from .diagnostic import probe
        print(json.dumps(probe(a.folder),ensure_ascii=False,indent=2))
        return
    if a.action=="desk":
        from .desk import main as desk
        return desk()
    if a.action=="check":
        return worker("check")
    if a.folder is None:
        parser.error("保存先を指定してください")
    if a.action=="demo":
        example(a.folder,not a.coarse,a.hz)
    if a.action in ("demo","bake"):
        return bake(a.folder)
    river = River(a.folder)
    if a.action=="export":
        from .delivery import export
        if a.out is None:
            parser.error("--out 新規フォルダを指定してください")
        return print(export(river,a.out).folder)
    if a.action=="audit":
        rows = []
        stock = []
        for i in range(river.last+1):
            d = river.frame(i)
            if "balance" in d:
                stock.append(int(d["particles"])/int(d["balance"][0]))
            rows.append([int(d["particles"]),len(d["T"]),*np.bincount(d["K"],minlength=3).tolist()])
        print(json.dumps(dict(frames=len(rows),seconds=river.info["seconds"],
                              stock_ratio=[min(stock),max(stock)] if stock else None,
                              fields=["coarse","faces","spray","foam","bubbles"],
                              low=np.min(rows,0).tolist(),high=np.max(rows,0).tolist())))
    else:
        sheet = a.action=="sheet"
        out = a.out or a.folder/("sheet.png" if sheet else "movie.mp4")
        if out.exists():
            raise FileExistsError(out)
        render(river,out,a.fps,a.look,sheet)


if __name__=="__main__":
    main()
