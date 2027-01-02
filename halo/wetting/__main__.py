# Copyright (c) 2027 Lida
"""同じ実時間入力を固定刻みで解く。GUI・数値試験・動画・コマ別保存。"""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from .cache import Recorder,Replay
from .runtime import panel,MATERIALS


def acceleration(angle):
    a = np.radians(angle)
    return (0.,-9.81*np.sin(a),-9.81*np.cos(a))


def run(args):
    from .view import View
    from ..film.video import write
    from . import gpu
    from .calibrate import fit
    if getattr(args,"wet_device",None): gpu.configure(args.wet_device)
    report = (fit(args.measured,args.measurements,base=MATERIALS.get(args.measured))
              if getattr(args,"measured",None) else None)
    material = report.law if report else args.material
    with ExitStack() as stack:
        replay = stack.enter_context(Replay(args.replay)) if args.replay else None
        from .driven import Driven
        scene = (Driven(replay,material,args.quality) if args.resim else
                 replay or panel(material,args.quality,args.count,args.seed))
        fps = replay.fps if replay else args.fps
        count = replay.count if replay else round(fps*args.seconds)
        credit = replay.credit if replay else None
        if args.gui:
            from .desk import open_desk
            return open_desk(args,scene)
        if args.movie:
            view = View(scene.tri,(args.size,)*2,detail=args.quality=="bake")
        recorder = stack.enter_context(Recorder(args.bake,fps,credit,compression=args.codec)) if args.bake else None
        stats = []
        def frames():
            for i in range(count):
                t = perf_counter()
                frame = replay[i] if replay and not args.resim else scene.advance((1./fps if i else 0.),
                    source=args.feed*1.e-6,acceleration=acceleration(args.tilt))
                m = perf_counter()
                if recorder: recorder.append(frame,scene.tri)
                image = view.draw(frame,args.yaw) if args.movie else None
                stats.append([(m-t)*1000,(perf_counter()-t)*1000])
                yield image
        if args.movie:
            write(args.movie,frames(),args.play_fps or (30 if fps>240 else fps),new=True)
        else:
            for _ in frames(): pass
        rows = np.array(stats[1:] or stats)
        info = dict(frames=count,fps=fps,credit=credit,quality=args.quality,
                    load_or_step_ms=np.percentile(rows[:,0],[50,95]).tolist(),
                    total_before_encode_ms=np.percentile(rows[:,1],[50,95]).tolist())
        if recorder: info.update(codec=recorder.compression)
        if args.resim: scene = scene.surface
        if not replay or args.resim:
            info.update(merged=scene.merged,hz=scene.hz,film_mg=scene.film.sum()*1e6,
                        water_mg=scene.mass.sum()*1e6,error_kg=scene.mass.sum()+scene.film.sum()-scene.feed-scene.initial)
            info["wet_device"] = gpu.status()
            if report: info["calibration"] = report.as_dict()
        print(json.dumps(info,ensure_ascii=False,indent=2))


def main():
    p = argparse.ArgumentParser(description="共通の濡れと界面。指定なしは操作画面")
    materials = p.add_mutually_exclusive_group()
    materials.add_argument("--material",choices=tuple(MATERIALS),default="skin")
    materials.add_argument("--measured",help="実測の材質ID。例 glass, skin_wet, ito")
    p.add_argument("--measurements",type=Path,help="実測CSVを差し替える")
    p.add_argument("--wet-device",choices=("auto","cpu","gpu"),help="薄膜移動の計算先")
    p.add_argument("--tilt",type=float,help="重力方向の傾き °")
    p.add_argument("--yaw",type=float,default=0.)
    p.add_argument("--count",type=int,default=48)
    p.add_argument("--feed",type=float,default=0.,help="発生点あたり mg/s")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--quality",choices=("live","bake"),default="live")
    p.add_argument("--fps",type=int,default=30)
    p.add_argument("--play-fps",type=int,choices=(12,24,25,30,48,50,60,120),help="再生だけを減速・加速")
    p.add_argument("--seconds",type=float,default=3.)
    p.add_argument("--size",type=int,default=640)
    p.add_argument("--gui",action="store_true")
    p.add_argument("--benchmark",action="store_true")
    p.add_argument("--bake",type=Path,help="新規 .hwc ファイル")
    p.add_argument("--replay",type=Path)
    p.add_argument("--resim",action="store_true",help="記録から肌の姿勢を読み、付着滴と膜を再計算")
    p.add_argument("--movie",type=Path)
    p.add_argument("--codec",choices=("auto","raw","zip","lz4"),default="auto")
    args = p.parse_args()
    if args.resim and not args.replay: p.error("--resim には --replay が必要です")
    if args.tilt is None: args.tilt = 0. if args.resim else 52.
    if not (1<=args.count<=4096 and 1<=args.fps<=240 and 0<args.seconds<=600
            and 1<=round(args.seconds*args.fps)<=100000 and 256<=args.size<=2160 and args.size%2==0
            and -180<=args.tilt<=180 and 0<=args.feed<=100 and args.seed>=0 and np.isfinite(args.yaw)):
        p.error("個数、時間、解像度、角度または供給量を確認してください")
    if args.gui and (args.bake or args.movie or args.benchmark): p.error("書き出し・計測時は --gui を外してください")
    if not (args.movie or args.benchmark or args.bake): args.gui = True
    if args.measured or args.measurements:
        from .calibrate import names
        try: labels = names(args.measurements)
        except (ValueError,OSError) as exc: p.error(str(exc))
        if args.measured and args.measured not in labels: p.error("材質IDは "+", ".join(labels))
        if args.replay and not args.resim: p.error("記録の材質を変更するには --resim が必要です")
    run(args)


if __name__=="__main__": main()
