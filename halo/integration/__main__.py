"""EI15 統合見本の実行環境を機能ごとに検査。"""
import argparse
import json
import platform
import shutil
import sys
from .runtime import ROOT, host, verify


def check(gpu=False):
    result = dict(target=host(),python=platform.python_version(),checks={})
    checks = result["checks"]
    def probe(name,fn):
        try:
            checks[name] = dict(checked=True,ok=True,detail=fn())
        except Exception as exc:
            checks[name] = dict(checked=True,ok=False,error=f"{type(exc).__name__} {exc}")

    result["environment"] = ("wsl" if sys.platform=="linux" and "microsoft" in platform.release().lower()
                             else sys.platform)
    result["device_audio"] = {"checked":False}
    result["distribution_reviewed"] = False

    def files():
        m=verify()
        return {"files":len(m["files"]),"mode":"package"} if m else {"mode":"development"}
    probe("integrity",files)
    if not checks["integrity"]["ok"]:
        result["ok"]=False
        return result

    def rigid():
        from ..physics import RigidWorld
        w=RigidWorld.from_spec({})
        w.add_sphere(.1,pos=[0,0,1])
        w.step()
        return "halo"
    def native():
        from ..physics.rapier import VERSION,RapierWorld
        with RapierWorld() as w:
            b=w.add_sphere(.1,pos=[0,0,1])
            w.step()
            if not 0<b.pos[2]<1:
                raise RuntimeError("自由落下を確認できません")
        return VERSION
    def particles():
        from ..vfx.sim import Simulation
        d=json.loads((ROOT/"projects/ei_storm/fire.json").read_bytes())
        events=Simulation(d).seek(1.8).cascade.log
        if [e["count"] for e in events]!=[12,1]:
            raise RuntimeError("火花と煙の発生数が不一致")
        return [e["tick"] for e in events]
    def air():
        from .clouds import transmission
        v=transmission(dict(layers=[dict(base=10,height=2,density=.3,coverage=1)]),
                       [0,0,0],[0,0,1],lambda p:1.)
        if abs(v-.548811636)>1e-6:
            raise RuntimeError("均一層の透過率が不一致")
        return v
    def synth():
        from .storm import SR, Synth, load
        import numpy as np
        a=Synth(load(ROOT,design={"device":"cpu"}),ROOT).render(
            dict(kind="hit",t=0,material="stone",size=.43,gain=.25))
        if not np.isfinite(a).all() or not np.any(a):
            raise RuntimeError("打音の生成に失敗")
        return {"sample_rate":SR,"device_checked":False}
    def render():
        from ..core.render import Renderer
        from PIL import Image
        Renderer()
        return "Direct3D 11"
    for name,fn in [("halo",rigid),("rapier",native),("particles",particles),("cloud_cpu",air),("audio_cpu",synth)]:
        probe(name,fn)
    if sys.platform=="win32" and gpu:
        probe("render",render)
    else:
        checks["render"]=dict(checked=False,reason="--gpu で検査" if sys.platform=="win32" else "描画はWindows専用")
    checks["movie_tools"]={n:bool(shutil.which(n)) for n in ("ffmpeg","ffprobe")}
    required=["halo","rapier","particles","cloud_cpu","audio_cpu"]+(["render"] if gpu else [])
    result["ok"]=all(checks[k].get("ok",False) for k in required)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu",action="store_true",help="Windowsの描画器も起動する")
    args=parser.parse_args()
    report=check(args.gpu)
    print(json.dumps(report,ensure_ascii=False,indent=2))
    sys.exit(0 if report["ok"] else 1)
