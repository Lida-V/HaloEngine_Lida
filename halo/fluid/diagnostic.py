"""通常の再生環境にWarpを読み込ませず、計算用の子プロセスを調べる。"""
import importlib.util
import json
import os
import platform
import subprocess
import sys
from .bake import ROOT


def probe(folder=None):
    from . import River
    report = dict(system=platform.system(),tk=importlib.util.find_spec("tkinter") is not None,
                  numpy=importlib.util.find_spec("numpy") is not None)
    if folder is not None:
        river = River(folder)
        report["first_triangles"] = len(river.frame(0)["T"])
    env = dict(os.environ,PYTHONUTF8="1")
    local = ROOT/"work/R10flip"/("packages" if sys.platform=="win32" else sys.platform)
    if local.is_dir():
        env["PYTHONPATH"] = str(local)+os.pathsep+env.get("PYTHONPATH","")
    code = """import warp as wp, json
wp.config.quiet = True
wp.init()
print(json.dumps(dict(version=wp.__version__,cuda=[d.name for d in wp.get_cuda_devices()])))
"""
    try:
        result = subprocess.run([sys.executable,"-c",code],cwd=ROOT,env=env,
                                capture_output=True,encoding="utf8",errors="replace",timeout=20)
        if result.returncode:
            report["warp"] = "利用不可。再生のみ。計算には halo/fluid/requirements.txt を参照"
        else:
            report["warp"] = json.loads(result.stdout.strip().splitlines()[-1])
    except (ValueError,IndexError,subprocess.TimeoutExpired,OSError):
        report["warp"] = "初期化を確認できません"
    report["solver_test"] = "python -m halo.fluid check"
    return report
