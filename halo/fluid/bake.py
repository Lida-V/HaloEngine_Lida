"""河川の入力と独立した CUDA 計算。世界 m、秒、Z上。"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def prepare(folder, scene, height, collider=None):
    """height(x,y) は配列対応。collider(t) は世界座標の頂点と固定三角形。"""
    folder = Path(folder)
    hz, last = scene["hz"], scene["last"]
    lo, hi = np.array(scene["lo"]), np.array(scene["hi"])
    cell = scene["cell"] / 2
    if hz not in (24, 30, 60, 120) or scene["first"] != 0 or last < 1 or cell <= 0:
        raise ValueError("時間または格子間隔")
    if np.any(hi-lo < 16*cell) or np.prod((hi-lo)/cell) > 500_000_000:
        raise ValueError("格子範囲")
    fine = scene.get("fine")
    if fine and (collider is None or not 0 < fine["cell"] < 2*cell or
                 np.any(np.array(fine["lo"]) < lo) or np.any(np.array(fine["hi"]) > hi)
                 or np.any(np.subtract(fine["hi"], fine["lo"]) < 8*fine["cell"])):
        raise ValueError("局所領域と移動物を確認してください")
    corner = lo[:2] - 6*cell
    x,y = np.meshgrid(*(np.arange(a,b+7*cell,cell) for a,b in zip(corner,hi)), indexing="ij")
    H = np.asarray(height(x,y), np.float32)
    if H.shape != x.shape or not np.isfinite(H).all() or H.min() >= scene["level"]:
        raise ValueError("河床を確認してください")
    folder.mkdir(parents=True, exist_ok=False)
    np.savez(folder/"ground.npz", H=H, corner=corner, cell=cell)
    if collider:
        frames = []
        for i in range(last+1):
            v,t = collider(i/hz)
            v,t = np.array(v,np.float32),np.array(t,np.int32)
            if (v.ndim != 2 or v.shape[1] != 3 or not np.isfinite(v).all()
                    or t.ndim != 2 or t.shape[1] != 3 or t.min()<0 or t.max()>=len(v)):
                raise ValueError("衝突面")
            if frames and (not np.array_equal(t,faces) or v.shape != frames[0].shape):
                raise ValueError("衝突面の接続が変わっています")
            frames.append(v)
            faces = t
        np.savez(folder/"animal.npz", first=0, v=frames, t=faces)
    (folder/"scene.json").write_text(json.dumps(scene,indent=2,allow_nan=False),encoding="utf8")


def example(folder, fine=True, hz=24):
    from scipy.spatial import ConvexHull
    scene = dict(lo=[-1.6,-2.4,-.1], hi=[1.6,2.4,1.5], cell=.05, first=0,
                 last=hz, hz=hz, warm_seconds=1, speed=1.65, level=.38, drop=.008)
    if fine:
        scene["fine"] = dict(lo=[-1.,-1.4,-.1],hi=[1.,1.4,1.5],cell=.025)

    def bed(x,y):
        h = .01*y+.014*np.sin(11*x+4*y)*np.sin(8*y)+.7*(abs(x)/1.6)**6
        for a,b,r in [(-.72,.65,.46),(.77,-.66,.37),(.55,1.6,.28),(-.92,-1.3,.3)]:
            h += .74*np.sqrt(np.maximum(0,1-((x-a)**2+(y-b)**2)/r**2))
        return h

    i = np.arange(512)+.5
    z = i/256-1
    r = np.sqrt(1-z*z)
    v = np.stack([r*np.cos(i*2.4), r*np.sin(i*2.4),z],1)
    hull = ConvexHull(v)
    t = hull.simplices.copy()
    a,b,c = v[t].transpose(1,0,2)
    rev = (np.cross(b-a,c-a)*a).sum(1)<0
    t[rev] = t[rev,::-1]

    def body(s):
        return v*.26+[-.38+.76*s, .45-.9*s, .79-.62*np.sin(np.pi*s)**2], t

    prepare(folder,scene,bed,body)


def worker(script,*args):
    env = dict(os.environ, PYTHONUTF8="1")
    packages = ROOT/"work/R10flip"/("packages" if sys.platform=="win32" else sys.platform)
    if packages.is_dir():
        env["PYTHONPATH"] = str(packages)+os.pathsep+env.get("PYTHONPATH","")
    env.setdefault("WARP_CACHE_PATH", str(Path(tempfile.gettempdir())/"halo-warp"))
    subprocess.run([sys.executable, HERE/"river"/(script+".py"), *args],
                   cwd=ROOT,env=env,check=True)


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def inputs(folder):
    return {p.name:digest(p) for p in [folder/"scene.json",folder/"ground.npz",folder/"animal.npz"] if p.exists()}


def budget(folder, scene):
    # 全域と局所は直列。上流の目安 + 密格子に対する余裕。確保量の保証ではない。
    peak = 0.
    for box in [scene]+([scene["fine"]] if scene.get("fine") else []):
        lo,hi = np.array(box["lo"]),np.array(box["hi"])
        dx = box["cell"]
        cells = np.prod((hi-lo)/dx)
        if not np.isfinite(cells) or dx<=0 or np.any(hi<=lo) or cells>100_000_000:
            raise ValueError("格子数または領域を確認してください")
        with np.load(folder/"ground.npz") as g:
            h,corner,step = g["H"],g["corner"],float(g["cell"])
            x,y = [a+step*np.arange(n) for a,n in zip(corner,h.shape)]
            sel = np.ix_((x>=lo[0])&(x<hi[0]),(y>=lo[1])&(y<hi[1]))
            level = scene["level"]+scene.get("drop",0.)*(y[sel[1]]-scene["lo"][1])
            volume = np.maximum(0.,level-np.maximum(h[sel],lo[2])).sum()*step**2
        peak = max(peak,volume*8/dx**3*200+cells*300)
    print(f"GPU 概算 {peak/1e9:.2f} GB + 余裕 2 GB",flush=True)
    if shutil.which("nvidia-smi"):
        result = subprocess.run(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"],
                                capture_output=True,text=True,timeout=10)
        if result.returncode==0 and result.stdout.splitlines() and not os.getenv("CUDA_VISIBLE_DEVICES"):
            free = result.stdout.splitlines()[0].strip()
            if free.isdigit() and int(free)*2**20 < peak+2e9:
                raise MemoryError("格子間隔を広げるか対象範囲を縮小してください")


def bake(folder):
    folder = Path(folder).resolve()
    scene = json.loads((folder/"scene.json").read_text(encoding="utf8"))
    if scene["first"] != 0 or scene["last"] < 1 or scene["hz"] not in (24,30,60,120):
        raise ValueError("河川の時間設定")
    budget(folder,scene)
    before = inputs(folder)
    files = sorted((HERE/"river").glob("*.py"))+[Path(__file__)]
    key = {p.name:digest(p) for p in files}
    water = folder/"water"
    water.mkdir(exist_ok=True)
    stages = [("river",["w"],["white=0.8"])]
    if scene.get("fine"):
        stages[0][1].append("box")
        stages.extend([("finebox",["fine"],["warm=8","white=0.8"]),("join",["j"],["fade=0"])])
    manifest = folder/"bake.json"
    if manifest.exists():
        raise FileExistsError("保存済み。別のカット名を指定してください")
    start = time.monotonic()
    for script,names,args in stages:
        marker = water/(script+".json")
        state = dict(inputs=before,code=key,options=args)
        paths = [water/f"{n}_{i:04}.npz" for n in names for i in range(scene["last"]+1)]
        if marker.exists():
            old = json.loads(marker.read_text())
            if old["state"] != state or any(digest(p)!=old["hash"][p.name] for p in paths):
                raise ValueError("前段の入力・版・出力が変化。新しいカットで計算してください")
            hashes = old["hash"]
            continue
        if shutil.disk_usage(folder).free < 2**30:
            raise OSError("空き容量不足")
        worker(script,folder,*args)
        hashes = {p.name:digest(p) for p in paths}
        if not hashes or inputs(folder)!=before:
            raise ValueError("計算中に入力が変化")
        marker.write_text(json.dumps(dict(state=state,hash=hashes)))
    report = dict(version=1,inputs=before,frames=hashes,prefix=names[0],seconds=time.monotonic()-start)
    tmp = folder/"bake.tmp"
    tmp.write_text(json.dumps(report,indent=2))
    tmp.replace(manifest)
    print("baked",len(hashes),report["seconds"])
