"""河川のベイク再生。Warp は子プロセスだけで使う。"""
from pathlib import Path
import json
import numpy as np
from .bake import prepare, bake, digest, inputs


class River:
    def __init__(self, folder):
        self.folder = p = Path(folder)
        self.info = json.loads((p/"bake.json").read_text())
        if self.info["version"] != 1 or self.info["inputs"] != inputs(p):
            raise ValueError("河川の入力が変化しています")
        self.scene = json.loads((p/"scene.json").read_text(encoding="utf8"))
        self.hz = self.scene["hz"]
        self.last = self.scene["last"]
        self.body = None
        if (p/"animal.npz").exists():
            with np.load(p/"animal.npz") as a:
                self.body = a["v"],a["t"]

    def frame(self, i):
        if not 0 <= i <= self.last:
            raise IndexError(i)
        name = ("j" if self.scene.get("fine") else "w")+f"_{i:04}.npz"
        p = self.folder/"water"/name
        if digest(p) != self.info["frames"][name]:
            raise ValueError(f"河川の保存破損 {i}")
        with np.load(p) as q:
            d = dict(q)
        v,t = d["P"],d["T"]
        if (v.ndim!=2 or v.shape[1]!=3 or d["V"].shape!=v.shape or
                t.ndim!=2 or t.shape[1]!=3 or t.dtype.kind not in "iu" or
                t.min()<0 or t.max()>=len(v) or not all(np.isfinite(a).all() for a in d.values())
                or d["X"].shape != (len(d["K"]),3) or d["W"].shape != d["X"].shape
                or not np.isin(d["K"],[0,1,2]).all()):
            raise ValueError(f"不正な水面 {i}")
        if "balance" in d:
            b = d["balance"]
            if (b.shape!=(5,) or b.dtype.kind!="i" or b[0]<=0 or np.any(b<0)
                    or int(b[0])+int(b[1])-sum(map(int,b[2:]))!=int(d["particles"])):
                raise ValueError(f"粒子収支の不一致 {i}")
        return d

    def sample(self, seconds):
        # 面の接続を混ぜずに近い時刻から速度で移流
        f = float(np.clip(seconds*self.hz,0,self.last))
        i = round(f)
        data = self.frame(i)
        dt = (f-i)/self.hz
        for k,u in (("P","V"),("X","W")):
            data[k] = data[k]+dt*data[u].astype(np.float32)
        return data

    def ground(self):
        from ..core.geom import make, Material, grid_faces
        with np.load(self.folder/"ground.npz") as g:
            h = g["H"]
            a,b = g["corner"]
            x,y = np.indices(h.shape)*g["cell"]
        return make("river.bed", np.stack([x+a,y+b,h],-1).reshape(-1,3),
                    grid_faces(*h.shape,closed=False,flip=True),
                    [Material("bed",(.22,.19,.15),"world",rough=.87,ink=0)],orient=False)

    def parts(self, seconds, *, show_body=False, foam=True):
        from ..core.geom import make, Material
        q = self.sample(seconds)
        yield make("river.surface",q["P"],q["T"],
                   [Material("river",(.025,.30,.35),"water",rough=.12,ink=0,shadow=False)],orient=False)
        if show_body and self.body is not None:
            v,t = self.body
            f = np.clip(seconds*self.hz,0,self.last)
            j = int(f)
            yield make("river.body",v[j]+(f-j)*(v[min(j+1,self.last)]-v[j]),t,
                       [Material("body",(.87,.19,.035),rough=.27)],orient=False)
        if foam:
            # 安定した粒子IDで間引き、局所の粒子密度を補正
            share = q.get("M",1.)
            ratio = min(1.,24000/max(1,np.broadcast_to(share,q["K"].shape).sum(dtype=float)))
            mask = (q["I"].astype(np.int64)*2654435761 % 4294967296)/4294967296 < ratio*share
            p = q["X"][mask]
            if len(p):
                r = np.choose(q["K"][mask],[.005,.008,.004])[:,None,None]
                unit = np.array([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]])
                tri = np.array([[0,2,4],[2,1,4],[1,3,4],[3,0,4],[2,0,5],[1,2,5],[3,1,5],[0,3,5]])
                yield make("river.white",(p[:,None]+r*unit).reshape(-1,3),
                           (tri+6*np.arange(len(p))[:,None,None]).reshape(-1,3),
                           [Material("white",(.82,.96,1.),ink=0,shadow=False,emit=.28)],orient=False)
