"""候補の頂点移動で新たな自己交差が出たら、その案を外して探索を続ける。"""
from copy import copy
import numpy as np
from ..production import arc_scan
from ..core.glb import Glb


class Curves:
    def __init__(self,source,mesh,arcs):
        self.mesh = mesh
        self.arcs = {x["frame"]:x for x in arcs["intervals"]}
        self.n = arcs["summary"]["divisions"]
        g = Glb(source)
        anim, = g.j["animations"]
        skin, = g.j["skins"]
        joints = skin["joints"]
        nodes = g.j["nodes"]
        parents = {c:i for i,j in enumerate(joints) for c in nodes[j].get("children",[])}
        self.parent = [parents.get(j,-1) for j in joints]
        self.inv = g.acc(skin["inverseBindMatrices"]).reshape(-1,4,4).transpose(0,2,1).astype(float)
        tracks = {}
        for ch in anim["channels"]:
            s = anim["samplers"][ch["sampler"]]
            if s.get("interpolation","LINEAR")!="LINEAR":
                raise ValueError("曲線の補間が非対応です")
            key = ch["target"]["path"]
            if key!="weights":
                tracks[ch["target"]["node"],key] = g.acc(s["output"]).reshape(mesh.frames,-1)
        self.tr = np.stack([tracks.get((j,"translation"),np.tile(nodes[j]["translation"],(mesh.frames,1)))
                            for j in joints],1).astype(float)
        self.qu = np.stack([tracks[j,"rotation"] for j in joints],1)

    def check(self,k,f):
        m = copy(self.mesh)
        p = m.parts[k]
        m.parts = {k:p}
        probe = arc_scan.Scanner(p.T,np.zeros(len(p.T),int),1,*m.skin[k],self.inv[:,:3],self_pairs=True)
        tests = []
        for i in (f-1,f):
            if i not in self.arcs:
                continue
            ref = next((x for x in self.arcs[i]["pairs"] if x["parts"]==[k,k]),{})
            speed,mat = arc_scan.matrices(self.parent,self.inv,self.tr[i],self.tr[i+1],self.qu[i],self.qu[i+1],self.n)
            tests.append((i,speed,mat,arc_scan.morph(m,i),arc_scan.morph(m,i+1),
                          np.array([ref.get(j,0) for j in ("coarse","inner","unresolved")])))
        def compare(value):
            rows = []
            for i,speed,mat,a,b,counts in tests:
                s = probe.interval(speed,mat,a+value if i==f else a,b if i==f else b+value,3)[0][0,0]
                rows.append((s[2:5]-counts).tolist())
            return rows
        return compare,probe.close
