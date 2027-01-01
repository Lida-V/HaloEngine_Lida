"""肌の一点を押す。静止姿勢の面に沿った距離と、現在の姿勢の法線を使う。"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from ..core.coords import mm_to_m, skel_to_world
from ..core.geom import unit
from .contact import number

# 半径 mm、押し込み mm、応答 Hz。見た目を調整するための初期値。
PRESETS = {"face":(24,3,6), "chest":(53,6,4), "seat":(65,7,4),
           "skin":(35,4,6), "thigh":(54,6,4.5), "upper_arm":(39,5,5)}


def step(t, hz):
    """臨界減衰ばねの単位ステップ応答。押し始めと解放を重ねる。"""
    u = 2*np.pi*hz*max(0.,t)
    return 1.-(1.+u)*np.exp(-u)


def graph(x, faces):
    edges = np.unique(np.sort(np.vstack((faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]])),axis=1),axis=0)
    a,b = edges.T
    half = coo_matrix((np.linalg.norm(x[a]-x[b],axis=1),(a,b)),shape=(len(x),len(x))).tocsr()
    return half.maximum(half.T)


def landmark(stage, area, side):
    """骨の位置から皮膚の表面より少し外に標的を置く。左は人物自身の左。"""
    sign = 1 if side=="L" else -1
    h = stage.scale*stage.base.height
    def bone(name):
        if name not in stage.rig.i:
            raise ValueError(f"骨 {name} がありません。肌の頂点番号で指定してください")
        return skel_to_world(stage.rig.H[stage.rig.i[name]],stage.scale)
    if area=="face":
        return bone("Eye."+side)+h*np.array([sign*.009,-.02,-.017])
    if area in ("thigh","upper_arm"):
        a,b = ("UpperLeg","LowerLeg") if area=="thigh" else ("UpperArm","Forearm")
        return .54*bone(a+"."+side)+.46*bone(b+"."+side)+h*np.array([0,-.065,0])
    if area=="seat":
        return bone("Pelvis")+h*np.array([sign*.05,.095,-.04])
    if area=="chest":
        return bone("UpperChest")+h*np.array([sign*.045,-.12,-.015])
    return bone("Chest")+h*np.array([sign*.03,-.095,-.038])


class Patch:
    """中心と近傍は同じ頂点番号で追跡するので、腕を寄せても胴へ移らない。"""
    def __init__(self, x, faces, edges, center, radius):
        self.center = center
        dist = dijkstra(edges,indices=center,limit=1.65*radius)
        self.ids = np.flatnonzero(dist<1.65*radius)
        r = dist[self.ids]/radius
        self.profile = np.maximum(0,1-r*r)**3
        self.mobility = np.zeros(len(x))
        self.mobility[self.ids] = (1-(r/1.65)**2)**2
        self.faces = faces[(self.mobility[faces]>0).any(axis=1)]
        self.ring = self.faces[(self.faces==center).any(axis=1)]
        if not len(self.ring):
            raise ValueError("押す点が肌の面につながっていません")

    def normal(self, x):
        a,b,c = x[self.ring].transpose(1,0,2)
        n = unit(np.cross(b-a,c-a).sum(0))
        if np.linalg.norm(n)<.99:
            raise ValueError("押す点の法線を決められません")
        return n

    def apply(self, x, delta, depth):
        n = self.normal(x)
        delta[self.ids] -= self.profile[:,None]*(depth*n)
        return n


class Press:
    def __init__(self, stage, skin, edges, spec):
        if not isinstance(spec,dict) or spec.keys()-{
                "area","side","vertex","start","end","radius_mm","depth_mm","hz"}:
            raise ValueError("presses の設定項目が不正です")
        area, side = spec.get("area","skin"),spec.get("side","L")
        if not isinstance(area,str) or area not in PRESETS or side not in ("L","R"):
            raise ValueError("area または side が不正です")
        radius,depth,hz = PRESETS[area]
        self.start = number(spec,"start",0.,0,86400)
        self.end = number(spec,"end",self.start+.5,0,86400)
        if self.end<=self.start:
            raise ValueError("押す時間は start < end としてください")
        self.hz = number(spec,"hz",hz,.5,30)
        self.depth = mm_to_m(number(spec,"depth_mm",depth,0,30))
        radius = mm_to_m(number(spec,"radius_mm",radius,3,180))
        if "vertex" in spec:
            v = spec["vertex"]
            if type(v) is not int or not 0<=v<len(skin.groups):
                raise ValueError("vertex は肌の頂点番号です")
            center = int(skin.groups[v])
        else:
            target = landmark(stage,area,side)
            # 衣装で面を間引いた素体では、頂点配列に孤立点が残る。
            attached = np.flatnonzero(np.diff(edges.indptr))
            if not len(attached):
                raise ValueError("肌の三角形がありません")
            center = int(attached[np.argmin(np.linalg.norm(skin.rest[attached]-target,axis=1))])
        self.patch = Patch(skin.rest,skin.faces,edges,center,radius)
        self.info = dict(spec,area=area,vertex=int(skin.index[center]),vertices=len(self.patch.ids))

    def depth_at(self, t):
        return self.depth*(step(t-self.start,self.hz)-step(t-self.end,self.hz))


def prepare(stage,skin,specs):
    if not isinstance(specs,list) or len(specs)>32:
        raise ValueError("presses は32件以内の配列です")
    if not specs:
        return []
    edges = graph(skin.rest,skin.faces)
    return [Press(stage,skin,edges,s) for s in specs]
