# Copyright (c) 2027 Lida
"""試写用。指定した部品だけ腕・手との重なりを測り、必要なら布側をよける。"""
import numpy as np
from ..core.geom import Tree
from ..softbody.contact import clip, protect


def rules(settings,surfaces,skin):
    if settings is None:
        return {}
    if not isinstance(settings,dict):
        raise ValueError("衣装の接触設定は部品名ごとの辞書です")
    result = {}
    for name,row in settings.items():
        if name not in surfaces or name==skin:
            raise ValueError(f"衣装部品が見つかりません {name}")
        if not isinstance(row,dict) or row.keys()-{"mode","allow_mm","max_mm","follow"}:
            raise ValueError(f"衣装の接触設定を確認してください {name}")
        mode = row.get("mode","check")
        if mode not in ("off","check","avoid"):
            raise ValueError("衣装の接触は off、check、avoid から選びます")
        def number(key,default,high):
            x = row.get(key,default)
            if type(x) not in (int,float) or not 0.<=x<=high:
                raise ValueError(f"{name} の {key} は 0〜{high} です")
            return float(x)
        result[name] = dict(mode=mode,allow_mm=number("allow_mm",1.,20.),
                            max_mm=number("max_mm",3.,10.),follow=number("follow",1.,1.))
    return result


class Arms:
    def __init__(self, skin, sources):
        chosen = np.zeros(len(skin.rest),bool)
        for ids,_ in sources.values():
            chosen[ids] = True
        tri = skin.faces[chosen[skin.faces].all(1)]
        if not len(tri):
            raise ValueError("衣装との接触を測れる腕の面がありません")
        self.ids,self.faces = np.unique(tri.ravel(),return_inverse=True)
        self.faces = self.faces.reshape(-1,3)

    def pose(self,x):
        pts = x[self.ids]
        self.lo,self.hi = pts.min(0)-.024,pts.max(0)+.024
        self.tree = Tree(pts,self.faces)

    def inside(self,points):
        """腕の近くにある布の点を調べる。開いた境界の横をかすめる候補は数えない。"""
        use = np.flatnonzero(((points>=self.lo)&(points<=self.hi)).all(1))
        if not len(use):
            return use,np.empty(0),np.empty((0,3))
        y = points[use]
        near,face = self.tree.near(y)
        n = self.tree.normal(np.maximum(face,0))
        d = near-y
        depth = (d*n).sum(1)
        dist = np.linalg.norm(d,axis=1)
        hit = (face>=0)&(dist<.024)&(depth>0.)&(depth>=.75*dist)
        return use[hit],depth[hit],n[hit]


def adjust(arms,points,faces,delta,rule):
    """既存の肌追従後の布だけに追加する補正。腕・髪・羽に力を戻さない。"""
    start = points+delta
    ids,d,n = arms.inside(start)
    allowed = rule["allow_mm"]*.001
    cap = rule["max_mm"]*.001
    extra = np.zeros_like(delta)
    active = d>allowed
    if rule["mode"]=="avoid" and active.any() and cap>0.:
        # 近い面の頂点に少し共有し、押し跡の縁だけが尖らないようにする。
        extra[ids] = np.maximum(d-allowed,0.)[:,None]*n
        extra = clip(extra,cap)
        use = faces[(extra[faces]!=0.).any((1,2))]
        avg = np.zeros_like(extra)
        if len(use):
            np.add.at(avg,use.ravel(),np.repeat(extra[use].mean(1),3,axis=0))
            avg /= np.maximum(np.bincount(use.ravel(),minlength=len(avg)),1)[:,None]
            avg[ids[active]] = 0.
            extra += .4*avg
        protect(start,faces,extra,np.full(len(points),cap))
        delta += extra
        left = arms.inside(points+delta)[1].max(initial=0.)
        left = max(left,(d-np.linalg.norm(extra[ids],axis=1)).max(initial=0.))
    else:
        left = d.max(initial=0.)
    return dict(before_mm=float(d.max(initial=0.)*1000),after_mm=float(left*1000),
                correction_mm=float(np.linalg.norm(extra,axis=1).max(initial=0.)*1000),
                over_mm=float(max(0.,left-allowed)*1000))
