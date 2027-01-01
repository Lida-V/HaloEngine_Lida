# Copyright (c) 2026 Lida
"""MP25・26。補正で動かしてはいけない区間。物を持つ手、机やひざに突いた手、座面に載った布。

どれも、動きを解いた側が p.report に残した記録から読む（運搬・会話・日常動作）。記録の無い動きでは、何も止めない。
"""
import numpy as np


def _daily(p):
    """日常動作の、カットごとの支えの記録"""
    rows = [q.get("daily") for q in p.report.get("shots",[]) if isinstance(q,dict)]
    return rows if rows and all(isinstance(q,dict) for q in rows) else []


def _join(p,rows,read):
    x = np.concatenate([np.asarray(read(q),float).reshape(-1) for q in rows]) if rows else np.zeros(0)
    return x if len(x)==p.F else np.zeros(p.F)


def hands(p):
    """→ {"L": (F,) 真偽, "R": …}。手が物・家具・ひざに付いている、または付きに行く途中のコマ"""
    out = {sd:np.zeros(p.F,bool) for sd in "LR"}
    g = p.report.get("grasp")
    if g and hasattr(p,"daily"):        # 運搬は restore.Work が同じ記録を読む。日常動作は両手のことがある
        e = g["events"]
        for sd in (g.get("hands") or {g["side"]:None}):
            out[sd][max(0,e["手を伸ばす"]):e["手を戻す"]+1] = True
    for sd in "LR":
        out[sd] |= _join(p,_daily(p),lambda q,sd=sd:np.asarray(q["手の点"][sd]).reshape(-1,4)[:,3])>1e-6
    return out


def seated(p):
    """(F,) 真偽。座面か背もたれに体を預けているコマ。布は座面に合わせて置いてあるので動かさない"""
    rows = _daily(p)
    return (_join(p,rows,lambda q:q["座面の効き"])>1e-6)|(_join(p,rows,lambda q:q["背の効き"])>1e-6)


class Room:
    """日常動作の見張り。直した腕・手・脚・袖が、新しく家具へ入ったコマを返す。数え方は halo/daily/check.py の furniture と同じ"""
    def __init__(self,s,p):
        from ..daily import check
        check.furniture(s,p,step=max(1,p.F))        # 手足の点の一覧（s._daily_limb）を作らせる
        self.limb,self.solids,self.most = s._daily_limb,check.solids(s),check.INTO

    def depth(self,x,p,frames):
        """{(コマ, 骨): (深さ mm, 家具)}。x は Fixer"""
        state,out = x.state(p),{}
        start = {q.part.name:a for q,a in zip(x.r.surfaces,x.r.offset)}
        for f in frames:
            v = state.vertices(f)
            for sf,groups in self.limb:
                if sf.part.name not in start:
                    continue
                for n,ids in groups.items():
                    y = v[start[sf.part.name]+ids]
                    lo,hi = y.min(0),y.max(0)
                    for key,normal,at,a,b in self.solids:
                        if (lo>b).any() or (hi<a).any():
                            continue
                        deep = float((at-y@normal.T).min(1).max())*1000
                        if deep>out.get((f,n),(.5,))[0]:
                            out[f,n] = deep,key
        return out

    def __call__(self,x,p,q):
        """案 q が p より深く家具へ入るコマ。→ (理由 または None, コマの印)"""
        a,b = x.state(p).fill().path,x.state(q).fill().path
        frames = [f for f in range(q.F) if a[f] is not b[f]]
        old,now = self.depth(x,p,frames),self.depth(x,q,frames)
        bad = {k:v for k,v in now.items() if v[0]>max(self.most,old.get(k,(0.,))[0]+.5)}
        mark = np.zeros(q.F,bool)
        if not bad:
            return None,mark
        mark[[f for f,_ in bad]] = True
        (f,n),(deep,key) = max(bad.items(),key=lambda u:u[1][0])
        return f"{n} が {f}コマで {key} へ {deep:.0f}mm 入る",mark
