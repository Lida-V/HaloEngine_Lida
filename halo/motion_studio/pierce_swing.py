# Copyright (c) 2026 Lida
"""MP25。腕を直した後の、髪と布の揺れの解き直し。

揺れは、腕に当たる・押されることがある。補正で腕を動かしたら、同じ計算を直す前と後の体で1回ずつ解き、その差だけを今の揺れへ足す。
差だけを使うので、踊りや運搬のように揺れを弱めて使っている動きでも、弱め方が変わらない。体の骨は1つも変えない。
"""
from copy import copy
import numpy as np
from ..core.coords import m_to_mm
from ..move import retake
from ..move.tools import exp,log,mv

STILL_DEG = .02         # 体に固く付いたままの列とみなす差
SAME_DEG = .05          # 解き直しても変わらないとみなす差
GAINS = (1.,.5,.25)     # 貫通が戻るときに試す、差の割合


def rows(s,p):
    """この動きで実際に揺れている列"""
    rig,out = s.rig,[]
    for c in retake.chains(s.base):
        ids = [rig.i[b] for b in c["bones"]]
        D = np.stack([p.D[rig.p[i]].swapaxes(-1,-2)@p.D[i] for i in ids])
        if np.degrees(np.linalg.norm(log(D),axis=-1)).max()>STILL_DEG:
            out.append(c)
    return out


def local(s,p,use):
    return {b:p.D[s.rig.p[s.rig.i[b]]].swapaxes(-1,-2)@p.D[s.rig.i[b]] for c in use for b in c["bones"]}


def rigid(s,p,use):
    """揺れる骨を、体に固く付いた形へ戻した動き"""
    q = copy(p)
    q.D,q.P,q.w = p.D.copy(),p.P.copy(),dict(p.w)
    r = s.rig
    for c in use:
        for b in c["bones"]:
            i = r.i[b]
            j = r.p[i]
            q.D[i] = q.D[j]
            q.P[i] = q.P[j]+mv(q.D[j],r.H[i]-r.H[j])
    return q


def redo(s,before,after):
    """→ ({骨: 回転の差 (F,3)}, 使った列, 理由)。差が無ければ空と、その理由"""
    use = rows(s,before)
    if not use:
        return {},use,"揺れを使っていない動き"
    if "dance_swing" in before.report:
        return {},use,"踊りの揺れは腕を横へ開いた体で解くので、腕を直しても変わらない"
    a,b = (local(s,retake.secondary(s,rigid(s,p,use))[0],use) for p in (before,after))
    turn = {k:log(a[k].swapaxes(-1,-2)@b[k]) for k in a}
    # 今の揺れが、解いたままよりどれだけ弱いか。列の種類ごとに求める
    now = local(s,before,use)
    for kind in {c["kind"] for c in use}:
        names = [n for c in use if c["kind"]==kind for n in c["bones"]]
        x,y = (np.concatenate([log(u[n]).ravel() for n in names]) for u in (a,now))
        gain = float(np.clip(x@y/max(x@x,1e-12),0,1))
        for n in names:
            turn[n] = turn[n]*gain
    if np.degrees(max(np.linalg.norm(v,axis=1).max() for v in turn.values()))<SAME_DEG:
        return {},use,"解き直しても揺れは変わらない"
    return turn,use,None


def apply(s,p,turn,use,gain,guard):
    """差を gain 倍して足した動き。guard (F,) は守るコマで 0"""
    q = copy(p)
    q.D,q.P,q.w = p.D.copy(),p.P.copy(),dict(p.w)
    r = s.rig
    have = local(s,p,use)
    for c in use:
        for b in c["bones"]:
            i = r.i[b]
            j = r.p[i]
            q.D[i] = q.D[j]@have[b]@exp(turn[b]*gain*guard[:,None])
            q.P[i] = q.P[j]+mv(q.D[j],r.H[i]-r.H[j])
    # 列の先に付いた飾りなど、揺れる骨の子
    swing = {r.i[b] for c in use for b in c["bones"]}
    for i,j in enumerate(r.p):
        if j in swing and i not in swing:
            q.D[i] = q.D[j]@(p.D[j].swapaxes(-1,-2)@p.D[i])
            q.P[i] = q.P[j]+mv(q.D[j],r.H[i]-r.H[j])
            swing.add(i)
    return q


def reach(s,p,q,use):
    """揺れる骨の付け根が動いた最大（mm）と、そのコマ"""
    ids = [s.rig.i[b] for c in use for b in c["bones"]]
    d = np.linalg.norm(q.P[ids]-p.P[ids],axis=2).max(0)*s.scale
    return float(m_to_mm(d.max())),int(d.argmax())
