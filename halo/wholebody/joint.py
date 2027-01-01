# Copyright (c) 2026 Lida
"""関節の角度と、靭帯が押し戻す力。角度は、骨の向きの振れ（2つ）と、骨の長い向きのまわりのねじれに分ける。"""
import numpy as np

from halo.move.tools import between, exp, log, smooth

from .skeleton import HINGE, of, skew

STIFF = 90.                      # 可動域を越えた分を押し戻す強さ Nm/rad、体重 60 kg のとき【仮】
SPRING = dict(Spine=40., Chest=55., UpperChest=110., Neck=6., Head=5., Scapula=6., Shoulder=6.)      # 背骨・首・肩甲骨のまわりの、やわらかいばね Nm/rad【仮】
SLACK = dict(Spine=1.2, Chest=1.2, UpperChest=1.5, Neck=.25, Head=.25, Shoulder=.3, Scapula=.3, UpperArm=.3, Forearm=.12, Hand=.05, UpperLeg=.9,
             LowerLeg=.5, Foot=.35, Toes=.05)                                                       # 粘り Nm s/rad【仮】


def leftjac(e):
    """log(exp(ε)exp(e)) の、ε での傾き"""
    a = np.linalg.norm(e, axis=-1)[..., None, None]
    K = skew(e)
    t = np.maximum(a, 1e-4)
    c = np.where(a > 1e-3, 1/t**2-(1+np.cos(t))/(2*t*np.sin(t)), 1/12)
    return np.eye(3)-.5*K+c*(K@K)


def swing_twist(rel, ax):
    """(…,3,3) → [軸0の振れ, 軸1の振れ, 軸2のねじれ]。ax (…,3,3) は軸の行"""
    w = np.sqrt(np.maximum(1+np.trace(rel, axis1=-2, axis2=-1), 1e-12))/2
    v = np.stack([rel[..., 2, 1]-rel[..., 1, 2], rel[..., 0, 2]-rel[..., 2, 0], rel[..., 1, 0]-rel[..., 0, 1]], -1)/(4*np.maximum(w, 1e-4))[..., None]
    d = ax[..., 2, :]
    t = (v*d).sum(-1)
    size = np.maximum(np.hypot(w, t), 1e-9)
    tw = 2*np.arctan2(t, w)
    c, s = w/size, (t/size)[..., None]*d                        # ねじれの四元数
    sv = -w[..., None]*s+c[..., None]*v-np.cross(v, s)           # 振れ = q・ねじれ⁻¹
    sw = w*c+(v*s).sum(-1)
    a = np.linalg.norm(sv, axis=-1)
    k = np.where(a > 1e-7, 2*np.arctan2(a, sw)/np.maximum(a, 1e-7), 2.)
    sv = sv*k[..., None]
    return np.stack([(sv*ax[..., 0, :]).sum(-1), (sv*ax[..., 1, :]).sum(-1), tw], -1)


class Joints:
    """お手本から、関節の軸をコマごとに決める"""
    def __init__(s, body, R, h):
        b = s.b = body
        F = len(R)
        up = b.up.copy()
        up[0] = 0
        s.up = up
        rel = np.swapaxes(R[:, up], -1, -2)@R
        rel[:, 0] = R[:, 0]
        s.ref = rel
        s.turn = np.tile(b.axis, (F, 1, 1, 1))                   # 角度を測る軸
        s.axes = s.turn.copy()                                   # 力と留めの軸
        for k, name in enumerate(b.names):
            a = of(name)[0]
            if a not in HINGE or a == "Toes":
                continue
            d = b.axis[k][2]*(-1 if a == "LowerLeg" else np.sign(b.off[k+1][1] or 1))
            v = rel[:, k]@d
            c = np.cross(d, v)
            own = b.axis[k][0]
            if a == "LowerLeg":
                c = c*np.where((c@own) < 0, -1., 1.)[:, None]
            g = smooth(c+.05*own, .05/h)
            g -= (g@d)[:, None]*d
            g /= np.linalg.norm(g, axis=1)[:, None]
            s.turn[:, k, 0] = g
            s.turn[:, k, 1] = np.cross(b.axis[k][2], g)*np.sign(np.linalg.det(b.axis[k]))
            s.axes[:, k] = s.turn[:, k]
            if a == "Forearm":
                v = rel[:, k]@b.axis[k][2]
                v = v-(v*g).sum(1)[:, None]*g
                v /= np.linalg.norm(v, axis=1)[:, None]
                s.axes[:, k, 2] = v
                s.axes[:, k, 1] = np.cross(v, g)*np.sign(np.linalg.det(b.axis[k]))
        grow = b.mass/60
        s.spring = np.array([SPRING.get(of(a)[0], 0.)*grow for a in b.names])
        s.slack = np.array([SLACK.get(of(a)[0], 0.)*grow for a in b.names])
        s.stiff = STIFF*grow
        g = swing_twist(rel, s.turn)
        # お手本がもともと可動域の外にいる所は、越えた量を記録し、限りは変えない
        s.beyond = np.maximum(g-b.high, 0)+np.minimum(g-b.low, 0)
        s.beyond[:, 0] = 0
        s.beyond = np.where(b.free, s.beyond, 0)

    def angle(s, rel):
        g = swing_twist(rel, s.turn)
        g[:, 0] = 0
        return g

    def angle_slope(s, rel, g, e=1e-5):
        """ε（親の節から見た小さな回転）での角度の傾き (F,n,3角度,3)"""
        o = np.empty(rel.shape[:2]+(3, 3))
        for a in range(3):
            w = np.zeros(3)
            w[a] = e
            q = swing_twist(exp(w)@rel, s.turn)-g
            o[..., a] = (q-2*np.pi*np.round(q/(2*np.pi)))/e
        o[:, 0] = 0
        return o

    def ligament(s, g):
        """(越えた量, 押し戻す力, その傾き)。角度ごと"""
        b = s.b
        past = np.where(b.free, np.maximum(g-b.high, 0)+np.minimum(g-b.low, 0), 0)
        past[:, 0] = 0
        return past, s.stiff*past+s.spring[None, :, None]*g, s.stiff*(past != 0)+s.spring[None, :, None]
