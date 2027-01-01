# Copyright (c) 2027 Lida
"""温度依存の水物性、接触線、全身計算との接続。"""
from dataclasses import dataclass, asdict
from functools import lru_cache
import numpy as np


@dataclass(frozen=True)
class Physics:
    advancing: float = 96.
    receding: float = 72.
    drag: float = 320.
    retention: float = .65
    fabric: float = 65.
    cooling: float = 1.
    step: float = 5.
    radiation: float | None = None

    def __post_init__(self):
        limits = [(30,125),(10,115),(40,2000),(.05,2),(0,300),(0,1),(.5,10),(-10,75)]
        for (key,x),(lo,hi) in zip(asdict(self).items(),limits,strict=True):
            if key=="radiation" and x is None: continue
            if type(x) not in (float,int) or not lo<=x<=hi:
                raise ValueError(f"{key} は {lo}〜{hi}")
        if self.advancing<=self.receding:
            raise ValueError("前進接触角は後退接触角より大きく指定してください")


@lru_cache(maxsize=1)
def table():
    from . import library
    library()
    from CoolProp.CoolProp import PropsSI
    t = np.arange(1.,61.)+273.15
    def prop(key,q=0):
        return PropsSI(key,"T",t,"Q",np.full_like(t,q),"Water")
    # 飽和液の密度 kg/m³、粘度 Pa s、表面張力 N/m、蒸発潜熱 J/g
    return np.array([prop("D"),prop("V"),prop("surface_tension"),(prop("H",1)-prop("H"))/1000])


def water(temp):
    t = np.asarray(temp,dtype=float)
    if not np.all((t>=1)&(t<=60)):
        raise ValueError("液体の物性表は1〜60°Cです")
    return np.array([np.interp(t,np.arange(1.,61.),line) for line in table()])


def cap(volume, angle):
    """球冠の接触半径と高さ。体積と長さは一貫した単位を使う。"""
    ratio = np.tan(np.radians(angle)/2)
    a = np.cbrt(6*volume/(np.pi*ratio*(3+ratio**2)))
    return a,a*ratio


def slide(volume, force, normal, props, law):
    rho,mu,sigma,_ = props
    base,height = cap(volume,(law.advancing+law.receding)*.5)
    fn = (force*normal).sum(-1)
    tang = force-fn[:,None]*normal
    load = rho*volume*np.linalg.norm(tang,axis=1)
    # Furmidge の保持力。接触線の抵抗は有効粘性抗力として近似。
    ca,cr = np.cos(np.radians([law.advancing,law.receding]))
    hold = law.retention*2*base*sigma*(cr-ca)
    speed = np.maximum(0,load-hold)/np.maximum(1e-12,law.drag*mu*base)
    lift = rho*volume*fn > 2*np.pi*base*sigma*law.retention*.15
    return tang,np.minimum(speed,.18),lift,base,height


def muscle_heat(x, efficiency=.25, eccentric=.8, maintenance=.025):
    """MP40の解から平均の推定発熱Wを部位別に返す。短い動きの反復を想定。"""
    from .surface import region
    from . import PARTS
    if not (.05<=efficiency<=.6 and 0<=eccentric<=3 and 0<=maintenance<=1):
        raise ValueError("筋の熱変換係数を確認してください")
    m,o = x.body.m,x.fine
    active = x.act[1:-1]
    power = active*o["able"][1:-1]*o["speed"][1:-1]*m.fiber
    heat = (np.maximum(power,0)*(1/efficiency-1)+np.maximum(-power,0)*(1+eccentric)
            +maintenance*active*m.force*m.fiber)
    if not len(heat) or not np.isfinite(heat).all():
        raise ValueError("筋の計算には3コマ以上の有効な解が必要です")
    # 各筋のモーメントアームの比で関節に分配。軸の取り方による符号は消す。
    weights = np.linalg.norm(o["B"][1:-1],axis=-1)
    denom = weights.sum(axis=2,keepdims=True)
    weights = weights/np.maximum(denom,1e-15)
    weights[:,:,0] += (denom[:,:,0]==0)
    joints = (heat[:,:,None]*weights).sum(1).mean(0)
    local = np.bincount([region(k) for k in x.body.b.names],joints,minlength=17)
    return dict(zip(PARTS,local.tolist(),strict=True))


def standard_load(motion,height=1.58):
    """短い既定動作を正本の素体で解く。衣装・原本には書き込まない。"""
    from ..core.base import Base
    from ..move import shape, act
    from ..wholebody.solve import Body
    base = Base("lida_face")
    r = base.rig
    r.shape,r.mass = shape.measure(r,base),None
    man = Body(r,height/base.height)
    rot,p,_,touch,_ = act.generate(r,dict(type=motion),np.arange(19)/30,30,man.b.k)
    D,P = r.fk(rot,p)
    x = man.solve(D,P,touch,1/30,rate=30,rounds=40)
    if x.why!="収束": raise ValueError("全身計算が収束しませんでした")
    return muscle_heat(x)


def bind_heat(model,body):
    """4.9.1の個体ごとに仕事熱の配分だけを差し替える。他の個体とモジュールは触らない。"""
    from types import FunctionType, MethodType, SimpleNamespace
    original = model._run.__func__
    namespace = original.__globals__.copy()
    th = namespace["threg"]
    def local_q_work(bmr,par):
        if not body.load.any():
            return th.local_q_work(bmr,par)
        # 足首の仕事の大半を下腿、手首は前腕へ戻す。JOSの分布と混合する。
        work = body.load.copy()
        for distal in (7,10,13,16):
            work[distal-1] += .9*work[distal]
            work[distal] *= .1
        prior = th.local_q_work(bmr,par)
        return .5*(work+prior*work.sum()/prior.sum())
    namespace["threg"] = SimpleNamespace(**{**vars(th),"local_q_work":local_q_work})
    run = FunctionType(original.__code__,namespace,original.__name__,original.__defaults__,original.__closure__)
    run.__kwdefaults__ = original.__kwdefaults__
    model._run = MethodType(run,model)
