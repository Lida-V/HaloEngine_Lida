# Copyright (c) 2027 Lida
"""接触線の履歴、Furmidge 型保持力、Cox の見かけ角。長さ m、時間 s、角度 °。"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Law:
    advancing: float = 96.
    receding: float = 72.
    retention: float = .65
    drag: float = 320.
    slip_m: float = 1.e-8
    limit: float = .18

    def __post_init__(self):
        if not (2 <= self.receding <= self.advancing <= 160
                and 0 <= self.retention <= 10 and 0 < self.drag < np.inf
                and 0 < self.slip_m < np.inf and 0 < self.limit < np.inf):
            raise ValueError("接触角は2〜160度で後退角≦前進角。保持倍率0〜10、抵抗・滑り長・速度上限は正値")


@dataclass
class Contact:
    tangent: np.ndarray
    speed: np.ndarray
    lift: np.ndarray
    base: np.ndarray
    height: np.ndarray
    front: np.ndarray
    back: np.ndarray
    stretch: np.ndarray


class Line:
    """滴IDごとに前回の接触半径と変形量を記憶する。別の滴に再利用する前に clear。"""
    def __init__(self,count):
        self.base = np.zeros(count)
        self.stretch = np.zeros(count)

    def clear(self,index=slice(None)):
        self.base[index] = self.stretch[index] = 0.


def cap(volume,angle):
    ratio = np.tan(np.radians(angle)/2)
    a = np.cbrt(6*volume/(np.pi*ratio*(3+ratio**2)))
    return a,a*ratio


# 気相の粘度を無視した Cox 関数。小角で G(θ)≈θ³/9、θ はラジアン。
_RAD = np.linspace(0.,np.radians(175.),8193)
_S = np.sin(_RAD)
_DG = .5*(_RAD[1:]/_S[1:]-np.cos(_RAD[1:]))
_G = np.r_[0.,np.cumsum((_DG+np.r_[0.,_DG[:-1]])*.5*_RAD[1])]


def evaluate(volume,force,normal,props,law,dt,state=None,*,quality="live"):
    """(N,)体積、(N,3)相対加速度と外向き単位法線、(3以上,N)密度・粘度・表面張力。"""
    if quality not in ("live","bake") or not 0<=dt<np.inf:
        raise ValueError("quality は live または bake、dt は有限の非負値")
    v = np.asarray(volume,dtype=float)
    if v.ndim!=1: raise ValueError("体積は滴ごとの一次元配列です")
    f = np.broadcast_to(force,(len(v),3))
    n = np.broadcast_to(normal,f.shape)
    rho,mu,sigma = [np.broadcast_to(x,v.shape) for x in props[:3]]
    if ((state is not None and state.base.shape!=v.shape)
            or not np.isfinite(f).all() or not np.isfinite(n).all()
            or not np.isfinite(v+rho+mu+sigma).all() or (v<0).any()
            or ((rho<=0)|(mu<=0)|(sigma<=0)).any()):
        raise ValueError("体積・状態数・加速度・法線・水物性を確認してください")
    A,R = law.advancing,law.receding
    mid = .5*(A+R)
    a,h = cap(v,mid)
    if state is not None:
        # 足跡を固定し、角度がヒステリシスの帯を外れると接触線を動かす。
        prior = np.where(state.base>0,state.base,a)
        a = np.clip(prior,cap(v,A)[0],cap(v,R)[0])
        h = 2*a*np.sinh(np.arcsinh(3*v/(np.pi*np.maximum(1e-30,a**3)))/3)
    theta = 2*np.arctan2(h,a)
    fn = np.einsum("ij,ij->i",f,n)
    tang = f-fn[:,None]*n
    load = rho*v*np.linalg.norm(tang,axis=1)
    ca,cr = np.cos(np.radians([A,R]))
    tension = law.retention*2*a*sigma
    hold = tension*(cr-ca)
    drag = np.maximum(1e-30,law.drag*mu*a)
    limit = getattr(law,"limit",.18)
    speed = np.clip((load-hold)/drag,0,limit)
    lift = rho*v*fn > np.pi*tension*.15
    # 静止中も接触角は荷重で前後に偏る。限界で前進・後退角に一致。
    ratio = np.minimum(1.,load/np.maximum(hold,1.e-30))
    front = theta+(np.radians(A)-theta)*ratio
    back = theta+(np.radians(R)-theta)*ratio
    moving = speed>0
    if moving.any():
        m = moving
        scale = mu[m]/sigma[m]*np.log(np.maximum(1.,a[m]/getattr(law,"slip_m",1.e-8)))
        ga,gr = np.interp(np.radians([A,R]),_RAD,_G)
        def dynamic(u):
            return np.interp(ga+scale*u,_G,_RAD),np.interp(gr-scale*u,_G,_RAD)
        hi = speed[m]
        if quality=="bake":
            # 粘性抵抗と速度依存の接触線抵抗を同時に釣り合わせる。
            lo = np.zeros_like(hi)
            for _ in range(18):
                u = .5*(lo+hi)
                adv,rec = dynamic(u)
                free = drag[m]*u+tension[m]*(np.cos(rec)-np.cos(adv))<load[m]
                lo,hi = np.where(free,u,lo),np.where(free,hi,u)
            speed[m] = hi
        front[m],back[m] = dynamic(hi)
    stretch = np.minimum(1.,.22*ratio+.78*speed/.075)
    if state is not None and not dt:
        # 観測・予測で時間を進めず、変形の緩和をそのまま描画に渡す。
        stretch = np.where(v>0,state.stretch,0.)
    elif state is not None:
        # 滑走時は接触線が更新され静止時の足跡を忘れる。
        slip = -np.expm1(-speed*dt/np.maximum(a,1.e-12))
        state.base[:] = a+slip*(cap(v,mid)[0]-a)
        tau = np.maximum(.012,2*np.sqrt(rho*a**3/sigma))
        state.stretch += (stretch-state.stretch)*(-np.expm1(-dt/tau))
        state.clear(v<=0)
        stretch = state.stretch.copy()
    return Contact(tang,speed,lift,a,h,np.degrees(front),np.degrees(back),stretch)


def slide(volume,force,normal,props,law):
    out = evaluate(volume,force,normal,props,law,0.)
    return out.tangent,out.speed,out.lift,out.base,out.height


def shape(x,y,z,base,height,front,back,stretch):
    """単位球から接触面を z=0 に持つ滴へ。流れは -Y、外向き方向は +Z。
    上半球を同体積の球冠へ貼り直す。下半球は肌の直下でふたをする。
    """
    t = np.maximum(z,0.)
    scale = np.sqrt((base**2+height**2*t)/(1+t))
    X,Y,Z = x*scale,y*scale,height*(t+.04*np.minimum(z,0.))
    # 前後の接線の差から高さ方向のせん断を作る。極端な低角での発散を制限。
    front_slope = 1/np.tan(np.radians(np.clip(front,5,175)))
    back_slope = 1/np.tan(np.radians(np.clip(back,5,175)))
    skew = np.clip(.5*(back_slope-front_slope),-.8,.8)
    elong = 1+.40*stretch
    # 進行方向側を広げる。X の縮尺を Y の写像の微分の逆数にして断面積を保存。
    bend = .115*stretch/np.maximum(base,1.e-15)
    width = elong*(1+2*bend*Y)
    return X/width,elong*(Y+bend*(Y**2-base**2))-skew*Z,Z
