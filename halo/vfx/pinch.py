# Copyright (c) 2027 Lida
"""軸対称の液橋。物性と毛管時間に基づく縮約モデル。質量kg、長さm。"""
import numpy as np


def _v(x):
    v = np.asarray(x,float)
    if v.shape!=(3,) or not np.isfinite(v).all(): raise ValueError("有限の3成分を指定してください")
    return v


def moments(x,r):
    """円錐台を解析積分した体積と軸方向の重心。大きな絶対位置を避け局所座標を使う。"""
    h = np.diff(x)
    a,b = r[:-1],r[1:]
    volume = np.pi/3*h*(a*a+a*b+b*b)
    first = volume*x[:-1]+np.pi/12*h*h*(a*a+2*a*b+3*b*b)
    return volume.sum(),first.sum()/volume.sum()


def fastest(radius,rho,mu,sigma):
    """無限円柱の線形近似。最も速く育つ波の波長[m]と成長率[1/s]。"""
    oh = mu/np.sqrt(rho*sigma*radius)
    k2 = 1/(2+3*np.sqrt(2)*oh)
    a = .5*k2*(1-k2)
    b = 1.5*oh*k2
    return 2*np.pi*radius/np.sqrt(k2),a/(np.sqrt(a+b*b)+b)*np.sqrt(sigma/(rho*radius**3))


class Bridge:
    """両端の滴と中央の衛星滴候補を一枚の回転面で表現する。"""
    def __init__(self,mass,axis,rho=997.,mu=.001,sigma=.072,*,fraction=.5,quality="live",
                 speed=1.,satellites=True,noise=.06):
        axis = _v(axis)
        length = np.linalg.norm(axis)
        if (not np.isfinite([mass,rho,mu,sigma,speed,length]).all() or min(mass,rho,sigma,length)<=0
                or mu<0 or speed<0 or quality not in ("live","bake")
                or not 0<fraction<1 or not 0<noise<1):
            raise ValueError("液橋の質量、軸、水物性、分割比、速度、擾乱振幅または品質が不正です")
        self.mass,self.axis,self.quality = mass,axis/length,quality
        self.rho,self.mu,self.sigma = rho,mu,sigma
        self.volume = mass/rho
        self.fraction = fraction
        self.original = mass*np.array([fraction,1-fraction])
        rad = np.cbrt(3*self.original/(4*np.pi*rho))
        R = rad.min()
        self.oh = mu/np.sqrt(rho*sigma*R)
        self.we = rho*speed**2*R/sigma
        self.throat = .57*R
        # 粘性と慣性の漸近的な時間を足す滑らかな補間。支配側の指数を保つ。
        self.ti = np.sqrt(rho/sigma*(self.throat/.70)**3)
        self.tv = (mu/sigma)*self.throat/.0709
        self.duration = (self.ti+self.tv)/.74
        # 中央の円柱部分で最速モード一波分を見積もる。長さと種擾乱は制御値。
        filament = .125*R
        self.length = R*(.70+.35*np.sqrt(self.we))
        self.wavelength,self.rate = fastest(filament,rho,mu,sigma)
        self.growth_time = -np.log(noise)/self.rate
        self.window = .75*np.sqrt(rho*R**3/sigma)
        # 二つの端が引き戻す分を除く。左右非対称の大きな主滴の境界でも過剰分割を避ける。
        candidate = min(.62*rho*np.pi*filament**2*self.wavelength,.05*self.original.min())
        self.satellite = 0.
        self.surface_work = 0.
        kinetic = .5*mass*fraction*(1.-fraction)*speed*speed
        if satellites and self.length>=self.wavelength and self.growth_time<self.window:
            new_area = np.sum(rad**2)*(1-candidate/mass)**(2/3)+(3*candidate/(4*np.pi*rho))**(2/3)
            work = max(0.,4*np.pi*sigma*(new_area-np.sum(rad**2)))
            if work<kinetic:
                self.satellite,self.surface_work = candidate,work
        self.masses = self.original*(1.-self.satellite/mass)
        if self.satellite: self.masses = np.r_[self.masses,self.satellite]
        self.radii = np.cbrt(3*self.masses/(4*np.pi*rho))
        self.offset = np.array([-self.radii[0],self.radii[1]])
        if self.satellite:
            self.offset += self.radii[2]*np.array([-1,1])
            self.offset = np.r_[self.offset,0.]
        self.offset -= self.masses@self.offset/mass
        self.dv = self.offset*np.sqrt(2*(kinetic-self.surface_work)/(self.masses@(self.offset**2)))

    def children(self,center,velocity):
        """-axis 側、+axis 側、衛星の順。離脱時の重心位置と重心速度を指定。"""
        return (self.masses.copy(),_v(center)+self.offset[:,None]*self.axis,
                _v(velocity)+self.dv[:,None]*self.axis)

    def neck(self,progress):
        """初期の合体と後半の細化をつなぐ目標半径。"""
        if not 0<=progress<=1: raise ValueError("液橋の進行は0〜1")
        if progress<.26:
            u = progress/.26
            return self.throat*np.sqrt(u*(2-u))
        remain = (1-progress)/.74
        if not remain: return 0.
        # t = ti*x^(3/2)+tv*x を正根で解く。下に凸のため上限からNewton反復。
        t = remain*(self.ti+self.tv)
        x = min(1.,(t/self.ti)**(2/3),t/self.tv if self.tv else 1.)
        for _ in range(2 if self.quality=="live" else 6):
            factor = self.ti*np.sqrt(x)
            x = (.5*factor*x+t)/(1.5*factor+self.tv)
        return self.throat*x

    def profile(self,center,progress,samples=65):
        """軸に直交する輪の中心xyzと半径。台形近似ではなく円錐台体積を補正。"""
        neck = self.neck(progress)
        if not isinstance(samples,int) or not 17<=samples<=4096:
            raise ValueError("輪の数は17〜4096")
        # 中央がくびれるにつれ中央の波が成長する。端は球面を保つ。
        w = np.clip((progress-.17)/.83,0.,1.)
        w = w*w*(3-2*w)
        a,b = np.cbrt(3*(self.original*(1-w)+self.masses[:2]*w)/(4*np.pi*self.rho))
        s = (self.radii[2]*w if self.satellite else 0.)
        # 極と2箇所の最小断面を必ず標本に含める。液橋なしなら極1点を共有。
        middle = (samples-1)//4 if s else 0
        if middle%2: middle += 1
        n = (samples-1-middle)//2
        def arc(count): return (1-np.cos(np.linspace(0,np.pi,count+1)))*.5
        left = -s-2*a*arc(n)[::-1]
        right = s+2*b*arc(samples-1-middle-n)
        x = np.concatenate((left[:-1],np.linspace(-s,s,middle+1),right[1:]))
        # 球の接触点近くを滑らかに丸める。軸方向の両側で勾配が0となる。
        t = np.maximum(abs(x)-s,0.)
        half = np.where(x<0,a,b)
        L = np.maximum(1.e-30,neck*neck/half)
        # sqrt(t²+L²)-L は小さいtで2次、大きいtで1次。
        taper = np.clip(1-t/(2*half),0.,1.)
        joined = neck**2*taper*(2-taper)+taper*2*half*t*t/(np.hypot(t,L)+L)
        inside = np.maximum(0.,s-abs(x))
        middle_sq = neck*neck+(s*s-x*x)*(inside/(inside+neck+1.e-30))
        r = np.sqrt(np.maximum(0.,np.where(abs(x)<=s,middle_sq,joined)))
        r[[0,-1]] = 0.
        volume,com = moments(x,r)
        factor = np.cbrt(self.volume/volume)
        return np.column_stack((_v(center)+((x-com)*factor)[:,None]*self.axis,r*factor))
