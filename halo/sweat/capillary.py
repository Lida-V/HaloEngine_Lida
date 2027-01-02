# Copyright (c) 2027 Lida
"""軸対称な Young–Laplace 境界値問題。滴の等体積球半径で無次元化。"""
from functools import lru_cache
import numpy as np
from scipy.integrate import solve_bvp


@lru_cache(maxsize=1024)
def profile(angle,bond):
    """頂点から接触線までの半径・深さ・接線角。Bond 正は肌に向かう加速度。"""
    theta = np.radians(angle)
    if not (20<=angle<=120 and -.6<=bond<=1):
        raise ValueError("毛管平衡の計算範囲を確認してください")
    # t=s/L,  P は頂点のラプラス圧、L は接触点までの弧長。
    t = np.linspace(0,1,49)
    def system(t,y,par):
        length,pressure = par
        r,z,phi,_ = y
        turn = pressure+bond*z-np.divide(np.sin(phi),r,
            out=np.full_like(r,pressure*.5),where=r>1.e-9)
        return length*np.array([np.cos(phi),np.sin(phi),turn,np.pi*r*r*np.sin(phi)])
    def boundary(a,b,par):
        return np.r_[a,b[2]-theta,b[3]-4*np.pi/3]
    # Bond=0 の厳密な球冠から始める。
    R = np.cbrt(4/((2+np.cos(theta))*(1-np.cos(theta))**2))
    phi = t*theta
    depth = R*(1-np.cos(phi))
    y = np.array([R*np.sin(phi),depth,phi,np.pi*depth**2*(R-depth/3)])
    sol = solve_bvp(system,boundary,t,y,p=[R*theta,2/R],tol=3e-6,max_nodes=512)
    if not sol.success: raise ArithmeticError("毛管面の平衡解が収束しません")
    r,z,phi,_ = sol.sol(np.linspace(0,1,65))
    return r,z,phi


def equilibrium(angle,bond):
    # 大きい負のBond数では静的な付着解が消える。滑走・離脱は母滴側で判定。
    B = np.clip(bond,-.35,1.)
    lo = int(np.floor(B*40))
    hi = min(40,lo+1)
    f = B*40-lo
    A = profile(angle,lo/40)
    C = profile(angle,hi/40)
    r,z,phi = ((1-f)*a+f*c for a,c in zip(A,C))
    return r,z,phi
