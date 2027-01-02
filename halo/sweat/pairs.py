# Copyright (c) 2027 Lida
"""高分解能の局所PBF。支持半径内のペアのみ勾配を使い、全粒子対の配列を避ける。"""
from numba import njit
import numpy as np


@njit(cache=True)
def blend(x,u):
    n = len(x)
    vel = u.copy()
    pos = x.copy()
    total = np.ones(n)
    for i in range(n):
        for j in range(i):
            d = 0.
            for k in range(3):
                d += (x[i,k]-x[j,k])**2
            if d>=2.05**2: continue
            weight = (1-d/2.05**2)**3
            total[i] += weight
            total[j] += weight
            for k in range(3):
                vel[i,k] += weight*u[j,k]
                vel[j,k] += weight*u[i,k]
                pos[i,k] += weight*x[j,k]
                pos[j,k] += weight*x[i,k]
    for i in range(n):
        for k in range(3):
            vel[i,k] /= total[i]
            pos[i,k] /= total[i]
    return vel,pos


@njit(cache=True)
def project(x):
    n = len(x)
    h = 2.05
    poly = 315/(64*np.pi*h**9)
    spiky = -45/(np.pi*h**6)
    density = np.full(n,poly*h**6)
    den = np.full(n,.025)
    own = np.zeros_like(x)
    for i in range(n):
        for j in range(i):
            d = 0.
            for k in range(3):
                d += (x[i,k]-x[j,k])**2
            if d>=h*h: continue
            w = poly*(h*h-d)**3
            density[i] += w
            density[j] += w
            r = np.sqrt(d)
            grad = spiky*(h-r)**2/max(1.e-8,r)
            den[i] += grad*grad*d
            den[j] += grad*grad*d
            for k in range(3):
                g = grad*(x[i,k]-x[j,k])
                own[i,k] += g
                own[j,k] -= g
    lam = np.empty(n)
    worst = 0.
    for i in range(n):
        c = max(0.,density[i]-1)
        worst = max(worst,c)
        for k in range(3): den[i] += own[i,k]**2
        lam[i] = -c/den[i]
    delta = np.zeros_like(x)
    for i in range(n):
        for j in range(i):
            if lam[i]+lam[j]==0.: continue
            d = 0.
            for k in range(3): d += (x[i,k]-x[j,k])**2
            if d>=h*h: continue
            r = np.sqrt(d)
            factor = (lam[i]+lam[j])*spiky*(h-r)**2/max(1.e-8,r)
            for k in range(3):
                shift = factor*(x[i,k]-x[j,k])
                delta[i,k] += shift
                delta[j,k] -= shift
    x += delta
    return worst
