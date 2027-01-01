# Copyright (c) 2026 Lida
"""試し置きの床・柱・玉。効果が照らす光、後ろの歪み、床との境目を、作品を作る前に見る。"""
import numpy as np
from ..core.geom import make, Material


def ball(name, at, radius, color, **mat):
    a, b = np.mgrid[0:1:17j,0:1:33j]
    h = np.sin(a*np.pi)
    V = np.stack([h*np.cos(b*2*np.pi),h*np.sin(b*2*np.pi),np.cos(a*np.pi)],-1).reshape(-1,3)*radius+at
    i = (np.arange(16)[:,None]*33+np.arange(32)).ravel()
    F = np.stack([i,i+33,i+34,i+1],1)
    top, low = i<33, i>=15*33
    faces = [list(f) for f in F[~top&~low]]+[[f[0],f[1],f[2]] for f in F[top]]+[[f[0],f[1],f[3]] for f in F[low]]
    return make(name,V,faces,[Material(name,color,**(dict(role="cloth",ink=.8)|mat))])


def box(name, lo, hi, color):
    V = np.array([[x,y,z] for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])],float)
    F = [[0,1,3,2],[4,6,7,5],[0,4,5,1],[2,3,7,6],[0,2,6,4],[1,5,7,3]]
    return make(name,V,F,[Material(name,color,role="world",world=True,ink=0)])


def floor(size=6., tiles=12):
    """市松の床。歪みがずれとして読める"""
    n = tiles+1
    x = np.linspace(-size/2,size/2,n)
    V = np.stack(np.meshgrid(x,x,[0.],indexing="ij"),-1).reshape(-1,3)
    i = (np.arange(tiles)[:,None]*n+np.arange(tiles)).ravel()
    F = np.stack([i,i+n,i+n+1,i+1],1)
    tone = ((i//n+i%n)%2).astype(int)
    paint = [Material(f"床{k}",(c,c,c*1.12),role="world",world=True,ink=0) for k,c in enumerate((.20,.34))]
    return make("試し床",V,F,paint,mat=tone)


def props(scale=1.):
    """床・柱2本・玉2つ。scale は作品の高さ÷3"""
    parts = [floor(), box("試し柱1",[-1.5,1.1,0],[-1.2,1.4,2.2],(.42,.34,.30)),
             box("試し柱2",[1.2,1.1,0],[1.5,1.4,2.2],(.30,.36,.42)),
             ball("試し玉1",[-.95,-.55,.32],.32,(.62,.58,.55)), ball("試し玉2",[1.05,-.35,.42],.42,(.55,.58,.62))]
    for p in parts:
        p.V = p.V*scale
    return parts


def wanted(design):
    """試し置きが無いと見えない項目があるか"""
    return bool(design.get("light")) or any(q.get("light") or q.get("refract") or q.get("soft") or q.get("shadow") for q in design["layers"])
