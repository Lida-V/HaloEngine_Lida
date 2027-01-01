# Copyright (c) 2026 Lida
"""明示指定時の実時間再生用軌道。初期値はCPUと共用、全時刻をまとめて戻す。"""
import math
import numpy as np
from .sim import HZ, origin


def trajectory(cloud, ticks):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDAを利用できません。particle_backend を cpu にしてください")
    q = cloud.q
    if q.get("flow"):
        raise ValueError("気体連成はCPU計算を指定してください")
    def tensor(a):
        return torch.as_tensor(a,device="cuda",dtype=torch.float64)
    p,v = tensor(cloud.p),tensor(cloud.v)
    birth,end = tensor(cloud.birth),tensor(cloud.birth+cloud.lifetime)
    g,wind = tensor(cloud.g),tensor(cloud.wind)
    dt = 1/HZ
    drag = -math.expm1(-dt*q.get("drag",0))
    a = q.get("swirl",0)*dt
    c,s = math.cos(a),math.sin(a)
    rotation = tensor([[c,s],[-s,c]])
    follow = None
    if q.get("follow"):
        times = np.arange(ticks)*dt-q.get("start",0)
        follow = tensor(np.diff(origin(q,times),axis=0)*q["follow"])
    path = torch.empty((ticks,*p.shape),device="cuda",dtype=torch.float32)
    path[0] = p
    for k in range(ticks-1):
        live = ((birth<=k) & (k<end))[:,None]
        nxt = v.clone()
        if a:
            nxt[:,:2] = v[:,:2]@rotation
        nxt += g*dt
        nxt += (wind-nxt)*drag
        pos = p+(v+nxt)*(.5*dt)
        if follow is not None:
            pos += follow[k]
        if "floor" in q:
            floor = q["floor"]
            hit = pos[:,2]<floor
            pos[:,2].clamp_(min=floor)
            nxt[:,2] = torch.where(hit,(-nxt[:,2]*q.get("bounce",.35)).clamp_min(0),nxt[:,2])
            nxt[:,:2] *= 1-hit[:,None].double()*q.get("friction",.2)
        p,v = torch.where(live,pos,p),torch.where(live,nxt,v)
        path[k+1] = p
    return path.cpu().numpy()
