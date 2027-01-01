"""動く多音源の直達音。障害物なしの実測両耳応答に限ってまとめて処理する。"""
from functools import lru_cache
import numpy as np
from scipy.fft import rfft,irfft,next_fast_len
from scipy.interpolate import interp1d
from .kemar import measurements
from ..sound import SR


@lru_cache(maxsize=1)
def degrees():
    # 測定方位は整数度。区間内を1度ずつ埋めてから一括で補間する。
    values=[]
    for _,(a,h) in sorted(measurements().items()):
        values.append(interp1d(a,h,axis=0)(np.arange(181)) if len(a)>1 else np.repeat(h,181,axis=0))
    return np.asarray(values,np.float32)


def responses(diff,listener):
    right,front=listener[1],listener[3]
    x,y,z=diff@right,diff@front,diff@np.cross(right,front)
    az=np.degrees(np.arctan2(abs(x),y))
    elev=np.maximum(0.,4+np.degrees(np.arctan2(z,np.hypot(x,y)))/10)
    i,j=np.minimum(12,elev.astype(int)),np.minimum(179,az.astype(int))
    a,b=(elev-i).astype(np.float32)[:,None,None],(az-j).astype(np.float32)[:,None,None]
    table=degrees()
    h=(table[i,j]*(1-b)+table[i,j+1]*b)*(1-a)+(table[i+1,j]*(1-b)+table[i+1,j+1]*b)*a
    h[x<0]=h[x<0,:,::-1]
    return h


def moving_group(voices,n,listener):
    s=voices[0].space.s
    delta=np.stack([v.position+v.velocity*v.clock for v in voices])-listener[0]
    d=np.linalg.norm(delta,axis=1)
    unit=delta/np.maximum(1.e-9,d[:,None])
    approaching=np.clip(unit@listener[2],-150,150)
    leaving=np.clip(np.einsum("ij,ij->i",unit,np.stack([v.velocity for v in voices])),-150,150)
    ratio=np.clip(1+((343+approaching)/(343+leaving)-1)*s["doppler"],.5,2.)
    prior=np.array([v.last_ratio or r for r,v in zip(ratio,voices)])
    step=np.linspace(prior,ratio,n,endpoint=False,axis=1)
    ends=np.array([v.cursor for v in voices])[:,None]+np.cumsum(step,axis=1)
    q=ends-step
    dry=np.empty(q.shape,np.float32)
    for i,v in enumerate(voices):
        idx=np.minimum(q[i].astype(int),len(v.x)-1)
        dry[i]=np.where(q[i]<len(v.x),v.x[idx]+(q[i]-idx)*(v.x[np.minimum(idx+1,len(v.x)-1)]-v.x[idx]),0.)
    ir=responses(delta,listener)
    ir*=np.minimum(1.,s["ref"]/np.maximum(.001,d))[:,None,None]
    # 簡略化直後には左右のゲイン1点と通常の応答が混在する。
    old=np.zeros_like(ir)
    for i,v in enumerate(voices):
        h=ir[i] if v.last_ir is None else v.last_ir
        old[i,:len(h)]=h
    length=n+ir.shape[1]-1
    size=next_fast_len(length,real=True)
    weight=np.linspace(0.,1.,n,dtype=np.float32)
    def transform(x,h):
        return rfft(x,n=size,axis=1)[:,:,None]*rfft(h,n=size,axis=1)
    total=transform(dry*(1-weight),old)+transform(dry*weight,ir)
    z=irfft(total,n=size,axis=1)[:,:length]
    for i,v in enumerate(voices):
        z[i,:len(v.tail)]+=v.tail
        v.previous=None
        v.tail=z[i,n:].copy()
        v.last_ir=ir[i]
        v.cursor=float(ends[i,-1])
        v.last_ratio=ratio[i]
        v.clock+=n/SR
    return z[:,:n].sum(axis=0)
