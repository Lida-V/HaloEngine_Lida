"""EI09〜12 雲層の設定、透過率の検算と動画用の履歴比較。"""
import math
import numpy as np

def check(config):
    if not isinstance(config,dict) or set(config)-{"layers","wind","steps","shafts","weather","night_fill"}:
        raise ValueError("world.sky.volume: layers, wind, steps, shafts, weather, night_fill を確認してください")
    layers=config.get("layers")
    if not isinstance(layers,list) or not 1<=len(layers)<=2:
        raise ValueError("layersは下から1〜2層")
    def finite(x,lo,hi):
        return type(x) in (int,float) and lo<=x<=hi
    bottom=-1
    for q in layers:
        if not isinstance(q,dict) or set(q)!={"base","height","density","coverage"}:
            raise ValueError("雲層はbase, height, density, coverageを指定")
        if not (finite(q["base"],0,20000) and finite(q["height"],.1,10000) and
                finite(q["density"],0,10) and finite(q["coverage"],0,1) and q["base"]>=bottom):
            raise ValueError("上下の重ならない雲層をm単位で指定")
        bottom=q["base"]+q["height"]
    wind=config.get("wind",[0,0])
    if not isinstance(wind,list) or len(wind)!=2 or not all(finite(k,-200,200) for k in wind):
        raise ValueError("wind は水平速度2成分")
    if type(config.get("steps",16))!=int or not 4<=config.get("steps",16)<=64:
        raise ValueError("stepsは4〜64の整数")
    if not finite(config.get("shafts",0),0,2):
        raise ValueError("shaftsは0〜2")
    if not finite(config.get("night_fill",0),0,.5):
        raise ValueError("night_fillは0〜0.5")
    if "weather" in config:
        frames=config["weather"]
        if not isinstance(frames,list) or not frames:
            raise ValueError("weatherは[秒,被覆率]の配列")
        last=-1
        for pair in frames:
            if not isinstance(pair,list) or len(pair)!=2 or not finite(pair[0],0,86400) or pair[0]<=last or not finite(pair[1],0,1):
                raise ValueError("weatherは時刻昇順で被覆率0〜1")
            last=pair[0]
    return config


def pack(q,time):
    result=np.zeros((3,4),np.float32)
    for i,layer in enumerate(q["layers"]):
        result[i]=[layer[k] for k in ("base","height","density","coverage")]
    if "weather" in q:
        result[0,3]=np.interp(time,*zip(*q["weather"]))
    result[2]=[*q.get("wind",[0,0]),q.get("steps",16),q.get("shafts",0)]
    return result.ravel()


def transmission(config,eye,direction,density,time=0.):
    """検査用の密度関数を与え、各雲層内の正の光路だけを積分する。"""
    layers=pack(check(config),time).reshape(3,4)
    d=np.asarray(direction,float)
    if not np.isfinite(d).all() or d.shape!=(3,) or np.linalg.norm(d)<1e-9:
        raise ValueError("光線の方向を確認してください")
    d=d/np.linalg.norm(d)
    if abs(d[2])<1e-6:
        raise ValueError("水平光線は検算範囲外")
    n=int(layers[2,2])
    depth=0.
    for z,h,k,cover in layers[:2]:
        if k<=0 or cover<=0: continue
        a,b=sorted([(z-eye[2])/d[2],(z+h-eye[2])/d[2]])
        delta=(b-max(0.,a))/n
        if delta<=0: continue
        pos=np.asarray(eye)+np.outer(max(0.,a)+(np.arange(n)+.5)*delta,d)
        pos[:,:2]-=time*layers[2,:2]
        depth+=k*delta*np.sum(np.broadcast_to(density(pos),n))
    return math.exp(-depth)


class SkyHistory:
    """固定カメラの雲だけを再利用。画角・カット・時刻・前景の変化で履歴を破棄。"""
    def __init__(self):
        self.last=None

    def apply(self,frame,sky_mask,tick,camera,cut):
        from scipy.ndimage import maximum_filter, minimum_filter
        x=np.asarray(frame,dtype=np.float32)
        key=(x.shape,np.asarray(camera).tobytes(),cut)
        mask=np.asarray(sky_mask,bool)
        if mask.shape!=x.shape[:2]: raise ValueError("空のマスクの寸法違い")
        result=x.copy()
        if self.last is not None:
            old,t,prev,visible=self.last
            if old==key and tick==t+1:
                active=visible & mask
                lo=minimum_filter(x,(3,3,1))
                hi=maximum_filter(x,(3,3,1))
                result[active]=(.75*x+.25*np.clip(prev,lo,hi))[active]
        self.last=(key,tick,result.copy(),mask.copy())
        return result
