"""MIT Media Lab, Gardner & Martin (1994). See assets/audio/README.md."""
from functools import lru_cache
from io import BytesIO
from pathlib import Path
import math
import re
import zipfile
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from ..sound import SR

CREDIT="Bill Gardner and Keith Martin, MIT Media Lab, KEMAR HRTF measurements (1994)"


@lru_cache(maxsize=1)
def measurements():
    rows={}
    with zipfile.ZipFile(Path(__file__).resolve().parents[2]/"assets/audio/kemar.zip") as z:
        for name in z.namelist():
            match=re.search(r"/H(-?\d+)e(\d+)a.wav$",name)
            if not match: continue
            el,az=map(int,match.groups())
            rate,x=wavfile.read(BytesIO(z.read(name)))
            if rate!=44100 or x.shape!=(128,2): raise ValueError("KEMARの形式が異なります")
            rows.setdefault(el,{})[az]=x
    rings={}
    for el,entries in rows.items():
        az=sorted(entries)
        data=np.stack([entries[a] for a in az]).astype(np.float32)/32768
        # 奇数方向の列では180°の向こうの鏡像も補間に使う。
        if 0<az[-1]<180:
            az.append(360-az[-1])
            data=np.concatenate((data,data[-1:,:,::-1]))
        rings[el]=np.array(az),resample_poly(data,SR,44100,axis=1)
    ref=np.linalg.norm(rings[0][1][0])
    return {k:(a,x/ref) for k,(a,x) in rings.items()}


def response(diff,listener):
    right=listener[1]
    front=listener[3] if len(listener)>3 else np.cross([0,0,1],right)
    x,y,z=diff@right,diff@front,diff@np.cross(right,front)
    az=math.degrees(math.atan2(abs(x),y))
    elev=max(-40.,math.degrees(math.atan2(z,math.hypot(x,y))))
    low=10*math.floor(elev/10)
    rings=measurements()
    def row(el):
        a,ir=rings[el]
        if len(a)==1: return ir[0]
        j=max(1,int(a.searchsorted(az)))
        w=np.float32((az-a[j-1])/(a[j]-a[j-1]))
        return ir[j-1]*(1-w)+ir[j]*w
    f=np.float32((elev-low)/10)
    h=row(low)
    if f: h=(1-f)*h+f*row(low+10)
    return h[:,::-1] if x<0 else h
