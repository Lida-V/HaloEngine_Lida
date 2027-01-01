# Copyright (c) 2026 Lida
"""拍を聞くための音。エンジンの式だけで作り、録音や曲は使わない。"""
import numpy as np
from ..sound import SR,_band,_finish,_thump,tones


def track(beats,end,seconds,loop=False,strong=4,rests=(),every=1):
    """拍の時刻（秒）→ (N,2) の音。strong 拍ごとの頭は低く強く、間の拍は手拍子、半拍は軽い刻み。rests の拍は鳴らさない（番号は1から）"""
    n = int(np.ceil(seconds*SR))
    out = np.zeros(n+SR)
    rng = np.random.default_rng(31)
    k = int(.30*SR)
    low = _finish(_thump(k,58,85)+.35*_thump(k,122,28),.62)
    noise = rng.normal(0,1,k)
    t = np.arange(k)/SR
    clap = _finish(_band(noise,900,5200)*sum(np.exp(-np.maximum(t-a,0)/.012)*(t>=a) for a in (0,.009,.019))*np.exp(-t/.06),.30)
    tick = _finish(_band(rng.normal(0,1,int(.05*SR)),6500,12000)*np.exp(-np.arange(int(.05*SR))/SR/.010),.12)
    bell = tones([(0,880,.30)],.16)
    period = end-beats[0]
    def put(x,a):
        i = int(round(a*SR))
        if 0<=i<n:
            out[i:i+len(x)] += x[:len(out)-i]
    first,last = (0,int(np.ceil((seconds-beats[0])/period))) if loop else (0,0)
    lo = -int(np.ceil(beats[0]/period)) if loop else 0
    for c in range(lo,last+1):
        for i,a in enumerate(beats):
            b = beats[i+1] if i+1<len(beats) else end
            if i+1 in rests:
                continue
            put(low if i%2==0 else clap,a+c*period)
            if i%strong==0:
                put(bell,a+c*period)
            put(tick,(a+b)/2+c*period)
    x = np.tanh(out[:n]*1.1)*.8
    return np.repeat(x[:,None],2,1).astype(np.float32)
