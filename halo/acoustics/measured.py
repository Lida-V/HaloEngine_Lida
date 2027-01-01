"""単発打撃の集合から減衰する共鳴と帯域別雑音を推定。録音波形や位相は保存しない。"""
import json
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.signal import find_peaks,resample_poly
from ..sound import SR,read
from . import NOISE_BANDS, num, check_measurement, measured_path as filename
from .compare import measure

# 各帯域の下端。最終帯域はナイキストまで。
BANDS=np.array(NOISE_BANDS)
HOP=SR//200
CENTERS=1000*2.**(np.arange(-28,27)/6)
BROAD=CENTERS[::2]


def validate(m):
    modes, n = check_measurement(m)
    if "microphones" in m and (type(m["microphones"])!=int or not 2<=m["microphones"]<=32):
        raise ValueError("測定マイク数は2〜32")
    for key,bins in (("spectrum",CENTERS),("broad",BROAD),("spatial_bands",BROAD)):
        if key not in m: continue
        spec=m[key]
        if not isinstance(spec,list) or len(spec)!=len(bins): raise ValueError("測定帯域数を確認してください")
        for value in spec: num(value,"帯域比",0,1)
    if "spatial_bands" in m and ("metal_bands" not in m or "microphones" not in m
                                or abs(sum(m["spatial_bands"])-1.)>1.e-6):
        raise ValueError("金属の位置別補正には複数マイクと正規化した帯域比が必要です")
    if "calibration_db" in m or "calibration_weight" in m:
        db=m.get("calibration_db")
        if not isinstance(db,list) or not 8<=len(db)<=len(n) or "spatial_bands" not in m:
            raise ValueError("個体校正の時間長か帯域が不正です")
        for v in db: num(v,"校正音量",-80,0)
        w=m.get("calibration_weight")
        if not isinstance(w,list) or len(w)!=len(db): raise ValueError("個体校正の重みを確認してください")
        for v in w: num(v,"個体校正の重み",0,1)
    for key,shape in (("level",(len(n),)),("noise",(len(n),len(BANDS)))):
        try: a=np.asarray(m.get(key))
        except ValueError as exc: raise ValueError(f"測定材質 {key} の列数を確認してください") from exc
        if a.shape!=shape or a.dtype.kind not in "iuf" or not np.isfinite(a).all() or a.min()<0 or a.max()>8:
            raise ValueError(f"測定材質 {key} の値を確認してください")
    if max(n)==0: raise ValueError("測定材質が無音です")
    if "metal_bands" in m:
        from .metal import validate as validate_bands
        validate_bands(m["metal_bands"],len(n))
    if "modal_levels" in m:
        a=np.asarray(m["modal_levels"])
        if ("metal_bands" not in m or a.shape!=(len(modes),len(n)) or a.dtype.kind not in "iuf"
                or not np.isfinite(a).all() or a.min()<0 or a.max()>8):
            raise ValueError("共鳴の音量推移を確認してください")
    return m


def levels(y):
    return np.sqrt(np.mean(y.reshape(-1,HOP)**2,axis=1))


def bands(y):
    # 20 msのハン窓を5 msずつ移動。各帯域の二乗平均を求める。
    n=4*HOP
    frames=np.lib.stride_tricks.sliding_window_view(np.pad(y,(360,360)),n)[::HOP]
    w=np.hanning(n)
    p=abs(np.fft.rfft(frames*w,axis=1))**2*2/(n*(w@w))
    p[:,[0,-1]]*=.5
    return np.add.reduceat(p,(BANDS*n+SR-1)//SR,axis=1)


def segments(x,starts,seconds,ir=None,quiet=None,*,hit_peaks=None):
    num(seconds,"seconds",.1,2.)
    if not 1<=len(starts)<=32: raise ValueError("1〜32個の区間が必要です")
    for t in starts: num(t,"hits",0,86400)
    if any(b-a<seconds-1e-8 for a,b in zip(sorted(starts),sorted(starts)[1:])):
        raise ValueError("打撃の比較区間を重ねないでください")
    result=[]
    for t in starts:
        if t+seconds>len(x)/SR+1.e-6: raise ValueError("指定した区間が録音の長さを超えています")
        begin=round(t*SR)
        end=round((t+seconds)*SR)
        clip=x[begin:end]
        if quiet is not None or ir is not None:
            from .recording import suppress,remove_room
            # 長い録音全体のSTFTを作らない。応答長の前後も含めて処理してから切る。
            margin=max(4*HOP,len(ir) if ir is not None else 0)
            left=max(0,begin-margin)
            extended=x[left:end+margin]
            if quiet is not None: extended=suppress(extended,quiet)
            if ir is not None: extended=remove_room(extended,ir)
            clip=extended[begin-left:end-left]
        hit=measure(clip,0,seconds)
        if hit_peaks is not None:
            hit_peaks.append(dict(start_s=t,peak_hz=hit["peaks_hz"][0]))
        i=round(hit["onset_s"]*SR)
        y=clip[i:].astype(float)
        n=len(y)//HOP
        if n<12: raise ValueError("各打撃の後を60 ms以上確保してください")
        y=y[:n*HOP]
        y-=y.mean()
        rms=levels(y).max()
        if rms<1.e-8: raise ValueError("打撃を検出できません")
        result.append(y/rms)
    length=min(map(len,result))
    return np.stack([y[:length] for y in result])


def partials(y,tracks=None):
    # 共通の山を1 Hz間隔で探し、周波数ごとの複素振幅の減衰を測る。
    n=min(y.shape[1],SR)
    window=np.hanning(n)
    # 短い打音では窓の中央までに主振動が消える。冒頭の雑音を避けて早く窓を開く。
    if np.median([levels(v)[len(v)//HOP//2:].max() for v in y])<.1:
        window[:n//2]=1.
        window[:HOP]=np.hanning(HOP*2)[:HOP]
    power=np.median(abs(np.fft.rfft(y[:,:n]*window,n=SR,axis=1)),axis=0)
    peaks=find_peaks(power,distance=32)[0]
    peaks=peaks[(peaks>=40)&(peaks<=18000)]
    if not len(peaks) or power[peaks].max()<1.e-7: raise ValueError("共通の振動が見つかりません")
    peaks=peaks[np.argsort(power[peaks])[::-1][:20]]
    width=8*HOP
    frames=np.lib.stride_tricks.sliding_window_view(y,width,axis=1)[:,::2*HOP]
    time=(np.arange(frames.shape[1])*2*HOP+width/2)/SR
    w=np.hanning(width)
    # 近接した山を個別に測ると強い成分が隣に漏れる。全成分の正弦・余弦を同時に当てはめる。
    angle=(2*np.pi/SR)*np.outer(np.arange(width),peaks)
    design=np.column_stack([np.sin(angle),np.cos(angle)])
    weights=np.sqrt(w)[:,None]
    basis=np.linalg.pinv(design*weights,rcond=1e-6).T*weights
    coeff=(frames.reshape(-1,width)@basis).reshape(len(y),len(time),2,len(peaks))
    amp=np.median(np.linalg.norm(coeff,axis=2),axis=0)
    modes=[]
    for hz,a in zip(peaks,amp.T):
        if a.max()<max(1.e-5,.005*amp.max()): continue
        use=(a>=.08*a.max())&(time<=.4)
        if use.sum()<3: use=np.arange(len(a))<3
        slope,intercept=np.polyfit(time[use],np.log(np.maximum(a[use],1.e-9)),1)
        decay=np.clip(-1/min(-.5,slope),.006,2.)
        modes.append([int(hz),round(float(decay),6),round(float(min(4.,np.exp(intercept))),7)])
        if tracks is not None:
            centers=(np.arange(y.shape[1]//HOP)+.5)*HOP/SR
            # 測定窓の中心間では実測振幅を使い、両端だけ指数で延長する。
            outside=np.clip(centers,time[0],time[-1])-centers
            strength=np.interp(centers,time,a)*np.exp(outside/decay)
            tracks.append(np.minimum(4.,strength).round(7).tolist())
    if not modes: raise ValueError("共鳴が弱すぎます")
    return modes


def spectrum(y,bins=CENTERS):
    hz=np.fft.rfftfreq(len(y),1/SR)
    group=np.searchsorted(np.sqrt(bins[:-1]*bins[1:]),hz)
    energy=np.bincount(group,abs(np.fft.rfft(y))**2,minlength=len(bins))
    return energy/max(1.e-20,energy.sum())


def fit(x,starts,seconds,size,ir=None,quiet=None,*,array=False,metal=False,decay=False,hit_peaks=None):
    num(size,"基準寸法",.001,1000)
    y=segments(x,starts,seconds,ir,quiet,hit_peaks=hit_peaks)
    metal=metal or decay
    # 40 ms窓を3つ置けない短い応答では、指数減衰を維持する。
    tracks=[] if metal and y.shape[1]>=24*HOP else None
    modes=partials(y,tracks)
    envelope=np.median([levels(v) for v in y],axis=0)
    if decay:
        from .metal import decay_curve
        envelope=decay_curve(y,envelope,len(envelope))
    residual=np.median([bands(v) for v in y],axis=0)
    t=(np.arange(len(envelope))+.5)*HOP/SR
    for i,(f,tau,amplitude) in enumerate(modes):
        index=np.searchsorted(BANDS,f,side="right")-1
        if tracks is None: residual[:,index]-=.5*amplitude**2*np.exp(-2*t/tau)
        else: residual[:,index]-=.5*np.square(tracks[i])
    noise=np.sqrt(np.maximum(0,residual))
    power=np.array([spectrum(v) for v in y])
    target=np.median(power,axis=0)
    if decay:
        from .metal import consensus
        target=consensus(power,target)
    m=dict(version=1,size=size,hits=list(starts),seconds=seconds,modes=modes,spectrum=target.tolist(),
           noise=noise.round(6).tolist(),level=envelope.round(6).tolist())
    if array:
        # 隣接する山の強弱がマイク位置で入れ替わる。合計してから位置間の中央値を取る。
        m.update(microphones=len(y),hits=[0.],broad=np.median([spectrum(v,BROAD) for v in y],axis=0).tolist())
    if metal:
        from .metal import estimate
        m["metal_bands"]=estimate(y)
        if tracks is not None: m["modal_levels"]=tracks
    return validate(m)


def save(folder,name,wav,starts,seconds,size,recorded_ir=None,noise_sample=None,*,metal=False,decay=False):
    target=filename(folder,name)
    if target.exists(): raise ValueError("同名の材質があります。別名で保存してください")
    from .recording import response
    x=read(Path(wav))
    quiet=None
    if noise_sample is not None:
        t,duration=noise_sample
        num(t,"雑音開始",0,86400)
        num(duration,"雑音秒",.02,10)
        if t+duration>len(x)/SR or any(t+duration>a+1.e-8 and t<a+seconds-1.e-8 for a in starts):
            raise ValueError("雑音は打撃の区間外で指定してください")
        quiet=x[round(t*SR):round((t+duration)*SR)]
    peaks=[] if decay else None
    profile=fit(x,starts,seconds,size,response(recorded_ir) if recorded_ir else None,quiet,
                metal=metal,decay=decay,hit_peaks=peaks)
    report=write_profile(target,name,profile)
    if decay: report["hit_peaks"]=peaks
    return report


def write_profile(target,name,profile):
    from .recording import new_file
    report=dict(material=name,path=str(target),hits=len(profile["hits"]),modes=len(profile["modes"]),
                main_hz=profile["modes"][0][0])
    with new_file(target) as staged:
        with staged.open("x",encoding="utf8") as f:
            json.dump(profile,f,ensure_ascii=False,allow_nan=False)
    return report


def waveform(m,seed):
    rng=np.random.default_rng(seed)
    frames=len(m["level"])
    n=frames*HOP
    t=np.arange(n)/SR
    y=np.zeros(n)
    centers=(np.arange(frames)+.5)*HOP/SR
    for i,(f,tau,a) in enumerate(m["modes"]):
        strength=np.interp(t,centers,m["modal_levels"][i]) if "modal_levels" in m else a*np.exp(-t/tau)
        y+=strength*np.sin(2*np.pi*f*t+rng.uniform(-np.pi,np.pi))
    # 各帯域に独立した位相を与え、測定した雑音量と全体の音量推移を適用する。
    freqs=np.fft.rfftfreq(n,1/SR)
    phases=np.exp(2j*np.pi*rng.random(len(freqs)))
    for low,high,gain in zip(BANDS,[*BANDS[1:],SR//2],np.asarray(m["noise"]).T):
        band=phases*((freqs>=low)&(freqs<high))
        band[0]=0.
        grain=np.fft.irfft(band,n)
        y+=grain/max(1.e-10,grain.std())*np.interp(t,centers,gain)
    y*=np.interp(t,centers,np.asarray(m["level"])/np.maximum(1.e-6,levels(y)))
    for step in range(3 if "microphones" in m else 1):
        if "spectrum" not in m: break
        # 乱数でばらついた共鳴の強さを補い、時間方向の音量を再度合わせる。
        key,bins=("broad",BROAD) if step>0 and "broad" in m else ("spectrum",CENTERS)
        gain=np.sqrt((np.asarray(m[key])+1.e-7)/(spectrum(y,bins)+1.e-7))
        correction=np.interp(freqs,bins,np.clip(gain,.2,4.))
        y=np.fft.irfft(np.fft.rfft(y)*correction,n)
        y*=np.interp(t,centers,np.asarray(m["level"])/np.maximum(1.e-6,levels(y)))
    y[:24]*=np.linspace(0.,1.,24)
    y[-2*HOP:]*=np.linspace(1.,0.,2*HOP)
    if "metal_bands" in m:
        from .metal import apply
        y=apply(y,m["metal_bands"],np.asarray(m["level"]))
    if "spatial_bands" in m:
        from .metal import restore_bands
        y=restore_bands(y,np.asarray(m["spatial_bands"]),np.asarray(m["level"]))
    if "calibration_db" in m:
        from .metal import match_level
        y=match_level(y,m["calibration_db"],m["calibration_weight"])
    return (.65*y/max(1.e-8,abs(y).max())).astype(np.float32)


class Measured:
    def __init__(self,profiles,seed,live):
        self.profiles=profiles
        self.base=lru_cache(maxsize=16)(lambda name,k:waveform(profiles[name],seed+k))
        self.scaled=lru_cache(maxsize=48)(self.resize)
        if live:
            for name in profiles:
                for k in range(4): self.base(name,k)

    def resize(self,name,k,scale):
        x=self.base(name,k)
        return x if scale==100 else resample_poly(x,scale,100)

    def strike(self,name,size,seed):
        scale=round(100*np.clip(size/self.profiles[name]["size"],.25,4))
        return self.scaled(name,seed%4,scale)
