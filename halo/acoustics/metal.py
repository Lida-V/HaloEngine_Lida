"""金属の時間別帯域を測定。既存の振動合成に振幅だけを反映する。"""
import numpy as np
from ..sound import SR
from .measured import HOP,levels,spectrum,BROAD

WIDTH=8*HOP
PAD=(WIDTH-HOP)//2
WINDOW=np.sqrt(np.hanning(WIDTH))


def divisions(step):
    freq=np.fft.rfftfreq(WIDTH,1/SR)
    edges=1000*2.**(np.arange(-4*step,4.5*step)/step)
    # 低域で同一のFFT区間に入った境界をまとめる。
    return np.unique(np.r_[0,np.searchsorted(freq,edges)])


GROUPS=(divisions(12),divisions(3))


def decay_curve(rows,envelope,count):
    """ピーク後の対数音量を、位置間のばらつきに応じて指数減衰に近づける。"""
    from scipy.ndimage import gaussian_filter1d
    if len(rows)<2 or count<8:
        raise ValueError("金属の減衰補正には2本以上、共通区間40 ms以上が必要です")
    rms=np.array([levels(row[:count*HOP]) for row in rows])
    if np.any(rms.max(axis=1)<1.e-8):
        raise ValueError("減衰を測定できない音があります")
    db=20*np.log10(np.maximum(1.e-5,rms/rms.max(axis=1,keepdims=True)))
    center=np.median(db,axis=0)
    peak=center.argmax()
    if peak>=count-2: return envelope
    tail=center[peak:]
    # 全体の傾きを引いてから10 ms幅で平滑化。窓の端でも直線の減衰を保つ。
    t=np.arange(len(tail))
    slope=np.polyfit(t,tail,1)[0]
    trend=gaussian_filter1d(tail-slope*t,2,mode="nearest")+slope*t
    # マイクに共通のうなりや二段階の減衰を残す。無音を持ち上げない。
    variance=np.median((db[:,peak:]-tail)**2)
    weight=variance/(variance+np.mean((tail-trend)**2)+1.e-6)
    result=envelope.copy()
    shift=np.clip(trend-tail,-3.,3.)*weight
    shift[0]=0.
    result[peak:count]=np.minimum(envelope.max(),result[peak:count]*10**(shift/20))
    return result


def consensus(power,target):
    # 帯域分布の平方根どうしの距離を全ペアで平均する。
    # 位置によって強い帯域が入れ替わる場合だけ、一部の山への集中を弱める。
    root=np.sqrt(power)
    scatter=np.sum((root-root.mean(axis=0))**2)/(len(root)-1)
    adjusted=target**(1.-min(.20,scatter))
    total=adjusted.sum()
    return adjusted/total if total>1.e-12 else power.mean(axis=0)


def spatial_target(rows,*,decay=False):
    # 実測部分だけを各マイクで正規化。一部の位置だけで強い共鳴を抑えつつ
    # 節に近いマイクで消えた成分が全体から抜けないよう、中央値と幾何平均を併用。
    p=np.array([spectrum(row,BROAD) for row in rows])+1.e-9
    common=np.sqrt(np.median(p,axis=0)*np.exp(np.log(p).mean(axis=0)))
    if decay: return consensus(p,common).tolist()
    return (common/common.sum()).tolist()


def calibrate(profile,rows):
    """正規化した音量推移を位置間で平均し、合成ごとの音量の偏りを補う。"""
    if len(rows)<3:
        raise ValueError("個体校正は3本以上のマイクで測定してください")
    rms=np.stack([levels(x) for x in rows])
    db=20*np.log10(np.maximum(rms/rms.max(axis=1,keepdims=True),1.e-4))
    # 少数の極端な位置の影響を抑えつつ、打点の違いによる幅は残す。
    center=np.median(db,axis=0)
    goal=center+np.clip(db-center,-6.,6.).mean(axis=0)
    # マイク間でばらつく時刻の補正は弱め、推定側だけの局所的な変化を抑える。
    spread=np.median(abs(db-center),axis=0)
    profile["calibration_db"]=goal.round(5).tolist()
    profile["calibration_weight"]=(1/(1+(spread/2)**2)).round(5).tolist()
    power=np.array([spectrum(x,BROAD) for x in rows])
    target=np.sqrt(power).mean(axis=0)**2
    # 過剰に平坦な目標を避けるため、位置間で共通する成分に重みを置く。
    target=.25*target/target.sum()+.75*np.asarray(profile["spatial_bands"])
    profile["spatial_bands"]=target.tolist()


def match_level(y,db,weight):
    n=len(db)*HOP
    # 始端のフェード分を除く。末尾が不足する場合は共通する完全な窓だけを使う。
    onset=int(np.argmax(abs(y)>=.12*np.max(abs(y))))
    n=min(n,(len(y)-onset)//HOP*HOP)
    if n<2*HOP: return y
    frame=levels(y[onset:onset+n])
    relative=20*np.log10(np.maximum(frame/max(1.e-8,frame.max()),1.e-4))
    gain=np.clip(np.asarray(db[:len(frame)])-relative,-6.,6.)
    gain*=np.asarray(weight[:len(gain)])
    centers=onset+(np.arange(len(frame))+.5)*HOP
    return y*10**(np.interp(np.arange(len(y)),centers,gain)/20)


def restore_bands(y,target,envelope):
    # 短い減衰で時間別補正後に変わった帯域の総量を、時間包絡と交互に合わせる。
    freq=np.fft.rfftfreq(len(y),1/SR)
    group=np.searchsorted(np.sqrt(BROAD[1:]*BROAD[:-1]),freq)
    centers=(np.arange(len(envelope))+.5)*HOP
    samples=np.arange(len(y))
    for _ in range(4):
        z=np.fft.rfft(y)
        p=np.bincount(group,abs(z)**2,minlength=len(BROAD))
        p/=max(p.sum(),1.e-20)
        gain=np.sqrt((target+1.e-7)/(p+1.e-7))
        y=np.fft.irfft(z*np.clip(gain,.2,4.)[group],len(y))
        y*=np.interp(samples,centers,envelope/np.maximum(levels(y),1.e-7))
    y[:10]*=np.linspace(0.,1.,10)
    y[-HOP:]*=np.linspace(1.,0.,HOP)
    return y


def transform(x):
    frames=np.lib.stride_tricks.sliding_window_view(np.pad(x,PAD),WIDTH)[::HOP]
    return np.fft.rfft(frames*WINDOW)


def estimate(rows):
    # マイクごとのレベル差を除き、帯域のエネルギーの中央値を使う。位相は記録しない。
    powers=[[] for _ in GROUPS]
    for row in rows:
        p=abs(transform(row))**2
        for series,g in zip(powers,GROUPS):
            series.append(np.add.reduceat(p,g,axis=1))
    return [(np.sqrt(np.median(series,axis=0))/WIDTH).round(9).tolist() for series in powers]


def validate(data,count):
    if not isinstance(data,list) or len(data)!=len(GROUPS):
        raise ValueError("金属の時間別帯域は2組必要です")
    for track,g in zip(data,GROUPS):
        a=np.asarray(track)
        if (a.shape!=(count,len(g)) or a.dtype.kind not in "iuf" or not np.isfinite(a).all()
                or a.min()<0 or a.max()>1 or not a.any()):
            raise ValueError("金属の時間別帯域を確認してください")


def apply(y,tracks,envelope):
    # 広い帯域、細い共鳴、広い帯域の順で少しずつ近づけ、元の振動を残す。
    y=y/max(1.e-8,levels(y).max())
    centers=(np.arange(len(envelope))+.5)*HOP
    for index in (1,0,1):
        track,g=tracks[index],GROUPS[index]
        z=transform(y)
        p=abs(z)**2
        target=np.square(np.asarray(track)*WIDTH)
        gain=np.sqrt(target/np.maximum(1.e-10,np.add.reduceat(p,g,axis=1)))
        z*=np.repeat(np.clip(gain,.1,10.)**.25,np.diff(np.r_[g,z.shape[1]]),axis=1)
        frames=np.fft.irfft(z)*WINDOW
        buf=np.zeros(len(y)+2*PAD)
        for j in range(0,WIDTH,HOP):
            buf[j:j+len(y)]+=frames[:,j:j+HOP].ravel()
        y=buf[PAD:-PAD]*(2*HOP/WIDTH)
        y*=np.interp(np.arange(len(y)),centers,envelope/np.maximum(1.e-6,levels(y)))
    y[:10]*=np.linspace(0.,1.,10)
    y[-HOP:]*=np.linspace(1.,0.,HOP)
    return y
