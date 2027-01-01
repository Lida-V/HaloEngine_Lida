"""単発の実測応答を束ねる。校正信号を使う場合も位相を平均しない。"""
from pathlib import Path
import numpy as np
from scipy.signal import firwin2,oaconvolve,welch
from ..sound import SR,read
from .measured import fit,filename,write_profile,HOP,validate
from .recording import write_new_wav


def _aligned(takes):
    if not 1<=len(takes)<=32: raise ValueError("単発音は1〜32本")
    rows=[]
    for x in takes:
        if x.ndim!=1 or not .02*SR<=len(x)<=2*SR or not np.isfinite(x).all():
            raise ValueError("単発音は20 ms〜2秒のモノラルで指定してください")
        peak=np.max(abs(x))
        if peak<1.e-8: raise ValueError("無音のマイクがあります")
        start=np.argmax(abs(x)>=.12*peak)
        if len(x)-start<.015*SR: raise ValueError("立ち上がり後の録音が短すぎます")
        rows.append(x[start:]/peak)
    # 記録の短い応答にも分析窓を確保し、マイク間の時間差で別の音を混ぜない。
    n=max(SR//10,min(map(len,rows)))
    return np.stack([np.pad(row[:n],(0,max(0,n-len(row)))) for row in rows]),min(map(len,rows))


def aligned(takes):
    return _aligned(takes)[0]


def profile(takes,size,*,metal=False,spatial=False,decay=False,calibrate=False):
    rows,common=_aligned(takes)
    decay=decay or calibrate
    spatial=spatial or decay
    if spatial and (len(rows)<2 or common<8*HOP):
        raise ValueError("金属の位置別補正にはマイク2本以上、打撃後の共通区間40 ms以上が必要です")
    n=len(rows[0])
    starts=[i*n/SR for i in range(len(rows))]
    m=fit(rows.ravel(),starts,n/SR,size,array=len(rows)>1,metal=metal or spatial)
    if spatial:
        from .metal import spatial_target,decay_curve
        m["spatial_bands"]=spatial_target(rows[:,:common//HOP*HOP],decay=decay)
        if decay:
            m["level"]=decay_curve(rows,np.array(m["level"]),common//HOP).round(7).tolist()
        if calibrate:
            from .metal import calibrate as adjust
            adjust(m,rows[:,:common//HOP*HOP])
        validate(m)
    return m


def choose_profile(takes,size,checks):
    """推定に含めなかった追加マイクで旧版と校正版を比較。悪化があれば旧版を残す。"""
    from .measured import waveform
    from .compare import distance,measure
    if not checks: raise ValueError("校正判定用の録音を指定してください")
    models=[profile(takes,size,decay=True,calibrate=c) for c in (False,True)]
    scores=[]
    for m in models:
        errors=[]
        for seed in range(4):
            y=waveform(m,seed)
            for x in checks:
                t=min(len(x),len(y))/SR
                a,b=measure(x,0,t),measure(y,0,t)
                delta=distance(x,y,a,b)
                errors.append((delta["band_distance"],delta["envelope_mae_db"],abs(a["peaks_hz"][0]-b["peaks_hz"][0])))
        scores.append(np.median(errors,axis=0))
    use=bool(np.all(scores[1]<=scores[0]) and np.any(scores[1]<scores[0]))
    return models[int(use)],dict(calibrated=use,metrics=["band_distance","envelope_mae_db","peak_hz"],
                                 baseline=scores[0].tolist(),candidate=scores[1].tolist())


def save_array(folder,name,paths,size,*,metal=False,spatial=False,decay=False,calibrate=False,checks=None):
    target=filename(folder,name)
    if not 1<=len(paths)<=32 or len(set(Path(p).resolve() for p in paths))!=len(paths):
        raise ValueError("異なる単発音ファイルを指定してください")
    takes=[]
    for p in paths:
        x=read(Path(p),channels=True)
        takes.extend(x.T if x.ndim==2 else [x])
        if len(takes)>32: raise ValueError("収録マイクは合計32本までです")
    if len(takes)<2: raise ValueError("2チャンネル以上の収録が必要です")
    info={}
    if checks:
        all_paths=[Path(p).resolve() for p in [*paths,*checks]]
        if len(set(all_paths))!=len(all_paths): raise ValueError("推定と判定には別の録音を使ってください")
        refs=[]
        for p in checks:
            x=read(Path(p),channels=True)
            refs.extend(x.T if x.ndim==2 else [x])
            if len(refs)>32: raise ValueError("判定マイクは合計32本までです")
        m,info["comparison"]=choose_profile(takes,size,refs)
    else:
        m=profile(takes,size,metal=metal,spatial=spatial,decay=decay,calibrate=calibrate)
    return dict(write_profile(target,name,m),microphones=m["microphones"],**info)


def curve(source,target):
    # 低域で空の区間を作らず、中高域は1/12オクターブまで分ける。
    bins=1000*2.**(np.r_[np.arange(-50,-28,2),np.arange(-28,51)]/12)
    edges=np.sqrt(bins[:-1]*bins[1:])
    def powers(x):
        if x.ndim!=1 or len(x)<.04*SR or not np.isfinite(x).all() or not np.any(x):
            raise ValueError("校正音は40 ms以上の広帯域音を指定してください")
        # インパルスが先頭にある場合も測れるよう、窓の半分だけ余白を付ける。
        hz,p=welch(np.pad(x.astype(float),2048),SR,nperseg=4096,noverlap=3072,nfft=16384,detrend=False)
        group=np.searchsorted(edges,hz)
        avg=np.bincount(group,p)/np.bincount(group)
        return avg/max(1.e-30,avg.max())
    a,b=map(powers,(source,target))
    ok=(a>1.e-6)&(b>1.e-6)
    if np.diff(np.log2(np.r_[bins[0],edges,bins[-1]]))[ok].sum()<1.5:
        raise ValueError("校正音の共通帯域が不足しています")
    db=np.zeros_like(a)
    db[ok]=10*np.log10(b[ok]/a[ok])
    db[ok]-=np.median(db[ok])
    return bins,np.clip(db,-18.,18.)


def correct(x,cal):
    if not len(x) or not np.isfinite(x).all() or not x.any(): raise ValueError("入力が無音または不正です")
    hz,db=cal
    h=firwin2(4097,np.r_[0,hz,SR/2],10.**(np.r_[db[0],db,0.]/20),fs=SR)
    y=oaconvolve(x,h,mode="same")
    return y*min(np.linalg.norm(x)/max(1.e-20,np.linalg.norm(y)),.98/max(1.e-20,abs(y).max()))


def match(wav,source,target,out):
    if not out: raise ValueError("--out に新しいWAV名を指定してください")
    cal=curve(read(Path(source)),read(Path(target)))
    y=correct(read(Path(wav)),cal)
    dest=Path(out)
    write_new_wav(dest,y)
    return dict(wav=str(dest),hz=cal[0].tolist(),gain_db=cal[1].tolist())
