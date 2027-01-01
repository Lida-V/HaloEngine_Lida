"""単発音の比較。発音時刻と発音後の相対的な特性を分ける。"""
import json
import tempfile
from pathlib import Path
import numpy as np
from scipy.signal import find_peaks
from ..sound import read,SR


def measure(x,offset,seconds):
    if not np.isfinite([offset,seconds]).all() or offset<0 or not .05<=seconds<=10:
        raise ValueError("比較範囲は開始0秒以上、長さ0.05〜10秒")
    i=round(offset*SR)
    y=x[i:i+round(seconds*SR)].astype(float)
    if len(y)<.05*SR or not np.isfinite(y).all() or not np.any(y):
        raise ValueError("比較区間が短すぎるか無音・非有限です")
    onset=int(np.argmax(abs(y)>=.12*np.max(abs(y))))
    tail=y[onset:]
    if len(tail)<.04*SR: raise ValueError("打撃後の比較区間を40 ms以上にしてください")
    # 打音冒頭の広帯域雑音を避ける。主ピークは最低の固有振動とは限らない。
    stable=tail[round(.006*SR):]
    length=max(len(stable),SR)
    spectrum=abs(np.fft.rfft(stable*np.hanning(len(stable)),n=length))
    freqs=np.fft.rfftfreq(length,1/SR)
    bins=find_peaks(spectrum,distance=max(1,round(25/freqs[1])))[0]
    bins=bins[(freqs[bins]>=40)&(freqs[bins]<=18000)]
    if not len(bins) or max(spectrum[bins])<1e-10: raise ValueError("共鳴ピークを特定できません")
    dominant=bins[np.argsort(spectrum[bins])[::-1][:5]]
    # 区間末尾の打ち切りで架空の減衰が生じないよう、窓RMSが20dB下がって30ms続くまで測る。
    frame=round(.005*SR)
    power=np.mean(tail[:len(tail)//frame*frame].reshape(-1,frame)**2,axis=1)
    peak=int(power.argmax())
    fall=np.flatnonzero(np.convolve((power<.01*power[peak]).astype(int),np.ones(6),mode="valid")==6)
    fall=fall[fall>peak]
    return dict(offset_s=offset,onset_s=(i+onset)/SR,relative_s=onset/SR,
                peaks_hz=freqs[dominant].tolist(),fall20_s=float((fall[0]-peak)*frame/SR) if len(fall) else None,
                window_s=len(y)/SR)


def distance(left,right,a,b):
    # 打撃開始をそろえて同じ長さで照合。帯域ごとのエネルギー比と時間変化を分ける。
    def tail(x,info):
        return x[round(info["onset_s"]*SR):round((info["offset_s"]+info["window_s"])*SR)].astype(float)
    u,v=tail(left,a),tail(right,b)
    hop=SR//200
    n=min(len(u),len(v))//hop*hop
    def features(x):
        y=x[:n]
        power=np.mean(y.reshape(-1,hop)**2,axis=1)
        envelope=10*np.log10(np.maximum(power/max(1e-14,power.max()),1.e-6))
        # 1/3オクターブ。帯域の境目でピークが移っても、個別のピーク差は別に残す。
        hz=np.fft.rfftfreq(n,1/SR)
        edges=1000*2.**((np.arange(-14,14)-.5)/3)
        energy=np.histogram(hz,edges,weights=abs(np.fft.rfft(y))**2)[0]
        total=float(energy.sum())
        if total<=0: raise ValueError("比較する帯域のエネルギーがありません")
        return energy/total,envelope
    p,e=features(u)
    q,f=features(v)
    return dict(band_distance=float(.5*np.abs(p-q).sum()),envelope_mae_db=float(np.mean(abs(e-f))),
                compared_s=n/SR)


def _report(path):
    """従来の比較報告には種類を示す印がないため、保存内容で見分ける。"""
    try:
        row=json.loads(path.read_text("utf-8-sig"))
    except (ValueError,RecursionError):
        return False
    if not isinstance(row,dict) or set(row)!={"reference","candidate","difference"}:
        return False
    for k in ("reference","candidate"):
        if not isinstance(row[k],dict) or not {"peaks_hz","onset_s","window_s"}<=row[k].keys():
            return False
    return isinstance(row["difference"],dict) and {"onset_ms","peak_hz"}<=row["difference"].keys()


def compare(paths,start,seconds,out,*,scene=None):
    from ..portable import _output_state,_publish
    out=Path(out)
    path=out/"comparison.json"
    if out.is_symlink() or (hasattr(out,"is_junction") and out.is_junction()):
        raise ValueError(f"比較報告の出力先にリンクは使えません: {path}")
    before=_output_state(path)
    paths=tuple(map(Path,paths))
    sources=paths if scene is None else (*paths,Path(scene))
    if before is not None:
        if any(path.samefile(p) for p in sources) or not _report(path):
            raise ValueError(f"比較報告が作品や別のファイルと重なります。--out を変更してください: {path}")
    # 録音全体を二度読みせず、入力リンクの実体が途中で替わった場合も調べる。
    def state(p):
        s=p.stat()
        return s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns
    initial={p:state(p) for p in sources}
    left,right=(read(p) for p in paths)
    a,b=measure(left,start[0],seconds),measure(right,start[1],seconds)
    delta=dict(onset_ms=1000*(b["relative_s"]-a["relative_s"]),
               peak_hz=b["peaks_hz"][0]-a["peaks_hz"][0],fall20_ms=None)
    if a["fall20_s"] is not None and b["fall20_s"] is not None:
        delta["fall20_ms"]=1000*(b["fall20_s"]-a["fall20_s"])
    delta.update(distance(left,right,a,b))
    result=dict(reference=a,candidate=b,difference=delta)
    out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out,prefix=".halo-compare-") as tmp:
        staging=Path(tmp)
        (staging/path.name).write_text(json.dumps(result,indent=2,allow_nan=False),"utf8")
        for p,old in initial.items():
            if not p.is_file() or state(p)!=old:
                raise ValueError(f"比較中に入力が変更されました: {p}")
        _publish(staging,{path:before},{})
    return dict(report=str(path),**result)
