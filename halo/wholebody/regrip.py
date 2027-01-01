# Copyright (c) 2027 Lida
"""保持できていた手から物が滑ったときの握り直し。時間の単位は秒。"""
import numpy as np

from ..move.tools import ss


def response(drive,loss,fps,*,delay=.05,duration=.1,window=None):
    """指定区間で最初の保持喪失に1回応答。握力上限と手首の指定はそのまま使う。"""
    if window is None:
        window = (0.,len(drive)/fps)
    if (np.shape(window)!=(2,) or not 0.<=window[0]<window[1]<np.inf
            or not 0.<=delay<np.inf or not 0.<duration<np.inf):
        raise ValueError("握り直しの検出区間、反応の遅れと閉じる時間を確認してください")
    close = np.asarray(drive,float)
    t = np.arange(len(close))/fps
    for f in np.flatnonzero((loss>=window[0])&(loss<window[1])):
        # 完全に手を開く指示をまたがない。次の開放に向けて元の指定へ戻す。
        opened = np.flatnonzero(close[f:]<=0.)
        end = f+int(opened[0]) if len(opened) else len(close)
        start = float(loss[f]+delay)
        if end<len(close) and start+duration>=t[end]:
            continue
        blend = ss(start,start+duration,t)
        if end<len(close):
            blend *= 1.-ss(t[end]-duration,t[end],t)
        if not np.any((close<1.)&(blend>0.)):
            continue
        return close+(1.-close)*blend,dict(frame=int(f),loss_s=float(loss[f]),start_s=start,
                                         end=int(end),caught=None)
    return close,None


def assess(data,attempts,fps):
    """力を負担した状態が60 ms以上続くこと。床で止まった棒は成功に含めない。"""
    count = int(np.ceil(.06*fps))
    floor = next((i for i,events in enumerate(data["events"]) if "floor" in events),len(data["events"]))
    for side,row in attempts.items():
        row["caught"] = None
        j = data["sides"].index(side)
        start = max(row["frame"]+1,int(np.ceil(row["start_s"]*fps)))
        # 反応より前に別の手や元の指定で保持を回復した場合を除外。
        if data["stable"][row["frame"]+1:start,j].any():
            continue
        end = min(floor,row["end"])
        loaded = data["stable"][:,j] & (data["squeeze_N"][:,j]>1.e-5)
        for f in range(start,end-count+1):
            if loaded[f:f+count].all():
                row["caught"] = f
                break
    data["regrip"] = attempts


def relax(row,drive,gap,fps):
    """取り逃して棒が手を離れた後は、空の手で柄を握り続けない。"""
    if row["caught"] is not None or "relax" in row:
        return None
    last = row["end"]
    near = np.flatnonzero(gap[:last]<45.)
    first = max(int(np.ceil(row["start_s"]*fps)),int(near[-1]+1) if len(near) else 0)
    if first+1>=last:
        return None
    close = np.array(drive,float)
    close[first:last] *= 1.-ss(0.,.14,np.arange(last-first)/fps)
    row["relax"] = first
    return close
