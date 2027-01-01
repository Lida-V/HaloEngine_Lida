# Copyright (c) 2026 Lida
"""MP23・24。着いた足の底が、床に対してコマごとにどちらへ何mm動いたかを、最終姿勢の面から向きつきで測る。"""
import numpy as np
from ..core.coords import m_to_mm,mm_to_m
from ..move.audit import frame_data
from ..move.tools import runs
from . import contact
from .decks import Floors,continuous

EDGE_S = .085           # 着く・離れる瞬間は足が転がるので、この秒数だけ除く【仮】
SPEED_MM_S = 120.       # move/check.py の 1コマ5mm（24コマ/秒）と同じ速さ
DRIFT_MM = 15.          # 1回の接地の中で、ゆっくり流れた合計【仮】


def steps(s,p,rows):
    """{side: (支持 (F,), 動き (F,3) 世界の m。前のコマから。測れないコマは nan, 足場 (F,))}"""
    sources,groups = contact.samples(s)
    driven = {k:np.broadcast_to(np.ravel(a),(p.F,)) for k,a in s.base.drive(p.D).items()}
    floors = Floors(s.world)
    out = {sd:(np.zeros(p.F,bool),np.full((p.F,3),np.nan),[None]*p.F) for sd in "LR" if groups[sd]}
    previous = {}
    for row in rows:
        f = row["frame"]
        if not f or rows[f-1]["shot"]!=row["shot"]:
            previous.clear()
        M,w = frame_data(s,p,p.shots[row["shot"]],f,driven)
        need = {k for sd in out for k,_ in groups[sd]}
        vertices = {k:sources[k].vertices(M,w) for k in need}
        for sd,(on,move,deck) in out.items():
            on[f] = sd in row["foot_contact"]
            if not on[f]:
                previous.pop(sd,None)
                continue
            xyz = np.concatenate([vertices[k][ids] for k,ids in groups[sd]])
            _,gap,info,local,scale = floors.below(xyz,f/p.fps)
            deck[f] = info["platform"]
            band = gap<=gap.min()+mm_to_m(contact.LIMIT_MM)
            old = previous.get(sd)
            if old is not None and old[0]==deck[f]:
                common = band & old[2]
                if deck[f] is not None:
                    common &= continuous(old[1],local)
                if common.any():
                    move[f] = scale*np.median(local[common]-old[1][common],axis=0)
            previous[sd] = deck[f],local.copy(),band
    return out


def slips(track,fps):
    """着く・離れる前後を除いた区間で、速く滑った所と、ゆっくり流れた合計を返す。"""
    events = []
    edge = max(1,int(round(EDGE_S*fps)))
    limit = SPEED_MM_S/fps
    for sd,(on,move,_) in track.items():
        for a,b in runs(on):
            # 動画の端で始まる・終わる接地は、そこで着いた・離れたのではない
            lo = a+(edge+1 if a else 1)
            hi = b-(edge if b<len(on) else 0)
            if hi<=lo:
                continue
            v = np.nan_to_num(m_to_mm(move[lo:hi,:2]))
            size = np.linalg.norm(v,axis=1)
            for i,j in runs(size>limit):
                f = lo+i+int(size[i:j].argmax())
                events.append(dict(kind="slide",bone="Foot."+sd,first=int(lo+i),last=int(lo+j-1),frame=int(f),
                                   value=round(float(size[f-lo]),3),limit=round(limit,3),unit="mm/コマ",span=[int(a),int(b-1)]))
            path = np.vstack([np.zeros(2),np.cumsum(v,axis=0)])
            total = np.linalg.norm(path-path[0],axis=1)
            if total.max()>DRIFT_MM and not any(e["span"]==[a,b-1] and e["bone"]=="Foot."+sd for e in events):
                f = lo-1+int(total.argmax())
                events.append(dict(kind="drift",bone="Foot."+sd,first=int(lo),last=int(hi-1),frame=int(f),
                                   value=round(float(total.max()),3),limit=DRIFT_MM,unit="mm",span=[int(a),int(b-1)]))
    return events
