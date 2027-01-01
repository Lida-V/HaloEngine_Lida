# Copyright (c) 2026 Lida
"""踊りの表情。拍・決めの番号で書いた表情を、カットの expression（秒の鍵）へ直す。

    "faces": {"1": "smile", "4": {"face": "wink_l", "beats": 1}, "8": {"mix": {"joy": .8}, "lead": .2}, "13": "none"}

    face      表情の名前（smile・joy・shy・surprised・sad・angry・wink_l・wink_r・blink、口の形 a i u e o）。none は素の顔
    strength  強さ 0〜1（既定 1）
    mix       {名前: 強さ}。face の代わりに、混ぜて使う
    beats     この拍数だけ見せて、その前の表情へ戻す。省くと、次の指定まで続ける
    lead      顔が変わり始めてから、その表情になるまでの秒（既定は拍の間隔の4割、.10〜.26）
    late      わざとずらす秒 ±0.2
"""
from . import beats
from ..film.face import TABLE

DONE = .80      # 変わる曲線（smoothstep）が 9 割に届く所。ここを拍に合わせる
NONE = ("none","素")


def read(d,s):
    """faces → 時刻の順の一覧 [dict(beat, t, mix, lead, back 戻す時刻か None)]"""
    if not isinstance(d,dict):
        raise ValueError("faces は {拍の番号: 表情} です")
    out = []
    for k,p in d.items():
        where = f"faces の {k}"
        try:
            b = float(k)
        except ValueError:
            b = -1
        if not 1<=b<len(s.t)+1:
            raise ValueError(f"{where}：拍の番号は 1〜{len(s.t)} です")
        p = p if isinstance(p,dict) else dict(face=p)
        if set(p)-{"face","strength","mix","beats","lead","late"} or ("mix" in p)==("face" in p):
            raise ValueError(f"{where}：書けるのは face か mix のどちらかと、strength・beats・lead・late です")
        if "mix" in p and "strength" in p:
            raise ValueError(f"{where}：mix には、それぞれの強さを書いてください")
        mix = p["mix"] if "mix" in p else {} if p["face"] in NONE else {p["face"]:p.get("strength",1.)}
        if not isinstance(mix,dict):
            raise ValueError(f"{where}：mix は {{表情の名前: 強さ}} です")
        for n,v in mix.items():
            if n not in TABLE:
                raise ValueError(f"{where}：表情 {n} はありません。使えるのは none・"+"・".join(x for x in TABLE if x!="n"))
            beats.number(v,0,1,f"{where} の {n} の強さ")
        gap = s.at(min(b+1,len(s.t)+1-1e-9))-s.at(b) if b+1<=len(s.t)+1 else s.end-s.at(b)
        lead = beats.number(p.get("lead",min(max(.4*gap,.10),.26)),.05,1.,f"{where} の lead")
        late = beats.number(p.get("late",0.),-.2,.2,f"{where} の late")
        n = p.get("beats")
        if n is not None:
            beats.number(n,.25,len(s.t),f"{where} の beats")
        t = s.at(b)+late
        end = None if n is None else (s.at(b+n) if b+n<len(s.t)+1 else s.end+(b+n-len(s.t)-1)*(s.end-s.t[-1]))+late
        out.append(dict(beat=b,t=t,late=late,mix={x:float(v) for x,v in mix.items()},lead=lead,back=end))
    out.sort(key=lambda q:q["t"])
    for a,b in zip(out,out[1:]):
        if b["t"]-a["t"]<.10:
            raise ValueError(f"faces の {b['beat']:g}：前の表情から {b['t']-a['t']:.2f} 秒しかありません（0.1 秒以上）")
    return out


def keys(s,start,seconds):
    """このカットに要る鍵 [dict(t カットの頭からの秒, over, 表情…)] と、検査に使う一覧 [dict(beat, cycle, t, mix, before)]"""
    if not s.faces:
        return [],[]
    turns = range(int((start-s.end)//s.L)-1,int((start+seconds-s.t[0])//s.L)+2) if s.loop else (0,)
    row,hold = [],{}
    for c in turns:
        for i,q in enumerate(s.faces):
            t = q["t"]+c*s.L
            n = s.faces[i+1]["t"]+c*s.L if i+1<len(s.faces) else s.faces[0]["t"]+(c+1)*s.L if s.loop else 1e9
            row.append(dict(t=t,lead=q["lead"],mix=q["mix"],beat=q["beat"],cycle=c+1,late=q["late"],before=hold))
            if q["back"] is None:
                hold = q["mix"]
            elif q["back"]+c*s.L<n-.05:                 # 次の表情が先に来る時は、戻さずにつなぐ
                row.append(dict(t=q["back"]+c*s.L+q["lead"],lead=q["lead"],mix=hold,beat=None))
    out,note,first = [],[],None
    for q in row:
        a = q["t"]-q["lead"]-start
        over = q["lead"]/DONE
        if a+over<=0:
            first = q["mix"]
            continue
        if a>=seconds:
            break
        if first is not None or not out:
            out.append(dict(t=0.,over=.001,**(first or {})))
            first = None
        out.append(dict(t=round(max(a,1e-3),5),over=round(over+min(a-1e-3,0),5),**q["mix"]))
        if q["beat"] is not None and a>0 and q["t"]-start<seconds:
            note.append(dict(q,t=q["t"]-start))
    if first is not None and not out:
        out.append(dict(t=0.,over=.001,**first))
    return out,note
