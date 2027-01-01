# Copyright (c) 2026 Lida
"""拍の列。等間隔・途中で変わる速さ・秒の並びを、拍ごとの時刻（秒）へそろえる。拍の番号は1から数える。

    {"bpm": 116, "count": 16, "first": 0.8}                  等間隔
    {"tempo": [[1, 100], [9, 132]], "count": 16}              9拍目から毎分132。"ramp": true なら、その間をなめらかに変える
    {"times": [0.8, 1.3, 1.9, …], "end": 9.0}                 秒を並べる。end は最後の拍が終わる時刻（くり返しの長さ）
"""
import math

KEYS = {"bpm","tempo","times","count","first","end","ramp"}


def fail(why):
    raise ValueError("拍　"+why)


def number(v,lo,hi,what):
    if type(v) not in (int,float) or not math.isfinite(v) or not lo<=v<=hi:
        fail(f"{what} は {lo}〜{hi}")
    return float(v)


def read(d):
    """→ (拍ごとの時刻 [N], 最後の拍が終わる時刻)"""
    if not isinstance(d,dict) or set(d)-KEYS:
        fail("項目は "+"・".join(sorted(KEYS)))
    if sum(k in d for k in ("bpm","tempo","times"))!=1:
        fail("bpm・tempo・times のどれか1つで指定してください")
    if "times" in d:
        if set(d)-{"times","end"}:
            fail("times と一緒に使えるのは end だけです")
        t = d["times"]
        if not isinstance(t,list) or not 2<=len(t)<=512:
            fail("times は2〜512個の秒です")
        t = [number(v,0,600,"times") for v in t]
        end = number(d["end"],0,600,"end") if "end" in d else t[-1]+(t[-1]-t[-2])
    else:
        n = d.get("count")
        if type(n) is not int or not 2<=n<=512:
            fail("count は2〜512の整数です")
        rows = d["tempo"] if "tempo" in d else [[1,d["bpm"]]]
        if not isinstance(rows,list) or not rows or any(not isinstance(r,list) or len(r)!=2 or type(r[0]) is not int for r in rows):
            fail("tempo は [拍の番号, 毎分の拍数] の並びです")
        if rows[0][0]!=1 or any(b[0]<=a[0] for a,b in zip(rows,rows[1:])) or rows[-1][0]>n:
            fail("tempo は1拍目から、番号の順に書いてください")
        rows = [(k,number(v,40,220,"毎分の拍数")) for k,v in rows]
        t = [number(d.get("first",0.),0,60,"first")]
        for k in range(1,n+1):              # k 拍目から次の拍までの長さ
            i = max(j for j,r in enumerate(rows) if r[0]<=k)
            v = rows[i][1]
            if d.get("ramp") and i+1<len(rows):
                a,b = rows[i],rows[i+1]
                v = a[1]+(b[1]-a[1])*(k-a[0])/(b[0]-a[0])
            t.append(t[-1]+60/v)
        end = t.pop()
        if "end" in d:
            fail("end は times と一緒に使います")
    gaps = [b-a for a,b in zip(t,t[1:]+[end])]
    if min(gaps)<.18:
        k = gaps.index(min(gaps))+1
        fail(f"{k} 拍目の長さが {min(gaps):.3f} 秒です。0.18秒以上あけてください（足を踏みかえる時間が足りません）")
    return t,end
