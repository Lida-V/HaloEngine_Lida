# Copyright (c) 2026 Lida
"""決めの姿勢。腕は、胸から見た関節の角度（度）で書くので、体型が変わっても同じ形になる。

    "L"・"R": [上げ, 向き, ひねり, ひじ, 前腕, 手首]
        上げ    真下 0・真横や真正面 90・真上 180
        向き    横 0・正面 90・後ろ -90（体の前を越えて反対側へは 90 より大きく）
        ひねり  上腕の軸まわり。内へ回すと正（下げた腕を内へ回すと、曲げた前腕が腹の前へ来る）
        ひじ    まっすぐ 0
        前腕    手のひらの向き。内へ回す（回内）と正
        手首    手のひら側へ曲げると正
    "hand": 手の形（relax・open・fist・peace・cat）。左右を変えるなら ["open", "fist"]（左, 右）
    "hips"・"chest"・"head": [左へひねる, 左を上げる, 前へ倒す]。head は [左を向く, 左へかしげる, 前へ倒す]
角度のゼロと範囲は motion_studio/joints.json と同じ。"""
import math

ARM = ("上げ","向き","ひねり","ひじ","前腕","手首")
RANGE = ((0,178),(-60,140),(-85,95),(0,145),(-85,80),(-60,65))
BODY = dict(hips=((-25,25),(-14,14),(-15,25)),chest=((-45,45),(-25,25),(-25,35)),head=((-70,70),(-30,30),(-35,40)))
HANDS = ("relax","open","fist","peace","cat")
LIBRARY = {
    "groove": None,      # 拍に合わせて小さく振る腕（build.groove）
    "down": dict(L=[10,40,8,14,8,4],R=[10,40,8,14,8,4]),
    "open": dict(L=[78,12,-25,22,-42,-12],R=[78,12,-25,22,-42,-12],hand="open",chest=[0,0,-6],head=[0,0,-5]),
    "high": dict(L=[150,28,-20,24,6,-10],R=[150,28,-20,24,6,-10],hand="open",chest=[0,0,-8],head=[0,0,-9]),
    "sky.R": dict(L=[24,20,30,62,10,4],R=[158,38,-15,14,20,-6],hand=["relax","open"],hips=[0,6,0],chest=[4,-9,-4],head=[-14,6,-12]),
    "sky.L": dict(L=[158,38,-15,14,20,-6],R=[24,20,30,62,10,4],hand=["open","relax"],hips=[0,-6,0],chest=[-4,9,-4],head=[14,-6,-12]),
    "cheer": dict(L=[72,42,-52,104,-6,4],R=[72,42,-52,104,-6,4],hand="fist",chest=[0,0,-3]),
    "cat": dict(L=[46,68,-8,112,44,34],R=[46,68,-8,112,44,34],hand="cat",chest=[0,0,6],head=[0,10,-2]),
    "swing.R": dict(L=[52,70,20,58,16,6],R=[62,-8,-10,26,-10,-8],hand="open",hips=[8,-5,0],chest=[-16,5,0],head=[10,0,0]),
    "swing.L": dict(L=[62,-8,-10,26,-10,-8],R=[52,70,20,58,16,6],hand="open",hips=[-8,5,0],chest=[16,-5,0],head=[-10,0,0]),
    "wrap": dict(L=[40,78,38,84,26,8],R=[40,78,38,84,26,8],hand="relax",chest=[0,0,3]),
}


def check(p,where):
    """名前か辞書 → 姿勢の辞書。groove は None"""
    def fail(why):
        raise ValueError(f"{where}　{why}")
    if isinstance(p,str):
        if p not in LIBRARY:
            fail(f"姿勢 {p} はありません。使えるのは "+"・".join(LIBRARY))
        if LIBRARY[p] is None:
            return None
        p = dict(LIBRARY[p],name=p)
    if not isinstance(p,dict) or set(p)-{"L","R","hand","hips","chest","head","like","name"}:
        fail("姿勢は L・R・hand・hips・chest・head・like で書いてください")
    q = {}
    if "like" in p:
        q = check(p["like"],where)
        if q is None:
            fail("like に groove は使えません")
    q = dict(q)|{k:v for k,v in p.items() if k!="like"}
    if not {"L","R"}<=q.keys():
        fail("L と R の両方が要ります（like で元の姿勢を選べば、変える所だけで足ります）")
    def nums(v,rng,what,names):
        if not isinstance(v,(list,tuple)) or len(v)!=len(rng):
            fail(f"{what} は {'・'.join(names)} の{len(rng)}個です")
        for x,(lo,hi),n in zip(v,rng,names):
            if type(x) not in (int,float) or not math.isfinite(x) or not lo<=x<=hi:
                fail(f"{what} の {n} は {lo}〜{hi} 度です")
    for sd in "LR":
        nums(q[sd],RANGE,sd,ARM)
    for k,rng in BODY.items():
        if k in q:
            nums(q[k],rng,k,("ひねり","左を上げる","前へ"))
    h = q.get("hand","relax")
    h = [h,h] if isinstance(h,str) else h
    if not isinstance(h,(list,tuple)) or len(h)!=2 or any(x not in HANDS for x in h):
        fail("hand は "+"・".join(HANDS))
    q["hand"] = list(h)
    return q
