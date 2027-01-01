# Copyright (c) 2026 Lida
"""足の運び。1拍に1つずつ書いた指示から、足を置く場所・向き・体重・体の向きを決める。長さは脚の長さに対する比。

    "R side"  右足を右へ出して体重を移す     "L close"  左足を寄せて体重を移す
    "front" "back" 前・後ろ    "cross" "behind" 前・後ろへ交差    "place" その場で踏む
    "R tap"  体重を移さず足先だけ着く。"R tap side"・"R heel front" のように向きと、かかとで着く指定
    "L shift"  足を動かさず体重だけ移す     "hold"  足も体重もそのまま
    "R side turn 90"  左へ90度（右は負）体の向きを変えながら踏む     "R side .5"  歩幅の指定
    "R around 45"  前にある1点（2人で踊る時は、2人の真ん中）を見たまま、そのまわりを左回りに45度進む（負は右回り）。
                   次の足は "L close" か "L around 0" で寄せる。1人の踊りでは "R around 45 .5" のように、点までの距離も書く
    "L spin 360"  左足の前で回る。次の拍を "-" にすると、その間も回り続ける
    ["R side", "L close"]  1拍を2つに分けて踏む
    "jump"  両足で跳び、拍で着く。"jump front"（back・left・right）、"jump wide" 足を開いて着く、"jump turn 180"、"jump high .12"
    "down"  拍で深くしゃがみきる。"down .45" 腰を下げる量。"down hand R"（L・both）で、拍に指先を床へつく。次の "hold" の間もそのまま
    "up"    しゃがんだ姿勢から、拍で立ち上がる
"""
import math
import numpy as np

SIZE = dict(side=.36,front=.34,back=.29,cross=.30,behind=.28,close=0.,place=0.,tap=.05)
WAY = tuple(k for k in SIZE if k!="tap")
OTHER = dict(L="R",R="L")
SPAN = .18      # 1歩に要る時間の下限 秒
LEAP = .42      # 跳ぶのに要る、前の拍からの時間の下限 秒
DEEP = dict(plain=.30,hand=.46)         # しゃがむ深さの既定
TOGETHER = .54                          # 2人の立つ位置の間の既定 m（pair.GAP と同じ）
AIM = dict(front=.22,back=.18,left=.26,right=.26)       # 跳んで動く距離の既定


def parse(s,where):
    """1つの指示 → 辞書"""
    def fail(why):
        raise ValueError(f"{where}　{why}")
    if s in ("hold","-"):
        return dict(kind="hold" if s=="hold" else "keep")
    if not isinstance(s,str) or not s.split():
        fail("足の指示は \"R side\" のように書いてください")
    w = s.split()
    if w[0] in ("jump","down","up"):
        return _both(s,w[0],w[1:],fail)
    if w[0] not in OTHER:
        fail(f"「{s}」の先頭は L か R、または jump・down・up です（hold・- は単独）")
    q,w = dict(foot=w[0],kind="step",turn=0.),w[1:]
    while w:
        k = w.pop(0)
        if k in ("tap","heel"):
            q["kind"],q["heel"] = "tap",k=="heel"
        elif k in WAY:
            if "to" in q:
                fail(f"「{s}」に行き先が2つあります")
            q["to"] = k
        elif k=="around":
            if "to" in q:
                fail(f"「{s}」に行き先が2つあります")
            try:
                q["to"],q["turn"] = k,float(w.pop(0))
            except (IndexError,ValueError):
                fail(f"「{s}」の around の後に、進む角度（度）が要ります")
            if abs(q["turn"])>75:
                fail(f"「{s}」の around は、1歩で ±75 度までです")
        elif k=="shift":
            q["kind"] = "shift"
        elif k in ("turn","spin"):
            try:
                q["turn"] = float(w.pop(0))
            except (IndexError,ValueError):
                fail(f"「{s}」の {k} の後に角度（度）が要ります")
            if k=="spin":
                q["kind"] = "spin"
        else:
            try:
                q["size"] = float(k)
            except ValueError:
                fail(f"「{s}」の {k} は知らない言葉です")
    if not math.isfinite(q["turn"]) or abs(q["turn"])>(1080 if q["kind"]=="spin" else 200):
        fail(f"「{s}」の角度は、踏みかえは ±200、spin は ±1080 度までです")
    if q["kind"]=="spin" and (abs(q["turn"])<90 or "to" in q):
        fail(f"「{s}」の spin は90度以上で、行き先は書けません")
    if q["kind"]=="step" and "to" not in q:
        fail(f"「{s}」に行き先（"+"・".join(WAY)+"）が要ります")
    if not 0<=q.get("size",0)<=(1.6 if q.get("to")=="around" else .75):
        fail(f"「{s}」の歩幅は 0〜0.75（脚の長さに対する比）です")
    return q


def _both(s,kind,w,fail):
    """両足でする動き（跳ぶ・しゃがむ・立つ）"""
    q = dict(kind=kind,turn=0.,foot=None)
    def num(lo,hi,what):
        try:
            v = float(w.pop(0))
        except (IndexError,ValueError):
            fail(f"「{s}」の {what} の後に数が要ります")
        if not lo<=v<=hi:
            fail(f"「{s}」の {what} は {lo}〜{hi} です")
        return v
    while w:
        k = w.pop(0)
        if kind=="jump" and k in AIM and "to" not in q:
            q["to"] = k
        elif kind=="jump" and k=="wide":
            q["wide"] = True
        elif kind=="jump" and k=="turn":
            q["turn"] = num(-200,200,"turn（度）")
        elif kind=="jump" and k=="high":
            q["high"] = num(.04,.40,"high（脚の長さに対する比）")
        elif kind=="down" and k=="hand" and "hand" not in q:
            if not w or w[0] not in ("L","R","both"):
                fail(f"「{s}」の hand の後は L・R・both です")
            q["hand"] = {"both":"LR"}.get(w[0],w[0])
            w.pop(0)
        else:
            w.insert(0,k)
            if kind=="up" or kind=="jump" and "to" not in q:
                fail(f"「{s}」の {k} は知らない言葉です")
            q["size"] = num(.10,.55,"しゃがむ深さ（脚の長さに対する比）") if kind=="down" else num(0,.60,"跳ぶ距離（脚の長さに対する比）")
    if kind=="down":
        q.setdefault("size",DEEP["hand" if "hand" in q else "plain"])
        if "hand" in q and q["size"]<.34:
            fail(f"「{s}」の深さでは手が床へ届きません。.34 以上にしてください")
    return q


def rows(m,t,end):
    """拍ごとの指示を、時刻つきの1列へ → [dict(t, beat, kind, foot, …)]"""
    st = m.get("steps")
    if not isinstance(st,list) or not st:
        raise ValueError("steps に、拍ごとの足の指示を並べてください")
    if len(t)%len(st):
        raise ValueError(f"steps は {len(st)} 個、拍は {len(t)} 個です。steps の数で割り切れる拍数にしてください")
    two = m.get("pair")
    middle = two.get("distance",TOGETHER)/2 if isinstance(two,dict) and isinstance(two.get("distance",TOGETHER),(int,float)) else None
    off = m.get("offsets") or {}
    if not isinstance(off,dict):
        raise ValueError("offsets は {拍の番号: 秒} です")
    late = {}
    for k,v in off.items():
        if not str(k).isdigit() or not 1<=int(k)<=len(t) or type(v) not in (int,float) or not -.2<=v<=.2:
            raise ValueError(f"offsets の {k}：拍の番号は 1〜{len(t)}、ずらす秒は ±0.2 までです")
        late[int(k)] = float(v)
    out = []
    for i,a in enumerate(t):
        cell = st[i%len(st)]
        cell = cell if isinstance(cell,list) else [cell]
        gap = (t[i+1] if i+1<len(t) else end)-a
        for j,s in enumerate(cell):
            q = parse(s,f"{i+1} 拍目")
            if q.get("to")=="around" and "size" not in q:
                if middle is None:
                    raise ValueError(f"{i+1} 拍目　1人で踊る時の around には、まわる点までの距離も書いてください（例 \"R around 45 .5\"、脚の長さに対する比）")
                q["middle_m"] = middle
            if q["kind"]=="keep" and (len(cell)>1 or not out or out[-1]["kind"] not in ("spin","keep")):
                raise ValueError(f"{i+1} 拍目　「-」は spin の続きにだけ使えます")
            out.append(q|dict(t=a+gap*j/len(cell)+(late.get(i+1,0.) if j==0 else 0.),beat=i+1+j/len(cell),
                              late=late.get(i+1,0.) if j==0 else 0.))
    for a,b in zip(out,out[1:]):
        need = LEAP if b["kind"]=="jump" else .34 if a["kind"]=="jump" else SPAN        # 着地を受け止める時間も要る
        if b["t"]-a["t"]<need-1e-9:
            raise ValueError(f"{b['beat']:g} 拍目　前の足から {b['t']-a['t']:.2f} 秒しかありません（{need} 秒以上）")
    _sinks(out,bool(m.get("loop")),end-t[0])
    return out


def _sinks(R,loop,L):
    """しゃがむ・立つの順と、間に合う速さかを確かめ、下がり始める時刻を入れる"""
    seq = [dict(q,t=q["t"]-L) for q in R]+R if loop else R         # くり返しでは、前の周の終わりから続く
    deep = 0.
    for i,q in enumerate(seq):
        k = q["kind"]
        where = f"{q['beat']:g} 拍目"
        if k in ("jump","down") and i and seq[i-1]["kind"] in ("spin","keep"):
            raise ValueError(f"{where}　片足で回った後は、先に反対の足を踏んでください")
        if k=="up" and not deep:
            raise ValueError(f"{where}　up は、しゃがんだ後（down・hold の続き）に使います")
        goal = q["size"] if k=="down" else deep if k=="hold" else 0.
        if k=="jump":                       # 跳ぶ勢いで立つので、下げていた量は空中で戻す（build.leaps が高さを決める）
            q["lead"] = .12
        elif goal!=deep:
            j = i-1                             # 前の拍が hold なら、その間から動き始めてよい
            while j>0 and seq[j]["kind"]=="hold":
                j -= 1
            room = q["t"]-(seq[j]["t"] if j>=0 else q["t"]-1.)
            if deep and k not in ("down","up","jump") and deep>.32:
                raise ValueError(f"{where}　深くしゃがんだ後は、up か jump で立ってから足を動かしてください")
            need = np.sqrt(abs(goal-deep)*.85*5.78/8.2)          # 床が引かない速さ。脚の長さ 0.85 m で見る
            if room*.94<need:
                raise ValueError(f"{where}　{abs(goal-deep):.2f}（脚の長さの比）だけ腰を上下するには {need/.94:.2f} 秒要ります。前の動きから {room:.2f} 秒しかありません。浅くするか、前の拍を hold にしてください")
            q["lead"] = float(min(.94*room,max(need*1.12,.42)))
        deep = goal


def sinks(R):
    """腰を下げる量の鍵 [dict(t 着く時刻, lead 着くまでの秒, size 量)]"""
    return [dict(t=q["t"],lead=q["lead"],size=q["size"] if q["kind"]=="down" else 0.) for q in R if "lead" in q]


def floor_hands(R,L=None):
    """床につく手の区間 [dict(t 着く時刻, lead, off 離れ始める時刻, side "L"/"R", ball 足の真ん中, body 体の向き)]。L: くり返しの長さ"""
    out = []
    for i,q in enumerate(R):
        if q["kind"]!="down" or "hand" not in q:
            continue
        rest = R[i+1:]+([dict(x,t=x["t"]+L) for x in R] if L else [])
        n = next((x for x in rest if x["kind"]!="hold"),None)
        off = q["t"]+9. if n is None else max(n["t"]-max(n.get("lead",0.),.30)-.10,q["t"]+.08)     # 体が上がり始める前に離す
        for sd in q["hand"]:
            out.append(dict(t=q["t"],lead=min(q.get("lead",.4),.45),off=off,leave=.36 if n is None else min(max(n["t"]-off,.30),.52),side=sd,both=len(q["hand"])==2,beat=q["beat"]))
    return out


def stance(sh):
    """そろえて立つ時の、体の中心から足までの幅。股の幅から決め、足とすねがぶつかる体では広げる"""
    return max(.92*sh.hip+sh.out,1.2*sh.half,.95*sh.limb["LowerLeg"]+sh.out)


def place(R,sh,start=None,size=1.,unit=1.):
    """足の指示の列から、置く場所を決める。長さは骨格の単位。start: 前の周の終わり dict(ball, yaw, body, on)
    戻り値 (置く足の列, 体の向きの鍵, 終わりの状態)。体の向きは度"""
    leg,W = sh.leg,stance(sh)
    s = start or dict(ball={"L":np.array([0.,W]),"R":np.array([0.,-W])},yaw=dict(L=0.,R=0.),body=0.,on="both")
    ball,yaw,body,on = {k:np.array(v,float) for k,v in s["ball"].items()},dict(s["yaw"]),float(s["body"]),s["on"]
    ev,face = [],[]
    pivot = None                            # around のまわる点。続けて回る間は同じ点を使う
    for q in R:
        k = q["kind"]
        if k in ("jump","spin") or k=="step" and q.get("to") not in ("around","close","place"):
            pivot = None
        if k in ("hold","keep"):
            face.append((q["t"],body))
            continue
        if k in ("down","up"):
            on = "both"
            ev.append(q|dict(ball=(ball["L"]+ball["R"])/2,yaw=body,body=body,weight=False,moved=False))
            face.append((q["t"],body))
            continue
        if k=="jump":
            a = np.radians(body)
            f,l = np.array([np.cos(a),np.sin(a)]),np.array([-np.sin(a),np.cos(a)])
            way = q.get("to")
            z = q.get("size",AIM.get(way,0.))*size*leg
            mid = (ball["L"]+ball["R"])/2+{None:0*f,"front":f*z,"back":-f*z,"left":l*z,"right":-l*z}[way]
            body += q["turn"]
            a = np.radians(body)
            l = np.array([-np.sin(a),np.cos(a)])
            for fo,sg in (("L",1),("R",-1)):
                ball[fo],yaw[fo] = mid+l*sg*(W+(.15*leg*size if q.get("wide") else .02*leg)),body+sg*7.
                ev.append(q|dict(foot=fo,ball=ball[fo].copy(),yaw=yaw[fo],body=body,weight=False,moved=True))
            on = "both"
            face.append((q["t"],body))
            continue
        fo = q["foot"]
        sg = 1 if fo=="L" else -1
        where = f"{q['beat']:g} 拍目"
        if k=="shift":
            on = fo
            ev.append(q|dict(ball=ball[fo].copy(),yaw=yaw[fo],body=body,weight=True,moved=False))
            face.append((q["t"],body))
            continue
        if k=="spin":
            if on==OTHER[fo]:
                raise ValueError(f"{where}　{fo} 足で回るには、先に {fo} へ体重を移してください（いまは {on}）")
            on = fo
            body += q["turn"]
            ev.append(q|dict(ball=ball[fo].copy(),yaw=yaw[fo],body=body,weight=True,moved=False))
            continue
        if on==fo:
            raise ValueError(f"{where}　{fo} 足には体重が乗っているので動かせません。反対の足か shift を先に書いてください")
        if q.get("to")=="around":
            r = q["size"]*leg if "size" in q else q["middle_m"]/unit
            a = np.radians(body)
            if pivot is None:
                pivot = (ball["L"]+ball["R"])/2+r*np.array([np.cos(a),np.sin(a)])
        body += q["turn"]
        a = np.radians(body)
        f,l = np.array([np.cos(a),np.sin(a)]),np.array([-np.sin(a),np.cos(a)])*sg
        S = ball[OTHER[fo]]
        to = q.get("to","tap")
        z = 0. if to=="around" else q.get("size",SIZE[to] if k=="step" or to=="tap" else SIZE[to]*.8)*size*leg
        if "size" not in q:                                # 大きく回る一歩は、残る足が遠くなるので小さく踏む
            z *= 1-.30*min(abs(q["turn"])/180,1)
        go = dict(side=l*(2*W+z),close=l*2*W*.92,front=f*z+l*2*W*.95,back=-f*z+l*2*W*.95,cross=f*z-l*.40*W,
                  behind=-f*z-l*.40*W,tap=f*z+l*2*W*.95)
        b = ball[fo].copy() if to=="place" else pivot-r*f+l*W if to=="around" else S+go[to]
        ball[fo],yaw[fo] = b,body+sg*7.
        ev.append(q|dict(ball=b.copy(),yaw=yaw[fo],body=body,weight=k=="step",moved=True))
        if k=="step":
            on = fo
        elif on=="both":
            on = OTHER[fo]
        face.append((q["t"],body))
    return ev,face,dict(ball=ball,yaw=yaw,body=body,on=on)


def turned(p,a,c=(0.,0.)):
    a = np.radians(a)
    c = np.asarray(c,float)
    return c+np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])@(np.asarray(p,float)-c)


def cycle(R,sh,travel=False,size=1.,unit=1.):
    """くり返す振り付け。前の周の終わりの足から始まる置き方を求め、周ごとのずれを足の置き場へ薄く配る
    → (置く足の列, 体の向きの鍵, 始まりの状態, 周ごとの移動 [x, y, 向き])"""
    s = None
    for _ in range(4):
        ev,face,e = place(R,sh,s,size,unit)
        a = -e["body"]                      # 終わりの体の向きを 0 に戻した物が、次の始まり
        c = (e["ball"]["L"]+e["ball"]["R"])/2
        s = dict(ball={k:turned(v,a,c)-c for k,v in e["ball"].items()},yaw={k:v+a for k,v in e["yaw"].items()},body=0.,on=e["on"])
    ev,face,e = place(R,sh,s,size,unit)
    spin = e["body"]
    if abs(spin/360-round(spin/360))>1e-6:
        raise ValueError(f"くり返しの終わりで、体の向きが {spin:g} 度です。360の倍数になるように turn・spin をそろえてください")
    move = (e["ball"]["L"]+e["ball"]["R"])/2-(s["ball"]["L"]+s["ball"]["R"])/2
    n = sum(q["moved"] for q in ev)
    if not travel:
        if np.linalg.norm(move)/max(n,1)>.05*sh.leg:
            raise ValueError(f"くり返しの終わりで、立つ場所が {'前' if move[0]>0 else '後ろ'}へ {abs(move[0])/sh.leg:.2f}・{'左' if move[1]>0 else '右'}へ {abs(move[1])/sh.leg:.2f}（脚の長さの倍数）ずれます。"
                             "反対向きの歩を足すか、進み続けるなら travel を true にしてください")
        # 配るのは歩幅のある歩だけ。寄せる・その場で踏む歩に配ると、両足の間隔が詰まる
        wide = lambda q: q["moved"] and q["kind"]=="step" and q.get("to") in ("side","front","back","cross","behind","around")
        if not any(wide(q) for q in ev):
            wide = lambda q: q["moved"]
        done,total,fix = 0,max(sum(wide(q) for q in ev),1),{"L":np.zeros(2),"R":np.zeros(2)}
        for q in ev:
            if q["moved"]:
                done += wide(q)
                fix[q["foot"]] = -move*done/total
            q["ball"] = q["ball"]+(fix[q["foot"]] if q["foot"] else (fix["L"]+fix["R"])/2)
        shift = np.zeros(2)
        for k in "LR":                      # 1周で動かない足は、始まりの場所のまま
            if not any(q["moved"] and q["foot"]==k for q in ev) and np.linalg.norm(move)>1e-6:
                raise ValueError("くり返しには、両足とも1周に1度は動かしてください")
    else:
        shift = move
    # 始まりの足は、1つ前の周の終わりの足と同じ物にする
    last = {}
    for q in ev:
        if q["moved"]:
            last[q["foot"]] = q["ball"]-shift,q["yaw"]-spin
    s = dict(s,ball={k:last[k][0] if k in last else s["ball"][k] for k in "LR"},
             yaw={k:last[k][1] if k in last else s["yaw"][k] for k in "LR"})
    return ev,face,s,(float(shift[0]),float(shift[1]),float(spin))
