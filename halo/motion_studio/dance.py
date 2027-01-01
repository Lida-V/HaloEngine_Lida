# Copyright (c) 2026 Lida
"""MP31。拍に合わせるダンスを Motion Studio へつなぐ。拍とコマの対応、着地と決めの時刻、支える足、くり返しの継ぎ目を、最終の姿勢から測る。

振り付けは作品のカットの motion に書く（halo/dance）。編集は {"beat": 5, …} のように拍の番号でも指定できる。
"""
from copy import deepcopy
import numpy as np
from .. import film
from ..core.coords import m_to_mm
from ..move.tools import mv,sole_points
from ..dance import pair

STILL = .20         # 手が「着いた」とみなす速さ。その動きの山に対する割合
MOVED_MM = 60       # これより短い手の移動は、決めの時刻を測らない
SEAM_MM,SEAM_DEG = 1.,.5        # くり返しの継ぎ目で許すずれ
SWING_MM = 3.                   # 髪と裾の、継ぎ目で許すずれ
PALM_MM,PALM_SLIDE = 8.,1.      # 床につく手の、面と床の差・1コマの滑りの上限


def shots(movie):
    """踊りのカット [(カットの番号, カット, 始まりのコマ, コマ数)]"""
    return [(i,q,a,n) for i,(q,(a,n)) in enumerate(zip(movie["shots"],film.shot_frames(movie["shots"],movie["fps"])))
            if isinstance(q.get("motion"),dict) and q["motion"].get("type")=="dance"]


class _Size:
    """場面を組む前の確認に使う、代表の寸法"""
    leg,hip,out,half,limb = .85,.08,0.,.035,dict(LowerLeg=.05)


def score(motion,sh=None):
    from ..dance.build import Score
    return Score(motion,sh or _Size)


def check(config,d):
    """場面を組む前に、振り付けの書き間違いと、併用できない設定を止める"""
    carried(config["movie"])
    found = shots(config["movie"])
    if not found:
        return
    if d["task"] or d["dialogue"] or d["acting"]:
        raise ValueError("踊りは、運搬・会話・演技（acting）と同じ設計では使えません")
    for i,q,a,n in found:
        s = score(q["motion"])
        if q.get("timing") or q.get("speed",1)!=1:
            raise ValueError(f"カット {i+1}　踊りの拍がずれるので、timing と speed は使えません。拍の速さは beats で変えてください")
        if not s.loop and q.get("motion_start",0)>=s.end:
            raise ValueError(f"カット {i+1}　motion_start が最後の拍より後です")
        if s.faces:                     # 拍で書いた表情を、カットの秒の鍵へ直す
            if q.get("expression"):
                raise ValueError(f"カット {i+1}　踊りの faces と、カットの expression は一緒に使えません。どちらかにまとめてください")
            from ..dance import faces
            q["expression"] = faces.keys(s,float(q.get("motion_start",0)),n/config["movie"]["fps"])[0]
    if pair.paired(config["movie"]):
        pair.rows(config["movie"])


def carried(movie):
    """踊りをつないだ素材（halo join）が持つ表情を、カットの表情にする。カットに expression があれば、そちらを使う"""
    from ..move import clips
    for q in movie["shots"]:
        name = q.get("motion")
        if not isinstance(name,str) or q.get("expression") or q.get("timing") or q.get("speed",1)!=1 or not clips.path(name).is_file():
            continue
        k,s = clips.load(name).get("expression"),float(q.get("motion_start",0))
        if k:
            old = [x for x in k if x["t"]<=s]
            q["expression"] = ([dict(old[-1],t=0.,over=.001)] if old else [])+[dict(x,t=round(x["t"]-s,5)) for x in k if s<x["t"]<s+q["seconds"]]


def cues(motion,start,seconds,s=None):
    """このカットに入る拍の一覧 [dict(beat, cycle, t カットの頭からの秒, late, kind, foot, moved)]"""
    s = s or score(motion)
    out = []
    turns = range(int(np.floor((start-s.end)/s.L)),int(np.ceil((start+seconds-s.t[0])/s.L))+1) if s.loop else (0,)
    for n in turns:
        for q in s.ev:
            t = q["t"]+n*s.L-start
            if -1e-6<=t<seconds:
                out.append(dict(beat=round(q["beat"],3),cycle=n+1,t=t,late=q["late"],kind=q["kind"],foot=q["foot"],moved=q["moved"]))
    return sorted(out,key=lambda q:(q["t"],q["foot"]))


def frame(motion,beat,start,fps,cycle=1,s=None):
    """拍の番号 → カットの頭から数えたコマ"""
    s = s or score(motion)
    if type(beat) not in (int,float) or not 1<=beat<len(s.t)+1:
        raise ValueError(f"beat は 1〜{len(s.t)} の番号です")
    return int(round((s.at(beat)+(cycle-1)*s.L-start)*fps))


def marks(movie):
    """時間軸へ出す拍と決めの印 [dict(shot, beat, cycle, frame, pose 決めの名前か None, late, whole 整数の拍か)]"""
    out = []
    fps = movie["fps"]
    for i,q,a,n in shots(movie):
        s = score(q["motion"])
        start = float(q.get("motion_start",0))
        rows = {round(float(k+1),3):(t,None,0.) for k,t in enumerate(s.t)}
        for k in s.keys:                    # 決めは、わざとずらした時刻へ印を置く
            rows[round(float(k["beat"]),3)] = (k["t"],"基本の振り" if k["pose"] is None else k["pose"].get("name","指定の姿勢"),k["late"])
        turns = range(int(np.floor((start-s.end)/s.L)),int(np.ceil((start+n/fps-s.t[0])/s.L))+1) if s.loop else (0,)
        for c in turns:
            for b,(t,pose,late) in rows.items():
                f = int(round((t+c*s.L-start)*fps))
                if 0<=f<n:
                    out.append(dict(shot=i+1,beat=b,cycle=c+1,frame=a+f,pose=pose,late=late,whole=b==int(b)))
    return sorted(out,key=lambda m:m["frame"])


def slot(movie,mark,part):
    """印の拍へ入れる編集の frame・range・hold（拍で書いた編集と同じ決まり）"""
    e = expand([dict(part=part,beat=mark["beat"],cycle=mark["cycle"],shot=mark["shot"])],movie)[0]
    return {k:e[k] for k in ("frame","range","hold")}


def family(name):
    """くり返しの周へ配った編集の、元の id"""
    return str(name).split("@")[0]


def repeat(e,movie):
    """1つの編集を、くり返しの全部の周へ配る → [(何周ずれたか, 編集)]。くり返さないカットでは元の1つだけ"""
    row = next((r for r in shots(movie) if r[2]<=e["frame"]<r[2]+r[3]),None)
    if row is None or not row[1]["motion"].get("loop"):
        return [(0,e)]
    _,q,a,n = row
    L = score(q["motion"]).L*movie["fps"]
    out = []
    for c in range(-int(np.ceil(n/L)),int(np.ceil(n/L))+1):
        d = int(round(c*L))
        if c and not a<=e["frame"]+d<a+n:
            continue
        x = deepcopy(e)
        x["frame"] += d
        x["range"],x["hold"] = ([min(max(f+d,a),a+n-1) for f in e[k]] for k in ("range","hold"))
        if c:
            if x["range"][0]==a and x["hold"][0]-a<3:       # カットの端では、つなぎを置かずに始める・終える
                x["hold"][0] = a
            if x["range"][1]==a+n-1 and a+n-1-x["hold"][1]<3:
                x["hold"][1] = a+n-1
        out.append((c,x))
    return out


def expand(edits,movie):
    """beat で書いた編集を、コマの指定へ直す。every を true にすると、くり返しの全部の周へ掛ける"""
    if not isinstance(edits,list) or not any(isinstance(e,dict) and "beat" in e for e in edits):
        return edits
    found = shots(movie)
    if not found:
        raise ValueError("beat で編集できるのは踊りのカットだけです")
    out = []
    for k,e in enumerate(edits,1):
        if not isinstance(e,dict) or "beat" not in e:
            out.append(e)
            continue
        e = deepcopy(e)
        beat,every,cycle,shot = e.pop("beat"),e.pop("every",False),e.pop("cycle",1),e.pop("shot",found[0][0]+1)
        span = e.pop("beats",[beat-1,beat+1])
        if any(x in e for x in ("frame","range")) or type(every) is not bool or type(cycle) is not int:
            raise ValueError("beat の編集に frame・range は書けません。効く範囲は beats: [始まり, 終わり]（拍の番号）、every は true か false")
        row = next((r for r in found if r[0]+1==shot),None)
        if row is None:
            raise ValueError(f"{shot} 番目のカットは踊りではありません")
        _,q,a,n = row
        s = score(q["motion"])
        if (every or cycle!=1) and not s.loop:
            raise ValueError("every・cycle は、くり返す振り付けだけで使えます")
        start,fps = float(q.get("motion_start",0)),movie["fps"]
        lag = next((x["t"]-s.at(beat) for x in s.keys if abs(x["beat"]-beat)<1e-6),0.)      # わざとずらした決めは、その時刻で直す
        at = lambda b,c: (s.t[0]+(b-1)*(s.t[1]-s.t[0]) if b<1 else s.end+(b-len(s.t)-1)*(s.end-s.t[-1]) if b>=len(s.t)+1 else s.at(b))+(c-1)*s.L-start
        todo = range(1,int(np.ceil((n/fps+start)/s.L))+2) if every else (cycle,)
        name,made = e.pop("id",f"e{k}"),0
        for c in todo:
            f = int(round((at(beat,c)+lag)*fps))
            if not 0<=f<n:
                continue
            lo,hi = int(round(at(span[0],c)*fps)),int(round(at(span[1],c)*fps))
            hold = max(1,round(.10*fps))
            row_ = dict(e,frame=a+f,range=[a+max(0,lo),a+min(n-1,hi)],id=name if made==0 else f"{name}@{c}")
            r = row_["range"]
            if e.get("space")=="chest":              # 前の決めで腕が伸びきっていても届くよう、差を足さずに目標へ寄せる
                row_.setdefault("follow","stay")
            row_.setdefault("hold",[a+f if r[0]<a+f else r[0],min(a+f+hold,max(a+f,r[1]-3))])
            if r[0]==a and row_["hold"][0]-a<3:
                row_["hold"][0] = a
            if r[1]==a+n-1 and a+n-1-row_["hold"][1]<3:
                row_["hold"][1] = a+n-1
            out.append(row_)
            made += 1
        if not made:
            raise ValueError(f"{beat} 拍目はこのカットに入っていません")
    return out


def soles(stage,plan):
    """靴底のいちばん低い点の床からの高さと、指の付け根の位置（m、骨格の向き）{足: (高さ, 位置)}"""
    r,k = stage.rig,stage.scale
    from ..move.shape import of
    sh = of(r)
    out = {}
    for sd in "LR":
        i = r.i["Foot."+sd]
        p = plan.P[i][:,None]+np.einsum("fij,nj->fni",plan.D[i],sole_points(sh))
        ball = plan.P[i]+mv(plan.D[i],np.array([sh.ball,(1 if sd=="L" else -1)*sh.out,-sh.ankle]))
        out[sd] = p[...,2].min(1)*k,ball*k
    return out


def fingers(stage,plan,sd,frames):
    """手と指の面の、いちばん低い点の床からの高さ m（コマごと）"""
    from ..move import audit
    r = stage.rig
    ids = [i for i,n in enumerate(r.names) if n.endswith("."+sd) and n.split(".")[0].rstrip("0123456789") in ("Hand","Thumb","Index","Middle","Ring","Little")]
    use = []
    for p in stage.base.parts.values():
        if not len(p.T) or not p.W or any(w in p.name.lower() for w in ("ink","影")):
            continue
        f = audit.Surface(p,r,stage.scale)
        if f.weights is None:
            continue
        m = np.isin(np.asarray(f.weights.argmax(1)).ravel(),ids)
        on = np.zeros(len(p.V),bool)
        on[f.used] = True
        if (m&on).any():
            use.append((f,m&on))
    if not use:                                     # 面のない骨だけの体
        P = plan.P[[i for i in ids if r.names[i].split(".")[0].endswith("3")]][:,frames]
        return P[...,2].min(0)*stage.scale
    out = np.zeros(len(frames))
    for k,f in enumerate(frames):
        M = r.matrices(plan.D,plan.P,f,plan.root[f])
        out[k] = min(float(x.vertices(M,{})[m][:,2].min()) for x,m in use)
    return out


def hands_down(stage,plan,a,n,s,start,rows,judge):
    """床につく手。着く時刻・面と床の差・滑り"""
    fps,r,out = plan.fps,stage.rig,[]
    turns = range(int(np.floor((start-s.end)/s.L)),int(np.ceil((start+n/fps-s.t[0])/s.L))+1) if s.loop else (0,)
    for c in turns:
        for q in s.floor:
            t,off = (x+c*s.L-start for x in (q["t"],q["off"]))
            i,j = max(0,int(np.ceil(t*fps))+1),min(n-1,int(np.floor(off*fps)))
            if t<3/fps or i>=n-2 or j<i:
                continue
            pre = max(0,i-int(.35*fps))
            f = np.arange(a+pre,a+j+1)
            low = fingers(stage,plan,q["side"],f)-float(plan.root[a+i][2,3])
            down = low[i-pre:]
            judge(dict(kind="手",beat=q["beat"],cycle=c+1,part="Hand."+q["side"],late_s=0.),land(low-np.median(down),None,t-pre/fps,fps,.30,.12),t-pre/fps)
            x = rows[-1]                            # judge は切り出した列の頭から数えるので、カットの頭からに直す
            x["target_s"],x["frame"] = round(t,4),a+i-1
            if "measured_s" in x:
                x["measured_s"] = round(x["measured_s"]+pre/fps,4)
            P = plan.P[r.i["Hand."+q["side"]]][f[i-pre:]]
            slip = float(m_to_mm(np.linalg.norm(np.diff(P,axis=0),axis=1).max()*stage.scale)) if j>i else 0.
            out.append(dict(beat=q["beat"],cycle=c+1,side=q["side"],frames=[a+i,a+j],gap_mm=[round(float(m_to_mm(v)),2) for v in (down.min(),down.max())],
                            slide_mm=round(slip,3),result="合格" if np.abs(down).max()*1000<=PALM_MM and slip<=PALM_SLIDE else "不合格"))
    return out


def look(plan,a,n,s,start,rows,judge):
    """表情が、指定の拍までにその形になるか。いちばん大きく変わる目と口の項目が、変わる量の9割に届いた時刻で見る"""
    from ..dance import faces
    fps = plan.fps
    keys,want = faces.keys(s,start,n/fps)
    for q in want:
        t = q["t"]
        row = dict(kind="表情",beat=q["beat"],cycle=q["cycle"],part="＋".join(q["mix"]) or "素の顔",late_s=q["late"])
        i0,i1 = max(0,int((t-q["lead"])*fps)-1),min(n-1,int(np.ceil((t+.10)*fps)))
        best,got = 0.,None
        for k,v in plan.w.items():
            v = np.asarray(v)
            if not k.startswith(("mouth","jaw","eyeBlink","brow","cheek","eyeSquint","eyeWide")) or v.ndim!=1 or len(v)!=plan.F:
                continue
            if k.startswith("eyeBlink") and not any(x in ("joy","blink","wink_l","wink_r") for x in q["mix"]):
                continue                                # 自然なまばたきは数えない
            x = v[a:a+n]
            step = x[i1]-x[i0]
            if abs(step)>max(best,.12):
                best = abs(step)
                u = (x[i0:i1+1]-x[i0])/step
                j = int((u>=.9).argmax())
                got = (i0+j-1+(.9-u[j-1])/max(u[j]-u[j-1],1e-9))/fps if j else i0/fps
        if got is None:
            row["reason"] = "前の表情とほとんど同じ"
        judge(row,got,t)


def land(low,xy,t,fps,before,after):
    """目標の時刻 t の近くで、足が床へ着いた時刻（秒）。無ければ None。コマの間は高さを直線で読む"""
    a,b = max(0,int(np.floor((t-before)*fps))),min(len(low)-1,int(np.ceil((t+after)*fps)))
    if b-a<2:
        return None
    x = low[a:b+1]
    floor = .004
    hit = [i for i in range(1,len(x)) if x[i]<=floor and x[i-1]>floor]
    if not hit:
        return None
    i = min(hit,key=lambda i:abs((a+i)/fps-t))
    u = (x[i-1]-floor)/max(x[i-1]-x[i],1e-9)
    return (a+i-1+u)/fps


def arrive(speed,t,fps,before,after):
    """手の速さの山の後、STILL まで落ちた時刻（秒）。before より前は、ひとつ前の動きの残りとして見ない"""
    a,b = max(0,int(round((t-before)*fps))),min(len(speed)-1,int(round((t+after)*fps)))
    if b-a<3:
        return None
    x = speed[a:b+1]
    i = int(x[:max(2,int(round((t-a/fps)*fps))+2)].argmax())
    for j in range(i+1,len(x)):
        if x[j]<=STILL*x[i]:
            u = (x[j-1]-STILL*x[i])/max(x[j-1]-x[j],1e-9)
            return (a+j-1+u)/fps
    return None


def measure(stage,plan):
    """踊りのカットごとの記録。合否は、着地と決めが指定の時刻から1コマ以内か、支える足が動かないか、継ぎ目がつながるか"""
    r,k,fps = stage.rig,stage.scale,plan.fps
    ground = soles(stage,plan)
    out = []
    H = r.i["Pelvis"]
    for i,q,a,n in shots(dict(shots=plan.shots,fps=fps)):
        from ..move.shape import of
        s = score(q["motion"],of(r))
        start = float(q.get("motion_start",0))
        sl = slice(a,a+n)
        rows,alert = [],[]
        def judge(row,got,want):
            row["target_s"] = round(want,4)
            row["frame"] = a+min(n-1,int(round(want*fps)))
            if got is None:
                row.update(result="未測定")
            else:
                row.update(measured_s=round(got,4),off_frames=round((got-want)*fps,2),result="合格" if abs(got-want)*fps<=1.+1e-6 else "不合格")
            rows.append(row)
        gaps = np.diff(s.t+[s.end]).min()
        for c in cues(q["motion"],start,n/fps,s):
            if not c["moved"]:
                continue
            low = ground[c["foot"]][0][sl]
            if c["t"]<2/fps or c["t"]>(n-2)/fps:
                continue
            got = land(low-np.percentile(low,2),None,c["t"],fps,min(.30,gaps*.6),min(.20,gaps*.5))
            judge(dict(kind="足",beat=c["beat"],cycle=c["cycle"],part="Foot."+c["foot"],late_s=c["late"]),got,c["t"])
        palms = hands_down(stage,plan,a,n,s,start,rows,judge) if s.floor else []
        # 決め：手の速さ（胸から見た位置）が落ち着いた時刻
        U = r.i["UpperChest"]
        hand = {}
        for sd in "LR":
            w = r.i["Hand."+sd]
            x = np.einsum("fji,fj->fi",plan.D[U][sl],plan.P[w][sl]-plan.P[U][sl])*k
            hand[sd] = x,np.linalg.norm(np.gradient(x,1/fps,axis=0),axis=1) if n>2 else np.zeros(n)
        cyc = range(int(np.floor((start-s.end)/s.L)),int(np.ceil((start+n/fps-s.t[0])/s.L))+1) if s.loop else (0,)
        keys = sorted((dict(x,t=x["t"]+c*s.L-start,cycle=c+1) for c in cyc for x in s.keys),key=lambda x:x["t"])
        for j,x in enumerate(keys):
            if x["pose"] is None or not 3/fps<x["t"]<(n-3)/fps:
                continue
            before = x["t"]-keys[j-1]["t"] if j else 1.
            before = .7*(x["lead"] or min(.46,.8*before))
            after = min(.25,(keys[j+1]["t"]-x["t"])*.5) if j+1<len(keys) else .25
            b0,b1 = max(0,int((x["t"]-before)*fps)),min(n-1,int(round(x["t"]*fps)))
            best = max("LR",key=lambda sd:np.linalg.norm(hand[sd][0][b1]-hand[sd][0][b0]))
            row = dict(kind="決め",beat=x["beat"],cycle=x["cycle"],part="Hand."+best,pose=x["pose"].get("name","指定"),late_s=x["late"])
            if m_to_mm(np.linalg.norm(hand[best][0][b1]-hand[best][0][b0]))<MOVED_MM:
                row["reason"] = "手がほとんど動かない"
                judge(row,None,x["t"])
            else:
                judge(row,arrive(hand[best][1],x["t"],fps,before,after),x["t"])
        look(plan,a,n,s,start,rows,judge)
        # 支える足の動き（着いている間の、1コマごとの滑り）
        from ..move.body import contact_point
        slide = {}
        for sd in "LR":
            f = r.i["Foot."+sd]
            D,P = plan.D[f][sl],plan.P[f][sl]
            on = np.asarray(plan.touch[sd][sl])
            v = np.zeros(n)
            if n>1:
                c = contact_point(r,sd,D)
                v[1:] = m_to_mm(np.linalg.norm((P[1:]+mv(D[1:],c)-P[:-1]-mv(D[:-1],c))[:,:2],axis=1)*k)*(on[1:]&on[:-1])
            slide[sd] = dict(max_mm=round(float(v.max()),2),frame=a+int(v.argmax()))
        L = s.L*fps
        loop = None
        if s.loop:
            loop = dict(period_s=round(s.L,4),frames=round(L,3),whole=abs(L-round(L))<.01,move_m=[round(x*k,4) for x in s.move[:2]])
            m = int(round(L))
            if loop["whole"] and n>m:
                loop.update(seam(stage,plan,a,n,m,s.move,k))
            else:
                loop.update(result="未測定",reason="くり返しの長さがコマの数で割り切れません" if not loop["whole"] else "カットが1周より短い")
                if not loop["whole"]:
                    loop["hint"] = f"{fps} fps なら、1周を {round(L)} コマにする速さ（いまの {L/round(L):.5f} 倍）で割り切れます"
        got = [x for x in rows if x["result"]!="未測定"]
        bad = [x for x in got if x["result"]=="不合格"]
        ok = not bad and all(x["result"]=="合格" for x in palms) and max(v["max_mm"] for v in slide.values())<=5 and (loop is None or loop["result"]!="不合格")
        out.append(dict(shot=i+1,frames=[a,a+n-1],beats=[a+int(round((t-start)*fps)) for t in s.t],rows=rows,slide=slide,loop=loop,palms=palms,
                        checked=len(got),worst_frames=round(max([abs(x["off_frames"]) for x in got] or [0]),2),
                        result="合格" if ok and got else "未測定" if not got else "不合格"))
    return out


def seam(stage,plan,a,n,m,move,k):
    """1周後の同じコマとの差。体の骨・支える足・髪と裾を分けて測る"""
    r = stage.rig
    from ..dance.finish import rows
    chain = {r.i[b] for c in (stage.base.chains or rows(stage.base)) for b in c["bones"]}
    # 首から先には、場面の側の視線（目の泳ぎ・カメラを見る）が足されるので、体と分けて測る
    neck = set()
    for i,j in enumerate(r.p):
        if r.names[i]=="Neck" or j in neck:
            neck.add(i)
    body = [i for i in range(len(r.names)) if i not in chain and i not in neck]
    f0 = np.arange(a,a+n-m)
    turn = np.array([move[0],move[1],0.])
    dp = np.linalg.norm(plan.P[:,f0+m]-plan.P[:,f0]-turn,axis=2)*k
    c = (np.einsum("bfij,bfij->bf",plan.D[:,f0+m],plan.D[:,f0])-1)/2
    dr = np.degrees(np.arccos(np.clip(c,-1,1)))
    o = dict(body_mm=round(float(m_to_mm(dp[body].max())),3),body_deg=round(float(dr[body].max()),3))
    o["head_deg"] = round(float(dr[r.i["Head"]].max()),2)
    foot = [r.i["Foot."+sd] for sd in "LR"]
    o["foot_mm"] = round(float(m_to_mm(dp[foot].max())),3)
    if chain:
        ids = sorted(chain)
        o["swing_mm"] = round(float(m_to_mm(dp[ids][:,0].max())),1)
        o["swing_later_mm"] = round(float(m_to_mm(dp[ids].max())),1)
    o["result"] = "合格" if o["foot_mm"]<=SEAM_MM and o["body_mm"]<=SEAM_MM and o["body_deg"]<=SEAM_DEG and o.get("swing_mm",0.)<=SWING_MM else "不合格"
    return o


def note(r,rows):
    """結果へ書き、外れたコマを注意の一覧へ出す"""
    r["dance"] = rows
    r.setdefault("notes",[]).append("踊りの足の滑りは dance の slide を見ます。回る軸足では、軸から外れた靴底の点が弧を描くので、sole_step_mm は大きく出ます")
    for q in rows:
        for x in q["rows"]:
            if x["result"]=="不合格":
                r["warnings"].append(f"{x['beat']:g} 拍目の{x['kind']}（{x['part']}）が {x['off_frames']:+.1f} コマずれています")
                r["timeline"][x["frame"]]["alerts"].append(f"拍から {x['off_frames']:+.1f} コマ {x['part']}")
        for x in q["palms"]:
            if x["result"]!="合格":
                r["warnings"].append(f"{x['beat']:g} 拍目に床へつく {x['side']} 手　面と床の差 {x['gap_mm']} mm・滑り {x['slide_mm']} mm")
        for sd,v in q["slide"].items():
            if v["max_mm"]>5:
                r["warnings"].append(f"支える {sd} 足が1コマで {v['max_mm']} mm 滑ります（{v['frame']} コマ）")
        if q["loop"] and q["loop"]["result"]=="不合格":
            r["warnings"].append(f"くり返しの継ぎ目がずれます　体 {q['loop']['body_mm']} mm・足 {q['loop']['foot_mm']} mm・髪と裾 {q['loop'].get('swing_mm',0)} mm")
        elif q["loop"] and "hint" in q["loop"]:
            r["warnings"].append("くり返しの継ぎ目は未測定　"+q["loop"]["hint"])


def sound(plan,path):
    """拍の音を WAV に書く。カットごとに、映像の頭からの時刻で鳴らす"""
    from scipy.io import wavfile
    from ..dance.sound import track
    from ..sound import SR
    total = np.zeros((int(np.ceil(plan.F/plan.fps*SR))+1,2),np.float32)
    for i,q,a,n in shots(dict(shots=plan.shots,fps=plan.fps)):
        s = score(q["motion"])
        start = float(q.get("motion_start",0))
        x = track([t-start for t in s.t],s.end-start,n/plan.fps,s.loop)
        j = int(round(a/plan.fps*SR))
        total[j:j+len(x)] += x[:len(total)-j]
    wavfile.write(path,SR,total)
    return str(path)
