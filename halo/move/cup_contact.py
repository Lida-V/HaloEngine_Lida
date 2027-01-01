"""MP04。手首の追従と、変形した指先が円筒の表面に届いたかを別に調べる。"""
import numpy as np
from ..core.coords import m_to_mm,mm_to_m
from .audit import Surface

OPEN=(20.,25.,31.,37.)       # 取りに行くときの4本の曲げ（度）。人差し指から小指へ【仮】
BASE=44.     # 自然な握りで、親指の付け根だけが回ってよい量（度）。超える分は中と先の関節で曲げる。102度回すと、親指と人差し指の間の皮膚が6倍に伸びた
THIN=.018    # これより細い柄 m は、親指を指の背へ回して握るので、付け根の量を抑えない
ROLL,FACE,LEVEL,PALM=0.,2.,.10,1.6     # 自然な握り：親指を自分の軸でひねる目安（度）、腹を物へ向ける強さ、親指を人差し指と中指の高さへそろえる強さ、手のひらと親指を触れさせる重み
LAG=(0.,.12,.08,.04,0.)      # 閉じ終わる時刻の早さ（握る区間に対する割合）。親指・人差し指・中指・薬指・小指【仮】
DIGITS=("Thumb","Index","Middle","Ring","Little")
GROUPS=("Hand",)+DIGITS


def distance(points,radius,height):
    """中心を原点、軸をZとする有限円筒の外形。内部は負。"""
    d=np.stack([np.linalg.norm(points[...,:2],axis=-1)-radius,
                np.abs(points[...,2])-height*.5],axis=-1)
    return np.minimum(d.max(-1),0)+np.linalg.norm(np.maximum(d,0),axis=-1)


class Hand:
    """可視面に使われる頂点を、最大重みの骨で掌・5指に分ける。"""
    def __init__(self,base,scale,side):
        if side not in ("L","R"):
            raise ValueError("hand は L または R")
        rig=base.rig
        self.side=side
        self.rig=rig
        self.scale=scale
        ids={rig.i["Hand."+side]:0}
        for j,name in enumerate(DIGITS,1):
            for k in range(1,4):
                ids[rig.i[f"{name}{k}.{side}"]]=j
        self.parts=[]
        labels=[]
        self.refs=[]
        for p in base.parts.values():
            if not any(rig.names[i] in p.W for i in ids) or not len(p.T):
                continue
            sf=Surface(p,rig,scale)
            if sf.weights is None:
                continue
            dominant=np.asarray(sf.weights.argmax(axis=1)).ravel()
            ix=sf.used[np.isin(dominant[sf.used],list(ids)) & ~sf.unbound[sf.used]]
            if len(ix):
                self.parts.append((sf,ix))
                self.refs.extend((p.name,int(i)) for i in ix)
                labels.extend(ids[i] for i in dominant[ix])
        self.labels=np.asarray(labels)
        if set(labels)!=set(range(6)):
            raise ValueError("手のひらと5指すべてに重みのある面が必要です")
        self.groups=[np.flatnonzero(self.labels==j) for j in range(6)]

    def vertices(self,M,weights):
        return np.concatenate([sf.vertices(M,weights)[ix] for sf,ix in self.parts])

    def measure(self,vertices,centers,held,radius,height,axes=None):
        """vertices・centers は同一座標のm。閉じた握りの最初の接点を追跡。"""
        vertices=np.asarray(vertices,float)
        centers=np.asarray(centers,float)
        held=np.asarray(held,bool)
        n=len(held)
        if (held.ndim!=1 or not held.any() or centers.shape!=(n,3) or
                vertices.shape!=(n,len(self.labels),3) or not np.isfinite(centers).all() or
                not np.isfinite(vertices).all() or not np.isfinite([radius,height]).all()
                or min(radius,height)<=0):
            raise ValueError("円筒と手の頂点、握り区間の指定が不正です")
        local=vertices-centers[:,None,:]
        if axes is not None:
            axes=np.asarray(axes,float)
            if (axes.shape!=(n,3,3) or not np.allclose(axes.swapaxes(1,2)@axes,np.eye(3),atol=1e-5)
                    or not np.allclose(np.linalg.det(axes),1)):
                raise ValueError("コップの姿勢は各コマの正規直交回転")
            local=local@axes
        sdf=distance(local,radius,height)
        gap=np.stack([sdf[:,ix].min(1) for ix in self.groups],1)
        near=np.abs(gap)<=mm_to_m(2)
        rows=np.arange(n)
        points=np.stack([local[rows,ix[sdf[:,ix].argmin(1)],:2] for ix in self.groups],1)
        radial=points/np.maximum(np.linalg.norm(points,axis=2,keepdims=True),1e-10)
        angles=np.degrees(np.arccos(np.clip((radial[:,1:2]*radial[:,2:]).sum(2),-1,1)))
        spread=np.sort(np.where(near[:,2:],angles,0),axis=1)[:,-2]
        grip=near[:,1] & (spread>=80)
        ids=np.flatnonzero(held)
        if np.any(np.diff(ids)!=1):
            raise ValueError("1回の連続した握りを指定してください")
        ref=ids[0]
        # 各コマで最近点を取り直すと、接点の滑りが消えてしまう。
        anchor=np.array([ix[np.argmin(sdf[ref,ix])] for ix in self.groups])
        drift=np.linalg.norm(local[:,anchor]-local[ref,anchor],axis=2)
        active=near[ref]
        slip=float(drift[held][:,active].max()) if active.any() else None
        worst,vi=np.unravel_index(sdf.argmin(),sdf.shape)
        deep=float(max(0,-sdf.min()))
        return dict(min_opposition_deg=float(spread[held].min()),held_frames=len(ids),opposed_frames=int(grip[held].sum()),
                    max_depth_mm=m_to_mm(deep),max_drift_mm=None if slip is None else m_to_mm(slip),
                    worst=dict(frame=int(worst),part=self.refs[vi][0],vertex=self.refs[vi][1]),
                    gap_mm={key:m_to_mm(gap[:,i]).round(4).tolist() for i,key in enumerate(GROUPS)},
                    ok=bool(grip[held].all() and deep<=mm_to_m(1) and slip is not None
                            and slip<=mm_to_m(2)))

def finger_pose(hand, x):
    """手首に対する指の回転。各指の曲げ角を3つの関節に分ける。
    x の8つ目は、親指を自分の軸でひねる度。あれば、親指は本当の曲げの軸（爪の裏＝腹の側）で曲がる"""
    from .tools import deg,Z,unit
    from ..body.fix import finger_axis
    roll=x[7] if len(x)==8 else None
    rig=hand.rig
    s=hand.side
    sign=1 if s=="L" else -1
    out={}
    for j,digit in enumerate(DIGITS):
        R=np.eye(3)
        for k in range(3):
            name=f"{digit}{k+1}.{s}"
            i=rig.i[name]
            axis=np.cross(rig.T[i]-rig.H[i],-Z)
            if j==0:
                if not k:
                    R=deg([0,1,0],x[0])@deg(Z,sign*x[1])
                    if roll is not None:
                        R=R@deg(unit(rig.T[i]-rig.H[i]),sign*roll)
                if roll is not None:
                    axis=finger_axis(rig,digit,sign,k+1)
                turn=x[2]*(.25,.35,.40)[k]
            else:
                turn=x[2+j]*(.30,.45,.25)[k]
            R=R@deg(axis,turn)
            out[name]=R
    return out


def open_pose(angles):
    """物を取りに行く手の形。力を抜き、人差し指から小指へ少しずつ深く曲げる。親指は握る形の手前まで回しておく"""
    # ひねりのある握りは親指が浅く開くので、閉じる途中で物に当たらないよう7度多く開いておく
    return np.r_[.8*angles[0],angles[1]-7*(len(angles)==8),16.,OPEN,angles[7:]]


def fit(hand,radius,height,natural=False,pad_first=False):
    """手首座標で指先の距離を最小化。接触させる点は反復のたびに選び直す。
    natural は、付け根でなく指の先の節を触れさせ、親指を人差し指・中指と向かい合わせる。
    pad_first は、親指をひねって腹を物へ向け、付け根だけに曲げを集めない。親指が人差し指の側へ立つので、
    1つの円筒を2人で上下に持つ手渡しでは手が重なる。運搬・日常動作は使っていない"""
    from scipy.optimize import least_squares
    from .tools import frame
    from ..body.fix import finger_axis
    r=hand.rig
    side=hand.side
    sign=1 if side=="L" else -1
    i=r.i["Hand."+side]
    wrist=r.H[i]
    def at(n):return r.H[r.i[n+"."+side]]
    forward=at("Middle1")-wrist
    up=at("Index1")-at("Little1")
    # 掌を円筒側へ。親指側を上、指先を正面に向ける。
    R=frame(np.array([1.,0.,0.]),np.array([0.,0.,1.])) @ frame(forward,up).T
    mats=[]
    for sf,ids in hand.parts:
        mats.append((sf.weights[ids],sf.part.V[ids]))
    keys=[r.i[f"{n}{k}.{side}"] for n in DIGITS for k in (1,2,3)]
    T=np.tile(np.eye(4)[:3],(len(r.names),1,1))
    gap=mm_to_m(.35)
    tips=None
    bone=r.T[keys[2]]-r.H[keys[2]]
    pad=np.cross(finger_axis(r,"Thumb",sign,3),bone/np.linalg.norm(bone))
    thick=natural and pad_first and radius>=THIN
    turns=lambda x:np.r_[x[:7],x[10:]]
    def evaluate(x):
        pose=finger_pose(hand,turns(x))
        for j in keys:
            D=pose[r.names[j]]
            parent=T[r.p[j]]
            T[j,:,:3]=D
            T[j,:,3]=(parent[:,:3]-D)@r.H[j]+parent[:,3]
        v=[]
        for W,V in mats:
            m=(W@T.reshape(len(T),12)).reshape(-1,3,4)
            v.append(np.einsum("nij,nj->ni",m[:,:,:3],V)+m[:,:,3])
        center=mm_to_m(x[7:10])*[1,-sign,1]
        transformed=(np.concatenate(v)-wrist)@R.T*hand.scale-center
        d=distance(transformed,radius,height)
        if tips is None:
            return np.array([d[g].min() for g in hand.groups])
        near=[g[d[g].argmin()] for g in (hand.groups[0],*tips)]
        level=transformed[near[1],2]-transformed[near[2:4],2].mean()      # 親指の腹の高さを、人差し指と中指の間へ
        inward=-transformed[near[1],:2]/max(np.linalg.norm(transformed[near[1],:2]),1e-9)
        face=float((T[keys[2],:,:3]@pad@R.T)[:2]@inward)      # 1 で、親指の腹が物をまっすぐ向く
        return d[near],np.array([d[g].min() for g in hand.groups]),level,face
    x0=np.array([55.,-70.,25.,87.,95.,99.,98.,.84*m_to_mm(np.linalg.norm(forward)*hand.scale),
                 m_to_mm(radius)+14.,-3.])
    if natural:
        labels=np.concatenate([np.asarray(sf.weights[ids].argmax(axis=1)).ravel() for sf,ids in hand.parts])
        tips=[np.flatnonzero(labels==r.i[f"{n}3.{side}"]) for n in DIGITS]
        if not all(map(len,tips)):
            raise ValueError("5指すべての先の節に重みのある面が必要です")
        x0[:7]=75.,-25.,35.,80.,86.,90.,90.
        def soft(x):
            near,deep,level,face=evaluate(x)
            d=m_to_mm(near-gap)
            turn=np.degrees(np.arccos(np.clip((np.trace(finger_pose(hand,turns(x))[f"Thumb1.{side}"])-1)/2,-1,1)))
            if thick:
                d[:2]*=PALM
            more=[.4*max(0.,turn-BASE),FACE*(1-face),.03*(x[10]-ROLL)] if thick else []
            return np.r_[np.where(d<0,3*d,d),more,3*np.minimum(m_to_mm(deep-gap),0),(LEVEL if thick else .06)*m_to_mm(level),.03*(x[:7]-x0[:7]),.06*(x[7:10]-x0[7:10])]
        low=[-10 if thick else 35,-48,5,50,50,50,50,30,m_to_mm(radius)+5,-18]
        high=[110,5,120 if thick else 85,140,145,150,155,95,m_to_mm(radius)+35,12]
        start=[x0]
        if thick:      # 浅く開いた親指からも解き、触れ方のよい方を採る（1つの出発点だと、体型で親指が届かない答えに落ちる）
            x0,low,high=np.r_[x0,ROLL],[*low,-70],[*high,70]
            start=[x0,np.r_[25.,-38.,50.,x0[3:10],-25.]]
        x=min((least_squares(soft,np.clip(s,low,high),bounds=(low,high),max_nfev=60,diff_step=1e-4) for s in start),key=lambda r:r.cost).x
        return R,mm_to_m(x[7:10])*[1,-sign,1],turns(x),m_to_mm(evaluate(x)[0])
    def residual(x):
        d=m_to_mm(evaluate(x)-gap)
        return np.r_[np.where(d<0,3*d,d),.022*(x[:7]-x0[:7]),.08*(x[7:]-x0[7:])]
    low=[40,-85,12,62,62,62,54,30,m_to_mm(radius)+5,-18]
    high=[100,-10,85,165,165,165,165,83,m_to_mm(radius)+35,12]
    res=least_squares(residual,np.clip(x0,low,high),bounds=(low,high),max_nfev=48,diff_step=1e-4)
    x=res.x
    return R,mm_to_m(x[7:])*[1,-sign,1],x[:7],m_to_mm(evaluate(x))



def grip_data(stage,plan,instruction):
    from ..core.coords import world_to_skel
    from .tools import deg,Z
    obj=stage.tool
    scale=obj["scale"]
    radius=instruction["握り半径m"]*scale
    center=np.asarray(instruction["握り中心m"],float)*scale
    if not mm_to_m(18)<=radius<=mm_to_m(50) or center[2]<=0 or np.linalg.norm(center[:2])>1e-7:
        raise ValueError("指の補正は直立した円筒の中央握り、半径18〜50mmに対応します")
    centers=obj["frames"][:,1:4]+deg(Z,obj["turn"])@center
    g=plan.report["grasp"]
    return g["side"],radius,2*center[2],centers,world_to_skel(centers-plan.root[:,:3,3],stage.scale)


def measure(stage,p,hand,instruction):
    from .. import film
    side,radius,height,centers,_=grip_data(stage,p,instruction)
    if hand.side!=side:
        raise ValueError("握りの左右が一致しません")
    events=p.report["grasp"]["events"]
    held=(np.arange(p.F)>=events["握る"]) & (np.arange(p.F)<=events["置く"])
    drivers={k:np.broadcast_to(np.ravel(a),(p.F,)) for k,a in stage.base.drive(p.D).items()}
    from .audit import frame_data
    shots=[shot for shot,(_,count) in zip(p.shots,film.shot_frames(p.shots,p.fps)) for _ in range(count)]
    vertices=[]
    for f in range(p.F):
        M,w=frame_data(stage,p,shots[f],f,drivers)
        vertices.append(hand.vertices(M,w))
    return hand.measure(np.array(vertices),centers,held,radius,height)


def refine(stage,p,source,instruction,hand,solution,elbow=0.,turn=None,away=None,hold=None):
    """円筒の側面に手を合わせて腕を再計算。元の姿勢と時間の指定は保持。
    hold: 円筒でない物を持つとき dict(点=握る所 (F,3) 骨格単位, 手前=触れる直前の手首のずれ m（前・外・上）, 開き=開いた指の曲げ)"""
    from .tools import ss5,mv,deg,Z,Y,unit,slerp
    from .sword import reach
    from ..core.coords import skel_to_world
    g=p.report["grasp"]
    side,radius,height,centers,goal=grip_data(stage,p,instruction) if hold is None else (hand.side,0.,0.,None,hold["点"])
    rig=stage.rig
    sign=1 if side=="L" else -1
    h=rig.i["Hand."+side]
    u=rig.i["UpperArm."+side]
    fore=rig.i["Forearm."+side]
    e=g["events"]
    start,touch,lock,down,free,end=[e[key] for key in ("手を伸ばす","触れる","握る","置く","離す","手を戻す")]
    t=np.arange(p.F)
    ready=start+max(1,round(.60*(touch-start)))
    withdraw=end-max(1,round(.60*(end-free)))
    approach=ss5(start,ready,t)-ss5(withdraw,end,t)
    if ready>=touch or withdraw<=free:
        raise ValueError("手を伸ばす区間・戻す区間を各3コマ以上にしてください")
    avoid=1-ss5(ready,touch,t)+ss5(free,withdraw,t)
    close=ss5(touch,lock,t)-ss5(down,free,t)
    R,offset,angles,_=solution
    # 手首は接触の前後に指を開ける分だけ外側へ逃がす。
    chest=p.D[rig.i["UpperChest"]]
    facing=chest[touch,:,0]
    # turn: 歩く・向き直る間も手を体の正面へ向けるための、コマごとの回転 (F,3,3)
    yaw=deg(Z,np.rad2deg(np.arctan2(facing[1],facing[0]))) if turn is None else turn
    target=yaw@R
    axis=yaw@Y*sign
    wrist=goal-(yaw@offset)/stage.scale
    natural=instruction.get("指")=="自然"
    # 自然な手は、4本を軽く曲げ、親指を手前に回して近づく。その分だけ外側と手前から寄せる
    if natural:
        # 手のひらを先に寄せ切ってから、指が閉じ終わる
        m=.4*(lock-touch)
        seat=1-ss5(touch-.2*(touch-start),lock-m,t)+ss5(down+.4*(free-down),free+.2*(end-free),t)
        back=(axis-yaw@np.array([1.,0.,0.]))*radius*.4 if hold is None else yaw@(np.asarray(hold["手前"])*[1,sign,1])
        wrist=wrist+back*seat[:,None]/stage.scale
    else:
        wrist=wrist+axis*(1-close[:,None])*radius*.035/stage.scale
    # away: 触れる前・離した後に手を逃がす向き m（前・外・上）。コマごとの列 (F,3)
    wrist+=avoid[:,None]*(yaw@np.array([-.145,sign*.075,.068]) if away is None else mv(np.broadcast_to(yaw,(p.F,3,3)),away*[1,sign,1]))/stage.scale
    # elbow がコマごとの列なら、その張りをそのまま使う
    outward=.77+(np.asarray(elbow,float) if np.ndim(elbow) else float(elbow)*np.sin(np.pi*ss5(touch,free,t)))
    pole=mv(chest,unit(-Z+sign*Y*outward[:,None]))
    A,B,_,_=reach(rig,side,p.P[u],wrist,pole)
    D=p.D.copy()
    for i,rotation in ((u,A),(fore,B),(h,np.broadcast_to(target,A.shape))):
        D[i]=slerp(source.D[i],rotation,approach)
    # 指は手首に対する回転を補間。掌の向きが違う場合も局所の握りを保つ。
    pose=finger_pose(hand,angles)
    loose=finger_pose(hand,open_pose(angles) if hold is None else hold["開き"]) if natural else None
    if natural:
        # 伸ばし始めから道のりの7割で最も開き、触れる少し前から閉じ始める。閉じ終わりは人差し指が先、小指が後
        widest=start+.7*(touch-start)
        rest=end-.7*(end-free)
        early=ss5(start,widest,t)-ss5(rest,end,t)
        a,b=touch-.2*(touch-start),free+.2*(end-free)
        grip={n:ss5(a,lock-k*(lock-touch),t)-ss5(down+k*(free-down),b,t) for n,k in zip(DIGITS,LAG)}
    own={u}
    for j,parent in enumerate(rig.p):
        if parent not in own:
            continue
        own.add(j)
        name=rig.names[j]
        if j not in (fore,h):
            local=source.D[parent].swapaxes(-1,-2)@source.D[j]
            if natural and name in pose:
                relative=lambda q:q[name] if parent==h else q[rig.names[parent]].T@q[name]
                local=slerp(local,np.broadcast_to(relative(loose),local.shape),early)
                local=slerp(local,np.broadcast_to(relative(pose),local.shape),grip[name[:-3]])
            elif name in pose:
                desired=pose[name] if parent==h else pose[rig.names[parent]].T@pose[name]
                local=slerp(local,np.broadcast_to(np.eye(3),local.shape),approach)
                curl=approach if name.startswith("Thumb") else close
                local=slerp(local,np.broadcast_to(desired,local.shape),curl)
            D[j]=D[parent]@local
    if "ElbowBend."+side in rig.i:
        D[rig.i["ElbowBend."+side]]=slerp(D[u],D[fore],.5)
    P=p.P.copy()
    for j in sorted(own-{u}):
        parent=rig.p[j]
        P[j]=P[parent]+mv(D[parent],rig.H[j]-rig.H[parent])
    for array,ref in ((D,source.D),(P,source.P)):
        for j in own:
            array[j,approach==0]=ref[j,approach==0]
    # 到達の検査に通るまで呼出し側の姿勢は変更しない。
    actual=P[h]+mv(D[h],R.T@offset/stage.scale)
    held=slice(lock,down+1)
    gap=m_to_mm(np.linalg.norm(actual[held]-goal[held],axis=1)*stage.scale)
    if not np.isfinite(gap).all() or gap.max()>.5:
        raise ValueError(f"指を合わせた握り位置まで届きません（{gap.max():.2f}mm）")
    p.D,p.P=D,P
    g["initial_clearance_mm"]=g.pop("finger_clearance_mm",{})
    g["initial_warnings"]=g.pop("warnings",[])
    g["hand_offset"]=(R.T@offset/stage.scale).tolist()
    g["max_gap_mm"]=float(gap.max())
    axis=mv(D[h,held],R.T@Z)
    g["max_tilt_deg"]=float(np.rad2deg(np.arccos(np.clip(axis[:,2],-1,1))).max())
    for record,point in zip(g["frames"],skel_to_world(actual,stage.scale)+p.root[:,:3,3]):
        record["hand_m"]=point.tolist()
        record["close"]=float(close[record["frame"]])
    return p

