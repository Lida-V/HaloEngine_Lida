"""人物ごとに素体、衣装、接地と動作を管理。扉と障害物は全員で共有する。"""
from copy import copy
import math
import numpy as np

FACES=("neutral","smile","joy","angry","blink","a")


def validate(rows):
    from ..world.studio_layers import points,number
    if not isinstance(rows,list) or len(rows)>3:
        raise ValueError("同行者は3人までです")
    for row in rows:
        if not isinstance(row,dict) or set(row)-{"at","floor","building","face","yaw","character"}:
            raise ValueError("同行者には at, floor, building, face, yaw, character を指定します")
        if "character" in row:
            character(row)
        points([row.get("at")])
        if row.get("face","neutral") not in FACES or not number(row.get("yaw",0),-360,360):
            raise ValueError("表情か向きが不正です")
        floor=row.get("floor",1)
        if type(floor)!=int or floor<1 or (floor>1 and not row.get("building")):
            raise ValueError("上階には建物名と階を指定してください")


def character(row):
    from .. import spec
    from ..core.base import ROOT
    c=row["character"]
    if not isinstance(c,dict) or not c:
        raise ValueError("character に人物の設計を指定してください")
    name=c.get("base",spec.default_base())
    if (not isinstance(name,str) or not name.replace("_","").replace("-","").isalnum()
            or not (ROOT/"assets/base"/name/"base.json").is_file()):
        raise ValueError("同行者の素体が見つかりません")
    return spec.normalize(dict(character=c))


def separate(world,row):
    """接地照会・衝突が両方とも同じ人物の階を見るようにする。"""
    from ..world.interior import Interior
    obj=copy(world)
    obj.ground=copy(world.ground)
    obj.ground.walk=[copy(f) if isinstance(f,Interior) else f for f in world.ground.walk]
    obj.interiors=[r for r in obj.ground.walk if isinstance(r,Interior)]
    found=False
    for room in obj.interiors:
        room.level,room.on=0,None
        if room.spec.name==row.get("building"):
            found=True
            level=row.get("floor",1)-1
            x,y=room.local(*row["at"])
            if (level>=room.spec.floors or (level and not room.flight)
                    or abs(x)>=room.hx-.14 or abs(y)>=room.hy-.14):
                raise ValueError("同行者の階か建物内の位置が不正です")
            room.level=level
            if room.flight:
                half,a,b,_=room.flight
                if abs(x)<half and a<y<b:
                    raise ValueError("階段途中を開始点にはできません")
    if "building" in row and not found:
        raise ValueError("同行者の建物が見つかりません")
    if world.contacts:
        obj.contacts=copy(world.contacts)
        obj.contacts.rooms=obj.interiors
        obj.contacts.ground=obj.ground
        # 障害物の現在位置は全員で共有。別の時刻へ巻き戻さない。
        obj.contacts.seek=world.contacts.seek
        height=character(row)["character"]["body"]["height"] if "character" in row else 1.65
        if not obj.contacts.clear(*row["at"],.22,height):
            raise ValueError("同行者の開始点が壁や家具に重なっています")
    return obj


def expression(g,name):
    from ..film.face import solve
    if name not in FACES:
        raise ValueError("表情は "+", ".join(FACES))
    if name=="neutral":return {}
    return {k:float(np.ravel(v)[0]) for k,v in solve({name:1.},marks=g.st.marks).items()}


def limit(start,end,z,height,peers):
    """円柱を線分に沿って掃引し、最初に触れる手前まで進む。上下に離れた相手は除外。"""
    dx,dy=end[0]-start[0],end[1]-start[1]
    length2=dx*dx+dy*dy
    if length2<1.e-18:return end
    fraction=1.
    for xy,bottom,h in peers:
        if z>=bottom+h or bottom>=z+height:continue
        x,y=start[0]-xy[0],start[1]-xy[1]
        proj=x*dx+y*dy
        if proj>=0:continue
        disc=proj*proj-length2*(x*x+y*y-.44**2)
        if disc>0:
            fraction=min(fraction,max(0.,(-proj-math.sqrt(disc))/length2-1.e-6))
    return end if fraction==1. else start+(end-start)*fraction


def bind(g,guests):
    """操作人物の固定刻みと、同行者の移動の双方で直前の確定位置を使う。"""
    from .native import accelerate
    accelerate(g.clips)
    if not guests:return
    from .contact import Contacts
    g.body_contacts=Contacts([g,*guests])
    for p in guests:accelerate(p.clips)
    g.guests=guests
    g.body_height=g.st.spec["character"]["body"]["height"]
    original=g.walkable
    def walkable(target,r=.22,end=None):
        start=g.pos
        peers=[(p.pos,p.z,p.height) for p in g.guests if math.dist(start,p.pos)<.44+math.dist(start,target)+.25]
        if not peers:return original(target,r,end)
        z=g.floor_height()
        allowed=limit(start,target,z,g.body_height,peers)
        q=original(allowed,r,end)
        reached=limit(start,q,z,g.body_height,peers)
        if end is not None and (allowed is not target or reached is not q):
            # その場で走り続けずに、実際に進んだ距離まで歩幅を落とす。
            g.speed=min(g.speed,math.dist(start,reached)/max(1.e-6,end-g.time))
        return reached
    g.walkable=walkable


def check_starts(world,rows,start,height):
    occupied=[(start,float(world.height(*start)),height)]
    for row in rows:
        w=separate(world,row)
        z=float(w.height(*row["at"]))
        h=character(row)["character"]["body"]["height"] if "character" in row else height
        if any(math.dist(pos,row["at"])<.44 and z<b+t and b<z+h for pos,b,t in occupied):
            raise ValueError("同じ高さの人物の開始位置は44cm以上離してください")
        occupied.append((row["at"],z,h))


class Companion:
    def __init__(self,g,row,previous=None):
        self.world=separate(g.st.world,row)
        self.pos=np.array(row["at"],float)
        self.yaw=row.get("yaw",0.)
        if previous:
            self.st=previous.st
            self.clips=copy(previous.clips)
            self.clips.__dict__.pop("step",None)
        elif "character" in row:
            from ..stage import Stage
            from ..play import Clips
            self.st=Stage(character(row),g.st.folder,world=False,plan_only=True,model_target="game")
            self.clips=Clips(self.st)
            self.st.R=g.st.R
        else:
            self.st=g.st
            self.clips=copy(g.clips)
        self.height=self.st.spec["character"]["body"]["height"]
        self.clips.reset_phase()
        self.clips.air=None
        self.face=row.get("face","neutral")
        self.current=None
        self.expressions={}
        self.pending=0.
        self.version=0
        self.step(g,"",0.)

    def step(self,g,keys,dt,thin=False):
        if thin and not keys and self.current==self.face and self.clips.mix["walk"]<.001:
            self.pending+=dt
            if self.pending<1/30:return
            dt=0.
        elapsed=dt+self.pending
        self.pending=0.
        self.version+=1
        v=np.array([int("D" in keys)-int("A" in keys),int("W" in keys)-int("S" in keys)],float)
        old=self.pos
        if v.any() and dt:
            v*=1.3*dt/math.hypot(*v)
            self.yaw=math.degrees(math.atan2(v[0],-v[1]))
            c=self.world.contacts
            peers=[(g.pos,g.floor_height(),g.body_height)]
            peers.extend((p.pos,p.z,p.height) for p in g.guests if p is not self)
            target=limit(old,old+v,self.z,self.height,peers)
            q=c.move(old,target,.22,self.height,g.time-dt,g.time) if c else target
            self.pos=limit(old,q,self.z,self.height,peers)
        speed=math.dist(self.pos,old)/dt if dt else 0.
        self.d,self.p=self.clips.step(elapsed,speed)
        self.z=float(self.world.height(*self.pos))
        if self.current!=self.face:
            if self.face not in self.expressions:
                self.expressions[self.face]=expression(self,self.face)
            self.weights=self.expressions[self.face]
            self.current=self.face

    def pose(self,g):
        a=math.radians(self.yaw)
        c,s=math.cos(a),math.sin(a)
        root=np.eye(4)
        root[:2,:2]=[[c,-s],[s,c]]
        root[:3,3]=[*self.pos,self.z]
        from .native import pose
        return pose(self.st.rig,self.d,self.p,root@self.st.root)


def shared_bones(clips):
    # place() が親の回転で配置する骨だけを対象にする。
    # 全周期の全キーで回転が同じなら補間・直交化後も親と同一変換。
    ids=np.arange(len(clips.par),dtype=np.int32)
    for group in clips.levels:
        if not len(group):continue
        parent=clips.par[group]
        same=np.ones(len(group),bool)
        for name in ("idle","walk","run"):
            d=clips.kind[name][0]
            same &= np.max(np.abs(d[group]-d[parent]),axis=(1,2,3))<1.e-10
        ids[group[same]]=ids[parent[same]]
    return ids


def attach(g,party):
    """通常描画では既存の参加者用骨パレットを使い、画面外の骨も補う。"""
    from ..play_network import Avatar,palette
    st=g.st
    from ..core.render import MAX_BONES
    avatars=[]
    send=st.R.bones
    offset=len(st.rig.names)
    # 主操作人物の描画に参照されない骨番号を同行者に貸す。
    # 布や後付け部品を含む登録済みスキンを調べ、骨の原本は変更しない。
    free=np.ones(MAX_BONES,bool)
    for _,vertices in st.R.mesh.values():
        free[vertices["j"][vertices["w"]>0]]=False
    slots=np.r_[np.arange(offset,MAX_BONES),np.flatnonzero(free[:offset])]
    cursor=0
    for i,p in enumerate(party):
        proxy=copy(g)
        proxy.st,proxy.clips,proxy.ipc_guard=p.st,p.clips,None
        proxy.clips=copy(p.clips)
        proxy.clips.__dict__.pop("step",None)
        capacity=(len(slots)-cursor)//(len(party)-i)
        aliases=shared_bones(p.clips)
        # 接触で独立に動く骨とその子は、通常歩行中に一致しても共有しない。
        active=g.body_contacts.tabs[i+1]["bone"]
        aliases[np.isin(aliases,active)]=np.flatnonzero(np.isin(aliases,active))
        aliases[active]=active
        mapping=palette(p.st.base,p.st.rig,1,capacity=capacity,aliases=aliases)
        span=slots[cursor:cursor+len(mapping[0])]
        avatar=Avatar(proxy,i,"#f5be72",p.pos,*mapping,bone_slots=span)
        avatar.span=span
        cursor+=len(span)
        avatars.append(avatar)
    table=np.empty((min(offset+cursor,MAX_BONES),3,4),np.float32)
    g.party_stats={"free":len(slots),"fallback_vertices":sum(len(layer.rows) for a in avatars for layer in a.extra),
                   "uploads":sum(len(a.extra) for a in avatars)}
    borrowed=slots[:cursor][slots[:cursor]<offset]
    owned=np.setdiff1d(np.arange(offset),borrowed)
    for avatar in avatars:
        avatar.stamp=None
        avatar.expression=None
        avatar.shapes=[q for q in avatar.parts+[part for part,_ in avatar.layers] if q.keys]

    def upload(main):
        if len(main)!=offset:
            return send(main)
        actors=[g,*party]
        poses=g.body_contacts.solve(actors,[main.copy()]+[p.pose(g) for p in party])
        main=poses[0]
        if len(borrowed):table[owned]=main[owned]
        else:table[:offset]=main
        for i,(avatar,p) in enumerate(zip(avatars,party)):
            # 待機中でも相手が近づけば変形し、離れたコマでは元の姿勢に戻す。
            stamp=None if g.body_contacts.correction or g.body_contacts.hits.any() else (p,p.version)
            if stamp is not None and avatar.stamp==stamp:continue
            for layer in avatar.extra:layer.reset()
            if avatar.expression!=p.face:
                st.R.apply_shapes(avatar.shapes,p.weights)
                avatar.expression=p.face
            matrices=poses[i+1]
            for layer in avatar.extra:layer.upload(st.R,matrices)
            table[avatar.span]=matrices[avatar.keep]
            avatar.stamp=stamp
        send(table)
    st.R.bones=upload
