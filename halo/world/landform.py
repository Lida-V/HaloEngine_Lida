# Copyright (c) 2026 Lida
"""岸までの距離を植生・地形・河床・遠景の水で共有する。"""
import numpy as np
from . import seasons
from .mesh import ss,fbm,noise,color,Part,Material


def valley_axis(y):
    # 宿の正面は固定。上流は奥の瀬を左へ回り、下流は右へ抜ける。
    y=np.asarray(y)
    return (-2.28*np.sin((y-4)*.209)*ss(4.,11.,y)+.48*np.sin(.49*y)*ss(8.,21.,y)
            +1.82*np.sin((y+10)*.23)*ss(11.,21.,-y))


def valley_width(y,side):
    # 左岸の張り出しと淵。歩道直下は法肩の位置を保つ。
    drift=.32*np.sin(.42*y+.3)+.14*np.sin(.95*y)+.06*np.sin(2.13*y)
    return 2.86+np.where(side<0,drift,.55*drift*ss(5,13,y))


def channel(y,seed):
    p=seed*.79
    return 1.38*np.sin(y*.31+p)+.43*np.sin(y*.72+.23*p), 1.65+.29*np.sin(y*.61+p)


def coast(x,seed):
    return 1.5+1.14*np.sin(x*.21+seed*.61)+.31*np.sin(.89*x+seed)


def bank(g,x,y):
    if getattr(g,"river",None) is not None:return g.river.project(x,y)[2]
    if g.profile=="kibune":
        dx=x-valley_axis(y)
        return abs(dx)-valley_width(y,dx)
    if g.profile=="coast": return coast(x,g.seed)-y
    mid,radius=channel(y,g.seed)
    return abs(x-mid)-radius


def level(profile,y):
    if profile=="kibune": return np.clip(y,-80.,80.)*.009
    return np.clip(y,-80.,80.)*.024 if profile=="stream" else np.zeros_like(y)


def terrain(g,x,y,h):
    r=np.hypot(x,y)
    k=g.seed+97
    if g.profile=="forest":
        return h+ss(1,6,r)*(.42*fbm(x/5,y/5,k,3)+.22*np.sin(.28*x+.14*y))
    if g.profile=="alpine":
        # 近くの鞍部から左右の岩稜へ。奥は角のある山肌と雪庇。
        ridge=1-abs(fbm(x/48,y/52,k,4))
        flanks=ss(3,31,abs(x+.23*y))
        spurs=ss(34,122,r)*(.16+.84*ridge**4)
        return h*.27+g.hills*(flanks*.26+spurs*1.56)*(1-ss(360,840,r))+.33*fbm(x/6,y/6,k+1,3)
    if getattr(g,"river",None) is not None:return g.river.carve(x,y,h,k)
    b=bank(g,x,y)
    if g.profile=="kibune":
        # 石積みの内側まで水深を確保。急な河床の法線が岸沿いに空を映すのを防ぐ。
        bed=-.35+.22*ss(-.73,.21,b)+.063*noise(x*1.5,y*1.5,k)
        # 奥は岩が水面の直下まで張り出す瀬、手前はゆっくり流れる淵。
        bed+=ss(2.,8.,y)*(.09+.178*np.cos(1.23*y+.47*x)+.064*noise(x*2,y*2,k+1))
        wall=ss(.015,.39,b)
        z=level(g.profile,y)
        terrace=np.where(x>0,1.05,1.46)
        rise=np.maximum(0.,b-np.where(x>0,4.,.64))
        # 遠い斜面ほど傾斜を緩め、細かい凹凸の振幅が標高と共に増え続けるのを防ぐ。
        slope=35*np.tanh(rise/35)*(.71+.47*fbm(x/16,y/18,k,4))
        # 山腹の尾根と雨裂。川沿いの歩道・河床はそのまま残す。
        warp=2.7*noise(x/13,y/11,k+3)
        ribs=1-np.abs(fbm(x/19,(y+warp)/6,k+12,4))
        gullies=ss(1.8,16.,rise)*(3.2*(ribs-.71)+.38*noise(x/2.1,y/2.9,k))
        valley=z+bed*(1-wall)+wall*(terrace+slope)+ss(1.,12.,rise)*h*.54+gullies
        # 遠方で谷筋を横切る尾根。手前の水路や歩道は変えない。
        shoulder=ss(67,127,abs(y)+11*noise(x/21,y/25,k+18))
        # 谷の向こうに段を隔てて重なる支尾根。沢に近い手前は平坦に保つ。
        crest=1-np.abs(fbm((x+.28*y+warp)/17,y/22,k+29,4))
        ridge=13+6*fbm((x+.31*y)/27,y/34,k+26,4)+4.6*crest**3
        valley+=ss(12,38,rise)*(2.3*crest**2+1.9*noise((x+.29*y)/4,y/9,k+24))
        # 奥の河床が尾根に入る地点から、崩れた岩の小さな段が連なる。
        talus=ss(65,82,y)*ss(9,4,np.abs(x-valley_axis(y)))
        valley+=talus*(.34*noise(x*1.6,y*1.3,k+39)+.7*noise(x*.47,y*.53,k+41))
        return valley+shoulder*(ridge-.55*slope)
    if g.profile=="stream":
        bed=-.245+.23*ss(-1.32,.1,b)+.082*noise(x*1.4,y*1.2,k)
        bed+=.09*np.sin(2.1*y+.44*x)*np.exp(-.32*b*b)
        valley=level(g.profile,y)+bed+.52*ss(-.2,1.65,b)+.12*np.maximum(0,b-2)
        return valley+(np.maximum(h,-.1)+.22*noise(x/2,y/3,k))*ss(.3,6,b)
    # 水側に遠景の山を作らず、砂浜から陸に向かって砂丘を盛り上げる。
    return np.clip(.103*b,-.94,1.5)+ss(.2,8,b)*(.32*noise(x/4,y/3,k)+np.maximum(-.1,h))


def paint(g,x,y,col):
    b=bank(g,x,y)
    if g.profile=="kibune":
        cover=ss(-.43,.37,fbm(x*.7,y*.7,23,3))[:,None]
        soil=color("#594735")*(1-cover)+seasons.valley("#687340",getattr(g,"season",None),"herb")*cover
        shade=fbm(x/6,y/5,g.seed+71,4)
        ridge=ss(4,16,b)[:,None]
        tone=lambda c:seasons.valley(c,getattr(g,"season",None),"soil")
        canopy=tone("#404a32")+(tone("#957748")-tone("#404a32"))*ss(-.32,.4,shade)[:,None]
        wet=ss(-.16,.47,fbm((x+.31*y)/8,y/3,g.seed+47,3))[:,None]
        canopy=canopy*(1-.55*wet)+.55*wet*tone("#33412f")
        scree=ss(47,72,y)[:,None]*(1-ss(2,9,b)[:,None])
        stone=color("#393730")+(color("#76694e")-color("#393730"))*cover
        soil=soil*(1-scree)+scree*stone*(.65+.56*noise(x*1.4,y*1.65,g.seed+78)[:,None])
        return (soil*(1-ridge)+canopy*ridge)*(.84+.44*noise(x*3,y*3,g.seed)[:,None])
    shale=color("#796b54" if g.profile=="stream" else "#aa8964")
    t=ss(-.25,1.24,b+.12*noise(x,y,g.seed))[:,None]
    return col*t+shale*(1-t)*(.91+.18*noise(x*2,y*2,g.seed+1)[:,None])


def continuation(world,g):
    """局所計算より外の川と沖。計算内では水位より下に入れ、端で連続させる。"""
    river=getattr(g,"river",None)
    if river is not None:
        strip=river.at(river.S[:,None],np.array([1.,-1.])*(river.radius+.13))
        x,y=strip.transpose(2,0,1)
        depth=.055
    elif g.profile in ("stream","kibune"):
        y=np.linspace(-86.,86.,861)
        mid,radius=channel(y,g.seed)
        if g.profile=="kibune":
            mid=valley_axis(y)
            x=np.stack((mid-valley_width(y,-1)-.39,mid+valley_width(y,1)+.39),axis=1)
        else:x=np.stack((mid-radius-.39,mid+radius+.39),axis=1)
        y=np.broadcast_to(y[:,None],x.shape)
        depth=.105 if g.profile=="kibune" else .055
    else:
        x=np.linspace(-950.,950.,1901)
        y=np.stack((coast(x,g.seed)-1.3,np.full_like(x,970.)),axis=0)
        x=np.broadcast_to(x,y.shape)
        depth=.125
    z=river.level(river.S).repeat(2) if river is not None else level(g.profile,y).ravel()
    v=np.column_stack((x.ravel(),y.ravel(),z-depth))
    idx=np.arange(len(v)).reshape(x.shape)
    a,b,c,d=[u.ravel() for u in (idx[:-1,:-1],idx[:-1,1:],idx[1:,:-1],idx[1:,1:])]
    t=np.vstack((np.column_stack((a,b,c)),np.column_stack((b,d,c))))
    m=Material("water.channel",tuple(color(dict(stream="#316d76",coast="#196980",kibune="#333728")[g.profile])),
               "water",alpha=.92,ink=0,shadow=False)
    world.__dict__.setdefault("_water",[]).append(Part("world.water.channel",v,t,[m]))
