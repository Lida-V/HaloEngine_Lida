# Copyright (c) 2026 Lida
"""冬から春の山あいの川。細かな枝、常緑の下草、石積みと木造の川沿い。単位はm。"""
import numpy as np
from .mesh import Mesh,color,box,tube,unit,lathe,noise
from .landform import valley_axis,valley_width
from . import seasons


def _edge(y,side):
    return valley_axis(y)+side*valley_width(y,side)


def _sticks(mesh,start,end,r1,r2,shade,facets=5):
    # 枝の太さは親から分岐ごとに減らす。切断面は次の枝と重ねる。
    axis=unit(end-start)
    tangent=unit(np.cross(axis,np.where(abs(axis[:,2:])<.89,[0,0,1.],[1.,0,0])))
    b=np.cross(axis,tangent)
    a=np.arange(facets)*2*np.pi/facets
    normal=tangent[:,None,:]*np.cos(a)[None,:,None]+b[:,None,:]*np.sin(a)[None,:,None]
    v=np.concatenate((start[:,None]+normal*r1[:,None,None],end[:,None]+normal*r2[:,None,None]),1)
    idx=np.arange(len(v)*facets*2).reshape(len(v),-1)[:,:facets]
    j=np.roll(idx,-1,axis=1)
    t=np.stack((idx,j,j+facets,idx,j+facets,idx+facets),2)
    c=np.concatenate((shade,shade*.92),1)
    mesh.raw(v,t,"bark",np.repeat(c.reshape(-1,3),facets,axis=0),ink=0)


def _woods(g,m,rng):
    trees=[]
    for side in (-1,1):
        for i in range(42):
            y=rng.uniform(-14,44)
            x=valley_axis(y)+side*rng.uniform(4.25 if side<0 else 8.6,20.)
            trees.append((x,y,rng.uniform(5,15),rng.uniform(-.22,.22)))
    trees.extend([(3.26,1.65,11.,-.23),(float(_edge(9.7,1))+.37,9.7,12.,-.19),(-4.4,3.8,12.,.26),
                  (-4.8,-3.,9.,.11),(float(_edge(14.2,-1))-1.3,14.2,10.,.34),(5.8,17.,12.,-.25)])
    x,y,h,lean=np.array(trees).T
    base=g.surface(x,y)
    pos=np.stack((x,y,base-.27),1)
    axis=unit(np.stack((lean,rng.uniform(-.13,.13,len(h)),np.ones(len(h))),1))
    thick=h*rng.uniform(.008,.019,len(h))
    length=h*.26
    bark=color("#564235")*rng.uniform(.46,1.6,(len(h),1))
    leaves=[]
    buds=np.random.default_rng([g.seed,6219])
    for depth in range(8):
        for j in range(3 if depth<3 else 2):
            axis=unit(axis+rng.normal(0,.095+.017*depth,axis.shape))
            end=pos+axis*length[:,None]/(3 if depth<3 else 2)
            tint=bark[:,None,:]*rng.uniform(.76,1.12,(len(pos),1,1))
            _sticks(m,pos,end,thick,thick*.89,tint,8 if depth<3 else 4)
            # 幹から遠い先端だけでなく、下枝の側芽からも短枝を出す。
            if 2<=depth<=5:
                ix=np.flatnonzero((abs(pos[:,0])<8)&(pos[:,1]>-6)&(pos[:,1]<22)&(pos[:,2]<11))
                if len(ix):
                    ix=buds.choice(ix,min(195,len(ix)),replace=False)
                    start=pos[ix]+(end[ix]-pos[ix])*buds.uniform(.12,.86,(len(ix),1))
                    twig=unit(axis[ix]+buds.normal(0,.91,start.shape)+[0,0,.35])
                    tip=start+twig*buds.uniform(.21,.77,(len(ix),1))
                    rr=buds.uniform(.006,.014,len(ix))
                    _sticks(m,start,tip,rr,rr*.46,tint[ix],3)
                    fork=np.repeat(tip,3,axis=0)
                    point=fork+unit(np.repeat(twig,3,axis=0)+buds.normal(0,.66,fork.shape))*buds.uniform(.13,.39,(len(fork),1))
                    _sticks(m,fork,point,np.repeat(rr*.48,3),np.repeat(rr*.09,3),np.repeat(tint[ix],3,0),3)
            pos=end
            thick*=.86
        if depth in (4,6): leaves.append(pos.copy())
        if depth==7: break
        k=3 if depth in (1,3) else 2
        pos,axis,thick,length,bark=[np.repeat(a,k,axis=0) for a in (pos,axis,thick,length,bark)]
        j=np.arange(len(pos))%k
        offset=unit(rng.normal(size=pos.shape))
        offset-=np.sum(axis*offset,axis=1)[:,None]*axis
        axis=unit(axis+np.where(j[:,None]==0,.25,1.38)*offset+[0,0,.14])
        thick*=np.where(j==0,.88,.63)
        length*=rng.uniform(.53,.94,len(pos))
        if depth>=2:
            # 競合で短枝が枯れ落ちる。段ごとに左右対称な分岐を残さない。
            keep=(j==0)|(rng.random(len(j))<.86)
            pos,axis,thick,length,bark=[a[keep] for a in (pos,axis,thick,length,bark)]
    # 冬芽の短枝。近い梢に偏らせ、分岐点と向きを変えた二節の小枝を束にする。
    fine=np.random.default_rng([g.seed,713])
    near=np.flatnonzero((abs(pos[:,0])<11)&(pos[:,1]>-7)&(pos[:,1]<29))
    ids=np.repeat(near,fine.integers(2,6,len(near)))
    if len(ids)>6100:ids=fine.choice(ids,6100,replace=False)
    root=pos[ids]-axis[ids]*length[ids,None]*fine.uniform(0,.44,(len(ids),1))
    direction=unit(axis[ids]+fine.normal(0,.61,root.shape)+[0,0,.16])
    span=fine.uniform(.16,.64,(len(ids),1))
    tip=root+direction*span*.57
    end=tip+unit(direction+fine.normal(0,.27,tip.shape))*span*.43
    r=fine.uniform(.003,.008,len(ids))
    _sticks(m,root,tip,r,r*.61,bark[ids,None],3)
    _sticks(m,tip,end,r*.61,r*.14,bark[ids,None],3)
    return np.concatenate(leaves)


def _leaflets(m,rng,centers,count,width,radius,tone):
    p=np.repeat(centers,count,axis=0)
    if not len(p):return
    p=p+rng.normal(size=p.shape)*radius
    size=rng.uniform(.44,1.37,(len(p),1))*width
    u=unit(rng.normal(size=p.shape))*size
    v=unit(np.cross(u,rng.normal(size=p.shape)))*size*.42
    colors=color(tone)*rng.uniform(.36,1.76,(len(p),1))*np.array([1.,1.,.91])
    # 葉先へ反り、主脈で折れた楕円形の葉。遠い群落は両端を絞った簡略形。
    near=(p[:,0]>2.4)&(p[:,0]<4.4)&(p[:,1]>-12)&(p[:,1]<1)&(p[:,2]<3)
    for mask,sections in ((near,4),(~near,1)):
        if not mask.any():continue
        pos,a,b,c=p[mask],u[mask],v[mask],colors[mask]
        if sections==1:
            # 谷筋から離れた株は細葉の一部を大きな葉にまとめ、投影面積を保つ。
            far=(np.hypot(pos[:,0]-3.5,(pos[:,1]+3.)*.64)>7.5)
            keep=~far | (np.arange(len(pos))%3!=0)
            scale=np.where(far[keep,None],1.21,1.)
            pos,a,b,c=pos[keep],a[keep]*scale,b[keep]*scale,c[keep]
            vtx=np.stack([pos-a-b,pos+a-b,pos+a+b,pos-a+b],1)
            uv=np.tile([[.002,.002],[.002,.998],[.998,.998],[.998,.002]],(len(pos),1))
            idx=4*np.arange(len(pos))[:,None]+[0,1,2,0,2,3]
            m.raw(vtx,idx,"broadleaf",np.repeat(c*1.17,4,axis=0),uv=uv,ink=0)
            continue
        n=unit(np.cross(b,a))*size[mask]
        pts=[pos-a]; tint=[c*.59]; faces=[]
        for i in range(sections):
            t=(i+1)/(sections+1)
            spine=pos+(2*t-1)*a+n*(.18*np.sin(np.pi*t)-.14*t*t)
            w=np.sin(np.pi*t)**.73*(1.05-.16*t)
            j=len(pts)
            pts.extend([spine+(b-n*.083)*w,spine,spine-(b+n*.097)*w])
            tint.extend([c*(.69+.29*t),c*(.98+.29*t),c*(.65+.4*t)])
            if i==0:faces.extend([(0,1,2),(0,2,3)])
            else:
                for l in (j,j+1):faces.extend([(l-3,l,l+1),(l-3,l+1,l-2)])
        faces.extend([(j,j+3,j+1),(j+1,j+3,j+2)])
        pts.append(pos+a-.14*n)
        tint.append(c*1.17)
        indices=np.arange(len(pos))[:,None,None]*len(pts)+np.array(faces)[None]
        # 近い葉は付け根から先端へ曲がりを強める。位相は房で共有。
        phase=np.mod(np.floor(pos[:,0]*3)*.317+np.floor(pos[:,1]*3)*.714,1.)
        tip=np.linspace(.1,1.,len(pts))
        wind=np.empty((len(pos),len(pts),4))
        wind[:,:,0]=.065+.12*tip
        wind[:,:,1]=.76*tip
        wind[:,:,2]=phase[:,None]*.49
        wind[:,:,3]=np.mod(pos[:,1:2]*21,1.)
        m.raw(np.stack(pts,1),indices,"leaf",np.stack(tint,1).reshape(-1,3),ink=0,
              wind=wind.reshape(-1,4))


def _crown(g,m,rng,tips):
    """川沿いの広葉樹の葉。春先は芽吹き、夏は青葉、秋は紅葉、冬は枝に残る枯れ葉だけ。"""
    season=getattr(g,"season",None)
    tones=seasons.VALLEY_LEAF.get(season)
    # 春先の葉はどの季節でも作り、後に続く草木の並びを変えない。
    _leaflets(m if tones is None else Mesh(),rng,tips[::6],27,.044,[.13,.12,.1],"#88784d")
    if tones is None:return
    own=np.random.default_rng([g.seed,2207])
    p=tips[::40] if season=="winter" else tips[own.random(len(tips))<.62]
    # 色は木立ごとにまとめ、隣り合う枝でばらばらにしない。
    pick=np.clip(((noise(p[:,0]/4.2,p[:,1]/4.2,g.seed+5)*.8+.5)*len(tones)).astype(int),0,len(tones)-1)
    for i,tone in enumerate(tones):
        if season=="winter":_leaflets(m,own,p,5,.04,[.10,.10,.08],tone)
        else:_leaflets(m,own,p[pick==i],15,.074,[.21,.21,.15],tone)


def roadside(y):
    t=np.clip((.35-y)/5.4,0,1)
    return 3.6+t*t*(3-2*t)*(1.01+.08*np.sin(1.17*y))


def road_z(y):
    return 1.12+.009*(y+5)


def _ferns(m,roots,rng,scale=None,tone="#778441"):
    """土手のシダ。弓なりの葉軸に左右交互の小葉をつけ、軸先まで細める。"""
    if not len(roots):return
    a=rng.uniform(0,6.28,(len(roots),1))+np.arange(6)*2.4+rng.normal(0,.23,(len(roots),6))
    a=a.ravel()
    p=np.repeat(roots,6,axis=0)
    along=np.c_[np.cos(a),np.sin(a),a*0]
    side=np.c_[-np.sin(a),np.cos(a),a*0]
    length=rng.uniform(.16,.43,(len(a),1))
    rise=rng.uniform(.66,1.38,length.shape)
    green=color(tone)*rng.uniform(.52,1.46,length.shape)
    if scale is not None:length*=np.repeat(scale,6)[:,None]
    def arc(t):
        return p[:,None]+length[:,None]*(t*along[:,None]+
            (rise[:,None]*t-.87*t*t)*[0,0,1])
    t=np.linspace(0,1,7)[None,:,None]
    d=side[:,None]*.0022*(1.06-t)
    v=np.stack((arc(t)-d,arc(t)+d),2)
    idx=14*np.arange(len(p))[:,None,None]+2*np.arange(6)[None,:,None]+[0,1,2,2,1,3]
    m.raw(v,idx,"leaf",np.repeat(green*.68,14,axis=0),ink=0)
    j=np.arange(16)[None,:,None]
    t=(.12+.054*j)+rng.uniform(-.012,.012,(len(p),16,1))
    origin=arc(t)
    reach=length[:,None]*(.036+.188*np.sin(np.pi*t)**.85)*rng.uniform(.77,1.15,t.shape)
    tip=origin+reach*((1-2*(j%2))*side[:,None]+(.31+.49*t)*along[:,None]+
                     rng.uniform(-.4,.48,t.shape)*[0,0,1])
    tint=green[:,None]*(.46+.62*t)*rng.uniform(.78,1.22,t.shape)
    # 中肋の左右で傾きと葉縁の張りを変え、先端に向けて垂らす。
    for near in (False,True):
        close=p[:,0]>0 if scale is None else np.hypot(p[:,0],p[:,1])<12
        pick=close==near
        if not pick.any():continue
        sections=[.12,.34,.61,.83] if near else [.23,.65]
        U=np.r_[0,np.repeat(sections,3),1][None,None,:,None]
        L=np.r_[0,np.tile([-1.,0.,1.],len(sections)),0][None,None,:,None]
        start=origin[pick,:,None]
        size=reach[pick,:,None]
        axis=along[pick,None,None]
        height=np.sin(np.pi*U)
        arch=rng.uniform(.07,.22,size.shape)
        turn=rng.uniform(-.42,.42,size.shape)
        vein=start+(tip[pick,:,None]-start)*U+size*height*(arch*[0,0,1]+.22*turn*axis)
        width=.161*size*height**.68*(1.26-.64*U)*rng.uniform(.86,1.14,vein[...,:1].shape)
        v=vein+width*(L*axis+(turn*L*U-.22*abs(L))*[0,0,1])
        shades=tint[pick,:,None]*(.68+.39*U+.19*height*(1-abs(L))+.057*L)
        wind=np.empty((*v.shape[:-1],4))
        wind[...,0]=.095*t[pick]
        wind[...,1]=t[pick]*(.14+.44*U[...,0])
        wind[...,2]=np.mod(a[pick,None,None],1.)*.49
        wind[...,3]=np.mod(17*t[pick],1.)
        end=v.shape[2]-1
        f=[0,1,2,0,2,3]
        for k in range(1,end-3,3):
            for b in (k,k+1):f.extend([b,b+1,b+3,b+1,b+4,b+3])
        f.extend([end-3,end-2,end,end-2,end-1,end])
        idx=v.shape[2]*np.arange(len(v)*16)[:,None]+f
        m.raw(v,idx,"leaf",shades.reshape(-1,3),wind=wind.reshape(-1,4),ink=0)


def _cover(g,m,rng):
    # 斜面と川沿いの下草は群落単位で葉の向きを散らす。季節で替わるのは色だけ。
    season=getattr(g,"season",None)
    herb=lambda c:seasons.valley(c,season,"herb")
    shrub=lambda c:seasons.valley(c,season,"shrub")
    y=rng.uniform(-14,51,3640)
    side=rng.choice([-1.,1.],len(y))
    x=_edge(y,side)+side*(rng.exponential(3.1,len(y))+.55)
    mask=(side<0)|(x>7.7)|(y>19)
    x,y=x[mask],y[mask]
    z=g.surface(x,y)
    p=np.stack((x,y,z),1)
    _leaflets(m,rng,p+[0,0,.09],23,.058,[.12,.12,.054],herb("#757944"))
    _leaflets(m,rng,p[::3]+[0,0,.21],35,.076,[.17,.18,.13],shrub("#505b2e"))
    # 日陰の常緑低木。樹冠の中に大小の枝と葉の群れを分ける。
    root=p[rng.choice(len(p),380)]
    h=np.clip(rng.lognormal(-.35,.61,len(root)),.25,2.35)
    q=root+np.c_[rng.normal(0,.25,(len(h),2)),h]
    bark=rng.uniform(.44,1.23,(len(h),1,1))*color("#564531")
    _sticks(m,root-[0,0,.16],q,h*.022,h*.009,bark)
    start=np.repeat(q,9,0)
    end=start+rng.normal(size=start.shape)*np.repeat(h,9)[:,None]*[.44,.4,.31]
    _sticks(m,start,end,np.repeat(h,9)*.009,np.repeat(h,9)*.002,np.repeat(bark,9,0),4)
    for i,tone in enumerate(("#38492b","#7b7746","#596336")):
        _leaflets(m,rng,end[i::3],33,.079,[.172,.19,.123],shrub(tone))
    # 石積みの上端から垂れる草と、土手の細い葉。
    y=np.repeat(rng.uniform(-13.,29.,191),12)+rng.normal(0,.235,191*12)
    side=np.where(rng.random(len(y))<.58,-1.,1.)
    x=_edge(y,side)+np.where(side<0,-.52,.43)+rng.normal(0,.096,len(y))
    p=np.c_[x,y,g.surface(x,y)]
    # 石の天端からではなく、細い土の帯と目地に根を置く。
    p[:,2]=np.where(x<0,1.56,1.29)+y*.009
    p[:,0]+=.04*np.sign(x)
    _leaflets(m,rng,p-[0,0,.036],12,.052,[.12,.16,.067],herb("#626333"))
    # 細長い垂れ枝。川岸の一部だけを覆う。
    a0=p[(x<0)&(np.sin(y*1.72)+np.sin(y*.63)>.54)]
    a0[:,0]=_edge(a0[:,1],-1)-.12
    a1=a0+rng.uniform([.04,-.27,-.86],[.21,.27,-.09],a0.shape)
    r=np.full(len(a0),.006)
    _sticks(m,a0,a1,r,r*.35,color("#555424")*np.ones((len(r),1,1)),4)
    vines=a0[:,None]+(a1-a0)[:,None]*rng.random((len(r),14,1))
    _leaflets(m,rng,vines.reshape(-1,3),3,.046,[.036,.04,.04],herb("#6c7033"))
    # 路肩の腐葉土と大小の落葉
    y=rng.uniform(-13,.24,1350)
    x=rng.uniform(3.28,roadside(y)+.21)
    z=np.where(x<3.54,1.315,np.where(x<3.76,1.252,
        np.where(x<roadside(y)-.06,1.143,np.where(x<roadside(y)+.06,1.202,1.172))))+.009*y
    litter=np.c_[x,y,z]
    for j,tone in enumerate(("#64442a","#957345","#443621")):
        _leaflets(m,rng,litter[j::3],2,.041,[.023,.03,.006],tone)
    if season=="autumn":
        # 紅葉の落ち葉を、路肩から道の中ほどまで重ねる。
        fall=np.random.default_rng([g.seed,1021])
        for j,tone in enumerate(seasons.LITTER):
            _leaflets(m,fall,litter[j::3],3,.047,[.13,.06,.004],tone)
    y=np.repeat(rng.uniform(-12,-1.85,48),4)+rng.normal(0,.14,192)
    x=3.81+np.maximum(roadside(y)-3.94,0)*rng.random(len(y))
    margin=np.c_[x,y,road_z(y)-.038]
    _leaflets(m,rng,margin[::2]+[0,0,.094],7,.066,[.083,.11,.045],herb("#575c2a"))
    # 根のある場所だけに群生させ、道路や階段の中央は残す。
    bank=p[(p[:,1]>-9)&(p[:,1]<14)&(p[:,0]<0)]
    _ferns(m,np.vstack((bank[::11],margin[::5])),np.random.default_rng([g.seed,187]),tone=herb("#778441"))
    origin=np.repeat(np.vstack([p,margin]),10,axis=0)
    a=rng.uniform(0,np.pi*2,len(origin))
    d=np.c_[np.cos(a),np.sin(a),rng.uniform(-.45,2.1,len(a))]*rng.uniform(.06,.27,(len(a),1))
    w=np.c_[-np.sin(a),np.cos(a),np.zeros_like(a)]*rng.uniform(.004,.021,(len(a),1))
    # 水際の葉は一枚ごとに撓み、ねじれ、先細りを変える。
    for near in (False,True):
        mask=((origin[:,0]>0)&(origin[:,1]<5))==near
        count=6 if near else 1
        u=np.arange(count)[None,:,None]/count
        bend=rng.uniform(.035,.14,(mask.sum(),1,1))
        center=origin[mask,None]+d[mask,None]*u
        center[:,:,2:]+=4*bend*u*(1-u)
        twist=rng.uniform(-1.8,1.8,bend.shape)*u
        width=w[mask,None]*(.58 if near else 1.)
        span=width*(1-u**1.65)*np.cos(twist)
        span[:,:,2:]+=np.linalg.norm(width,axis=2,keepdims=True)*np.sin(twist)*(1-u)
        v=np.stack((center-span,center+span),2).reshape(mask.sum(),-1,3)
        tip=origin[mask]+d[mask]
        if not near:tip[:,2]+=bend[:,0,0]*.67
        v=np.concatenate((v,tip[:,None]),1)
        f=np.arange(count-1)[:,None]*2+[0,1,2,2,1,3]
        f=np.r_[f.ravel(),[2*count-2,2*count-1,2*count]]
        idx=np.arange(len(v))[:,None]*(2*count+1)+f
        tint=rng.uniform(.39,1.56,(len(v),1))*herb("#677539")
        shades=tint[:,None]*np.linspace(.4,1.29,2*count+1)[None,:,None]
        m.raw(v,idx,"blade",shades.reshape(-1,3),ink=0)


def _wall(m,side,rng,river=None):
    """護岸に沿った座標で自然石を割り付け、目地・欠け・水際の黒ずみを重ねる。"""
    from scipy.spatial import Voronoi
    # y は下流側からの距離。既存の川沿いでは実際の世界 Y を使う。
    start,end=(-16.,32.) if river is None else (0.,river.L)
    h=(1.716 if side<0 else 1.43) if river is None else river.cfg["height"]+.16
    def bank(y,z):
        return _edge(y,side)+side*(-.21+.27*z+.046*np.sin(y*1.9+side))
    def crest(y):
        return h+.048*np.sin(y*1.86)+.023*np.cos(y*4.6+side)
    def surface(q,inset):
        y,z=q.T
        z=z*crest(y)/h
        if river is not None:
            s=river.L-y
            dx=-.035+.20*z/h+.024*np.sin(2*y+side)+inset
            return np.c_[river.at(s,side*(river.radius+dx)),z-.16+river.level(s)]
        return np.c_[bank(y,z)+side*inset,y,z-.16+.009*y]
    # 実際の高さより横を縮めて種を撒き、横長の野面石を多くする。
    sites=[]
    count=630 if river is None else max(10,int(river.L*h*9))
    for _ in range(count):
        p=rng.uniform([start/1.7,0],[end/1.7,h])
        radius=rng.uniform(.158,.34)
        if sites and np.min(np.sum((np.asarray(sites)-p)**2,axis=1))<radius**2:continue
        sites.append(p)
    y,z=np.asarray(sites).T
    # 鏡映して端のセルを閉じる。天端、底、左右端は切りそろう。
    mirrors=np.vstack([np.c_[y,-z],np.c_[y,2*h-z],np.c_[2*start/1.7-y,z],np.c_[2*end/1.7-y,z]])
    cells=Voronoi(np.vstack([sites,mirrors]))
    for i in range(len(sites)):
        ring=cells.vertices[cells.regions[cells.point_region[i]]]*[1.7,1]
        center=ring.mean(0)
        r=ring-center
        ring=ring[np.argsort(np.arctan2(r[:,1],r[:,0]))]
        # 水に洗われる位置ほど角を大きく落とす。辺上の二点をつなぎ、面の中央まで膨らませる。
        wet=1-center[1]/h
        cut=rng.uniform(.10,.25,(len(ring),1))+.096*wet
        perimeter=np.stack([ring+cut*(np.roll(ring,s,axis=0)-ring) for s in (1,-1)],1)
        r=perimeter.reshape(-1,2)-center
        n=len(r)
        shift=rng.uniform(-.068,.048)
        relief=np.clip(np.mean(np.linalg.norm(r,axis=1))*.54,.052,.163)
        wobble=rng.uniform(-.012,.012,n)
        v=np.vstack([surface(center+.49*r,shift-relief*.86+wobble*.45),
                     surface(center+.85*r,shift-relief*.56+wobble),
                     surface(center+.978*r,shift+wobble),
                     surface(center+1.04*r,.42),
                     surface(center[None],shift-relief)])
        # 面の奥の隙間を暗くし、川下側には苔のたまりを作る。
        base=color("#928671")*rng.uniform(.39,1.42)
        above=v[:,2] if river is None else v[:,2]-river.level(river.L-center[0])
        damp=np.clip(1.11-above*.9+.25*np.sin(v[:,1]*1.6),0,1)[:,None]
        moss=np.clip(.21+.52*damp+.38*np.sin(center[0]*1.32+side)+rng.normal(0,.14,(len(v),1)),0,.91)
        col=(base*(1-moss)+color("#636029")*moss)*(1-.43*damp)
        col[2*n:4*n]*=.57
        faces=[[4*n,(j+1)%n,j] for j in range(n)]
        faces.append(list(range(3*n,4*n)))
        for a in (0,n,2*n):
            for j in range(n):
                k=(j+1)%n
                faces.append([a+j,a+k,a+k+n,a+j+n])
        if side<0:faces=[f[::-1] for f in faces]
        m.add(v,faces,"stone",col,angle=68,orient=False,ink=0)
    # 曲面上で奥の面が離れても、石の隙間から空が抜けないように裏込めを置く。
    y=np.linspace(start,end,int(np.ceil((end-start)*4))+1)
    v=surface(np.c_[np.repeat(y,3),np.tile([-.38,.24,h],len(y))],
              np.tile([-.018,.034,.105],len(y)))
    faces=np.repeat(np.arange(len(y)-1)*3,2)[:,None]+np.tile([[0,1,4,3],[1,2,5,4]],(len(y)-1,1))
    m.add(v,faces if side>0 else faces[:,::-1],"stone","#403b29",orient=False,ink=0)
    y=start
    while y<end-.02:
        length=rng.uniform(.39,1.25)
        if river is not None:length=min(length,end-y)
        v,f=box((.57,length-.009,rng.uniform(.087,.134)),(0,y+length*.5,0))
        if river is None:
            v[:,0]+=_edge(v[:,1],side)+side*.38
            v[:,2]+=crest(v[:,1])-.15+.009*v[:,1]
        else:
            s=river.L-v[:,1]
            v[:,2]+=crest(v[:,1])-.15+river.level(s)
            v[:,:2]=river.at(s,side*(river.radius+.23)+v[:,0])
        m.add(v,f,"stone",color("#928976")*rng.uniform(.55,1.18),orient=False,ink=0)
        y+=length


def _tread(m,rng,k):
    """上面は歩行の段高に合わせ、踏み跡の濃淡、磨耗した鼻と板の反りを分ける。"""
    y=.69+.292*k
    z=1.3035+.164*k
    # 段鼻の角を丸め、手前と奥で板を継ぐ。
    for panel,(front,back) in enumerate(((-.15,.027),(.032,.15))):
        x=np.linspace(-.635,.635,25)+rng.uniform(-.006,.006)
        wear=np.exp(-((x-rng.normal(.03,.075))/.32)**2)
        edge=rng.normal(0,.002,len(x))+.012*wear
        profile=np.array([(back,-.084),(back,0),(front+.018,0),
                          (front+.005,-.004),(front,-.014),(front,-.069),(front+.012,-.084)])
        v=np.zeros((len(x),len(profile),3))
        v[:,:,0]=4.02+x[:,None]
        v[:,:,1:]=profile+[y,z]
        v[:,2:6,1]+=edge[:,None]
        v[:,3:6,2]-=.004*wear[:,None]
        v[:,:,2]+=np.sin(x*6+k)[:,None]*.0013
        a=np.arange(v.shape[0]*v.shape[1]).reshape(v.shape[:2])
        b=np.roll(a,-1,axis=1)
        f=np.stack([a[:-1],b[:-1],b[1:],a[1:]],2).reshape(-1,4)
        tone=color("#785334" if k%3 else "#654832")*rng.uniform(.67,1.15)
        light=np.array([.47,.91,1.04,1.61,1.26,.54,.35])
        stain=rng.uniform(.82,1.04,len(x))+.49*wear
        colors=tone*light[None,:,None]*stain[:,None,None]
        first=m.add(v.reshape(-1,3),list(f)+[a[0,::-1],a[-1]],"wood",colors.reshape(-1,3),angle=53,orient=False,ink=0)
        m.timber.append((first,m.n,[4.02,y,z],np.eye(3),0))
        for end in (-.552,.552):
            pos=[4.02+end+rng.uniform(-.009,.009),y+(front+back)/2,z]
            m.add(*tube([np.array(pos)-[0,0,.008],np.array(pos)+[0,0,.004]],.009,7),
                  "iron","#2a2521",orient=False,ink=0)


class Lantern:
    """吊り元を固定。風の平均荷重と振り子の固有周期で位置と反射の中心を同時に動かす。"""
    def __init__(self,mesh,wind):
        self.pivot=np.array([4.52,3.61,4.84])
        self.v=mesh.V-self.pivot
        self.speed=wind["speed"]
        self.yaw=np.radians(wind["yaw"])
        self.gust=wind["gust"]

    def rotate(self,t):
        a=self.yaw+.23*np.sin(1.68*t)
        axis=np.array([np.cos(a),np.sin(a),0])
        k=np.sqrt(9.81/.39)
        load=min(.29,.012*self.speed**2)
        theta=load*(1+self.gust*(np.sin(1.7*t)+.67*np.sin(k*t+.4)+.23*np.sin(4.6*t)))
        x,y,_=axis
        return (np.cos(theta)*np.eye(3)+(1-np.cos(theta))*np.outer(axis,axis)
                +np.sin(theta)*np.array([[0.,0.,y],[0.,0.,-x],[-y,x,0.]]))

    def __call__(self,t):
        return self.pivot+self.v@self.rotate(t).T

    def bounce(self,t):
        return [*(self.pivot-.39*self.rotate(t)[:,2]),.181,*color("#a12d1d"),.9]


def _checks(m,v,face,length,width,vertical,rng):
    """板の乾燥割れ。箱の面を割った対角線を境に、実際の三角面上で細い裂け目を曲げる。"""
    a,b,c,d=v[face]
    normal=unit(np.cross(b-a,d-a))
    for _ in range(min(6,1+int(length*1.8))):
        t=np.linspace(0.,1.,14)
        span=min(.93,rng.uniform(.067,.44)/length)
        along=rng.uniform(.01,.99-span)+t*span
        # 木口から伸びた割れと、途中から始まる割れ。
        if rng.random()<.43:along=.002+t*span
        if rng.random()<.5:along=1-along
        cross=rng.uniform(.13,.87)+np.cumsum(rng.normal(0,.00039,len(t)))/width
        split=rng.uniform(.00039,.00142)*(.08+np.sin(t*np.pi)**.61)/width
        s=np.clip(cross[:,None]+split[:,None]*[-1.,.54,1.47],.008,.992)
        u,w=(s,along[:,None]) if vertical else (along[:,None],s)
        # (0,1,2) と (0,2,3) の重心座標。
        p=a+u[...,None]*(b-a)+w[...,None]*(d-a)+np.minimum(u,w)[...,None]*(a+c-b-d)
        p+=normal*np.array([.00045,.00026,.00059])[None,:,None]
        col=np.array([color("#302117"),color("#190f0b"),color("#926d46")])
        ix=np.arange(len(t)-1)[:,None]*3
        f=np.hstack([ix+[0,1,4,0,4,3],ix+[1,2,5,1,5,4]])
        if vertical!=(along[0]>along[-1]):f=f.reshape(-1,3)[:,::-1]
        m.raw(p,f,"checks",np.tile(col,(len(t),1)),ink=0)


def _inn(m,rng,lantern):
    m.timber=[]
    fissures=np.random.default_rng(rng.integers(100000))
    def block(c,size,at,mat="wood",angle=0.):
        co,si=np.cos(angle),np.sin(angle)
        rot=np.array([[1.,0.,0.],[0.,co,-si],[0.,si,co]])
        v,f=box(size,at,rot)
        tone=color(c)*rng.uniform(.85,1.12,(len(v),1))
        if mat=="wood":
            v+=rng.normal(0,.0019,v.shape)
            tone*=np.where(v[:,2:]<at[2],.68,1.)
        first=m.add(v,f,mat,tone,orient=False,ink=0)
        if mat=="wood":
            axis=np.argmax(size)
            m.timber.append((first,m.n,at,rot,axis))
            if at[1]<5 and axis!=1 and size[axis]>.3 and size[2-axis]>.034:
                _checks(m,v,f[2],size[axis],size[2-axis],axis==2,fissures)
    def post(a,b,r,c="#343633"):
        m.add(*tube([a,b],r,8),"iron",c,orient=False,ink=0)
    # 路肩・側溝・柵
    # 階段前で広がる歩道。路肩の縁石と土も同じ境界を使う。
    for y in np.arange(-15.,5.,.5):
        v,f=box((1.,.5,.12),(0,y+.25,0))
        left=roadside(v[:,1])
        v[:,2]+=road_z(v[:,1])-.06
        v[:,0]=np.where(v[:,0]<0,left,6.12)
        m.add(v,f,"lane","#73706b",orient=False,ink=0)
        v[:,0]=np.where(v[:,0]<6.,3.43,left)
        v[:,2]-=.03
        m.add(v,f,"earth","#40382b",orient=False,ink=0)
        v,f=box((.12,.493,.119),(0,y+.25,0))
        v[:,0]+=roadside(v[:,1])
        v[:,2]+=road_z(v[:,1])-.026
        m.add(v,f,"stone",color("#847e70")*rng.uniform(.71,1.09),orient=False,ink=0)
    for y in np.arange(-13.,1.,1.25):
        block("#948e80",(.19,1.243,.16),(3.67,y,1.17+.009*y),"stone")
        post((3.69,y,1.2+.009*y),(3.69,y,1.91+.009*y),.023)
    for z in (1.49,1.9):post((3.69,-13,z-.117),(3.69,.4,z+.0036),.017)
    for y in np.arange(-12.,19.,2.1):
        x=_edge(y,-1)-.80
        post((x,y,1.36+.009*y),(x,y,2.44+.009*y),.023)
        for z in (1.96,2.39):
            post((x,y,z+.009*y),(_edge(y+2.1,-1)-.80,y+2.1,z+.009*(y+2.1)),.018)
    # 木造の川床、格子、庇、雨樋。階段の側桁と手すりも傾斜に合わせる。
    for j in range(3):
        y0=3.8+5.15*j
        x0=3.44
        for x in (x0,x0+1.2,x0+3.8):
            for y in (y0,y0+2.5,y0+5):
                block("#48311f",(.16,.16,4.56),(x,y,3.12))
        for h in (2.74,5.4):
            block("#472b1c",(4.54,5.08,.24),(x0+1.97,y0+2.5,h))
        for i in range(23):
            block(color("#83553a")*rng.uniform(.58,1.3),(1.64,.214,.067),(x0+.53,y0+.11+i*.22,2.9))
            if j!=1 or i%3:
                block("#402815",(.05,.038,1.86),(x0+1.26,y0+.11+i*.22,4.07))
            block("#5c3d26",(.043,.055,.84),(x0,y0+.11+i*.22+rng.uniform(-.011,.011),3.37))
        if j!=1:
            for i in range(18+8*j):
                post((x0-.075,y0+.44,5.1-.043*i),(x0-.075,y0+2.28,5.1-.043*i),.022,"#9c8154")
        # 雨樋と縦樋の曲がり、留めバンド。
        pipe=[(x0-.57,y0+1.8,5.37),(x0-.57,y0+1.8,5.13),
              (x0-.16,y0+1.8,4.87),(x0-.16,y0+1.8,1.38),(x0-.39,y0+1.8,1.18)]
        m.add(*tube(pipe,.054,10),"iron","#4a382a",orient=False,ink=0)
        for z in (1.68,3.2,4.48):
            post((x0-.16,y0+1.8,z),(x0-.16,y0+1.8,z+.047),.063,"#292925")
        block("#b69768",(.082,5.,2.26),(x0+1.34,y0+2.5,4.12),"plaster")
        block("#452f22",(.15,5.1,.103),(x0,y0+2.49,3.8))
        block("#28272a",(5.45,5.25,.18),(x0+1.92,y0+2.5,5.59),"roof")
        for y in np.arange(y0,y0+5.,.213):
            block("#373434",(5.45,.078,.055),(x0+1.92,y,5.698),"roof")
        post((x0-.57,y0,5.38),(x0-.57,y0+5.12,5.38),.059)
        post((x0-.08,y0,1.08),(x0-.08,y0,5.43),.053)
        if not j:
            # 暖簾の奥は深い引き戸。奥の建具、敷居、左右の見込みを別の面にする。
            block("#241f19",(1.23,.08,2.42),(x0+1.99,y0+.41,4.05))
            for x in (x0+1.4,x0+2.55):
                block("#533922",(.088,.56,2.19),(x,y0+.15,3.99))
            block("#795032",(1.25,.68,.099),(x0+1.98,y0+.09,2.912))
            for x in (x0+1.69,x0+2.24):
                block("#ac8658",(.49,.034,1.04),(x,y0+.341,3.976),"plaster")
                for z in (3.48,3.81,4.14,4.47):
                    block("#513321",(.536,.054,.034),(x,y0+.306,z))
                for dx in (-.256,.256):
                    block("#472c19",(.045,.068,1.94),(x+dx,y0+.292,3.92))
            # 懐のある軒。垂木の端部と方杖が壁に落とす陰を分ける。
            block("#241d17",(4.68,.93,.096),(x0+1.83,y0-.29,5.47))
            block("#704529",(4.65,.095,.155),(x0+1.83,y0-.77,5.42))
            for x in np.arange(x0-.42,x0+4.1,.235):
                block("#654328",(.095,1.03,.124),(x,y0-.266,5.342),angle=.065)
            for x in (x0+.04,x0+1.32,x0+2.56,x0+3.83):
                block("#553820",(.117,.75,.105),(x,y0-.37,5.065),angle=-.75)
                block("#7c5130",(.189,.56,.096),(x,y0-.34,5.216))
            block("#463221",(4.12,.13,1.54),(x0+1.91,y0,1.89))
            block("#c5aa7b",(1.28,.10,2.26),(x0+.64,y0+.78,4.09),"plaster")
            for x in np.arange(x0+.04,x0+1.29,.13):
                block("#5a3624",(.035,.067,2.29),(x+rng.uniform(-.005,.005),y0+.703,4.08))
            # 入口の張り出しと小さな提灯
            block("#33251f",(1.8,1.08,.096),(x0+.71,y0+.1,4.99),"roof",.19)
            block("#4c3021",(1.93,.082,.115),(x0+.71,y0-.42,4.89))
            for x in (x0+.04,x0+1.34):
                block("#503323",(.085,1.1,.09),(x,y0+.1,4.67),angle=.52)
            cord=x0+1.08
            lantern.add(*tube([(cord,y0-.19,4.84),(cord,y0-.19,4.67)],.009,8),"iron","#343633",ink=0)
            v,f=lathe([(.084,0),(.154,.09),(.17,.25),(.146,.39),(.08,.44)],16)
            lantern.add(v+[cord,y0-.19,4.23],f,"cloth","#a12d1d",ink=0)
            for z in (4.22,4.65):
                lantern.add(*tube([(cord,y0-.19,z),(cord,y0-.19,z+.044)],.097,8),"iron","#241c16",ink=0)
            for z in (3.11,3.75,4.43,5.16):
                block("#492d1b",(1.37,.082,.049),(x0+.64,y0+.675,z))
            for x in np.arange(x0-.47,x0+4.6,.24):
                block("#755237",(.11,1.04,.13),(x,y0+.18,5.34))
            # 暖簾は棒から吊り、下端に風でずれるひだを作る。
            post((x0+1.26,y0-.34,4.99),(x0+2.72,y0-.34,4.99),.022,"#825637")
            for j in range(4):
                u,t=np.meshgrid(np.linspace(0,1,10),np.linspace(0,1,9))
                x=x0+1.34+j*.322+u*.314-.045*t*t
                y=y0-.34-(.027+.1*t)*np.sin(u*7+j*.4)-.08*t
                z=4.98-(.69+.055*np.sin(j*3.8))*t+.026*t*np.cos(6*u)
                v=np.stack((x,y,z),2).reshape(-1,3)
                k=(np.arange(8)[:,None]*10+np.arange(9)).ravel()
                m.add(v,np.c_[k,k+10,k+11,k+1],"cloth","#933b2e",orient=False,ink=0)
            # 半分巻いた葦簀、竹の桟と縛り紐
            for k in range(24):
                post((x0-.08,3.33,5.26-.022*k),(x0+.87,3.33,5.25-.022*k),
                     .011,color("#c3995d")*rng.uniform(.59,1.02))
            post((x0-.107,3.33,4.72),(x0+.89,3.33,4.71),.055,"#896032")
            for x in (x0+.07,x0+.73):
                post((x,3.266,4.68),(x,3.32,5.35),.009,"#392a1f")
            # 提灯の竹ひご
            for h in np.linspace(.064,.397,11):
                r=np.interp(h,[0,.09,.25,.39,.44],[.084,.154,.17,.146,.08])
                v,f=lathe([(r+.003,h),(r+.003,h+.007)],16,cap=False)
                lantern.add(v+[cord,y0-.19,4.23],f,"cloth","#653024",ink=0,orient=False)
            block("#6e4e35",(1.43,.35,.085),(4.02,3.77,2.894))
            block("#e2d4b9",(1.2,.12,2.23),(x0+3.19,y0,4.08),"plaster")
            # 柱脚の黒ずみ、縦羽目板の目地と腰板。戸の奥を暗くし框と桟に光を受ける。
            x=x0-.05
            while x<x0+3.88:
                width=rng.uniform(.106,.19)
                block(color("#64422c")*rng.uniform(.53,1.38),(width-.006,.07,1.42),
                      (x+width*.5,y0-rng.uniform(.072,.087),1.96))
                x+=width
            for x in (x0+.02,x0+1.33,x0+2.56,x0+3.83):
                block("#42291d",(.124,.18,4.35),(x,y0-.12,3.2))
                block("#32261e",(.17,.21,.46),(x,y0-.12,1.32))
            for z in (1.48,2.64,2.9,4.95,5.21):
                block("#3b2719",(4.01,.134,.085),(x0+1.91,y0-.15,z))
            for x in np.arange(x0+2.62,x0+3.78,.138):
                block("#473225",(.042,.08,2.21),(x,y0-.1,4.1))
            for x in np.arange(x0+1.44,x0+2.55,.109):
                block("#35241c",(.032,.055,1.58),(x,y0+.224,3.74))
            post((x0-.21,y0-.36,1.14),(x0-.21,y0-.36,5.42),.067,"#493323")
            for z in (1.55,2.94,3.86,5.27):
                post((x0-.21,y0-.36,z),(x0+.09,y0,z),.023)
            for k in range(11):
                _tread(m,rng,k)
                block("#312719",(1.21,.048,.124),(4.02,.741+k*.292,1.17+.164*k))
            for x in (3.39,4.67):
                block("#503925",(.12,3.86,.18),(x,2.16,1.94),angle=.51)
                post((x,.55,2.07),(x,3.82,3.88),.031,"#294136")
                post((x,.58,1.62),(x,3.81,3.39),.014,"#425d4c")
                for y in (.6,2.1,3.74):
                    post((x,y,.94+.55*y),(x,y,1.77+.55*y),.029,"#345541")
                    block("#3b3628",(.14,.16,.043),(x,y,1.04+.55*y),"iron")
    # 路肩の陶器鉢。足元は階段と歩道の境に寄せる。
    for x,y,r,tone in [(4.98,.76,.217,"#6b3925"),(5.36,.64,.156,"#565b49"),
                       (4.89,.31,.121,"#905137"),(3.47,-2.12,.135,"#613225"),
                       (3.43,-2.46,.102,"#43534b")]:
        z=(1.12+.009*(y+5)) if x>4 else (1.32+.009*y)
        v,f=lathe([(.58,0),(.63,.14),(.91,1.05),(1.,1.07),(1.,1.26),(.85,1.26),(.84,1.05)],18)
        m.add(v*r+[x,y,z],f,"stone",tone,ink=0)
        v,f=lathe([(.83,1.06),(.82,1.1)],16)
        m.add(v*r+[x,y,z],f,"stone","#251d17",ink=0)
        stem=np.tile([x,y,z+r*1.07],(18,1))
        ends=stem+r*rng.uniform([-1.,-1.,.85],[1.,1.,3.6],stem.shape)
        _sticks(m,stem,ends,np.full(18,.007),np.full(18,.003),np.tile(color("#565024"),(18,1,1)),4)
        _leaflets(m,rng,ends,12,.061,[.08,.07,.073],"#627139")
    # 木枠の献立台と、小さな紙札。架空の文字は入れない。
    for x in (5.18,5.83):
        for slope in (-.25,.25):
            block("#563524",(.05,.048,1.24),(x,1.67+np.sign(slope)*.16,1.77),angle=slope)
    block("#472e1b",(.71,.061,.84),(5.505,1.54,1.945),angle=-.25)
    block("#dbbf8e",(.534,.013,.686),(5.505,1.495,1.955),"plaster",-.25)
    # 梅鉢の印と三本の川筋。紙と同じ傾きで張る。
    def on_paper(x,z):return [5.505+x,1.479+.255*z,1.955+z]
    for a in np.arange(5)*np.pi*.4:
        x,z=.072*np.sin(a),.127+.072*np.cos(a)
        v,f=lathe([(.045,0),(.045,.004)],14)
        v=np.c_[v[:,0],.255*v[:,1]-v[:,2],v[:,1]]
        m.add(v+on_paper(x,z),f,"cloth","#932f1e",ink=0)
    for i in range(3):
        path=[on_paper(x,-.112-.043*i+.019*np.sin(22*x-.4*i)) for x in np.linspace(-.19,.19,24)]
        m.add(*tube(path,.008,6),"cloth","#394d50",ink=0)
    # 斜面へ向かう細い引込線
    for sag in (.33,.42):
        cable=[(3.24-8.6*u,3.51+6*u,5.2+2.75*u-4*sag*u*(1-u)) for u in np.linspace(0,1,21)]
        m.add(*tube(cable,.007,5),"iron","#262521",orient=False,ink=0)
    # 河面へ張り出した灯具
    for y in (.2,9.,16.):
        x=.24+_edge(y,1)
        post((x,y,.21),(x,y,3.65),.056,"#3e2c20")
        theta=np.linspace(0,np.pi/2,10)
        arm=[(x-.68*(1-np.cos(u)),y,2.04+.68*np.sin(u)) for u in theta]
        m.add(*tube(arm+[(x-1.18,y,2.72)],.025,8),"iron","#302d25",orient=False,ink=0)
        post((x-1.18,y,2.72),(x-1.18,y,2.44),.02)
        block("#2b201a",(.43,.34,.076),(x-1.18,y,2.41),"roof")
        block("#ceb788",(.19,.18,.21),(x-1.18,y,2.276),"glass")
        block("#342619",(.24,.23,.026),(x-1.18,y,2.16),"roof")
        for dx in (-.092,.092):
            for dy in (-.09,.09):
                post((x-1.18+dx,y+dy,2.15),(x-1.18+dx,y+dy,2.39),.012)


def _weather(wall,inn):
    """雨染みと日焼け。周囲の材色と遮蔽は近傍の面積で重み付けする。"""
    for mesh in (wall,inn):
        x,y,z=mesh.V.T
        drip=noise(11*x+7*y,1.34*z,52)+.52*noise(29*x-17*y,3*z,33)
        if mesh is wall:
            line=z-.009*y
            wet=np.clip(.96-line*2.3+.23*drip,0,1)
            mesh.C[:]*=(1+.31*drip-.52*wet)[:,None]
        else:
            sun=np.clip(.42+.28*drip+.18*(z-3),0,1)
            mesh.C[:]*=(.58+.73*sun)[:,None]
            mesh.C[:]+=sun[:,None]**3*color("#473d30")

def _bounce(g,wall,inn,trees):
    """石と木の受光点から余弦重みで半球を探り、最初に当たる面の反射を二回伝える。"""
    from ..core.geom import Tree
    from scipy.sparse import csr_matrix
    # 近い大枝・幹と斜面も遮蔽物に含める。小枝と葉は動的な影に任せる。
    parts=[wall,inn]
    n=np.vstack([m.normals() for m in parts])
    p=np.vstack([m.V for m in parts])
    t=np.vstack([wall.T,inn.T+len(wall.V)])
    rgb=np.vstack([m.C for m in parts])
    v0=len(p)
    # _woodsの深い層に至る前の太い幹だけに制限する。
    v=trees.V
    wood=trees.T[trees.m==trees.names.index("bark")]
    edges=v[wood[:,1]]-v[wood[:,0]]
    wood=wood[(edges**2).sum(1)>.045**2]
    idx,ids=np.unique(wood,return_inverse=True)
    scene=Tree(np.vstack([p,g.tri.V,v[idx]]),np.vstack([t,g.tri.T+v0,ids.reshape(-1,3)+v0+len(g.tri.V)]))
    tangent=unit(np.cross(n,np.where(abs(n[:,2:])<.88,[0.,0,1],[1.,0,0])))
    bitangent=np.cross(n,tangent)
    # 移動しない建築物なので、場面を作る際に一度だけ求める。
    rays=32
    k=np.arange(rays)
    z=np.sqrt((k+.5)/rays)
    r=np.sqrt(1-z*z)
    phase=k*2.39996323
    sky=np.zeros_like(rgb)
    links=[]
    for start in range(0,len(p),4096):
        sl=slice(start,start+4096)
        a=phase[None]+(p[sl,1:2]*.83+p[sl,0:1]*1.07)
        direction=n[sl,None]*z[None,:,None]+(tangent[sl,None]*np.cos(a)[:,:,None]+
            bitangent[sl,None]*np.sin(a)[:,:,None])*r[None,:,None]
        dist,face=scene.ray((p[sl]+n[sl]*.004)[:,None],direction,22.)
        hit=face>=0
        # 仰角に応じて空と遠景の色を分ける。
        elev=np.clip(direction[:,:,2]*.86+.37,0,1)
        light=np.where(hit[:,:,None],0.,np.array([.86,.94,1.08])*elev[:,:,None])
        ground=(face>=len(t))&(face<len(t)+len(g.tri.T))
        light[ground]=[.147,.15,.092]
        light[face>=len(t)+len(g.tri.T)]=[.084,.065,.045]
        sky[sl]=light.mean(1)
        receiver,ray=np.where(hit&(face<len(t)))
        source=t[face[receiver,ray]]
        weight=1/(1+.07*dist[receiver,ray]**2)
        links.append((receiver+start,source,weight))
    i,j,w=[np.concatenate(x) for x in zip(*links)]
    transfer=csr_matrix((np.repeat(w/(3*rays),3),(np.repeat(i,3),j.ravel())),shape=(v0,v0))
    field=sky
    for _ in range(2):
        field=sky+transfer@(np.clip(rgb,0,.86)*field)
    # 動的な灯りの色は焼き込まず、周囲からの受光率で材色を補正。
    factor=np.clip(.57+field*.88,.54,1.3)
    wall.C[:]*=factor[:len(wall.V)]
    inn.C[:]*=factor[len(wall.V):]


def _sprays(m,rng,c,h,cedar,base):
    """樹冠の外周へ張り出す枝。先端を下げて折った面を異なる高さに重ねる。"""
    # 谷筋から読める中景に限り、幹の周りにらせん状に枝を広げる。
    keep=(np.hypot(c[:,0],c[:,1]*.68)<54)&(abs(c[:,0])<39)
    n=int(keep.sum())
    if not n:return
    count=4
    angle=rng.uniform(-np.pi,np.pi,(n,1))+np.arange(count)*2.4+rng.normal(0,.3,(n,count))
    a=angle.ravel()
    along=np.c_[np.cos(a),np.sin(a),a*0]
    side=np.c_[-np.sin(a),np.cos(a),a*0]
    conifer=np.repeat(cedar[keep],count)[:,None]
    t=(np.linspace(.39,.92,count)+rng.uniform(-.05,.05,(n,count))).reshape(-1,1)
    H=np.repeat(h[keep],count)[:,None]
    center=np.repeat(c[keep],count,axis=0)+t*H*[0,0,1]
    reach=H*np.where(conifer,.045+.28*(1-t),.21+.11*np.sin(t*np.pi))
    reach*=rng.uniform(.70,1.16,t.shape)
    tip=center+reach*along+reach*np.where(conifer,-.38,.18)*[0,0,1]
    mid=.4*center+.6*tip+reach*.34*[0,0,1]
    span=side*reach*rng.uniform(.47,.82,t.shape)
    # 主枝に沿って3列をゆるく曲げる。輪郭はUV島の外周に置き、面の角を出さない。
    up=reach*[0,0,1]
    twist=rng.uniform(-.32,.32,t.shape)*up
    root=center-.28*up
    mid=mid-.18*up
    tip+=up*rng.uniform(.28,.88,t.shape)
    v=np.stack((root-span,root+span,mid-span+twist,mid+span-twist,
                tip-span*.93+twist,tip+span*.93-twist),1)
    idx=6*np.arange(len(v))[:,None]+[0,1,2,2,1,3,2,3,4,4,3,5]
    hue=np.repeat(base[keep],count,axis=0)*(.35+.84*t)*rng.uniform(.74,1.34,t.shape)
    tone=hue[:,None]*np.array([.38,.39,.85,.76,1.04,.95])[None,:,None]
    tile=rng.integers(0,4,(len(v),1,2))
    tile[:,0,1]%=2
    tile[:,0,1]+=2*conifer[:,0]
    uv=(tile+np.array([[.005,.995],[.995,.995],[.005,.51],[.995,.51],
                        [.005,.005],[.995,.005]]))*.25
    m.raw(v,idx,"hillside",tone.reshape(-1,3)*.73,ink=0,uv=uv.reshape(-1,2))


def _hills(g,m,rng):
    """谷の遠景。樹冠を房ごとに重ね、空との境を低い枝と高い梢に分ける。"""
    x=rng.uniform(-82,82,14900)
    y=rng.uniform(-58,142,len(x))
    # 川の上流・下流を囲む斜面に、疎林と密な林が交互に現れる。
    x=np.r_[x,rng.normal(0.,13.,4400)]
    y=np.r_[y,rng.choice([-1,1],4400)*rng.uniform(22.,104.,4400)]
    ok=(abs(x)>np.where(x<0,8.7,10.8))&(noise(x/9,y/10,93)>-.48)
    ok|=(abs(y)>24)&(abs(x)<14)&(abs(x-valley_axis(y))>4.1)
    ok|=(abs(y)>83)
    x,y=x[ok],y[ok]
    cedar=noise((x+.33*y)/8,y/13,712)+rng.normal(0,.17,len(x))>.16
    h=rng.uniform(2.4,5.9,len(x))*(1+.34*noise(x/6,y/5,87))*(1+.42*cedar)
    c=np.c_[x,y,g.surface(x,y)-1.05]
    # 交差する3面に異なる樹形を選ぶ。地面に沿った色と樹種のまとまりを保つ。
    a=rng.uniform(0,np.pi,(len(x),1))+np.arange(3)[None]*np.pi/3
    w=np.stack((np.cos(a),np.sin(a),np.zeros_like(a)),2)*((.34-.15*cedar)*h)[:,None,None]
    crown=np.c_[rng.normal(0,.24,(len(x),2)),h][:,None]
    origin=c[:,None]
    v=np.stack([origin-w,origin+w,origin+w+crown,origin-w+crown],2)
    idx=np.arange(len(x)*3)[:,None]*4+[0,1,2,2,3,0]
    blend=np.clip(.41+noise(x/12,y/14,g.seed),0,1)[:,None]
    low,high=seasons.HILL.get(getattr(g,"season",None),("#515433","#ad905f"))
    base=color(low)*(1-blend)+color(high)*blend
    base[cedar]=color("#384738")*(.77+.5*blend[cedar])
    base*=np.clip(1.+.37*noise(x/5,y/8,718),.59,1.4)[:,None]
    shade=rng.uniform(.79,1.17,(len(x),3,1,1))*np.array([.29,.29,1.12,1.12])[None,None,:,None]
    tile=rng.integers(0,4,(len(x)*3,1,2))
    tile[:,0,1]=tile[:,0,1]%2+2*np.repeat(cedar,3)
    uv=(tile+np.array([[.005,.995],[.995,.995],[.995,.005],[.005,.005]]))*.25
    m.raw(v,idx,"hillside",(base[:,None,None]*shade).reshape(-1,3),ink=0,uv=uv.reshape(-1,2))
    _sprays(m,rng,c,h,cedar,base)
    _scree(g,m)
    # 上流の礫床と両岸の林縁。水に沈む位置は避け、若木と低木を群落で置く。
    fine=np.random.default_rng([g.seed,819])
    y=fine.uniform(43.,103.,2800)
    dx=fine.uniform(-6.8,6.8,len(y))
    x=valley_axis(y)+dx
    z=g.surface(x,y)
    patch=noise(x*.51,y*.32,701)
    keep=(z>np.minimum(y,80)*.009+.21)&((abs(dx)>2.87)|(y>69))&(patch>-.62)
    x,y,z,patch=x[keep],y[keep],z[keep],patch[keep]
    n=len(x)
    tall=fine.random(n)<(.18+.14*patch+.26*(y>74))
    h=(.82+.46*patch)*fine.uniform(.67,1.93,n)+tall*fine.uniform(1.5,4.6,n)
    a=fine.uniform(0,np.pi,(n,1))+[0,1.57]
    w=np.stack((np.cos(a),np.sin(a),a*0),2)*((.55-.28*tall)*h)[:,None,None]
    root=np.c_[x,y,z-.15*h][:,None]
    top=root+np.c_[fine.normal(0,.12,(n,2)),h][:,None]
    v=np.stack([root-w,root+w,top+w,top-w],2)
    tile=fine.integers(0,4,(n*2,1,2))
    tile[:,0,1]=tile[:,0,1]%2+2*np.repeat(tall,2)
    uv=(tile+np.array([[.005,.995],[.995,.995],[.995,.005],[.005,.005]]))*.25
    young,old=[seasons.valley(c,getattr(g,"season",None),"herb") for c in ("#555530","#997844")]
    tint=young+(old-young)*(.45+.5*patch[:,None])
    tint[tall]*=[.45,.69,.78]
    tone=tint[:,None,None]*fine.uniform(.76,1.25,(n,2,1,1))*np.array([.22,.24,1.16,1.06])[None,None,:,None]
    m.raw(v,np.arange(n*2)[:,None]*4+[0,1,2,2,3,0],"hillside",tone.reshape(-1,3),ink=0,uv=uv.reshape(-1,2))


def _scree(g,m):
    """上流で水面からのぞく礫、崩れた斜面の転石。基部を地形に埋める。"""
    rng=np.random.default_rng([g.seed,320])
    n=1090
    y=rng.uniform(63.,89.,n)
    x=valley_axis(y)+rng.uniform(-3.8,3.8,n)
    z=g.surface(x,y)
    r=np.clip(rng.lognormal(-1.35,.71,n),.09,.94)
    r*=.94+.45*noise(x*.44,y*.46,72)
    size=r[:,None]*rng.uniform([.85,.56,.38],[1.36,1.17,.91],(n,3))
    a=rng.uniform(0,6.28,(n,1))
    angles=a+np.arange(6)*np.pi/3+rng.normal(0,.12,(n,6))
    ring=np.stack((np.cos(angles),np.sin(angles),np.zeros_like(angles)),2)
    offset=ring*rng.uniform(.77,1.16,(n,6,1))
    lower=offset-[0,0,.66]
    upper=offset*rng.uniform(.54,.94,(n,1,1))+rng.uniform([-.2,-.2,.38],[.2,.2,.84],(n,6,3))
    cap=rng.uniform([-.29,-.29,.83],[.29,.29,1.17],(n,1,3))
    v=np.concatenate([lower,upper,cap],1)*size[:,None]+np.c_[x,y,z-.12*r][:,None]
    f=[]
    for i in range(6):
        j=(i+1)%6
        f.extend([i,j,i+6,i+6,j,j+6,i+6,j+6,12])
    moss=np.clip(.32+noise(x,y,783),0,1)[:,None]
    hue=color("#5c564a")*(1-moss)+color("#454a28")*moss
    hue*=rng.uniform(.54,1.21,(n,1))
    tone=hue[:,None]*np.array([.24]*6+[.79]*6+[1.33])[None,:,None]
    m.raw(v,13*np.arange(n)[:,None]+f,"stone",tone.reshape(-1,3),ink=0)


def paving(seed):
    """細道の砕石と摩耗。細粒と粗粒、濡れて暗くなった箇所を別の大きさで合成する。"""
    from scipy.ndimage import gaussian_filter
    rng=np.random.default_rng([seed,705])
    grain=rng.standard_normal((2048,320),dtype=np.float32)
    gravel=gaussian_filter(grain,.93)
    tone=199+grain*24+gravel*62+gaussian_filter(grain,6)*172
    tile=np.full((*tone.shape,4),255,np.uint8)
    tile[:,:,:3]=np.clip(tone,65,255).astype(np.uint8)[:,:,None]
    return tile


def foliage_textures():
    """点群の密度から16種類の梢を作る。葉は葉脈を境に左右の反射率を分ける。"""
    from scipy.ndimage import gaussian_filter
    rng=np.random.default_rng(51)
    atlas=np.zeros((768,768,4),np.uint8)
    y,x=np.mgrid[-1:1:192j,-1:1:192j]
    for i in range(16):
        t=(1+y)/2
        width=(.27+.53*t)*np.maximum(0,1-y*y)**.58
        width*=rng.uniform(.9,1.37)
        if i>=8:
            # 杉の枝は樹頂に近づくにつれて短くなる。
            width=(.014+.94*t**.79)*(.85+.14*np.sin(56*t+3*x+i))
            width*=np.clip((1-t)*5,0,1)
        jitter=.19*noise(x*3,y*4,i+37)+.10*noise(x*8,y*14,i)
        vein=x+.049*np.sin(y*5+i)
        density=width-abs(vein)+jitter*(.28+.72*t if i>=8 else 1)
        grain=gaussian_filter(rng.normal(size=x.shape),.82)
        alpha=(density+grain*.39>.056)|(abs(vein)<t*.024)
        alpha&=(abs(x)<.986)&(abs(y)<.986)
        # 樹冠の塊ごとに輪郭を欠き、梢の明部と下枝の陰を連続させる。
        lobes=noise(x*5.7,y*7.4,i+671)+.53*noise(x*12,y*19,i+417)
        alpha&=(lobes>-.63-.61*np.maximum(density,0))|(abs(vein)<.03)
        tone=np.clip(174+40*grain+66*lobes-43*y-31*abs(x),52,255)
        tile=atlas[i//4*192:(i//4+1)*192,i%4*192:(i%4+1)*192]
        tile[:,:,:3]=tone[:,:,None]
        tile[:,:,3]=alpha*255
    leaf=np.empty((192,192,4),np.uint8)
    vein=x+.065*np.sin(3*y)
    width=.89*np.maximum(0,1-y*y)**.7*(1+.18*y)
    leaf[:,:,3]=(abs(vein)<width*(.985+.015*np.sin(56*y)))*255
    leaf[:,:,:3]=np.clip(217-22*y+14*np.sign(vein)+24*np.exp(-abs(vein)*45)
                          +7*np.cos(y*43+abs(vein)*21),100,255)[:,:,None]
    return leaf,atlas


def build(g,M,world):
    rng=np.random.default_rng([g.seed,613])
    trees=M("riverside.trees")
    tips=_woods(g,trees,rng)
    _crown(g,trees,rng,tips)
    _cover(g,M("riverside.cover"),rng)
    walls=M("riverside.wall")
    for side in (-1,1): _wall(walls,side,np.random.default_rng([g.seed,163+side]))
    inn=M("riverside.inn")
    lantern=M("riverside.lantern")
    _inn(inn,np.random.default_rng([g.seed,930]),lantern)
    # 目地をまたいでも同じ場所が同じ舗装を参照する。
    lane=np.unique(inn.T[inn.m==inn.names.index("lane")])
    inn.U[lane]=(inn.V[lane,:2]-[3.5,-15.])/np.array([2.7,20.])
    # 木取り。柱・梁・階段それぞれの長手に木目を通し、木口を同じ年輪で切る。
    inn.grain_coords=inn.V.astype(np.float32)
    mill=np.random.default_rng([g.seed,416])
    for a,b,center,rot,axis in inn.timber:
        q=np.roll((inn.V[a:b]-center)@rot,-axis,axis=1)
        # 風雨で浮いた繊維。木口の輪を残しつつ柾目の筋を長手へ伸ばす。
        q[:,0]*=.31
        q[:,1:]*=.74
        q+=mill.uniform([-5.,-.21,-.24],[5.,.21,.24])
        inn.grain_coords[a:b]=q
        inn.C[a:b]*=mill.uniform(.78,1.34)*mill.uniform([.95,.94,.85],[1.07,1.03,1.13])
    world._move.append(("world.riverside.lantern",Lantern(lantern,world.wind)))
    _weather(walls,inn)
    _bounce(g,walls,inn,trees)
    _hills(g,M("riverside.hills"),rng)
    def walkway(x,y):
        step=np.clip(np.floor((y-.54)/.292),0,10)
        road=np.where((x>=3.43)&(x<6.12)&(y>=-15)&(y<5),
                      road_z(y)+np.where(abs(x-roadside(y))<=.06,.0335,np.where(x<roadside(y),-.03,0)),-1e9)
        top=np.where((x>=3.385)&(x<=4.655)&(y>=.54)&(y<=3.76),1.3035+step*.164,road)
        return np.where((x>=3.35)&(x<4.71)&(y>=3.595)&(y<4.35),np.maximum(2.9365,top),top)
    g.walk.append(walkway)
