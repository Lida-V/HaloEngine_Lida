"""作品の時刻から風、浅水の流量、接地を取り出す。"""
import numpy as np
from ..sound import SR, ring
from ..move.sway import wind_at
from . import GAME


def textures(seed):
    return {"rain":ring(1200,8800,4,seed,(5,13,31),.27),
            "water":ring(95,2400,5,seed+1,(2,9,21),.49)}


def flow_level(flow):
    energy=np.mean(flow.qx**2)+np.mean(flow.qy**2)
    return min(1.,float(7*energy**.25))


def accent(level,previous,amount):
    # 流量の絶対量に、増水した瞬間の強さを加える。
    return min(1.,level+amount*max(0.,level-previous))


def atmosphere(st,P,bank,n,detail=0,events=None,stats=None,air=False):
    """air: 風と葉は halo/sfx/ambience.py が計算するので、ここでは作らない"""
    from ..world.fluid import Simulation
    world=st.spec["world"]
    cfg=world.get("surfaces",{})
    t=np.arange(P.F)/P.fps
    wind=np.minimum(1,np.linalg.norm(wind_at(world.get("wind"),t),axis=1)/12)
    levels={} if air else {"wind":.9*wind**.8}
    if not air and st.world.ground.type=="grass": levels["leaves"]=.55*wind
    if cfg.get("rain") or cfg.get("fluid"):
        levels["rain"]=np.full(P.F,cfg["rain"]**.6)
        levels["water"]=np.zeros(P.F)
        if getattr(st.world,"fluid",None) is not None or detail:
            # 独立したCPU状態で測る。描画用の常駐バッファを巻き戻さない。
            from . import water
            sim=water.simulation(st,detail,bank.design["bubble_energy"]) if detail else Simulation(st.world,dict(cfg,fluid_gpu=False,fluid_resident=False))
            if P.rain_actor is not None: sim.set_actor(P.rain_actor)
            if P.footsteps is not None and P.footsteps.deformation is not None: sim.set_footprints(P.footsteps)
            counts=0
            previous=0.
            for i,a in enumerate(t):
                if detail: events.extend(water.advance(sim,a))
                else: sim.advance(a)
                s=sim.flow
                hits=sum(s.counts.get(k,0) for k in ("ground","water","obstacle"))
                levels["rain"][i]*=.5+.5*min(1.,(hits-counts)*P.fps/max(1,len(s.rain)))
                counts=hits
                level=flow_level(s)
                levels["water"][i]=accent(level,previous,(bank.design or {}).get("flow_accent",0))
                previous=level
            if detail:
                events.extend(water.advance(sim,np.ceil(n/SR*60)/60))
                stats.update(candidates=sim.audio.total,selected=sim.audio.used,bubbles=sim.audio.formed)
                levels["rain"]*=.35
    climate=getattr(st,"climate",None)
    if climate:                                 # R25 時刻と天候で変わる環境音
        rows=[climate.levels(x) for x in t]
        for name in rows[0]:
            now=np.array([r[name] for r in rows])
            levels[name]=levels[name]*now if name=="rain" and "rain" in levels else now
    out=np.zeros(n,np.float32)
    for name,level in levels.items():
        if np.any(level):
            x=bank.set[name][0]
            out+=np.resize(x,n)*np.interp(np.arange(n),t*SR,level)
    return out


def footsteps(st,P,cfg):
    from ..film import clock
    at=np.clip(np.rint(clock(P.shots,P.fps)).astype(int),0,P.F-1)
    contacts=np.stack([np.asarray(P.touch[k],bool)[at] for k in "LR"],axis=1)
    cuts={c.start for c in P.cams}
    for side,key in enumerate("LR"):
        points=P.P[st.rig.i["Foot."+key]]
        pos=np.einsum("fij,fj->fi",P.root[:,:3,:3],points)+P.root[:,:3,3]
        for f in np.flatnonzero(contacts[:,side] & ~np.roll(contacts[:,side],1)):
            if f in cuts: continue
            v=(pos[f]-pos[f-1])*P.fps
            speed=float(np.linalg.norm(v))
            xy=pos[f,:2]
            ground=st.world.underfoot(*xy)
            landing=not contacts[max(0,f-2):f].any() and -v[2]>1
            kind="land" if landing else "step"
            if any(l.q(*xy)<1 and l.level>pos[f,2]-.09 for l in st.world.lakes): kind="splash"
            e=dict(t=f/P.fps,kind=kind,pos=pos[f].tolist(),ground=ground,gain=min(1.,.44+speed*.18))
            if kind!="splash" and not any(k in cfg for k in ("footwear","gait")):
                from ..sfx.feet import measured
                yield dict(e,gain=1.,foot=measured(st,pos,contacts[:,side],f,P.fps,ground,landing,seed=2*f+side))
            else: yield e
            if cfg["cloth_motion"] or cfg["contacts"]: continue
            yield dict(e,t=e["t"]+.012,kind="cloth",gain=min(.55,.12*speed))
            if cfg["gear"]: yield dict(e,t=e["t"]+.026,kind="gear",gain=cfg["gear"]*e["gain"])


def group(e):
    if e["kind"] in ("blast","debris"): return "effects"
    if e["kind"] in GAME: return "game"
    if e["kind"] in ("step","land","cloth","gear"): return "actor"
    if e["kind"] in ("splash","drop","bubble"): return "environment"
    return "effects" if e["kind"]=="clip" else "physics"


def listener(cams,t,oriented=False):
    c=next((c for c in cams if t<(c.start+c.n)/c.fps),cams[-1])
    i=int(np.clip(int(t*c.fps+1.e-7)-c.start,0,c.n-1))
    values=c.eye[i],c.view[i,0,:3],(c.eye[i]-c.eye[max(0,i-1)])*c.fps
    return (*values,-c.view[i,2,:3]) if oriented else values
