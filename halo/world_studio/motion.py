"""歩行画面の骨行列をライブPTへ渡す。部品と面の順は初期化時に確定する。"""
import ctypes as ct
import numpy as np
from ..core.geom import ptr


def commands(keys,count):
    from .party import FACES
    if not isinstance(keys,dict):
        if not isinstance(keys,(str,set,frozenset)) or set(keys)-set("WASD"):
            raise ValueError("移動キーはWASDです")
        return [dict(keys=keys)]+[{} for _ in range(count-1)]
    out=[{} for _ in range(count)]
    for name,row in keys.items():
        if str(name) not in [str(i) for i in range(count)] or not isinstance(row,dict):
            raise ValueError("操作する人物の番号が不正です")
        k=row.get("keys","")
        if (set(row)-{"keys","face"} or not isinstance(k,str) or set(k)-set("WASD")
                or row.get("face","neutral") not in FACES):
            raise ValueError("keys はWASD、face は "+", ".join(FACES))
        out[int(name)]=row
    return out


class Motion:
    def __init__(self,ed):
        from .. import play
        from ..pick import PickFrame
        from ..lighting.path_output import surfaces
        from .walk import settings
        if ed.dirty or not ed.raw.get("character") or not ed.raw.get("game"):
            raise ValueError("人物PTには保存済みの人物操作付き作品が必要です")
        self.game=g=play.Game(ed.folder,(640,360),display=settings((640,360)))
        self.input=play.Input()
        try:
            g.cam.update(yaw=0.)
            g.yaw=180.
            g.step(self.input,1/60)
            from .party import Companion,bind
            self.guests=[Companion(g,row) for row in getattr(g.st.world,"party",())]
            bind(g,self.guests)
            self.face="neutral"
            self.expressions={"neutral":{}}
            self.previous=[None]*(1+len(self.guests))
            self.sparse={}
            self.keys=[]
            self.spans=[]
            bones=cursor=0
            positions,ids,weights,triangles=[],[],[],[]
            props={k:[] for k in ("actor","metal","rough","albedo","emission","ior")}
            cache={}
            for person in [g,*self.guests]:
                st=person.st
                if id(st) not in cache:
                    pose=self.pose() if person is g else person.pose(g)
                    pf=PickFrame(base=st.base,bone_M=pose,look=ed.look)
                    data=surfaces(pf,{},dielectrics=True)
                    rest=np.asarray(pf.rest_V,np.float32)
                    wts=np.zeros((len(rest),4),np.float32)
                    js=np.zeros((len(rest),4),np.uint32)
                    keys={}
                    for start,part,skin in zip(pf.part_voffset,pf.parts,pf.part_weights):
                        _,w,j=skin
                        if w is not None:
                            wts[start:start+len(w)]=w
                            js[start:start+len(w)]=j
                        for name,delta in (part.keys or {}).items():
                            keys.setdefault(name,[]).append((start,delta))
                    cache[id(st)]=(data,rest,wts,js,keys)
                data,rest,wts,js,keys=cache[id(st)]
                self.keys.append(keys)
                self.spans.append(slice(cursor,cursor+len(rest)))
                positions.append(rest)
                ids.append(js+bones)
                weights.append(wts)
                triangles.append(np.asarray(data["T"],np.uint32)+cursor)
                for k in props:props[k].append(data[k])
                cursor+=len(rest)
                bones+=len(st.rig.names)
            self.unit=self.spans[0].stop
            self.rest=np.concatenate(positions)
            self.bind=self.rest.copy()
            self.vertices=np.empty_like(self.rest)
            self.indices=np.concatenate(triangles)
            self.ids=np.concatenate(ids)
            self.weights=np.concatenate(weights)
            self.data=dict(V=self.vertices,T=self.indices,**{k:np.concatenate(v) for k,v in props.items()})
        except Exception:
            self.close()
            raise

    def pose(self):
        g=self.game
        from .native import pose
        return pose(g.st.rig,g.D[:,0],g.P[:,0],g.actor_transform()@g.st.root)

    def attach(self,device,offset):
        p,n=ct.c_void_p,ct.c_uint
        device.lib.dx_actor.argtypes=[p,n,n,p,n]
        device.lib.dx_skin.argtypes=[p,n,p,p,p,n,p,p]
        device.check(device.lib.dx_actor(device.handle,len(self.rest),len(self.indices),ptr(self.indices),offset))
        self.skin(device)

    def morph(self,index,values):
        # 表情の差分だけを変形前の座標に再適用する。無表情へ戻るコマも元に戻す。
        values={k:float(v) for k,v in values.items() if k in self.keys[index] and abs(v)>.0001}
        old=self.previous[index]
        if old==values:return
        span=self.spans[index]
        block=self.rest[span]
        sparse=self.sparse.setdefault(id(self.keys[index]),{})
        for k in values.keys() | (old or {}).keys():
            if k not in sparse:
                pieces=[]
                for start,delta in self.keys[index][k]:
                    rows=np.flatnonzero(np.any(delta,axis=1))
                    if len(rows):
                        pieces.append((start+rows,np.asarray(delta[rows],np.float32)))
                sparse[k]=pieces
            for rows,_ in sparse[k]:block[rows]=self.bind[span][rows]
        for k,v in values.items():
            for rows,delta in sparse[k]:block[rows]+=v*delta
        self.previous[index]=values

    def skin(self,device):
        from .party import expression
        g=self.game
        weights=g.actor_weights()
        if self.face not in self.expressions:
            self.expressions[self.face]=expression(g,self.face)
        weights.update(self.expressions[self.face])
        self.morph(0,weights)
        for i,p in enumerate(self.guests,1):self.morph(i,p.weights)
        pose=self.pose()
        if self.guests:
            poses=[pose]+[p.pose(g) for p in self.guests]
            pose=np.concatenate(g.body_contacts.solve([g,*self.guests],poses))
        if device:
            device.check(device.lib.dx_skin(device.handle,len(self.rest),ptr(self.rest),ptr(self.ids),
                         ptr(self.weights),len(pose),ptr(pose),ptr(self.vertices)))
        else:
            sums=self.weights.sum(1)
            active=sums>.001
            out=self.vertices
            out[:]=0
            for i in range(4):
                m=pose[self.ids[:,i]]
                out+=(np.einsum("nij,nj->ni",m[:,:,:3],self.rest)+m[:,:,3])*self.weights[:,i,None]
            out[active]/=sums[active,None]
            out[~active]=self.rest[~active]

    def step(self,keys,dt,device):
        actions=commands(keys,1+len(self.guests))
        main=actions[0]
        self.face=main.get("face",self.face)
        for c in "WASD":
            self.input.down[ord(c)]=int(c in main.get("keys",""))
        self.game.step(self.input,dt)
        for p,row in zip(self.guests,actions[1:]):
            p.face=row.get("face",p.face)
            p.step(self.game,row.get("keys",""),dt)
        self.skin(device)

    def combined(self,world):
        d=self.data
        return dict(world,V=np.vstack((world["V"],self.vertices)),
                    T=np.vstack((world["T"],self.indices+len(world["V"]))),
                    **{k:np.concatenate((world[k],d[k])) for k in ("actor","metal","rough","albedo","emission","ior")})

    def close(self):
        self.game.bank.close()
