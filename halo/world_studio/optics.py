"""閉じた誘電体用のライブPT。DXRと同じ面色・反射確率・境界数で追跡する。"""
import numpy as np
from ..lighting.tracer import Scene,norm,dot


def scene(data):
    d=dict(data)
    ior=d.pop("ior",None)
    grids=d.pop("caustics",())
    focus=d.pop("focus",None)
    if ior is None or not np.any(ior):
        return Scene(**d,backend="cpu")
    s=Dielectric(**d,backend="cpu")
    s.ior=ior
    s.grids=grids
    s.focus=np.zeros(len(ior),bool)
    if focus is not None:s.focus[:len(focus)]=focus
    return s


class Dielectric(Scene):
    def sun_visibility(self,origin):
        result=np.zeros_like(origin)
        ids=np.arange(len(origin))
        light=np.ones_like(origin)
        for _ in range(17):
            t,tri=self.rays.ray(origin,self.sun,1.e6)
            miss=tri<0
            result[ids[miss]]=light[miss]
            take=(~miss)&(self.ior[tri]>0)&~self.focus[tri]
            if not take.any():break
            ids=ids[take]
            idx=tri[take]
            ior=self.ior[idx,None]
            light=light[take]*np.sqrt(self.base[idx])*(1-((ior-1)/(ior+1))**2)
            origin=origin[take]+self.sun*(t[take,None]+.0003)
        return result

    def paths(self,origin,direction,rng,bounces):
        # 各行に空気と4層分の屈折率を持つ。反射した時は層を変えない。
        n=len(direction)
        out=np.zeros((n,3,3))
        media=np.ones((n,5))
        level=np.zeros(n,int)
        bounce=np.zeros(n,int)
        ids=np.arange(n)
        weight=np.ones_like(direction)
        o,d=np.broadcast_to(origin,direction.shape),direction
        for step in range(bounces+17):
            t,tri=self.rays.ray(o,d)
            hit=tri>=0
            out[ids[~hit],0]+=weight[~hit]*self.sky
            if not hit.any():break
            ids,d,weight,tri=ids[hit],d[hit],weight[hit],tri[hit]
            o=o[hit]+d*t[hit,None]
            normal=self.N[tri].astype(float)
            enter=dot(normal,d)<0
            normal[~enter]*=-1
            glass=self.ior[tri]>0
            survive=np.zeros(len(tri),bool)
            q=np.flatnonzero(glass & (step-bounce[ids]<16))
            if len(q):
                ii=ids[q]
                lev=level[ii]
                inward=enter[q]
                a=self.ior[tri[q]]
                u=np.where((lev==0)&~inward,a,media[ii,lev])
                v=np.where(inward,a,media[ii,np.maximum(0,lev-1)])
                eta=u/v
                c=(-dot(d[q],normal[q])).clip(0,1)
                disc=1-eta**2*(1-c*c)
                r=((u-v)/(u+v))**2
                reflected=(disc<=0)|(rng.random(len(q))<r+(1-r)*(1-c)**5)
                m=q[reflected]
                d[m]+=2*c[reflected,None]*normal[m]
                o[m]+=.0003*normal[m]
                survive[m]=True
                trans=~reflected&(~inward|(lev<4))
                m=q[trans]
                idx=ids[m]
                level[idx]=np.maximum(0,lev[trans]+np.where(enter[m],1,-1))
                add=idx[enter[m]]
                media[add,level[add]]=self.ior[tri[m[enter[m]]]]
                d[m]=norm(eta[trans,None]*d[m]+(eta[trans]*c[trans]-np.sqrt(disc[trans]))[:,None]*normal[m])
                o[m]-=.0003*normal[m]
                weight[m]*=np.sqrt(self.base[tri[m]])
                survive[m]=True
            q=np.flatnonzero(~glass)
            if len(q):
                o[q]+=.001*normal[q]
                col=self.base[tri[q]]
                power=np.maximum(0,normal[q]@self.sun)*(1-self.metal[tri[q]])/np.pi
                direct=power[:,None]*self.solar*self.sun_visibility(o[q])
                if self.grids:
                    from .caustic import sample
                    flux=sample(self.grids,o[q],normal[q],self.sun,self.rays)
                    direct+=flux*self.solar*(1-self.metal[tri[q],None])/np.pi
                out[ids[q],0]+=weight[q]*(self.emission[tri[q]]+direct*col)
                if bounces:
                    rand=norm(rng.normal(size=(len(q),3)))
                    metal=rng.random(len(q))<self.metal[tri[q]]
                    spec=d[q]-2*dot(normal[q],d[q])[:,None]*normal[q]
                    d[q]=norm(np.where(metal[:,None],spec+rand*self.rough[tri[q],None]**2,normal[q]+rand))
                    weight[q]*=col
                    survive[q]=(bounce[ids[q]]<bounces)&(dot(normal[q],d[q])>0)
                    bounce[ids[q]]+=1
            if not survive.any():break
            ids,d,weight,o=ids[survive],d[survive],weight[survive],o[survive]
        return out
