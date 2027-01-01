"""LT25〜27 不透明三角形の反射・有限距離の影・経路積分。座標はm、色は線形RGB。"""
import hashlib
import json
import numpy as np
from .rays import Rays

EPS=.0001

def norm(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-20)

def dot(a,b):
    return np.sum(a*b,axis=-1)

def sample_light(lamp,p,rng):
    """面積一様標本。面積と余弦、逆二乗則を含めた照度係数を返す。"""
    q=np.array(lamp[:3],float)
    opts=lamp[6] if len(lamp)>6 else {}
    kind=opts.get('type','point')
    if kind!='point':
        d=norm(np.subtract(opts['aim'],q))
        if kind=='area':
            u=norm(np.cross(d,[0,0,1] if abs(d[2])<.999 else [0,1,0]))
            v=np.cross(d,u)
            r=np.radians(opts.get('roll',0))
            a,b=np.cos(r),np.sin(r)
            q=q+((rng.random((len(p),2))-.5)*opts['size'])@np.stack((a*u+b*v,a*v-b*u))
    delta=q-p
    dist=np.maximum(np.linalg.norm(delta,axis=1),EPS)
    L=delta/dist[:,None]
    power=lamp[4]*np.maximum(0,1-(dist/lamp[5])**2)**2/np.maximum(.0001,dist**2)
    if kind=='area':
        power*=np.maximum(0,-L@d)*np.prod(opts['size'])
    if kind=='spot':
        a,b=np.cos(np.radians([opts['inner'],opts['outer']]))
        power*=np.clip((-L@d-b)/(a-b),0,1)
    return L,dist,power[:,None]*lamp[3]

class Scene:
    def __init__(self,V,T,albedo,emission=0,metal=0,rough=.5,*,sun=(0,0,1),solar=(0,0,0),
                 sky=(.1,.12,.16),lamps=(),actor=False,backend='auto',profiles=()):
        self.rays=Rays(V,T,backend)
        a,b,c=self.rays.V[self.rays.T].transpose(1,0,2)
        self.N=norm(np.cross(b-a,c-a))
        def prop(value,channels=1):
            shape=(len(T),channels) if channels>1 else (len(T),)
            return np.broadcast_to(np.asarray(value,float),shape).copy()
        self.base=prop(albedo,3).clip(0,1)
        self.emission=prop(emission,3)
        self.metal=prop(metal).clip(0,1)
        self.rough=prop(rough).clip(0,1)
        self.actor=prop(actor).astype(bool)
        self.sun,self.solar,self.sky=norm(np.asarray(sun,float)),np.asarray(solar),np.asarray(sky)
        self.lamps=lamps
        self.diffuse=None
        if profiles and self.solar.any():
            from .diffusion import solve
            self.diffuse=np.zeros((len(T),4))
            for idx,profile in profiles:
                ids,local=np.unique(self.rays.T[idx].ravel(),return_inverse=True)
                flux,_,_=solve(self.rays.V[ids].astype(float),local.reshape(-1,3),self.sun,profile,self.rays)
                self.diffuse[idx,:3]=flux
                self.diffuse[idx,3]=profile["scatter"]

    def visible(self,p,L,dist):
        return self.rays.ray(p,L,np.maximum(0,dist-EPS))[1]<0

    def direct(self,p,n,tri,rng):
        light=np.zeros_like(p)
        if self.solar.any():
            light+=self.solar*(np.maximum(0,n@self.sun)*self.visible(p,self.sun,1.e6))[:,None]
            if self.diffuse is not None:
                response=self.diffuse[tri]
                light+=response[:,3:]*(self.solar*response[:,:3]-light)
        for lamp in self.lamps:
            opts=lamp[6] if len(lamp)>6 else {}
            L,dist,power=sample_light(lamp,p,rng)
            cosine=dot(L,n).clip(min=0)
            target=opts.get('target','all')
            if target!='all':cosine*=self.actor[tri]==(target=='actor')
            use=(cosine>0)&power.any(axis=1)
            if opts.get('shadow',True) and use.any():
                cosine[use]*=self.visible(p[use],L[use],dist[use])
            light+=cosine[:,None]*power
        return light/np.pi

    def paths(self,origin,direction,rng,bounces):
        o=np.broadcast_to(origin,direction.shape)
        d=direction
        rows=np.arange(len(d))
        weight=np.ones_like(d)
        result=np.zeros((len(rows),3,3))
        for bounce in range(bounces+1):
            t,tri=self.rays.ray(o,d)
            hit=tri>=0
            result[rows[~hit],0]+=weight[~hit]*self.sky
            if not hit.any():break
            rows,weight,tri=rows[hit],weight[hit],tri[hit]
            d=d[hit]
            n=self.N[tri].astype(float)
            n[dot(d,n)>0]*=-1
            p=o[hit]+d*t[hit,None]+EPS*n
            base=self.base[tri]
            if not bounce:
                result[rows,1]=base
                result[rows,2]=n
            metal=self.metal[tri]
            direct=self.direct(p,n,tri,rng)
            result[rows,0]+=weight*(self.emission[tri]+base*(1-metal[:,None])*direct)
            if bounce==bounces:break
            # 単位球上の一様な方向に法線を足して余弦分布を得る。金属は鏡面方向の周りに粗さで拡散。
            jitter=norm(rng.normal(size=d.shape))
            reflected=d-2*n*dot(n,d)[:,None]
            spec=rng.random(len(rows))<metal
            d=norm(np.where(spec[:,None],reflected+jitter*self.rough[tri,None]**2,n+jitter))
            weight*=base
            keep=(dot(n,d)>0)&weight.any(axis=1)
            if not keep.any():break
            rows,weight,o,d=rows[keep],weight[keep],p[keep],d[keep]
        return result

    def sample(self,size,eye,view,fov,seed,index,bounces):
        w,h=size
        rng=np.random.default_rng([seed,index])
        scale=np.tan(np.radians(fov)*.5)
        image=np.empty((w*h,3,3),np.float32)
        for start in range(0,w*h,65536):
            block=image[start:start+65536]
            i=np.arange(start,start+len(block))
            x,y=rng.random((2,len(i)))
            directions=np.stack(((2*(i%w+x)-w)*scale/h,(h-2*(i//w+y))*scale/h,-np.ones(len(i))),axis=1)
            block[:]=self.paths(eye,norm(directions@np.asarray(view)[:3,:3]),rng,bounces)
        return image.reshape(h,w,3,3)

    def signature(self,camera,seed,bounces):
        key=hashlib.sha256(b'halo-path-v1')
        if self.diffuse is not None:
            key.update(self.diffuse)
        for x in (self.rays.V,self.rays.T,self.base,self.emission,self.metal,self.rough,self.actor,
                  self.sky,self.sun,self.solar):
            key.update(str(x.shape).encode())
            key.update(np.ascontiguousarray(x))
        key.update(json.dumps([self.rays.backend,self.lamps,camera,seed,bounces],sort_keys=True,
                              default=lambda v:np.asarray(v).tolist()).encode())
        return key.hexdigest()

    def integrate(self,camera,spp,seed,bounces,state=None,resume=False):
        if spp<1 or seed<0 or not 0<=bounces<=32:raise ValueError('spp>=1、seed>=0、bounces=0〜32')
        n=0
        w,h=camera[0]
        acc=np.zeros((h,w,3,3),np.float64)
        signature=self.signature(camera,seed,bounces)
        backend=self.rays.backend
        if state and state.exists():
            if not resume:raise FileExistsError(state)
            with np.load(state,allow_pickle=False) as data:
                if str(data['signature'])!=signature:raise ValueError('再開時に場面・カメラ・積分条件が変わっています')
                acc=data['acc']
                n=int(data['count'])
                if acc.shape!=(h,w,3,3) or not 0<n<=spp or not np.isfinite(acc).all():
                    raise ValueError('保存状態または標本数が不正です')
        for i in range(n,spp):
            acc+=self.sample(*camera,seed,i,bounces)
            if backend!=self.rays.backend:
                raise RuntimeError('光線照会先が変わりました。新しい出力先に --backend cpu で再実行してください')
            if state and ((i+1)%8==0 or i+1==spp or i==0):
                temp=state.with_suffix('.tmp')
                with temp.open('wb') as f:
                    np.savez(f,acc=acc,count=i+1,signature=signature,seed=seed,bounces=bounces)
                temp.replace(state)
        return (acc/spp).astype(np.float32)
