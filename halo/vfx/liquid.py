# Copyright (c) 2027 Lida
"""自由な液滴の衝突、再分離、振動。SI単位。表面に触れた後は halo.wetting に渡す。"""
import numpy as np
from scipy.spatial import cKDTree


def radius(mass,rho=997.):
    """同じ質量の球の半径 m。"""
    return np.cbrt((.75/np.pi)*np.asarray(mass)/rho)


def _vec(x):
    x = np.asarray(x,float)
    if x.shape!=(3,) or not np.isfinite(x).all():
        raise ValueError("位置・速度・方向は有限の3成分を指定してください")
    return x


def merge(m1,p1,v1,m2,p2,v2):
    """二滴の重心運動。位置と速度は質量で重み付けする。"""
    if not np.isfinite(m1+m2) or min(m1,m2)<=0: raise ValueError("質量は正の有限値")
    m = m1+m2
    return m,(m1*_vec(p1)+m2*_vec(p2))/m,(m1*_vec(v1)+m2*_vec(v2))/m


def split(m,p,v,axis,fraction=.5,speed=.1,rho=997.):
    """重心を固定し、接する二球に分離する。speed は相対速度 m/s。"""
    axis = _vec(axis)
    length = np.linalg.norm(axis)
    if not (length>0 and 0<fraction<1 and speed>=0 and min(m,rho)>0
            and np.isfinite([m,rho,speed,length]).all()):
        raise ValueError("分離方向、分割比、速度、質量、密度を確認してください")
    mass = m*np.array([fraction,1.-fraction])
    offset = np.array([1.-fraction,-fraction])[:,None]*(axis/length)
    distance = radius(mass,rho).sum()
    return mass,_vec(p)+offset*distance,_vec(v)+offset*speed


def impact_fraction(diameter,speed,rho=997.,sigma=.072,*,strength=1.):
    """水平面の二次飛沫に移す割合。既存の床プリセットに合わせた演出用の近似。"""
    we = np.asarray(rho)*np.square(speed)*diameter/sigma
    return np.clip(strength*.14*(1-50/np.maximum(we,1.)),0.,.28)


def oscillate(q,u,radius,dt,rho=997.,mu=.001,sigma=.072,*,damping=0.):
    """Rayleigh–Lamb 2次モード。無次元振幅、時間微分を解析的に進める。

    半径ゼロは非活動として初期化。damping は接地等による追加減衰率 /s。
    """
    if not np.isfinite(dt) or dt<0: raise ValueError("時間は非負の有限値")
    q,u,r,rho,mu,sigma,damping = np.broadcast_arrays(
        *[np.asarray(x,float) for x in (q,u,radius,rho,mu,sigma,damping)])
    if (not all(np.isfinite(x).all() for x in (q,u,r,rho,mu,sigma,damping))
        or np.any((r<0)|(rho<=0)|(mu<0)|(sigma<=0)|(damping<0))):
        raise ValueError("形状と物性を確認してください")
    active = r>0
    r = np.where(active,r,1.)
    beta = 5*mu/(rho*r*r)+damping
    w2 = 8*sigma/(rho*r**3)
    delta = w2-beta**2
    w = np.sqrt(np.abs(delta))
    decay = np.exp(-beta*dt)
    c = decay*np.cos(w*dt)
    s = decay*dt*np.sinc(w*dt/np.pi)
    if np.any(delta<0):
        # 過減衰。cosh と exp の積を作らず、遅い根の桁落ちも避ける。
        d = np.where(delta<0,w,1.)
        slow = np.exp(-dt*w2/(beta+d))
        diff = -.5*slow*np.expm1(-2*dt*d)
        c = np.where(delta<0,slow-diff,c)
        s = np.where(delta<0,diff/d,s)
    return (np.where(active,c*q+s*(u+beta*q),0.),
            np.where(active,c*u-s*(beta*u+w2*q),0.))


def _first(p,v,r,dt):
    """全滴が同じ重力を受けるため、二滴の相対位置は区間内で線形に動く。"""
    if len(r)<2: return None
    # 系全体の並進を除き、移動線分の外接球を近傍検索する。
    half = (v-v.mean(0))*(.5*dt)
    bound = r+np.linalg.norm(half,axis=1)
    pairs = cKDTree(p+half).query_pairs(2*bound.max()+1.e-12,output_type="ndarray")
    if not len(pairs): return None
    i,j = pairs.T
    x,y = p[i]-p[j],v[i]-v[j]
    a = np.einsum("ij,ij->i",y,y)
    b = -np.einsum("ij,ij->i",x,y)
    c = np.einsum("ij,ij->i",x,x)-(r[i]+r[j])**2
    det = b*b-a*c
    approaching = (b>0)&(det>=0)
    # 根の差を取らず、小さい方の根を安定に求める。
    t = np.divide(np.maximum(c,0),b+np.sqrt(np.maximum(0,det)),
                  out=np.full_like(c,np.inf),where=approaching)
    t[(c<-1.e-10*(r[i]+r[j])**2)&(a==0)] = 0.
    ids = np.flatnonzero(t<=dt)
    if not len(ids): return None
    h = t[ids].min()
    # 同時に起きる独立な衝突をまとめ、近傍表の再構築回数を減らす。
    ids = ids[t[ids]==h]
    used,events = set(),[]
    for k in ids[np.lexsort((j[ids],i[ids]))]:
        if i[k] in used or j[k] in used: continue
        used.update((i[k],j[k]))
        events.append((i[k],j[k]))
    # 合体で大きい側の番号を詰めても、未処理の番号はずれない。
    return h,sorted(events,key=lambda x:-x[1])


class Spray:
    """同一液体、球形衝突、自由空間。二体衝突を時刻順に解く。"""
    def __init__(self,mass,position,velocity,rho=997.,mu=.001,sigma=.072,*,loss=.45,
                 pinch=None,satellite_slots=None):
        if pinch not in (None,"live","bake"): raise ValueError("pinch は live または bake")
        self.pinch = pinch
        self.bridges = {}
        self.satellites = self.limited = 0
        self.mass = np.array(mass,float)
        self.position = np.array(position,float)
        self.velocity = np.array(velocity,float)
        if (self.mass.ndim!=1 or self.position.shape!=(len(self.mass),3)
            or self.velocity.shape!=self.position.shape or np.any(self.mass<=0)
            or not all(np.isfinite(x).all() for x in (self.mass,self.position,self.velocity))
            or not (rho>0 and sigma>0 and mu>=0 and 0<=loss<=1)
            or not np.isfinite([rho,mu,sigma,loss]).all()):
            raise ValueError("液滴の質量[N]、位置[N,3]、速度[N,3]、物性を確認してください")
        self.rho,self.mu,self.sigma,self.loss = rho,mu,sigma,loss
        self.q = np.zeros_like(self.mass)
        self.u = np.zeros_like(self.mass)
        self.merged = self.split = 0
        self.capacity = len(self.mass)
        self.slot = np.arange(self.capacity)
        if satellite_slots is None: satellite_slots = self.capacity if pinch else 0
        if type(satellite_slots)!=int or not 0<=satellite_slots<=100000:
            raise ValueError("衛星滴の予備枠は0〜100000")
        self.spare = list(range(self.capacity+satellite_slots-1,self.capacity-1,-1))
        self.capacity += satellite_slots
        self.time = 0.

    def axes(self):
        """体積を変えず Z 方向に変形した描画用楕円体の半径[N,3]。"""
        ratio = np.clip(1+self.q,.63,1.45)
        return radius(self.mass,self.rho)[:,None]*ratio[:,None]**[-.5,-.5,1.]

    def frame(self):
        """共通の描画キャッシュ。消えた滴の番号は再利用せず質量と半径をゼロにする。"""
        from ..wetting.cache import Frame
        n = self.capacity
        centers = np.zeros((n,3))
        centers[self.slot] = self.position
        mass = np.zeros(n)
        mass[self.slot] = self.mass
        q = np.zeros(n)
        q[self.slot] = self.q
        r = radius(mass,self.rho)
        frame = Frame(centers,np.tile([0.,0.,1.],(n,1)),np.tile([0.,-1.,0.],(n,1)),mass,
                     r,r.copy(),np.full(n,90.),np.full(n,90.),np.zeros(n),mass>0,q,
                     np.empty((0,3)),np.empty(0))
        if self.bridges:
            shapes = []
            for (i,j),(end,bridge,_) in self.bridges.items():
                frame.radius[[i,j]] = 0.
                t = np.clip(1.-(end-self.time)/bridge.duration,0.,1.)
                shapes.append(bridge.profile(centers[i],t,97 if self.pinch=="bake" else 33))
            frame.bridges = np.asarray(shapes)
        return frame

    def bake(self,path,frames,fps,*,gravity=(0.,0.,-9.81),compression="auto"):
        """先頭を現在時刻として、最後の記録時刻までこの状態を進める。"""
        from ..wetting.cache import Recorder
        if type(frames)!=int or not 1<=frames<=1000000: raise ValueError("コマ数を確認してください")
        tri = np.empty((0,3),np.int32)
        with Recorder(path,fps,compression=compression) as rec:
            for f in range(frames):
                if f: self.step(1/fps,gravity)
                rec.append(self.frame(),tri)

    def _advance(self,h,g):
        if h<=0: return
        self.position += h*(self.velocity+.5*h*g)
        self.velocity += h*g
        if self.q.any() or self.u.any():
            self.q,self.u = oscillate(self.q,self.u,radius(self.mass,self.rho),
                                      h,self.rho,self.mu,self.sigma)
        self.time += h

    def _collide(self,i,j):
        m,p,v = self.mass,self.position,self.velocity
        total,center,speed = merge(m[i],p[i],v[i],m[j],p[j],v[j])
        axis = p[i]-p[j]
        relative = v[i]-v[j]
        norm = np.linalg.norm(axis)
        ds = np.linalg.norm(relative)
        if norm==0:
            axis = -relative/ds if ds else np.array([0.,0.,1.])
        else:
            axis = axis/norm
        impact = np.linalg.norm(np.cross(axis,relative))/ds if ds else 0.
        # 重心系の運動エネルギーと合体球の表面エネルギーを比較。
        energy = .5*m[i]*m[j]/total*ds**2*(1-self.loss)
        coeff = 4*np.pi*self.sigma
        surface = coeff*radius(total,self.rho)**2
        barrier = surface*(.75-.55*impact**2)
        # 正面なら等分、かすめる衝突なら元の質量比に近い二滴とする。
        f = .5+(m[i]/total-.5)*impact**2
        # 表面積が増える場合は、そのための仕事も必ず賄う。
        extra = surface*(f**(2/3)+(1-f)**(2/3)) - coeff*sum(radius(m[[i,j]],self.rho)**2)
        barrier = max(barrier,extra)
        if energy>barrier:
            reduced = total*f*(1-f)
            relative_speed = np.sqrt(2*(energy-barrier)/reduced)
            if impact>.5:
                # 引き伸ばし分離は接線側へ軸を傾ける。
                axis = axis+(relative-axis*(axis@relative))/ds
            if self.pinch:
                from .pinch import Bridge
                if not self.spare: self.limited += 1
                bridge = Bridge(total,-axis,self.rho,self.mu,self.sigma,fraction=f,
                                quality=self.pinch,speed=relative_speed,satellites=bool(self.spare))
                extra_slot = self.spare.pop() if bridge.satellite else None
                self.bridges[tuple(self.slot[[i,j]])] = (self.time+bridge.duration,bridge,extra_slot)
                p[[i,j]],v[[i,j]] = center,speed
                self.q[[i,j]],self.u[[i,j]] = 0.,0.
                return
            m[[i,j]],p[[i,j]],v[[i,j]] = split(total,center,speed,axis,f,relative_speed,self.rho)
            self.q[[i,j]],self.u[[i,j]] = .12,0.
            self.split += 1
        else:
            excitation = 4*m[i]*m[j]/total**2
            m[i],p[i],v[i] = total,center,speed
            self.q[i],self.u[i] = .2*excitation,0.
            for key in ("mass","position","velocity","q","u","slot"):
                setattr(self,key,np.delete(getattr(self,key),j,axis=0))
            self.merged += 1

    def _release(self):
        # 合体で配列が詰まるため、固定スロット番号から現在の添字へ戻す。
        lookup = {k:i for i,k in enumerate(self.slot)}
        for key,(end,bridge,extra_slot) in list(self.bridges.items()):
            if self.time<end: continue
            i,j = (lookup[k] for k in key)
            m,p,v = bridge.children(self.position[i],self.velocity[i])
            self.mass[[i,j]],self.position[[i,j]],self.velocity[[i,j]] = m[:2],p[:2],v[:2]
            # 切断の瞬間は両極が閉じた球。軸方向の収縮をZ方向の2次モードに射影し、
            # 振幅を突然加えず初期の変形速度から振動を始める。
            projection = .5-1.5*bridge.axis[2]**2
            rate = projection*np.sqrt(8*self.sigma/(self.rho*bridge.radii**3))
            self.q[[i,j]] = 0.
            self.u[[i,j]] = .12*rate[:2]
            if extra_slot is not None:
                self.mass = np.append(self.mass,m[2])
                self.position = np.vstack((self.position,p[2]))
                self.velocity = np.vstack((self.velocity,v[2]))
                self.slot = np.append(self.slot,extra_slot)
                self.q = np.append(self.q,0.)
                self.u = np.append(self.u,.18*rate[2])
                self.satellites += 1
            self.split += 1
            del self.bridges[key]

    def step(self,dt,gravity=(0.,0.,-9.81)):
        """積分後の自分自身を返す。配列は合体で短くなる。"""
        if not np.isfinite(dt) or dt<0: raise ValueError("時間は非負の有限値")
        g = _vec(gravity)
        remaining = dt
        for _ in range(32+4*len(self.mass)):
            if remaining<=0: break
            if self.bridges:
                # 橋の形成中は二体の自由球近似を止め、離脱後の残時間に衝突を再探索。
                end = min(v[0] for v in self.bridges.values())
                span = min(remaining,max(0.,end-self.time))
                free = np.flatnonzero(~np.isin(self.slot,list(self.bridges)))
                pair = _first(self.position[free],self.velocity[free],radius(self.mass[free],self.rho),span)
                if pair is None:
                    self._advance(span,g)
                    remaining -= span
                    self._release()
                    continue
                pair = (pair[0],[(free[i],free[j]) for i,j in pair[1]])
            else:
                pair = _first(self.position,self.velocity,radius(self.mass,self.rho),remaining)
                if pair is None:
                    self._advance(remaining,g)
                    break
            h,events = pair
            self._advance(h,g)
            remaining -= h
            for i,j in events:
                self._collide(i,j)
            if self.bridges: self._release()
        else:
            raise RuntimeError("同時衝突が多すぎます。時間刻みか初期の重なりを小さくしてください")
        return self


def collision_demo(pinch=None):
    """上段は低速合体、下段は高速再分離。重力なしでともに15 ms後に接触。"""
    r = .001
    velocity = np.array([.12,-.12,.95,-.95])
    x = -np.sign(velocity)*r-.015*velocity
    p = np.column_stack((x,np.zeros(4),[.005,.005,-.005,-.005]))
    v = np.zeros_like(p)
    v[:,0] = velocity
    return Spray(np.full(4,997*4*np.pi/3*r**3),p,v,pinch=pinch)


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser(description="水滴の合体と再分離を40 ms追跡する")
    parser.add_argument("--bake",help="新規ファイルに共通の水分キャッシュを保存")
    parser.add_argument("--pinch",choices=("live","bake"),help="液橋の時間発展と衛星滴を有効化")
    parser.add_argument("--hz",type=int,default=1200,help="記録周波数。微細な分裂の接写は20000等")
    parser.add_argument("--start-ms",type=float,default=0.)
    parser.add_argument("--end-ms",type=float,default=40.)
    args = parser.parse_args()
    if not (1<=args.hz<=100000 and 0<=args.start_ms<args.end_ms<=1000):
        parser.error("記録周波数は1〜100000、区間は0〜1000 ms")
    frames = 1+int(np.floor((args.end_ms-args.start_ms)*.001*args.hz+1.e-8))
    if frames<2: parser.error("2コマ以上が必要です")
    d = collision_demo(args.pinch)
    d.step(args.start_ms*.001,gravity=(0,0,0))
    if args.bake:
        d.bake(args.bake,frames,args.hz,gravity=(0,0,0))
    else:
        for _ in range(frames-1): d.step(1/args.hz,gravity=(0,0,0))
    print(f"経過 {1000*d.time:.2f} ms　合体 {d.merged}　再分離 {d.split}　衛星滴 {d.satellites}　水量 {1.e6*d.mass.sum():.6f} mg")
