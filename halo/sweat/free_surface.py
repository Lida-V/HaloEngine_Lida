# Copyright (c) 2027 Lida
"""代表滴の並進を除いた局所3次元 PBF。質量は母滴の台帳にのみ置く。"""
import numpy as np
from ..vfx.blob import surface
from .surface import unit
from .capillary import equilibrium
from ..core.geom import normals
from scipy.sparse import coo_matrix,diags


def volume(tris):
    a,b,c = tris.transpose(1,0,2)
    return abs(np.sum(a*np.cross(b,c)))/6


def kernel(x):
    d = x[:,None,:]-x[None,:,:]
    r = np.linalg.norm(d,axis=2)
    h = 2.05
    w = 315/(64*np.pi*h**9)*np.maximum(0,h*h-r*r)**3
    grad = (-45/(np.pi*h**6)*np.maximum(0,h-r)**2/np.maximum(1.e-8,r))[:,:,None]*d
    return w,grad


def project(x):
    # 自由表面で近傍のない方向を圧縮しない。密度超過側だけを反復。
    w,g = kernel(x)
    c = np.maximum(0,w.sum(1)-1)
    den = (g*g).sum((1,2))+(g.sum(1)**2).sum(1)
    lam = -c/(den+.025)
    x += np.einsum("ij,ijk->ik",lam[:,None]+lam[None,:],g)
    return c.max()


def reconstruct(tri,profile,scale,shear,activity):
    # 隣接する三角形の頂点を共有。最寄り格子の勾配に由来する反射の段差を避ける。
    v = np.ascontiguousarray(tri.reshape(-1,3))
    _,first,indices = np.unique(v.view("V24"),return_index=True,return_inverse=True)
    f = indices.reshape(-1,3)
    v = v[first].copy()
    t = f.ravel()
    A = coo_matrix((np.ones(len(t)),(t,f[:,[1,2,0]].ravel())),(len(v),)*2).tocsr()
    A = A+A.T
    A = diags(1/np.maximum(1,np.asarray(A.sum(1)).ravel()))@A
    for _ in range(4):
        v += .4*(A@v-v)
    if profile is not None:
        r,z,_ = profile
        v[:,2] = np.maximum(0,v[:,2])
        # 低周波の復元は軸対称の毛管平衡、高周波は粒子の自由表面。
        # 接触線から傾かせる。重力の接線成分による左右差を許す。
        h = z[-1]-z
        elevation = np.arctan2(v[:,2],np.linalg.norm(v[:,:2],axis=1))
        distance = np.interp(elevation,np.arctan2(h,r)[::-1],np.hypot(h,r)[::-1])
        length = np.linalg.norm(v,axis=1)
        # 静かな滴は毛管平衡に近付け、流下・加速時は粒子の凹凸を残す。
        blend = (.94-.32*activity)*np.clip(v[:,2]/.045,0,1)
        v *= (1+blend*(scale*distance/np.maximum(1.e-8,length)-1))[:,None]
        v[:,:2] += shear*v[:,2:3]
    else:
        v -= v.mean(0)
        v = .55*v+.45*scale*unit(v)
    n = normals(v,f)
    n = unit(n+A@n)
    return v[f],n[f]


class Patch:
    def __init__(self,aspect,angle=None,resolution=3):
        self.angle = np.degrees(2*np.arctan(aspect)) if angle is None else angle
        self.shear = np.zeros(2)
        self.previous_force = None
        self.activity = 0.
        m = int(resolution)
        self.detail = 4*m+4
        grid = np.mgrid[-m:m+1,-m:m+1,0:m+1].reshape(3,-1).T.astype(float)
        grid[:,2] += .5
        x = grid[(grid**2).sum(1)<m*m]
        self.x = x*np.array([1,1,aspect])/np.cbrt(aspect)
        self.u = np.zeros_like(x)
        self.radial = x[:,:2]/np.sqrt(m*m-x[:,2:]**2)
        self.depth = x[:,2]/m

    def step(self,dt,mass,props,acc,air,slip,mesh=True,*,contact=False):
        rho,mu,sigma = props[:3]
        # 粒子1個分の体積の立方根を長さの単位にする。
        dx = np.cbrt(mass/(len(self.x)*rho))
        scale = np.cbrt(3*len(self.x)/(4*np.pi))
        number = acc*rho*(scale*dx)**2/sigma
        profile = None if air else equilibrium(self.angle,-number[2])
        if profile is not None:
            r,z,_ = profile
            equilibrium_z = self.depth*z[-1]
            equilibrium_r = np.interp(z[-1]-equilibrium_z,z,r)
            anchor = scale*np.column_stack((self.radial*equilibrium_r[:,None],equilibrium_z))
        shear = np.zeros(2) if air else np.clip(.45*number[:2],-.42,.42)
        impulse = 0 if self.previous_force is None else np.linalg.norm(number-self.previous_force)
        self.previous_force = number.copy()
        self.activity = min(1.,max(slip,impulse*3,self.activity*np.exp(-10*dt)))
        self.shear += (shear-self.shear)*(-np.expm1(-dt*18))
        steps = max(1,int(np.ceil(dt*120)))
        h = dt/steps
        bond = np.clip(acc*rho*dx**2/sigma,-.4,.4)
        blend,solve = None,project
        if self.detail>16:
            from .pairs import blend,project as solve
        for _ in range(steps):
            x,u = self.x,self.u
            if blend:
                avg_u,avg_x = blend(x,u)
            else:
                w,_ = kernel(x)
                norm = np.maximum(1.e-9,w.sum(1))[:,None]
                avg_u,avg_x = w@u/norm,w@x/norm
            u += min(.45,6*mu*h/(rho*dx**2))*(avg_u-u)
            # 短距離の凝集、接触線の抵抗、重力。毛管波は映像用に時間を緩和。
            capillary = min(1700.,.001*sigma/(rho*dx**3))
            u += h*capillary*(avg_x-x)
            if not air:
                edge = np.exp(-((x[:,2]-.48)/.55)**2)
                # 由来の異なる抵抗と重力を分離。法線方向の集団運動を平衡高さへ戻す。
                u += h*capillary*(.24*(anchor-x)+[bond[0],bond[1],0.])
                u[:,1] += h*capillary*edge*.14*slip
                u[:,:2] *= np.exp(-h*65*edge[:,None])
                u[:,2] -= h*capillary*.12*edge
            q = x+h*u
            for _ in range(4):
                self.compression = solve(q)
                if not air:
                    q[:,2] = np.maximum(q[:,2],.46)
            # 並進と接触点はメッシュ上の移動・飛翔計算が担当。
            dims = 3 if air else 2
            q[:,:dims] -= q[:,:dims].mean(0)
            self.u = (q-x)*np.exp(-12*h)/h
            self.x = q
        if not mesh: return None
        result = surface(self.x,np.full(len(self.x),.85),np.zeros(len(self.x)),.87,self.detail)
        if result is None: raise ArithmeticError("滴の等値面を抽出できません")
        tilt = np.zeros(2) if contact else self.shear
        tri,n = reconstruct(result[0],profile,scale,tilt,self.activity)
        vol = volume(tri)
        if not vol>1e-8: raise ArithmeticError("滴の体積が小さすぎます")
        tri *= np.cbrt(mass/(rho*vol))
        self.error = abs(volume(tri)*rho/mass-1)
        return tri,n


class Surfaces:
    def __init__(self,count,material,resolution=3):
        self.resolution = int(resolution)
        from ..core.geom import Part
        self.count = int(count)
        self.patches = {}
        self.part = None
        if count:
            size = self.count*{3:3200,4:5400,5:8200,6:11600}[self.resolution]*3
            self.part = Part("sweat.free",np.zeros((size,3)),np.arange(size).reshape(-1,3),[material])

    def update(self,drops,p,n,right,up,radius,dt,art,mesh=True):
        self.coupled = getattr(drops,"interface",None) is not None
        self.tears = getattr(drops,"tears",None)
        # 裏表やカメラの切替で物理状態を変えない。既存の滴を優先して追跡。
        live = set(np.flatnonzero(radius>=.00006))
        ids = [j for j in self.patches if j in live]
        ids.extend(sorted(live-set(ids),key=lambda j:(drops.region[j]!=0,-radius[j],j))
                   [:self.count-len(ids)])
        self.patches = {j:self.patches[j] for j in ids if j in self.patches}
        chunks = []
        errors = []
        for j in ids:
            basis = np.array([right[j],up[j],n[j]])
            if j not in self.patches:
                self.patches[j] = Patch(np.clip(drops.height[j]/
                    np.maximum(1.e-8,radius[j])*art.gain*(1+.55*art.style),.55,1.35),
                    (drops.law.advancing+drops.law.receding)/2,self.resolution)
            patch = self.patches[j]
            if self.coupled:
                angle = .5*(drops.interface.front[j]+drops.interface.back[j])
                patch.angle = np.clip(angle,20.,120.)
            result = patch.step(dt,drops.mass[j],drops.props[:,j],
                basis@drops.force[j],drops.free[j]>0,drops.stretch[j],mesh,contact=self.coupled)
            if not mesh: continue
            tri,normal = result
            errors.append(patch.error)
            scale = np.array([1,1+.48*art.style,1])*art.gain*(1+.55*art.style)
            if self.coupled:
                from .meniscus import transform
                matrix = transform(drops,j,art)
                tri = tri@matrix
                normal = normal@np.linalg.inv(matrix).T
                scale = art.gain*(1+.55*art.style)
                errors[-1] = abs(volume(tri)*drops.props[0,j]/drops.mass[j]-1)
            if self.tears and j in self.tears.ids: scale *= self.tears.opt.gain
            chunks.append((p[j]+(tri*scale)@basis,unit(normal/scale)@basis))
        stats = dict(free_drops=len(ids),particles=sum(len(x.x) for x in self.patches.values()),
                     triangles=sum(len(t) for t,_ in chunks),volume_error=max(errors,default=0.),
                     compression=max((x.compression for x in self.patches.values()),default=0.))
        return ids,chunks,stats

    def draw(self,R,ids,chunks,p,n,radius,vp,eye,sky,dry,art):
        from .optics import liquid
        if not ids: return
        part = self.part
        part.V[:] = p[ids[0]]
        part.col = np.zeros_like(part.V)
        k = 0
        from types import SimpleNamespace
        for j,(t,b) in zip(ids,chunks):
            end = k+t.size//3
            if end>len(part.V): raise ArithmeticError("自由表面の描画枠を超えました")
            v = part.V[k:end]
            v[:] = t.reshape(-1,3)
            piece = SimpleNamespace(V=v,T=part.T[:len(t)])
            part.col[k:end] = liquid(piece,p[[j]],n[[j]],radius[[j]],vp,eye,sky,dry,art,
                                       b.reshape(-1,3),contact=self.coupled)
            if self.tears and j in self.tears.ids:
                view = unit(eye-v)
                normal = b.reshape(-1,3)
                edge = (1.-np.clip((normal*view).sum(1),0,1))**2
                spark = np.maximum(0,(normal*unit(view+[.52,-.42,-.55])).sum(1))**45
                part.col[k:end] += (spark+.45*edge)[:,None]*art.shine*[.46,.82,1.08]
                part.col[k:end] *= 1.-art.style*np.array([.26,.055,0.])
            k = end
        if part.name in R.mesh: R.mesh[part.name][1]["c"][:,:3] = part.col
        R.add(part,skip_weld=True)
        R.show(part.name,True)
