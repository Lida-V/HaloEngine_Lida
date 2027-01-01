"""制作専用の四面体有限要素。位置 m、質量 kg、時間 s、弾性率 Pa。"""
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix


def scalar(x, lo, hi, name):
    if type(x) not in (int,float) or not lo<=x<=hi:
        raise ValueError(f"{name} は {lo}〜{hi} の数値で指定してください")
    return x


def array(x, shape, name):
    a = np.asarray(x)
    if a.shape!=shape or a.dtype.kind not in "ifu" or not np.isfinite(a).all():
        raise ValueError(f"{name} の形状と有限値を確認してください")
    return a.astype(float,copy=True)


def column(x, n, lo, hi, name):
    a = array(x,(n,),name) if np.ndim(x) else np.full(n,scalar(x,lo,hi,name),float)
    if a.min()<lo or a.max()>hi:
        raise ValueError(name+" の範囲を確認してください")
    return a


class Solid:
    """一次四面体、集中質量、圧縮性Neo-Hookean。時間積分は後退オイラー。"""
    def __init__(self, points, tets, *, young=18000., poisson=.38, density=1000.,
                 fiber=None, fiber_pa=0.):
        n,m = len(points),len(tets)
        self.rest = x = array(points,(n,3),"points")
        t = np.asarray(tets)
        if (n<4 or not m or t.shape!=(m,4) or t.dtype.kind not in "iu" or t.min()<0
                or t.max()>=n or len(np.unique(t))!=n or len(np.unique(np.sort(t,axis=1),axis=0))!=m):
            raise ValueError("四面体の番号、重複、孤立点を確認してください")
        self.tets = t = t.astype(np.int64,copy=True)
        D = x[t[:,1:]]-x[t[:,:1]]
        det = np.linalg.det(D)
        if (np.abs(det)<1e-17).any() or (np.linalg.cond(D)>1e5).any():
            raise ValueError("体積がゼロか極端に細い四面体があります")
        self.volume = np.abs(det)/6
        # 各形状関数の勾配を一度組み立て、転置で内力を節点へ集約。
        grad = np.linalg.inv(D)
        local = np.concatenate((-grad.sum(2,keepdims=True),grad),axis=2)
        self.G = csr_matrix((local.ravel(),np.repeat(t,3,axis=0).ravel(),
                             np.arange(0,12*m+1,4)),shape=(3*m,n))
        self.GT = self.G.T.tocsr()
        E = column(young,m,1,1e10,"young")
        nu = column(poisson,m,0,.49,"poisson")
        self.mu = E/(2*(1+nu))
        self.lam = 2*self.mu*nu/(1-2*nu)
        rho = column(density,m,1,30000,"density")
        self.mass = np.bincount(t.ravel(),np.repeat(self.volume*rho/4,4))
        self.diag = np.bincount(t.ravel(),(np.sum(local**2,axis=1)*
                    (self.volume*(4*self.mu+self.lam)/3)[:,None]).ravel())
        self.fiber_pa = column(fiber_pa,m,0,1e9,"fiber_pa")
        self.fiber = None
        self._factor = None
        if self.fiber_pa.any():
            f = array(fiber,(m,3),"fiber")
            length = np.linalg.norm(f,axis=1)
            if (length<1e-10).any():
                raise ValueError("筋線維の方向が必要です")
            self.fiber = f/length[:,None]
            self.fibers = np.flatnonzero(self.fiber_pa)

    def _linear(self,free,diag):
        """静止姿勢の接線剛性で反復の方向を求める。収束判定には非線形の残差を使う。"""
        from scipy.sparse import bmat,diags
        from scipy.sparse.linalg import splu
        cached = self._factor
        if cached is not None and np.array_equal(free,cached[0]) and np.array_equal(diag,cached[1]):
            return cached[2]
        g = [self.G[i::3,free] for i in range(3)]
        mu = self.mu*self.volume
        lam = self.lam*self.volume
        def weighted(a,w,b):
            return a.T@b.multiply(w[:,None])
        common = diags(diag[free])+sum(weighted(a,mu,a) for a in g)
        if self.fiber is not None:
            axial = sum(a.multiply(f[:,None]) for a,f in zip(g,self.fiber.T))
            fiber = [axial.multiply(f[:,None]) for f in self.fiber.T]
        blocks = [[None]*3 for _ in range(3)]
        for i in range(3):
            for j in range(i+1):
                block = weighted(g[i],lam,g[j])+weighted(g[j],mu,g[i])
                if i==j:
                    block += common
                if self.fiber is not None:
                    block += weighted(fiber[i],self.fiber_pa*self.volume,fiber[j])
                blocks[i][j],blocks[j][i] = block,block.T
        K = bmat(blocks,format="csc")
        K.eliminate_zeros()
        lu = splu(K,permc_spec="MMD_AT_PLUS_A",diag_pivot_thresh=0.,options={"SymmetricMode":True})
        self._factor = free.copy(),diag.copy(),lu
        return lu

    def energy(self, x, activation=0., *, stress=False):
        # A は変形勾配Fの転置。余因子で体積微分を取り、試行中も逆行列を作らない。
        A = (self.G@x).reshape(-1,3,3)
        a,b,c = A.transpose(1,0,2)
        cof = np.empty_like(A)
        for i,(p,q) in enumerate(((b,c),(c,a),(a,b))):
            cof[:,i,0] = p[:,1]*q[:,2]-p[:,2]*q[:,1]
            cof[:,i,1] = p[:,2]*q[:,0]-p[:,0]*q[:,2]
            cof[:,i,2] = p[:,0]*q[:,1]-p[:,1]*q[:,0]
        J = np.einsum("ij,ij->i",a,cof[:,0])
        # 極端な圧縮は線探索用に C1 延長し、反転した解は採用しない。
        safe = np.maximum(J,.05)
        log = np.log(safe)+(J-safe)/safe
        psi = self.mu*(.5*(np.einsum("ijk,ijk->i",A,A)-3)-log)+.5*self.lam*log**2
        P = self.mu[:,None,None]*A+((self.lam*log-self.mu)/safe)[:,None,None]*cof
        if self.fiber is not None:
            ids = self.fibers
            f = self.fiber[ids]
            v = np.einsum("ij,ijk->ik",f,A[ids])
            length = np.maximum(np.linalg.norm(v,axis=1),1e-12)
            stretch = np.maximum(length-1+(np.asarray(activation)[ids] if np.ndim(activation) else activation),0.)
            psi[ids] += .5*self.fiber_pa[ids]*stretch**2
            P[ids] += (self.fiber_pa[ids]*stretch/length)[:,None,None]*f[:,:,None]*v[:,None,:]
        if stress:
            if (J<=0).any():
                raise ValueError("反転した要素では応力を評価できません")
            return P.transpose(0,2,1)@A/J[:,None,None], J
        grad = self.GT@(P*self.volume[:,None,None]).reshape(-1,3)
        return float(self.volume@psi),grad,J

    def step(self, x, velocity, dt, *, force=None, fixed=None, target=None, tether=0.,
             damping=2., activation=0., plane=None, contact_pa=1e5, friction=0.,
             iterations=100, tolerance=1e-6, interfaces=(), reuse=False):
        n = len(self.rest)
        x = array(x,(n,3),"x")
        velocity = array(velocity,x.shape,"velocity")
        dt = scalar(dt,1e-6,.1,"dt")
        damping = scalar(damping,0,1e4,"damping")
        activation = column(activation,len(self.volume),0,.7,"activation")
        if activation.any() and self.fiber is None:
            raise ValueError("収縮には線維と剛性が必要です")
        tol = scalar(tolerance,1e-10,1e-2,"tolerance")
        if type(iterations)!=int or not 1<=iterations<=2000:
            raise ValueError("反復上限を確認してください")
        k = column(tether,n,0,1e10,"tether")
        prescribed = self.rest if target is None else array(target,x.shape,"target")
        mask = np.zeros(n,bool) if fixed is None else np.asarray(fixed)
        if mask.dtype.kind!="b" or mask.shape!=(n,):
            raise ValueError("fixed は節点ごとの真偽値です")
        free = ~mask
        load = np.zeros_like(x) if force is None else array(force,x.shape,"force")
        inertia = self.mass/dt**2
        diag = inertia*(1+dt*damping)+k
        rhs = load+inertia[:,None]*dt*velocity+k[:,None]*(prescribed-x)
        scale = (diag+self.diag)**-.5
        start = x.copy()
        start[mask] = prescribed[mask]
        if plane is not None:
            floor = scalar(plane,-1e5,1e5,"plane")
            penalty = scalar(contact_pa,1.,1e10,"contact_pa")*np.cbrt(self.mass/1000.)
            friction = scalar(friction,0,2,"friction")
            # 前回の法線力を固定した滑らかなクーロン摩擦の近似。
            slip = friction*penalty*np.maximum(floor-x[:,2],0)
        elif friction:
            raise ValueError("床摩擦にはplaneが必要です")

        def evaluate(z):
            y = start.copy()
            y[free] += z.reshape(-1,3)*scale[free,None]
            value,g,J = self.energy(y,activation)
            for link in interfaces:
                potential,gradient = link.energy(y-self.rest)
                value += potential
                g += gradient
            u = y-x
            h = diag[:,None]*u
            value += np.sum(u*(.5*h-rhs))
            g += h-rhs
            if plane is not None:
                depth = np.minimum(y[:,2]-floor,0)
                value += .5*(penalty@depth**2)
                g[:,2] += penalty*depth
                if friction:
                    length = np.sqrt(np.sum(u[:,:2]**2,axis=1)+1e-12)
                    value += slip@(length-1e-6)
                    g[:,:2] += (slip/length)[:,None]*u[:,:2]
            return value,g,y,J

        def objective(z):
            value,g,_,_ = evaluate(z)
            return value,(g[free]*scale[free,None]).ravel()

        z = np.zeros(3*free.sum())
        steps = 0
        state = None
        if reuse and 0<free.sum()<=4500 and plane is None:
            lu = self._linear(free,diag)
            state = evaluate(z)
            for _ in range(min(iterations,10)):
                value,g,y,J = state
                if np.max(np.abs(g[free]))<=tol:
                    break
                direction = lu.solve(g[free].T.ravel()).reshape(3,-1).T
                trial = z-(direction/scale[free,None]).ravel()
                candidate = evaluate(trial)
                if candidate[0]>=value or candidate[3].min()<=.05:
                    break
                z,state = trial,candidate
                steps += 1
        if z.size and steps<iterations and (state is None or np.max(np.abs(state[1][free]))>tol):
            opt = minimize(objective,z,method="L-BFGS-B",jac=True,
                           options=dict(ftol=0.,gtol=tol*scale[free].min(),maxiter=iterations-steps,maxls=40))
            z,steps = opt.x,steps+opt.nit
            state = None
        value,g,y,J = evaluate(z) if state is None else state
        residual = float(np.abs(g[free]).max(initial=0.))
        if not np.isfinite(value+residual) or J.min()<=.05 or residual>tol*1.1:
            raise ValueError(f"FEMが未収束または過圧縮です。刻みを細かくしてください J={J.min():.5g} 残差={residual:.5g} N")
        return y,(y-x)/dt,dict(iterations=steps,residual_N=residual,min_J=float(J.min()),
                               max_J=float(J.max()),volume_ratio=float(self.volume@J/self.volume.sum()),
                               penetration_mm=float(max(0.,floor-y[:,2].min())*1000) if plane is not None else 0.)
