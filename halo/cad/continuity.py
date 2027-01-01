"""NS14　指定した辺を左のU終端と右のU始端にそろえて接続。長さはm、曲率は1/mm。"""
import numpy as np
from .nurbs import Surface, basis
from ..core.coords import m_to_mm


def _rotate(s, turns):
    """UV格子だけを90度ずつ回す。符号反転でノットの往復時の丸めを避ける。"""
    h, u, v = s.h, s.u, s.v
    for _ in range(turns % 4):
        h = np.rot90(h, axes=(0, 1))
        u, v = basis(-v.t[::-1], v.k, len(h)), u
    return Surface(h, u, v)


def _turns(edge, left):
    edges = ("u0", "v1", "u1", "v0")
    if edge not in edges:
        raise ValueError("接続辺は u0、u1、v0、v1 のいずれかです")
    return (edges.index(edge) + (2 if left else 0)) % 4


def frame(left, right, op):
    """編集・検査・反射線で同じ境界を参照する。右のノット範囲を基準にする。"""
    align = op.get("align", False)
    if type(align) is not bool:
        raise ValueError("align は真偽値です")
    i = _turns(op.get("left_edge", "u1"), True)
    j = _turns(op.get("right_edge", "u0"), False)
    a, b = _rotate(left, i), _rotate(right, j)
    x, y = a.v.t, b.v.t
    # 180度と270度で境界に沿う軸が反転する。元の範囲で互換性を調べる。
    if not align:
        first = -x[::-1] if i >= 2 else x
        second = -y[::-1] if j >= 2 else y
        if a.v.k != b.v.k or not np.array_equal(first[[0,-1]], second[[0,-1]]):
            raise ValueError("境界の次数と範囲が異なります。自動調整には align を指定してください")
    if not np.array_equal(x[[0,-1]], y[[0,-1]]):
        scaled = np.interp(x, x[[0,-1]], y[[0,-1]])
        if np.any((np.diff(x) > 0) & (np.diff(scaled) <= 0)):
            raise ValueError("範囲の変換で隣のノットと区別できなくなります")
        a = Surface(a.h, a.u, basis(scaled, a.v.k, a.h.shape[1]))
    return a, b, j


def join(left, right, op):
    """辺に沿う方向だけを整合し、接続後は元の右面のUVに戻す。"""
    a, b, turns = frame(left, right, op)
    if a.v.k != b.v.k:
        from .elevate import elevate_v
        degree = max(a.v.k, b.v.k)
        a, b = elevate_v(a, degree), elevate_v(b, degree)
    return _rotate(match(a, b, op["order"]), -turns)


def common_v(left,right):
    """次数と範囲が同じV基底に不足ノットだけを挿入。入力面は変更しない。"""
    from scipy.interpolate import BSpline
    if left.v.k!=right.v.k or not np.array_equal(left.v.t[[0,-1]],right.v.t[[0,-1]]):
        raise ValueError("接続するV方向の次数とパラメータ範囲を合わせてください")
    def refine(s,other):
        knots,count = np.unique(other.v.t,return_counts=True)
        spline = BSpline(s.v.t,s.h.swapaxes(0,1),s.v.k)
        for t,n in zip(knots,count):
            missing = int(n-np.count_nonzero(s.v.t==t))
            if missing>0:
                spline = spline.insert_knot(t,missing)
        return Surface.grid(spline.c.swapaxes(0,1),s.u.t,spline.t,s.u.k,s.v.k)
    return refine(left,right),refine(right,left)


def match(left, right, order):
    """同じV基底の面を同次座標でC0〜C2接続し、必要な列だけ変更。"""
    if type(order) is not int or not 0 <= order <= 2:
        raise ValueError("order は0、1、2のいずれかです")
    if not np.array_equal(left.v.t, right.v.t) or left.v.k != right.v.k:
        left,right = common_v(left,right)
    if min(left.u.k, right.u.k) < order:
        raise ValueError("接続に必要なU次数が足りません")
    def matrix(b, end):
        return np.stack([b(b.t[-1 if end else 0], nu=d) for d in range(order+1)])
    h = right.h.copy()
    target = np.einsum("li,ijc->ljc", matrix(left.u, True), left.h)
    m = matrix(right.u, False)
    n = order+1
    target -= np.einsum("li,ijc->ljc", m[:,n:], h[n:])
    h[:n] = np.linalg.solve(m[:,:n],target.reshape(n,-1)).reshape(target.shape)
    if not np.isfinite(h).all() or np.any(h[...,3] <= 0):
        raise ValueError("接続により重みが正でなくなります")
    return Surface(h,right.u,right.v)


def _jet(s, end, t):
    def value(i,j):
        if i > s.u.k or j > s.v.k:
            return np.zeros((len(t),4))
        return np.einsum("i,tj,ijc->tc",s.u(s.u.t[-1 if end else 0],nu=i),s.v(t,nu=j),s.h)
    h = value(0,0)
    w = h[:,3:]
    p = h[:,:3]/w
    def quotient(z):
        return (z[:,:3]-p*z[:,3:])/w
    u,v = value(1,0), value(0,1)
    du,dv = quotient(u),quotient(v)
    second = [quotient(value(2,0))-2*du*u[:,3:]/w,
              quotient(value(1,1))-(du*v[:,3:]+dv*u[:,3:])/w,
              quotient(value(0,2))-2*dv*v[:,3:]/w]
    return p,np.stack([du,dv],axis=-1),np.stack(second,axis=1)


def _unit(v):
    length = np.linalg.norm(v, axis=-1,keepdims=True)
    if np.any(length < 1e-14) or not np.isfinite(length).all():
        raise ValueError("境界に特異点があります")
    return v/length


def measure(left, right, count=129):
    if not np.array_equal(left.v.t[[0,-1]],right.v.t[[0,-1]]):
        raise ValueError("境界の評価範囲が違います")
    k = np.union1d(left.v.t,right.v.t)
    eps = np.diff(k)*1e-6
    t = np.unique(np.r_[np.linspace(k[0],k[-1],count),k,k[:-1]+eps,k[1:]-eps,(k[:-1]+k[1:])/2])
    a,b = _jet(left,True,t),_jet(right,False,t)
    def normal(j):
        return _unit(np.cross(j[1][:,:,0],j[1][:,:,1]))
    na,nb = normal(a),normal(b)
    gap = m_to_mm(np.linalg.norm(a[0]-b[0],axis=1))
    angle = np.degrees(np.arctan2(np.linalg.norm(np.cross(na,nb),axis=1),(na*nb).sum(1)))
    e = _unit(a[1][:,:,1])
    f = np.cross(na,e)
    directions = np.stack([e,f,_unit(e+f)],axis=-1)
    def curvature(j,n):
        # 将来のパラメータ速度の違いも含め、同じ空間方向を各面の基底に戻す。
        q = np.linalg.pinv(j[1]) @ directions
        x,y = q[:,0],q[:,1]
        l,m,r = np.einsum("tij,tj->ti",j[2],n).T
        length2 = ((j[1] @ q)**2).sum(1)
        if np.any(length2 < 1e-12):
            return None
        return (l[:,None]*x*x + 2*m[:,None]*x*y + r[:,None]*y*y) / length2 / m_to_mm(1.)
    ka,kb = curvature(a,na),curvature(b,nb)
    delta = None if ka is None or kb is None else float(abs(ka-kb).max())
    g0 = bool(gap.max() <= .01)
    g1 = g0 and bool(angle.max() <= .1)
    return dict(samples=len(t), gap_mm=float(gap.max()), normal_deg=float(angle.max()),
                curvature_per_mm=delta, G0=g0, G1=g1, G2=g1 and delta is not None and delta <= .0001)


def stripes(left, draft, right, frames=1):
    """UV展開上で同じ光帯を映す。継ぎ目での反射方向の跳びを見る。"""
    from PIL import Image, ImageDraw
    image = Image.new("RGB",(840,442),"#122032")
    panels = []
    draw = ImageDraw.Draw(image)
    for i,pair in enumerate(((left,draft),(left,right))):
        y = 10+i*216
        draw.text((20,y),("BEFORE","AFTER")[i],fill="white")
        draw.text((416,y),"v",fill="#ffbf62")
        for j,s in enumerate(pair):
            u = np.linspace(s.u.t[0],s.u.t[-1],400)
            v = np.linspace(s.v.t[-1],s.v.t[0],180)[:,None]
            p,du,dv = s.evaluate(u,v)
            normal = _unit(np.cross(du,dv))
            eye = _unit(np.array([.2,-.3,1.]))
            r = 2*(normal@eye)[...,None]*normal-eye
            phase = ((p/.025+r)@np.array([.6,1.,.24]))*22
            panels.append((phase,(20+400*j,y+20)))
    for offset in np.linspace(0,2*np.pi,frames,endpoint=False):
        frame = image.copy()
        for phase,pos in panels:
            a = np.clip(4*np.sin(phase+offset),0.,1.)[...,None]
            tile = np.uint8([24,80,98]+a*[196,158,142])
            frame.paste(Image.fromarray(tile),pos)
        yield frame
