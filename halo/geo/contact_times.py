"""MC23。標本の位置関係を整数で調べ、同一平面内の直線運動を時刻で分ける。"""
from fractions import Fraction
from math import gcd, isqrt
import numpy as np


def integers(points):
    # 2進浮動小数点を同じ分母にする。表示用の丸めや長さの許容差を使わない。
    ratios = [float(x).as_integer_ratio() for x in np.asarray(points).flat]
    scale = max(d for _,d in ratios)
    values = [x*(scale//d) for x,d in ratios]
    return [tuple(values[i:i+3]) for i in range(0,len(values),3)]


def sub(a,b):
    return tuple(x-y for x,y in zip(a,b))


def cross(a,b):
    return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])


def dot(a,b):
    return sum(x*y for x,y in zip(a,b))


def relation(points):
    """入力した6点そのものの判定。曲線の再構成誤差は含まない。"""
    return _relation(integers(points))


def _relation(p):
    edges = [[sub(t[i],t[i-1]) for i in range(3)] for t in (p[:3],p[3:])]
    a,b = [cross(t[0],t[1]) for t in edges]
    if not any(a) or not any(b):
        return "degenerate"
    flat = not any(cross(a,b)) and not dot(a,sub(p[3],p[0]))
    axes = ([cross(a,v) for group in edges for v in group] if flat else
            [a,b]+[cross(u,v) for u in edges[0] for v in edges[1]])
    touch = False
    for n in axes:
        if not any(n):
            continue
        q = [dot(v,n) for v in p]
        margin = min(max(q[:3])-min(q[3:]),max(q[3:])-min(q[:3]))
        if margin<0:
            return "separate"
        touch |= margin==0
    if touch:
        return "touch"
    return "overlap" if flat else "cross"


def roots(poly):
    """二次以下の根。異なる無理数の分離に失敗した場合は呼び出し元で保留。"""
    c,b,a = poly
    if a==0:
        if b:
            t = Fraction(-c,b)
            yield t,t,t
        return
    g = gcd(a,b,c)*(1 if a>0 else -1)
    a,b,c = a//g,b//g,c//g
    disc = b*b-4*a*c
    if disc<0:
        return
    root = isqrt(disc)
    for sign in (-1,1):
        if root*root==disc:
            t = Fraction(-b+sign*root,2*a)
            yield t,t,t
        else:
            scale = 1<<112
            k = isqrt(disc*scale*scale)
            lo = Fraction(-b*scale+sign*k-(sign<0),2*a*scale)
            yield (a,b,c,sign),lo,lo+Fraction(1,2*a*scale)


def slide(first,last):
    """形を変えずに平行移動する2面。全分離軸の時間範囲を有理数で交差させる。"""
    points = integers([first,last])
    p = points[:6]
    velocity = [sub(b,a) for a,b in zip(p,points[6:])]
    if len(set(velocity[:3]))>1 or len(set(velocity[3:]))>1:
        return None
    edges = [[sub(t[i],t[i-1]) for i in range(3)] for t in (p[:3],p[3:])]
    a,b = [cross(t[0],t[1]) for t in edges]
    if not any(a) or not any(b):
        return None
    normals = [a,b]+[cross(u,v) for u in edges[0] for v in edges[1]]
    if not any(cross(a,b)):
        normals.extend(cross(a,u) for group in edges for u in group)
    move = sub(velocity[3],velocity[0])
    lo,hi = Fraction(0),Fraction(1)
    for n in normals:
        if not any(n):
            continue
        values = [dot(v,n) for v in p]
        left = min(values[:3])-max(values[3:])
        right = max(values[:3])-min(values[3:])
        speed = dot(move,n)
        if speed:
            t,u = sorted([Fraction(left,speed),Fraction(right,speed)])
            lo,hi = max(lo,t),min(hi,u)
        elif not left<=0<=right:
            return dict(kind="separate")
        if lo>hi:
            return dict(kind="separate")
    def at(t):
        return _relation([tuple(n*t.denominator+v*t.numerator for n,v in zip(x,u))
                          for x,u in zip(p,velocity)])
    return dict(kind="instant" if lo==hi else "interval",range=[float(lo),float(hi)],
                fractions=[str(lo),str(hi)],states=[at(lo),at((lo+hi)/2),at(hi)])


def planar(first,last):
    """固定平面内の直線運動。全辺に対する相手の各頂点の向きを追う。"""
    x,y = np.asarray(integers([first,last]),dtype=object).reshape(2,6,3)
    normal = cross(x[1]-x[0],x[2]-x[0])
    if not any(normal) or any(dot(normal,p-x[0]) for p in (*x,*y)):
        return None
    axes = [k for k in range(3) if k!=np.argmax(np.abs(normal))]
    x,y = x[:,axes],y[:,axes]
    v = y-x
    def det(p,q):
        return p[0]*q[1]-p[1]*q[0]
    def area(i,j,k):
        a,b = x[j]-x[i],x[k]-x[i]
        u,w = v[j]-v[i],v[k]-v[i]
        return det(a,b),det(a,w)+det(u,b),det(u,w)
    tests = []
    for i,j in ((0,3),(3,0)):
        tests.append(area(i,i+1,i+2))
        for e in range(3):
            tests.extend(area(i+e,i+(e+1)%3,j+k) for k in range(3))
    times = {Fraction(t):[Fraction(t),Fraction(t),set()] for t in (0,1)}
    for index,poly in enumerate(tests):
        for key,lo,hi in roots(poly):
            if hi<0 or lo>1:
                continue
            times.setdefault(key,[lo,hi,set()])[2].add(index)
    cuts = sorted(times.values(),key=lambda item:item[0])
    if any(a[1]>=b[0] for a,b in zip(cuts,cuts[1:])):
        return dict(reason="根の順序が未確定")
    def at(t,zero=()):
        m,n = t.numerator,t.denominator
        values = [0 if i in zero else a*m*m+b*m*n+c*n*n for i,(c,b,a) in enumerate(tests)]
        if not values[0] or not values[10]:
            return "degenerate"
        touch = False
        for offset in (0,10):
            for i in range(offset+1,offset+10,3):
                best = max(values[offset]*s for s in values[i:i+3])
                if best<0:
                    return "separate"
                touch |= best==0
        return "touch" if touch else "overlap"
    # 根の寄与だけを厳密に0とし、ほかの式は分離区間の中で符号を調べる。
    labels = [at((l+r)/2,zero) for l,r,zero in cuts]
    spans = [at((a[1]+b[0])/2) for a,b in zip(cuts,cuts[1:])]
    take = [0]+[i for i in range(1,len(spans)) if not spans[i-1]==labels[i]==spans[i]]+[len(spans)]
    t = [float((l+r)/2) for l,r,_ in cuts]
    if any(t[i]>=t[j] for i,j in zip(take,take[1:])):
        return dict(reason="出力時刻の精度を超えた")
    return dict(instants=[[t[i],labels[i]] for i in take],
                spans=[[t[i],t[j],spans[i]] for i,j in zip(take,take[1:])])
