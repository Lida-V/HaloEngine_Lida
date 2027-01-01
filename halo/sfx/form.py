# Copyright (c) 2026 Lida
"""3Dモデルの形と材質 → 響き（固有振動）。音のファイルは持たない。

    body = study([(V, T, "鋼")])          V は m。部品ごとに材質を変えられる
    body.strike([.2, 0, .4])              その場所をたたいたときの、振動ごとの振れ

形を測って、3つの解き方から選ぶ：
    棒　剣・槍・杖　　輪切りの断面（面積・曲げの固さ・ねじれの固さ）を測り、太さの変わる梁として解く
    板　盾・扉・皿　　表と裏の間の面と、場所ごとの厚みを測り、曲がった薄い殻として解く
    器　箱・兜・壺　　外側の面を、厚みのある薄い殻として解く。中の空気の響きも持つ
どれにも当てはまらない塊は、同じ大きさの角材とみなす。

殻は三角形の要素（曲げは DKT、面の中は一定ひずみ）。板の要素で楽器の胴を解いた「魔法のオルゴール」「魔法のバイオリン」と
同じ考え方を、3Dモデルの三角の面へ直接使える形にした物。塊を四面体で解く halo/acoustics/elastic.py とは役割が違う。
"""
from dataclasses import dataclass, field
from functools import lru_cache
import math
import numpy as np
import scipy.sparse as sp
from scipy.linalg import eigh
from scipy.sparse.linalg import eigsh
from .common import C, MATERIALS, RHO
from .lasting import RUBBED

NU, TOP = .3, 15000.
KINDS = ("棒", "板", "器", "塊")


@dataclass
class Body:
    kind: str
    hz: np.ndarray
    P: np.ndarray                    # 測る点 (N,3) m
    phi: np.ndarray                  # 点ごとの振れ (振動, N, 3)。全体の重さで割った形にそろえてある
    normal: np.ndarray               # たたく向きの目安 (N,3)
    area: np.ndarray                 # 点が受け持つ、音を出す面 m²
    mass: float
    thick: float
    material: str
    air: list = field(default_factory=list)      # 中の空気の響き [(Hz, 減り, 強さ)]
    size: tuple = ()

    def strike(self, at, way=None, hold=1.):
        """その場所を way の向きへたたく → halo.sfx.solid の打ち合いへ渡す値"""
        i = place(self, at)
        n = self.normal[i] if way is None else np.asarray(way, float)
        n = n/max(np.linalg.norm(n), 1e-9)
        rate, sigma = fading(self.hz, self.material, self.thick, math.sqrt(self.area.sum()), hold, .5 if self.kind == "器" else 1.)
        flat = np.einsum("mnk,nk->mn", self.phi, self.normal)
        spread = (flat**2)@self.area                                   # 振れの2乗を面で足した物
        return dict(hz=self.hz, rate=rate, shape=self.phi[:, i]@n, loud=RHO*C*np.sqrt(spread*sigma/(2*np.pi)), mass=self.mass, air=self.air)

    def report(self):
        return dict(kind=self.kind, mass_kg=round(self.mass, 3), thick_mm=round(self.thick*1000, 2), size_m=[round(float(v), 3) for v in self.size], hz=[round(float(h), 1) for h in self.hz[:8]],
                    modes=len(self.hz), air_hz=[round(h) for h, _, _ in self.air], material=self.material)


def place(body, at):
    lo, hi = body.P.min(0), body.P.max(0)
    if np.ndim(at) == 0:
        k = int(np.argmax(hi-lo))
        q = (lo+hi)/2
        q[k] = lo[k]+float(at)*(hi[k]-lo[k])
    else:
        q = np.asarray(at, float)
    return int(np.argmin(((body.P-q)**2).sum(1)))


def fading(hz, material, thick, across, hold, sides=1.):
    """振動ごとの減り（1秒あたり）と、空気への出やすさ。器は外側の面からだけ逃げるので sides は半分"""
    E, rho, eta, _ = MATERIALS[material]
    c = math.sqrt(E/rho)
    ka = 2*np.pi*hz/C*across/2
    sigma = ka**2/(1+ka**2)/(1+(C**2/(1.8*thick*c)/hz)**2)
    heat = 0.
    if material in RUBBED:
        _, _, _, al, cp, D = RUBBED[material]
        wt = 2*np.pi*hz*thick**2/(np.pi**2*D)
        heat = E*al**2*293/cp*wt/(1+wt**2)
    return np.pi*hz*(eta+heat)+sides*RHO*C*sigma/(rho*thick)+hold*38/(1+(hz/500)**2)+1.2, sigma


# ---- 棒：輪切りを測って梁にする
def slices(V, T, x):
    """x 軸に直角な面で切った断面 → 面積、中心 (y,z)、中心まわりの2次モーメント [[yy,yz],[yz,zz]]。
    切り口の線を、向きどおりに足すだけで求まる（グリーンの定理。線をつなぐ必要が無い）"""
    out = np.zeros((len(x), 6))
    tri = V[T]
    lo, hi = tri[:, :, 0].min(1), tri[:, :, 0].max(1)
    for i, h in enumerate(x):
        t = tri[(lo < h) & (hi > h)]
        if not len(t):
            continue
        d = t[:, :, 0]-h
        ends = []
        for a in range(3):
            b = (a+1) % 3
            cut = d[:, a]*d[:, b] < 0
            s = np.where(cut, d[:, a]/np.where(cut, d[:, a]-d[:, b], 1), 0)
            ends.append((cut, d[:, a] > 0, t[:, a, 1:]+s[:, None]*(t[:, b, 1:]-t[:, a, 1:])))
        p, q = np.zeros((len(t), 2)), np.zeros((len(t), 2))
        for cut, down, at in ends:                                     # 上から下へ抜ける辺を始まり、下から上を終わりにする
            p[cut & down], q[cut & ~down] = at[cut & down], at[cut & ~down]
        w = (p[:, 0]*q[:, 1]-q[:, 0]*p[:, 1])/2
        out[i] = [w.sum(), (w*(p+q)[:, 0]).sum()/3, (w*(p+q)[:, 1]).sum()/3, (w*(p[:, 0]**2+p[:, 0]*q[:, 0]+q[:, 0]**2)).sum()/6,
                  (w*(2*p[:, 0]*p[:, 1]+p[:, 0]*q[:, 1]+q[:, 0]*p[:, 1]+2*q[:, 0]*q[:, 1])).sum()/12, (w*(p[:, 1]**2+p[:, 1]*q[:, 1]+q[:, 1]**2)).sum()/6]
    return out*np.where(out[:, :1] < 0, -1, 1)


def beam(parts, frame, kg=None, count=60):
    axis, mid = frame
    local = [((V-mid)@axis.T, T, m) for V, T, m in parts]
    lo, hi = min(V[:, 0].min() for V, _, _ in local), max(V[:, 0].max() for V, _, _ in local)
    L, n = hi-lo, count
    x = lo+(np.arange(n)+.5)*L/n
    rows = [(slices(V, T, x), *MATERIALS[m][:2]) for V, T, m in local]
    A = sum(s[:, 0] for s, _, _ in rows)
    good = A > 1e-9
    if good.sum() < n*.6:
        raise ValueError("断面を測れません。閉じた形の部品を parts で選ぶか、中が空の形なら kind を「器」にして wall（壁の厚み m）を書いてください")
    EA = np.maximum(sum(E*s[:, 0] for s, E, _ in rows), 1e-9)
    cy, cz = (sum(E*s[:, k] for s, E, _ in rows)/EA for k in (1, 2))
    fill = lambda v: np.interp(x, x[good], v[good])
    cy, cz = fill(cy), fill(cz)
    I = [fill(sum(E*(s[:, k]-a*s[:, i]-b*s[:, j]+a*b*s[:, 0]) for s, E, _ in rows)) for k, a, i, b, j in ((3, cy, 1, cy, 1), (4, cy, 2, cz, 1), (5, cz, 2, cz, 2))]
    rho = fill(sum(r*s[:, 0] for s, _, r in rows))
    yy, yz, zz = I
    if kg:                                                             # 決めた重さになるよう、断面を同じ形のまま細くする
        r = kg/(rho.sum()*L/n)
        yy, yz, zz, rho, EA = yy*r*r, yz*r*r, zz*r*r, rho*r, EA*r
    half, off = (yy+zz)/2, np.sqrt(((yy-zz)/2)**2+yz**2)
    small, big = np.maximum(half-off, 1e-6*half), half+off
    h = L/n
    # 曲げ：1つの節に (y, y′, z, z′)
    k = np.array([[12, 6*h, -12, 6*h], [6*h, 4*h*h, -6*h, 2*h*h], [-12, -6*h, 12, -6*h], [6*h, 2*h*h, -6*h, 4*h*h]])/h**3
    m = np.array([[156, 22*h, 54, -13*h], [22*h, 4*h*h, 13*h, -3*h*h], [54, 13*h, 156, -22*h], [-13*h, -3*h*h, -22*h, 4*h*h]])*h/420
    K, M = np.zeros((4*(n+1),)*2), np.zeros((4*(n+1),)*2)
    for e in range(n):
        a = 4*e+np.array([0, 1, 4, 5])
        b = a+2
        K[np.ix_(a, a)] += yy[e]*k
        K[np.ix_(b, b)] += zz[e]*k
        K[np.ix_(a, b)] += yz[e]*k
        K[np.ix_(b, a)] += yz[e]*k
        M[np.ix_(a, a)] += rho[e]*m
        M[np.ix_(b, b)] += rho[e]*m
    w, v = eigh(K, M)
    hz = np.sqrt(np.maximum(w, 0))/(2*np.pi)
    keep = (hz > 8) & (hz < TOP) & (np.arange(len(hz)) >= 4)
    keep[np.flatnonzero(keep)[70:]] = False
    hz, v = hz[keep], v[:, keep]
    mass = float(rho.sum()*h)
    E1, r1 = MATERIALS[max(parts, key=lambda p: abs(volume(p[0], p[1])))[2]][:2]
    # 薄い断面では 4×小さい方の曲げ（長方形の厳密な値と一致）、丸棒では極2次モーメントになる式
    J = 4*small*big/(small+big)/(2*(1+NU))
    Ip = (small+big)*np.mean(rho)/np.mean(sum(E*s[:, 0] for s, E, _ in rows)[good])
    Kt, Mt = np.zeros((n+1, n+1)), np.zeros((n+1, n+1))
    for e in range(n):
        q = np.ix_([e, e+1], [e, e+1])
        Kt[q] += J[e]/h*np.array([[1, -1], [-1, 1]])
        Mt[q] += Ip[e]*h/6*np.array([[2, 1], [1, 2]])
    wt, vt = eigh(Kt, Mt)
    ht = np.sqrt(np.maximum(wt, 0))/(2*np.pi)
    kt = (ht > 8) & (ht < TOP) & (np.arange(len(ht)) >= 1)
    kt[np.flatnonzero(kt)[25:]] = False
    # 点：節の線の上と、幅の両端
    X = lo+np.arange(n+1)*h
    at = lambda q: np.interp(X, x, q)
    turn = .5*np.arctan2(2*at(yz), at(yy)-at(zz))                      # 幅の広い向き
    wide = np.stack([np.cos(turn), np.sin(turn)], 1)
    for i in range(1, len(wide)):
        if wide[i]@wide[i-1] < 0:
            wide[i] *= -1
    flat = np.stack([-wide[:, 1], wide[:, 0]], 1)
    reach = np.sqrt(12*at(big)/at(fill(EA))) / 2                          # 幅の半分
    core = np.c_[X, at(cy), at(cz)]
    P, phi, nrm, area = [], [], [], []
    root = math.sqrt(mass)
    for side in (0, 1, -1):
        off3 = np.c_[np.zeros(n+1), wide*(side*reach*.95)[:, None]]
        P.append(core+off3)
        bend = np.stack([np.zeros((len(hz), n+1)), v[0::4].T, v[2::4].T], 2)*root
        tors = np.stack([np.zeros((int(kt.sum()), n+1)), -off3[:, 2]*vt[:, kt].T, off3[:, 1]*vt[:, kt].T], 2)*root
        phi.append(np.concatenate([bend, tors]))
        nrm.append(np.c_[np.zeros(n+1), .8*flat+.6*wide])              # 刃は、縁へ斜めに当たる
        area.append(2*reach*h*(1/3)*np.ones(n+1))
    order = np.argsort(np.r_[hz, ht[kt]])
    P, phi, nrm = np.concatenate(P), np.concatenate(phi, 1)[order], np.concatenate(nrm)
    back = lambda q: q@axis
    thick = float(np.median(np.sqrt(12*small/EA)))
    return np.r_[hz, ht[kt]][order], back(P)+mid, back(phi), back(nrm), np.concatenate(area), mass, thick


def profile(parts, line=None, side=None, count=24, kg=None):
    """長い物の断面 → 風切りに渡す形 dict(at 割合, wide 幅, thick 厚み m, length)。
    line=(根元, 先) を書けばその区間を、書かなければ形のいちばん長い向きの全体を測る。side は幅の向きの目安。
    kg は、その区間の重さ。見た目を太く作った武器は、その重さになる薄さとみなす"""
    parts = [(np.asarray(V, float), np.asarray(T, np.int64), m) for V, T, m in parts]
    n = np.cumsum([0]+[len(V) for V, _, _ in parts])
    V, T = np.concatenate([p[0] for p in parts]), np.concatenate([p[1]+k for p, k in zip(parts, n)])
    if line is None:
        axes, mid, _, _ = frame(V, T)
        q = (V-mid)@axes[0]
        line = mid+axes[0]*q.min(), mid+axes[0]*q.max()
    a, b = (np.asarray(v, float) for v in line)
    L = float(np.linalg.norm(b-a))
    x = (b-a)/L
    y = np.asarray(side, float) if side is not None else np.eye(3)[int(np.argmin(np.abs(x)))]
    y = y-x*(y@x)
    y /= np.linalg.norm(y)
    q = (V-a)@np.stack([x, y, np.cross(x, y)]).T
    at = (np.arange(count)+.5)/count
    wide, thick, turn = np.zeros(count), np.zeros(count), np.zeros((count, 2))
    p = q[T]
    lo, hi = p[:, :, 0].min(1), p[:, :, 0].max(1)
    for i, h in enumerate(at*L):                                       # 切り口の点の広がりで測るので、閉じていないモデルでもよい
        t = p[(lo < h) & (hi > h)]
        cut = []
        for j in range(3):
            u, w = t[:, j], t[:, (j+1) % 3]
            m = (u[:, 0]-h)*(w[:, 0]-h) < 0
            s = ((h-u[m, 0])/(w[m, 0]-u[m, 0]))[:, None]
            cut.append(u[m, 1:]+s*(w[m, 1:]-u[m, 1:]))
        c = np.concatenate(cut) if cut else np.zeros((0, 2))
        if len(c) < 3:
            continue
        g = np.radians(np.arange(0, 180, 3))
        way = np.stack([np.cos(g), np.sin(g)], 1)
        span = np.ptp(c@way.T, axis=0)
        k = int(np.argmin(span))                                       # いちばん薄く見える向きが、厚みの向き
        thick[i], wide[i] = span[k], span[(k+30) % 60]
        turn[i] = way[(k+30) % 60]
    good = wide > 1e-5
    if good.sum() < count/2:
        raise ValueError("長い物として断面を測れません。parts で刃や棒の部品だけを選んでください")
    f = lambda v: np.interp(at, at[good], v[good])
    slim = 1.
    if kg:                                                             # 刃の断面は、囲む長方形の6割ほどを埋める
        rho = MATERIALS[max(parts, key=lambda p: len(p[1]))[2]][1]
        slim = min(1., kg/(rho*.6*float((f(wide)*f(thick)).mean())*L))
    d = turn[good]*np.sign(turn[good]@turn[good][np.argmax(wide[good])])[:, None]
    d = (d*wide[good, None]).sum(0)
    d /= max(np.linalg.norm(d), 1e-9)
    return dict(at=at, wide=f(wide), thick=np.maximum(f(thick)*slim, .0006), length=L, flat=np.array([0., -d[1], d[0]])@np.stack([x, y, np.cross(x, y)]))


# ---- 殻
def shell(V, T, h, material, most=64):
    """三角の面 → 固有振動。V は m、h は面ごとの厚み。節ごとに位置3・回転3"""
    E, rho = MATERIALS[material][:2]
    p = V[T]
    ex = p[:, 1]-p[:, 0]
    nz = np.cross(ex, p[:, 2]-p[:, 0])
    A = np.linalg.norm(nz, axis=1)/2
    ex /= np.linalg.norm(ex, axis=1)[:, None]
    nz /= 2*A[:, None]
    R = np.stack([ex, np.cross(nz, ex), nz], 1)                        # 世界 → 面の座標
    q = np.einsum("eij,ekj->eki", R, p-p[:, :1])[:, :, :2]
    x, y = q[:, :, 0], q[:, :, 1]
    n = len(T)
    G = np.stack([np.stack([y[:, 1]-y[:, 2], y[:, 2]-y[:, 0], y[:, 0]-y[:, 1]], 1), np.stack([x[:, 2]-x[:, 1], x[:, 0]-x[:, 2], x[:, 1]-x[:, 0]], 1)], 1)/(2*A)[:, None, None]
    Q = E/(1-NU**2)*np.array([[1, NU, 0], [NU, 1, 0], [0, 0, (1-NU)/2]])
    K = np.zeros((n, 18, 18))
    B = np.zeros((n, 3, 18))                                           # 面の中：u=0, v=1, w=2, θx=3, θy=4, θz=5
    for i in range(3):
        B[:, 0, 6*i] = B[:, 2, 6*i+1] = G[:, 0, i]
        B[:, 1, 6*i+1] = B[:, 2, 6*i] = G[:, 1, i]
    K += np.einsum("eai,ab,ebj->eij", B, Q, B)*(A*h)[:, None, None]
    # 曲げ：傾き β を2次の形で持ち、辺の中点は「面が折れずに曲がる」条件で消す（DKT）
    at = np.zeros((n, 6, 2, 18))
    for i in range(3):
        at[:, i, 0, 6*i+4] = 1                                         # βx = θy、βy = −θx
        at[:, i, 1, 6*i+3] = -1
    for k, (i, j) in enumerate(((0, 1), (1, 2), (2, 0))):
        d = q[:, j]-q[:, i]
        l = np.linalg.norm(d, axis=1)
        s = d/l[:, None]
        t = np.stack([-s[:, 1], s[:, 0]], 1)
        both = at[:, i]+at[:, j]
        along = -.25*np.einsum("ea,eai->ei", s, both)
        along[:, 6*i+2] += 1.5/l
        along[:, 6*j+2] -= 1.5/l
        cross = .5*np.einsum("ea,eai->ei", t, both)
        at[:, 3+k] = s[:, :, None]*along[:, None]+t[:, :, None]*cross[:, None]
    for g in ((.5, .5, 0), (0, .5, .5), (.5, 0, .5)):                  # 辺の中点での積分（2次まで厳密）
        dN = np.zeros((n, 2, 6))
        for i in range(3):
            dN[:, :, i] = (4*g[i]-1)*G[:, :, i]
        for k, (i, j) in enumerate(((0, 1), (1, 2), (2, 0))):
            dN[:, :, 3+k] = 4*(g[i]*G[:, :, j]+g[j]*G[:, :, i])
        d = np.einsum("eak,ekbi->eabi", dN, at)
        B = np.stack([d[:, 0, 0], d[:, 1, 1], d[:, 1, 0]+d[:, 0, 1]], 1)
        K += np.einsum("eai,ab,ebj->eij", B, Q, B)*(A*h**3/36)[:, None, None]
    for i in range(3):                                                 # 面に垂直な軸の回転は、ほかの2つの節との差だけを軽く押さえる
        for j in range(3):
            K[:, 6*i+5, 6*j+5] += E*h**3*A/A.mean()*1e-3*(1 if i == j else -.5)
    W = np.zeros((n, 18, 18))
    for i in range(6):
        W[:, 3*i:3*i+3, 3*i:3*i+3] = R
    K = np.einsum("eki,ekl,elj->eij", W, K, W)
    dof = (6*T[:, :, None]+np.arange(6)).reshape(n, 18)
    N = 6*len(V)
    K = sp.csc_matrix((K.ravel(), (np.repeat(dof, 18, 1).ravel(), np.tile(dof, (1, 18)).ravel())), shape=(N, N))
    m = np.zeros(N)
    for i in range(3):
        for a in range(3):
            np.add.at(m, dof[:, 6*i+a], rho*h*A/3)
            np.add.at(m, dof[:, 6*i+3+a], rho*h*A/3*(h**2/12+A*.02))
    D = sp.diags(1/np.sqrt(m))
    S = D@K@D
    S = (S+S.T)/2
    want = min(most+6, N-2)
    w, v = eigsh(S, k=want, sigma=-(2*np.pi*15)**2, which="LM", v0=np.random.default_rng(1).normal(size=N))   # 出発点を決めて、毎回同じ答えにする
    hz = np.sqrt(np.maximum(w, 0))/(2*np.pi)
    o = np.argsort(hz)
    hz, v = hz[o], (D@v[:, o])
    keep = (hz > 8) & (hz < TOP)
    phi = v.reshape(len(V), 6, -1)[:, :3, keep].transpose(2, 0, 1)
    nrm, area = np.zeros_like(V), np.zeros(len(V))
    for i in range(3):
        np.add.at(nrm, T[:, i], nz*A[:, None])
        np.add.at(area, T[:, i], A/3)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1), 1e-12)[:, None]
    mass = float((rho*h*A).sum())
    return hz[keep], phi*math.sqrt(mass), nrm, area, mass


def weld(V, T, h=1e-5, thin=1e-7):
    """近い点（h の升ごと）をまとめる。つぶれた面と、同じ面の重なりは外す"""
    _, first, inv = np.unique(np.round(V/h).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    n = np.bincount(inv)
    P = np.stack([np.bincount(inv, V[:, k])/n for k in range(3)], 1)
    T = inv[T]
    T = T[(T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2])]
    a = np.linalg.norm(np.cross(P[T[:, 1]]-P[T[:, 0]], P[T[:, 2]]-P[T[:, 0]]), axis=1)
    e = np.maximum.reduce([np.linalg.norm(P[T[:, i]]-P[T[:, i-1]], axis=1) for i in range(3)]) if len(T) else a
    T = T[a > thin*e**2]
    _, k = np.unique(np.sort(T, 1), axis=0, return_index=True)
    T = T[np.sort(k)]
    used, T = np.unique(T, return_inverse=True)
    return P[used], T.reshape(-1, 3)


def even(V, T, h, most=950):
    """面の大きさをそろえる：長い辺を2つに割る。点が多くなりすぎるときは、割り方を粗くする（まとめると、丸い物の対称が崩れる）"""
    V, T = weld(V, T)
    for grow in range(8):
        P, F = split(V, T, h*1.3**grow)
        if len(P) <= most:
            return weld(P, F, 1e-6, .03)
    return weld(*weld(V, T, .62*h), 1e-6, .03)                          # もとから細かいモデルだけ、近い点をまとめる


def split(V, T, h):
    for _ in range(12):
        E = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1)
        U, inv = np.unique(E, axis=0, return_inverse=True)
        long = np.linalg.norm(V[U[:, 0]]-V[U[:, 1]], axis=1) > h
        if not long.any():
            break
        new = np.full(len(U), -1)
        new[long] = len(V)+np.arange(long.sum())
        V = np.concatenate([V, V[U[long]].mean(1)])
        mid = new[inv.ravel()].reshape(3, -1).T
        out = []
        for (a, b, c), (ab, bc, ca) in zip(T.tolist(), mid.tolist()):
            for _ in range(2):                                         # 割る辺の並びを、3通りの基本の形へ回す
                if (ab < 0 and (bc >= 0 or ca >= 0)) or (ab >= 0 and bc < 0 <= ca):
                    a, b, c, ab, bc, ca = b, c, a, bc, ca, ab
            if ab < 0:
                out.append((a, b, c))
            elif bc < 0:
                out += [(a, ab, c), (ab, b, c)]
            elif ca < 0:
                out += [(ab, b, bc), (a, ab, bc), (a, bc, c)]
            else:
                out += [(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)]
        T = np.array(out)
    return V, T


# ---- 形を測る
def volume(V, T):
    p = V[T]
    return float(np.einsum("ij,ij->", p[:, 0], np.cross(p[:, 1], p[:, 2]))/6)


def frame(V, T):
    """面の広がりの向き（長い順）と中心、それぞれの向きの広がり"""
    p = V[T]
    a = np.linalg.norm(np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0]), axis=1)/2
    c = p.mean(1)
    mid = (c*a[:, None]).sum(0)/a.sum()
    M = sum(np.einsum("e,ei,ej->ij", a/12*(9 if q is c else 1), q-mid, q-mid) for q in (c, p[:, 0], p[:, 1], p[:, 2]))/a.sum()
    w, v = np.linalg.eigh(M)
    v = v[:, ::-1].T
    if np.linalg.det(v) < 0:
        v[2] *= -1
    return v, mid, np.sqrt(np.maximum(w[::-1], 0)), a.sum()


def sheet(V, T, axes, mid, count=28):
    """薄い板を、広い面に直角な光線で測る → 表と裏の間の面と、厚み。1本の光線が板を2回以上抜けるなら None"""
    from ..core.geom import Tree
    q = (V-mid)@axes.T
    tree = Tree(q, T)
    lo, hi = q.min(0), q.max(0)
    step = max(hi[0]-lo[0], hi[1]-lo[1])/count
    nx, ny = (max(3, int(math.ceil((hi[k]-lo[k])/step))) for k in (0, 1))
    gx, gy = (lo[k]+(np.arange(n+1))*(hi[k]-lo[k])/n for k, n in ((0, nx), (1, ny)))
    pull = lambda g: np.clip(g, g[0]+1e-4*(g[-1]-g[0])+1e-6, g[-1]-1e-4*(g[-1]-g[0])-1e-6)
    X, Y = np.meshgrid(pull(gx), pull(gy), indexing="ij")
    n = X.size
    up = np.c_[X.ravel(), Y.ravel(), np.full(n, lo[2]-1.)]+[1.3e-7, 2.1e-7, 0]
    down = up.copy()
    down[:, 2] = hi[2]+1.
    a = tree.ray(up, np.tile([0., 0., 1.], (n, 1)))
    b = tree.ray(down, np.tile([0., 0., -1.], (n, 1)))
    a, b = (r[0] if isinstance(r, tuple) else r for r in (a, b))
    far = lambda d: np.where(np.isfinite(d), d, 1e9)
    za, zb = lo[2]-1.+far(np.asarray(a, float)), hi[2]+1.-far(np.asarray(b, float))
    hit = (za < hi[2]+.5) & (zb > lo[2]-.5) & (zb-za > 1e-6)
    return dict(P=np.c_[gx.repeat(ny+1), np.tile(gy, nx+1), np.where(hit, (za+zb)/2, 0)], t=np.where(hit, zb-za, 0), hit=hit, shape=(nx, ny))


def square(V, axes, mid):
    """広い面の中で、囲む長方形がいちばん小さくなる向きへ回す。四角い板を斜めに測ると、縁がぎざぎざになる"""
    q = (V-mid)@axes[:2].T
    a = np.linspace(0, np.pi/2, 91)[:-1]
    box = [np.prod(np.ptp(q@np.array([[c, -s], [s, c]]), 0)) for c, s in zip(np.cos(a), np.sin(a))]
    k = int(np.argmin(np.array(box)*(1+1e-6*np.arange(90))))
    k = 0 if box[0] < box[k]*1.002 else k
    for step in (.25, .05, .01):
        t = a[k]+np.radians(np.arange(-4, 5)*step) if step == .25 else best+np.radians(np.arange(-5, 6)*step)
        best = min(t, key=lambda w: np.prod(np.ptp(q@np.array([[np.cos(w), -np.sin(w)], [np.sin(w), np.cos(w)]]), 0)))
    c, s = np.cos(best), np.sin(best)
    return np.stack([c*axes[0]+s*axes[1], -s*axes[0]+c*axes[1], axes[2]])


def plate(V, T, material, axes, mid):
    g = sheet(V, T, axes, mid)
    nx, ny = g["shape"]
    i, j = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    a = (i*(ny+1)+j).ravel()
    quad = np.stack([a, a+ny+1, a+ny+2, a+1], 1)
    flip = ((i+j) % 2).ravel() == 1                                    # 対角線を互い違いにして、向きの癖を消す
    F = np.where(flip[:, None], quad[:, [0, 1, 2, 0, 2, 3]], quad[:, [1, 2, 3, 1, 3, 0]]).reshape(-1, 3)
    F = F[g["hit"][F].all(1)]
    P = g["P"]
    p = P[F]
    nz = np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0])
    lean = np.abs(nz[:, 2])/np.maximum(np.linalg.norm(nz, axis=1), 1e-15)
    h = g["t"][F].mean(1)*lean                                         # 傾いた所は、光線が斜めに抜ける
    # 丸い縁では、升に入りきらない分だけ小さく測れる。広さが合うように、わずかに広げる
    t = V[T]
    true = np.abs(np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0])@axes[2]).sum()/4
    P = P*np.r_[np.full(2, math.sqrt(true/(np.abs(nz[:, 2]).sum()/2))), 1.]
    used, F = np.unique(F, return_inverse=True)
    return P[used], F.reshape(-1, 3), h


def outer(V, T):
    """内側の面を外す。面から外へ出した光線が、また自分に当たる面は、中の空洞に面している"""
    from ..core.geom import Tree
    p = V[T]
    n = np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-15)[:, None]
    if volume(V, T) < 0:
        n = -n
    r = Tree(V, T).ray(p.mean(1)+n*1e-5, n)
    d = np.asarray(r[0] if isinstance(r, tuple) else r, float)
    free = ~(np.isfinite(d) & (d < 1e6))
    # 口の開いた器では、天井の内側の面からも外が見える。壁の反対側に外向きの面があれば、内側とみなす
    c = p.mean(1)
    lean = np.einsum("ij,ij->i", n, c-c.mean(0))
    far, back = Tree(V, T).ray(c-n*1e-6, -n)
    pair = np.isfinite(far) & (far < .3*np.ptp(V, 0).min()) & (back >= 0)
    free &= ~(pair & (lean < 0) & free[back] & (lean[back] > 0))
    return T[free] if free.sum() > .25*len(T) else T


def walls(V, T, F, usual, most):
    """外側の面から内へ光線を出し、裏側に当たるまで＝その場所の壁の厚み"""
    from ..core.geom import Tree
    p = V[F]
    n = np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-15)[:, None]
    if volume(V, T) < 0:
        n = -n
    d = np.asarray(Tree(V, T).ray(p.mean(1)-n*1e-6, -n)[0], float)+1e-6
    return np.where(np.isfinite(d) & (d > 1e-4) & (d < most), d, usual)


def cavity(V, T, wall, material):
    """器の中の空気の響き。中の箱の寸法で決まる（それぞれの向きの半波長）。薄く軽い壁ほど、よく抜ける"""
    rho = MATERIALS[material][1]
    box = np.maximum(np.ptp(V, 0)-2*wall, .01)
    out = []
    for n in np.ndindex(4, 4, 4):
        f = C/2*math.sqrt(sum((k/b)**2 for k, b in zip(n, box)))
        if 0 < f < 2500:
            through = min(1., RHO*C/(math.pi*f*rho*wall))
            out.append((f, 14+.035*f, 1.6*through/sum(n)))
    return sorted(out)[:14]


def study(parts, wall=None, kind=None, kg=None):
    """[(V m, T, 材質)] → Body。wall は器の壁の厚み m（書かなければ形から測る）。kind で解き方を指定できる。
    kg を書くと、見た目はそのままで、その重さになる厚みとみなす（飾りで太く作った剣など）"""
    parts = [(np.ascontiguousarray(V, float), np.ascontiguousarray(T, np.int64), m) for V, T, m in parts]
    for V, T, m in parts:
        if m not in MATERIALS:
            raise ValueError(f"材質は {'、'.join(MATERIALS)} から選んでください（{m!r}）")
        if not len(T) or not np.isfinite(V).all():
            raise ValueError("形がありません。面のある3Dモデルを渡してください")
    if kind is not None and kind not in KINDS:
        raise ValueError(f"形の種類は {'、'.join(KINDS)} です")
    key = (tuple((V.tobytes(), T.tobytes(), m) for V, T, m in parts), wall, kind, kg)
    return _study(key)


@lru_cache(maxsize=48)
def _study(key):
    rows, wall, kind, kg = key
    parts = [(np.frombuffer(v).reshape(-1, 3), np.frombuffer(t, np.int64).reshape(-1, 3), m) for v, t, m in rows]
    parts = [(*weld(V, T), m) for V, T, m in parts]
    n = np.cumsum([0]+[len(V) for V, _, _ in parts])
    V, T = np.concatenate([p[0] for p in parts]), np.concatenate([p[1]+k for p, k in zip(parts, n)])
    size = np.ptp(V, 0)
    if not 1e-3 < size.max() < 60:
        raise ValueError(f"大きさが {size.max():.4g} m です。単位（m）を確かめてください")
    main = max(parts, key=lambda p: np.linalg.norm(np.cross(p[0][p[1][:, 1]]-p[0][p[1][:, 0]], p[0][p[1][:, 2]]-p[0][p[1][:, 0]]), axis=1).sum())
    material = main[2]
    axes, mid, spread, area = frame(V, T)
    solid = sum(abs(volume(*p[:2])) for p in parts)
    mean = 2*solid/area                                                # 中まで詰まった薄い物なら、これが厚みになる
    g = None
    if kind is None:
        if spread[0] > 3.6*spread[1] and mean > 1e-4:
            kind = "棒"
        elif wall is None and mean > 1e-4:
            q = (V-mid)@axes.T
            g = sheet(V, T, axes, mid)
            full = g["t"][g["hit"]]
            cell = np.ptp(q[:, 0])*np.ptp(q[:, 1])/len(g["hit"])
            # 光線で測った厚みの合計が体積と合えば、板（中に空洞が無い）
            kind = "板" if len(full) and abs(full.sum()*cell/solid-1) < .25 and np.percentile(full, 95) < .25*min(np.ptp(q[:, 0]), np.ptp(q[:, 1])) else "器" if mean < .12*size.min() or solid < .5*np.prod(np.ptp(q, 0)) else "塊"
        else:
            kind = "器"
    air = []
    if kind == "棒":
        hz, P, phi, nrm, ar, mass, thick = beam(parts, (axes, mid), kg)
    elif kind == "塊":
        from .solid import bar
        L, w, h = np.sort(size)[::-1]
        got = bar(material, L, w, max(h, 1e-3), .5, 0.)
        at = np.linspace(.02, .98, 41)
        b = [bar(material, L, w, max(h, 1e-3), a, 0.)["shape"] for a in at]
        hz, k = got["hz"], int(np.argmax(size))
        if not len(hz):                                                # 小さく固い塊は、縮み伸びの1つだけ
            hz = np.array([min(TOP, math.sqrt(MATERIALS[material][0]/MATERIALS[material][1])/(2*L))])
            b = [np.array([math.cos(math.pi*a)]) for a in at]
        P = np.tile(V.min(0)+size/2, (41, 1))
        P[:, k] = V[:, k].min()+at*size[k]
        way = np.eye(3)[int(np.argmin(size))]
        phi = np.stack(b, 1)[:, :, None]*way
        nrm, ar, mass, thick = np.tile(way, (41, 1)), np.full(41, L*w/41), solid*MATERIALS[material][1], float(h)
    else:
        if kind == "板":
            axes = square(V, axes, mid)
            P, F, h = plate(V, T, material, axes, mid)
            if len(F) < 8:
                raise ValueError("板として測れません。kind を「器」にして wall（壁の厚み）を書いてください")
        else:
            F = outer(V, T)
            thick = wall or min(mean if mean > 1e-4 else .002, .2*size.min())
            tall = None if wall else walls(V, T, F, thick, .3*size.min())
            a = np.linalg.norm(np.cross(V[F[:, 1]]-V[F[:, 0]], V[F[:, 2]]-V[F[:, 0]]), axis=1).sum()/2
            W, G = V, F
            P, F = even(V, F, 2.*math.sqrt(a/650))
            h = np.full(len(F), thick)
            if tall is not None:                                       # 場所ごとの壁の厚み
                from ..core.geom import Tree
                h = tall[np.asarray(Tree(W, G).near(P[F].mean(1))[1])]
            air = cavity(V, T, thick, material)
        if kg:
            p = P[F]
            h = h*kg/(MATERIALS[material][1]*float((np.linalg.norm(np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0]), axis=1)/2*h).sum()))
        hz, phi, nrm, ar, mass = shell(P, F, np.maximum(h, 2e-4), material)
        thick = float(np.median(h))
        if kind == "板":
            P, phi, nrm = P@axes+mid, phi@axes, nrm@axes
    return Body(kind, hz, P, phi, nrm, ar, float(mass), thick, material, air, tuple(size))


# ---- 効果音の設計から使う
GUESS = (("木", "木 柄 握り 板 樽 wood grip handle"), ("ガラス", "硝子 ガラス 窓 glass"), ("水晶", "石 宝石 水晶 結晶 gem crystal"), ("青銅", "金具 鍔 柄頭 鐘 飾り 金 bronze gold guard"), ("石", "岩 石柱 stone rock"))
KEYS = {"model", "parts", "material", "wall", "kind", "kg", "at", "scale"}


def guess(name, default):
    n = name.lower()
    return next((m for m, words in GUESS if any(w in n for w in words.split())), default)


def read(path):
    """3Dモデルのファイル → [(部品名, V m, T, 材質の手がかりになる名前)]。形の手順の JSON か、GLB・VRM"""
    from pathlib import Path
    path = Path(path)
    if path.suffix.lower() not in (".glb", ".vrm"):
        from .. import poly
        return [(p.name, np.asarray(p.V, float), p.T, p.name) for p in poly.build(str(path))]
    from ..core.coords import glb_to_world
    from ..kit.compression import open_glb
    g = open_glb(path)
    nodes, mats = g.j.get("nodes", []), g.j.get("materials", [])
    out, used = [], {}

    def local(n):
        if "matrix" in n:
            return np.array(n["matrix"], float).reshape(4, 4).T
        x, y, z, w = n.get("rotation", (0, 0, 0, 1))
        R = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
        M = np.eye(4)
        M[:3, :3] = R*np.array(n.get("scale", (1, 1, 1)), float)
        M[:3, 3] = n.get("translation", (0, 0, 0))
        return M

    child = {c for n in nodes for c in n.get("children", ())}
    scenes = g.j.get("scenes") or [dict(nodes=[i for i in range(len(nodes)) if i not in child])]
    todo = [(i, np.eye(4), 0) for i in reversed(scenes[g.j.get("scene", 0)].get("nodes", []))]
    while todo:
        i, M, deep = todo.pop()
        n = nodes[i]
        if deep > 200:
            raise ValueError(f"{path.name}: ノードの親子が輪になっています")
        M = M@local(n)
        todo += [(c, M, deep+1) for c in reversed(n.get("children", ()))]       # 書かれた順に並べる
        if "mesh" not in n:
            continue
        mesh = g.j["meshes"][n["mesh"]]
        name = n.get("name") or mesh.get("name") or f"部品{i}"
        W = np.eye(4) if "skin" in n else M                            # 骨で動く形は、ノードの位置を使わない決まり
        for p in mesh["primitives"]:
            if p.get("mode", 4) != 4:
                continue
            V = np.asarray(g.acc(p["attributes"]["POSITION"]), float)
            T = np.asarray(g.acc(p["indices"]) if "indices" in p else np.arange(len(V))).astype(np.int64).reshape(-1, 3)
            if np.linalg.det(W[:3, :3]) < 0:
                T = T[:, ::-1]
            mat = mats[p["material"]].get("name", "") if "material" in p else ""
            k = name if len(mesh["primitives"]) == 1 else f"{name}・{mat or len(out)}"
            used[k] = used.get(k, 0)+1
            out.append((k if used[k] == 1 else f"{k}_{used[k]}", glb_to_world(V@W[:3, :3].T+W[:3, 3]), T, f"{name} {mat}"))
    if not out:
        raise ValueError(f"{path.name}: 三角の面がありません")
    return out


CASE = ("鞘", "さや", "saya", "sheath", "scabbard", "紐", "cord", "房", "tassel")


def pick(q, bare=False):
    """設計 → [(V m, T, 材質)]。部品の選び方・大きさ・材質を当てはめる"""
    parts = read(q["model"])
    want = q.get("parts")
    if want:
        fits = lambda n, p: p == n or p.startswith(n+"・")             # ノードの名前だけなら、その中の材質ごとの部品を全部
        lost = [n for n in want if not any(fits(n, p[0]) for p in parts)]
        if lost:
            raise ValueError(f"parts: {'、'.join(lost)} がありません。あるのは {'、'.join(p[0] for p in parts)}")
        parts = [p for p in parts if any(fits(n, p[0]) for n in want)]
    elif bare:                                                         # 振るときは、鞘と飾り紐を外す
        parts = [p for p in parts if not any(w in p[3].lower() for w in CASE)] or parts
    mat = q.get("material", "鋼")
    of = (lambda n, hint: mat.get(n, guess(hint, "鋼"))) if isinstance(mat, dict) else (lambda n, hint: mat)
    return [(V*q.get("scale", 1.), T, of(n, hint)) for n, V, T, hint in parts]


def load(q):
    """{"model": 形の手順の JSON（assets/models の形）か GLB・VRM, "parts": [部品名], "material": 材質か {部品名: 材質}, "wall" m, "kg", "kind", "scale"} → Body"""
    return study(pick(q), q.get("wall"), q.get("kind"), q.get("kg"))


def settle(q, where):
    """model を持つ物の書き間違いを確かめる"""
    from pathlib import Path
    if set(q)-KEYS:
        raise ValueError(f"{where}: model と一緒に使えるのは {'、'.join(sorted(KEYS))}")
    if not isinstance(q["model"], str) or not Path(q["model"]).is_file():
        raise ValueError(f"{where}.model: ファイルがありません（{q['model']}）")
    m = q.get("material", "鋼")
    for x in (m.values() if isinstance(m, dict) else [m]):
        if x not in MATERIALS:
            raise ValueError(f"{where}.material: {'、'.join(MATERIALS)} から選んでください")
    for k, lo, hi in (("wall", .0003, .3), ("kg", .005, 5000), ("scale", .001, 1000)):
        if k in q and (type(q[k]) not in (int, float) or not lo <= q[k] <= hi):
            raise ValueError(f"{where}.{k}: {lo}〜{hi} の数です")
    if "kind" in q and q["kind"] not in KINDS:
        raise ValueError(f"{where}.kind: {'、'.join(KINDS)}")
    if "parts" in q and (not isinstance(q["parts"], list) or not all(isinstance(n, str) for n in q["parts"])):
        raise ValueError(f"{where}.parts: 部品名の配列です")
    a = q.setdefault("at", .5)
    ok = type(a) in (int, float) and 0 <= a <= 1 or isinstance(a, (list, tuple)) and len(a) == 3 and all(type(v) in (int, float) and math.isfinite(v) for v in a)
    if not ok:
        raise ValueError(f"{where}.at: 長い向きの割合 0〜1 か、場所 [x, y, z] m です")
    return q
