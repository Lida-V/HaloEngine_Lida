# Copyright (c) 2026 Lida
"""力の式。全部の時刻の姿勢（節の世界の回転 R と骨盤の場所 p）から、各関節が出している力を求め、姿勢で微分した傾きも返す。

進め方は、回転を行列のまま差分する離散の式（Moser と Veselov 1991 の形。質点の集まりを1コマずつ差分したのと同じ）：
  重心     m (c⁺ − 2c + c⁻)/h²
  回る勢い M(½) = vee(A − Aᵀ)/h、 A = R⁺ Jd Rᵀ、 Jd = ½tr(J)1 − J。勢いの変化は (M(½) − M(−½))/h
この形は、外から力が無いとき、全身の回転の勢いを丸めの誤差まで保つ。式が回転の積だけなので、傾きも近似なしで書ける。
変数は、コマごとに [節の回転の小さな動き 3n（世界の向き）, 骨盤の場所 3]。"""
import numpy as np

from .skeleton import G, places, skew

UPWARD = np.array([0, 0, G])
I3 = np.eye(3)


def spin(s, R, h):
    """コマの間の回転の勢い (F-1,n,3) と、その元の A"""
    A = R[1:]@s.half@np.swapaxes(R[:-1], -1, -2)
    return np.stack([A[..., 2, 1]-A[..., 1, 2], A[..., 0, 2]-A[..., 2, 0], A[..., 1, 0]-A[..., 0, 1]], -1)/h, A


def momentum(s, R, p, h):
    """全身の回転の勢い（全体の重心まわり、コマの間）と、重心"""
    x, r, c = places(s, R, p)
    L, _ = spin(s, R, h)
    w = s.m/s.mass
    g = np.einsum("n,fni->fi", w, c)
    v = (c[1:]-c[:-1])/h
    vg = (g[1:]-g[:-1])/h
    mid, gm = .5*(c[1:]+c[:-1]), .5*(g[1:]+g[:-1])
    return L.sum(1)+np.einsum("n,fni->fi", s.m, np.cross(mid-gm[:, None], v-vg[:, None])), g


class State:
    """姿勢ひとそろいの、場所・力・傾き"""
    def __init__(st, s, R, p, h, want=True):
        F, n = R.shape[:2]
        st.s, st.R, st.p, st.h, st.F = s, R, p, h, F
        st.x, st.r, st.c = places(s, R, p)
        a = np.zeros((F, n, 3))
        a[1:-1] = (st.c[2:]-2*st.c[1:-1]+st.c[:-2])/h**2
        M, A = spin(s, R, h)
        dM = np.zeros((F, n, 3))
        dM[1:-1] = (M[1:]-M[:-1])/h
        st.spin = M
        st.load = s.m[:, None]*(a+UPWARD)                       # 節を動かすのに要る力
        T = s.path.T.astype(float)                              # [関節, 節]
        st.force = np.einsum("jn,fni->fji", T, st.load)         # 関節より先を動かす力
        arm = np.einsum("jn,fni->fji", T, np.cross(st.c, st.load)+dM)
        st.tau = arm-np.cross(st.x, st.force)                   # 関節より先を回す力（世界の向き、関節まわり）
        if want:
            st._slopes(A, T)

    def _slopes(st, A, T):
        s, F, n, h = st.s, st.F, st.s.n, st.h
        nv = 3*n+3
        X = np.zeros((F, n, 3, nv))                             # 付け根の場所の傾き
        X[..., 3*n:] = I3
        for k in range(1, n):
            q = s.up[k]
            X[:, k] = X[:, q]
            X[:, k, :, 3*q:3*q+3] -= skew(st.R[:, q]@s.off[k])
        C = X.copy()
        for k in range(n):
            C[:, k, :, 3*k:3*k+3] -= skew(st.r[:, k])
        st.X, st.C = X, C
        mC = s.m[:, None, None]*C/h**2                          # 加速を通した傾き
        Kc = skew(st.c)
        up, dn = np.r_[np.arange(1, F), F-1], np.r_[0, np.arange(F-1)]
        flat = lambda V: np.einsum("jn,fnab->fjab", T, V, optimize=True)
        D = []                                                  # [前, 今, 次] × (F,n,3,nv)
        Kx = skew(st.x)
        trA = np.trace(A, axis1=-2, axis2=-1)[..., None, None]*I3
        fwd, back = (trA-A)/h**2, (trA-np.swapaxes(A, -1, -2))/h**2      # M(½) を 次・今 の回転で微分した形。back は符号が逆
        for who, g in ((dn, 1.), (None, -2.), (up, 1.)):
            V = mC if who is None else mC[who]
            W = Kc@V*g
            d = np.arange(n)
            blk = np.zeros((F, n, 3, 3))
            if who is dn:
                blk[1:-1] = back[:-1]
            elif who is up:
                blk[1:-1] = fwd[1:]
            else:
                blk[1:-1] = -back[1:]-fwd[:-1]
            W = W.reshape(F, n, 3, nv)
            for k in d:
                W[:, k, :, 3*k:3*k+3] += blk[:, k]
            if who is None:
                W -= skew(st.load)@C                             # 腕が動く分
            S = flat(V)*g
            Q = flat(W)-Kx@S
            if who is None:
                Q += skew(st.force)@X
            S[[0, -1]] = 0
            Q[[0, -1]] = 0
            D.append((S, Q))
        st.slope = D

    # ---- 付いた点
    def points(st, seg, local):
        """節に付いた点の場所 (F,P,3)"""
        return st.x[:, seg]+np.einsum("fpij,...pj->fpi", st.R[:, seg], local) if np.ndim(local) == 2 else st.x[:, seg]+np.einsum("fpij,fpj->fpi", st.R[:, seg], local)

    def point_slopes(st, seg, y):
        """点の場所の傾き (F,P,3,nv)"""
        Y = st.X[:, seg].copy()
        for q, k in enumerate(seg):
            Y[:, q, :, 3*k:3*k+3] -= skew(y[:, q]-st.x[:, k])
        return Y
