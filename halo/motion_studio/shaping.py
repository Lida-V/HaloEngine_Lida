# Copyright (c) 2026 Lida
"""MP25・26 共通。コマごとの面の移動を、部品の補正キー数本と時間の重みへまとめる。

世界の移動量を、書き出しと同じ4本の重みで休止の移動量へ戻してから、特異値分解で少ない形にする。
人物GLBの表情キーとして出るので、映像と書き出しが同じ形になる。元の部品の頂点・重みは変えない。
"""
import numpy as np
from ..core.coords import m_to_mm

KEEP_MM = .15       # まとめたことで残ってよい差
MOST = 20           # 1カット・1部品のキーの上限
PREFIX = "AFXF_MP25"


def to_rest(sf,M,delta):
    """世界の移動 delta (V,3) → 休止の移動。逆に戻せない点（重みが無い・つぶれた行列）は 0 にして印を返す"""
    out = np.zeros_like(delta)
    ids = np.flatnonzero((np.abs(delta)>1e-7).any(1))
    lost = np.zeros(len(delta),bool)
    if not len(ids):
        return out,lost
    if sf.weights is None:
        out[ids] = delta[ids]
        return out,lost
    A = (sf.weights[ids]@M.reshape(len(M),12)).reshape(-1,3,4)[:,:,:3].astype(float)
    bad = sf.unbound[ids]|(np.linalg.cond(np.where(np.isfinite(A),A,0)+0.)>1e3)
    lost[ids[bad]] = True
    good = ids[~bad]
    out[good] = np.linalg.solve(A[~bad],delta[good][...,None])[...,0]
    return out,lost


def compress(L,scale):
    """L (コマ,V,3) → (形 (k,V,3), 重み (k,コマ), 残りの最大 mm)"""
    F,V,_ = L.shape
    use = np.flatnonzero(np.abs(L).max((0,2))>1e-7)
    if not len(use):
        return np.zeros((0,V,3)),np.zeros((0,F)),0.
    X = L[:,use].reshape(F,-1)
    U,S,W = np.linalg.svd(X,full_matrices=False)
    left = X.copy()
    for k in range(1,min(MOST,len(S))+1):
        left -= np.outer(U[:,k-1]*S[k-1],W[k-1])
        rest = m_to_mm(np.linalg.norm(left.reshape(F,-1,3),axis=2).max()*scale)
        if rest<=KEEP_MM:
            break
    keys,gain = np.zeros((k,V,3)),np.zeros((k,F))
    for j in range(k):
        a = U[:,j]*S[j]
        top = np.abs(a).max()
        sign = 1. if a[np.abs(a).argmax()]>0 else -1.
        keys[j,use] = (W[j]*top*sign).reshape(-1,3)
        gain[j] = a/(top*sign)
    return keys,gain,float(rest)


class Shapes:
    """試算中の補正キー。気に入らなければ drop で部品を元へ戻す"""
    def __init__(self,stage,regions):
        self.s,self.r = stage,regions
        self.made = []          # (部品名, キー名)
        if stage.base.face is not None:     # 顔はキーの数で選ばれるので、増やす前に名前で留める
            stage.base.info.setdefault("face",stage.base.face.name)

    def add(self,plan,name,frames,rest,tag):
        """部品 name の休止の移動 rest (コマ数,V,3) を、frames のコマへ。→ (キー名の一覧, 残り mm)"""
        keys,gain,left = compress(rest,self.s.scale)
        return self.put(plan,name,frames,keys,gain,tag),left

    def add_all(self,plan,frames,moves,tag):
        """重なった布 {部品名: 休止の移動} を、同じ時間の重みでまとめる。まとめた差が層の間でずれず、重なりの順が保たれる"""
        names = list(moves)
        keys,gain,left = compress(np.concatenate([moves[n] for n in names],1),self.s.scale)
        at,out = 0,[]
        for n in names:
            size = moves[n].shape[1]
            if len(keys) and np.abs(keys[:,at:at+size]).max()>1e-7:
                out += self.put(plan,n,frames,keys[:,at:at+size],gain,tag)
            at += size
        return out,left

    def put(self,plan,name,frames,keys,gain,tag):
        part = self.s.base.parts[name]
        out = []
        for j,(k,g) in enumerate(zip(keys,gain)):
            n = 0
            while f"{PREFIX}_{tag}_{name}_{j}_{n}" in part.keys:
                n += 1
            key = f"{PREFIX}_{tag}_{name}_{j}_{n}"
            part.keys[key] = k.copy()
            w = np.zeros(plan.F)
            w[frames] = g
            plan.w[key] = w
            self.made.append((name,key))
            out.append(key)
        return out

    def mark(self):
        return len(self.made)

    def drop(self,plan=None,to=0):
        for name,key in self.made[to:]:
            self.s.base.parts[name].keys.pop(key,None)
            if plan is not None:
                plan.w.pop(key,None)
        del self.made[to:]
