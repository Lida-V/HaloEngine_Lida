# Copyright (c) 2026 Lida
"""操作中のゲームの衣ずれ。動画（garment.py・cloth.py）と同じ測り方・同じ布の値を、その場で使う。

音は起動時に、布の種類ごとの継ぎ目の無い輪としてメモリーに作る。操作中は、布の動きを1秒に30回測り、輪の大きさだけを変える。
止まっている布の輪は大きさ0。乱数は使わないので、同じ操作なら同じ音になり、保存した所からも続けられる。
"""
import numpy as np
from scipy.signal import butter, sosfilt
from scipy.sparse import vstack
from scipy.spatial import cKDTree
from . import cloth, garment
from .common import SR, rng

FACES = 22             # 部品ごとに見る面の数。動画（70）より少ないが、毎刻みに収まる
EVERY = 4              # 何刻みごとに布を測るか（120 Hz の4刻み＝映像と同じくらいの細かさ）
LONG = 2**18           # 輪の長さ（約5.5秒）
RATES = (3., 14., 60.) # しわの粒の密度 個/秒。間は2つの輪を混ぜる
LOUD = .8              # 動画の普段の歩きに合わせた倍率
MUCH = .012            # ざわめきがこれより大きい動きは、増え方を抑える（動画の loudness と同じ考え。前へ出すぎない）


def crackle(seed, fabric, rate):
    """曲がりの速さ 2 rad/秒 のときのしわの粒を、rate 個/秒 の密度で並べた輪"""
    r, high, n = rng(seed, 86, int(rate)), cloth.FABRICS[fabric][3], LONG
    first = int(round(rate*n/SR))
    many = 1+r.geometric(.16, first).clip(0, 40)
    at = (np.repeat(r.integers(0, n, first), many)+(r.exponential(.022, many.sum())*SR).astype(int)) % n
    size = np.repeat(r.pareto(2.2, first).clip(0, 2.5)+.4, many)*(r.pareto(2.6, many.sum()).clip(0, 1.5)+.15)
    kind, g = r.integers(0, 4, len(at)), .0011*size*r.choice((-1, 1), len(at))
    x = np.zeros(n)
    for k, f in enumerate((900, 1700, 3000, 5000)):
        p = np.zeros(n)
        np.add.at(p, at[kind == k], g[kind == k])
        f = min(f*high, 9000)
        x += 7*sosfilt(butter(1, (f*.55, f*1.8), "band", fs=SR, output="sos"), np.tile(p, 2))[n:]     # 2周目を取ると、終わりと始まりがつながる
    return x


def share(rate):
    """粒の密度 → 輪ごとの大きさ。隣の2つを、力が変わらないように混ぜる"""
    out = np.zeros(len(RATES))
    if rate <= RATES[0]: out[0] = np.sqrt(max(0., rate)/RATES[0])
    elif rate >= RATES[-1]: out[-1] = np.sqrt(min(rate, 240)/RATES[-1])
    else:
        k = int(np.searchsorted(RATES, rate))-1
        u = np.log(rate/RATES[k])/np.log(RATES[k+1]/RATES[k])
        out[k], out[k+1] = np.sqrt((1-u)*rate/RATES[k]), np.sqrt(u*rate/RATES[k+1])
    return out


class Wearing:
    def __init__(s, stage, style=.35):
        base, s.scale = stage.base, stage.scale
        made = sorted(garment.places(base, garment.settings(getattr(stage, "folder", None)), stage.scale, FACES).items())
        s.kinds = sorted({k for (_, k), _ in made})
        s.S = vstack([g["S"] for _, g in made]).tocsr() if made else None
        ends = np.cumsum([0]+[len(g["V"]) for _, g in made])
        s.rows = [(k, g["area"]*stage.scale**2, slice(a, b)) for ((_, k), g), a, b in zip(made, ends[:-1], ends[1:])]
        s.push = 1+.5*style
        s.names = [f"cloth_{k}_{c}" for k in s.kinds for c in ("dull", "keen", "sparse", "some", "dense")]+["cloth_air"]*bool(made)
        s.reset()

    def waves(s):
        """名前 → 輪。1 m での音圧に、動画の普段の歩きと同じ倍率を掛けてある"""
        out = {}
        for k in s.kinds:
            dull, keen, low = cloth.grain(1, k, LONG)
            out |= {f"cloth_{k}_dull": dull, f"cloth_{k}_keen": keen, "cloth_air": low}
            out |= {f"cloth_{k}_{c}": crackle(1, k, r) for c, r in zip(("sparse", "some", "dense"), RATES)}
        return {k: np.ascontiguousarray(v, np.float32) for k, v in out.items()}

    def reset(s):
        s.near = None
        s.prev, s.a, s.b = None, np.zeros(len(s.names)), np.zeros(len(s.names))

    def state(s):
        return dict(prev=None if s.prev is None else tuple(np.array(v) for v in s.prev), a=s.a.copy(), b=s.b.copy())

    def restore(s, data):
        a, b, prev = np.asarray(data["a"], float), np.asarray(data["b"], float), data["prev"]
        n = 0 if s.S is None else s.S.shape[0]//3
        good = a.shape == b.shape == (len(s.names),) and np.isfinite([a, b]).all() and (prev is None or (
            len(prev) == 3 and np.shape(prev[1]) == (n, 3) and np.shape(prev[2]) == (n, 3, 3) and all(np.isfinite(v).all() for v in prev)))
        if not good:
            raise ValueError("衣ずれの保存が今の服と合いません")
        s.a, s.b, s.near = a.copy(), b.copy(), None
        s.prev = None if prev is None else (float(prev[0]), np.array(prev[1], float), np.array(prev[2], float))

    def tick(s, t, D, P, root):
        """1刻み。→ [(輪の名前, 大きさ)]"""
        if s.S is None:
            return ()
        beat = int(round(t*120)) % EVERY
        if beat == 0 or s.prev is None:
            s.a, s.b = s.b, s._measure(t, D, P, root)
        elif beat == EVERY//2:
            s._pairs()                                                   # 重い探索は、測らない刻みで済ませておく
        u = (beat+1)/EVERY                                               # 次に測るまでの間は、なめらかにつなぐ
        return zip(s.names, (s.a+(s.b-s.a)*u).tolist())

    def _pairs(s):
        """近い面の組 (i, j)。前に測った位置だけで決まるので、保存しなくても同じ組が出る"""
        if s.near is None and s.prev is not None:
            c = s.prev[1]
            n = len(c)
            j = cKDTree(c).query(c, min(garment.NEAR+1, n), distance_upper_bound=.18)[1].reshape(n, -1)
            i, k = np.nonzero((j < n) & (j != np.arange(n)[:, None]))    # 触れていない組は、番号 n で返る
            s.near = i, j[i, k]
        return s.near

    def _measure(s, t, D, P, root):
        M = np.concatenate([np.asarray(D, float), np.asarray(P, float)[..., None]], 2).transpose(0, 2, 1).reshape(-1, 3)
        X = (s.S@M).reshape(-1, 3, 3)@root[:3, :3].T+root[:3, 3]
        c, e, f = X.mean(1), X[:, 1]-X[:, 0], X[:, 2]-X[:, 0]
        unit = lambda q: q/np.maximum(np.sqrt((q*q).sum(1, keepdims=True)), 1e-12)
        a, N = unit(e), unit(np.cross(e, f))
        A = np.stack([a, N, np.cross(a, N)], 2)
        near = s._pairs()                                                # 前に測った位置で近かった組
        old, s.prev, s.near = s.prev, (float(t), c, A), None
        out = np.zeros(len(s.names))
        dt = 0 if old is None else t-old[0]
        if not 1e-4 < dt < .2 or np.abs(np.median(c-old[1], 0)).max() > .5:       # 始まり・場所の跳びは動きではない
            return out
        move, B = (c-old[1])/dt, .5*(A+old[2])
        W = np.einsum("nij,nkj->nik", (A-old[2])/dt, B)                  # 面の回る速さ。3×3の行列を、軸の向きの3つの数にする
        w = .5*np.stack([W[:, 2, 1]-W[:, 1, 2], W[:, 0, 2]-W[:, 2, 0], W[:, 1, 0]-W[:, 0, 1]], 1)
        n = len(c)
        i, j = near
        o, d, m = w[j], c[i]-c[j], N[i]
        touch = np.clip(1-(np.sqrt(np.einsum("ij,ij->i", d, d))-.06)/.12, 0, 1)
        gap = move[i]-move[j]-np.stack([o[:, 1]*d[:, 2]-o[:, 2]*d[:, 1], o[:, 2]*d[:, 0]-o[:, 0]*d[:, 2], o[:, 0]*d[:, 1]-o[:, 1]*d[:, 0]], 1)
        gap -= np.einsum("ij,ij->i", gap, m)[:, None]*m
        turn = w[i]-o
        rub, fold = np.zeros(n), np.zeros(n)
        np.maximum.at(rub, i, touch*np.sqrt(np.einsum("ij,ij->i", gap, gap)))
        np.maximum.at(fold, i, touch*np.sqrt(np.einsum("ij,ij->i", turn, turn)))
        rub, fold = np.minimum(rub, 6.)**2.6, np.minimum(fold, 60.)**1.5
        press = np.minimum(np.abs((move*N).sum(1)), 20.)**5.2
        at = {n: i for i, n in enumerate(s.names)}
        rate, weight = dict.fromkeys(s.kinds, 0.), dict.fromkeys(s.kinds, 0.)
        style = lambda v, much: much*(v/much)**s.push
        for kind, area, q in s.rows:                                     # 場所ごとの力を足す（別々のざわめきなので2乗で）
            _, r, crisp, _, flap = cloth.FABRICS[kind]
            slide, bend, air = style(rub[q].mean()**(1/2.6), 1.), style(fold[q].mean()**(1/1.5), 6.), style(press[q].mean()**(1/5.2), 2.5)
            slip = max(0., slide-cloth.STICK)
            g, fast = .0034*r*np.sqrt(area)*slip**1.3, slip/(slip+1.2)
            out[at[f"cloth_{kind}_dull"]] += g*g*(1-fast)
            out[at[f"cloth_{kind}_keen"]] += g*g*fast
            out[at["cloth_air"]] += (.00026*flap*area*min(air, 9)**2.6)**2
            n = 34*crisp*area**.7*max(0., bend-.25)
            rate[kind] += n
            weight[kind] += n*min(bend, 8)/2
        for kind in s.kinds:
            if rate[kind] > 0:
                g = share(rate[kind])**2*weight[kind]/rate[kind]
                for c, v in zip(("sparse", "some", "dense"), g):
                    out[at[f"cloth_{kind}_{c}"]] = v
        out = LOUD*np.sqrt(out)
        hiss = float(np.sqrt(sum(v*v for n, v in zip(s.names, out) if n.endswith(("dull", "keen", "air")))))
        return out*(hiss/MUCH)**-.6 if hiss > MUCH else out
