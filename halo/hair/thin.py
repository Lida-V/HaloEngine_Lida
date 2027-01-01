# Copyright (c) 2026 Lida
"""網目の段（根元から毛先へ並ぶ輪）を、要る所だけ残す。設計値のいちばん外に "thin": 0.15 と書くと、組み上がった束から、
省いても形が 0.15 mm より動かない段を抜く。曲がる所・谷が揺れる所・割れ目・毛先には段が残り、まっすぐな所は粗くなる。
見えない裏の面は、谷と縁の列だけで張る。

形を作る計算は、今までどおり全部の段で行う（頭や体をよける・重なりの順・塗りは変わらない）。抜くのは最後の1回だけ。
塗り（影・溝の濃さ）と揺れの骨の位置は、抜く前の形から決める。だから絵も動きも、ほとんど変わらない（p.whole に、抜く前の形と、残した点の番号。full(p) で抜く前の束に戻る）。

残す条件（1つでも超えたら、その段を残す）
  面の外へのずれ   thin mm        縁の列は、どの向きのずれも thin mm まで
  面に沿ったずれ   thin × SLIP    形は変わらず、模様の位置だけが動く分
  面の向き         TURN 度        陰影とつやの形を守る（段ごとの、列の平均）
  段の間隔         STEP mm        揺れの骨で曲げたとき、角ばらない長さ"""
import copy
import numpy as np
from ..core.geom import tris, unit
SLIP, TURN, STEP = 4., 5., 32.


def lay(p, row, chain, edge=()):
    """束の点が、どの段（row）・どの列（chain）にあるか。edge：縁の列"""
    p.lay = (np.asarray(row, int), np.asarray(chain, int), tuple(int(e) for e in edge)); return p


def under(cols, first):
    """裏の面で残す列。cols：表の列の数、first：谷から谷までの分け方（5 か 8）。どの間も、表の辺が奇数本になるようにする（口を四角だけでふさぐため）"""
    out = []
    for a in range(0, cols - 1, first): out += [a] if first % 2 else [a, a + 3]
    return np.array(out + [cols - 1])


def turned(F):
    """四角を裏返す。三角に割る対角線は変えない（口の四角は、もう一方で割るとつぶれる）"""
    return F[:, [0, 3, 2, 1]]


def cap(a, b, keep):
    """段の端の口：表の1列 a と、裏の1列 b（keep の列だけ）の間を四角でふさぐ"""
    F = []
    for i, j in zip(keep[:-1], keep[1:]): F += [[b[i], a[k], a[k + 1], a[k + 2]] for k in range(i, j - 2, 2)] + [[b[i], a[j - 1], a[j], b[j]]]
    return np.array(F)


def rows(G, N, ok, t, must, edge, tol, length):
    """残す段の番号。G・N (段,列,3)、ok (段,列) その点があるか、t 段の位置 0〜1"""
    keep = set(must); wall = np.isin(np.arange(G.shape[1]), edge); todo = list(zip(must[:-1], must[1:]))
    live = np.flatnonzero(ok.any(0)); G, N, ok, wall = G[:, live].astype(np.float32) * 1000, N[:, live].astype(np.float32), ok[:, live], wall[live]; lim = 2 * np.sin(np.radians(TURN) / 2)
    while todo:
        a, z = todo.pop()
        if z - a < 2: continue
        s = ((t[a + 1:z] - t[a]) / max(t[z] - t[a], 1e-9)).astype(np.float32)[:, None, None]; on = ok[a] & ok[z] & ok[a + 1:z]; d = G[a + 1:z] - (G[a] + (G[z] - G[a]) * s); n = N[a + 1:z]; out = np.abs(np.einsum("ijk,ijk->ij", d, n)); all_ = np.sqrt(np.einsum("ijk,ijk->ij", d, d)); far = (np.where(wall, all_, np.maximum(out, all_ / SLIP)) * on).max(1) / tol
        m = N[a] + (N[z] - N[a]) * s; m = m / np.maximum(np.sqrt(np.einsum("ijk,ijk->ij", m, m)), 1e-6)[..., None] - n; turn = np.sqrt((np.einsum("ijk,ijk->ij", m, m) * on).sum(1) / np.maximum(on.sum(1), 1)) / lim; bad = np.maximum(far, turn); i = int(bad.argmax())
        if bad[i] <= 1:
            if (t[z] - t[a]) * length <= STEP: continue
            i = (z - a) // 2 - 1
        keep.add(a + 1 + i); todo += [(a, a + 1 + i), (a + 1 + i, z)]
    return np.array(sorted(keep))


def gone(row, ch, at, K, used, use):
    """抜いた点が、残した点の間のどこにあったか → (残した点の番号 (n,4), 割合 (n,4))。揺れの骨は、抜く前の点の散らばりから決める（抜いたら骨が動いた、を防ぐ）"""
    new = np.full(len(row), -1); new[use] = np.arange(len(use)); i = np.flatnonzero(new < 0); live = np.flatnonzero(used)
    def pair(v, S): b = np.clip(np.searchsorted(S, v), 1, len(S) - 1); lo, hi = S[b - 1], S[b]; return lo, hi, np.clip((v - lo) / np.maximum(hi - lo, 1), 0, 1)
    c, d, _ = pair(np.arange(at.shape[1]), live); r_, g = np.nonzero((at < 0).all(0) & (at[:, c] >= 0) & (at[:, d] >= 0)); R, G = np.r_[row[i], r_], np.r_[ch[i], g]      # はじめから張らなかった裏の列も数える
    a, b, s = pair(R, K); c, d, u = pair(G, live); I = np.stack([at[a, c], at[b, c], at[a, d], at[b, d]], 1); w = np.stack([(1 - s) * (1 - u), s * (1 - u), (1 - s) * u, s * u], 1); miss = I < 0; I = new[np.maximum(I, 0)]; w = np.where(miss | (I < 0), 0, w)
    n = w.sum(1); ok = n > 1e-3; return np.maximum(I[ok], 0).astype(np.int32), (w[ok] / n[ok, None]).astype(np.float32)


def thin(p, tol, seen=None):
    """束 p から段を抜く（その場で書き換える）。seen：鏡の束で同じ段を使うための覚え {}"""
    if not tol or getattr(p, "lay", None) is None: return p
    row, ch, edge = p.lay; n, c = row.max() + 1, ch.max() + 1; at = np.full((n, c), -1); at[row, ch] = np.arange(len(row)); R = row[p.F]; lo, hi = R.min(1), R.max(1); side = hi > lo
    if (hi - lo > 1).any(): return p
    # 列のつなぎ方が変わる段（割れ目など）は、必ず残す
    key = np.sort(ch[p.F], 1).astype(np.int64) @ (c ** np.arange(4, dtype=np.int64)); o = np.lexsort((key, lo)); o = o[side[o]]; cut = np.searchsorted(lo[o], np.arange(n)); sig = [key[o[a:b]] for a, b in zip(cut[:-1], cut[1:])]; must = sorted({0, n - 1} | {i for i in range(1, n - 1) if not np.array_equal(sig[i], sig[i - 1])} | set(np.unique(lo[~side]).tolist()))
    ok = at >= 0; G, N = p.V[np.maximum(at, 0)], p.N[np.maximum(at, 0)]; used = np.zeros(c, bool); used[ch[np.unique(p.F)]] = True; t = np.array([p.t[row == i].min() for i in range(n)]); seen = {} if seen is None else seen; K = seen[id(p.lay)] = seen[id(p.lay)] if id(p.lay) in seen else rows(G, N, ok & used, t, must, edge, tol, p.span[1]); F = [p.F[~side & np.isin(lo, K)]]
    for a, b in zip(K[:-1], K[1:]):
        f = p.F[o[cut[a]:cut[a + 1]]]; g = np.where(row[f] == a, f, at[b, ch[f]])
        if (g < 0).any(): return p
        F.append(g)
    whole = {k: v for k, v in vars(p).items() if isinstance(v, np.ndarray) and len(v) == len(p.V) and k not in ("F", "T")}; whole["F"], whole["T"] = p.F, p.T; F = np.concatenate(F); use, new = np.unique(F, return_inverse=True); p.whole = (whole, use); p.fill = gone(row, ch, at, K, used, use); p.F = new.reshape(F.shape); p.T = tris(p.F)[0]; back = np.full(len(row), -1); back[use] = np.arange(len(use)); [setattr(p, k, v[use]) for k, v in whole.items() if k not in ("F", "T")]; p.root = None if p.root is None else back[p.root][back[p.root] >= 0]; p.lay = None; return p


def full(p):
    """段を抜く前の束。影の濃さのように、後から付いた指定は今の物を使う"""
    if not p.whole: return p
    q = copy.copy(p); q.whole = None; [setattr(q, k, v) for k, v in p.whole[0].items()]; return q
