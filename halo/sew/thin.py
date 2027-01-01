# Copyright (c) 2026 Lida
"""服の面を、見た目を変えずに減らす。models/*.json のどれか1つに "thin" を書くと、組み上がった服から、抜いても形が動かない辺の列を抜く。

"thin": {"cloth": 0.3, "fine": 0.2, "hidden": 0.8, "parts": {"靴": 0.15, "襟の石": 0}}
  cloth   布のずれの上限 mm（既定 0.3）
  fine    銀の飾り・縁・ひものような細かい部品のずれの上限 mm（既定 0.2）
  hidden  立ち姿でどの向きからも見えない所のずれの上限 mm（既定 0.8）
  parts   部品ごとに決めるときの上限 mm。0 はその部品を減らさない

設計値・直し（halo sew・halo edit）・服の形を決める計算は、今までどおり全部の面で行う。抜くのは、揺れの骨まで付いた後の1回だけ。
残る点は元の点のまま（位置・重み・曲げの補正・色・貼り絵の場所は1つも変えない）。点を新しく作らないので、動かしたときも元の布に付いて動く。

抜き方：四角の網目を横切る辺の列をたどり、抜ける区間だけを抜いて、両側の四角を1枚に併せる。区間の端は三角3枚でつなぐ。長く抜ける列から先に抜くので、
まっすぐな所は大きい四角、ひだ・渦・縁は細かいままになる。布の表と裏は、点を組にして（mates）いつも同じ所を同時に抜く。
別々に抜くと、立ち姿では合っていても、曲げたとき裏が表へ抜けて、斑点に見える（2026-12-29、しゃがみで出た）。どこからも見えない面は、先に外す：飾りの、布の中に沈んでいる裏側と、布の、肌に密着している裏側（口の近くは残す）。抜いた点は全部覚えておき、併せるたびに、元の場所からのずれを新しい面の上で測り直す。

残す条件（1つでも超えたら抜かない）
  面の外へのずれ  上限 mm（布の縁では、どの向きのずれも上限まで）      面に沿ったずれ  上限 × SLIP・FAR・四角の幅の2割のうち、いちばん小さい量（形は変わらず、点が滑る分）
  面の向き TURN 度・色 COLOR・貼り絵 TEXEL 画素・骨の重み WEIGHT・曲げの補正 上限×3・線の太さと奥行き      併せた四角の幅 LONGEST"""
import json
from pathlib import Path
import numpy as np
from ..core.geom import Tree, unit
KEYS = {"cloth", "fine", "hidden", "parts"}
BASE = dict(cloth=.3, fine=.2, hidden=.8)
SLIP, TURN, COLOR, TEXEL, WEIGHT, LONGEST = 4., 6., .03, 1.5, .03, .025
FAR = .0012         # 面に沿って滑ってよい量の上限（m）
SMALL = .005        # これより狭い所では、陰影の向きのずれが見えないので、狭い分だけゆるめる（m）
FINE = .0016        # 三角のいちばん短い辺の中央がこれより短い部品は、細かい飾りとみなす（m）
PAIR = .005          # 布の表と裏とみなす、2つの面のあいだの上限（m）
DEEP = .0001        # 飾りの面が布の中へこれより深く沈んでいたら、埋まっているとみなす（m）
SNUG = .008         # 布の裏と肌のあいだがこれより狭ければ、密着しているとみなす（服の下の肌は、数mm 引っ込めてある。m）
MOUTH = .015        # 布の縁からこれより近い裏は残す（袖口・靴の口。立ち姿では隠れていても、曲げるとのぞく。m）
EASE = 6.           # 見えない所では、向き・色・重みの条件をこれだけゆるめる
OFF = False         # True の間は減らさない（前後を並べて見るため）
PLAN = 0, 60, 30, 15, 8, 4, 2      # 0：端から端まで（または輪で）まるごと抜ける列。続けて、この数より多くの点が続けて抜ける区間を、長い順に


def read(folder):
    """作品の models/*.json に書かれた thin → 指定。無ければ None"""
    if OFF: return None
    q = [(f.name, json.loads(f.read_text("utf8")).get("thin")) for f in sorted((Path(folder) / "models").glob("*.json"))]; q = [x for x in q if x[1] is not None]
    if len(q) > 1: raise ValueError(f"thin は1つのファイルにだけ書いてください（{'・'.join(n for n, _ in q)}）")
    return check(q[0][1], q[0][0]) if q else None


def check(q, where="thin"):
    """検査して既定値を埋めた写し"""
    if not isinstance(q, dict): raise ValueError(f'{where}: thin は {{"cloth": 0.3, "fine": 0.2, "hidden": 0.8}} の形で書いてください')
    if x := set(q) - KEYS: raise ValueError(f"{where}: thin に知らない項目 {'、'.join(sorted(x))}（使えるのは {'・'.join(sorted(KEYS))}）")
    q = {**BASE, "parts": {}, **q}
    if not isinstance(q["parts"], dict): raise ValueError(f'{where}: thin の parts は {{"部品": mm}} の形で書いてください')
    for k, v in [*((k, q[k]) for k in BASE), *q["parts"].items()]:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 3: raise ValueError(f"{where}: thin の {k} は 0〜3 mm で書いてください（今は {v!r}）")
    return q


# ---- 四角の網目 ----
def _fours(V, T, mat, given=None):
    """三角の一覧 → (四角 (m,4)、組にならない三角は最後が -1, 材質)。対角線はいつも [0,2]。given：元の四角の一覧（あれば、その組を使う）"""
    n, nv = len(T), len(V); a, b = T.ravel(), np.roll(T, -1, 1).ravel(); key, r = a * nv + b, b * nv + a; o = np.argsort(key); j = np.minimum(np.searchsorted(key[o], r), 3 * n - 1); tw = np.where(key[o][j] == r, o[j], -1)
    h = np.flatnonzero((tw >= 0) & (np.arange(3 * n) < tw)); h = h[mat[h // 3] == mat[tw[h] // 3]]; f, g = h // 3, tw[h] // 3; Q = np.stack([a[h], T[g, (tw[h] % 3 + 2) % 3], b[h], T[f, (h % 3 + 2) % 3]], 1)
    P = V[Q]; d = unit(np.roll(P, -1, 1) - P), unit(np.roll(P, 1, 1) - P); bent = np.abs(np.degrees(np.arccos(np.clip((d[0] * d[1]).sum(2), -1, 1))) - 90).max(1)      # 角がいちばん直角に近い組から
    if given is not None: S = {tuple(sorted(int(i) for i in x if i >= 0)) for x in given}; bent = np.where([tuple(x) in S for x in np.sort(Q, 1).tolist()], -1, bent)
    else:      # 作ったときの並び（前半の三角が全部、続けて後半の三角）が残っていれば、その組を使う
        nb = np.where(tw >= 0, tw // 3, -1).reshape(-1, 3); mate = np.full(n, -1); i = 0
        while i < n:
            for z in sorted({int(x) - i for x in nb[i] if x > i}):
                if z >= 4 and i + 2 * z <= n and (nb[i:i + z] == np.arange(i + z, i + 2 * z)[:, None]).any(1).all(): mate[i:i + z] = np.arange(i + z, i + 2 * z); i += 2 * z; break
            else: i += 1
        bent = np.where(mate[np.minimum(f, g)] == np.maximum(f, g), -1, bent)
    done, pick = np.zeros(n, bool), []; F, G = f.tolist(), g.tolist()
    for i in np.argsort(bent, kind="stable").tolist():
        if bent[i] > 75: break
        if not (done[F[i]] or done[G[i]]): done[F[i]] = done[G[i]] = True; pick.append(i)
    left = np.flatnonzero(~done); return np.r_[Q[pick].reshape(-1, 4), np.c_[T[left], np.full(len(left), -1)]].astype(np.int64), np.r_[mat[f[pick]], mat[left]]


def _frame(uv, k):
    """四角の中の場所（角0→1 が横、角0→3 が縦）→ 辺 k を底にした場所"""
    odd = (k & 1).astype(bool); a, b = uv[:, 0], uv[:, 1]; x, y = np.where(odd, b, a), np.where(odd, a, b); return np.where(k >= 2, 1 - x, x), np.where((k == 1) | (k == 2), 1 - y, y)


def _sum3(x):
    """(n,3) の行ごとの和。sum(1) と同じ順（左から）に足すので、値はビット単位で同じ。列ごとに足す方が速い"""
    return x[:, 0] + x[:, 1] + x[:, 2]


def _len3(x):
    """(n,3) の行ごとの長さ。np.linalg.norm(x, axis=1) と同じ計算順"""
    return np.sqrt(_sum3(x * x))


def _back(X, Y, k):
    """_frame の逆。4通りを全部作ってから選ぶより、2段の where が速い"""
    odd = (k & 1).astype(bool); x, y = np.where(odd, Y, X), np.where(odd, X, Y); return np.where((k == 1) | (k == 2), 1 - x, x), np.where(k >= 2, 1 - y, y)


def mates(V, N, Q, w):
    """布の表と裏：同じ場所の番号ごとに、反対側の面の番号（無ければ -1）。いちばん近い、向きの反対な点どうしから始め、四角のつながりをたどって広げる"""
    from scipy.spatial import cKDTree
    n = len(V); at, no = np.zeros((n, 3)), np.zeros((n, 3)); at[w] = V; np.add.at(no, w, unit(N)); no = unit(no); F = w[Q[Q[:, 3] >= 0]]; m = np.full(n, -1); none = np.full(n, -1)
    if len(F) < 2: return none
    on = np.unique(F); d, i = cKDTree(at[on]).query(at[on], k=min(12, len(on)), distance_upper_bound=PAIR); ok = np.isfinite(d) & (i < len(on)); i = np.where(ok, i, 0); ok &= (no[on][:, None] * no[on[i]]).sum(2) < -.5; has = ok.any(1); m[on[has]] = on[i[has, ok[has].argmax(1)]]; m[(m >= 0) & (m[np.maximum(m, 0)] != np.arange(n))] = -1
    H = F.ravel(), np.roll(F, -1, 1).ravel(); key = H[0].astype(np.int64) * n + H[1]; o = np.argsort(key); K = key[o]; at_ = lambda i, k: F[i // 4, (i % 4 + k) % 4]
    h_ids = np.arange(n)
    h_all = np.arange(len(K))
    c, d = at_(h_all, 2), at_(h_all, 3)

    def matches(m):
        x, y = m[H[0]], m[H[1]]
        h = np.flatnonzero((x >= 0) & (y >= 0))
        keys = y[h].astype(np.int64) * n + x[h]
        j = np.minimum(np.searchsorted(K, keys), len(K) - 1)
        hit = K[j] == keys
        return h[hit], o[j[hit]]

    def real(m):
        h, t = matches(m)
        good = (m[c[h]] == d[t]) & (m[d[h]] == c[t])
        q = none.copy()
        u = F[h[good] // 4].ravel()
        q[u] = m[u]
        return q

    m = real(m)
    for _ in range(400):
        # 既に対応した点は変えないので、両方が空いた候補だけ距離を調べる。
        h, t = matches(m)
        a, b = np.concatenate((c[h], d[h])), np.concatenate((d[t], c[t]))
        g = (m[a] < 0) & (m[b] < 0) & (a != b)
        a, b = a[g], b[g]
        if not len(a):
            break
        close = np.linalg.norm(at[a] - at[b], axis=1) < PAIR * 2
        a, b = a[close], b[close]
        if not len(a):
            break
        m[a] = b
        m[b] = a
        m[(m >= 0) & (m[np.maximum(m, 0)] != h_ids)] = -1
        if not (m[a] >= 0).any():
            break
    return real(m)


class Net:
    """辺の列を抜いていく網目。mate 布の表と裏の組（mates）。w 同じ場所の点に同じ番号、A (n,m) と lim (m,) 補間して比べる値（先頭3列は向き）と上限、tol 点ごとのずれの上限 m、ease 点ごとに条件をゆるめる倍率"""
    def __init__(s, V, N, Q, mat, w, A, lim, tol, ease, mate):
        n = len(V); s.mate = mate; s.V, s.N, s.Q, s.mat, s.w, s.A, s.lim, s.tol, s.ease = V, N, Q.copy(), mat.copy(), w, A, lim, tol, ease
        s.live = np.ones(len(Q), bool); s.at, s.uv = np.full(n, -1), np.zeros((n, 2))      # 抜いた点が、今どの四角のどこにあるか
        s.ver, s.memo = np.zeros(len(Q), np.int64), np.full((4 * len(Q), 7), -1.)          # 四角が変わった回数と、辺ごとに測ったずれ（両側の四角が変わるまで使い回す。片端だけ抜くずれは、要るまで -1）
        s.rims, s.clean = [None], bool(np.isfinite(A).all()); s.A3, s.A4 = A[:, :3].copy(), A[:, 3:].copy()
        s.safe = s.clean and all(bool(np.isfinite(x).all()) for x in (V, N, lim, tol, ease)) and all(bool((x > 0).all()) for x in (lim, tol, ease))      # NaN が出ないので、重み 0 の角と、不採用が決まった辺の残りの点を省ける
        s.runs = [[(int(x), int(y)) for x, y in zip(c[:-1], c[1:])] for l in (lim[:3], lim[3:]) for c in [np.r_[0, np.flatnonzero(l[1:] != l[:-1]) + 1, len(l)]]]      # 上限が同じ、続いた列の範囲（向き・残り）
        # rims：測った回ごとの縁の点（memo の最後の列が回の番号。負は反対の向きから測った辺）

    def run(s):
        # 抜く辺がなかったときだけ、同じ網目で次の長さを試す。
        levels = iter(PLAN)
        least = next(levels, None)
        while least is not None:
            least = s._step(least, levels)
        return s.Q[s.live], s.mat[s.live]

    def _links(s, q, Q, W):
        """辺の向かい側・抜いてよい点・縁の点・まっすぐ続く次の辺。辺は「四角 i の角 k → k+1」を 4i+k で表す"""
        m, nv = len(q), len(s.V); a, b = W.ravel(), np.roll(W, -1, 1).ravel(); key, r = a.astype(np.int64) * nv + b, b.astype(np.int64) * nv + a; o = np.argsort(key); K = key[o]; j = np.minimum(np.searchsorted(K, r), 4 * m - 1); tw = np.where(K[j] == r, o[j], -1); H = np.arange(4 * m)
        same = K[1:] == K[:-1]; dup = np.zeros(4 * m, bool); dup[o[1:][same]] = dup[o[:-1][same]] = True; tw[dup] = -1; tw[(tw >= 0) & (tw[np.maximum(tw, 0)] != H)] = -1
        bad = np.zeros(nv, bool); bad[s.w[s.Q[s.live & (s.Q[:, 3] < 0)][:, :3]]] = True; bad[a[dup]] = bad[b[dup]] = True; e = tw < 0; rim_ = np.bincount(np.r_[a[e], b[e]], minlength=nv); val = np.bincount(a, minlength=nv)
        inner, rim = (val == 4) & (rim_ == 0) & ~bad, (val == 2) & (rim_ == 2) & ~bad; nx = H // 4 * 4 + (H + 1) % 4; t0 = np.maximum(tw, 0); own = Q.ravel(); over = lambda i: own[t0 // 4 * 4 + (t0 + i) % 4]
        g = s.mate >= 0; both = (inner | rim)[np.maximum(s.mate, 0)] | ~g; inner, rim = inner & both, rim & both
        free = (tw >= 0) & (s.mat[q[H // 4]] == s.mat[q[t0 // 4]]) & (own == over(1)) & (own[nx] == over(0))      # 材質の境・貼り絵の継ぎ目・角の立った辺は抜かない
        t = tw[nx]; go = np.where((t >= 0) & inner[b], np.maximum(t, 0) // 4 * 4 + (t + 1) % 4, -1); go = np.where((go >= 0) & free & free[np.maximum(go, 0)], go, -1); return a, b, tw, rim, rim_, free, go

    @staticmethod
    def _chains(free, tw, go):
        """辺の列 → (辺の並び, 列の始まり, 輪になっているか)"""
        on = np.flatnonzero(free); t = tw[on]; h = on[go[on] >= 0]; g = go[h]
        if not len(on): return np.zeros(0, int), np.zeros(1, int), np.zeros(0, bool)
        # 逆向きにたどると違う列になる網目（1点で重なった面など）は、1辺ずつ確かめる
        if (t == on).any() or not free[t].all() or (g == tw[h]).any() or (go[tw[g]] != tw[h]).any(): return Net._walk(free, tw, go)
        # それ以外の列は、行きと帰りの2本の対。始まりの辺から全部を同時に1辺ずつ進め、残りが少なくなったら1本ずつたどる
        first = free.copy(); first[g] = False; start = np.flatnonzero(first); at, c = start, np.arange(len(start)); last, size = start.copy(), np.zeros(len(start), int); step, L, I = 0, [], []
        while len(at) > 64:
            L.append(at); I.append(c); last[c] = at; step += 1; at = go[at]; k = np.flatnonzero(at >= 0)
            if len(k) < len(at): size[c] = step; at, c = at[k], c[k]
        size[c] = step; tail = []
        for h, x in zip(at.tolist(), c.tolist()):
            y = []
            while h >= 0: y.append(h); h = go.item(h)
            tail.append((x, y)); last[x] = y[-1]; size[x] += len(y)
        # 対の片方は、もう片方の終わりの辺の裏から始まる。いちばん小さい番号の辺を持つ方を残し、その番号の順に並べる
        off = np.r_[0, np.cumsum(size)]; O = np.empty(off[-1], int)
        for x, (h, k) in enumerate(zip(L, I)): O[off[k] + x] = h
        for x, y in tail: O[off[x + 1] - len(y):off[x + 1]] = y
        seen = np.zeros(len(tw), bool); seen[O] = True; rest = np.flatnonzero(free & ~seen).tolist(); low = np.minimum.reduceat(O, off[:-1]) if len(start) else size; mate = np.searchsorted(start, tw[last]); use = np.flatnonzero(low < low[mate]); key, head, size = low[use], off[use], size[use]; loops = 0
        if rest:      # 残りは輪。いちばん小さい番号の辺から1周
            seen, y, ends = set(), [], [0]
            for h0 in rest:
                if h0 in seen: continue
                h = h0
                while True:
                    y.append(h); h = go.item(h)
                    if h == h0: break
                x = y[ends[-1]:]; seen.update(x, tw[x].tolist()); ends.append(len(y))
            ends = np.array(ends) + len(O); loops = len(ends) - 1; O = np.r_[O, y]; key = np.r_[key, O[ends[:-1]]]; head = np.r_[head, ends[:-1]]; size = np.r_[size, np.diff(ends)]
        order = np.argsort(key); size = size[order]; off = np.r_[0, np.cumsum(size)]
        return O[np.repeat(head[order] - off[:-1], size) + np.arange(off[-1])], off, order >= len(key) - loops

    @staticmethod
    def _walk(free, tw, go):
        """_chains の、どんな網目でも使える遅いたどり方"""
        C, T, seen, out, off, ring = go.tolist(), tw.tolist(), np.zeros(len(tw), bool).tolist(), [], [0], []
        for h0 in np.flatnonzero(free & (np.arange(len(tw)) < tw)).tolist():
            if seen[h0]: continue
            h = back = T[h0]; loop = False
            while C[h] >= 0:
                h = C[h]
                if h == back: loop = True; break
            h = h0 if loop else T[h]
            while h >= 0 and not seen[h]: seen[h] = seen[T[h]] = True; out.append(h); h = C[h]
            off.append(len(out)); ring.append(loop)
        return np.array(out, int), np.array(off), np.array(ring, bool)

    def step(s, least):
        """重ならない列を、まとめて1回抜く → 抜いた列の数"""
        return s.count if s._step(least, iter(())) is not None else 0

    def _step(s, least, levels):
        """網目を更新した長さを返す。全ての長さで更新がなければ終了。"""
        q = np.flatnonzero(s.live & (s.Q[:, 3] >= 0)); m = len(q)
        if not m: return None
        Q = s.Q[q]; a, b, tw, rim, rim_, free, go = s._links(q, Q, s.w[Q]); ce, off, ring = s._chains(free, tw, go); n = len(ce)
        if not n: return None
        # 辺 a→b の左の四角が (a,b,c,d)、右が (b,a,e,f)。a と b を抜くと、四角 (e,f,c,d) が残る
        hq, k, tq, tk = ce // 4, ce % 4, tw[ce] // 4, tw[ce] % 4; ia, ib, ic, id_ = (Q[hq, (k + i) % 4] for i in range(4)); ie, if_ = Q[tq, (tk + 2) % 4], Q[tq, (tk + 3) % 4]
        gh, gt = q[hq] * 4 + k, q[tq] * 4 + tk; vh, vt = s.ver[q[hq]], s.ver[q[tq]]; old = s.memo[gh]; raw = old[:, :3].copy(); tag = old[:, 6].astype(int); todo = np.flatnonzero((old[:, 3] != gt) | (old[:, 4] != vh) | (old[:, 5] != vt))
        r = np.flatnonzero(s.at >= 0); qi = np.full(len(s.Q), -1); qi[q] = np.arange(m); r = r[np.argsort(qi[s.at[r]], kind="stable")]; pi = qi[s.at[r]]; lo, hi = np.searchsorted(pi, np.arange(m)), np.searchsorted(pi, np.arange(m), "right"); L = lambda x, y: _len3(s.V.take(x, 0) - s.V.take(y, 0))

        def inside(f): c = hi[f] - lo[f]; o = np.repeat(np.arange(len(f)), c); return o, r[np.repeat(lo[f], c) + np.arange(len(o)) - np.repeat(np.cumsum(c) - c, c)] if len(r) else np.zeros(0, int)

        def view(e, back=None):
            """辺 e の両側（四角・角・6点）。back の辺は、反対の向きから見る"""
            x = [c[e] for c in (hq, tq, k, tk, ia, ib, ic, id_, ie, if_)]
            return x if back is None or not back.any() else [np.where(back, x[j], y) for j, y in zip((1, 0, 3, 2, 5, 4, 8, 9, 6, 7), x)]

        def points(e, at=None):
            """抜く点と、両側の四角に入っている点が、併せた四角のどこに来るか → (辺, 点, 横 a0〜b1, 縦 左0〜右1, a の縦, b の縦, 幅)"""
            h, t, kh, kt, pa, pb, pc, pd, pe, pf = view(e) if at is None else at
            la, ra, lb, rb = L(pa, pd), L(pa, pe), L(pb, pc), L(pb, pf); u, v = la / np.maximum(la + ra, 1e-12), lb / np.maximum(lb + rb, 1e-12); o1, p1 = inside(h); x1, y1 = _frame(s.uv.take(p1, 0), kh[o1]); o2, p2 = inside(t); x2, y2 = _frame(s.uv.take(p2, 0), kt[o2]); x2 = 1 - x2; c1, c2 = u[o1] * (1 - x1) + v[o1] * x1, u[o2] * (1 - x2) + v[o2] * x2; i, O = np.arange(len(e)), np.zeros(len(e))
            return np.r_[i, i, o1, o2], np.r_[pa, pb, p1, p2], np.r_[O, O + 1, x1, x2], np.r_[u, v, (1 - y1) * c1, c2 + y2 * (1 - c2)], u, v, np.maximum(la + ra, lb + rb)
        if len(todo):      # まず、両端を抜くずれだけを測る
            t = len(s.rims); s.rims.append(rim | (rim_ > 0)); at = view(todo); pt = points(todo, at); new = s._errors(pt, s.rims[t][s.w[pt[1]]], False, at[2], *at[4:]); raw[todo] = np.c_[new, np.full((len(todo), 2), -1.)]; tag[todo] = t
            for x, y, vx, vy, z in ((gh, gt, vh, vt, t), (gt, gh, vt, vh, -t)): s.memo[x[todo]] = np.c_[raw[todo], y[todo], vx[todo], vy[todo], np.full(len(todo), z)]
        ac, bc = a[ce], b[ce]
        pair, flip, E = s._pairs(ac, bc, np.c_[raw[:, 0], np.zeros((n, 2))]); known = raw[:, 1] >= 0      # E の後ろ2列は、いつも不採用の辺だけ 9。残りは need が埋める

        def need(e):
            """辺 e と布の反対側の、片端だけ抜くずれを埋める。結果を変えないよう、両端のずれを測った回の縁の点と向きで測る"""
            x = np.unique(np.r_[e, pair[e][pair[e] >= 0]]); x = x[~known[x]]
            if len(x):
                back = tag[x] < 0; at = view(x, back); pt = points(x, at); g = np.abs(tag[x])[pt[0]]; w = s.w[pt[1]]; edge = np.zeros(len(g), bool)
                for t in np.unique(g).tolist(): h = g == t; edge[h] = s.rims[t][w[h]]
                new = s._errors(pt, edge, True, at[2], *at[4:]); new = np.where(back[:, None], new[:, ::-1], new); raw[x, 1:] = new; known[x] = True; s.memo[gh[x], 1:3] = new; s.memo[gt[x], 1:3] = new[:, ::-1]
            p = pair[e]; E[e, 1:] = np.maximum(E[e, 1:], raw[e, 1:]); h = p >= 0; e, p = e[h], p[h]; E[e, 1:] = np.maximum(E[e, 1:], np.where(flip[e][:, None], raw[p][:, [2, 1]], raw[p, 1:]))
        side = s.w[np.stack([ic, id_, ie, if_], 1)]
        args = E, ce, off, ring, rim[ac], rim[bc], m, hq, tq, ac, bc, side, pair, flip, need
        while (picked := s._pick(least, *args)) is None:
            least = next(levels, None)
            if least is None:
                return None
        body, left, right = picked; ends = np.r_[left, right]; dead = np.concatenate([x[1][2 * len(z):] for z in (left, right) if len(z) for x in (points(z),)] or [np.zeros(0, int)])
        o, P, X, Y = points(body)[:4]; i, kb = np.arange(len(body)), k[body]; nq = np.empty((len(body), 4), np.int64)
        for j, c in enumerate((ie, if_, ic, id_)): nq[i, (kb + j) % 4] = c[body]      # 角の番号を元の四角とそろえ、対角線の向きを変えない
        mats = s.mat[q[hq[ends]]]; s.Q[q[hq[body]]] = nq; s.live[q[tq[body]]] = False; s.ver[q[hq[body]]] += 1; s.at[P] = q[hq[body]][o]; s.uv[P] = np.stack(_back(X, 1 - Y, kb[o]), 1); s.live[q[hq[ends]]] = s.live[q[tq[ends]]] = False; s.at[dead] = -2
        l, z = left, right; fan = [np.concatenate([np.stack([x[l] for x in t], 1) for t in ((ia, ie, if_), (ia, if_, ic), (ia, ic, id_))]), np.concatenate([np.stack([x[z] for x in t], 1) for t in ((ie, if_, ib), (ie, ib, id_), (ib, ic, id_))])]; add = np.concatenate(fan)
        s.Q = np.r_[s.Q, np.c_[add, np.full(len(add), -1)]]; s.mat = np.r_[s.mat, np.tile(mats[:len(l)], 3), np.tile(mats[len(l):], 3)]; g = len(add); s.live = np.r_[s.live, np.ones(g, bool)]; s.ver = np.r_[s.ver, np.zeros(g, np.int64)]
        if len(s.memo) < 4 * len(s.Q): s.memo = np.concatenate([s.memo, np.full((max(4 * len(s.Q) - len(s.memo), len(s.memo) // 2), 7), -1.)])      # 毎回写さないよう、余分に取る
        return least

    def _pairs(s, a, b, E):
        """列の辺 a→b ごとに、布の反対側の辺（番号。無ければ -1）・向きが逆か・両側の大きい方にそろえたずれ"""
        if not np.any(s.mate >= 0):
            return np.full(len(a), -1), np.ones(len(a), bool), E
        n = len(s.V); key = a.astype(np.int64) * n + b; o = np.argsort(key); K = key[o]; x, y = s.mate[a], s.mate[b]; g = (x >= 0) & (y >= 0); E = E.copy()
        def seek(u, v): k = u.astype(np.int64) * n + v; j = np.minimum(np.searchsorted(K, k), len(K) - 1); return np.where(g & (K[j] == k), o[j], -1)
        p, q = seek(x, y), seek(y, x); flip = p < 0; p = np.where(flip, q, p); h = np.flatnonzero(p >= 0); far = E.take(p[h], 0); E[h] = np.maximum(E.take(h, 0), np.where(flip[h][:, None], far[:, [0, 2, 1]], far)); E[g & (p < 0)] = 9; E[p == np.arange(len(p)), 1:] = 9; return p, flip, E

    def _errors(s, at, edge, one, k, ia, ib, ic, id_, ie, if_):
        """辺ごとのずれ（1 で上限） → one が偽なら (n,)：両端を抜いて四角にする。真なら (n,2)：a だけ抜いて b の側を三角でつなぐ・b だけ抜く。edge は点ごとの、縁か"""
        o, P, X, Y, sa, sb, wide = at; n = len(k); V, N = s.V, s.N; span = np.maximum(wide * .2, 1e-6); loose = np.maximum(SMALL / np.maximum(wide, 1e-6), 1)[:, None]; ref = sum(N.take(x, 0) for x in (ia, ib, ic, id_, ie, if_)); rl = _len3(ref)

        def err(c, tab, weigh, tris, bad):
            """c 辺ごとの角 (n,4か5)、tab 三角ごとの、重みが 0 でない角3つ、weigh 点の番号 → (点が乗る三角の番号（tris の並び）, 角3つの重み)、bad 形だけで不採用と決まる辺"""
            # 角の座標と三角の向きは辺ごとに1回だけ求め、同じ四角に乗る点で使い回す。
            fit, cross = zip(*(good(*t) for t in tris)); bad = bad | ~np.logical_and.reduce(fit); face = unit(np.concatenate(cross))
            z = np.where(bad, 9., 0.); live = np.flatnonzero(~bad[o]); held = []      # 形で落ちた辺の点は測らない

            def attrs(j, C, w, part, lim, turn, runs):
                """点 j の、補間した値とのずれを z へ入れる"""
                r = s.ease[P[j]][:, None]
                if (r == r[0]).all(): r = r[:1]      # 倍率が同じ点どうしは、上限の行も同じ
                e = part.take(P[j], 0) - np.einsum("ijk,ij->ik", part.take(C, 0), w.astype(np.float32)); e = np.abs(e, out=e)
                if s.safe: e = e.T.copy()      # 列を先に並べ替えてから縦に最大を取る。行ごとの max(1) よりずっと速い
                if s.safe:      # 上限が同じ列は、いちばん大きいずれだけを割る（同じ正の数で割っても大小は変わらないので、答えはビット単位で同じ）
                    e = [e[x:y].max(0) / (lim[x] * r[:, 0]) for x, y in runs]; top = e[0]
                    for x in e[1:]: np.maximum(top, x, out=top)
                    if turn: top /= loose[o[j], 0]
                else:
                    e = e / (lim * r)
                    if turn: e[:, :3] /= loose[o[j]]
                    top = e.max(1)
                np.maximum.at(z, o[j], top)

            # 抜く2点（先頭の 2n 行）を先に測り、そこで落ちた辺の中の点は測らない。少ないときは分けない
            cut = np.searchsorted(live, 2 * n); parts = [live[:cut], live[cut:]] if s.safe and len(live) - cut > 2048 else [live]
            for turn, at in enumerate(parts):
                if turn: at = at[z[o[at]] <= 1]
                if not len(at): continue
                i = o[at]; on, w = weigh(at); p = P[at]; to = s.tol[p]
                if s.safe: C = c.take(i[:, None] * c.shape[1] + tab.take(on, 0))
                else: C = c[i]; full = np.zeros(C.shape); np.put_along_axis(full, tab[on], w, 1); w = full
                D = V.take(p, 0) - np.einsum("ijk,ij->ik", V.take(C, 0), w); d2 = _sum3(D * D); g = face.take(on * n + i, 0); out = np.maximum(np.abs(_sum3(D * N.take(p, 0))), np.abs(_sum3(D * g)))
                e = np.maximum(out / to, np.sqrt(np.maximum(d2 - out ** 2, 0)) / np.minimum(np.minimum(to * SLIP, FAR), span[i])); e = np.where(edge[at], np.sqrt(d2) / to, e)
                # 位置だけで上限を超える辺は採用されない。残る辺だけ、向き、骨・色・補正の順に補間する。
                np.maximum.at(z, i, e); h = np.flatnonzero(z[i] <= 1)
                if s.safe and len(h): attrs(at[h], C.take(h, 0), w.take(h, 0), s.A3, s.lim[:3], True, s.runs[0]); h = h[z[i[h]] <= 1]
                if len(h): held.append((at[h], C.take(h, 0), w.take(h, 0)))
            part, lim = (s.A4, s.lim[3:]) if s.safe else (s.A, s.lim)
            if part.shape[1]:
                # 大きい部品でも全頂点分の属性を同時に展開しない。
                for at, C, w in held:
                    block = max(256, 65536 // (part.shape[1] * C.shape[1]))
                    for start in range(0, len(at), block):
                        h = slice(start, start + block)
                        if s.clean: h = start + np.flatnonzero(z[o[at[h]]] <= 1)      # 上限を超えた辺は、もう測らない（1 を超えた値は大小を使わない）
                        j = at[h]
                        if len(j): attrs(j, C[h], w[h], part, lim, not s.safe, s.runs[1])
            z[bad] = 9
            return z

        def good(*t):      # つぶれ・裏返りの無い三角（まわりの向きとも、自分の3点の向きとも合う）か、三角の外積
            v = V.take(t[0], 0); g = np.cross(V.take(t[1], 0) - v, V.take(t[2], 0) - v); m = N.take(t[0], 0) + N.take(t[1], 0) + N.take(t[2], 0); gl = _len3(g); return (_sum3(g * ref) > .25 * gl * rl) & (_sum3(g * m) > .15 * gl * _len3(m)), g

        def fan(x, v, c0, c1, c2, c3, keep, tris):      # keep 残す点（横 1、縦 v）。c0 (0,0) c1 (1,0) c2 (0,1) c3 (1,1)
            def weigh(at):      # 三角は 0 下・1 中・2 上。どの三角でも、最後の角が keep
                q, x_, y = v[o[at]], x[at], Y[at]; q = np.clip(q, 1e-6, 1 - 1e-6); m = q * x_; low, high = y <= m, y >= 1 - (1 - q) * x_; high &= ~low; t = np.where(low, y / q, np.where(high, (1 - y) / (1 - q), x_)); side = low | high; rise = y - m
                return np.where(low, 0, np.where(high, 2, 1)), np.clip(np.stack([np.where(side, 1 - x_, 1 - x_ - rise), np.where(side, x_ - t, rise), t], 1), 0, 1)
            return err(np.stack([c0, c1, c2, c3, keep], 1), np.array([(0, 1, 4), (0, 2, 4), (2, 3, 4)]), weigh, tris, np.zeros(n, bool))
        if one: return np.stack([fan(X, sb, id_, ic, ie, if_, ib, ((ib, ic, id_), (ie, ib, id_), (ie, if_, ib))), fan(1 - X, sa, ic, id_, if_, ie, ia, ((ia, ic, id_), (ia, if_, ic), (ia, ie, if_)))], 1)
        i = np.arange(n); nq = np.empty((n, 4), np.int64)
        for j, c in enumerate((ie, if_, ic, id_)): nq[i, (k + j) % 4] = c

        def weigh(at):
            x, y = _back(X[at], 1 - Y[at], k[o[at]]); up = x >= y; return np.where(up, 0, 1), np.stack([np.where(up, 1 - x, 1 - y), np.where(up, x - y, x), np.where(up, y, y - x)], 1)
        return err(nq, np.array([(0, 1, 2), (0, 2, 3)]), weigh, (nq[:, :3].T, nq[:, [0, 2, 3]].T), wide > LONGEST)

    def _pick(s, least, E, ce, off, ring, rim_a, rim_b, m, hq, tq, A, B, side, pair, flip, need):
        """抜く区間を、長い順に、重ならないように選ぶ。布の表と裏の区間は、まとめて抜くか、どちらも抜かない → (両端を抜く辺, 左の端の辺, 右の端の辺)。どれも列の番号"""
        ok = E[:, 0] <= 1; run = []; first, last = np.zeros(len(ce), bool), np.zeros(len(ce), bool); first[off[:-1]] = last[off[1:] - 1] = True; on = np.flatnonzero(ok & (first | ~np.r_[False, ok[:-1]])); end = np.flatnonzero(ok & (last | ~np.r_[ok[1:], False])) + 1; row = np.searchsorted(off, on, "right") - 1
        line = ~ring[row] & (end - on + 1 >= least)
        if not least:
            # 列全体が抜ける場合だけ。片端に三角が必要な区間は対象外。
            line &= first[on] & last[end - 1] & rim_a[on] & rim_b[end - 1]
        jobs = [(np.arange(off[c], off[c + 1]), u - off[c], v - off[c]) for c, u, v in zip(row[line].tolist(), on[line].tolist(), end[line].tolist())]
        for c in np.unique(row[ring[row]]).tolist():      # 輪：抜けない辺の次から並べ直す
            x, z = off[c], off[c + 1]; f = ok[x:z]
            if f.all(): run.append((np.arange(x, z), -1, -1, z - x, E[x:z, 0].max())); continue
            if not least: continue
            i = (np.arange(z - x) + int(np.flatnonzero(~f)[0]) + 1) % (z - x) + x; g = np.flatnonzero(np.diff(np.r_[0, ok[i].astype(int), 0])); jobs += [(i, u, v) for u, v in zip(g[::2].tolist(), g[1::2].tolist()) if v - u + 1 >= least]
        spot, act = [], []
        for x, (i, u, v) in enumerate(jobs):
            n = len(i); open_ = not ring[np.searchsorted(off, i[0], "right") - 1]; l, z = max(u - 1, 0), min(v, n - 1)
            if u == 0 and open_ and rim_a[i[0]]: l = -1      # 縁まで抜けるなら、端をつなぐ三角は要らない
            else: act.append((x, 0))
            if v == n and open_ and rim_b[i[-1]]: z = n
            else: act.append((x, 1))
            spot.append([l, z])
        wide = 1
        while act:      # 端を三角でつなげる辺を、全部の区間でまとめて探す。見る幅は倍々に広げる
            look = [jobs[x][0][spot[x][0]:min(spot[x][0] + wide, jobs[x][2])] if not j else jobs[x][0][max(spot[x][1] - wide + 1, jobs[x][1]):spot[x][1] + 1][::-1] for x, j in act]; need(np.unique(np.concatenate(look))); rest = []
            for (x, j), e in zip(act, look):
                f = np.flatnonzero(~(E[e, 2 - j] > 1)); d = int(f[0]) if len(f) else len(e); spot[x][j] += -d if j else d
                if not len(f) and (spot[x][1] >= jobs[x][1] if j else spot[x][0] < jobs[x][2]): rest.append((x, j))
            act = rest; wide *= 2
        for (i, u, v), (l, z) in zip(jobs, spot):
            n = len(i)
            if z - l - 1 >= 1 and z - l >= least: run.append((i[l + 1:z], i[l] if l >= 0 else -1, i[z] if z < n else -1, z - l, max(E[i[l + 1:z], 0].max(), E[i[l], 2] if l >= 0 else 0, E[i[z], 1] if z < n else 0)))
        run = [x for x in run if x[1] < 0 and x[2] < 0] if not least else [x for x in run if x[3] >= least]; run.sort(key=(lambda x: x[4]) if not least else (lambda x: -x[3])); used, mark = np.zeros(m, bool), np.zeros(len(s.V), bool); out = [], [], []; s.count = 0
        home, cut, mated = np.full(len(ce), -1), np.zeros(len(s.V), bool), bool((pair >= 0).any())      # cut：今の候補が抜く点の印（使うたびに戻す）
        for i, x in enumerate(run): home[x[0]] = i
        def group(i):
            """区間 i と、布の反対側の区間 → 番号の一覧。両側がぴったり対応しなければ None"""
            G, k = [i], 0
            if not mated: return G
            while k < len(G):
                t = pair[run[G[k]][0]]; t = sorted(set(home[t[t >= 0]].tolist())); k += 1
                if t and t[0] < 0: return None
                G += [x for x in t if x not in G]
            ends = {(e, j) for x in G for j, e in ((0, run[x][1]), (1, run[x][2])) if e >= 0}
            return G if all(pair[e] < 0 or (int(pair[e]), j ^ int(flip[e])) in ends for e, j in ends) else None
        for i in range(len(run)):
            if used[hq[run[i][0][0]]]: continue
            G = group(i)
            if G is None: continue
            L = [run[x] for x in G]; e = np.concatenate([y for b, l, z, _, _ in L for y in (b, [x for x in (l, z) if x >= 0])]).astype(int); f = np.concatenate([hq[e], tq[e]]); body = np.concatenate([x[0] for x in L])
            if used[f].any(): continue
            near = side[e].ravel(); v = np.concatenate([A[e], B[e], near])
            if mark[v].any() or len(set(f.tolist())) < len(f): continue
            gone = np.concatenate([A[body], B[body]]); t = s.mate[gone]; cut[gone] = True; bad = cut[near].any() or not cut[t[t >= 0]].all(); cut[gone] = False
            if bad: continue
            used[f] = mark[v] = True; s.count += 1; out[0].append(body); [out[j].append(x[j]) for x in L for j in (1, 2) if x[j] >= 0]
        return (np.concatenate(out[0]), np.array(out[1], int), np.array(out[2], int)) if s.count else None


# ---- 見えない所 ----
def seen(base, names, many=32, far=.6):
    """立ち姿で、上下 -50〜70 度のどれかの向きから見える点（names の順につないだ (n,) bool）"""
    z = 1 - (np.arange(4000) + .5) / 2000; f = np.pi * (1 + 5 ** .5) * (np.arange(4000) + .5); D = np.stack([np.cos(f) * np.sqrt(1 - z * z), np.sin(f) * np.sqrt(1 - z * z), z], 1)[(z > np.sin(np.radians(-50))) & (z < np.sin(np.radians(70)))]; D = D[np.linspace(0, len(D) - 1, many).astype(int)]
    P = [base.parts[n] for n in names]; L = P + [base.face]; o = np.cumsum([0] + [len(p.V) for p in L]); tree = Tree(np.concatenate([p.V for p in L]), np.concatenate([p.T + a for p, a in zip(L, o)])); V = np.concatenate([p.V for p in P]); N = unit(np.concatenate([p.N for p in P])); see = np.zeros(len(V), bool)
    for d in D:
        i = np.flatnonzero(~see & (N @ d > .05)); t = tree.ray(V[i] + N[i] * 4e-4 + d * 2e-4, np.broadcast_to(d, (len(i), 3)) + 0., far)[0]; see[i[~(t < far)]] = True
    return see


def unseen(base, names, near=.008, see=None):
    """立ち姿で見えない点 {部品: (n,) bool}。見える所から near m までは、見える側に数える。see は seen の答え"""
    from scipy.spatial import cKDTree
    P = [base.parts[n] for n in names]; see = seen(base, names) if see is None else see; o = np.cumsum([0] + [len(p.V) for p in P]); V = np.concatenate([p.V for p in P]); N = unit(np.concatenate([p.N for p in P])); out = {}
    for n, x, y in zip(names, o[:-1], o[1:]):
        h = ~see[x:y]; X = np.c_[V[x:y], N[x:y] * near * .75]      # 向きの違う面（布の表と裏）は、近くても別に数える
        if h.any() and not h.all(): i = np.flatnonzero(h); h[i[np.isfinite(cKDTree(X[~h]).query(X[i], distance_upper_bound=near)[0])]] = False
        out[n] = h
    return out


# ---- 部品 ----
def _faces(V, N, T, mat, w, given, values, tol, hidden, tight, gone, small=False):
    """残す面 → ((m,4) 三角は最後が -1, 材質)。values は _values の物"""
    A, lim = values
    if gone is not None and gone.any(): Q, M = _fours(V, T, mat, given); sunk = {tuple(sorted(t)) for t in T[gone].tolist()}; cut = np.array([all(tuple(sorted(t)) in sunk for t in ((a, b, c), (a, c, d))[:2 if d >= 0 else 1]) for a, b, c, d in Q.tolist()]); Q, M = Q[~cut], M[~cut]
    else: Q, M = _fours(V, T, mat, given)
    return Net(V, N, Q, M, w, A, lim, np.where(hidden, tight, tol) / 1000, np.where(hidden, EASE, 1.), np.full(len(V), -1) if small else mates(V, N, Q, w)).run()


def _values(p, tol):
    """補間して比べる値と上限"""
    n = len(p.V); A, L = [unit(p.N)], [2 * np.sin(np.radians(TURN) / 2)] * 3; add = lambda v, *l: (A.append(np.asarray(v, float).reshape(n, -1)), L.extend(l))
    if p.col is not None: add(np.sqrt(np.maximum(p.col, 0)), *[COLOR] * 3)
    if p.uv is not None: size = np.max([m.texture.shape[:2] for m in p.mats if isinstance(m.texture, np.ndarray)] or [(512, 2048)], axis=0); add(p.uv, TEXEL / size[1], TEXEL / size[0])
    if p.ink is not None: add(p.ink, .1)
    if p.ridge is not None: add(p.ridge, .5)
    for v in p.W.values(): add(v, WEIGHT)
    for v in p.keys.values():
        v = np.asarray(v, float); u = np.abs(v).max(0) > tol / 1000
        if u.any(): add(v[:, u], *[tol * .003] * int(u.sum()))
    return np.concatenate(A, 1).astype(np.float32), np.array(L, np.float32)


def keep(p, F, mat):
    """部品 p を、面 F（(m,4)、三角は最後が -1）だけにする（その場で書き換える）。残す点の値は変えない"""
    n = len(p.V); V0, W0, T0 = p.V, p.W, p.T; use = np.unique(F[F >= 0]); new = np.full(n, -1); new[use] = np.arange(len(use)); G = np.where(F >= 0, new[np.maximum(F, 0)], -1); four = G[:, 3] >= 0; on = np.c_[np.ones(len(G), bool), four]
    for k, v in list(vars(p).items()):
        if isinstance(v, np.ndarray) and len(v) == n and k not in ("T", "mat"): setattr(p, k, v[use])
    p.T, p.mat = np.stack([G[:, :3], G[:, [0, 2, 3]]], 1)[on], np.repeat(mat, 2).reshape(-1, 2)[on]; p.W = {k: np.asarray(v)[use] for k, v in p.W.items()}; p.keys = {k: np.asarray(v)[use] for k, v in p.keys.items()}; nk = {}
    for k, (i, d) in p.nkeys.items(): j = new[i]; nk[k] = (j[j >= 0], d[j >= 0])
    p.nkeys = nk; p.quads = G if four.all() else [x[x >= 0] for x in G]
    if p.weld is not None: p.weld = np.unique(p.weld, return_inverse=True)[1]
    p.lost = lost(p, V0[new < 0], {k: np.asarray(v)[new < 0] for k, v in W0.items()}, np.where(new >= 0, new, len(use) + np.cumsum(new < 0) - 1)[T0])
    for k in ("grid", "cloth", "petals"):      # 全部の面があるときだけ正しい、布の格子
        if hasattr(p, k): delattr(p, k)
    return p


def lost(p, X, W, T):
    """抜いた点 X（重み W）が残した面のどこにあったかと、抜く前の三角 T（番号は、残した点・抜いた点の順）。体の太さ・揺れの束の太さ・髪が当たる面は、点の散らばりから測るので、点が減ると寸法が変わり、動きまで変わる（太ももが 1.6mm 細く測られ、
    スカートの先が 23mm ずれた。2026-12-29）。測るときだけ move.shape.filled がこれで点を補う。描画・GLB の点は増えない"""
    if not len(X) or not len(p.T): return None
    q, t = Tree(p.V, p.T).near(X)[:2]; a, b, c = np.moveaxis(p.V[p.T[t]], 1, 0); u, v, r = b - a, c - a, q - a; d = lambda x, y: (x * y).sum(1); uu, uv, vv, ru, rv = d(u, u), d(u, v), d(v, v), d(r, u), d(r, v); k = np.maximum(uu * vv - uv * uv, 1e-24); y, z = np.clip((vv * ru - uv * rv) / k, 0, 1), np.clip((uu * rv - uv * ru) / k, 0, 1); s = np.maximum(y + z, 1); y, z = y / s, z / s
    w = np.stack([1 - y - z, y, z], 1); at = p.T[t]; return dict(n=len(p.V), W=W, T=T.astype(np.int32), at=at.astype(np.int32), w=w.astype(np.float32), off=(X - np.einsum("ij,ijk->ik", w, p.V[at])).astype(np.float32))


def fine(p):
    """線や石のような細かい飾りか。四角の一覧を持つ布は、列が細かくても布に数える"""
    if p.quads is not None: return False
    f = p.V[p.T]; return float(np.median(np.linalg.norm(f - np.roll(f, 1, 1), axis=2).min(1))) < FINE


def buried(base, names, small, see=None):
    """細かい飾りの、布や肌の中に DEEP より深く沈んでいて見えない面 {部品: (t,) bool}。飾りは布と同じ重みで動くので、動かしても出てこない"""
    if not small: return {}
    L = [base.parts[n] for n in names if n not in small] + [base.face]; o = np.cumsum([0] + [len(p.V) for p in L]); V, T = np.concatenate([p.V for p in L]), np.concatenate([p.T + a for p, a in zip(L, o)]); t = Tree(V, T); N = unit(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])); hid = unseen(base, names, 1e-9, see); out = {}
    for n in small: p = base.parts[n]; q, f = t.near(p.V)[:2]; d = ((p.V - q) * N[f]).sum(1); out[n] = (hid[n] & (d < -DEEP) & (d > -.006))[p.T].all(1)
    return out


def lining(base, names, small, see=None):
    """布の、肌に密着していて見えない裏の面 {部品: (t,) bool}。服に隠れて外した肌も、点は残っているので測れる"""
    from scipy.spatial import cKDTree
    L = [n for n in names if n not in small]; f = base.face; out = {}
    if not L: return out
    t = cKDTree(f.V); S = unit(f.N); hid = unseen(base, names, MOUTH, see)
    for n in L:
        p = base.parts[n]; N = unit(p.N); d, i = t.query(p.V); face = (N * S[i]).sum(1); back = face < -.5; w = face[p.T]; k = p.weld if p.weld is not None else np.arange(len(p.V)); e = np.sort(np.concatenate([k[p.T[:, x]] for x in ([0, 1], [1, 2], [2, 0])]), 1); e, c = np.unique(e, axis=0, return_counts=True)
        rim = (np.abs(face) < .5) | np.isin(k, e[c == 1]); rim[p.T[(w > 0).any(1) & (w < 0).any(1)]] = True      # 布の縁：横を向く点・開いた縁・表と裏をつなぐ三角
        g = hid[n] & back & (d < .013) & (np.abs(((p.V - f.V[i]) * N).sum(1)) < SNUG)
        if rim.any(): g &= ~np.isfinite(cKDTree(p.V[rim]).query(p.V, distance_upper_bound=MOUTH)[0])
        g = g[p.T].all(1)
        if g.sum() > .5 * back[p.T].all(1).sum(): out[n] = g      # 一部だけ外すと、縁がぎざぎざになって、かえって面が増える
    return out


def apply(base, q, names):
    """服の部品 names の面を減らす → {部品: (前の三角, 後の三角)}"""
    from ..core import stages
    once = getattr(stages, "product", lambda name, fn, args: fn(*args))      # 部品ごとに保存し、変わっていない部品は計算し直さない
    q = check(q); names = [n for n in names if n in base.parts and base.parts[n] is not base.face]; out = {}
    if x := set(q["parts"]) - set(names): raise ValueError(f"thin の parts にある {'・'.join(sorted(x))} という服の部品はありません（あるのは {'・'.join(names)}）")
    if not names: return out
    see = seen(base, names); hid = unseen(base, names, see=see); tiny = [n for n in names if fine(base.parts[n]) and q["parts"].get(n, 1)]; gone = {**buried(base, names, tiny, see), **lining(base, names, tiny, see)}; size = {n: len(base.parts[n].T) for n in names}
    for n in names:
        p = base.parts[n]; small = n in tiny; tol = q["parts"].get(n, q["fine" if small else "cloth"]); a = size[n]
        if tol and p.N is not None: tight = max(tol, min(q["hidden"], tol * (1.5 if small else 2.7))); given = None if p.quads is None else [list(map(int, x)) for x in p.quads]; w = p.weld if p.weld is not None else np.arange(len(p.V)); keep(p, *once("服の面を減らす", _faces, (p.V, unit(p.N), p.T, p.mat, w, given, _values(p, tol), float(tol), hid[n], float(tight), gone.get(n), small)))
        out[n] = (a, len(p.T))
    return out


def table(done):
    """apply の結果を、多い順の一覧にする"""
    L = [dict(部品=n, 前=a, 後=b, 残り=f"{b / max(a, 1):.0%}") for n, (a, b) in sorted(done.items(), key=lambda x: -x[1][1])]; return dict(前の三角=sum(a for a, _ in done.values()), 後の三角=sum(b for _, b in done.values()), 部品=L)


VIEWS = {"全身": (-25, 3, 4.2, (0, 0, .84)), "後ろ": (155, 3, 4.2, (0, 0, .84)), "胸": (0, 4, 1., (0, 0, 1.17)), "腰": (0, 2, 1., (0, 0, .98)), "横": (75, 4, 1.2, (0, 0, .85)), "裾": (-20, 4, 1.3, (0, 0, .62)), "袖": (35, 5, .8, (0, .22, 1.1)), "靴": (40, 10, .8, (0, 0, .1))}      # 向き・上下・距離 m・見る点


def report(project, out=None, views=None):
    """減らした数の一覧と、減らす前・後・違いを並べた図。図には、保存した人物（halo notes --build）を使う"""
    global OFF
    from PIL import Image
    from .. import notes, person, spec
    folder = notes.folder_of(project)
    if read(folder) is None: raise ValueError(f'{folder.name}: 面を減らす指定がありません。models/ のどれかに "thin": {{"cloth": 0.3, "fine": 0.2, "hidden": 0.8}} を書いてください')
    c = spec.normalize({k: v for k, v in json.loads((folder / "project.json").read_text("utf8")).items() if k in ("character", "look", "world")})["character"]; new = person.build(c, folder)[0]; r = table(new.thinned); names = list(new.thinned)
    if not out: return r
    OFF = True
    try: old = person.build(c, folder)[0]
    finally: OFF = False
    s = notes.Scene(project); base = s.base.parts; rows = {}
    for k, b in (("前", old), ("後", new)):
        parts = {n: b.parts[n] if n in names else p for n, p in base.items()}
        for n in names:
            if n in base: parts[n].mats = base[n].mats
        s.base.parts, s.sent, s.R = parts, False, None
        for v in views or VIEWS: s.yaw, s.pitch, s.dist, at = VIEWS[v]; s.target = np.array(at) * s.scale; rows.setdefault(v, []).append(s.draw((720, 720), 2).copy())
    P = [np.concatenate([a, b, np.repeat((255 - np.clip(np.abs(a.astype(int) - b).max(2) * 3, 0, 255)).astype(np.uint8)[..., None], 3, 2)], 1) for a, b in rows.values()]; out = Path(out); out.parent.mkdir(parents=True, exist_ok=True); Image.fromarray(np.concatenate(P)).save(out)
    return dict(r, 図=str(out), 見えて違う画素={v: f"{(np.abs(a.astype(int) - b).max(2) > 24).mean():.2%}" for v, (a, b) in rows.items()})
