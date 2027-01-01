# Copyright (c) 2026 Lida
"""枝分かれする形を、ひと続きの四角の網目に張り直す（halo/retopo.py の branches の中身）。

手順.json の tubes に name を付け、どの筒がどこで分かれるかを branches に書く。間の網目は道具が埋める。
  {"tubes": [{"name": "腰", "rings": […]}, {"name": "左脚", "n": 16, "rings": […]}, {"name": "右脚", "n": 16, "rings": […]}],
   "branches": [{"from": "腰", "to": ["左脚", "右脚"]}]}

branches の1つ
  from    親の筒の name。「終わり」の輪が分かれ目につながる
  to      子の筒の name を、並んでいる順に2つ以上。どれも「始め」の輪がつながる。子が、次の分かれ目の親になってもよい（手首→てのひら→指）
  webs    隣り合う子の間（股）の書き方。1つなら全部の股に使い、並びなら股ごと。どの項目も省ける
    n       股をまたぐ辺の数（前から後ろへ）。省くと子の n の約4分の1か、親の n に合う数
    wide    股の帯の横幅の辺の数。1以上なら極は辺5本が4つ、0なら辺6本が2つ。2にすると股のいちばん深い所に線が通る。省くと 1
    pole    極を置く所。股の頂 0 〜 親の輪 1 の割合（数か [前, 後ろ]）。書くとそこに留める。省くと、帯の目の大きさがそろう所に置き、動かした方が面の形が良ければ表面の上を動かす
    front・back  極を置く所を点 [x,y,z] で書く（pole より優先）
    at      股の頂の近くの点。自動で見つからないときに書く
  rows    [親の輪から極まで, 極から子の輪まで] の段の数。省くと [2, 2]
  front   前とみなす向き。pole の [前, 後ろ] と、結果の「前・後ろ」に使う
  avoid   極を置かない所 [{"at": [x,y,z], "r": .01}]。"normal" を足すと、その平面から r 以内（関節の輪）。極をずらして避け、避けられなければ止まる
  most    元の表面へ寄せる距離の上限 m。thick は裏地などの厚み m（その範囲でいちばん外の面を使う）
  strict  false にすると、裏返りや交差があっても止めずに返す（図を見て直すとき）
親の n は、子の n・股の n・wide から決まる：親の n ＝ 子の n の合計 − 2×(股の n の合計) ＋ 2×(wide の合計)。親の n を省くと、この数にする。
分かれ目につながる筒は start を省ける（列の位置は股に合わせて決まる）。子の筒は、隣の筒を拾わないように中心から外へ見る。裏地のある服のように、中に別の面がある物は、筒に "look": "外" と "reach" を書く。

作り方：子が横に並ぶ分かれ目は、子の輪どうしが股の帯（n×wide の四角の格子）を挟んで隣り合う形に必ず分けられる。
極（辺が4本でない点）は帯の四隅だけにでき、(4−辺の数) の合計は、オイラーの式から一列の股1つにつき必ず −4 になる。だから、これより減らすことはできない。
子の並び方は2通り。輪の中心から自動で見分け、around: true／false で決めることもできる。
  一列    横一列。弓なりに曲がっていてもよい（両端の開きが約90度まで）
  放射状  1か所から開く形（三脚・椅子や机の脚）。中心に四角のかたまりを置き、隣り合う子の間へ帯を伸ばす。to は一周する順に、webs は子の数だけ（最後の子と最初の子の間も数える）。
          極は帯の外の角（辺5本）が子1つに2つ、中心の角（辺5本）が子1つに1つ、中心のいちばん奥が1つ（子が3つなら辺3本、5つなら辺5本、4つなら極なし）。(4−辺の数) の合計は −4×(子の数−1)
          wide は全部の股で同じ偶数（省くと2）。子が4つなら向かい合う股どうしが同じ数（省くと1）で、机のように離れた脚では大きくすると天板の裏の細かさがそろう
          親の n ＝ 子の n の合計 − 2×(股の n の合計) ＋ (wide の合計)。股の極は外の側だけなので、pole は1つの数、場所は front に書く。center に中心の点を書ける
輪の位置を自分で書かないときは、halo/retopo_auto.py が骨と形から手順を作る。
参考にした公開資料：Ji ほか「B-Mesh」2010、Usai ほか「Extraction of the Quad Layout of a Triangle Mesh Guided by Its Curve Skeleton」2015（枝の節に、なるべく少ない低い次数の極を置く考え方）。"""
import inspect
import numpy as np
from .core.geom import unit
from .poly import Poly
K = 360


def wrong(where, text): raise ValueError(f"{where}: {text}")
def pt(x, n=4): return np.round(np.asarray(x, float), n).tolist()
def flat(v, *axes):
    """v から、axes の向きの成分を除いて長さ1にする"""
    for a in axes: v = v - a * (v @ a)
    return unit(v)


# ---- 列の数
def counts(where, parent, names, n, N, webs, ring=False):
    """股ごとの n を決める → (股の n, wide, 親の n)。ring: 放射状。合わないときは、合う数を添えて止まる"""
    k = len(names); wide = [int(w.get("wide", 1 + (ring and k != 4))) for w in webs]; W = [w.get("n") for w in webs]
    if min(wide) < 0: wrong(where, "wide は 0 以上にしてください")
    if any(x is not None and (x != int(x) or x < 1) for x in W): wrong(where, "webs の n は 1 以上の整数にしてください")
    if ring and k == 4 and any(wide) and (min(wide) < 1 or wide[0] != wide[2] or wide[1] != wide[3]): wrong(where, f"放射状の4本では、向かい合う股の wide を同じ数にしてください（いま {wide}）")
    if ring and k != 4 and (len(set(wide)) > 1 or wide[0] % 2): wrong(where, f"放射状の{k}本では、wide は全部の股で同じ偶数（0・2・4…）にしてください（いま {wide}）")
    h = k if ring else k - 1; base = [max(1, round(min(n[i], n[(i + 1) % k]) / 4)) for i in range(h)]; free = [i for i in range(h) if W[i] is None]; w = [base[i] if W[i] is None else int(W[i]) for i in range(h)]; need = lambda: sum(n) - 2 * sum(w) + (1 if ring else 2) * sum(wide)
    if N is not None and need() != N:
        if (need() - N) % 2: wrong(where, f"親「{parent}」の n {N} の偶数・奇数が、子の n の合計 {sum(n)} と合いません。親の n を {N - 1} か {N + 1} のように1つずらすか、子の n を1つ変えてください")
        if not free: wrong(where, f"列の数が合いません。親の n は {N} ですが、子 {'・'.join(f'{a}={b}' for a, b in zip(names, n))}、股の n {w}、wide {wide} なら {need()} が必要です。親の n を {need()} にするか、webs の n を省いてください")
        while need() != N:
            s = 1 if need() > N else -1; q = [i for i in free if w[i] + s >= 1]
            if not q: wrong(where, f"列の数が合いません。親の n {N} が多すぎます（いちばん多くて {need()}）。子の n か wide を増やしてください")
            i = min(q, key=lambda i: (w[i] + s - base[i]) * s); w[i] += s
            if sum(w) > sum(n): break
    for i in range(k):
        side = (w[i - 1] if i or ring else 0) + (w[i] if i < k - 1 or ring else 0)
        if n[i] - side < (1 if ring else 2): wrong(where, f"列の数が合いません。子「{names[i]}」の n {n[i]} のうち {side} が股に使われ、前と後ろに残る列が足りません。親の n を増やすか（いま {N if N is not None else need()}）、「{names[i]}」の n を増やすか、webs の n を減らしてください")
    return w, wide, need()


def cycles(w, wide, n):
    """分かれ目の点の並びを番号で決める。
    J: 親とつながる輪（親の輪と同じ数）、web[i][a][c]: 股の帯、B[i]: 子の輪とつながる輪"""
    k = len(n); total = 0; J = []; web = [np.full((w[i] + 1, wide[i] + 1), -1) for i in range(k - 1)]; front, back, wrap = {}, {}, {}
    def new(m):
        nonlocal total; r = list(range(total, total + m)); total += m; return r
    def arc(a, b, e): return [a] + new(e - 1) + [b]
    for i in range(k - 1):
        for a in (0, w[i]): web[i][a] = new(wide[i] + 1)
        for a in range(1, w[i]): web[i][a] = new(wide[i] + 1)
    for i in range(1, k - 1): r = n[i] - w[i - 1] - w[i]; f = (r + 1) // 2; front[i] = arc(web[i - 1][0, -1], web[i][0, 0], f); back[i] = arc(web[i][-1, 0], web[i - 1][-1, -1], r - f)
    wrap[k - 1] = arc(web[-1][0, -1], web[-1][-1, -1], n[-1] - w[-1]); wrap[0] = arc(web[0][-1, 0], web[0][0, 0], n[0] - w[0])
    # 前を子の並び順に進み、最後の子を回って、後ろを戻る
    for i in range(k - 1): J += web[i][0].tolist()[:-1]; J += (front[i + 1] if i < k - 2 else wrap[k - 1])[:-1]
    for i in range(k - 2, -1, -1): J += web[i][-1].tolist()[::-1][:-1]; J += (back[i] if i else wrap[0])[:-1]
    B = []
    for i in range(k):
        q = []
        if 0 < i < k - 1: q += front[i][:-1]
        if i < k - 1: q += web[i][:, 0].tolist()[:-1]
        q += (back[i] if 0 < i < k - 1 else wrap[i])[:-1] if i < k - 1 else []
        if i: q += web[i - 1][::-1, -1].tolist()[:-1]
        if i == k - 1: q += wrap[i][:-1]
        B.append(q)
    return total, J, web, B


def around(w, wide, n):
    """放射状の分かれ目の点の並び。中心に四角のかたまりを置き、隣り合う子の間へ帯（web[i]：子 i と i+1 の間、a=0 が外、a=w が中心の側）を伸ばす。
    J・web・B は cycles と同じ。mid: 中心の四角の面、hub: 中心のいちばん奥の点"""
    k = len(n); total = 0; web = []; mid = []
    def new(m):
        nonlocal total; r = list(range(total, total + m)); total += m; return r
    corner = new(1) * k if not any(wide) else new(k)      # 子 i の、中心の側の角
    for i in range(k):
        q = np.full((w[i] + 1, wide[i] + 1), -1)
        for a in range(w[i]): q[a] = new(wide[i] + 1)
        q[w[i], 0], q[w[i], -1] = corner[i], corner[(i + 1) % k]
        if wide[i] > 1: q[w[i], 1:-1] = new(wide[i] - 1)
        web.append(q)
    J, B = [], []; arcs = [[web[i - 1][0, -1]] + new(n[i] - w[i - 1] - w[i] - 1) + [web[i][0, 0]] for i in range(k)]
    for i in range(k): J += web[i][0].tolist()[:-1] + arcs[(i + 1) % k][:-1]; B.append(arcs[i][:-1] + web[i][:, 0].tolist()[:-1] + web[i - 1][::-1, -1].tolist()[:-1])
    if not any(wide): return total, J, web, B, mid, corner[0]
    if k == 4:      # 四方は格子
        a, b = wide[:2]; H = np.full((a + 1, b + 1), -1); H[:, 0], H[a], H[::-1, b], H[0, ::-1] = web[0][-1], web[1][-1], web[2][-1], web[3][-1]; z = H < 0; H[z] = new(int(z.sum())); mid = [[H[x, y], H[x + 1, y], H[x + 1, y + 1], H[x, y + 1]] for x in range(a) for y in range(b)]; return total, J, web, B, mid, int(H[a // 2, b // 2])
    h = wide[0] // 2; o = new(1)[0]; ray = [[int(web[i][-1, h])] + new(h - 1) + [o] for i in range(k)]      # 帯の真ん中から中心への線で、子ごとの四角の升に分ける
    for i in range(k):
        H = np.full((h + 1, h + 1), -1); H[:, 0], H[0] = web[i][-1, :h + 1], web[i - 1][-1, ::-1][:h + 1]; H[h], H[:, h] = ray[i], ray[i - 1]; z = H < 0; H[z] = new(int(z.sum())); mid += [[H[x, y], H[x + 1, y], H[x + 1, y + 1], H[x, y + 1]] for x in range(h) for y in range(h)]
    return total, J, web, B, mid, o


# ---- 輪の断面
class Ring:
    """分かれ目につながる輪の断面。start の向きを 0 として、向きの正の側へ一周する"""
    def __init__(s, tree, c, m, start, reach, look, h, where):
        from .retopo import section
        s.c, s.m = np.asarray(c, float), np.asarray(m, float); s.t = flat(start, s.m)
        try: s.P, s.hit, (s.u, s.v) = section(tree, s.c, s.m, s.t, reach, h, look)
        except ValueError as e: wrong(where, f"分かれ目の輪が表面から外れています。{e}")
        s.L = np.r_[0, np.cumsum(np.linalg.norm(np.roll(s.P, -1, 0) - s.P, axis=1))]; r = np.linalg.norm(s.P - s.c, axis=1); jump = np.abs(np.roll(r, -1) - r).max(); s.r = float(np.median(r))
        if s.hit < .9: wrong(where, f"分かれ目の輪が表面から外れています（面が見つかったのは一周の {s.hit:.0%}）。at {pt(s.c)} を形の内側の、表面が一周ある所へ動かしてください")
        if jump > .8 * s.r: j = int(np.abs(np.roll(r, -1) - r).argmax()); wrong(where, f"分かれ目の輪が別の部分まで拾っています（{pt(s.P[j])} で半径が {jump * 1000:.0f}mm 跳ぶ）。輪を分かれ目から離すか、\"look\": \"内\"（中心から見る）か、小さい reach を書いてください")
    def frac(s, x):
        """点 x にいちばん近い所の、一周の中の割合"""
        return s.L[int(np.linalg.norm(s.P - x, axis=1).argmin())] / s.L[-1]
    def toward(s, d):
        """中心から見て d の向きの所の割合"""
        a = np.arctan2(d @ s.v, d @ s.u) % (2 * np.pi); return s.L[int(round(a / (2 * np.pi) * K)) % K] / s.L[-1]
    def at(s, f): f = (np.asarray(f) % 1) * s.L[-1]; Q = np.vstack([s.P, s.P[:1]]); return np.stack([np.interp(f, s.L, Q[:, a]) for a in range(3)], -1)


def spread(col, f, n, where):
    """列 col の割合を f に留め、間を等しく割る → 全部の列の割合"""
    o = np.argsort(col); col, f = np.asarray(col)[o], np.asarray(f, float)[o]; f = f[0] + np.r_[0, np.cumsum(np.diff(f) % 1)]
    if f[-1] - f[0] >= 1 or (np.diff(np.r_[f, f[0] + 1]) < .15 / n).any(): wrong(where, "股の位置の順が、輪の上で入れ替わります。to の順、輪の at と normal、webs の at を確かめてください")
    return np.interp(np.arange(n), np.r_[col, n + col[0]] if col[0] == 0 else np.r_[col[-1] - n, col, col[0] + n], np.r_[f, f[0] + 1] if col[0] == 0 else np.r_[f[-1] - 1, f, f[0] + 1])


# ---- 股の道
def saddle(tree, P, A, B, t, web, where, size, hollow=0):
    """親の輪 P と、隣り合う子の輪 A・B の間の股を、前の親の輪から頂を越えて後ろの親の輪までたどる。hollow: 弓なりの並びの、へこんだ側（前 1・後ろ -1）"""
    from .retopo import shoot
    u = unit(B.c - A.c); t0 = t; M = (A.c + B.c) / 2; M = M + u * ((float(((A.P - M) @ u).max()) + float(((B.P - M) @ u).min())) / 2); t = flat(t, u);      # 太さが違っても、すき間の真ん中を見る
    g = M - P.c; g = g - u * (g @ u); g = unit(g - t * (g @ t)); far = float((M - P.c) @ g)
    if far <= 0: wrong(where, "子の輪が親の輪より手前にあります。輪の並びの向きを確かめてください")
    # 股の頂：子の並ぶ向きには谷、前後の向きには山になる所。すき間を升目に見下ろし、前後でいちばん高い所を、並びの向きでいちばん低く取る
    top = "at" in web; M = np.asarray(web["at"], float) if top else M; r = (A.r + B.r) / 2; s = (.5 if top else 1.5) * r; gap = max(float(((B.P - M) @ u).min() - ((A.P - M) @ u).max()), .3 * r); x = np.linspace(-.45, .45, 13) * (gap if not top else .3 * r); y = np.linspace(-.9, .9, 19) * min(r, float(np.ptp(P.P @ t)) / 2); Q = M + g * s + x[:, None, None] * u + y[None, :, None] * t; h = s - shoot(tree, Q.reshape(-1, 3), -g, s + 2.5 * far)[0].reshape(13, 19); h[~np.isfinite(h)] = -np.inf; high = h.max(1)
    if not np.isfinite(high).any(): wrong(where, f"股の頂が見つかりません（{pt(M)} の近くから {pt(-g, 2)} の向きに面がない）。webs の at に、股の頂の近くの点を書いてください")
    high[~np.isfinite(high)] = np.inf; k = int((high + .5 * np.abs(x)).argmin()); q = h[k] >= high[k] - .04 * r; Q = M + g * s + x[k] * u + y[q].mean() * t; d = shoot(tree, Q[None], -g[None], s + 2.5 * far)[0][0]; d = d if np.isfinite(d) else s - high[k]
    apex = Q - g * d; depth = float((apex - P.c) @ P.m) / max(abs(float(g @ P.m)), .2)
    if depth < -2 * P.r: wrong(where, f"股のまわりに面が見つかりません（{pt(M)} の近くから {pt(-g, 2)} の向きに見て、最初に当たるのが {pt(apex)}）。股に穴がないか確かめるか、webs の at に股の頂の近くの点を書いてください")
    if depth <= .02 * P.r: wrong(where, f"親「{P.name}」の終わりの輪が、股の頂 {pt(apex)} より先にあります。親の輪を {abs(depth) * 1000 + .15 * P.r * 1000:.0f}mm 以上、手前へ動かしてください")
    # 背骨：頂から内側へ入り、親の向きへ曲がって、親の輪の面に着く線。頂の近くは背骨の上の1点から扇形に、その先は背骨の各点から前と後ろへ見る
    r = P.r_ax; end = P.c + r * np.clip((apex - P.c) @ r, *(.6 * np.array([((P.P - P.c) @ r).min(), ((P.P - P.c) @ r).max()]))); bend = apex - g * .5 * float(np.linalg.norm(end - apex)); v = np.linspace(.3, 1, 60)[:, None]; S = (1 - v) ** 2 * apex + 2 * v * (1 - v) * bend + v * v * end; O = S[0]; a = np.radians(np.linspace(0, 90, 91)); half = float(np.abs((P.P - P.c) @ t).max()); from scipy.ndimage import median_filter, gaussian_filter1d; out = []
    for k in (1, -1):
        y = flat(t0, g) if k == hollow else t      # へこんだ側では、股ごとの向きだと道どうしが交わる。全体の向きにそろえる
        D = np.concatenate([np.cos(a)[:, None] * g + k * np.sin(a)[:, None] * y, np.repeat([k * y], 59, 0)]); C = np.concatenate([np.repeat(O[None], 91, 0), S[1:]]); R = np.concatenate([np.where(a < np.radians(50), np.linalg.norm(apex - O) + s, 0), np.zeros(59)]); R = np.where(R > 0, R, 1.6 * half + np.linalg.norm(apex - O)); x = R - shoot(tree, C + D * R[:, None], -D, float(R.max()))[0]; ok = np.isfinite(x) & (x > 1e-6)
        if ok.mean() < .6: wrong(where, f"股の頂 {pt(apex)} から親「{P.name}」の輪までの道がつながりません（{'前' if k > 0 else '後ろ'}側に面があるのは {ok.mean():.0%}）。親の輪の at と normal、webs の at を確かめてください")
        i = np.arange(len(x)); x = np.interp(i, i[ok], x[ok]); q = median_filter(x, 11, mode="nearest"); x = np.where(np.abs(x - q) < .2 * q, x, q); X = C + D * x[:, None]; X = np.r_[X[:1], gaussian_filter1d(X, 2., axis=0, mode="nearest")[1:]]; out.append(X)
    L = lambda q: np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; front, back = out
    return dict(u=u, t=t, g=g, apex=apex, core=O, path=(front, back), len=(L(front), L(back)))


def spoke(tree, P, O, apex, m, t, where, size):
    """放射状の股の道：中心のいちばん奥の点 apex から、向き t の側を回って親の輪 P まで。中の点 O から扇形に、その先は親の芯から外へ見る"""
    from .retopo import shoot
    from scipy.ndimage import median_filter, gaussian_filter1d
    x = np.linspace(0, 2, 181)
    for _ in range(3):      # 平たい板では、扇を等しい角度で開くと端がまばらになる。面の上の長さで割り直す
        a = np.minimum(x, 1) * np.pi / 2; b = np.maximum(x - 1, 0)[:, None]; C = (1 - b) * O + b * P.c; D = np.cos(a)[:, None] * m + np.sin(a)[:, None] * t; D[x > 1] = t; r = shoot(tree, C, D, size)[0]; ok = np.isfinite(r) & (r > 1e-6)
        if ok.mean() < .6: wrong(where, f"中心の奥の点 {pt(apex)} から親「{P.name}」の輪までの道がつながりません（面があるのは {ok.mean():.0%}）。親の輪の at と normal、center を確かめてください")
        i = np.arange(len(x)); r = np.interp(i, i[ok], r[ok]); q = median_filter(r, 7, mode="nearest"); r = np.where(np.abs(r - q) < .3 * q, r, q); X = C + D * r[:, None]; L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]; last = x; x = np.interp(np.linspace(0, L[-1], len(x)), L, x)
    X = np.r_[X[:1], gaussian_filter1d(X, 1.5, axis=0, mode="nearest")[1:]]; return dict(u=np.cross(m, t), t=t, g=m, apex=apex, core=O, path=(X,), len=(np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))],))


def radial(tree, b, C, M, P, S, e, size, n, N):
    """放射状の分かれ目の、中心・股の道・極の場所・輪の列の留め方を決める（b へ書く）"""
    from .retopo import shoot
    k = len(S); m = P.m; w = b["say"]; lat = lambda v: v - m * (v @ m); q = P.c + lat(b["hub"] - P.c)
    far = size; d = shoot(tree, (q + m * far)[None], -m[None], 2 * far)[0][0]; top = float(far - d)
    if not np.isfinite(d) or top <= .02 * P.r: wrong(w, f"放射状に開く所の中心に面が見つかりません（{pt(q)} を通って {pt(-m, 2)} の向きに見た）。親「{P.name}」の終わりの輪が中心より先にあるか、中心がずれています。輪を手前へ動かすか、center に中心の点を書いてください")
    apex = q + m * top; O = apex - m * .5 * top; b["W"], b["s"], b["hw"], b["pins"] = [], [], [], [{} for _ in S]; b["hub"] = apex; out = [flat(x.c - q, m) for x in S]; near = []
    for i, x in enumerate(S):
        z = float((x.c - apex) @ x.m)
        if z <= 0: wrong(w, f"「{x.name}」の始めの輪が、中心の奥の点 {pt(apex)} より親の側にあります。輪を {-z * 1000 + 2:.0f}mm 以上、先へ動かしてください")
        near.append(x.c - x.m * z)      # 子の筒を、中心の高さまで手前へ延ばした所
    r1 = b["rows"][1]; wide = b["wide"]; rho = np.mean(wide) * e / (2 * np.sin(np.pi / k)); corner = []
    for i, x in enumerate(S):
        g = max(rho, float((near[i] - q) @ out[i]) - x.r - r1 * e) if any(wide) else 0.; Y = apex + out[i] * g; v = Y - O; l = float(np.linalg.norm(v)); h = shoot(tree, O[None], (v / l)[None], 3 * l)[0][0]; corner.append(O + v / l * h if np.isfinite(h) else tree.near(Y[None])[0][0])
    b["corner"] = corner
    for i, web in enumerate(b["webs"]):
        j = (i + 1) % k; say = f"{w} の「{S[i].name}」と「{S[j].name}」の股"; u = unit(near[j] - near[i] if np.linalg.norm(near[j] - near[i]) > .3 * P.r else S[j].c - S[i].c); a, c = near[i] + u * S[i].r, near[j] - u * S[j].r; t = lat((a + c) / 2 - q); bis = np.cross(u, m)      # 股の向き：隣り合う子の、すき間の真ん中
        t = unit(t) if np.linalg.norm(t) > .15 * P.r and t @ bis > 0 else flat(bis, m); W = spoke(tree, P, O, apex, m, t, say, size); full = float(W["len"][0][-1]); si = float(W["len"][0][np.linalg.norm(W["path"][0] - (corner[i] + corner[j]) / 2, axis=1).argmin()]) if any(wide) else 0.
        so = si + web["_n"] * e; f = unit(S[i].m + S[j].m)
        if f @ t > .3: so = max(so, float(W["len"][0][(W["path"][0] @ f).argmax()]) + .5 * web["_n"] * e)      # 横へ開く脚では、脚どうしの谷を越えた所まで帯を伸ばす
        gap = .5 * float((c - a) @ u)
        if gap > r1 * e:      # 付け根から離れて立つ脚（机・台）：脚の外側の角の先まで
            v = [near[h] - q + (S[h].r + r1 * e) * flat(t - out[h] * (t @ out[h]), m) for h in (i, j)]; so = max(so, float(np.interp(min(.5 * float((v[0] + v[1]) @ t), .98 * float(((W["path"][0] - apex) @ t).max())), np.maximum.accumulate((W["path"][0] - apex) @ t), W["len"][0])))
        z, moved = place(tree, W, web, b["avoid"], e, .5 * wide[i] * P.L[-1] / N, say, (("外", float(np.clip(so, si + .25 * (full - si), si + .8 * (full - si)))),)); b["W"].append(W); b["s"].append((z[0], si)); b["hw"].append((gap - r1 * e if gap > r1 * e else .5 * wide[i] * P.L[-1] / N) if wide[i] else 0.); b["log"].append(dict(股=f"{S[i].name}・{S[j].name}", 頂=pt(apex), 股をまたぐ辺=b["w"][i], 横幅=wide[i], 極の割合=dict(外=round(z[0] / full, 3)), **({"避けてずらしたmm": moved} if any(moved) else {})))
    b["hw"] = (np.array(b["hw"]) * min(1, .7 * P.L[-1] / max(2 * sum(b["hw"]), 1e-9))).tolist()


def along(W, s):
    """股の道の上の点。s は頂からの長さ（前が正、後ろが負）"""
    s = np.atleast_1d(np.asarray(s, float)); out = np.zeros((len(s), 3))
    for k, z in ((0, s >= 0), (1, s < 0))[:len(W["path"])]: out[z] = np.stack([np.interp(np.abs(s[z]), W["len"][k], W["path"][k][:, a]) for a in range(3)], 1)
    return out


def place(tree, W, web, avoid, e, half, where, sides=(("前", None), ("後ろ", None))):
    """極を置く長さ（頂から前・後ろ）を決める。避ける所があれば、いちばん近い空きへずらす。sides: 側の名前と、書いていないときの長さ"""
    out, moved = [], []
    if len(sides) == 1 and ("back" in web or np.ndim(web.get("pole", 0))): wrong(where, "放射状の股の極は外の側だけです。pole は1つの数、場所は front で書いてください")
    for k, (side, s) in enumerate(sides):
        full = float(W["len"][k][-1]); s = float(np.clip(.5 * web["_n"] * e, .15 * full, .7 * full)) if s is None else s; q = web.get("pole")
        if q is not None:
            q = float(q if np.ndim(q) == 0 else q[k])
            if not 0 < q < 1: wrong(where, f"pole は 0 より大きく 1 より小さい数にしてください: {q}")
            s = q * full
        z = web.get(("front", "back")[k])
        if z is not None:
            d = np.linalg.norm(W["path"][k] - np.asarray(z, float), axis=1); s = float(W["len"][k][d.argmin()])
            if not .03 * full < s < .97 * full: wrong(where, f"{('front', 'back')[k]} {pt(z)} は、股の頂と親の輪の間にありません（頂 {pt(W['apex'])}、親の輪の側 {pt(W['path'][k][-1])}）")
        if avoid:
            c = np.linspace(.08, .92, 85) * full; c = c[np.argsort(np.abs(c - s))]; c = np.r_[s, c]; X = along(W, c * (1 if k == 0 else -1)); free = np.ones(len(c), bool)
            for v in avoid:
                a, r = np.asarray(v["at"], float), float(v["r"])
                for Y in (tree.near(X - W["u"] * half)[0], tree.near(X + W["u"] * half)[0]): free &= (np.abs((Y - a) @ unit(np.asarray(v["normal"], float))) if "normal" in v else np.linalg.norm(Y - a, axis=1)) >= r
            if not free.any(): wrong(where, f"{side}の極を avoid の外に置けません（股の頂 {pt(W['apex'])} から親の輪 {pt(W['path'][k][-1])} までが、全部 avoid の中）。r を小さくするか、親の輪を離してください")
            j = int(np.flatnonzero(free)[0]); moved.append(round((c[j] - s) * 1000, 2)); s = float(c[j])
        out.append(s)
    return out, moved


# ---- 間を埋めて、表面に沿わせる
def settle(tree, X, F, fixed, most, thick, times=60):
    """fixed の点を留め、間をなめらかに割りながら、元の表面へ寄せる"""
    from scipy.sparse import coo_matrix
    from .retopo import shoot
    n = len(X); Q = np.asarray(F); E = np.unique(np.sort(np.concatenate([Q[:, [i, (i + 1) % 4]] for i in range(4)]), 1), axis=0); A = coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (n, n)).tocsr(); deg = np.asarray(A.sum(1)).ravel(); X = X.copy(); k = np.flatnonzero(~fixed); lost = np.zeros(n, bool)
    def normals():
        a = np.cross(X[Q[:, 2]] - X[Q[:, 0]], X[Q[:, 3]] - X[Q[:, 1]]); a = unit(a + 1e-30); N = np.zeros((n, 3)); [np.add.at(N, Q[:, i], a) for i in range(4)]; return unit(N + 1e-30)
    def onto(p, N, most):
        """法線の線の上で、いちばん近い面へ。無ければ、いちばん近い点へ。面の上から光線を出すと自分の面を外すので、少し離れて両側から見る"""
        e = .05 * most; a, fa = shoot(tree, p - N * e, N, most + e); b, fb = shoot(tree, p + N * e, -N, most + e); good = lambda f, d: np.isfinite(d) & (np.abs((tree.normal(np.maximum(f, 0)) * N).sum(1)) > .2); a, b = np.where(good(fa, a), a, np.inf), np.where(good(fb, b), b, np.inf); a, b = a - e, e - b; d = np.where(np.abs(a) <= np.abs(b), a, b); ok = np.isfinite(d); q = p + N * np.where(ok, d, 0)[:, None]
        if (~ok).any(): z = tree.near(p[~ok])[0]; e = np.linalg.norm(z - p[~ok], axis=1); j = np.flatnonzero(~ok); g = e <= most; q[j[g]] = z[g]; ok[j[g]] = True
        if thick: d = shoot(tree, q + N * thick, -N, thick)[0]; q += N * np.where(np.isfinite(d), thick - d, 0)[:, None]
        return q, ok
    for i in range(times):
        N = normals()
        if i: M = np.asarray(A[k] @ X) / deg[k][:, None] - X[k]; M -= N[k] * (M * N[k]).sum(1)[:, None]; X[k] += .6 * M
        q, ok = onto(X[k], N[k], most if i == 0 else min(most, 1.5 * float(np.median(np.linalg.norm(X[E[:, 0]] - X[E[:, 1]], axis=1))))); X[k] = q; lost[:] = False; lost[k] = ~ok
    return X, lost


def faults(X, F):
    """四角の面ごとに、裏返った角・いちばん狭い角度・つぶれを調べる"""
    Q = X[np.asarray(F)]; e = np.roll(Q, -1, 1) - Q; c = np.cross(np.roll(e, 1, 1), e); m = unit(c.sum(1) + 1e-30); s = np.einsum("fkj,fj->fk", c, m); l = np.linalg.norm(e, axis=2); a = np.degrees(np.arccos(np.clip(-(unit(np.roll(e, 1, 1) + 1e-30) * unit(e + 1e-30)).sum(2), -1, 1))); area = np.linalg.norm(c.sum(1), axis=1) / 4; return dict(back=(s < 0).any(1), angle=a.min(1), thin=(area < 1e-3 * np.median(area)) | (l.min(1) < 1e-3 * np.median(l)), m=m, ratio=l.max(1) / np.maximum(l.min(1), 1e-12))


def folded(X, F):
    """辺を挟んで 120 度より強く折り返した所 [(面, 面)]"""
    m = faults(X, F)["m"]; E = {}
    for i, f in enumerate(F):
        for a, b in zip(f, list(f[1:]) + [f[0]]): E.setdefault((min(a, b), max(a, b)), []).append(i)
    return [(q[0], q[1]) for q in E.values() if len(q) == 2 and m[q[0]] @ m[q[1]] < -.5]


def crossings(X, F, Y=None, G=None):
    """面どうしの交差の場所 (n,3)"""
    from .core.geom import tris
    from .quality.cross import crossing
    a = tris(np.asarray(F))[0]; r = crossing(X, a, GA=a) if Y is None else crossing(X, a, Y, tris(np.asarray(G))[0]); return (r["p0"] + r["p1"]) / 2


def poles(p, n0=0):
    """辺が4本でない点（開いた縁を除く）→ [(点, 辺の数)]"""
    from .flow import valence
    v, rim = valence([np.asarray(f) for f in p.F], len(p.V)); used = np.zeros(len(p.V), bool); used[[a for f in p.F for a in f]] = True; return [(int(i), int(v[i])) for i in np.flatnonzero((v != 4) & ~rim & used) if i >= n0]


# ---- 分かれ目
KEYS = {"from", "to", "webs", "rows", "front", "avoid", "most", "thick", "strict", "around", "center"}
WEB = {"n", "wide", "pole", "front", "back", "at"}


def build(tree, full, tubes, branches, V, T):
    """筒と分かれ目を全部張る → (Poly, 筒の記録, 分かれ目の記録)"""
    from . import retopo as R
    say = [f"tubes の {i + 1}つ目" + (f"「{k['name']}」" if "name" in k else "") for i, k in enumerate(tubes)]; tubes = [dict(k) for k in tubes]; allow = {a for a in inspect.signature(R.tube).parameters if a[0] != "_"} - {"tree"} | {"steps"}
    for w, k in zip(say, tubes):
        bad = set(k) - allow
        if bad: wrong(w, f"知らない項目です: {'、'.join(sorted(bad))}")
        if len(k.get("rings", ())) < 2: wrong(w, "rings は2つ以上書いてください")
    ids = {}
    for i, k in enumerate(tubes):
        if "name" in k:
            if k["name"] in ids: wrong(say[i], f"name「{k['name']}」が2回使われています")
            ids[k["name"]] = i
    if not isinstance(branches, (list, tuple)) or not branches: raise ValueError("branches は1つ以上の並びで書いてください")
    B, used = [], {}
    for j, b in enumerate(branches):
        w = f"branches の {j + 1}つ目"; bad = set(b) - KEYS
        if bad: wrong(w, f"知らない項目です: {'、'.join(sorted(bad))}")
        if "from" not in b or len(b.get("to", ())) < 2 or isinstance(b["to"], str): wrong(w, "from に親の筒の name、to に子の筒の name を2つ以上書いてください")
        for a in [b["from"], *b["to"]]:
            if a not in ids: wrong(w, f"筒「{a}」がありません（name があるのは {'、'.join(ids) or 'なし'}）")
        w = f"branches の {j + 1}つ目（「{b['from']}」→{'・'.join(b['to'])}）"
        for a, end in [(b["from"], "終わり")] + [(c, "始め") for c in b["to"]]:
            if (a, end) in used: wrong(w, f"筒「{a}」の{end}は、もう別の分かれ目につながっています")
            if end in tubes[ids[a]].get("cap", ()): wrong(w, f"筒「{a}」の{end}は分かれ目につながるので、cap で閉じられません")
            if tubes[ids[a]].get("steps"): wrong(w, f"筒「{a}」は分かれ目につながるので、筒ごとの steps は使えません。全体の steps に書いてください")
            used[a, end] = j
            if end == "始め": tubes[ids[a]].setdefault("look", "内")
        ring = b["around"] if "around" in b else layout(b, tubes, ids)
        if ring not in (True, False): wrong(w, "around は true か false にしてください")
        if ring and len(b["to"]) < 3: wrong(w, "around（放射状）は、子が3つ以上のときに使えます")
        if "center" in b and not ring: wrong(w, "center は、放射状の分かれ目（around）だけに書けます")
        h = len(b["to"]) - (not ring); webs = b.get("webs", {}); webs = [dict(x) for x in webs] if isinstance(webs, (list, tuple)) else [dict(webs) for _ in range(h)]
        if len(webs) != h: wrong(w, f"webs の数 {len(webs)} が、股の数 {h} と合いません" + ("（放射状なので、最後の子と最初の子の間も数えます）" if ring else ""))
        for x in webs:
            if set(x) - WEB: wrong(w, f"webs に知らない項目があります: {'、'.join(sorted(set(x) - WEB))}")
        rows = b.get("rows", [2, 2])
        if np.ndim(rows) != 1 or len(rows) != 2 or min(rows) < 1: wrong(w, "rows は [親の輪から極まで, 極から子の輪まで] の2つの数で、どちらも1以上にしてください")
        for x in b.get("avoid", ()):
            if "at" not in x or "r" not in x or set(x) - {"at", "r", "normal"}: wrong(w, "avoid は at と r（と normal）で書いてください")
        B.append(dict(b, ring=ring, webs=webs, rows=[int(x) for x in rows], say=w, avoid=list(b.get("avoid", ()))))
    # 親の n は子から決まるので、先の分かれ目から順に数える
    todo = list(range(len(B))); done = set()
    while todo:
        q = [j for j in todo if all((c, "終わり") not in used or used[c, "終わり"] in done for c in B[j]["to"])]
        if not q: raise ValueError("branches の親子が輪になっています")
        for j in q:
            b = B[j]; n = [int(tubes[ids[c]].get("n", 16)) for c in b["to"]]; k = tubes[ids[b["from"]]]; b["w"], b["wide"], N = counts(b["say"], b["from"], b["to"], n, k.get("n"), b["webs"], b["ring"]); k["n"] = N; done.add(j); todo.remove(j)
            for x, y in zip(b["webs"], b["w"]): x["_n"] = y
    order = sorted(range(len(B)), key=lambda j: _depth(B, j))
    # 輪の断面から、股の道と列の位置を決める
    ends = {}
    for j in order:
        b = B[j]; size = float(np.linalg.norm(np.ptp(tree.V, axis=0)))
        def ring(a, end):
            from scipy.interpolate import PchipInterpolator
            k = tubes[ids[a]]; q = k["rings"]; A = np.array([x["at"] for x in q], float); M = unit(np.array([x.get("normal", g) for x, g in zip(q, np.gradient(A, axis=0))], float)); i = -1 if end == "終わり" else 0; return k, q[i], A[i], M[i]
        kp, qp, cp, mp = ring(b["from"], "終わり"); ch = [ring(c, "始め") for c in b["to"]]; C = np.array([x[2] for x in ch]); r = C[-1] - C[0]; r = r - mp * (r @ mp)
        if np.linalg.norm(r) < 1e-6: wrong(b["say"], "子の輪の中心が同じ所にあります")
        r = unit(r); t = unit(np.cross(r, mp)); f = np.asarray(b.get("front", (1, 0, 0) if abs(t[0]) > .3 else (0, 0, 1) if abs(t[2]) > .3 else (0, 1, 0)), float); b["names"] = list(b["to"])
        if t @ f < 0: b["names"].reverse(); ch.reverse(); C = C[::-1]; b["webs"].reverse(); b["w"].reverse(); b["wide"].reverse(); r, t = -r, -t
        s = C @ r
        if b["ring"]:      # 親の輪と同じ向きに一周する順へそろえる
            q = meet(C, [x[3] for x in ch]) if "center" not in b else np.asarray(b["center"], float); b["hub"] = q; v = C - q; v = v - np.outer(v @ mp, mp); x = unit(v[0]); a = np.arctan2(v @ np.cross(mp, x), v @ x) % (2 * np.pi); g = np.diff(np.r_[a, a[0] + 2 * np.pi]) % (2 * np.pi)
            if abs(g.sum() - 2 * np.pi) > 1e-3:
                if abs((2 * np.pi - g).sum() - 2 * np.pi) > 1e-3: wrong(b["say"], f"子が、中心 {pt(cp + (q - cp) - mp * ((q - cp) @ mp))} のまわりに to の順で並んでいません。一周する順に書いてください（たとえば {'・'.join(b['names'][i] for i in np.argsort(a))}）")
                b["names"].reverse(); ch.reverse(); C = C[::-1]; [b.__setitem__(z, b[z][:-1][::-1] + b[z][-1:]) for z in ("webs", "w", "wide")]
        elif (np.diff(s) <= 0).any(): i = int(np.argmin(np.diff(s))); wrong(b["say"], f"子「{b['names'][i]}」と「{b['names'][i + 1]}」が、to の順に並んでいません。並んでいる順に書いてください")
        def cut(x, name, start, end):
            k, q, c, m = x; w = f"{b['say']} の「{name}」の{end}の輪"; reach = k.get("reach") or size; st = np.asarray(k["start"], float) if "start" in k else start; look = k.get("look", "外"); m0 = unit(m); h = R.ring_height(tree, c, m0, flat(st, m0), reach, q["line"], q.get("snap", 0.)) if "line" in q else 0.
            if abs(unit(st) @ m0) > .98: wrong(w, "start が輪の向きと平行です。start を省くか、輪の面に沿う向きにしてください")
            o = Ring(tree, c, m0, st, reach, look, h, w); o.name = name; k.setdefault("start", o.t.tolist()); return o
        P = cut((kp, qp, cp, mp), b["from"], t, "終わり"); inner = lambda x: mp * (unit(x[3]) @ flat(x[2] - b["hub"], mp)) - flat(x[2] - b["hub"], mp) * (unit(x[3]) @ mp); S = [cut(x, c, inner(x) if b["ring"] else t, "始め") for x, c in zip(ch, b["names"])]; b["P"], b["S"], b["t"] = P, S, t; P.r_ax = r
        b["mid"] = [x.c - x.m * min(.6 * float(np.linalg.norm(x.c - P.c)), max(float((x.c - P.c) @ x.m), 0.) if b["ring"] else np.inf) for x in S]      # 親の輪の芯から子の輪の芯へ曲がって入る道の、曲がり角（子の筒を手前へ延ばした所）
        for x, y in list(zip(S, S[1:])) + ([(S[-1], S[0])] if b["ring"] else []):
            u = unit(y.c - x.c); g = float(((y.P - x.c) @ u).min() - ((x.P - x.c) @ u).max())
            if g < -.15 * min(x.r, y.r): wrong(b["say"], f"子「{x.name}」と「{y.name}」の始めの輪が重なっています（{-g * 1000:.1f}mm）。輪が股より親の側にあるか、隣の筒まで拾っています。輪を股の先へ動かすか、reach を小さくするか、\"look\": \"内\" を書いてください")
        e = float(np.mean([x.L[-1] / tubes[ids[c]]["n"] for x, c in zip(S, b["names"])])); b["W"], b["s"], b["log"] = [], [], []; N = kp["n"]; half = .5 * P.L[-1] / N
        if b["ring"]: radial(tree, b, C, mp, P, S, e, size, [tubes[ids[c]]["n"] for c in b["names"]], N)
        lean = [] if b["ring"] else [float(flat(t, unit(y.c - x.c)) @ r) for x, y in zip(S, S[1:])]; hollow = 0 if len(lean) < 2 or abs(lean[-1] - lean[0]) < .8 else -1 if lean[-1] > lean[0] else 1
        for i, web in enumerate(b["webs"] if not b["ring"] else ()):
            w = f"{b['say']} の「{S[i].name}」と「{S[i + 1].name}」の股"; W = saddle(tree, P, S[i], S[i + 1], t, web, w, size, hollow)
            for x in (S[i], S[i + 1]):
                d = float((x.c - W["apex"]) @ x.m)
                if d <= 0: wrong(w, f"「{x.name}」の始めの輪が、股の頂 {pt(W['apex'])} より親の側にあります。輪を {-d * 1000 + 2:.0f}mm 以上、先へ動かしてください")
            z, moved = place(tree, W, web, b["avoid"], e, half * b["wide"][i], w); b["W"].append(W); b["s"].append(z); b["log"].append(dict(股=f"{S[i].name}・{S[i + 1].name}", 頂=pt(W["apex"]), 股をまたぐ辺=b["w"][i], 横幅=b["wide"][i], 極の割合=dict(前=round(z[0] / W["len"][0][-1], 3), 後ろ=round(z[1] / W["len"][1][-1], 3)), **({"避けてずらしたmm": moved} if any(moved) else {})))
        # 親の輪：股の道が着く所に、帯の両端の列を合わせる
        n = [tubes[ids[c]]["n"] for c in b["names"]]; b["total"], J, web, base, b["mid_f"], b["hub_i"] = around(b["w"], b["wide"], n) if b["ring"] else (*cycles(b["w"], b["wide"], n), [], None); b["J"], b["web"], b["base"] = J, web, base; at = {a: i for i, a in enumerate(J)}; col, fr = [], []
        for i, W in enumerate(b["W"]):
            for k, a in ((0, 0), (1, -1))[:len(W["path"])]:
                f = P.frac(W["path"][k][-1]); h = .5 * b["wide"][i] / N if not b["ring"] else b["hw"][i] / P.L[-1]; L_, R_ = (-h, h) if k == 0 else (h, -h); col += [at[int(web[i][a, 0])]]; fr += [f + L_]
                if b["wide"][i]: col += [at[int(web[i][a, -1])]]; fr += [f + R_]
        if len(J) != N: raise AssertionError((len(J), N))
        ends[b["from"], "終わり"] = spread(col, fr, N, f"{b['say']} の「{P.name}」の終わりの輪")
        for i, x in enumerate(S):      # 子の輪：隣の子の側に、股の列の中央を合わせる
            at = {a: q for q, a in enumerate(base[i])}; col, fr = [], []
            if b["ring"]:      # 中心の側の角は、子の筒の内側（中心へ向いた側）に置く
                o = flat(x.c - b["hub"], mp); f = x.toward(mp * (x.m @ o) - o * (x.m @ mp)); pin = {int(web[i][-1, 0]): f, int(web[i][0, 0]): f - b["w"][i] / n[i], int(web[i - 1][0, -1]): f + b["w"][i - 1] / n[i]}; b["pins"][i] = pin; ends[x.name, "始め"] = spread([at[a] for a in pin], list(pin.values()), n[i], f"{b['say']} の「{x.name}」の始めの輪"); continue
            for q, o, c, sg in ((i, i + 1, 0, 1), (i - 1, i - 1, -1, -1)):
                if not 0 <= q < len(b["W"]): continue
                f = x.toward(S[o].c - x.c); h = .5 * b["w"][q] / n[i]; col += [at[int(web[q][0, c])], at[int(web[q][-1, c])]]; fr += [f - sg * h, f + sg * h]
            ends[x.name, "始め"] = spread(col, fr, n[i], f"{b['say']} の「{x.name}」の始めの輪")
    p, log, part = None, [], {}
    for i, k in enumerate(tubes):
        k = dict(k); more = k.pop("steps", ()); name = k.get("name")
        try: o, r = R.tube(tree, **k, _ends=(ends.get((name, "始め")), ends.get((name, "終わり"))))
        except ValueError as e: raise ValueError(f"{say[i]}: {e}") from e
        r["ずれmm"] = R.gap(o, V, T, _tree=full); o = R.work(o, more, full, f"{say[i]} の steps の"); o0 = 0 if p is None else len(p.V); m = r["段"] * r["列"]; part[i] = (o0, r["段"], r["列"], o.V.copy(), [list(f) for f in o.F]); p = o if p is None else p.add(o); log.append(dict({"name": name} if name else {}, **r))
    _apart(B, ids, part)
    out = [join(p, tree, full, b, ids, part, V, T) for b in B]
    return p, log, out


def meet(C, D):
    """子の輪の中心 C と向き D から、筒の軸が集まる点を求める。軸が平行なら、中心の平均になる"""
    C, D = np.asarray(C, float), unit(np.asarray(D, float)); A = np.eye(3) - D[:, :, None] * D[:, None, :]; e = .02 * len(C); return np.linalg.solve(A.sum(0) + e * np.eye(3), np.einsum("kij,kj->i", A, C) + e * C.mean(0))


def layout(b, tubes, ids):
    """子の並び方を輪の中心から見分ける → 放射状なら True。横一列（少し曲がっていてもよい）なら False"""
    if len(b["to"]) < 3: return False
    A = np.array([x["at"] for x in tubes[ids[b["from"]]]["rings"]], float); q = tubes[ids[b["from"]]]["rings"][-1]; m = unit(np.asarray(q.get("normal", A[-1] - A[-2]), float)); C = np.array([tubes[ids[c]]["rings"][0]["at"] for c in b["to"]], float); v = C - C.mean(0); v = v - np.outer(v @ m, m); _, _, U = np.linalg.svd(v); s, t = v @ U[0], v @ U[1]; g = np.diff(np.sort(s))
    if np.abs(t).max() <= .5 * g.min(): return False
    v = C - A[-1]; v = v - np.outer(v @ m, m); x = unit(v[0] + 1e-12); a = np.sort(np.arctan2(v @ np.cross(m, x), v @ x)); return bool(np.diff(np.r_[a, a[0] + 2 * np.pi]).max() < np.radians(150))      # 親の芯を取り囲んでいる


def _depth(B, j):
    up = next((i for i, b in enumerate(B) if B[j]["from"] in b["to"]), None); return 0 if up is None else 1 + _depth(B, up)


def _apart(B, ids, part):
    """同じ分かれ目につながる筒どうしが、交わっていないか"""
    for b in B:
        q = [b["from"], *b["names"]]
        for i in range(len(q)):
            for j in range(i + 1, len(q)):
                (_, _, _, X, F), (_, _, _, Y, G) = part[ids[q[i]]], part[ids[q[j]]]; z = crossings(X, F, Y, G) if all(len(f) == 4 for f in F + G) else []
                if len(z): wrong(b["say"], f"筒「{q[i]}」と「{q[j]}」が交わっています（{len(z)}組、{pt(np.mean(z, 0))} のあたり）。輪の at・reach を確かめるか、\"look\": \"内\" を書いてください")


def join(p, tree, full, b, ids, part, V, T):
    """分かれ目1つの網目を作り、筒の縁へつなぐ"""
    from . import retopo as R
    shoot = R.shoot; o, rows, N, *_ = part[ids[b["from"]]]; P = o + (rows - 1) * N + np.arange(N); C = [part[ids[c]][0] + np.arange(part[ids[c]][2]) for c in b["names"]]; r0, r1 = b["rows"]; n = [len(c) for c in C]; t = b["t"]
    # 帯と極の、始めの位置
    G = np.zeros((b["total"], 3)); fixed, soft = np.zeros(b["total"], bool), np.zeros(b["total"], bool); at = {a: i for i, a in enumerate(b["J"])}; rP = P[_turn(b, p.V[P], b["J"], at)]
    for i, (W, (so, si)) in enumerate(zip(b["W"], b["s"]) if b["ring"] else ()):
        w, m = b["w"][i], b["wide"][i]; q = b["web"][i]; c0, c1 = b["corner"][i], b["corner"][(i + 1) % len(C)]
        for a in range(w + 1):
            f = a / w; y = along(W, (1 - f) * so + f * si)[0]; e = (1 - f) * b["hw"][i] + f * .5 * float(np.linalg.norm(c1 - c0))
            for c in range(m + 1): x = 2 * c / m - 1 if m else 0.; G[q[a, c]] = y + W["u"] * e * x if a < w else (1 - x) / 2 * c0 + (1 + x) / 2 * c1 if m else b["hub"]; soft[q[a, c]] = True
        fixed[q[0, 0]] = fixed[q[0, m]] = True
    for i, (W, (sf, sb)) in enumerate(zip(b["W"], b["s"]) if not b["ring"] else ()):
        w, m = b["w"][i], b["wide"][i]; Y = along(W, np.linspace(sf, -sb, w + 1)); q = b["web"][i]
        for a in range(w + 1):
            e = .5 * m * b["P"].L[-1] / N if a in (0, w) else .5 * min(m * b["P"].L[-1] / N, .5 * float(((p.V[C[i + 1]] - W["apex"]) @ W["u"]).min() - ((p.V[C[i]] - W["apex"]) @ W["u"]).max()) if m else 0); e = max(e, 0)
            for c in range(m + 1): G[q[a, c]] = Y[a] + W["u"] * (e * (2 * c / m - 1) if m else 0); soft[q[a, c]] = True
        for a in (0, w): fixed[q[a, 0]] = fixed[q[a, m]] = True
    k = np.flatnonzero(fixed); size = float(np.linalg.norm(np.ptp(np.concatenate([p.V[P]] + [p.V[c] for c in C]), axis=0))); most = float(b.get("most", .3 * size)); z, hit = tree.near(G[k]); thick = float(b.get("thick", 0.))
    if thick: O = np.zeros_like(G); [O.__setitem__(q.ravel(), W["core"]) for W, q in zip(b["W"], b["web"])]; d = tree.normal(hit); d = d * np.where(((z - O[k]) * d).sum(1) < 0, -1, 1)[:, None]; a = shoot(tree, z + d * thick, -d, thick)[0]; z = z + d * np.where(np.isfinite(a), thick - a, 0)[:, None]      # 裏地に載った極を、いちばん外の面へ出す
    G[k] = z
    # 残りの点の始めの位置：筒の芯から外へ見て、表面に載せる
    def cast(S, Y):
        d = Y - S; l = np.linalg.norm(d, axis=1); h = shoot(tree, S, d / np.maximum(l, 1e-12)[:, None], float(l.max()) + most)[0]; ok = np.isfinite(h) & (h < 2.5 * l) & (l > 1e-9); return np.where(ok[:, None], S + d * (h / np.maximum(l, 1e-12))[:, None], Y)
    turn = [c[_turn(b, p.V[c], b["base"][i], None, G, i)] for i, c in enumerate(C)]; col = {a: j for a, j in at.items()}; f = r0 / (r0 + r1); core = np.repeat(b["P"].c[None], b["total"], 0); mid_c = lambda i, s: (1 - s) ** 2 * b["P"].c + 2 * s * (1 - s) * b["mid"][i] + s * s * b["S"][i].c
    for i, q in enumerate(turn):
        for a, v in zip(b["base"][i], q):
            if not soft[a]: core[a] = mid_c(i, f); G[a] = cast(core[a][None], ((1 - f) * p.V[rP[col[a]]] + f * p.V[v])[None])[0]
    for W, q in zip(b["W"], b["web"]): core[q.ravel()] = W["core"]
    if b["ring"]:      # 中心のかたまり：縁から均して置き、いちばん近い表面へ載せる。中の点から見ると、間に立つ脚の向こう側へ抜ける
        z = [q[-1] for q in b["web"]]; z = np.setdiff1d(np.unique(b["mid_f"] or [b["hub_i"]]), np.concatenate(z)); G[z] = b["hub"]; core[z] = b["W"][0]["core"]; soft[z] = True; E = {(int(x), int(y)) for f in b["mid_f"] for x, y in zip(f, f[1:] + f[:1])}; E |= {(y, x) for x, y in E}; near = {int(a): [y for x, y in E if x == a] for a in z}
        for _ in range(40):
            for a in near: G[a] = G[near[a]].mean(0)
        a = np.flatnonzero(soft & ~fixed); G[a] = tree.near(G[a])[0]
    # 点の並び：親の輪、間の段、分かれ目、子の間の段、子の輪
    X, F, own = [p.V[rP]], [], []; cnt = N; mid = []
    for i in range(1, r0): s = i / r0; J = np.array(b["J"]); X.append(cast((1 - s) * b["P"].c + s * core[J], (1 - s) * p.V[rP] + s * G[J])); mid.append(np.arange(cnt, cnt + N)); cnt += N
    X.append(G); J0 = cnt; cnt += b["total"]; lay = [np.arange(N), *mid, J0 + np.array(b["J"])]
    for x, y in zip(lay, lay[1:]): F += [[x[j], x[(j + 1) % N], y[(j + 1) % N], y[j]] for j in range(N)]
    for q in b["web"]: q = q + J0; F += [[q[a, c], q[a, c + 1], q[a + 1, c + 1], q[a + 1, c]] for a in range(q.shape[0] - 1) for c in range(q.shape[1] - 1)]
    F += [[J0 + a for a in f] for f in b["mid_f"]]; ring, held = [], [np.arange(N)]
    for i, c in enumerate(C):
        base = b["base"][i]; q = turn[i]; lay = [J0 + np.array(base)]
        for a in range(1, r1): s = a / r1; X.append(cast(np.repeat(mid_c(i, f + (1 - f) * s)[None], n[i], 0), (1 - s) * G[np.array(base)] + s * p.V[q])); lay.append(np.arange(cnt, cnt + n[i])); cnt += n[i]
        X.append(p.V[q]); lay.append(np.arange(cnt, cnt + n[i])); held.append(lay[-1]); cnt += n[i]; ring.append(q)
        for x, y in zip(lay, lay[1:]): F += [[x[j], x[(j + 1) % n[i]], y[(j + 1) % n[i]], y[j]] for j in range(n[i])]
    X = np.concatenate(X); fx = np.zeros(len(X), bool); fx[np.concatenate(held)] = True; fx[J0:J0 + b["total"]] = fixed; F = [[int(a) for a in f] for f in F]; X, lost = settle(tree, X, F, fx, most, thick)
    # 場所を書いていない極は、最後に表面の上を動かしてみて、いちばん狭い角が広がる方を使う。避ける所へ入る極は、元の場所に留める
    hold = fx.copy(); ends = {i: [(int(J0 + q[a, c]), side) for a, side in zip((0, -1), ("front", "back")[:len(b["W"][0]["path"])]) for c in (0, -1)] for i, q in enumerate(b["web"])}; free = [a for i, q in ends.items() for a, side in q if "pole" not in b["webs"][i] and side not in b["webs"][i]]; hold[free] = False; slid = False
    for _ in range(2 if free else 0):
        Y, gone = settle(tree, X, F, hold, most, thick, 21); near = np.zeros(len(free), bool)
        for v in b["avoid"]: d = Y[free] - np.asarray(v["at"], float); near |= (np.abs(d @ unit(np.asarray(v["normal"], float))) if "normal" in v else np.linalg.norm(d, axis=1)) < float(v["r"])
        if not near.any() or hold[free].all(): f0, f1 = faults(X, F), faults(Y, F); slid = bool((-int(f1["back"].sum()), f1["angle"].min()) > (-int(f0["back"].sum()), f0["angle"].min())); X, lost = (Y, gone) if slid else (X, lost); break
        hold[np.array(free)[near]] = True
    # 調べる
    say = b["say"]; f = faults(X, F); fold = folded(X, F); zz = crossings(X, F); c = X[np.asarray(F)].mean(1); trouble = []
    def spot(x):
        if b["ring"]: v = np.array([np.linalg.norm(W["path"][0] - x, axis=1).min() for W in b["W"]]); i = int(v.argmin()); return f"「{b['S'][i].name}」と「{b['S'][(i + 1) % len(C)].name}」の股の近く {pt(x)}"
        i = int(np.linalg.norm(np.array([w["apex"] for w in b["W"]]) - x, axis=1).argmin()); return f"「{b['S'][i].name}」と「{b['S'][i + 1].name}」の股の近く {pt(x)}"
    if lost.any(): trouble.append(f"元の表面に届かない点が {int(lost.sum())}（{spot(X[lost][0])}）。most を大きくするか、輪を分かれ目に近づけてください")
    if f["thin"].any(): trouble.append(f"つぶれた面が {int(f['thin'].sum())}（{spot(c[f['thin']][0])}）")
    if f["back"].any() or fold: x = c[f["back"]][0] if f["back"].any() else c[fold[0][0]]; trouble.append(f"裏返った面が {int(f['back'].sum())}、折り返した辺が {len(fold)}（{spot(x)}）")
    if len(zz): trouble.append(f"面どうしの交差が {len(zz)}組（{spot(zz[0])}）")
    if trouble and b.get("strict", True): wrong(say, "分かれ目を張れません。" + "、".join(trouble) + "。輪を股から離す、rows・webs の n・pole を変える、のどれかを試してください。\"strict\": false で、このままの形を図で見られます")
    # つなぐ
    real = np.full(len(X), -1); real[held[0]] = rP
    for q, a in zip(ring, held[1:]): real[a] = q
    new = np.flatnonzero(real < 0); real[new] = p._new(X[new]); name = f"分かれ目「{b['from']}」"; [p._face([real[a] for a in q], name, 0) for q in F]; P5 = []; s = Poly(X, F); from_ = {int(J0 + b["web"][i][a, c]): (i, "前" if a == 0 else "後ろ") for i in range(len(b["web"])) for a in (0, -1) for c in (0, -1)} if not b["ring"] else {**{int(J0 + q[-1, c]): (i, "中心") for i, q in enumerate(b["web"]) for c in (0, -1)}, **{int(J0 + q[0, c]): (i, "外") for i, q in enumerate(b["web"]) for c in (0, -1)}, int(J0 + b["hub_i"]): (0, "中心の奥")}
    for i, v in poles(s): w = from_.get(i, (None, "")); P5.append(dict(点=int(real[i]), 辺=v, 場所=pt(X[i]), 股="" if w[0] is None else b["log"][w[0]]["股"], 側=w[1]))
    for i, q in ends.items() if slid else ():      # 動いた後の極の割合
        for k, (z, _) in enumerate(b["log"][i]["極の割合"].items()): W = b["W"][i]; m = X[[a for a, side in q if side == ("front", "back")[k]]].mean(0); b["log"][i]["極の割合"][z] = round(float(W["len"][k][np.linalg.norm(W["path"][k] - m, axis=1).argmin()] / W["len"][k][-1]), 3)
    return dict(親=b["from"], 子=b["names"], 列=dict(親=N, 子=n), 股=b["log"], 極=P5, 極を動かした=slid, 面=len(F), ずれmm=R.gap(s, V, T, _tree=full), いちばん狭い角度=round(float(f["angle"].min()), 1), 辺の長さの比_最大=round(float(f["ratio"].max()), 1), 裏返った面=int(f["back"].sum()), 折り返した辺=len(fold), つぶれた面=int(f["thin"].sum()), 交差=len(zz), 表面に届かない点=int(lost.sum()))


def _turn(b, X, cyc, at=None, G=None, i=None):
    """輪の列 X を、分かれ目の並び cyc に合わせて回す量 → 並び順"""
    n = len(X); t = b["t"]
    if G is None: want = {at[int(b["web"][k][a, c])]: W["path"][0 if a == 0 else 1][-1] for k, W in enumerate(b["W"]) for a in (0, -1)[:len(W["path"])] for c in (0, -1)}
    elif b["ring"]: x = b["S"][i]; a = {v: k for k, v in enumerate(cyc)}; want = {a[v]: x.at(f) for v, f in b["pins"][i].items()}
    else:
        x = b["S"][i]; want = {}
        for q, c in ((i, 0), (i - 1, -1)):
            if 0 <= q < len(b["W"]):
                o = b["S"][i + 1 if q == i else i - 1]; f = x.toward(o.c - x.c); h = .5 * b["w"][q] / n * (1 if q == i else -1); a = {v: k for k, v in enumerate(cyc)}; want[a[int(b["web"][q][0, c])]] = x.at(f - h); want[a[int(b["web"][q][-1, c])]] = x.at(f + h)
    j = np.array(list(want)); Y = np.array(list(want.values())); k = min(range(n), key=lambda k: np.linalg.norm(X[(j + k) % n] - Y, axis=1).sum()); return (np.arange(n) + k) % n
