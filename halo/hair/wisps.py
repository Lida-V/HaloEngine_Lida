# Copyright (c) 2026 Lida
"""はね毛・後れ毛・細い房を、絵から1本ずつ拾う。"""
import numpy as np
from . import readart as R
from .readart import VIEW, Chart, plane, solid

U = 200                                                  # 調べるときの、目からあごまでの画素
HAIR = ("front", "side", "back")


def _disc(r): import cv2; n = max(1, int(round(r))); return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * n + 1,) * 2)


class Cell:
    """1つの向きの絵。k 髪の範囲・a 色（RGB）・u 目からあごまでの画素"""
    def __init__(s, S, view):
        import cv2
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None; e = U / S.u; im = Image.open(R.DIR / f"{S.sheet}.png").convert("RGB"); w = im.width // 4; i = VIEW[view]; im = np.asarray(im.crop((i * w, S.row * w, (i + 1) * w, (S.row + 1) * w))); m = [cv2.GaussianBlur(S.mask(view, n).astype(np.float32), (0, 0), .6) for n in (*HAIR, "tie", "skin")]
        ys, xs = np.nonzero(sum(m[:3]) > .5); g = int(.3 * S.u); s.x, s.y = max(0, xs.min() - g), max(0, ys.min() - g); x1, y1 = min(S.w, xs.max() + g), min(S.w, ys.max() + g); s.n = (int((x1 - s.x) * e), int((y1 - s.y) * e)); f = w / S.w; cut = lambda q: cv2.resize(q[s.y:y1, s.x:x1], s.n, interpolation=cv2.INTER_LINEAR); m = np.stack([cut(q) for q in m])
        s.e, s.S, s.view, s.sg = e, S, view, -1. if view == "back" else 1.; s.a = cv2.resize(im[int(s.y * f):int(y1 * f), int(s.x * f):int(x1 * f)], s.n, interpolation=cv2.INTER_AREA); s.part = m[:3].argmax(0); s.k = m[:3].sum(0) > .5; s.tie, s.skin = m[3] > .5, m[4] > .5
        n, l, q, _ = cv2.connectedComponentsWithStats((~s.k).astype(np.uint8), connectivity=4); s.k |= np.isin(l, 1 + np.flatnonzero(q[1:, 4] < (.035 * U) ** 2)); n, l, q, _ = cv2.connectedComponentsWithStats(s.k.astype(np.uint8)); s.k &= ~np.isin(l, 1 + np.flatnonzero(q[1:, 4] < (.04 * U) ** 2)); s.u = float(U)

    def unit(s, P): P = np.asarray(P, float); return np.stack([((P[..., 0] + .5) / s.e + s.x - s.S.x0[s.view] * s.S.w) / s.S.u * s.sg, (s.S.eye * s.S.w - (P[..., 1] + .5) / s.e - s.y) / s.S.u], -1)      # 画素 → 目盛り
    def px(s, Q): Q = np.asarray(Q, float); return np.stack([(Q[..., 0] * s.sg * s.S.u + s.S.x0[s.view] * s.S.w - s.x) * s.e - .5, (s.S.eye * s.S.w - Q[..., 1] * s.S.u - s.y) * s.e - .5], -1)


def _graph(m, d):
    """範囲 m の中を渡る道の費用。縁から離れた所（d が大きい所）ほど安いので、道は細い束の真ん中を通る → (費用の行列, 距離の行列, 画素, 画素の番号)"""
    from scipy.sparse import coo_matrix
    p = np.argwhere(m); n = np.full(m.shape, -1); n[tuple(p.T)] = np.arange(len(p)); I, J, C, L = [], [], [], []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        q = p + [dy, dx]; ok = (q >= 0).all(1) & (q < m.shape).all(1); i = np.flatnonzero(ok); j = n[tuple(q[ok].T)]; i, j = i[j >= 0], j[j >= 0]; w = (dy * dy + dx * dx) ** .5; I.append(i); J.append(j); L.append(np.full(len(i), w)); C.append(w / (.4 + .5 * (d[tuple(p[i].T)] + d[tuple(p[j].T)])) ** 1.6)
    I, J, C, L = (np.concatenate(v) for v in (I, J, C, L)); g = lambda w: coo_matrix((np.r_[w, w], (np.r_[I, J], np.r_[J, I])), shape=(len(p),) * 2).tocsr(); return g(C), g(L), p, n


def _path(pre, i):
    o = [i]
    while pre[o[-1]] >= 0: o.append(int(pre[o[-1]]))
    return o


def strands(c, m, r=.17, least=.12):
    """範囲 m の中の、幅 2r より細い所を、束ごとの道にする → [(道の画素 根元→先, 半幅の画素, 先が離れているか)]"""
    import cv2
    from scipy.sparse.csgraph import dijkstra
    u = c.u; core = cv2.morphologyEx(np.pad(m.astype(np.uint8), 60), cv2.MORPH_OPEN, _disc(r * u))[60:-60, 60:-60] > 0; thin = m & ~core; d = cv2.distanceTransform(np.pad(m.astype(np.uint8), 2), cv2.DIST_L2, 5)[2:-2, 2:-2]; n, l, q, _ = cv2.connectedComponentsWithStats(thin.astype(np.uint8), connectivity=8); near = cv2.dilate(core.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0; out = []
    for i in range(1, n):
        if q[i, 4] < (.05 * u) ** 2 or max(q[i, 2:4]) < least * u: continue
        x, y, w, h = q[i, :4]; s = np.s_[y:y + h, x:x + w]; t = l[s] == i; C, L, p, num = _graph(t, d[s]); touch = t & near[s]; g, lt = cv2.connectedComponents(cv2.dilate(touch.astype(np.uint8), np.ones((5, 5), np.uint8))); lt = lt * touch; roots = [num[lt == j] for j in range(1, g)]; roots = [a for a in roots if len(a) > 2]; full = lambda o: p[o][:, ::-1] + [x, y]
        free = not roots
        if free: roots = [np.array([int(p[:, 0].argmin())])]      # 太い所に付いていない範囲（色の違う束など）は、いちばん上を根元、いちばん下を最初の先にする
        D, _, _ = dijkstra(L, directed=False, indices=np.concatenate(roots), min_only=True, return_predecessors=True); P0, pre, _ = dijkstra(C, directed=False, indices=np.concatenate(roots), min_only=True, return_predecessors=True); done = np.zeros(len(p), bool); width = d[s][tuple(p.T)]
        def take(o, loose, own=0):
            o = np.asarray(o)[::-1]; e = np.zeros(t.shape, np.uint8)
            for a, b in zip(o, width[o]): cv2.circle(e, tuple(map(int, p[a][::-1])), int(np.ceil(b * 1.15 + 1)), 1, -1)
            done[e[tuple(p.T)] > 0] = True; out.append((full(o), width[o], loose, own, free))
        if len(roots) > 1:      # 両端が本体に付いている弧
            top = sorted(roots, key=lambda a: p[a, 0].mean()); a0 = top[0]; DL = dijkstra(L, directed=False, indices=a0, min_only=True); _, pr, _ = dijkstra(C, directed=False, indices=a0, min_only=True, return_predecessors=True)
            for b in top[1:]:
                k = b[width[b].argmax()]
                if DL[b].min() > max(.35 * u, 5 * np.median(width)): take(_path(pr, int(k)), False)
        while True:
            e = np.where(done, -1, D); j = int((p[:, 0] if free and not done.any() else e).argmax())
            if e[j] < least * u: break
            o = _path(pre, j); own = next((a for a, b in enumerate(o) if done[b]), len(o)); seg = p[o[:max(own, 1)]]; ln = np.linalg.norm(np.diff(seg, axis=0), axis=1).sum()
            if ln < max(least * u, 1.1 * width[o[min(own, len(o) - 1)]]): done[np.linalg.norm(p - p[j], axis=1) < max(3, .04 * u)] = True; continue
            take(o, True, len(o) - own)      # own：ほかの束と分かれる所の番号
    return out, core


def _fair(P, w, u, m=40):
    """画素の道 → なめらかな m 点の道と、半幅。両端は動かさない"""
    from scipy.ndimage import gaussian_filter1d
    P = np.asarray(P, float); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; n = max(24, int(d[-1])); g = np.linspace(0, d[-1], n); Q = np.stack([np.interp(g, d, v) for v in (*P.T, w)], 1); s = min(.06 * u, n / 7); a = np.clip(np.minimum(np.arange(n), np.arange(n)[::-1]) / s, 0, 1)[:, None]; R = gaussian_filter1d(gaussian_filter1d(Q, s, axis=0, mode="nearest"), s / 2, axis=0, mode="nearest"); Q = Q * (1 - a) + R * a; i = np.linspace(0, n - 1, m); return np.stack([np.interp(i, np.arange(n), v) for v in Q.T], 1)


def _inward(c, d, p, t, r=.35, go=.22):
    """束の端 p の先を、どちらへ延ばせば髪の中に隠れるか（目盛りの上の単位ベクトル）。まず、まっすぐ続く向き t を試し、髪の外へ出るなら、太い方へ曲げる"""
    k = int(r * c.u); x, y = map(int, p); a, b = max(0, x - k), max(0, y - k); s = d[b:y + k + 1, a:x + k + 1].astype(float) ** 2; g = np.mgrid[b:b + s.shape[0], a:a + s.shape[1]]; m = max(s.sum(), 1e-6); v = c.unit([(g[1] * s).sum() / m, (g[0] * s).sum() / m]) - c.unit(p); v, t = (x / max(np.linalg.norm(x), 1e-6) for x in (v, c.unit(t) - c.unit([0, 0])))
    for w in (0, .4, .8, 1.5, 9):
        q = t + w * v; q = q / max(np.linalg.norm(q), 1e-6); a, b = c.px(c.unit(p) + go * q).round().astype(int)
        if 0 <= b < d.shape[0] and 0 <= a < d.shape[1] and d[b, a] > .05 * c.u: break
    return q


def _base(d, p, r):
    """束の付け根から、太い所の中へ、厚みが r になるまでたどった道（根元 → 付け根）。はねの付け根の広がりを読む"""
    o = [np.asarray(p, int)]
    while d[o[-1][1], o[-1][0]] < .92 * r and len(o) < 2.2 * r:
        x, y = o[-1]; s = np.s_[max(0, y - 2):y + 3, max(0, x - 2):x + 3]; q = np.unravel_index(int(d[s].argmax()), d[s].shape); n = np.array([max(0, x - 2) + q[1], max(0, y - 2) + q[0]])
        if (n == o[-1]).all(): break
        o.append(n)
    o = np.array(o[::-1]); return o[:-1], d[o[:-1, 1], o[:-1, 0]]


def ink_lines(c, dark=9.):
    """髪の中の線画の線：まわりより暗い、細い筋"""
    import cv2
    g = cv2.cvtColor(c.a, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32); g = np.where(c.k, g, np.median(g[c.k])).astype(np.float32); h = cv2.morphologyEx(g, cv2.MORPH_CLOSE, _disc(.028 * c.u)) - g; m = (h > dark) & c.k; n, l, q, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8); return np.isin(l, 1 + np.flatnonzero(np.maximum(q[1:, 2], q[1:, 3]) > .16 * c.u))


def odd_colour(c, far=16.):
    """髪の地の色と、色みの違う所（内側の色・差し色）"""
    import cv2
    q = cv2.cvtColor(cv2.medianBlur(c.a, 5), cv2.COLOR_RGB2LAB).astype(np.float32); base = np.array([np.median(q[c.k & (abs(q[..., 0] - v) < 22)][:, 1:], 0) if (c.k & (abs(q[..., 0] - v) < 22)).sum() > 200 else np.median(q[c.k][:, 1:], 0) for v in range(0, 256, 8)]); b = np.stack([np.interp(q[..., 0], np.arange(0, 256, 8), base[:, i]) for i in (0, 1)], -1); e = np.linalg.norm(q[..., 1:] - b, axis=-1); g = np.where(c.k, q[..., 0], np.median(q[c.k][:, 0])).astype(np.float32); d = b - 128; share = ((q[..., 1:] - 128) * d).sum(-1) / np.maximum((d * d).sum(-1), 16); e[(cv2.morphologyEx(g, cv2.MORPH_CLOSE, _disc(.03 * c.u)) - g > 12) | (q[..., 0] > 236) & (share > .1)] = 0      # 線画の線と、つやの白は、色の違いに数えない
    m = cv2.morphologyEx(cv2.morphologyEx(((e > far * .6) & c.k).astype(np.uint8), cv2.MORPH_CLOSE, _disc(.03 * c.u)), cv2.MORPH_OPEN, _disc(.012 * c.u)); n, l, _, _ = cv2.connectedComponentsWithStats(m, connectivity=8); g = np.bincount(l.ravel(), (e > far).ravel(), minlength=n) / np.maximum(np.bincount(l.ravel(), minlength=n), 1); g[0] = 0; return (g > .25)[l] & c.k


def find(c, r=.17, least=.12, inner=False):
    """1つの向きの絵から、細い束を拾う → [{line, half, loose, kind, px}]。line は目盛り（根元 → 先）、half は半幅"""
    import cv2
    L = []; thick = cv2.distanceTransform(np.pad(c.k.astype(np.uint8), 2), cv2.DIST_L2, 5)[2:-2, 2:-2]
    odd = odd_colour(c); share = odd.sum() / max(c.k.sum(), 1)
    if .004 < share < .5: L += [(*q, "色") for q in strands(c, odd, 1.8 * r, least)[0]]      # 色の違う束は、太くても1本
    L += [(*q, "外形") for q in strands(c, c.k, r, least)[0]]
    if inner: L += [(*q, "線") for q in strands(c, cv2.morphologyEx((c.k & ~ink_lines(c)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0, .13, .16)[0]]
    wide_ = lambda v: 2 * float(np.percentile(v, 80)) / c.u; skin = cv2.dilate(c.skin.astype(np.uint8), _disc(.05 * c.u)) > 0; out, used = [], np.zeros(c.k.shape, np.uint8); size = lambda x: np.linalg.norm(np.diff(x[0][x[3]:], axis=0), axis=1).sum()
    for p, w, loose, own, free, kind in sorted(L, key=lambda x: (x[5] == "線", -size(x))):      # 長くたどれた道から取る
        q, v = p[own:], w[own:]; rise = q[0, 1] - q[-1, 1]
        if free and rise > .25 * c.u: q, v, p, w = q[::-1], v[::-1], p[::-1], w[::-1]; own, tail = 0, own; p, w = p[:len(q)], w[:len(q)]; loose = False      # 髪は上から下へ垂れる
        low = int(q[:, 1].argmax())
        if not loose and q[low, 1] - q[-1, 1] > .2 * c.u: k = low + int(np.argmax(q[low, 1] - q[low:, 1] > .08 * c.u)); q, v = q[:k], v[:k]      # いちばん下からまた上へ戻る所は、ほかの束の縁
        if c.view == "front" and wide_(v) < .09 and skin[tuple(q.T[::-1])].mean() > .5 and abs(q[0, 1] - q[-1, 1]) < .5 * abs(q[0, 0] - q[-1, 0]) and 0 < c.unit(q[len(q) // 2])[1] < .5: continue      # 眉
        if c.view != "front" and np.percentile(v, 80) < .045 * c.u and skin[tuple(q.T[::-1])].mean() > .6: continue      # 耳やうなじの線を、髪と読み違えた所
        if c.view != "side" and c.unit(q[0])[1] < -1.5 and abs(q[0, 1] - q[-1, 1]) < .45 * abs(q[0, 0] - q[-1, 0]): continue      # 体の陰から出た後ろ髪の、切れ目に沿った横の線
        inside = used[tuple(q.T[::-1])] > 0; long, wide = np.linalg.norm(np.diff(q, axis=0), axis=1).sum() / c.u, wide_(v)
        if inside.mean() > .5 or long < least or kind == "色" and (long < .45 or wide < .05 and long < .8) or not loose and long < 6 * wide: continue      # 途中がつながっているだけの太い所と、線のにじみは、束ではない
        n = len(q) - int(np.argmin(inside[::-1])) if inside[-1] else len(q)
        if n < len(q) - .12 * c.u and loose: q, v = q[:n + int(.08 * c.u)], v[:n + int(.08 * c.u)]      # 先がほかの束に重なっている所は、重なりの始まりで終える
        joint_ = q[0].copy(); joint = c.unit(q[0]) if own else None; part = int(np.bincount(c.part[tuple(q.T[::-1])], minlength=3).argmax())
        if own:      # 分かれた束は、幹へ向かってまっすぐ延ばし、幹の中から始める
            t = q[min(len(q) - 1, int(.10 * c.u))] - q[0]; t = t / max(np.linalg.norm(t), 1e-6); b = np.arange(int(.14 * c.u), 0, -1)[:, None]; q = np.concatenate([q[0] - t * b, q]); v = np.r_[np.full(len(b), v[0]), v]
        if kind == "外形" and not own and not free and v[:6].max() > .08 * c.u:      # 付け根へ向けて広がるはね毛だけ。細い後れ毛は、細いまま
            b, bw = _base(thick, q[0], r * c.u)
            if len(b): q, v = np.concatenate([b, q]), np.r_[bw, v]
        f = _fair(q, v, c.u); near = [(float((np.linalg.norm(c.px(o["line"]) - joint_, axis=1) - o["half"] * c.u).min()), o["key"]) for o in out if own and o["mask"][max(0, int(joint_[1]) - 12):int(joint_[1]) + 13, max(0, int(joint_[0]) - 12):int(joint_[0]) + 13].any()]; on = min(near)[1] if near else None; mask = np.zeros_like(used)
        for a, b in zip(p[own:], w[own:]): cv2.circle(mask, tuple(map(int, a)), int(np.ceil(b)) + 1, 1, -1)
        used |= mask; out.append(dict(line=c.unit(f[:, :2]), half=f[:, 2] / c.u, loose=loose, kind=kind, joint=joint, part=part, core=_inward(c, thick, q[0], q[0] - q[min(len(q) - 1, int(.1 * c.u))]), sink=None if loose else _inward(c, thick, q[-1], q[-1] - q[-min(len(q), int(.1 * c.u))]), on=on, key=(c.view, len(out)), mask=mask > 0))
    return _chain(out)


def cover(c, charts, h, L):
    """もう作ってある束が、この向きの絵で覆う所 → [(範囲, 太さの目安)]"""
    import cv2
    out = []
    for l in L:
        if l.get("blank"): continue
        A, B = (np.asarray(l[q], float) for q in (("L", "R") if "L" in l else ("PL", "PR") if "PL" in l and l["view"] == c.view else ("A", "B")))
        if A.shape[1] == 2 and l["view"] != c.view: q = charts[l["view"]]; A, B = (solid(h, *np.moveaxis(q(x), -1, 0)) for x in (A, B))
        A, B = (x if x.shape[1] == 2 else plane(x, c.view) for x in (A, B)); t = np.linspace(0, 1, 40); f = lambda M: np.stack([np.interp(t, np.linspace(0, 1, len(M)), M[:, i]) for i in (0, 1)], 1); A, B = f(A), f(B)
        for g in ((1, -1) if l.get("mirror") and c.view != "side" else (1,)):
            m = np.zeros(c.k.shape, np.uint8); a, b = (c.px(x * [g, 1]).round().astype(np.int32) for x in (A, B))
            for i in range(39): cv2.fillConvexPoly(m, cv2.convexHull(np.stack([a[i], a[i + 1], b[i + 1], b[i]])), 1)
            out.append((m > 0, float(np.percentile(np.linalg.norm(A - B, axis=1), 70))))
    return out


def _made(charts, h, L):
    """作ってある束の面の点 (N,3)"""
    o = [np.zeros((0, 3))]; t = np.linspace(0, 1, 24)
    for l in L:
        if l.get("blank"): continue
        A, B = (np.asarray(l[q], float) for q in (("L", "R") if "L" in l else ("A", "B"))); A, B = (x if x.shape[1] == 3 else solid(h, *np.moveaxis(charts[l["view"]](x), -1, 0)) for x in (A, B)); A, B = (np.stack([np.interp(t, np.linspace(0, 1, len(x)), x[:, i]) for i in range(3)], 1) for x in (A, B))
        o += [q * [1, g, 1] for g in ((1, -1) if l.get("mirror") else (1,)) for q in (A + (B - A) * k for k in (0, .25, .5, .75, 1))]
    return np.concatenate(o)


def _tips(charts, view, h, L):
    """作ってある束の先の (場所, 向き, この向きの絵から作った物か)"""
    o = []
    for l in L:
        if l.get("blank"): continue
        A, B = (np.asarray(l[q], float) for q in (("L", "R") if "L" in l else ("A", "B"))); M = (A + B) / 2; M = M if M.shape[1] == 3 else solid(h, *np.moveaxis(charts[l["view"]](M), -1, 0)); Q = plane(M, view); k = max(1, len(Q) // 5); d = Q[-1] - Q[-1 - k]
        for g in ((1, -1) if l.get("mirror") and view != "side" else (1,)): o.append((Q[-1] * [g, 1], d * [g, 1] / max(np.linalg.norm(d), 1e-6), l["view"] == view))
    return o


def sort(c, W, D, T=(), chart=None, most=.55):
    """拾った束を分ける → (まだ無い束, 太い束の上に載っている束, もう先まで作ってある束)。色の違う束は、同じくらいの太さの束が覆っているときだけ、済みとみなす"""
    full = np.any([m for m, _ in D], 0) if D else np.zeros(c.k.shape, bool); new, over, made = [], [], []
    for w in W:
        m = w["mask"]; n = max(m.sum(), 1); thick = 2 * float(np.percentile(w["half"], 80)); own = max([(m & a).sum() / n for a, b in D if b < 3 * thick] or [0]); P = w["line"]; x, y = c.px(P[16:]).round().astype(int).T; any_ = full[y.clip(0, m.shape[0] - 1), x.clip(0, m.shape[1] - 1)].mean()      # 先の側が、もう作ってある束に載っているか
        d = P[-1] - P[-12]; d = d / max(np.linalg.norm(d), 1e-6); inner = chart.cv.pointPolygonTest(chart.poly, tuple(map(float, P[-1])), True) > -.05      # かさより外へ出た先は、ほかの向きの絵から作った束では出ない
        same = any(np.linalg.norm(P[-1] - t) < .15 and d @ e > .7 if here else inner and abs(P[-1, 0] - t[0]) < .3 and abs(P[-1, 1] - t[1]) < .13 and d @ e > .75 for t, e, here in T)
        x, y = c.px(P).round().astype(int).T; sunk = thick < .07 and full[y.clip(0, m.shape[0] - 1), x.clip(0, m.shape[1] - 1)].mean() > .4      # 糸のように細く、半分近くが、もう作ってある束の中に沈む
        if w["kind"] != "色" and w["loose"] and same or sunk: made.append(w)
        elif (own if w["kind"] == "色" else any_) < most: new.append(w)
        else: over.append(w)
    return new, over, made


def tint(c, w, n=9):
    """束の色を、根元から先へ n か所（RGB）。1か所も読めなければ nan"""
    q = c.px(w["line"]); r = w["half"] * c.u; o = []; fit = .45 * float(r.max()); edge = 0 if w["loose"] else 2; low = 65 if r.max() > .035 * c.u else 85      # 細い先は線画の線しか写らないので、太い所の色を延ばす
    for i in range(n):
        s = slice(int(i * len(q) / n), int((i + 1) * len(q) / n)); e = []; thin = w["loose"] and i > .65 * n
        for p, a in zip(q[s], r[s]):
            if thin and a < fit: continue
            k = max(1, int(a * .55)); y, x = int(p[1]), int(p[0]); b = np.s_[max(0, y - k):y + k + 1, max(0, x - k):x + k + 1]; e.append(c.a[b].reshape(-1, 3)[c.k[b].ravel()])
        e = np.concatenate(e).astype(float) if e else np.zeros((0, 3)); e = e[e.min(1) < 246]
        if len(e) < 3 or i >= n - edge: o.append([np.nan] * 3); continue      # 先がほかの束に付いている所は、その束の色が混じる
        y = e @ [.3, .59, .11]; o.append(np.median(e[y >= np.percentile(y, low)], 0))
    o = np.array(o, float); g = np.arange(n); ok = np.isfinite(o[:, 0])
    if not ok.any(): return o
    o = np.stack([np.interp(g, g[ok], v[ok]) for v in o.T], 1); i = np.abs(o[:, None] - o[None]).sum(-1); j = np.abs(g[:, None] + [-1, 0, 1]); j = np.where(j >= n, 2 * n - 2 - j, j); return o[j[g, np.array([i[k][:, k].sum(1).argmin() for k in j])]]      # 1か所だけの色は、両どなりにそろえる


def _lab(c): import cv2; return cv2.cvtColor(np.asarray(c, np.float32).reshape(1, -1, 3) / 255, cv2.COLOR_RGB2LAB)[0]


def _chain(W):
    """線画の線で途切れた、同じ色の束をつなぐ：片方の先のすぐ下から、もう片方が同じ向きに始まる"""
    go = lambda w, a, b: (lambda d: d / max(np.linalg.norm(d), 1e-6))(w["line"][b] - w["line"][a]); again = True
    while again:
        again = False
        for a in W:
            b = next((b for b in W if b is not a and a["kind"] == b["kind"] == "色" and b["on"] is None and np.linalg.norm(b["line"][0] - a["line"][-1]) < .2 and go(a, -10, -1) @ go(b, 0, 9) > .5), None)
            if b is None: continue
            P, r = np.concatenate([a["line"], b["line"]]), np.r_[a["half"], b["half"]]; d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; g = np.linspace(0, d[-1], 40); a.update(line=np.stack([np.interp(g, d, x) for x in P.T], 1), half=np.interp(g, d, r), loose=b["loose"], sink=b["sink"], mask=a["mask"] | b["mask"]); W = [w for w in W if w is not b]; again = True; break
    return W


def _far(a, b, tip=.16, root=.7):
    """別々の向きの2本が、同じ束に見えるか。高さ・太さ・色の食い違い（1 を超えたら別の束）"""
    A, B, f, g = a["line"], b["line"], a["f"], b["f"]; dz = abs(A[-1, 1] - B[-1, 1]); e = (dz / tip) ** 2 * .6 + (abs(A[0, 1] - B[0, 1]) / root) ** 2 * .3
    e += ((f[0] - g[0]) / 1.1) ** 2 * .3 + (0 if f[3] or g[3] or not np.isfinite(f[1] + g[1]) else (f[1] - g[1]) ** 2 + (f[2] - g[2]) ** 2) / 22 ** 2 * .5; return float(e + .25 * (f[4] != g[4]) + (0 if a["loose"] == b["loose"] else .6) + (9 if dz > 1.4 * tip else 0))


def _mark(w, plain=False):
    """組にするときに比べる値：太さ・先の色み・色を見ない印・先が上へ反るか"""
    P = w["line"]; return (float(np.log(max(np.percentile(w["half"], 80), .01))), *map(float, _lab(w["tint"][-3:]).mean(0)[1:]), plain, bool(P[-1, 1] > P[:, 1].min() + .04))


def _pairs(X, Y, cost, most=1.):
    from scipy.optimize import linear_sum_assignment
    if not X or not Y: return []
    D = np.array([[cost(a, b) for b in Y] for a in X]); i, j = linear_sum_assignment(np.minimum(D, 5)); return [(int(a), int(b), float(D[a, b])) for a, b in zip(i, j) if D[a, b] < most]


def _same(a, b):
    """左右の対・前と後ろから見た同じ束（同じ向きの座標にそろえた後）"""
    A, B = a["line"], b["line"]; i = np.linspace(0, 39, 9).astype(int); return float(np.linalg.norm(A[-1] - B[-1]) / .16 * .6 + np.linalg.norm(A[i] - B[i], axis=1).mean() / .16 * .4)


def _shift(X, Y, cost, span=.45):
    """2つの絵で、同じ束が描かれた高さの食い違い。絵は向きごとに少しずつ違うので、いちばん多く組になるずれを探す → (ずれ, 組)"""
    best = (None, 0., []); size = lambda w: float(np.linalg.norm(np.diff(w["line"], axis=0), axis=1).sum())
    for dz in sorted(np.arange(-9, 10) * span / 9, key=abs):
        P = _pairs(X, [{**y, "line": y["line"] + [0, dz]} for y in Y], cost); s = sum((1 - .7 * d) * (.4 + min(size(X[i]), 2.)) for i, _, d in P) - 1.2 * (dz / span) ** 2      # 長い束どうしが合うことを重くみる
        if best[0] is None or s > best[0] + (.35 if best[1] == 0 else 1e-6): best = (s, float(dz), P)
    return best[1], best[2]


def _flip(w): return {**w, "line": w["line"] * [-1, 1]}


def _join(f, s):
    """正面（か後ろ）の道 f と、真横の道 s を、高さをそろえながら先から根元へたどる → (40,3) [前, 左, 高さ]"""
    A, B = f["line"][::-1], s["line"][::-1].copy(); n = len(A); B[:, 1] += (A[0, 1] - B[0, 1]) * np.linspace(1, .3, n); C = abs(A[:, None, 1] - B[None, :, 1]) + .10 * abs(np.arange(n)[:, None] - np.arange(n)[None]) / n; D = np.full((n, n), np.inf); D[0] = np.where(np.arange(n) < 3, C[0], np.inf); P = np.zeros((n, n), int); J = np.arange(n)
    for i in range(1, n): q = np.stack([np.r_[np.full(k, np.inf), D[i - 1, :n - k]] for k in range(5)]); a = q.argmin(0); D[i] = q[a, J] + C[i]; P[i] = J - a      # 1つ進む間に、真横の道は 0〜4 進む
    j = int((D[-1] + .02 * (n - 1 - np.arange(n))).argmin()); o = [j]
    for i in range(n - 1, 0, -1): j = P[i, j]; o.append(j)
    from scipy.ndimage import gaussian_filter1d
    x = gaussian_filter1d(gaussian_filter1d(B[np.array(o[::-1]), 0], 4., mode="nearest"), 2., mode="nearest"); return np.c_[x, A][::-1]


def _halves(X):
    """左右の対を1つに（本人の左を正とする）"""
    l, g = [w for w in X if w["line"][-1, 0] > .04], [w for w in X if w["line"][-1, 0] <= .04]; P = _pairs(l, [_flip(w) for w in g], _same); a, b = {i for i, _, _ in P}, {j for _, j, _ in P}
    return [{**l[i], "line": (l[i]["line"] + _flip(g[j])["line"]) / 2, "half": (l[i]["half"] + g[j]["half"]) / 2, "mirror": True, "keys": [l[i]["key"], g[j]["key"]]} for i, j, _ in P] + [{**w, "mirror": False, "keys": [w["key"]]} for i, w in enumerate(l) if i not in a] + [{**w, "mirror": False, "keys": [w["key"]]} for j, w in enumerate(g) if j not in b]


def _twins(F, B):
    """正面と真後ろの絵に写った同じ束を1つに。正面の道を使う"""
    if not B: return F
    _, P = _shift(F, B, lambda a, b: min(_same(a, b), _same(_flip(a), b) if b["mirror"] else 9, _same(a, _flip(b)) if a["mirror"] else 9)); to = {i: j for i, j, _ in P}
    return [{**w, "mirror": w["mirror"] or B[to[i]]["mirror"], "keys": w["keys"] + B[to[i]]["keys"]} if i in to else w for i, w in enumerate(F)] + [w for j, w in enumerate(B) if j not in to.values()]


def read(S, h, done=(), r=.17, least=.12):
    """3つの向きから、まだ作っていない細い束を拾い、立体の道にする → [{C, half, tint, kind, view, place, mirror, by, guess}]。by は読んだ向き、guess は絵から決められず推定した向き"""
    from scipy.ndimage import gaussian_filter1d
    c = {v: Cell(S, v) for v in ("front", "side", "back") if S.mask(v, *HAIR).any()}; ch = {v: Chart(h, v) for v in c}; N, O, X, hint = {}, {}, {}, []
    for v, q in c.items():
        w = find(q, r, least, inner=v == "side")
        for x in w: x.update(tint=tint(q, x), view=v); x["f"] = _mark(x, x["kind"] == "線")
        hint += [x for x in w if x["kind"] == "線"]; N[v], O[v], X[v] = sort(q, [x for x in w if x["kind"] != "線"], cover(q, ch, h, done), _tips(ch, v, h, done), ch[v])
    get = lambda W, v: W.get(v, []); G = _twins(_halves(get(N, "front")), _halves(get(N, "back"))); G2 = _twins(_halves(get(O, "front")), _halves(get(O, "back"))); G0 = _halves(get(X, "front")) + _halves(get(X, "back")); E, E2, E0 = (get(W, "side") for W in (N, O, X)); out = []
    M3 = _made(ch, h, done)
    def by_hair(w, i, side):
        """もう作ってある髪のうち、この絵で線 w と重なる物から、写っていない向き i の位置を読む。side：手前がどちらか（1 か −1）→ (位置, 重なった割合)"""
        q = w["line"]
        if not len(M3): return np.zeros(len(q)), 0.
        g = np.linalg.norm(q[:, None] - M3[None][:, :, [1 - i, 2]], axis=2); near = g < .22; v = np.where(near, side * M3[None, :, i], -np.inf).max(1) * side; ok = near.any(1); return (np.interp(np.arange(len(q)), np.flatnonzero(ok), v[ok]) if ok.any() else np.zeros(len(q))), float(ok.mean())
    def lie(w):
        """1つの向きの絵の線を、髪の面の上に置く"""
        P = solid(h, *np.moveaxis(ch["back" if w["view"] == "front" and w["part"] == 2 else w["view"]](w["line"]), -1, 0))
        if w["view"] != "side" and w["line"][-1, 1] < -1:      # 肩より下は、もう作ってある髪にそろえる（かさの面は、頭のまわりのものなので）
            x, ok = by_hair(w, 0, -1 if w["view"] == "back" else 1)
            if ok > .3: P[:, 0] = x
            elif w["part"] == 2: P[:, 0] = np.minimum(P[:, 0], -.5)
        return P
    at = {id(w): float(lie(w)[-1, 0]) for w in G + G2 + G0}
    deep = lambda wide: lambda a, b: _far(a, b) + ((b["line"][-1, 0] - at[id(a)]) / wide) ** 2      # 前後の見当（かさの面の上）から遠い相手とは組まない
    def add(w, C, by, guess="", side=None, **more): out.append(dict(C=C, half=w["half"], core=w["core"], sink=w["sink"], stem=None, half2=side["half"] if side and side["kind"] != "線" else None, tint=w["tint"], kind=w["kind"], view=w["view"], loose=w["loose"], mirror=w.get("mirror", False), by=by, guess=guess, keys=[*w.get("keys", [w["key"]]), *([side["key"]] if side else [])], place="頭", **more))
    def pair(A, B, cost, keep=True, move=True):      # 組になった物を立体にして、両方の残りを返す
        P = _shift(A, B, cost)[1] if move else _pairs(A, B, cost)
        if keep: [add(A[i], _join(A[i], B[j]), [A[i]["view"], "side"], side=B[j]) for i, j, _ in P]
        return [a for i, a in enumerate(A) if i not in {i for i, _, _ in P}], [b for j, b in enumerate(B) if j not in {j for _, j, _ in P}]
    G, E = pair(G, E, deep(1.)); G, E = pair(G, E, deep(1.), move=False); twig = lambda W, o: sorted((w for w in W if w["on"] in o["keys"]), key=lambda w: -w["line"][-1, 1])
    for o in list(out):      # 同じ幹から出た枝どうし
        for a, b in zip(twig(G, o), twig(E, o)): k = int(np.linalg.norm(o["C"][:, 1:] - a["joint"], axis=1).argmin()); add(a, np.c_[o["C"][k, 0] + b["line"][:, 0] - b["line"][0, 0], a["line"]], [a["view"], "side"], side=b); out[-1]["stem"] = o["C"][[max(0, k - 18), max(0, k - 10), max(0, k - 4)]]; G = [w for w in G if w is not a]; E = [w for w in E if w is not b]
    _, E = pair(G2, E, deep(1.)); _, E = pair(G0, E, deep(.5), keep=False, move=False); G, _ = pair(G, E0, deep(.5), keep=False, move=False); G, _ = pair(G, [w for w in E2 + hint if w["loose"]], deep(.45), move=False)
    def calm(x, w):      # 推定した向きへは、見えている長さの半分より大きく動かさない
        x = gaussian_filter1d(x, 6, mode="nearest"); m = np.median(x); a, b = np.ptp(x), .5 * np.linalg.norm(np.diff(w["line"], axis=0), axis=1).sum(); return m + (x - m) * min(1., b / max(a, 1e-6))
    stray = lambda w, ok: w["line"][-1, 1] < -1 and ok < .3 or w["line"][0, 1] > 1.2 and np.linalg.norm(np.diff(w["line"], axis=0), axis=1).sum() < .8      # 作ってある髪のどこからも離れた束（編んだ髪の先など）と、頭頂の線の小さな段は、1つの向きだけでは作らない
    trunk = lambda w, i, _: min(((np.linalg.norm(o["C"][:, [i, 2]] - w["joint"], axis=1).min(), n) for n, o in enumerate(out) if w["on"] in o["keys"]), default=(9, 0)) if w["joint"] is not None else (9, 0)
    for w in G:      # 正面か真後ろだけ：前後は、かさの面の上。枝は、分かれた幹と同じ前後に置く
        P = lie(w); P[:, 0] = calm(P[:, 0], w); P[:, 1:] = w["line"]; d, n = trunk(w, 1, 0)
        if d >= .3 and stray(w, by_hair(w, 0, 1)[1]): continue
        if d < .3: C = out[n]["C"]; k = int(np.linalg.norm(C[:, 1:] - w["joint"], axis=1).argmin()); P[:, 0] = C[k, 0] + .4 * (P[:, 0] - P[0, 0])
        add(w, P, [w["view"]], "前後"); out[-1]["stem"] = C[[max(0, k - 18), max(0, k - 10), max(0, k - 4)]] if d < .3 else None
    head, k = (R.without_tail(S, S.mask("side", *HAIR, clean=3)) if "side" in c else None), 0
    for w in E:      # 真横だけ：左右は、尾なら少しずつずらす。頭では、前寄りはかさの面の上、後ろ寄りは真ん中（わきにあれば、正面か真後ろにも写るはず）
        q = w["line"]; px, py = (S.x0["side"] * S.w + q[:, 0] * S.u).astype(int).clip(0, S.w - 1), (S.eye * S.w - q[:, 1] * S.u).astype(int).clip(0, S.w - 1); d, n = trunk(w, 0, 1)
        if head is not None and head[py, px].mean() < .7 and np.median(q[:, 0]) < -.5 and q[:, 0].min() < -1.1: k += 1; add(w, np.c_[q[:, 0], np.full(len(q), (.06 + .04 * (k % 3)) * (-1) ** k), q[:, 1]], ["side"], "左右"); out[-1]["place"] = "尾"; continue
        y = -gaussian_filter1d(solid(h, *np.moveaxis(ch["side"](q), -1, 0))[:, 1], 6, mode="nearest") * np.clip((q[:, 0] + .1) / .3, 0, 1)
        if d >= .3 and head is None and q[-1, 0] < -.4: y = np.full(len(q), .5 * abs(solid(h, 90, ch["side"](q[-1])[1])[1])); w = {**w, "mirror": True}      # 下ろした髪の後ろへはねる先は、後ろの左右に1本ずつ
        z, ok = by_hair(w, 1, -1)
        if d >= .3 and stray(w, ok): continue
        if d >= .3 and q[-1, 1] < -.6 and ok > .3 and not w.get("mirror"): y = calm(z, w)      # あごより下は、重なっている髪と同じ左右に置く
        if d < .3: C = out[n]["C"]; k = int(np.linalg.norm(C[:, [0, 2]] - w["joint"], axis=1).argmin()); y = np.full(len(q), C[k, 1])
        add(w, np.c_[q[:, 0], y, q[:, 1]], ["side"], "左右"); out[-1]["stem"] = C[[max(0, k - 18), max(0, k - 10), max(0, k - 4)]] if d < .3 else None
    for o in out: o["reach"] = _reach(h, o["C"], M3) if o["place"] == "頭" and o["stem"] is None else 0.
    return out


def _reach(h, C, M, near=.09, most=1.6):
    """束の根元から、頭の面に沿ってどこまで上へたどると、もう作ってある髪に届くか（目からあごまでが 1）"""
    if not len(M): return 0.
    s = np.arange(0, most, .08); P = np.stack([_climb(h, C, u, .12 * min(u, 1), (1.,))[0] for u in s]); g = np.linalg.norm(P[:, None] - M[None], axis=2).min(1); return float(s[(g < near).argmax() if (g < near).any() else g.argmin()])


def _climb(h, C, up, step, at=(1., .5)):
    """頭の面に沿って、束の根元から上（髪の流れてくる方）へたどった点。だんだん面の下へ沈めて、付け根を隠す"""
    x, y, z = C[0]; az = float(np.degrees(np.arctan2(y, -x))) if np.hypot(x, y) > .15 else 0.; v = np.linspace(1, -5, 241); q = solid(h, az, v); i = int(np.abs(q[:, 2] - z).argmin()); n = np.array([x, y]) / max(np.hypot(x, y), 1e-6); off = float((C[0, :2] - q[i, :2]) @ n)
    return np.stack([solid(h, az, float(min(v[i] + up * s, .97)), off * (1 - s) ** 2 - step * s ** .6) for s in at])


def _facing(C, axis):
    """tuft の幅の面を、読んだ絵の方へ向けるひねり（度）"""
    from scipy.interpolate import CubicSpline
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; f = CubicSpline(t / t[-1], C); p, T = f(.88), f(.88, 1); T = T / max(np.linalg.norm(T), 1e-6); O = np.array([p[0] - .10, p[1], max(p[2] - .55, 0)]); N = O - (O @ T) * T; N = N / max(np.linalg.norm(N), 1e-6); a = np.degrees(np.arctan2(-(axis @ np.cross(T, N)), axis @ N)); a = float(a) if abs(a) < 110 else float((a + 90) % 180 - 90); return a / .88 ** 2


def _dye(w, base, e, far=15.):
    """地の色と違う束の、色の並び。e は、根元に足した長さの割合"""
    D = np.asarray(w["tint"], float); Q, b = _lab(D), _lab(base)[0]; d = np.linalg.norm((Q - b)[:, 1:], axis=1)
    if not np.isfinite(D).all() or d.max() < far: return None
    D = np.where((d < far * .6)[:, None], base, D); at = e + (1 - e) * np.r_[0, (np.arange(len(D)) + .5) / len(D), 1]; D = np.concatenate([D[:1], D, D[-1:]]); keep = [0]
    for j in range(1, len(D) - 1):
        a, k = keep[-1], j + 1; u = (at[j] - at[a]) / (at[k] - at[a])
        if np.abs(D[j] - (D[a] * (1 - u) + D[k] * u)).max() > 14: keep.append(j)
    at[0] = 0; return [[round(float(at[j]), 3), "#" + "".join(f"{int(round(v)):02x}" for v in D[j])] for j in [*keep, len(D) - 1]]


def wisps(S, h, done, base=None, name="細い束", skip=(), least=.12, r=.17, most=40, **more):
    """はね毛・後れ毛・細い房を、絵から自動で拾って束にする。手順では、ほかの束のあとに {"make": "wisps"} と書く。要らない束は skip に番号を書く。"""
    odd = set(more) - {"order", "shade", "clear", "thick", "bulge", "tuck", "relief", "soft", "rows", "seam", "sink", "calm", "carve", "grain", "bake", "lit", "swell", "fin", "zone"}
    if odd: raise ValueError(f"wisps に知らない項目があります：{'、'.join(sorted(odd))}（書けるのは name・skip・least・r・most と、束の見た目の shade・carve・fin・swell など）")
    out = []; W = read(S, h, done, r, least); size = lambda w: float(np.linalg.norm(np.diff(w["C"], axis=0), axis=1).sum()); W = sorted(W, key=lambda w: (w["place"] != "頭", -size(w)))[:most]
    for n, w in enumerate(W, 1):
        if n in skip: continue
        C, H = w["C"], np.asarray(w["half"]); long = size(w); tuft = w["place"] == "頭" and long < 1.25 and w["loose"]; a, b = (float(2 * np.percentile(x, 95 if tuft else 70)) if x is not None else None for x in (H, w["half2"])); H = H if tuft else np.minimum(H, a / 2); front = w["view"] != "side"; wide, flat = max(a, b or 0), np.clip(min(a, b) / max(a, b), .4, .9) if b else .6; seen = w["view"] if not b or a >= b else "side"; i = (np.array([.5, .8, 1.] if tuft and w["stem"] is None else [.45, .75, 1.] if w["stem"] is not None else np.linspace(0 if w["place"] == "頭" else .06, 1, 8 if long > .6 else 5)) * (len(C) - 1)).round().astype(int)
        q = dict(id=f"{name} {n}", by="・".join({"front": "正面", "side": "真横", "back": "真後ろ"}[v] for v in w["by"]), **({"guess": w["guess"]} if w["guess"] else {})); head = w["place"] == "頭"; K = C[i]
        if w["stem"] is not None: root = w["stem"][np.r_[True, np.linalg.norm(np.diff(w["stem"], axis=0), axis=1) > .03]]      # 枝は、幹の中を通ってから出す
        elif head: root = _climb(h, C, .85, .22, (1., .6, .26)) if tuft and w["reach"] < .6 else _climb(h, C, w["reach"] + .3, .22, (1., .75, .5, .25)) if w["reach"] > .1 else _climb(h, C, .2, .12)      # 上の髪まで届かない房は、届くところまで延ばす。 垂れる房は、すぐ上の髪の下へもぐらせる
        else: d = np.array([w["core"][0], 0, w["core"][1]]); root = K[0] + d * [[.26], [.13]] if not w["loose"] or C[0, 2] > 0 else K[0] + d * [[.30], [.24], [.12]] + [[0, 0, .75], [0, 0, .32], [0, 0, .06]]      # 尾の先のはねは、尾の中を上へたどってから出す      # 尾の中へもぐらせる
        if not w["loose"] and not head: K = np.concatenate([K, (K[-1] + .14 * np.array([w["sink"][0], 0, w["sink"][1]]))[None]])
        P = np.concatenate([root, K]); e = float(np.linalg.norm(np.diff(np.concatenate([root, K[:1]]), axis=0), axis=1).sum() / np.linalg.norm(np.diff(P, axis=0), axis=1).sum()); dye = _dye(w, base, e) if base is not None else None; q.update({"dye": dye} if dye else {}); wide = float(np.clip(wide, .035, .40)); look = {**dict(carve=round(wide * 9, 2)), **more}
        if tuft:
            thin = np.flatnonzero(H < .75 * H.max()); thin = thin[thin > 8]; claw = float(np.clip(1 - (e + (1 - e) * (thin[0] / len(H) if len(thin) else .6)), .3, .72)); axis = np.array({"side": [0, np.sign(P[-1, 1]) or -1., 0], "back": [-1., 0, 0]}.get(seen, [1., 0, 0])); t = R.tuft(q.pop("id"), P.round(3).tolist(), round(wide, 3), body=round(float(max(flat, .4)), 2), claw=round(max(claw, .5) if w["stem"] is not None else claw, 2), bias=.12 * (-1) ** n, twist=round(_facing(P, axis), 1), view=w["view"], mirror=w["mirror"], **{**q, **look}); out.append(t); continue
        m = np.r_[np.full(len(root), .7), np.interp(i, np.arange(len(H)), H) / max(H.max(), 1e-6)]; m = m if len(m) == len(P) else np.r_[m, m[-1] * .7]; m[:len(root)] = np.linspace(.3, .8, len(root)); m[-1] = min(m[-1], .22) if w["loose"] else m[-1]; g = wide / 2 * np.maximum(m, .18); fb, lr = (1, flat) if seen == "side" else (flat, 1)
        T = R.tube(q.pop("id"), [[*map(float, p.round(3)), round(float(x * fb), 4), round(float(x * lr), 4)] for p, x in zip(P, g)], n=3, claw=.3, jit=.08, spin=.05, seen="side" if w["view"] == "side" else "front", mirror=w["mirror"], **{**q, **look}); out += T
    return out
