# Copyright (c) 2026 Lida
"""設定画の色分けから、形に使う線を読み取る。

lines  ：飾り（銀の線・縁取り・刺しゅう）の範囲 → 中心線と太さ [[横 m, 高さ m, 太さ m], …] の並び。poly の trim で服の面に載せる
widths ：部品の左右の端を高さごとに → [[高さ, 左, 右], …]。服や体の外形を決める
どちらも位置は、体の軸からの横の距離と、床からの高さ（m）。正面・横・後ろのように、まっすぐ見たコマで使う"""
import numpy as np


def layer(board, sheet, i, colors, up=1, soft=0., tol=110):
    """色分けのコマ i から、色 colors（"#RRGGBB" の並び）に近い所 → (範囲 0〜1, 横 m, 高さ m)"""
    import cv2
    from . import maps
    art, c = board.panel(sheet, i); q = board.cams(sheet); a = maps.load(board.sheets[sheet].with_suffix(".png"), "parts"); n = q["cols"]; w = a.shape[1] // n; h = a.shape[0] // -(-len(q["cams"]) // n); a = a[i // n * h:i // n * h + h, i % n * w:i % n * w + w, :3].astype(float); bg = np.median(art[:4].reshape(-1, 3), 0); A, B = ((np.abs(art[..., :3].astype(int) - bg).max(2) > 26).astype(np.float32), (a.max(2) > 60).astype(np.float32)); B = cv2.resize(B, A.shape[::-1]) if A.shape != B.shape else B; (dx, dy), _ = cv2.phaseCorrelate(cv2.GaussianBlur(B, (0, 0), 2), cv2.GaussianBlur(A, (0, 0), 2)); dx, dy = (dx, dy) if max(abs(dx), abs(dy)) < 14 else (0., 0.)      # 色分けは元の絵から数画素ずれて返る
    m = np.zeros((h, w), np.float32)
    for s in colors: k = np.array([int(s[j:j + 2], 16) for j in (1, 3, 5)], float); m = np.maximum(m, (np.sqrt(((a - k) ** 2).sum(2)) < tol).astype(np.float32))
    if up > 1: m = cv2.resize(m, (w * up, h * up), interpolation=cv2.INTER_CUBIC)
    if soft: m = cv2.GaussianBlur(m, (0, 0), soft * up)
    H, W = m.shape; o = np.asarray(c["o"], float); return m, ((np.arange(W) + .5) / W - .5) * c["h"] * W / H + float(o @ c["r"]) + dx / h * c["h"], (.5 - (np.arange(H) + .5) / H) * c["h"] + float(o[2]) - dy / h * c["h"]


def widths(board, sheet, i, colors, zs):
    m, X, Z = layer(board, sheet, i, colors); R = []
    for z in zs: r = m[np.abs(Z - z) < .003].mean(0) > .5; j = np.flatnonzero(r); R.append([round(float(z), 3), *(np.round([X[j[0]], X[j[-1]]], 4).tolist() if len(j) else (None, None))])
    return R


def lines(board, sheet, i, colors, box, half=None, shortest=.012, thick=(.0011, .006), step=.003, smooth=4., up=3):
    """box [横の始まり, 横の終わり, 高さの下, 上]。half "+"・"-" で片側だけ読む（反対側は mirror で写す）"""
    from skimage.morphology import skeletonize
    from scipy.ndimage import distance_transform_edt, gaussian_filter1d
    m, X, Z = layer(board, sheet, i, colors, up, .9); px = abs(X[1] - X[0]); on = m > .5; g = (X > box[0]) & (X < box[1]); e = (Z > box[2]) & (Z < box[3]); on &= g[None] & e[:, None]
    D = distance_transform_edt(on) * px; K = skeletonize(on); P = set(map(tuple, np.argwhere(K))); near = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b]; nb = lambda p: [q for q in ((p[0] + a, p[1] + b) for a, b in near) if q in P]; deg = {p: len(nb(p)) for p in P}
    # 分かれ目は塊にまとめて1つの点とみなす
    J, lab, k = {p for p in P if deg[p] > 2}, {}, 0
    for p in J:
        if p in lab: continue
        st = [p]; lab[p] = k
        while st:
            for q in nb(st.pop()):
                if q in J and q not in lab: lab[q] = k; st.append(q)
        k += 1
    C = [np.mean([p for p in lab if lab[p] == j], 0) for j in range(k)]; seen, E = set(), []
    def walk(a, b):
        L = [a, b]; seen.add(b)
        while b not in J:
            n = [q for q in nb(b) if q != L[-2] and (q in J or q not in seen) and q not in L[-3:]]
            if not n: return L, None
            n.sort(key=lambda q: (q not in J, abs(q[0] - b[0]) + abs(q[1] - b[1]))); L.append(n[0]); b = n[0]; seen.add(b) if b not in J else None
        return L, lab[b]
    for p in list(J):
        for q in nb(p):
            if q not in J and q not in seen: L, z = walk(p, q); E.append([L, lab[p], z])
    for p in [p for p in P if deg[p] == 1 and p not in seen]:
        n = nb(p); seen.add(p)
        if n and n[0] not in J: L, z = walk(p, n[0]); E.append([L, None, z])
    for p in [p for p in P if p not in seen and p not in J]:
        n = [q for q in nb(p) if q not in seen]; seen.add(p)
        if n: L, z = walk(p, n[0]); E.append([L, None, z])
    A = []
    for L, a, b in E:
        q = np.array(L, float); q[0] = C[a] if a is not None else q[0]; q[-1] = C[b] if b is not None else q[-1]; ln = np.linalg.norm(np.diff(q, axis=0), axis=1).sum() * px; r = float(np.median([D[p] for p in L]))
        if (a is None or b is None) and ln < max(shortest * .5, 2.6 * r): continue      # ひげ
        A.append([q, a, b])
    # 分かれ目では、いちばんまっすぐ続く2本をつなぐ
    def way(e, end): q = e[0] if end == 0 else e[0][::-1]; j = min(len(q) - 1, 14); v = q[j] - q[0]; return v / (np.linalg.norm(v) + 1e-9)
    while True:
        best = (-.55, None)
        for j in range(k):
            T = [(x, s) for x, e in enumerate(A) for s in (0, 1) if e[1 + s] == j]
            for u in range(len(T)):
                for v in range(u + 1, len(T)):
                    if T[u][0] == T[v][0]: continue
                    d = float(way(A[T[u][0]], T[u][1]) @ way(A[T[v][0]], T[v][1]))
                    if d < best[0]: best = (d, (T[u], T[v]))
        if best[1] is None: break
        (x, s), (y, t) = best[1]; a, b = A[x], A[y]; qa = a[0] if s == 1 else a[0][::-1]; qb = b[0] if t == 0 else b[0][::-1]; new = [np.concatenate([qa, qb[1:]]), a[1 if s == 1 else 2], b[2 if t == 0 else 1]]; A = [e for z, e in enumerate(A) if z not in (x, y)] + [new]
    O = []
    for q, a, b in A:
        ln = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))] * px
        if ln[-1] < shortest: continue
        n = max(4, int(ln[-1] / step)); t = np.linspace(0, ln[-1], n + 1); r = np.array([D[min(int(round(p[0])), D.shape[0] - 1), min(int(round(p[1])), D.shape[1] - 1)] for p in q]); f = lambda v: np.interp(t, ln, gaussian_filter1d(v, smooth * .001 / px, mode="nearest")); q = np.stack([gaussian_filter1d(np.pad(q[:, k], 40, mode="reflect", reflect_type="odd") if len(q) > 41 else q[:, k], 3.)[40:-40] if len(q) > 41 else q[:, k] for k in (0, 1)], 1); x, z, w = f(np.interp(q[:, 1], np.arange(len(X)), X)), f(np.interp(q[:, 0], np.arange(len(Z)), Z)), np.interp(t, ln, gaussian_filter1d(r, .004 / px, mode="nearest"))
        w = np.clip(w, *thick)
        for end, s in ((a, t), (b, ln[-1] - t)):
            if end is None: w = w * np.clip(.35 + .65 * s / (4 * np.median(w)), 0, 1)
        if half and np.mean(x) * (1 if half == "+" else -1) < 0: continue
        O.append(np.round(np.stack([x, z, w], 1), 4).tolist())
    return sorted(O, key=lambda q: -len(q))
