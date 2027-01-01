# Copyright (c) 2026 Lida
"""どこから見ても隠れている面を見つける。布に埋まった飾りの裏側・爪に埋まった石の底など。外しても、見た目も影も変わらない。

見るのは、固い物と飾り（付いている布や肌と一緒に動くので、曲げても隠れたまま）と、羽（たたんだ形から開いた形まで、どの開き方でも隠れている面）だけ。髪と布は、動くと隠れた所が出るので外さない。
同じ測り方で、飾りの「見えている広さ」も前後で比べる。布を粗くすると、0.3mm 上に載せた刺しゅうが布の下へ沈んで消える（2027-01-01、袖口で出た）。"""
import numpy as np
from ..core.geom import Tree
SPOTS = np.array([[1, 1, 1], [4, 1, 1], [1, 4, 1], [1, 1, 4], [1, 4, 4], [4, 1, 4], [4, 4, 1]], float); SPOTS /= SPOTS.sum(1, keepdims=True)      # 1枚の面の中の見る点
WAYS, LIFT = 160, 4e-5      # 見る向きの数、面から離す長さ m
WINGS = "背中の羽"


def ways(n=WAYS):
    """球に均等な向き。どこで止めても偏らない順に並べる"""
    k = np.arange(n) + .5; a, t = np.arccos(1 - 2 * k / n), np.pi * (1 + 5 ** .5) * k; D = np.c_[np.cos(t) * np.sin(a), np.sin(t) * np.sin(a), np.cos(a)]; return D[np.argsort(np.arange(n) * .6180339887 % 1)]


def still(b, K):
    """付いている相手と一緒に動く部品（固い物・飾り。羽は開くと隠れた所が出るので除く）"""
    return [n for n, x in K.items() if x[0] in ("固い", "飾り") and not n.startswith(WINGS)]


def cover(b, K, faces=None):
    """さえぎる物の木。髪・羽・目や口まわりの薄い部品・見えない部品は数えない（数えると、動いたときに見える所まで隠れていると誤る）"""
    faces = faces or {}; V, T, o = [], [], 0
    for n, p in b.parts.items():
        if n not in K or K[n][0] in ("髪", "表情") or n.startswith(WINGS) or not any(getattr(m, "visible", True) for m in p.mats): continue
        V.append(np.asarray(p.V, float)); T.append(np.asarray(faces.get(n, p.T)) + o); o += len(p.V)
    return Tree(np.concatenate(V), np.concatenate(T))


def hidden(p, T, tree, n=WAYS):
    """面ごとの、どの向きからも見えないか。p は部品か、点の位置"""
    X = np.einsum("kj,fjx->fkx", SPOTS, np.asarray(getattr(p, "V", p), float)[np.asarray(T)]); live = np.ones(len(X), bool)
    for d in ways(n):
        i = np.flatnonzero(live)
        if not len(i): break
        q = X[i].reshape(-1, 3) + d * LIFT; far, _ = tree.ray(q, np.broadcast_to(d, q.shape) + 0.); live[i[(~np.isfinite(far)).reshape(-1, len(SPOTS)).any(1)]] = False
    return live


def area(p, T): a = np.asarray(p.V, float)[np.asarray(T)]; return np.linalg.norm(np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]), axis=1) / 2


def strip(b, K, got):
    """減らした面 {部品: (面, 材質)} から、隠れた面を外す（その場で）→ {部品: 外した数}。
    さえぎる物も、減らした後の形で見る。元の細かい飾りを入れたままにすると、その中へわずかに入った新しい面が、全部「隠れている」ことになる"""
    tree, out = cover(b, K, {n: r[0] for n, r in got.items()}), {}
    for n in still(b, K):
        if n not in got: continue
        T, m = got[n]; h = hidden(b.parts[n], T, tree)
        if h.any() and not h.all(): got[n] = T[~h], np.asarray(m)[~h]; out[n] = int(h.sum())
    for n, h in folded(b, {n: r[0] for n, r in got.items() if n.startswith(WINGS)}).items(): T, m = got[n]; got[n] = T[~h], np.asarray(m)[~h]; out[n] = int(h.sum())
    return out


def folded(b, faces, n=96):
    """羽の面ごとの、たたむ〜開くのどの形でも、どの向きからも見えないか {部品: 印}。羽根の付け根など"""
    from ..deco import spread
    rows = [q for q in getattr(b, "deco", None) or () if isinstance(q, dict) and q.get("開閉")]; out = {}
    if not rows or not faces: return out
    r, a = b.rig, [s[0] for s in spread.states(rows[0])]; A = np.unique(np.r_[0., a, np.convolve(a, [.5, .5], "valid")]); H = np.asarray(r.H, float); D, P = np.tile(np.eye(3), (len(H), len(A), 1, 1)), np.repeat(H[:, None], len(A), 1)
    for q in rows: spread.apply(r, D, P, q, A)
    for name, T in faces.items():
        p = b.parts[name]; V = np.asarray(p.V, float); live = np.ones(len(T), bool); order = sorted(range(len(A)), key=lambda f: -abs(A[f]))      # 見える面がいちばん多い、端の形から調べる
        for f in order:
            X = sum(np.asarray(w, float)[:, None] * ((V - H[r.i[k]]) @ D[r.i[k], f].T + P[r.i[k], f]) for k, w in p.W.items()); i = np.flatnonzero(live)
            if not len(i): break
            live[i[~hidden(X, np.asarray(T)[i], Tree(X, np.asarray(T)), n)]] = False
        if live.any() and not live.all(): out[name] = live
    return out


def shown(b, K, got, names=None, was=None):
    """飾りの見えている広さが、減らす前の何割残っているか {部品: 割合}。was は減らす前の広さ（使い回すとき）"""
    faces = {n: r[0] for n, r in got.items()}; tree = cover(b, K, faces); names = names or [n for n in still(b, K) if n in got]; was = was if was is not None else open_area(b, K, names)
    return {n: float(area(b.parts[n], faces[n])[~hidden(b.parts[n], faces[n], tree, 60)].sum() / max(was[n], 1e-12)) for n in names}


def under(b, K, n):
    """飾り n が載っている布か肌の部品（いちばん近い面）"""
    V = np.asarray(b.parts[n].V, float); V = V[:: max(1, len(V) // 300)]; best = None
    for m, x in K.items():
        if x[0] not in ("布", "肌"): continue
        q = b.parts[m]; d = float(np.median(np.linalg.norm(Tree(np.asarray(q.V, float), np.asarray(q.T)).near(V)[0] - V, axis=1)))
        if best is None or d < best[0]: best = d, m
    return best[1] if best and best[0] < .004 else None


def open_area(b, K, names): tree = cover(b, K); return {n: float(area(b.parts[n], b.parts[n].T)[~hidden(b.parts[n], b.parts[n].T, tree, 60)].sum()) for n in names}
