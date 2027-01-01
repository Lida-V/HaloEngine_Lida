# Copyright (c) 2026 Lida
"""解いた動きの検査。全部のコマで、体との交差・布どうしの交差を数え、腰の高さと口の開きを測る。計算器とは別の数え方（mesh.crossing）"""
import os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from ..core.rig import Rig
from .act import Hands, lbs, noarms
from .mesh import crossing, edges


_A = {}


def _hold(a): os.environ["OPENBLAS_NUM_THREADS"] = "1"; _A.update(a)


def _one(q):
    f, V, X = q; A = _A; hit = lambda F, e_: sum(crossing(V, F, x, e) + crossing(x, t, V, e_) for x, t, e in zip(X, A["T"], A["E"])); return hit(A["body"], A["Eb"]), hit(A["arm"], A["Ea"]), crossing(X[0], A["T"][0], X[0], A["E"][0])


def waist(o, x):
    """→ 着た位置からの下がり mm・帯の長さの比・口のいちばん広い所 mm"""
    b, R, p = o["belt"], o["V"], o["pairs"][o["c"].band]; L = lambda q: np.linalg.norm(np.diff(q[b], axis=0), axis=1).sum(); return dict(下がり_mm=round(float((R[b, 2] - x[b, 2]).mean() * 1e3), 1), 帯の長さの比=round(float(L(x) / L(R)), 3), 口の開き_mm=round(float(np.linalg.norm(x[p[:, 0]] - x[p[:, 1]], axis=1).max() * 1e3), 1))


def run(d, o, clothes, X, B, move, act, workers=3):
    rig = Rig(d["bones"]); BV, BT, BW = B; _, _, D, P, _ = move(rig, d); body = noarms(rig, BT, BW); used = {tuple(t) for t in body.tolist()}; arm = np.array([t for t in Hands(d, rig).cut(BT, BW).tolist() if tuple(t) not in used]); E = [edges(c.T) for c in clothes]; Eb, Ea = edges(body), edges(arm); X = [x.astype(float) for x in X]; n = len(X[0])

    # 光線の計算は、同じプロセスのスレッドで並べると落ちることがあるので、プロセスを分ける
    with ProcessPoolExecutor(min(workers, os.cpu_count() or 1), initializer=_hold, initargs=(dict(T=[c.T for c in clothes], E=E, body=body, arm=arm, Eb=Eb, Ea=Ea),)) as q: N = np.array(list(q.map(_one, ((f, lbs(rig, BV, BW, D, P, f), [x[f] for x in X]) for f in range(n)), chunksize=4)))
    a, z = waist(o, X[0][0]), waist(o, X[0][-1]); bad = []
    if N[:, 0].any(): bad.append(f"体と交差したコマが {int((N[:, 0] > 0).sum())} あります")
    if act == "外す" and z["下がり_mm"] < 600: bad.append("服が床まで落ちていません")
    if act == "留める" and not (abs(z["下がり_mm"]) < 30 and z["口の開き_mm"] < 8): bad.append("着た位置で留まっていません")
    return dict(ok=not bad, 問題=bad, コマ=n, 体と交差したコマ=np.flatnonzero(N[:, 0]).tolist(), 腕と交差したコマ=int((N[:, 1] > 0).sum()), 布どうしの交差=dict(始め=int(N[0, 2]), 最大=int(N[:, 2].max())), 始めの腰=a, 終わりの腰=z)
