# Copyright (c) 2026 Lida
"""羽が床に当たるときの動き。座る・しゃがむ・開脚などで腰が下がると、立ち姿で下へ垂れている羽の先が床を抜ける。

避け方は2通りで、drape（0〜1）で選ぶ。羽根は縮めず、骨だけで動かす。
  1 垂らす  力を抜いた羽。床に届く羽根だけが斜め後ろへ流れ、先はしなって床に寝る（lay）。落ち着いて座る姿に合う
  0 開く    床に着く前に、足りる分だけ翼を開いて持ち上げる（settle）。見得を切る姿に合う
  間の値は、その割合だけ開き、残りを垂らす。どの値でも、羽の先は床を抜けない"""
import numpy as np

from . import spread, tip

GAP = .015                                         # 床から空ける量 m。羽根の厚みと、待機のゆれの分
OPEN = np.linspace(0., 1., 9)                      # 試す開き
LIFT = np.array([0., 8., 16., 24., 32., 40.])      # 試す持ち上げ 度
AHEAD = .30                                        # 当たる前に動き始める秒
LOOSE = .12                                        # 垂らすときの開き。立ち姿のままだと、羽根がねじれて細く見える
TOUCH = .010                                       # 垂らす羽根を、GAP に足して浮かせる量 m。寝かせた羽根は幅の分だけ縁が下がる
BEND = 50.                                         # 先のしなりの上限 度
FLAT = 4.                                          # 床に寝た先の、下向きの角度 度
ROLL = np.radians(75.)                             # 先の表の面を上へ向けるひねりの上限
TRAIL = (15., 60.)                                 # 垂らす羽根の向き。真後ろから外へ 度（付け根側の羽根, 先の羽根）


def tips(rig, q, D, P):
    """羽の骨の先（肩〜手と、いちばん下の羽根1枚ごとの先）の高さ (骨, コマ)"""
    J = spread.joints(q); v = J["tail"] - J["head"]; out = []
    for sd, m in (("L", 1.), ("R", -1.)) if q.get("鏡", True) else (("L", 1.),):
        i = [rig.i[f"{n}.{sd}"] for n in J["names"]]; out.append(P[i][..., 2] + np.einsum("nfj,nj->nf", D[i][:, :, 2], v * [1., m, 1.]))
    return np.concatenate(out)


def need(rig, q, D, P, open_, lift, floor):
    """→ (開き, 持ち上げ, 残り m)。今の開き・持ち上げで足りるコマは、そのまま返す"""
    F = D.shape[1]; floor = np.broadcast_to(np.asarray(floor, float), (F,)); O, B = np.array(open_, float), np.array(lift, float); low = lambda f, o, b: tips(rig, q, *spread.apply(rig, D[:, f].copy(), P[:, f].copy(), q, o, 0., b)).min(0) - floor[f]
    left = np.zeros(F); rest = np.flatnonzero(low(np.arange(F), O, B) < GAP)
    if not len(rest): return O, B, left
    best = np.full(len(rest), -np.inf); pick = np.stack([O[rest], B[rest]], 1); todo = np.ones(len(rest), bool)
    for b in LIFT:
        for o in OPEN:
            k = np.flatnonzero(todo & (o >= O[rest] - 1e-9))
            if not len(k): continue
            z = low(rest[k], np.full(len(k), o), B[rest[k]] + b); up = z > best[k] + 1e-6; best[k[up]] = z[up]; pick[k[up]] = np.stack([np.full(up.sum(), o), B[rest[k[up]]] + b], 1); todo[k[z >= GAP]] = False
    O[rest], B[rest] = pick.T; left[rest] = np.maximum(GAP - best, 0.); return O, B, left


def _wide(x, base, fps):
    """足した量を、前後のコマへなめらかに広げる。どのコマでも、要る量より小さくしない"""
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d
    n = max(1, int(round(AHEAD * fps))); up = np.maximum(x - base, 0.); return base + gaussian_filter1d(maximum_filter1d(up, 2 * n + 1, mode="nearest"), n / 2.5, mode="nearest", truncate=2.5)


def settle(rig, q, D, P, open_, lift, floor=0., fps=24):
    """1つのカットの (開き, 持ち上げ, 足りない量 m)"""
    o, b, left = need(rig, q, D, P, open_, lift, floor)
    if np.array_equal(o, open_) and np.array_equal(b, lift): return np.asarray(open_, float), np.asarray(lift, float), left
    return np.minimum(_wide(o, np.asarray(open_, float), fps), 1.), _wide(b, np.asarray(lift, float), fps), left


def _over(rig, q, D, P, floor):
    """羽軸ごとの (いまの下向きの角度, 床に触れる角度まで起こす量, 向き)。度。形は (左右, 羽軸, コマ)"""
    J = spread.joints(q); m = J["arm"]; v = (J["tail"] - J["head"])[m:]; L = np.linalg.norm(v, axis=1); now, lift, way = [], [], []
    for sd, s in (("L", 1.), ("R", -1.)) if q.get("鏡", True) else (("L", 1.),):
        i = [rig.i[f"{n}.{sd}"] for n in J["names"][m:]]; d = np.einsum("nfij,nj->nfi", D[i], v / L[:, None] * [1., s, 1.]); a = np.degrees(np.arcsin(np.clip(-d[..., 2], -1, 1))); b = np.degrees(np.arcsin(np.clip((P[i][..., 2] - floor - GAP) / L[:, None], -.2, 1.))); now.append(a); lift.append(np.maximum(a - b, 0.)); way.append(d)
    return np.stack(now), np.stack(lift), np.stack(way)


def _turn(a, b):
    """向き a を b へ移す、最小の回転"""
    v = np.cross(a, b); K = np.zeros(v.shape[:-1] + (3, 3)); K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -v[..., 2], v[..., 1], -v[..., 0]; K = K - np.swapaxes(K, -1, -2); return np.eye(3) + K + K @ K / (1 + (a * b).sum(-1)[..., None, None] + 1e-9)


def lay(rig, q, D, P, floor=0., fps=24, strength=1.):
    """羽の動きを入れた後の D・P で、床を抜ける羽根を斜め後ろへ寝かせる（その場で書き換える）。先の骨（tip.py）がある長い羽根は、床に着いた先がしなって床に沿う。
    隣の羽根も少し付いて行き、扇の並びを保つ。床に着く AHEAD 秒前から向き直る（着いてから向きを変えると、前へ傾いた羽根が1コマで裏返る）"""
    from scipy.ndimage import gaussian_filter1d
    floor = np.broadcast_to(np.asarray(floor, float), (D.shape[1],)); now, over, way = _over(rig, q, D, P, floor + TOUCH); over = over * strength
    if not over.any(): return D, P
    J = spread.joints(q); m = J["arm"]; N = J["names"][m:]; L = np.linalg.norm(J["tail"] - J["head"], axis=1)[m:, None]; c = D[rig.i[q.get("骨", "UpperChest")]]; back = -c[:, :, 0] * [1., 1., 0.]; back = back / np.maximum(np.linalg.norm(back, axis=1, keepdims=True), 1e-6); out = np.stack([-back[:, 1], back[:, 0], 0 * back[:, 0]], 1); Z = np.array([0., 0., 1.])
    goal = np.radians(np.linspace(*TRAIL, len(N)))[:, None, None]; low = np.radians(now - over)      # low = 先がちょうど床に触れる角度（届かない羽根は今の角度）
    for k, sd in enumerate("LR"[: len(over)]):
        near = np.maximum(over[k], gaussian_filter1d(over[k], 1.6, axis=0, mode="nearest")); lift = _wide(near, 0., fps); g = _wide(np.clip(near / 9., 0, 1), 0., fps); g = (g * g * (3 - 2 * g))[..., None]; side = -out if sd == "L" else out      # 本人の外側
        e = np.radians(np.minimum(now[k] - lift, 80.))[..., None]; to = (back * np.cos(goal) + side * np.sin(goal)) * np.cos(e) - Z * np.sin(e)
        w = np.arccos(np.clip((way[k] * to).sum(-1, keepdims=True), -1, 1)); w = np.maximum(w, 1e-6); y = (np.sin((1 - g) * w) * way[k] + np.sin(g * w) * to) / np.sin(w)      # 真下を向いた羽根でも向きが飛ばないよう、角度でなく向きのまま移す
        z = np.minimum(-y[..., 2], np.where(over[k] > 0, np.sin(low[k]), 1.)); h = np.linalg.norm(y[..., :2], axis=-1); flat = y * [1., 1., 0.] / np.maximum(h, 1e-6)[..., None]; i = [rig.i[f"{n}.{sd}"] for n in N]
        soft = np.array([f"QuillTip{j + 1}.{sd}" in rig.i for j in range(len(N))]); most = BEND * np.tanh(lift / BEND * 1.3)
        a, b = _curl(z * L, L, now[k], most); a[~soft] = b[~soft] = np.arcsin(np.clip(z, -1, 1))[~soft]
        aim = lambda x: flat * np.cos(x)[..., None] - Z * np.sin(x)[..., None]; root, end = aim(a), aim(b); D[i] = _turn(way[k], root) @ D[i]; tip.follow(rig, q, D, P, sd); j = [rig.i[f"QuillTip{n + 1}.{sd}"] for n in np.flatnonzero(soft)]
        if j:      # 先だけを床の向きへ曲げ、表の面を上へ向ける（立てたままだと、羽根の縁が床へ刺さる）
            r, t = root[soft], end[soft]; X = _turn(r, t) @ D[j]; f = np.einsum("nfij,nj->nfi", X, (J["up"][m:] * [1., 1. if sd == "L" else -1., 1.])[soft]); up = Z - t * t[..., 2:]; up = up / np.maximum(np.linalg.norm(up, axis=-1, keepdims=True), 1e-6)
            q1 = np.arctan2((np.cross(f, up) * t).sum(-1), (f * up).sum(-1)); u = np.clip(lift[soft] / 25., 0, 1); D[j] = _about(t, np.clip(q1, -ROLL, ROLL) * u * u * (3 - 2 * u)) @ X
    return D, P


def _curl(depth, L, now, bend):
    """根元から depth 下がった所に先が着く、長さ L の羽根の (羽軸の下向きの角度, 先の下向きの角度) rad。bend は曲げてよい角度 度。羽軸は今の角度 now より立てない"""
    a, c = L * tip.HINGE, L * (1 - tip.HINGE); b = np.radians(bend); lo = np.arcsin(np.clip(depth / L, -1, 1)); hi = np.maximum(np.radians(now), lo); flat = np.radians(FLAT); end = lambda x: np.maximum(x - b, np.minimum(flat, x)); f = lambda x: a * np.sin(x) + c * np.sin(end(x))
    for _ in range(24): x = (lo + hi) / 2; k = f(x) < depth; lo, hi = np.where(k, x, lo), np.where(k, hi, x)
    x = (lo + hi) / 2; return x, np.arcsin(np.clip((depth - a * np.sin(x)) / c, -1, 1))      # 曲げる余地が余った羽根は、着く分だけ曲げる


def _about(axis, angle):
    """axis のまわりに angle rad 回す行列"""
    K = np.zeros(axis.shape[:-1] + (3, 3)); K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -axis[..., 2], axis[..., 1], -axis[..., 0]; K = K - np.swapaxes(K, -1, -2); s, c = np.sin(angle)[..., None, None], np.cos(angle)[..., None, None]; return np.eye(3) + s * K + (1 - c) * K @ K


def loosen(rig, q, D, P, open_, lift, floor=0., fps=24):
    """垂らすときの開き。床に触れる羽根があるコマだけ、LOOSE までゆるく開く"""
    a, b = spread.apply(rig, D.copy(), P.copy(), q, open_, 0., lift); n = np.clip(_over(rig, q, a, b, np.broadcast_to(np.asarray(floor, float), (D.shape[1],)))[1].max((0, 1)) / 10., 0, 1); o = np.asarray(open_, float); return np.minimum(_wide(o + n * np.maximum(LOOSE - o, 0.), o, fps), 1.)
