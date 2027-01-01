# Copyright (c) 2026 Lida
"""deco.json の飾りを、静止画・動画・GLB・窓の人物へつなぐ。使う所は halo/stage.py。

カットの羽  "wings": {"open": 開き, "flap": 羽ばたきの角度 度, "rate": 1秒に羽ばたく回数, "idle": 待機のゆれ（倍）, "avoid": 腕をよける強さ 0〜1, "ground": 床をよける強さ 0〜1, "drape": 床への垂らし方 0〜1}
  open は -1 閉じる 〜 0 立ち姿 〜 1 開く。open と flap は、数か [[秒, 値], …]（間はなめらかにつなぐ）
  書かなければ立ち姿のまま、ゆっくり息をするように揺れる。羽ばたくときは open を 0.5 以上にする（たたんだまま羽ばたくと腕に当たる）
  avoid は、腕を大きく後ろへ振る間だけ、開いた羽をすぼめる。腕を後ろへ伸ばして飛ぶときなど、開いたままにするなら 0
  ground は、座る・しゃがむ・開脚などで羽の先が床を抜けないようにする（halo/deco/ground.py）。床の無い場面（空中・水中）では 0
  drape はその避け方。1 は床に届く羽根を斜め後ろへ流して先を床に触れさせる、0 は床に着く前に翼を開く"""
from pathlib import Path
import numpy as np
from . import data, ground, make, spread
RULES = {"open": (-1., 1., 0.), "flap": (0., 50., 0.), "rate": (.1, 6., 1.2), "idle": (0., 3., 1.), "avoid": (0., 1., 1.), "ground": (0., 1., 1.), "drape": (0., 1., 1.)}
KEYED = ("open", "flap")


def check(path, w):
    """カットの wings の誤りを、どこが・なぜかを書いた ValueError で返す"""
    if not isinstance(w, dict): raise ValueError(f"{path}: オブジェクトで書いてください（例 {{\"open\": 1}}）")
    if set(w) - set(RULES): raise ValueError(f"{path}: 知らない項目 {', '.join(sorted(set(w) - set(RULES)))}。使えるのは {', '.join(RULES)}")
    num = lambda v: type(v) in (int, float) and np.isfinite(v)
    for k, v in w.items():
        lo, hi, _ = RULES[k]; keys = k in KEYED and isinstance(v, (list, tuple))
        if keys and (not v or any(not isinstance(x, (list, tuple)) or len(x) != 2 or not all(num(y) for y in x) or x[0] < 0 for x in v) or any(b[0] <= a[0] for a, b in zip(v, v[1:]))): raise ValueError(f"{path}.{k}: [[秒, 値], …] を時刻の順に書いてください")
        if not keys and not num(v): raise ValueError(f"{path}.{k}: 数値が必要です")
        if any(not lo <= x <= hi for x in ([y[1] for y in v] if keys else [v])): raise ValueError(f"{path}.{k}: {lo:g}〜{hi:g} の範囲で書いてください")


def attach(b, folder, partial=False):
    """組み上がった人物へ飾りを付ける → 部品の名前。partial（髪や服を外した組み立て）には付けない"""
    b.deco = []
    if partial or not data.path(Path(folder)).exists(): return []
    D = [q for q in data.load(folder)["飾り"] if q["種類"] == "翼" and not q.get("隠す")]
    if D and "Wing1.L" in b.rig.i: raise ValueError("project.json の character.wings と、deco.json の翼は一緒に使えません。wings.on を false にしてください")
    names = make.wear(b, folder); b.deco = D; return names


def _curve(v, t):
    """数か [[秒, 値], …] → コマごとの値。間は、ゆっくり始まりゆっくり止まる"""
    if not isinstance(v, (list, tuple)): return np.full(len(t), float(v))
    K = np.array(v, float); i = np.clip(np.searchsorted(K[:, 0], t, "right") - 1, 0, len(K) - 1); j = np.minimum(i + 1, len(K) - 1); u = np.clip((t - K[i, 0]) / np.maximum(K[j, 0] - K[i, 0], 1e-9), 0, 1); return K[i, 1] + (K[j, 1] - K[i, 1]) * u ** 3 * (10 - 15 * u + 6 * u * u)


def amounts(shots, frames, fps):
    """カットの列 → 開き (F,)・羽ばたきの角度 度 (F,)"""
    F = frames[-1][0] + frames[-1][1]; O, B = np.zeros(F), np.zeros(F)
    for q, (a, n) in zip(shots, frames):
        w = {k: r[2] for k, r in RULES.items()} | (q.get("wings") or {}); t = np.arange(n) / fps; s = .5 - .5 * np.cos(2 * np.pi * .28 * (a / fps + t)); p = np.modf(t * w["rate"])[0]; down = .42      # 打ち下ろしは速く、上げは遅く
        x = np.where(p < down, np.cos(np.pi * p / down), -np.cos(np.pi * (p - down) / (1 - down))); O[a:a + n] = np.clip(_curve(w["open"], t) + .035 * w["idle"] * s, -1, 1); B[a:a + n] = _curve(w["flap"], t) * x + 1.2 * w["idle"] * s      # 待機のゆれは外へだけ（腕の側へは寄らない）
    return O, B


def shy(rig, D, P, fps):
    """腕が胸より後ろへ出ている度合い (F,) 0〜1。ひじか手が 12cm 後ろで動き始め、26cm で1。前後のコマへなめらかに広げ、先に動き始める"""
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d
    c = rig.i["UpperChest"]; k = float(rig.H[rig.i["Head"]][2]) / 1.4; x = np.max([-np.einsum("fj,fj->f", D[c][:, :, 0], P[rig.i[f"{n}.{s}"]] - P[c]) for n in ("Forearm", "Hand") for s in "LR"], 0); u = np.clip((x / k - .12) / .14, 0, 1); u = u * u * (3 - 2 * u)
    return gaussian_filter1d(maximum_filter1d(u, 2 * int(round(fps * .17)) + 1, mode="nearest"), fps * .07, mode="nearest")


def move(b, D, P, shots, frames, fps, floor=0.):
    """姿勢 D・P に、羽の開閉と羽ばたきを入れて返す。floor は床の高さ（骨格の座標 m。数か、コマごとの列）"""
    if not getattr(b, "deco", None): return D, P
    D, P = D.copy(), P.copy(); O, B = amounts(shots, frames, fps)
    avoid = np.concatenate([np.full(n, float((q.get("wings") or {}).get("avoid", 1.))) for q, (a, n) in zip(shots, frames)]); g = 1 - avoid * np.concatenate([shy(b.rig, D[:, a:a + n], P[:, a:a + n], fps) for a, n in frames]); O = np.where(O > 0, O * g, O); B = B * g
    level = np.broadcast_to(np.asarray(floor, float), (D.shape[1],))
    for q in b.deco:
        for x, (a, n) in zip(shots, frames):      # 先の羽根ほど遅れる動きが、前のカットの開きを引きずらないよう、カットごとに動かす
            i, o, l = slice(a, a + n), O[a:a + n], B[a:a + n]; k = float((x.get("wings") or {}).get("ground", 1.))
            w = float((x.get("wings") or {}).get("drape", RULES["drape"][2])); r = b.rig, q, D[:, i], P[:, i]
            if k > 0 and w < 1: u, v, _ = ground.settle(*r, o, l, level[i], fps); o1, l1 = o + k * (1 - w) * (u - o), l + k * (1 - w) * (v - l)
            else: o1, l1 = o, l
            if k > 0 and w > 0: o1 = np.maximum(o1, o + k * w * (ground.loosen(*r, o, l, level[i], fps) - o))
            spread.apply(b.rig, D[:, i], P[:, i], q, o1, fps * .1, l1)
            if k > 0 and w > 0: ground.lay(*r, level[i], fps, k)
    return D, P
