# Copyright (c) 2026 Lida
"""モーション素材（assets/motions）の読み込みと、体格の違う骨格への移し替え。"""
import json
import numpy as np
from ..core.geom import ROOT
from . import packs
from .shape import of
from .tools import *
Q = np.array([[0, 0, 1.], [1., 0, 0], [0, 1., 0]])   # 素材（左+X・上+Y・正面+Z）→ 骨格
MAP = {"hips": "Pelvis", "spine": "Spine", "chest": "Chest", "upperChest": "UpperChest", "neck": "Neck", "head": "Head"}
PAR = {"spine": "hips", "chest": "spine", "upperChest": "chest", "neck": "upperChest", "head": "neck"}
for a, b in (("left", "L"), ("right", "R")):
    MAP |= {f"{a}Shoulder": f"Shoulder.{b}", f"{a}UpperArm": f"UpperArm.{b}", f"{a}LowerArm": f"Forearm.{b}", f"{a}Hand": f"Hand.{b}", f"{a}UpperLeg": f"UpperLeg.{b}", f"{a}LowerLeg": f"LowerLeg.{b}", f"{a}Foot": f"Foot.{b}", f"{a}Toes": f"Toes.{b}"}
    PAR |= {f"{a}Shoulder": "upperChest", f"{a}UpperArm": f"{a}Shoulder", f"{a}LowerArm": f"{a}UpperArm", f"{a}Hand": f"{a}LowerArm", f"{a}UpperLeg": "hips", f"{a}LowerLeg": f"{a}UpperLeg", f"{a}Foot": f"{a}LowerLeg", f"{a}Toes": f"{a}Foot"}
NEXT = {"UpperArm": "Forearm", "Forearm": "Hand", "UpperLeg": "LowerLeg", "LowerLeg": "Foot"}
SRC = {"UpperArm": "UpperArm LowerArm", "Forearm": "LowerArm Hand", "UpperLeg": "UpperLeg LowerLeg", "LowerLeg": "LowerLeg Foot"}


JOINED = ROOT / "assets/motions/joined"      # つないで作った素材（python -m halo join）
ACTED = ROOT / "assets/motions/acted"        # 文章から作った素材（python -m halo act）


def made(): return sorted(p.stem for d in (JOINED, ACTED) for p in d.glob("*.json"))


def path(name):
    """素材のファイル。元からある物が先、無ければ、作った物"""
    return next((f for d in (ROOT / "assets/motions", ACTED) if (f := d / f"{name}.json").is_file()), None) or packs.path(name) or JOINED / f"{name}.json"


def names(): return [m["id"] for m in json.loads((ROOT / "assets/motions/index.json").read_text("utf8"))["motions"]] + packs.names()


def load(name):
    """素材を読む。M で始まる物と、それをつないだ物は非商用のみ（m["non_commercial"]）"""
    f = path(name)
    if not f.is_file(): raise ValueError(f"モーション {name} がありません。使えるのは {', '.join(names() + made())}")
    if f.suffix == ".hm": return packs.load(name)   # 外から取り込んだ動き。出典の表示が要る（m["credit"]）
    m = json.loads(f.read_text("utf8")); m["non_commercial"] = bool(m.get("non_commercial")) or f.parent == ROOT / "assets/motions" and name.startswith("M"); return m


def air_time(m):
    """長く浮きすぎる跳躍（撮影元がゆっくりな物）を、落下の法則に合う長さへ縮める（勢いがつながるよう、踏み切りと着地の前後 1/3 秒も同じ割合で速くする）。戻り値 (素材の秒 → 直した秒 の対応, 説明)"""
    n, fps = m["frames"], m["fps"]; f = np.arange(n); low = np.min([np.asarray(m["foot"][s])[:, 1] for s in ("left", "right")], 0) - m["ankle_height"]; h = np.asarray(m["hips_pos"])[:, 1]; rate = np.ones(n); info = []
    if m["loop"].get("type") == "cycle": return None, info
    for i, j in runs((low > .07) & ~(np.asarray(m["contact"]["left"]) > 0) & ~(np.asarray(m["contact"]["right"]) > 0)):
        i, j = max(i - 1, 0), min(j, n - 1); top = h[i:j + 1].max(); T = np.sqrt(2 * max(top - h[i], 0) / G9) + np.sqrt(2 * max(top - h[j], 0) / G9); r = (j - i) / fps / max(T, 1e-3)
        if top - max(h[i], h[j]) > .06 and r > 1.2: rate[max(0, i - 10):j + 11] = r; info.append(dict(from_s=round(float(i / fps), 2), to_s=round(float(j / fps), 2), faster=round(float(r), 2)))
    if not info: return None, info
    return np.r_[0, np.cumsum(1 / smooth(rate, 3)[:-1])] / fps, info


def length(m):
    """素材の長さ（速さ 1 のときの秒）。くり返す素材は1周、くり返さない素材は最後のコマまで"""
    w, _ = air_time(m); return m["frames"] / m["fps"] if m["loop"].get("type") == "cycle" else float(w[-1]) if w is not None else (m["frames"] - 1) / m["fps"]


def leg_ratio(rig, m): return (rig.H[rig.i["UpperLeg.L"]][2] - rig.H[rig.i["Foot.L"]][2]) / (m["rest"]["leftUpperLeg"][1] - m["ankle_height"])


STOP = .10   # 動いている途中で終わる素材が、止まるまでの時間の目安（秒）
def sampler(m, times, speed):
    """時刻 → 素材のコマ。コマの間は3次でつなぐ（直線でつなぐと、コマの境で加速度が跳ねる）。くり返さない素材の終わりより後は、残った勢いを弱めながら止まる"""
    from scipy.interpolate import CubicSpline
    n = m["frames"]; times = np.asarray(times, float) * speed; cyc = m["loop"].get("type") == "cycle"; warp, info = air_time(m)
    if warp is not None: times = np.interp(times, warp, np.arange(n) / m["fps"]) + np.maximum(times - warp[-1], 0)
    f = times * m["fps"]; laps = np.floor(f / n) if cyc else 0 * f; f = f - laps * n if cyc else np.maximum(f, 0); past = np.zeros(len(f)) if cyc else STOP * m["fps"] * (1 - np.exp(-np.maximum(f - n + 1, 0) / (STOP * m["fps"]))); d0 = lap_shift(m) if cyc else np.zeros(3); w = min(10, n // 4)
    def pick(x, move=False, turn=False):
        x = np.asarray(x, float)
        if not cyc: s = CubicSpline(np.arange(n), x, axis=0); return s(np.minimum(f, n - 1)) + past.reshape((-1,) + (1,) * (x.ndim - 1)) * s(n - 1, 1)
        d = d0 if move else 0 * x[0]; e = -1. if turn else 1.; gap = x[0] * e + d - x[-1] - ((x[1] - x[0]) * e + x[-1] - x[-2]) / 2; x = x + gap * ss(n - 1 - w, n - .5, np.arange(n))[:, None]; j = np.arange(-3, n + 4); return CubicSpline(j, x[j % n] * (e ** np.abs(np.floor_divide(j, n)))[:, None] + np.floor_divide(j, n)[:, None] * d, axis=0)(f) + laps[:, None] * d   # 1周の継ぎ目の段は、終わりの数コマに分けて消す
    return pick, f, np.minimum(np.round(f).astype(int), n - 1), info


def lap_shift(m):
    """1周で進む量。両端で着いている足があれば、その足が動かない値"""
    o = []
    for s in ("left", "right"):
        c, x = m["contact"][s], np.asarray(m["foot"][s], float)
        if c[0] and c[-1]: o.append(x[-1] - x[0])
    h = np.asarray(m["hips_pos"], float); d = np.mean(o, 0) if o else h[-1] - h[0] + (h[1] - h[0] + h[-1] - h[-2]) / 2; d[1] = 0; return d


def retarget(rig, m, times, speed=1., scale=1.054, limit=.14, _samp=None):
    """戻り値 (G, pel, feet, touch)。足は、着いている間は滑らない位置へ置き直す"""
    from .body import ground
    pick, f, near, _ = _samp if _samp is not None else sampler(m, times, speed); W, G, rest = {}, {}, {k: Q @ np.array(v) for k, v in m["rest"].items()}
    for h in m["bones"]:
        q = np.asarray(m["rot"][h], float); s = np.sign((q[1:] * q[:-1]).sum(1)); q = q * np.r_[1, np.cumprod(np.where(s == 0, 1, s))][:, None]
        q = smooth(q, .5); r = quat_m(pick(q, turn=q[0] @ q[-1] < 0)); W[h] = W[PAR[h]] @ r if h in PAR else r
    for h, t in MAP.items():
        if h not in W: continue
        g = Q @ W[h] @ Q.T; base, sd = (t.split(".") + [""])[:2]; key = {"Hand": "Forearm"}.get(base, base)
        if key in SRC:   # 休止の腕・脚の向きの差を足す
            side = "left" if sd == "L" else "right"; x, y = SRC[key].split(); g = g @ between(rig.H[rig.i[f"{NEXT[key]}.{sd}"]] - rig.H[rig.i[f"{key}.{sd}"]], rest[side + y] - rest[side + x])
        G[t] = g
    H = lambda n: rig.H[rig.i[n]]; drop = of(rig).drop; k = leg_ratio(rig, m); pel = pick(m["hips_pos"], True) @ Q.T * k + [0, 0, drop]; feet, touch = {}, {}
    for s, sd in (("left", "L"), ("right", "R")):
        r0 = rest[f"{s}Foot"]; tg = pick(m["foot"][s], True) @ Q.T; h0 = H(f"Foot.{sd}") + [0, 0, drop]; feet[sd] = np.c_[(tg[:, :2] - r0[:2]) * k + h0[:2], h0[2] + (tg[:, 2] - m["ankle_height"]) * k]; touch[sd] = np.asarray(m["contact"][s])[near] > 0
    dt = float(np.diff(times).mean()) if len(f) > 1 else 1 / 24; pel, feet, touch = ground(rig, G, pel, feet, touch, dt, scale, limit); fingers(rig, m.get("hands", {}), G, f, len(f)); return G, pel, feet, touch
