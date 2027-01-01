# Copyright (c) 2026 Lida
"""人が曲げられる限界の姿勢と、全身をつなげた大きい動きのテンプレート（limits.json）。名前で呼び出し、どの人物にも使う。立ち姿からその形になるまでの途中も見る。

姿勢の書き方（度。書かない所は立ち姿のまま）
  体      前へ・横へ（＋は本人の左）・回す（＋は本人の左）・つながり（1 で、脚を上げた分だけ骨盤と腰が付いて動く。whole.py の rhythm）
  背骨    前へ（−は反る）・横へ・ひねる        首    前へ・横へ・ひねる
  脚      上げる（前へ。−は後ろへ）・開く・外へ回す・ひざ・足首（平らに立った足が0、＋は甲を伸ばす）・足首を内へ（足の裏を内へ向ける）・足首をひねる・つま先（＋は反らす）
  腕      上げる（0 は下・90 は水平・180 は真上）・前へ（0 は真横・90 は前・−90 は後ろ・90 より先は反対側へ）・ねじる（−は外へ）・ひじ・手のひら（前腕のひねり）・手首（＋は手のひら側・−は甲側）・手首を横へ（＋は親指側）・肩を上へ・肩を後ろへ
          肩甲骨と鎖骨は、腕の向きに合わせて自動で動く（move/girdle.py）。肩を上へ・後ろへは、それに足す分
  指      手の形の名前（FINGERS か、halo/body/hands.py の SHAPES）
  左脚・右脚・左腕・右腕・左指・右指と書くと片側だけ。名前の後ろに「（逆）」を付けると、左右を入れ替えた姿勢になる
  足場    "左"・"右"・"両"。その足を床に着けたまま重心を乗せ、関節の力も調べる。書かなければ、いちばん低い所を床に置くだけ
  寄り    "手"・"足"・"肩"。全身の図に加えて、寄りの図も描く
動きは「流れ」に、秒と姿勢を並べる。間は、なめらかにつなぐ。
骨が無い体（指・つま先・ねじれ骨など）では、ある骨だけを動かす"""
import json
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import whole

FPS = 24
OTHER = "（逆）"
BEND, HOLD = 1.4, .5      # 立ち姿から限界まで曲げる秒数と、止める秒数
# 手の形：指ごとの曲げ（付け根・第2・第1関節。−は反らす）と、横の開き。限界の値は、自分の力でなく押して反らしたとき【仮】
FINGERS = {"反らす": dict(曲げ=(-45, -5, -20), 開く=4, 親指=(-15, -10, -35)), "広げる": dict(曲げ=(-5, 0, 0), 開く=20, 親指=(-10, -5, -10)), "かぎ": dict(曲げ=(0, 108, 75), 開く=0, 親指=(10, 30, 60)), "付け根を折る": dict(曲げ=(92, 0, 0), 開く=0, 親指=(30, 10, 0)), "伸ばす": dict(曲げ=(0, 0, 0), 開く=0, 親指=(0, 0, 0))}


@lru_cache(None)
def book(): return json.loads((Path(__file__).with_suffix(".json")).read_text("utf8"))


def poses(): return list(book()["姿勢"])
def moves(): return list(book()["動き"])
def names(): return poses() + moves()
def known(n): n = n.removesuffix(OTHER); return n in book()["姿勢"] or n in book()["動き"]
def entry(n): b = n.removesuffix(OTHER); return book()["姿勢"].get(b) or book()["動き"].get(b)


def spec(q, other=False):
    """1つの姿勢（辞書）→ ({(場所, 名前): 値}, {"L": 指, "R": 指})。知らない言葉は止める"""
    out, F = {}, {}; ok = {k for k in whole.KEYS}; free = {"見る", "足場", "寄り", "秒", "流れ", "つなぐ"}
    def put(g, v):
        for k, x in v.items():
            if (g, k) not in ok: raise ValueError(f"知らない角度 {g[:2]}の「{k}」（使えるのは {'・'.join(b for a, b in whole.KEYS if a == g)}）")
            out[g, k] = float(x)
    for part in ("体", "背骨", "首"): put(part, q.get(part, {}))
    for part in ("脚", "腕"):
        for v, sides in ((q.get(part), "LR"), (q.get("左" + part), "L"), (q.get("右" + part), "R")):
            for s in sides if v else "": put(part + s, v)
    for k, sides in (("指", "LR"), ("左指", "L"), ("右指", "R")): F.update({s: q[k] for s in sides} if k in q else {})
    bad = set(q) - free - {"体", "背骨", "首", "指", "左指", "右指", "脚", "腕", "左脚", "右脚", "左腕", "右腕"}
    if bad: raise ValueError(f"知らない項目 {'・'.join(sorted(bad))}")
    if other:
        flip = {"L": "R", "R": "L"}; out = {(g[:-1] + flip[g[-1]] if g[-1] in "LR" else g, k): (-v if (g, k) in {("体", "横へ"), ("体", "回す"), ("背骨", "横へ"), ("背骨", "ひねる"), ("首", "横へ"), ("首", "ひねる")} else v) for (g, k), v in out.items()}; F = {flip[s]: v for s, v in F.items()}
    return out, F


def keys(name):
    """名前 → [(秒, 姿勢の辞書)]。姿勢だけの物は、立ち姿 → その姿勢 → 止める"""
    q = entry(name)
    if q is None: raise ValueError(f"知らない姿勢 {name}（使えるのは {'・'.join(names())}）")
    if "流れ" in q: return [(k["秒"], {**k, "体": {**q.get("体", {}), **k.get("体", {})}}) for k in q["流れ"]]      # 外に書いた「体」は、流れ全体に掛かる
    return [(0., {}), (BEND, q), (BEND + HOLD, q)]


def outside():
    """上限を超えて書いた姿勢 → [(姿勢, 場所, 値, 上限)]"""
    top = book()["人の可動域"]["この表の上限"]; bad = []
    for n in names():
        for _, q in keys(n):
            for (g, k), v in spec(q)[0].items():
                r = top.get({"背骨": "背骨", "首": "首"}.get(g, "") + k if g in ("背骨", "首") else "腕" + k if g[0] == "腕" and "腕" + k in top else k) if g != "体" else None
                if r and not r[0] <= v <= r[1]: bad.append((n, g + k, v, r))
    return bad


def track(rig, name, fps=FPS):
    """名前 → ({(場所, 名前): (F,)}, {側: [(手の形, 割合 (F,))]})"""
    from scipy.interpolate import PchipInterpolator
    K = keys(name); other = name.endswith(OTHER); t = np.array([k for k, _ in K], float); L = [spec(q, other) for _, q in K]; d = whole.default(rig); F = int(round(t[-1] * fps)) + 1; x = np.arange(F) / fps; q = {}
    for k in whole.KEYS: y = np.array([s.get(k, d[k]) for s, _ in L]); q[k] = np.full(F, y[0]) if np.ptp(y) < 1e-12 else PchipInterpolator(t, y)(np.clip(x, 0, t[-1]))
    H = {}
    for s in "LR":
        for n in dict.fromkeys(f[s] for _, f in L if s in f): H.setdefault(s, []).append((n, PchipInterpolator(t, [float(f.get(s) == n) for _, f in L])(np.clip(x, 0, t[-1]))))
    return q, H


def fingers(rig, name, side, w, skin):
    """手の形 → {骨: 手から見た回転 (F,3,3)}"""
    from ..body.fix import finger_axis
    from ..body.hands import SHAPES, hand, meet
    from ..move.tools import deg
    if name in FINGERS:
        q = FINGERS[name]; s = 1 if side == "L" else -1; G = {}
        for f in ("Thumb", "Index", "Middle", "Ring", "Little"):
            if f"{f}1.{side}" not in rig.i: continue
            b = q["親指"] if f == "Thumb" else q["曲げ"]; sp = 0. if f == "Thumb" else q["開く"] * dict(Index=1., Middle=0., Ring=.8, Little=1.5)[f] * (-1 if f == "Index" else 1); A = deg(np.array([0, 0, 1.]), s * sp * w)
            for j in (1, 2, 3): A = A @ deg(finger_axis(rig, f, s, j), b[j - 1] * w); G[f"{f}{j}.{side}"] = A
        return G
    if name not in SHAPES: raise ValueError(f"知らない手の形 {name}（使えるのは {'・'.join([*FINGERS, *SHAPES])}）")
    q = SHAPES[name]; q = dict(meet(rig, q, side, skin), meet=False) if q.get("meet") else q; L = [hand(rig, q, side, float(a)) for a in w]; return {n: np.stack([g[n] for g in L]) for n in L[0] if n in rig.i}


_BARE = {}


def barefoot(folder):
    """靴と服を着ける前の体（Base）。靴の中の肌は靴の形へ押し込んであるので、足首と足の指は、この体で見る。何もはいていない作品では None。
    組み立ての保存した段を読むだけなので、組んだことのある人物なら1秒ほど"""
    from .. import person, spec
    folder = Path(folder).resolve()
    if folder not in _BARE:
        c = spec.normalize(json.loads((folder / "project.json").read_text("utf8")))["character"]; N = [x[0] for x in person.chain(c, folder).steps]; at = [N.index(n) for n in ("肌の面", "服の用意") if n in N]
        _BARE[folder] = person.build(c, folder, upto=N[min(at) - 1])[0] if at and min(at) else None
    return _BARE[folder]


def solve(base, name, scale=1., fps=FPS):
    """立ち姿から限界の姿勢まで（または、流れ全体）の動き → Take。足場がある物は、重心を乗せて力まで調べる"""
    from types import SimpleNamespace

    from ..move.shape import measure
    from ..move.tools import exp, log
    from ..sew.sway import posed
    from .takes import Take
    t0 = time.time(); rig = base.rig; e = entry(name); q, H = track(rig, name, fps); G = whole.world(rig, whole.joints(rig, q)); F = len(q["体", "前へ"]); feet = {None: "", "左": "L", "右": "R", "両": "LR"}[e.get("足場")]; feet = {"L": "R", "R": "L"}.get(feet, feet) if name.endswith(OTHER) else feet; Q = np.zeros((F, 3)); info = None
    if feet:
        if getattr(rig, "_sole", None) is not base: rig.shape, rig._sole = measure(rig, base), base      # 靴まで含めた足の寸法。測る前の寸法だと、足が床へ約3cm 沈む
        G, Q, touch, lean = whole.stand(rig, scale, G, feet, fps)
        if len(feet) == 1: G = whole.lift(rig, G, Q, "R" if feet == "L" else "L", 1 / fps)
        if len(feet) == 2: G, Q = whole.plant(rig, G, Q, 1 / fps, scale, touch)
        n = whole.forces(rig, scale, G, Q, touch, fps); n["lean_deg_max"] = round(float(lean.max()), 1); info = SimpleNamespace(report={"shots": [{"numbers": n}]})
    for s, L in H.items():
        R = {}
        for n, w in L:
            for b, r in fingers(rig, n, s, w, base.face).items(): R[b] = R.get(b, 0.) + log(r)
        for b, v in R.items(): G[b] = G[f"Hand.{s}"] @ exp(v)
    D, P = rig.fk(G, Q)
    if not feet:      # 床に着く足を決めていない姿勢は、いちばん低い所を床に置く
        key = base.drive(D); low = np.full(F, np.inf)
        for p in base.parts.values():
            if not p.W or not len(p.T) or p.name.startswith(("Halo_Hair", "Hair")): continue
            low = np.minimum(low, np.min(posed(p, base, D, P, np.unique(np.asarray(p.T))[::9], key)[..., 2], 1))
        P = P.copy(); P[..., 2] -= low[None]
    return Take(name, D, P, info, round(time.time() - t0, 1))


def picture(s, path, which=None, views=(35, 150), size=(420, 460), wide=12, say=None):
    """姿勢の一覧。1つの姿勢を、斜め前と斜め後ろから全身で（下ばき姿）。動きは、いちばん曲がったコマ"""
    from PIL import Image, ImageDraw

    from ..core.fonts import font
    from . import look
    from .takes import deepest
    N = list(which or names()); hide = look.hide_for(s, "体"); off = {n for g in hide for n in s.sets.get(g, ())}; jobs = []; W, H = size
    for n in N:
        T = solve(s.base, n, s.scale); f = deepest(T) if "流れ" in entry(n) else T.F - 1; D, P = T.D[:, f], T.P[:, f]; X_ = look.points(s, D, P, off); turn = look.facing(s, D)
        for v in views: jobs.append((D, P, hide, look.fit(s, X_, turn + v, 6, size), size))
    R = look.draw(s, jobs, skins=("シェーダー",), say=say); n = len(views); rows = -(-len(N) // (wide // n)); bar = 34; im = Image.new("RGB", (wide * W, rows * (H + bar)), "white"); d = ImageDraw.Draw(im)
    for i, r in enumerate(R):
        q, v = divmod(i, n); c = q % (wide // n) * n + v; y = q // (wide // n) * (H + bar); im.paste(Image.fromarray(r["シェーダー"]), (c * W, y + bar)); v == 0 and d.text((c * W + 8, y + 5), N[q], font=font(20, True), fill=(24, 28, 44))
    im.save(path); return str(path)
