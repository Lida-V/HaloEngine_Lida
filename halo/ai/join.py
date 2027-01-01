# Copyright (c) 2026 Lida
"""素材の動きどうしをつないで、1本の素材にする。できた物は assets/motions/joined/<名前>.json で、ほかの素材と同じように "motion": "<名前>" と書いて使う。
つなぎは、作れる方法を全部試して、いちばん無理の少ない物を自動で選ぶ（how: "auto"）。MotionBricks が入っていれば候補に加わり、
無ければ、エンジンの計算だけでつなぐ。できた素材は、モデルの無いPCでも同じ動きになる。

手順（JSON）：
  {"name": "J_構えからピース", "title": "構えから振り向いてピース",
   "clips": ["K004",
             {"id": "P003", "from": 0.5, "to": 4, "at": [0.4, 0], "turn": 90, "seconds": 1.2},
             {"motion": {"type": "walk", "speed": 1.0}, "length": 3}]}
  from・to   その素材の使う範囲（秒）。省くと最初から最後まで
  at         前の動きの終わりから見た立ち位置 [前, 左] m。省くとその場（片足を軸にして、踏み替えが少ない方を選ぶ）
  turn       前の動きの終わりから見た向き。左回りが正の度
  seconds    つなぎの長さ 0.6〜1.9 秒。省くと、足の直しと勢いがいちばん小さい長さを選ぶ
  motion     id の代わりに、計算で作る動き（walk・run・turn・jump・spin・idle・dance）を書く。書き方は作品のカットの motion と同じ（halo/ai/made.py）
  length     motion の長さ（秒）。踊りは、省くと1周または最後の拍まで
  how        "auto"（既定）  作れる方法を比べて選ぶ
             "ai"            MotionBricks。入っていなければ止まる
             "step"          姿勢を混ぜ、ずれる足は踏み替える（モデル不要）
             "blend"         姿勢を混ぜるだけ（モデル不要。すぐ隣の姿勢用）
剣を持つ素材（S）は、剣を持つ素材どうしだけをつなげる。

モデルは、足を踏み替えずに引きずることがある。そこで plant が、着いている足を床に止め、動かす足は持ち上げて運ぶ形へ直す。"""
import json, re
from pathlib import Path
import numpy as np
from ..core.geom import ROOT
from ..move import clips
from ..move.tools import exp, log, between, quat_m, runs, slerp, smooth, ss5, unit
from . import bricks as K, made
RATE = K.RATE; DIR = clips.JOINED; KEYS = {"id", "motion", "length", "from", "to", "at", "turn", "seconds", "how"}; HOWS = ("ai", "step", "blend"); FAR = 1.6      # 1回のつなぎで動ける距離 m（素材の体で）
_std = lambda: clips.load("P001")
BONES = list(K.MAP); PAR = clips.PAR


def rest(m): return {k: np.asarray(v, float) for k, v in m["rest"].items()}


def dirs(r): return {a: unit(r[b] - r[a]) for a, b in K.LIMB.items()}


def read(m, R):
    """素材 → Pose。腕と脚の休止の向きは、標準の骨組み R にそろえる"""
    r = rest(m); a, b = dirs(r), dirs(R); W = {}
    for h in BONES: q = quat_m(np.asarray(m["rot"][h], float)); W[h] = W[PAR[h]] @ q if h in PAR else q
    mid = (r["leftUpperLeg"] + r["rightUpperLeg"]) / 2; hip = r["hips"] + np.asarray(m["hips_pos"], float) + W["hips"] @ (mid - r["hips"]); W = {h: v @ between(b[h], a[h]) if h in a else v for h, v in W.items()}
    return K.Pose(W, (hip - [0, r["leftFoot"][1], 0]) / K.leg(r), np.stack([np.asarray(m["contact"][s]) > 0 for s in ("left", "right")], 1))


def points(p, R):
    """標準の骨組みでの、骨の付け根の位置 {骨: (n,3)}"""
    mid = (R["leftUpperLeg"] + R["rightUpperLeg"]) / 2; P = {"hips": p.hip * K.leg(R) + [0, R["leftFoot"][1], 0] - p.W["hips"] @ (mid - R["hips"])}
    for h in BONES[1:]: P[h] = P[PAR[h]] + p.W[PAR[h]] @ (R[h] - R[PAR[h]])
    return P


def facing(p, k): v = p.W["hips"][k][:, 2]; return np.arctan2(v[0], v[2])


def stand(p, k, R):
    """立っている場所：着いている足のまん中（浮いていれば股の真下）"""
    P = points(p[slice(k, k + 1)], R); f = np.array([(P[f"{s}Foot"][0] + P[f"{s}Toes"][0]) / 2 for s in ("left", "right")]); t = p.touch[k]; x = f[t].mean(0) if t.any() else P["hips"][0]; return x * [1, 0, 1]


def move(p, a, frm, to, R):
    """場所 frm を中心に a ラジアン回して、to へ置く"""
    Y = K.yaw(a); L = K.leg(R); return K.Pose({h: Y @ v for h, v in p.W.items()}, ((p.hip * L * [1, 0, 1] - frm) @ Y.T + to + p.hip * L * [0, 1, 0]) / L, p.touch)


def local(W): return {h: np.swapaxes(W[PAR[h]], -1, -2) @ W[h] if h in PAR else W[h] for h in BONES}


def world(L):
    W = {}
    for h in BONES: W[h] = W[PAR[h]] @ L[h] if h in PAR else L[h]
    return W


def pin(g, a, b):
    """作った動き g の両端を、前の最後 a と次の最初 b にぴったり合わせる。ずれは反対の端へ向けて弱める。戻り値 (動き, 合わせる前のずれ 度・脚の長さ比)"""
    n = len(g); w = np.arange(n) / (n - 1); G, A, B = local(g.W), local(a.W), local(b.W); far = 0.
    for h in BONES:
        da, db = log(G[h][0].T @ A[h][0]), log(G[h][-1].T @ B[h][0]); far = max(far, np.degrees(np.linalg.norm(da)), np.degrees(np.linalg.norm(db))); G[h] = G[h] @ exp(da * (1 - w)[:, None] + db * w[:, None])
    ha, hb = a.hip[0] - g.hip[0], b.hip[0] - g.hip[-1]; t = g.touch.copy(); t[0], t[-1] = a.touch[0], b.touch[0]
    return K.Pose(world(G), g.hip + ha * (1 - w)[:, None] + hb * w[:, None], t), dict(角度=round(float(far), 1), 位置=round(float(max(np.linalg.norm(ha), np.linalg.norm(hb))), 3))


def blend(a, b, n):
    """モデルを使わないつなぎ。姿勢を順に混ぜるだけ"""
    w = ss5(0, n - 1, np.arange(n)); A, B = local(a.W), local(b.W); return K.Pose(world({h: slerp(np.repeat(A[h][-1:], n, 0), np.repeat(B[h][:1], n, 0), w) for h in BONES}), a.hip[-1] + (b.hip[0] - a.hip[-1]) * w[:, None], np.where((w < .5)[:, None], a.touch[-1], b.touch[0]))


def foot_at(P, k, s): return (P[f"{s}Foot"][k] + P[f"{s}Toes"][k]) / 2 * [1, 0, 1]


def clean(t, short=3):
    """短すぎる接地と、短すぎる浮きをならす（両端のコマは変えない）"""
    t = t.copy()
    for v in (False, True):
        for i, j in runs(t == v):
            if 0 < i and j < len(t) and j - i < short: t[i:j] = not v
    return t


def step_time(d): return float(np.clip(.24 + .4 * d, .24, .55))


def plant(g, R):
    """足を床に止める。g の両端のコマは正しい置き場所にある。戻り値 (動き, 報告)"""
    n = len(g); P = points(g, R); W = dict(g.W); T = np.zeros((n, 2), bool); drag, path, plan = 0., {}, []
    for k, s in enumerate(("left", "right")):
        q = P[f"{s}Foot"].copy(); y0 = R[f"{s}Foot"][1]; t = clean(g.touch[:, k]); v = np.linalg.norm(np.diff(q[:, [0, 2]], axis=0), axis=1); drag = max(drag, float((v * (t[1:] & t[:-1])).sum())); d = np.linalg.norm((q[-1] - q[0])[[0, 2]]); w = np.degrees(np.linalg.norm(log(W[f"{s}Foot"][0].T @ W[f"{s}Foot"][-1])))
        if t.all() and (d > .03 or w > 12): plan.append([k, int(np.argmax(smooth(v, 3.))), min(int(round(step_time(d) * RATE)), n - 4)])      # 着いたまま動いた足：いちばん速い所で踏み替える
        path[k] = q; T[:, k] = t
    if len(plan) == 2:      # 両足とも踏み替えるなら、順番に
        a, b = sorted(plan, key=lambda x: x[1]); m = (n - 2) // 2; a[2], b[2] = min(a[2], max(m - 1, 4)), min(b[2], max(m - 1, 4)); a[1] = min(a[1], m - a[2] // 2); b[1] = max(b[1], n - 1 - m + b[2] // 2)
    made = 0
    for k, c, l in plan: i = int(np.clip(c - l // 2, 2, n - 2 - l)); T[i:i + l, k] = False; made += 1
    stretch = 0.
    for k, s in enumerate(("left", "right")):
        q, t, y0 = path[k], T[:, k], R[f"{s}Foot"][1]; F = W[f"{s}Foot"].copy(); K0 = P[f"{s}Foot"].copy(); L = runs(t); A = []
        for i, j in L:      # 着いている間は1か所に止める
            m = 0 if i == 0 else n - 1 if j == n else (i + j) // 2; x = q[m].copy(); A.append((x, F[m].copy()))
            if i == 0 and j == n: u = np.linspace(0, 1, n)[:, None]; q[:] = q[0] + (q[-1] - q[0]) * u; F = slerp(np.repeat(F[:1], n, 0), np.repeat(F[-1:], n, 0), u[:, 0])
            else: q[i:j] = x; F[i:j] = F[m]
        for a, b in runs(~t):      # 浮いている間は、元の道すじに、両側のずれをなめらかに足す
            u = ss5(a - 1, b, np.arange(a, b)); d0 = q[a - 1] - K0[a - 1] if a else 0 * q[0]; d1 = q[b] - K0[b] if b < n else 0 * q[0]; q[a:b] = K0[a:b] + d0 * (1 - u)[:, None] + d1 * u[:, None]
            r0 = log(W[f"{s}Foot"][a - 1].T @ F[a - 1]) if a else np.zeros(3); r1 = log(W[f"{s}Foot"][b].T @ F[b]) if b < n else np.zeros(3); F[a:b] = W[f"{s}Foot"][a:b] @ exp(r0 * (1 - u)[:, None] + r1 * u[:, None])
            if a and b < n: far = np.linalg.norm((q[b] - q[a - 1])[[0, 2]]); h = np.sin(np.pi * (np.arange(a, b) - a + 1) / (b - a + 1)) ** 2 * (.035 + .08 * far); q[a:b, 1] = np.maximum(q[a:b, 1], np.minimum(q[a - 1, 1], q[b, 1]) + h)
        q[:, 1] = np.maximum(q[:, 1], y0 - .004); stretch = max(stretch, reach(W, P, q, s, R)); W[f"{s}Toes"] = F @ np.swapaxes(g.W[f"{s}Foot"], -1, -2) @ g.W[f"{s}Toes"]; W[f"{s}Foot"] = F
    return K.Pose(W, g.hip, T), dict(引きずり_cm=round(drag * 100, 1), 踏み替え=made, 脚の届かなさ_cm=round(stretch * 100, 1))


def reach(W, P, q, s, R):
    """足首を q へ。ひざの向きは元のまま、ももとすねを置き直す。戻り値は、脚を伸ばしても届かなかった長さ m"""
    U, N = f"{s}UpperLeg", f"{s}LowerLeg"; u, k = P[U], P[N]; a, b = R[N] - R[U], R[f"{s}Foot"] - R[N]; l1, l2 = np.linalg.norm(a), np.linalg.norm(b); v = q - u; d = np.linalg.norm(v, axis=1); c = np.clip(d, .05, (l1 + l2) * .9995); e = unit(v); pole = k - u; fwd = W["hips"][:, :, 2] * .02; pole = pole + fwd; pole = unit(pole - (pole * e).sum(1)[:, None] * e); x = (l1 ** 2 - l2 ** 2 + c ** 2) / (2 * c); y = np.sqrt(np.maximum(l1 ** 2 - x ** 2, 0)); m = u + e * x[:, None] + pole * y[:, None]; end = u + e * c[:, None]
    old = k - u, P[f"{s}Foot"] - k; W[U] = between(unit(old[0]), unit(m - u)) @ W[U]; W[N] = between(unit(old[1]), unit(end - m)) @ W[N]; return float(np.max(d - c, initial=0))


def judge(p, i, j, R):
    """つなぎ（i〜j コマ）の数。滑り：着いている足が床の上を動いた長さ cm。沈み：足が床へ入った深さ cm。勢い：骨の付け根の加速の最大 m/秒²。腰の勢い：腰だけの同じ値（急にしゃがむと大きい）"""
    P = points(p, R); s = slice(max(i - 3, 0), min(j + 4, len(p))); slip = low = 0.
    for k, a in enumerate(("left", "right")):
        for h in ("Foot", "Toes"):
            q = P[a + h][s]; on = p.touch[s, k]; y0 = R[a + h][1]; near = on[1:] & on[:-1] & (q[1:, 1] < y0 + .03) & (q[:-1, 1] < y0 + .03); slip = max(slip, float((np.linalg.norm(np.diff(q[:, [0, 2]], axis=0), axis=1) * near).sum())); low = max(low, float(np.max(y0 - q[:, 1], initial=0)))
    acc = max(float(np.linalg.norm(np.diff(P[h][s], 2, axis=0), axis=1).max(initial=0)) for h in BONES) * RATE ** 2; hip = float(np.linalg.norm(np.diff(smooth(P["hips"][s], 1.5), 2, axis=0), axis=1).max(initial=0)) * RATE ** 2; return dict(滑り_cm=round(slip * 100, 1), 沈み_cm=round(low * 100, 1), 勢い=round(acc, 1), 腰の勢い=round(hip, 1))


def cost(q): return (q["腰の勢い"] / 4) ** 2 + q["引きずり_cm"] / 12 + q["滑り_cm"] / 3 + q["沈み_cm"] / 2 + q["勢い"] / 40 + q["脚の届かなさ_cm"] + q["踏み替え"] * .3 + abs(q["秒"] - .9) * .3


def usable():
    """今のPCで使えるつなぎ方 → (方法の並び, MotionBricks を使えない理由か None)"""
    from . import store
    try:
        store.need("motionbricks"); K.load(); return HOWS, None
    except store.Missing as e: return HOWS[1:], str(e)
    except Exception as e: return HOWS[1:], f"MotionBricks を読み込めません（{e}）"      # 壊れたモデルや onnxruntime の不具合でも、計算のつなぎは続ける


def bridge(a, B, R, seconds=None, how="auto"):
    """a の終わりから、次の動きの始まりまで。how が auto なら、使える方法を全部作り、無理の少ない物を選ぶ。戻り値は one と同じ"""
    if how != "auto": return one(a, B, R, seconds, how)
    L, why = usable(); made = {h: one(a, B, R, seconds, h) for h in L}; k = min(L, key=lambda h: cost(made[h][2])); i, g, r = made[k]
    return i, g, r | dict(比べた方法={h: round(float(cost(q[2])), 2) for h, q in made.items()}, **({"MotionBricks": why} if why else {}))


def one(a, B, R, seconds=None, how="ai"):
    """a の終わりから、次の動きの始まりまで。B は次の動きを置いた候補の並び。戻り値 (選んだ候補の番号, 両端のコマを含む動き, 報告)"""
    size = lambda t: 4 * t - 2 * K.EDGE; T = list(K.TOKENS); J, G = [], []
    if seconds is not None: T = [min(T, key=lambda t: abs(size(t) - 1 - seconds * RATE))]
    for n, b in enumerate(B):
        made = [(blend(a, b, size(t)), None) for t in T] if how != "ai" else [pin(g, a[-1:], b[:1]) for g in K.load().make(a[-4:], b[:4], R, T)]
        for g, off in made: g, foot = plant(g, R) if how != "blend" else (g, dict(引きずり_cm=0., 踏み替え=0, 脚の届かなさ_cm=0.)); h = a[-8:-1]; G.append((n, g)); J.append(judge(cat([h, g, b[1:8]]), len(h), len(h) + len(g) - 1, R) | foot | dict(秒=round((len(g) - 1) / RATE, 2), 合わせ込み=off))
    k = min(range(len(J)), key=lambda i: cost(J[i])); return *G[k], dict(J[k], 作り方=how, 候補の数=len(J))


def cat(L): L = [p for p in L if len(p)]; return K.Pose({h: np.concatenate([p.W[h] for p in L]) for h in BONES}, np.concatenate([p.hip for p in L]), np.concatenate([p.touch for p in L]))


def tidy(spec):
    """手順の検査。足りない所と、使える値を返す"""
    if not isinstance(spec, dict) or not isinstance(spec.get("clips"), list) or len(spec["clips"]) < 2: raise ValueError('手順には "clips" に2本以上の素材を書いてください')
    name = str(spec.get("name", ""))
    if not re.fullmatch(r"[\w\-]{1,60}", name): raise ValueError('"name" は文字・数字・_・- だけで書いてください（例 J_構えからピース）')
    if name in clips.names(): raise ValueError(f"{name} は元からある素材の名前です")
    out = []
    for i, c in enumerate(spec["clips"]):
        c = dict(id=c) if isinstance(c, str) else dict(c); w = f"clips[{i}]"
        if bad := set(c) - KEYS: raise ValueError(f"{w} の {', '.join(sorted(bad))} は使えません。使えるのは {', '.join(sorted(KEYS))}")
        if c.get("id") == name: raise ValueError(f"{w} が、作る素材そのものを指しています")
        if ("motion" in c) == ("id" in c): raise ValueError(f"{w} には id（素材）か motion（計算で作る動き）のどちらかを書いてください")
        if "length" in c and "motion" not in c: raise ValueError(f"{w}.length は motion と一緒に使います。素材は from・to で切ってください")
        if "motion" in c: made.check(c["motion"], c.get("length"), f"{w}.motion"); m = made.clip(c["motion"], c.get("length")); c["id"] = c["motion"]["type"]
        else: m = clips.load(c["id"])
        end = m["frames"] / RATE; a, b = float(c.get("from", 0)), float(c.get("to", end)); b = min(b, end)
        if m["fps"] != RATE: raise ValueError(f"{w}：毎秒 {RATE} コマの素材だけ使えます")
        if not 0 <= a < b or round((b - a) * RATE) < 8: raise ValueError(f"{w}：from・to は 0〜{end:.2f} 秒の中で、0.27 秒以上あけてください")
        if i == 0 and set(c) & {"at", "turn", "seconds", "how"}: raise ValueError(f"{w}：at・turn・seconds・how は2本目から書けます")
        if c.get("how", "auto") not in ("auto", *HOWS): raise ValueError(f'{w}.how は "auto"・"ai"・"step"・"blend" のどれかです')
        if (x := c.get("seconds")) is not None and not .55 <= float(x) <= 1.95: raise ValueError(f"{w}.seconds は 0.6〜1.9")
        at = np.asarray(c.get("at", (0, 0)), float)
        if at.shape != (2,) or np.linalg.norm(at) > FAR: raise ValueError(f"{w}.at は [前, 左] m で、{FAR} m まで。遠くへは、間に歩く動きをはさんでください")
        out.append(c | dict(given=set(c), m=m, cut=slice(int(round(a * RATE)), int(round(b * RATE))), at=at, turn=float(c.get("turn", 0))))
    if len({"sword" in c["m"] for c in out}) > 1: raise ValueError("剣を持つ素材（S）は、剣を持つ素材どうしだけをつなげます")
    return name, out


def make(spec):
    """手順 → (素材の辞書, 報告)"""
    name, C = tidy(spec); std = _std(); R = rest(std); parts, where, rep = [], [], []; n = 0
    for c in C:
        p = read(c["m"], R)[c["cut"]]
        if parts:
            a = cat(parts); f = facing(a, -1) if len(a) else 0.; t = np.radians(c["turn"]); fwd = np.array([np.sin(f), 0, np.cos(f)]); left = np.array([np.cos(f), 0, -np.sin(f)]); go = lambda frm, to: move(p, f + t - facing(p, 0), frm, to, R)
            if "at" in c["given"]: B = [go(stand(p, 0, R), stand(a, len(a) - 1, R) + fwd * c["at"][0] + left * c["at"][1])]
            else: Pa, Pb = points(a[-1:], R), points(p[:1], R); B = [go(foot_at(Pb, 0, s), foot_at(Pa, 0, s)) for i, s in enumerate(("left", "right")) if a.touch[-1, i] and p.touch[0, i]] or [go(stand(p, 0, R), stand(a, len(a) - 1, R))]
            i, g, r = bridge(a, B, R, c.get("seconds"), c.get("how", "auto")); p = B[i]; parts.append(g[1:-1]); rep.append(dict(前=where[-1][0], 次=c["id"], 開始秒=round((n - 1) / RATE, 2)) | r); n += len(g) - 2
        parts.append(p); where.append((c["id"], n, n + len(p), c)); n += len(p)
    return write(name, spec.get("title") or name, cat(parts), R, std, where) | dict(joins=rep), rep


def quat(M):
    """回転の列 → x y z w。前のコマと同じ側の符号にそろえる"""
    from scipy.spatial.transform import Rotation
    q = Rotation.from_matrix(M).as_quat(); s = np.sign((q[1:] * q[:-1]).sum(1)); return q * np.r_[1, np.cumprod(np.where(s == 0, 1, s))][:, None]


def write(name, title, p, R, std, where):
    P = points(p, R); L = local(p.W); n = len(p); r = lambda x, d=4: np.round(x, d).tolist()
    out = dict(version=2, id=name, name=title, category="10_つなぎ", source="+".join(dict.fromkeys(i for i, *_ in where)), fps=RATE, frames=n, hips_height=std["hips_height"], ankle_height=std["ankle_height"], toe_height=std["toe_height"], loop=dict(type="restart", delta=[0, 0, 0], blend=12, hold=10), bones=BONES, rest=std["rest"], hips_pos=r(P["hips"] - R["hips"]), foot={s: r(P[f"{s}Foot"]) for s in ("left", "right")}, toe={s: r(P[f"{s}Toes"]) for s in ("left", "right")}, contact={s: p.touch[:, i].astype(int).tolist() for i, s in enumerate(("left", "right"))}, rot={h: r(quat(L[h]), 5) for h in BONES}, hands=dict(mix=hands(where, n)), non_commercial=sorted({i for i, *_, c in where if c["m"]["non_commercial"]}))
    if any(c["m"].get("swing") for *_, c in where): out["swing"] = True      # 踊りを含む：取り込み素体の髪と裾も揺らす（halo/dance/finish.py）
    if e := faces(where, n): out["expression"] = e
    if b := [round(t - c["cut"].start / RATE + a / RATE, 4) for _, a, e_, c in where for t in c["m"].get("beats", []) if c["cut"].start <= t * RATE < c["cut"].stop]: out["beats"] = b
    if "sword" in where[0][3]["m"]: out["sword"] = sword(where, n); out["prop"] = "sword"
    return out


def ramp(where, n, k):
    """k 番目の素材の効き 0〜1。つなぎの間に、次へ移る"""
    w = np.zeros(n); a, b = where[k][1:3]; w[a:b] = 1; t = np.arange(n)
    if k: s = where[k - 1][2] - 1; w[s:a] = ss5(s, a, t[s:a])
    else: w[:a] = 1
    if k < len(where) - 1: e = where[k + 1][1]; w[b - 1:e] = 1 - ss5(b - 1, e, t[b - 1:e])
    return w


def hands(where, n):
    """手の形。素材ごとの形と効きを並べる（tools.fingers が足し合わせる）"""
    out = []
    for k, (_, a, b, c) in enumerate(where):
        w = ramp(where, n, k); top = c["m"].get("hands", {})
        for h in top.get("mix") or [top]:      # つないだ素材・踊りは、手の形をいくつも持つ
            q = {}
            for s in ("left", "right"): x = np.asarray(h["weight"][s], float)[c["cut"]] if isinstance(h.get("weight"), dict) else np.ones(b - a); q[s] = np.round(w * np.interp(np.arange(n), np.arange(a, b), x), 3).tolist()
            out.append(dict(left=h.get("left", "relax"), right=h.get("right", "relax"), weight=q))
    return out


def faces(where, n):
    """表情の鍵（秒）。表情を持たない動きへ移る所では、素の顔へ戻す"""
    out = []
    for _, a, b, c in where:
        s, L = c["cut"].start / RATE, [dict(q) for q in c["m"].get("expression", [])]; old = [q for q in L if q["t"] <= s]; new = [q for q in L if s < q["t"] < c["cut"].stop / RATE]
        if old: out.append(old[-1] | dict(t=a / RATE))
        elif out: out.append(dict(t=a / RATE, over=.3))
        out += [q | dict(t=q["t"] - s + a / RATE) for q in new]
    out = [q | dict(t=round(q["t"], 4)) for q in out]
    if out and out[0]["t"] <= 0: out[0] = out[0] | dict(over=.001)      # 最初のコマは、変わりかけの顔にしない
    return out if any(set(q) - {"t", "over"} for q in out) else []


def sword(where, n):
    """柄と刃は上胸から見た値なので、つなぎの間はそのまま次へ移す"""
    o = {k: v for k, v in where[0][3]["m"]["sword"].items() if k not in ("grip", "blade", "two")}; W = [ramp(where, n, k) for k in range(len(where))]
    for key in ("grip", "blade", "two"):
        y = 0
        for w, (_, a, b, c) in zip(W, where): x = np.asarray(c["m"]["sword"][key], float)[c["cut"]].reshape(b - a, -1); y = y + w[:, None] * np.stack([np.interp(np.arange(n), np.arange(a, b), x[:, i]) for i in range(x.shape[1])], 1)
        if key == "blade": y = unit(y)
        o[key] = np.round(y[:, 0] if key == "two" else y, 4).tolist()
    return o


def run(file):
    f = Path(file); spec = json.loads(f.read_text("utf8")); m, rep = make(spec); DIR.mkdir(parents=True, exist_ok=True); p = DIR / f"{m['id']}.json"; t = p.with_suffix(".tmp"); t.write_text(json.dumps(m | dict(recipe=spec), ensure_ascii=False, separators=(",", ":")), "utf8"); t.replace(p)
    return dict(file=str(p), motion=m["id"], seconds=round(m["frames"] / RATE, 2), joins=rep, non_commercial=m["non_commercial"], next=f'見る：python -m halo motion <作品> --clip {m["id"]}　使う："motion": "{m["id"]}"')


def trial():
    """取得した直後の試し生成。商用に使える素材2本をつないで、値が壊れていないかを見る"""
    m, r = make(dict(name="trial", clips=[dict(id="K004", to=1.), dict(id="P003", to=1.)])); return dict(ok=bool(np.isfinite(m["hips_pos"]).all()) and r[0]["沈み_cm"] < 5, frames=m["frames"], join=r[0])
