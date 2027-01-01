# Copyright (c) 2026 Lida
"""動きを全コマで数える検査。関節の跳び・逆に曲がるひざ・足の滑り・体のめり込み・動きの区間。"""
import numpy as np
from .gait import KNEE as HUMAN_KNEE
from .body import LIMIT, Body, contact_point, held, loads, outside, support, zmp
from .shape import of
from .tools import *
PASS = dict(slide=1.0, slide_max=5., balance=3.0, air=2.5, spin=10., push=3.5, jump=.035, penetration=2.0)


def jumps(rig, P, touch, fps, k, use=None):
    """関節の跳び。30fps相当の物理時間窓（加速度約 63m/秒²）で判定し、24/30/60/120fps 間で合否を揃える。
    速い蹴りや振りは、外れ方が何コマも続くので跳びと数えない。足が着く・離れる瞬間は、実際に衝撃があるので脚だけ 3 倍まで許す"""
    from scipy.ndimage import median_filter
    s = max(1, int(round(fps / 30.)))   # 30fps相当の物理時間刻み（24/30→1, 60→2, 120→4）
    lim = PASS["jump"] * (30. * s / fps) ** 2 * of(rig).top * k / 1.58; o = {}   # 物理加速度基準＋体格比例
    hw = max(2, int(round(fps * 2. / 24.))); ker = np.ones(2 * hw + 1, int)   # ±約0.083秒
    mw = max(7, int(round(fps * 7. / 30.)) | 1)                              # 約0.23秒（奇数窓）
    for n in ("Forearm", "Hand", "LowerLeg", "Foot"):
        for sd in "LR":
            x = P[rig.i[f"{n}.{sd}"]] * k
            m = len(x)
            if m > 2:
                # 各点 i で 30fps相当の前後 s コマ（端は取れる最大幅）との中点差をとる
                d = np.zeros(m - 2)
                if m > 2 * s:
                    d[s - 1:m - s - 1] = np.linalg.norm(x[s:m - s] - (x[2 * s:] + x[:m - 2 * s]) / 2, axis=1)
                for i in range(1, m - 1):
                    if i < s or i >= m - s:
                        kk = min(i, m - 1 - i)
                        d[i - 1] = np.linalg.norm(x[i] - (x[i + kk] + x[i - kk]) / 2) * (s / kk) ** 2
                hit = np.r_[0, np.diff(touch[sd].astype(int)) != 0] > 0; hit = np.convolve(hit, ker, "same")[1:-1] > 0; lm = np.where(hit & (n in ("LowerLeg", "Foot")), 3 * lim, lim * (2.4 if n == "Foot" else 1)); f = np.flatnonzero((d > lm) & (d > 2.2 * median_filter(d, mw, mode="nearest")) | (d > 4 * lim)) + 1
                if use is not None: f = f[use[f]]; d = d[use[1:-1]]
                if len(f): o[f"{n}.{sd}"] = dict(frames=f.tolist()[:12], count=len(f), max_cm=round(float(d.max()) * 100, 1))
    return o


def segments(x, fps, ratio=.12, low=.12):
    """速さの山ごとの [始まり, いちばん速い所, 終わり]（秒）と最高の速さ m/秒"""
    v = np.linalg.norm(diff(x, 1 / fps), axis=1); th = max(low, ratio * v.max()); return [dict(start=round(i / fps, 2), peak=round((i + int(v[i:j].argmax())) / fps, 2), end=round((j - 1) / fps, 2), speed=round(float(v[i:j].max()), 2)) for i, j in runs(v > th) if j - i >= max(2, .06 * fps)]


def inside(rig, D, P, k, sd):
    """片腕が、目安より深く体へ入っているコマ"""
    return _arms(rig, D, P, k, sd)[1]


def penetration(rig, D, P, k, use=None):
    """前腕・手が胴や頭へ入る深さ cm。2コマ以上続く物だけ"""
    o = {}
    for sd in "LR": o |= _arms(rig, D, P, k, sd, use)[0]
    return o


def _arms(rig, D, P, k, sd, use=None):
    o = {}; hit = np.zeros(len(P[0]), bool); sh = of(rig); wr = sh.limb["Hand"] * 1.1; cap = sh.caps(D, P, rig)
    a, h = P[rig.i[f"Forearm.{sd}"]], P[rig.i[f"Hand.{sd}"]]; tip = h + mv(D[rig.i[f"Hand.{sd}"]], (rig.T[rig.i[f"Hand.{sd}"]] - rig.H[rig.i[f"Hand.{sd}"]]) * 1.3)
    for n, p, q, r in cap:
        deep = np.zeros(len(P[0]))
        for s0, s1, rr in ((a * .4 + h * .6, h, wr), (h, tip, wr * .55)):
            for u in np.linspace(0, 1, 4): x = s0 + (s1 - s0) * u; ab = q - p; w = np.clip(((x - p) * ab).sum(1) / np.maximum((ab ** 2).sum(1), 1e-9), 0, 1); deep = np.maximum(deep, r + rr - np.linalg.norm(x - p - ab * w[:, None], axis=1))
        deep = deep if use is None else deep * use; bad = deep * k * 100 > PASS["penetration"]; hit |= bad; long = [j - i_ for i_, j in runs(bad) if j - i_ >= 2]
        if long and float(deep.max()) * k * 100 > o.get(f"Hand.{sd}→{n}", dict(max_cm=0))["max_cm"]: o[f"Hand.{sd}→{n}"] = dict(frames=int(sum(long)), max_cm=round(float(deep.max()) * k * 100, 1))
    return o, hit


def frames(rig, D, P, touch, fps, k, use=None):
    """全コマの検査。use: 数えるコマ"""
    kn = {s: a if use is None else a[use] for s, a in knee_angles(rig, D).items()}; back = {s: int((a < -3).sum()) for s, a in kn.items()}; x = {f"{n}.{s}": P[rig.i[f"{n}.{s}"]] * k for n in ("Hand", "Foot") for s in "LR"} | {"Head": P[rig.i["Head"]] * k}
    return dict(joint_jumps=jumps(rig, P, touch, fps, k, use), knee_backward_frames=sum(back.values()), knee_deg=[round(float(min(a.min() for a in kn.values())), 1), round(float(max(a.max() for a in kn.values())), 1)], penetration=penetration(rig, D, P, k, use), segments={n: segments(v, fps) for n, v in x.items()})


def walk_knee(rig, D, touch, fps):
    """歩きのひざを、目標の曲線とは別の物差し（実測15件の範囲 gait.KNEE）で見る。
    load: 着いてから体重が乗るまでの山、low: そのあと片足で伸びる底、swing: 振り出しの山（度、歩ごとの中央値）。out: 範囲から外れた項目。1周が無ければ空"""
    o = dict(load=[], low=[], swing=[]); A = knee_angles(rig, D)
    for s in "LR":
        c = np.diff(touch[s].astype(int)); on = np.flatnonzero(c == 1) + 1
        for a, b in zip(on, on[1:]):
            off = a + np.flatnonzero(~touch[s][a:b]); k = A[s]
            if len(off) and off[0] - a > .1 * fps and b - off[0] > .1 * fps: i = a + int(np.argmax(k[a:a + max(2, int(.25 * (b - a)))])); o["load"].append(k[i]); o["low"].append(k[i:off[0]].min()); o["swing"].append(k[off[0]:b].max())
    if not o["load"]: return {}
    r = {n: round(float(np.median(v)), 1) for n, v in o.items()}; return r | dict(human={n: list(v) for n, v in HUMAN_KNEE.items()}, out=[n for n, (lo, hi) in HUMAN_KNEE.items() if not lo <= r[n] <= hi])


def excess(r):
    """合格の線をどれだけ越えているか {項目: 割合}。越えていなければ空"""
    t = r["joint_force_Nm_per_kg"]; o = dict(slide=max(r["foot_slide_mm_per_frame"] / PASS["slide"], r["foot_slide_mm_max"] / PASS["slide_max"]), balance=r["balance_outside_cm_p95"] / PASS["balance"], air=r["air_accel_error"] / PASS["air"], spin=r["air_spin_drift_percent"] / PASS["spin"], push=r["floor_push_max"] / PASS["push"], pull=r["floor_pull_frames"] / 1, under=r["foot_under_floor_mm"] / 5, **{k: t[k] / LIMIT[k] for k in LIMIT}); o = {k: float(v) - 1 for k, v in o.items() if v > 1}
    if r["joint_jumps"]: o["jump"] = sum(v["max_cm"] * min(v["count"], 4) for v in r["joint_jumps"].values()) / 3.5
    if r["penetration"]: o["inside"] = sum(v["max_cm"] for v in r["penetration"].values()) / PASS["penetration"]
    if r["knee_backward_frames"]: o["knee_back"] = float(r["knee_backward_frames"])
    return o


def pick(E):
    """候補の excess の一覧 → 選ぶ番号。0番（基準）よりどの項目も悪くならない物の中で、合計がいちばん小さい物"""
    ok = [i for i, e in enumerate(E) if all(v <= E[0].get(k, 0) + .02 for k, v in e.items())]; return min(ok, key=lambda i: (round(sum(E[i].values()), 3), i))


def series(rig, G, pel, touch, fps, k, up, num, use=True):
    """検証画面に出す、コマごとの値。検査と同じ細かさで計算し、仕上がりのコマへ up コマずつまとめる（力は山を残す）。
    戻り値 {"force": {"ankle.L": Nm/kg}, "push": 床を押す力 体重の倍率, "slide": {L/R: mm/コマ}, "bad": {項目: コマごとの真偽}}。bad は、検査で通らなかった項目だけ"""
    b = Body(rig, k); dt = 1 / fps; st = b.state(G, pel, dt); pts, on = support(b, st, touch); q, a = zmp(st, b, dt); tau, _, _, kneel = loads(b, st, pts, on, q, a, dt); n = len(pel); air = ~on.any(1); push = np.where(air, 0, (a[:, 2] + G9) / G9); push[[0, -1]] = push[[1, -2]] if n > 2 else push[[0, -1]]
    top = lambda x: np.stack([x[i::up][:len(x[::up])] for i in range(up)]).max(0); sl = {}
    for sd in "LR":
        i = rig.i[f"Foot.{sd}"]; D, P = st["D"][i], st["P"][i]; s = contact_point(rig, sd, D); v = np.linalg.norm((P[1:] + mv(D[1:], s) - P[:-1] - mv(D[:-1], s))[:, :2], axis=1) * k * 1000; sl[sd] = np.r_[0, v * (touch[sd][1:] & touch[sd][:-1])]
    e = excess(num); ground = ~air & (push > .35); bad = {}; ok = ~kneel & (np.arange(n) > 0) & (np.arange(n) < n - 1); t = {j: np.maximum(*(held(np.where(ok, tau[f"{j}.{s}"], 0), dt) for s in "LR")) for j in LIMIT}
    for j in LIMIT:
        if j in e: bad[j] = t[j] > LIMIT[j]
    if "balance" in e: bad["balance"] = ground & (outside(q, pts, on) * 100 > PASS["balance"])
    if "slide" in e: bad["slide"] = np.maximum(sl["L"], sl["R"]) > PASS["slide"]
    if "push" in e: bad["push"] = push > PASS["push"]
    if "pull" in e: bad["pull"] = ground & (push < 0)
    if "air" in e or "spin" in e: bad["air"] = air
    if "knee_back" in e: bad["knee_back"] = np.minimum(*knee_angles(rig, st["D"]).values()) < -3
    if "jump" in e: bad["jump"] = np.isin(np.arange(n), [f for v in num["joint_jumps"].values() for f in v["frames"]])
    if "inside" in e: bad["inside"] = np.any([inside(rig, st["D"], st["P"], k, sd) for sd in "LR"], 0)
    f = lambda x: top(x * 1.) > 0; return dict(force={j: top(np.where(kneel, 0, v)) for j, v in tau.items()}, push=top(push), slide={s: top(v) for s, v in sl.items()}, bad={j: f(v & use) for j, v in bad.items()})


FAST = dict(source=1.7, shape=.75)   # 元の素材の外れとの比、曲線で言い当てられない割合
def fast(rig, P, P0, jj, k, fps, up=1):
    """関節の跳びが、元の素材の動きの速さによる物かを調べる。P0: 物理の補正を切った同じ動き。fps: 仕上がりのコマ数、up: 計算はその何倍か。戻り値 (全部がそうか, [コマごとの材料])
    形: 前後2コマずつの3次の曲線からの外れ ÷ 前後の平均からの外れ（1コマの外れや段なら1に近い）。急な折れ（0.56〜0.69）はこの比では見分けられない"""
    o = []
    for n, v in jj.items():
        x, y = P[rig.i[n]] * k * 100, P0[rig.i[n]] * k * 100; m = len(x); a, b, c = np.zeros(m), np.zeros(m), np.zeros(m); a[1:-1] = np.linalg.norm(x[1:-1] - (x[2:] + x[:-2]) / 2, axis=1); c[1:-1] = np.linalg.norm(y[1:-1] - (y[2:] + y[:-2]) / 2, axis=1); b[2:-2] = np.linalg.norm(x[2:-2] - (4 * (x[3:-1] + x[1:-3]) - x[4:] - x[:-4]) / 6, axis=1)
        for f in v["frames"]: s = slice(max(0, f - 1), f + 2); o.append(dict(joint=n, frame=int(f) // up, sec=round(f / up / fps, 2), cm=round(float(a[f]), 1), source_cm=round(float(c[s].max()), 1), source_ratio=round(float(a[f] / max(c[s].max(), 1e-6)), 2), shape=round(float(b[s].max() / max(a[s].max(), 1e-9)), 2)))
    return bool(o) and sum(v["count"] for v in jj.values()) == len(o) and all(q["source_ratio"] <= FAST["source"] and q["shape"] < FAST["shape"] for q in o), o


def issues(r):
    """検査の数値 → 通らない理由の一覧（空なら合格）"""
    o = []; f = lambda c, t: o.append(t) if c else None; t = r["joint_force_Nm_per_kg"]
    f(r["foot_slide_mm_per_frame"] > PASS["slide"] or r["foot_slide_mm_max"] > PASS["slide_max"], f"着いた足が滑る（最大 {r['foot_slide_mm_max']} mm/コマ）"); f(r["balance_outside_cm_p95"] > PASS["balance"], f"押す力の中心が足の外 {r['balance_outside_cm_p95']} cm（支えきれない傾き・急な動き）"); f(r["air_accel_error"] > PASS["air"], f"空中が放物線にならない（{r['air_accel_error']} m/秒²）"); f(r["air_spin_drift_percent"] > PASS["spin"], f"空中で回転の勢いが {r['air_spin_drift_percent']}% 変わる"); f(r["floor_pull_frames"] > 1, f"床に引かれるコマ {r['floor_pull_frames']}"); f(r["floor_push_max"] > PASS["push"], f"床を押す力が体重の {r['floor_push_max']} 倍")
    for j, n in (("ankle", "足首"), ("knee", "ひざ"), ("hip", "股")): f(t[j] > LIMIT[j], f"{n}の力 {t[j]} Nm/kg が目安 {LIMIT[j]} を超える")
    f(r["knee_backward_frames"] > 0, f"ひざが逆に曲がるコマ {r['knee_backward_frames']}"); f(r["joint_jumps"], "関節が跳ぶ：" + "、".join(f"{n} {v['count']}コマ（最大 {v['max_cm']}cm）" for n, v in r["joint_jumps"].items())); f(r["penetration"], "体へのめり込み：" + "、".join(f"{n} {v['max_cm']}cm" for n, v in r["penetration"].items())); f(r["foot_under_floor_mm"] > 5, f"靴底が床の下 {r['foot_under_floor_mm']} mm"); return o
