# Copyright (c) 2026 Lida
"""素材の動きを、頼まれた秒数に関係なく、いつも同じ範囲で解く。直しは全体のつり合いで決まるので、範囲が違うと姿勢も合否も変わってしまう。
  くり返す素材   : 前後に2周ずつ足した5周を解き（端の影響が届かない）、まん中の1周を継ぎ目なしにつなぐ
  くり返さない素材 : 最後まで解き、残った勢いで止まるまで（TAIL 秒）を足す
solve で解いた物から、cut で要る所だけを取り出す。合否も、取り出した所だけで決める（1周・最後まで使うなら、秒数を変えても同じ）。"""
import numpy as np
from . import ball, body, check, clips, girdle, sword
from .tools import *
TAIL = 1.0
SOFT = (0., .02, .07, .11)   # 着く・離れる瞬間にひざを残す長さ（秒）の候補


def solve(rig, shot, F, wf, scale, physics=True):
    """1素材をまるごと解く。wf: 計算の細かさ（毎秒のコマ数）、F は使わない（保存 keep.one と形をそろえるため）。戻り値は cut へ渡す辞書"""
    m, sp = shot["motion"], float(shot.get("speed", 1.)); c = clips.load(m); cyc = c["loop"].get("type") == "cycle"; sec = clips.length(c) / sp; M = max(int(round(sec * wf)), 12) if cyc else 0; rate = M / sec if cyc else wf; n = 5 * M if cyc else int(np.ceil((sec + TAIL) * wf)) + 1; t = (np.arange(n) - 2 * M) / rate; dt = 1 / rate
    samp = clips.sampler(c, t, sp); pick, idx, _, air = samp; info = dict(name=c["name"], category=c["category"], non_commercial=c["non_commercial"], **({"credit": c["credit"]} if c.get("credit") else {})) | (dict(air_time=air) if air else {}); use = np.zeros(n, bool); use[2 * M:3 * M if cyc else n] = True; base = {}; T = []
    def lap(x, d=0.):
        """まん中の1周を、後ろの半分で前の周の終わりへゆるく移して、継ぎ目を無くす → 5周ぶん"""
        a, b = x[2 * M:3 * M], x[M:2 * M] + d if x.ndim == 2 else x[M:2 * M]; w = ss5(M * .4, M, np.arange(M)); y = slerp(a, b, w) if x.ndim == 3 else a + (b - a) * w[:, None]; return np.concatenate([y + d * i for i in range(-2, 3)]) if x.ndim == 2 else np.concatenate([y] * 5)
    def finish(G, pel, feet, touch, r):
        """腕を体の外へ出し、くり返しをつなぎ、全部の検査をする"""
        G = dict(G); e = {}; prop = path = None
        if "sword" in c: prop, gap = sword.hold(rig, G, pel, c["sword"], pick, dt); fingers(rig, dict(c.get("hands", {})), G, idx, n); e["grip_gap_cm"] = gap; out = 0.   # 剣を握る素材は、体を直したあとの肩から両腕を解き直す
        else: out = body.clear_arms(rig, G, pel, dt) if physics else 0.
        e["arms_moved_cm"] = round(out * scale * 100, 1)
        if physics and (prop or out > 0):   # 腕を決め直すと振りの勢いが変わるので、その腕のまま重心を合わせ直す（腕は胸に付いて動く）
            q = body.correct(rig, G, pel, feet, touch, rate, scale, 5, trust=True)
            if q[4]["applied"]:
                if prop: prop["pos"] = prop["pos"] + q[1] - pel
                G, pel = dict(q[0]), q[1]
        if "ball" in c:   # ボールに触れる手は、体と腕を決めた後に解く。grip_gap_cm は「物を持つ手」の印で、後の補正が手を動かさない
            G, path, e["ball"] = ball.hold(rig, c, G, pel, pick, idx, rate, scale)
            if e["ball"]["touch"]: e["grip_gap_cm"] = e["ball"]["wrist_gap_cm"]
        if cyc:
            P = rig.fk(G, pel)[1]; A = {s: P[rig.i[f"Foot.{s}"]][2 * M:3 * M + 1] for s in "LR"}; d = (A["L"][-1] - A["L"][0] + A["R"][-1] - A["R"][0]) / 2 * [1, 1, 0]; G = {k: lap(v) for k, v in G.items()}; pel = lap(pel, d); touch = {k: np.tile(v[2 * M:3 * M], 5) for k, v in touch.items()}; feet = {}
            for s, f in A.items():   # 足は、浮いている間だけで次の周へ合わせる（着いた足を動かさない）
                b = np.zeros(M)
                for i, j in runs(~touch[s][:M]) or [(0, M)]: b[i:j] = np.sin(np.pi * (np.arange(j - i) + .5) / (j - i)) ** 2
                y = f[:-1] - np.r_[0, b.cumsum()[:-1]][:, None] / b.sum() * (f[-1] - f[0] - d); feet[s] = np.concatenate([y + d * i for i in range(-2, 3)])
            legs(rig, G, pel, feet, on=touch, dt=dt)
            if prop: prop = dict(pos=lap(prop["pos"], d), blade=unit(lap(prop["blade"])), side=unit(lap(prop["side"])))
        else: d = np.zeros(3)
        return dict(G=G, pel=pel, touch=touch, prop=prop, ball=path, shift=d, r=r, extra=e, num=numbers(rig, G, pel, touch, rate, scale, use))
    if physics:
        for soft in SOFT:
            best = None
            for limit in (.14, .07):   # 足を止め直す範囲を変えて試し、検査の値が良い方を採る
                if limit not in base: base[limit] = clips.retarget(rig, c, t, sp, scale, limit, _samp=samp); girdle.add(rig, base[limit][0], base[limit][1], dt, scale, "sword" not in c)
                g = base[limit]; q = body.correct(rig, dict(g[0]), *g[1:], rate, scale, limit=limit, soft=soft); v = body.score(q[-1]["after"])
                if best is None or v < best[0]: best = (v, q)
                if best[0] < .8: break
            q = best[1]; T.append(finish(*q))
            if not check.issues(T[-1]["num"]): break
    else: g = clips.retarget(rig, c, t, sp, scale, _samp=samp); girdle.add(rig, g[0], g[1], dt, scale, "sword" not in c); T = [finish(*g, dict(before=None, applied=False, reason="物理の補正を切っています"))]
    E = [check.excess(q["num"]) for q in T]; w = T[check.pick(E) if E[-1] else len(T) - 1]; P0 = rig.fk(dict(base[.14][0]), base[.14][1])[1].astype(np.float32) if physics else None
    return w | dict(P0=P0, info=info, rate=rate, lap=M, end=int(np.ceil(sec * rate)))


def numbers(rig, G, pel, touch, rate, k, use): D, P = rig.fk(G, pel); return body.inspect(body.Body(rig, k), G, pel, touch, 1 / rate, use) | check.frames(rig, D, P, touch, rate, k, use)


def cut(rig, w, start, F, fps, k, physics=True):
    """解いた物から、start 秒目から F コマを取り出す → (G, pel, touch, 報告の材料, 検査の数値, コマごとの値, 合否)"""
    n, M, rate = len(w["pel"]), w["lap"], w["rate"]; x = (start + np.arange(F) / fps) * rate; x = np.where(np.abs(x - np.round(x)) < 1e-6, np.round(x), x); laps = np.floor(x / M) if M else 0 * x; y = x - laps * M + 2 * M if M else np.minimum(x, n - 1); i = np.minimum(y.astype(int), n - 2); u = y - i; still = u.max() < 1e-9 or (u.min() > 1 - 1e-9)
    move = laps[:, None] * w["shift"]; on = lambda v: slerp(v[i], v[i + 1], u) if v.ndim == 3 and not still else v[np.round(y).astype(int)] if v.ndim == 3 else v[i] * (1 - u[:, None]) + v[i + 1] * u[:, None]; near = np.minimum(np.round(y).astype(int), n - 1)
    G = {b: on(v) for b, v in w["G"].items()}; pel = on(w["pel"]) + move; touch = {s: v[near] for s, v in w["touch"].items()}; prop = w["prop"] and dict(pos=on(w["prop"]["pos"]) + move, blade=unit(on(w["prop"]["blade"])), side=unit(on(w["prop"]["side"])))
    whole = x[-1] - x[0] >= M - 1.01 * rate / fps if M else x[0] < 1 and x[-1] >= w["end"] - 1.01 * rate / fps; use = np.zeros(n, bool)   # 1周・最後まで使っていれば、秒数によらず全体で決める
    if whole: use[2 * M:3 * M if M else n] = True
    else: use[np.unique(np.clip(np.r_[np.floor(y), np.ceil(y)].astype(int), 0, n - 1))] = True; use = use if M else use | (np.arange(n) >= x[0]) & (np.arange(n) <= x[-1])
    if not whole and M: lo, hi = np.floor(x[0]), np.ceil(x[-1]); use = np.isin(np.arange(n) % M, np.arange(lo, hi + 1) % M) & (np.arange(n) >= 2 * M) & (np.arange(n) < 3 * M)
    num = w["num"] if whole else numbers(rig, w["G"], w["pel"], w["touch"], rate, k, use); why = check.issues(num); extra = w["info"] | w["extra"]; free = (extra.get("ball") or {}).get("free")
    if "ball" in extra: extra["ball"] = {q: v for q, v in extra["ball"].items() if q != "free"}; extra["ball_free"] = free and dict(f=(free["s"] - start) * fps, v=free["v"]); extra["ball_held"] = {s: [[p - start, q - start] for p, q in v["seconds"]] for s, v in extra["ball"]["touch"].items()}
    result = "不合格" if why else "合格"
    if why and physics and num["joint_jumps"]:
        quick, d = check.fast(rig, rig.fk(w["G"], w["pel"])[1], w["P0"], num["joint_jumps"], k, rate); shown = []
        for q in d: g = np.flatnonzero(np.abs(y - q["frame"]) <= rate / fps); shown.append(q | (dict(frame=int(g[0]), sec=round(int(g[0]) / fps, 2)) if len(g) else {}))
        extra["jump_detail"] = shown
        if quick and not check.issues(num | dict(joint_jumps={})): result = "注意"
    s = check.series(rig, w["G"], w["pel"], w["touch"], rate, k, 1, num, use); h = max(rate / fps / 2, .5); a = np.stack([np.clip(np.round(y + o).astype(int), 0, n - 1) for o in np.linspace(-h, h, int(np.ceil(2 * h)) + 1)[:-1]]); top = lambda v: v[a].max(0)
    ser = {q: top(v) if q == "push" else {j: top(z) for j, z in v.items()} for q, v in s.items()}; return G, pel, touch, extra | dict(prop=prop, ball_path=None if w["ball"] is None else on(w["ball"]) + move, series=ser), num, why, result
