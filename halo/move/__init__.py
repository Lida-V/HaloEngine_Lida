# Copyright (c) 2026 Lida
"""動きと物理。

    m = move.solve(rig, chains, shots, fps, scale, camera=None, wind=None, base=None)
    base: 素体（髪・衣装を足したあとの Base）。渡すと、靴底・体の太さ・体重を面から測る。省くと骨から見積もる
    m.D, m.P       骨の回転 (骨,F,3,3)・付け根の位置 (骨,F,3)。Renderer.bones(rig.matrices(m.D, m.P, f, root)) へ渡す
    m.cuts         カットごとの (始まり, 終わり)
    m.touch        {"L","R": (F,)} 足が床に着いているか
    m.keys         {素体の表情キー: (F,)} ひざの曲げの補正と、カメラを見る目
    move.resway(rig, chains, m, D, fps, scale, wind, base)   頭の向きを変えたあと、髪とスカート、布をよける腕を解き直す
    m.report       カットごとの検査。ok・issues（通らない理由）・numbers・non_commercial

shots の motion は素材の名前（"P003"）か、力のつり合いから作る動きの辞書：
    walk  speed stride duty start stop curve sway arms   歩く（start/stop で歩き始め・止まる、curve 度だけ曲がる）
    run   speed stride duty curve arms               走る。歩幅（1周 m）・duty（足が着いている割合）を省くと、力の上限に収まる組を探す
                                                     収まらなければ、報告に top_speed（この体で出せる最高 m/秒）と speed_note（理由）が付く
    turn  angle seconds wait                         足を踏みかえて向きを変える
    jump  height distance spin wait tuck             跳ぶ（spin 度だけ回る）
    spin  turns wait                                 片足で回る
    idle  sway shoulders                             立つ（shoulders で肩をすくめる・張る・回す）
    dance beats steps poses offsets loop …           拍に合わせて踊る（halo/dance）
"""
from dataclasses import dataclass, field
import numpy as np
from . import act, ball, body, check, keep, packs, shape, whole
from .sway import sway
from .tools import *


@dataclass
class Motion:
    D: np.ndarray
    P: np.ndarray
    cuts: list
    touch: dict
    keys: dict
    report: dict
    props: list = field(default_factory=list)   # カットごとの持ち物。{"pos","blade","side"} (F,3)、骨格の座標。無ければ None
    G: dict = field(default_factory=dict, repr=False)
    pel: np.ndarray = field(default=None, repr=False)
    winds: list = field(default_factory=list, repr=False)
    series: list = field(default_factory=list, repr=False)   # カットごとの、コマごとの力など（check.series）。検証画面 panel が使う
    balls: list = field(default_factory=list, repr=False)   # カットごとの素材のボール {"pos" (F,3) 骨格の座標, "radius" m}。無ければ None


def shot_frames(shots, fps):
    """カットごとの (始まり, 終わり)。film と同じ数え方（秒を足してから丸める）"""
    e = np.round(np.cumsum([0.] + [float(s["seconds"]) for s in shots]) * fps).astype(int); return [(int(a), max(int(a) + 1, int(b))) for a, b in zip(e[:-1], e[1:])]


def top_speed(rig, m, scale, steps=5):
    """この体で力の上限と検査を通る、いちばん速い速さ m/秒（0.05 きざみ、1.5 秒の動きで調べる）。歩幅・接地も変えて探す。どの速さでも通らなければ None"""
    lo, hi = act.SPEED[m["type"]]; hi = min(hi, float(m.get("speed", hi))); q = {k: v for k, v in m.items() if k not in ("start", "stop")}; good = None
    ok = lambda v: one(rig, dict(motion=q | dict(speed=v)), 36, 24, scale, probe=False)[3]["ok"]; a, b = lo, hi
    if not ok(lo): return None
    for _ in range(steps):
        v = round((a + b) / 2 / .05) * .05
        if v <= a + 1e-6 or v >= b - 1e-6: break
        if ok(round(v, 2)): a = v
        else: b = v
    return round(a, 2)


def report(name, F, fps, r, num, why, result, info):
    """1カットの報告"""
    return dict(motion=name, seconds=round(F / fps, 2), ok=not why, result=result, result_note="元の動きが速い" if result == "注意" else None, issues=why, corrected=r["applied"], note=r.get("reason"), before=r["before"], numbers=num, **{k: v for k, v in r.items() if k in ("moved_cm", "rounds")}, **info)


def one(rig, shot, F, fps, scale, physics=True, probe=True):
    """1カットの動き。戻り値 (G, pel, touch, 報告)。体の置き場所・揺れ・視線はまだ入っていない。
    報告の result: 合格・注意（元の動きが速い）・不合格。ok は合格のときだけ True"""
    m = shot.get("motion") or {"type": "idle"}; start = float(shot.get("motion_start", 0)); sp = float(shot.get("speed", 1.)); dt = 1 / fps; info = {}
    if sp <= 0: raise ValueError("speed は 0 より大きい値")
    if isinstance(m, dict) and m.get("type") == "daily":   # MP29。座面・手の支えを含むので、足だけの検査と補正は通さない
        if sp != 1: raise ValueError("日常動作の速さは、時刻の側で指定してください")
        from . import daily
        return daily.one(rig, shot, F, fps, scale)
    work = max(fps, 48 if fps * 2 >= 48 else fps * 2); up = int(np.ceil(work / fps)); wf = fps * up   # 計算は毎秒48コマ以上で行い、あとで間引く
    if not isinstance(m, dict):   # 素材は、秒数によらず同じ範囲で解いてから、要る所を取り出す
        w = keep.one(whole.solve, rig, getattr(rig, "swing", ()), dict(motion=m, speed=sp), 0, wf, scale, physics); G, pel, touch, extra, num, why, result = whole.cut(rig, w, start, F, fps, scale, physics)
        return G, pel, touch, report(m, F, fps, w["r"], num, why, result, extra)
    n = F * up; t = start + np.arange(n) / wf * sp; rate = wf / sp; first = lambda why, G, pel, touch: dict(before=None, after=body.inspect(body.Body(rig, scale), G, pel, touch, 1 / rate), applied=False, reason=why)
    def finish(G, pel, touch, r, extra):
        """腕を体の外へ出し、全部の検査をする → (姿勢, 報告の材料)"""
        G = dict(G); e = dict(extra or {})
        out = body.clear_arms(rig, G, pel, 1 / rate) if physics and r["applied"] else 0.
        if out > 0: r = r | dict(after=body.inspect(body.Body(rig, scale), G, pel, touch, 1 / rate)); e["arms_moved_cm"] = round(out * scale * 100, 1)
        D, P = rig.fk(G, pel); num = r["after"] | check.frames(rig, D, P, touch, rate, scale); return (G, pel, touch), r, e, num, P
    name = m["type"]; T = []; tries = act.variants(rig, m, scale) if physics else [m]
    for j, mm in enumerate(tries):   # 歩幅・接地の長さを変えて、力の上限に収まる解を探す
        if name == "dance": from ..dance import generate
        G, pel, feet, touch, made_info = (generate if name == "dance" else act.generate)(rig, mm, t, wf / sp, scale); r = first("力のつり合いから作った動きなので、直す必要がありません", G, pel, touch); made_info["used"] = {k: mm[k] for k in ("stride", "duty") if k in mm and mm[k] != m.get(k)}
        if not physics or name in act.SPEED or body.score(r["after"]) <= .6: T.append(finish(G, pel, touch, r, made_info))
        if physics and (check.issues(T[-1][3]) if T else True) and j == 0:   # 解いたままで通らないときだけ、重心を直す
            for soft in whole.SOFT:
                q = body.correct(rig, G, pel, feet, touch, rate, scale, 4, trust=True, soft=soft); T.append(finish(q[0], q[1], q[3], q[4], made_info))
                if not check.issues(T[-1][3]) or name == "run": break
        if not check.issues(T[-1][3]): break
    E = [check.excess(q[3]) for q in T]; i = min(range(len(T)), key=lambda j: sum(E[j].values())) if E[-1] else len(T) - 1; (G, pel, touch), r, extra, num, P = T[i]; info |= extra; why = check.issues(num); s = slice(None, None, up); result = "不合格" if why else "合格"
    if why and physics and name in act.SPEED and probe:
        info["top_speed"] = v = top_speed(rig, m, scale); u, w = float(m.get("speed", 2.8 if name == "run" else 1.1)), {"run": "走り", "walk": "歩き"}[name]; leg = shape.of(rig).leg * scale; info["tried"] = [q | dict(issues=check.issues(x[3])) for q, x in zip(tries, T)]
        info["speed_note"] = f"脚の長さ {leg:.2f} m に対して毎秒 {u} m の{w}は速さの比 v²/(g·脚) が {u * u / G9 / leg:.1f}。歩幅と接地の長さを {len(tries)} 通り変えても収まらない（{'；'.join(why)}）。" + (f"出せる最高は毎秒 {v} m（比 {v * v / G9 / leg:.1f}）" if v else "いちばん遅い速さでも通らない")
    if name == "walk": info["knee"] = check.walk_knee(rig, rig.fk(G, pel)[0], touch, rate)
    info["series"] = check.series(rig, G, pel, touch, rate, scale, up, num)
    return {k: v[s] for k, v in G.items()}, pel[s], {k: v[s] for k, v in touch.items()}, report(name, F, fps, r, num, why, result, info)


def look(rig, G, pel, cam, amount, base=None):
    """cam: (F,3) 骨格の座標のカメラ。頭と首を 0〜1 の割合で向け、残りを目へ渡す。戻り値は視線の表情キー"""
    D, P = rig.fk(G, pel); h = rig.i["Head"]; R = D[h]; sh = shape.of(rig); eye = np.array([sh.head[0], 0, base.landmarks["eye"][2]]) if base is not None and "eye" in base.landmarks else (sh.trunk[-2][1] + sh.trunk[-2][2]) / 2; o = P[h] + mv(R, eye - rig.H[h]); v = np.einsum("fji,fj->fi", R, cam - o); yaw = np.arctan2(v[:, 1], v[:, 0]); pit = np.arctan2(v[:, 2], np.hypot(v[:, 0], v[:, 1])); behind = ss(np.radians(150), np.radians(110), np.abs(yaw)); sm = lambda x: smooth(x, 2.); hy, hp = sm(np.clip(yaw * amount * .75, -.75, .75) * behind), sm(np.clip(pit * amount * .6, -.35, .30) * behind); T = lambda s: rot(Z, hy * s) @ rot(Y, -hp * s); G["Neck"] = D[rig.i["Neck"]] @ T(.4); G["Head"] = R @ T(1.); y = np.clip(np.degrees(sm(yaw * behind - hy)) / 26, -1, 1) * amount; p = np.clip(np.degrees(sm(pit * behind - hp)) / 20, -1, 1) * amount; a, b = np.maximum(y, 0), np.maximum(-y, 0)
    return {"eyeLookOutLeft": a, "eyeLookInRight": a, "eyeLookInLeft": b, "eyeLookOutRight": b, **{f"eyeLookUp{s}": np.maximum(p, 0) for s in ("Left", "Right")}, **{f"eyeLookDown{s}": np.maximum(-p, 0) for s in ("Left", "Right")}}


def knees(rig, D, base):
    """ひざの補正の表情キー。素体の顔の部品にそのキーがあるときだけ返す（無い素体は base.drive が受け持つ）"""
    return {} if base is None else {k: v for k, v in knee_keys(knee_angles(rig, D)).items() if any(k in p.keys for p in base.parts.values())}


def solve(rig, chains, shots, fps, scale, camera=None, wind=None, physics=True, base=None, mass=None, do_sway=True, floor_z=None, *, speed_probe=True):
    """カットの一覧から、全コマの動きを解く。camera: カメラの位置 (F,3)（世界の座標。look_at_camera のあるカットで使う）。
    wind: {"speed": m/秒, "yaw": 吹いてくる向き 度（世界で 0=正面から）, "gust": 0〜1}。place は世界の [x, y] m、turn は左回りが正の度。
    physics: bool（全身補正ON/OFF）または dict（enabled, gravity_scale, stiffness, damping, wind_scale, impulse, floor_z）。
    floor_z: コマごとの床高さ（骨格座標 m）。do_sway=False で髪・スカートの揺れ計算を省略する（あとで resway() する経路向け）
    speed_probe=False は歩行・走行の不合格時に報告用の速度上限を探す処理だけを省く。"""
    phys_cfg = physics if isinstance(physics, dict) else None; phys_on = bool(physics.get("enabled", True)) if phys_cfg is not None else (True if physics is None else bool(physics))
    rig.shape = shape.measure(rig, base); rig.mass = mass; cuts = shot_frames(shots, fps); Gs, ps, tc, reps, winds, props, ser, balls = [], [], {"L": [], "R": []}, [], [], [], [], []; swing = {b for c in chains for b in c["bones"]}; rig.swing = swing; H = rig.H[rig.i["Pelvis"]]
    if base is not None and any(isinstance(s.get("motion"), str) and packs.path(s["motion"]) for s in shots): rig.shape.digits = ball.radii(base)   # ボールへ触れるまで曲げる指の太さ
    for s, (a, b) in zip(shots, cuts):
        G, pel, touch, rep = keep.one(one, rig, swing, s, b - a, fps, scale, phys_on, speed_probe=speed_probe); x, y = s.get("place", (0, 0))[:2]; yaw = float(s.get("turn", 0)); R = deg(Z, yaw); pel = (H + pel) @ R.T + [-y / scale, x / scale, 0] - H; Gs.append({k: R @ v for k, v in G.items()}); ps.append(pel); pr = rep.pop("prop", None); at = rep.pop("ball_path", None); free, held = rep.pop("ball_free", None), rep.pop("ball_held", None); balls.append(None if at is None else dict(pos=at @ R.T + [-y / scale, x / scale, 0], radius=rep["ball"]["radius"], free=free and dict(f=free["f"], v=R @ free["v"]), held=held)); ser.append(rep.pop("series")); props.append(pr and dict(pos=pr["pos"] @ R.T + [-y / scale, x / scale, 0], blade=pr["blade"] @ R.T, side=pr["side"] @ R.T)); reps.append(rep | dict(shot=s.get("name"))); w = s.get("wind", wind); winds.append(w)
        for k in tc: tc[k].append(touch[k])
    names = [n for n in rig.names if any(n in g for g in Gs)]; pel = np.concatenate(ps); F = len(pel); full = [rig.fk(g, p)[0] for g, p in zip(Gs, ps)]; G = {n: np.concatenate([d[rig.i[n]] for d in full]) for n in names}; G.setdefault("Pelvis", np.tile(np.eye(3), (F, 1, 1))); keys = {}
    if camera is not None:
        cam = np.broadcast_to(np.asarray(camera, float), (F, 3)); cam = np.stack([-cam[:, 1], cam[:, 0], cam[:, 2]], 1) / scale
        for s, (a, b) in zip(shots, cuts):
            am = float(s.get("look_at_camera", 0))
            if am > 0:
                q = {k: v[a:b].copy() for k, v in G.items()}; e = look(rig, q, pel[a:b], cam[a:b], min(am, 1.), base)
                for n in ("Neck", "Head"): G[n][a:b] = q[n]
                for k, v in e.items(): keys.setdefault(k, np.zeros(F))[a:b] = v
    sw = sway(rig, chains, G, pel, fps, cuts, scale, winds, base, props, physics=phys_cfg, floor_z=floor_z) if do_sway else {}; D, P = rig.fk(G, pel); keys |= knees(rig, D, base); nc = sorted({r["motion"] for r in reps if r.get("non_commercial")}); cr = sorted({r["credit"] for r in reps if r.get("credit")})
    if base is not None and cr: base.credits = sorted({*getattr(base, "credits", ()), *cr})      # GLB の書き出し（export.glb）が、どの道から来ても出典を入れられるように、人物の側にも残す
    return Motion(D, P, cuts, {k: np.concatenate(v) for k, v in tc.items()}, keys, dict(ok=all(r["ok"] for r in reps), shots=reps, sway=sw, non_commercial=nc, credits=cr, body=rig.shape.report(scale) | dict(mass_kg=round(float(mass or rig.shape.mass(scale)), 1))), props, G, pel, winds, ser, balls)


def resway(rig, chains, m, D, fps, scale, wind=None, base=None, physics=None, floor_z=None, *, cut_cache=None):
    """姿勢 D を使い、髪とスカート、布をよける腕を解き直す。戻り値は新しい Motion。"""
    if base is not None: rig.shape = shape.measure(rig, base)
    swing = {b for c in chains for b in c["bones"]}
    G = {n: np.asarray(D)[rig.i[n]] for n in m.G if n not in swing and n in rig.i}
    w = m.winds if (wind is None and m.winds) else wind
    sw = sway(rig, chains, G, m.pel, fps, m.cuts, scale, w, base, m.props,
              physics=physics, floor_z=floor_z, cut_cache=cut_cache)
    D2, P2 = rig.fk(G, m.pel)
    return Motion(D2, P2, m.cuts, m.touch, m.keys, m.report | dict(sway=sw), m.props,
                  G, m.pel, w if isinstance(w, list) else m.winds, m.series, m.balls)
