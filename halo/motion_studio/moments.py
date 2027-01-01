# Copyright (c) 2026 Lida
"""動きの直す所を「何秒の・どの関節が・どれだけ」で返す検査。どの人物の、どの動きでも使う。

合否の検査（move/check.py の issues）は最大の値だけを返すので、長い動きのどこを直せばよいか分からない。
ここでは同じ計算と同じ目安を使い、超えている区間ごとに分け、いちばん大きい時刻を添える。見つけるだけで、動きは変えない。

    find(rig, G, pel, on, fps, scale)   解いた動き（骨の向き G、腰 pel、着いている足 on）
    of_plan(stage, plan)                場面の計算結果（Stage.plan）。時刻はカットを通した秒
    python -m halo.motion_studio.moments 作品フォルダ [--json]
"""
import json
import sys

import numpy as np

from ..move import body, check
from ..move.shape import of
from ..move.tools import runs, spin_rate

SLIDE = check.PASS["slide_max"]     # 着いた足が滑る mm/コマ（24コマ/秒に直した値）
INSIDE = .003       # 手が体に入る m
WRIST = 600.        # 手首が前腕に対して回る速さ 度/秒
SNAP = 260.         # 手が速く動く間は、1 m/秒ごとにこれだけ上げる（突きは、伸ばしながら掌を返す）
WHAT = dict(torque="関節の力", jump="急に跳ぶ", slide="着いた足が滑る", inside="手が体に入る", wrist="手首が急に回る", push="床を強く押す", twist="ねじれる")
UNIT = dict(torque="Nm/kg", jump="cm", slide="mm/コマ", inside="cm", wrist="度/秒", push="体重の倍", twist="度")
PUSH = check.PASS["push"]
TWIST = dict(UpperLeg=62., Foot=44., Head=86.)      # 骨の長い向きまわりのねじれ 度。股（骨盤から見たもも）、足首（すねから見た足）、首（胸から見た頭）。人の可動域に少し足した目安


def _about(R, axis):
    """回転 R の、axis のまわりの分 度"""
    w = np.sqrt(np.maximum(1+np.trace(R, axis1=1, axis2=2), 0))/2
    v = np.stack([R[:, 2, 1]-R[:, 1, 2], R[:, 0, 2]-R[:, 2, 0], R[:, 1, 0]-R[:, 0, 1]], 1)/(4*np.maximum(w, 1e-6))[:, None]
    return (np.degrees(2*np.arctan2(v@axis, w))+180) % 360-180


def twists(rig, D):
    """股・足首・首のねじれ {骨: (F,) 度、大きさ}。体だけ先に回って足が床に残ると、股と足首に大きく出る"""
    i, out, Z = rig.i, {}, np.array([0, 0, 1.])
    rel = lambda a, b: np.swapaxes(D[i[a]], 1, 2)@D[i[b]]
    for s in "LR":
        R = rel("Pelvis", f"UpperLeg.{s}")
        d = -R@Z
        up, side = np.arctan2(d[:, 0], -d[:, 2]), np.arcsin(np.clip(d[:, 1], -1, 1))      # 前へ上げた角と、横へ開いた角。その向きを、ねじれ0とする
        zero, c, n = np.zeros_like(up), np.cos, np.sin
        Ry = np.stack([c(up), zero, -n(up), zero, zero+1, zero, n(up), zero, c(up)], 1).reshape(-1, 3, 3)
        Rx = np.stack([zero+1, zero, zero, zero, c(side), -n(side), zero, n(side), c(side)], 1).reshape(-1, 3, 3)
        out[f"UpperLeg.{s}"] = np.abs(_about(np.swapaxes(Ry@Rx, 1, 2)@R, Z))
        out[f"Foot.{s}"] = np.abs(_about(rel(f"LowerLeg.{s}", f"Foot.{s}"), Z))
    out["Head"] = np.abs(_about(rel("UpperChest", "Head"), Z))
    return out


def _spans(v, limit, fps, kind, bone, start, join=.08):
    """値 v が目安 limit を超えた区間を、近い物どうしまとめて返す"""
    R = []
    for a, b in runs(np.asarray(v) > limit):
        if R and a-R[-1][1] <= join*fps:
            R[-1][1] = b
        else:
            R.append([a, b])
    out = []
    for a, b in R:
        i = a+int(np.argmax(v[a:b]))
        out.append(dict(sec=round(start+i/fps, 2), frm=round(start+a/fps, 2), to=round(start+(b-1)/fps, 2), kind=kind, what=WHAT[kind], bone=bone, value=round(float(v[i]), 2), limit=round(float(limit), 2), unit=UNIT[kind]))
    return out


def find(rig, G, pel, on, fps, scale, start=0.):
    """見つけた所の一覧（時刻順）。start は最初のコマの秒"""
    D, P = rig.fk(G, pel)
    F, f24, out = len(pel), fps/24, []
    if F < 6:
        return out
    b = body.Body(rig, scale)
    st = b.state(G, pel, 1/fps)
    pts, load = body.support(b, st, on)
    q, acc = body.zmp(st, b, 1/fps)
    tau, *_ = body.loads(b, st, pts, load, q, acc, 1/fps)
    for n, v in tau.items():
        out += _spans(v, body.LIMIT[n.split(".")[0]], fps, "torque", n, start)
    g = np.gradient(np.gradient(st["com"][:, 2]))*fps*fps/9.81+1
    out += _spans(g, PUSH, fps, "push", "体", start)
    lim = check.PASS["jump"]*(30.*max(1, int(round(fps/30.)))/fps)**2*of(rig).top*scale/1.58*100
    hits = {}
    for a in range(0, F, fps):              # 一覧は12コマで切られるので、1秒ごとに調べる
        use = np.zeros(F, bool)
        use[a:a+fps] = True
        for n, v in check.jumps(rig, P, on, fps, scale, use).items():
            hits.setdefault(n, np.zeros(F))[v["frames"]] = v["max_cm"]
    for n, v in hits.items():
        out += _spans(v, min(lim, v[v > 0].min()*.999), fps, "jump", n, start)
    for n, v in twists(rig, D).items():
        out += _spans(v, TWIST[n.split(".")[0]], fps, "twist", n, start)
    for s in "LR":
        c = pts[:, 6*"LR".index(s):][:, :6]     # 靴底の6点と、その間。どこか1点でも止まっていれば、滑りでなく回っているだけ
        c = np.concatenate([c]+[c*(1-u)+np.roll(c, r, 1)*u for r in (1, 2, 3) for u in (.25, .5, .75)], 1)
        move = np.linalg.norm(np.diff(c, axis=0), axis=2).min(1)*1000*f24
        out += _spans(np.r_[0., move*(on[s][1:] & on[s][:-1])], SLIDE, fps, "slide", f"Foot.{s}", start)
        v = np.asarray(check.inside(rig, D, P, scale, s)).reshape(F, -1).max(1)
        out += _spans(v*100, INSIDE*100, fps, "inside", f"Hand.{s}", start)
        rel = np.swapaxes(D[rig.i[f"Forearm.{s}"]], 1, 2)@D[rig.i[f"Hand.{s}"]]
        spin = np.degrees(np.linalg.norm(spin_rate(rel, 1/fps), axis=1))
        go = P[rig.i[f"Hand.{s}"]]-P[rig.i["UpperChest"]]
        go = np.linalg.norm(np.gradient(go, 1/fps, axis=0), axis=1)*scale
        n = 2*int(.06*fps)+1
        go = np.max([np.roll(go, r) for r in range(-(n//2), n//2+1)], 0)       # 掌を返すのは、いちばん速い時の少し前後
        out += _spans(np.where(spin > WRIST+SNAP*np.maximum(go-1., 0), spin, 0), WRIST, fps, "wrist", f"Hand.{s}", start)
    return sorted(out, key=lambda x: (x["sec"], x["kind"]))


def of_plan(stage, plan):
    """場面の計算結果を、カットごとに調べる。スローなどの時間の演出が入っていても、動きそのものの速さで調べ、時刻は動画の秒で返す"""
    rig, fps = stage.rig, plan.fps if hasattr(plan, "fps") else stage.spec["movie"]["fps"]
    m, clock, out = plan.solved, np.asarray(plan.motion_clock), []
    for n, (a, b) in enumerate(plan.ball_cuts):
        G = {x: m.D[i, a:b] for x, i in rig.i.items()}
        on = {s: np.asarray(m.touch[s][a:b], bool) for s in "LR"}
        for x in find(rig, G, m.P[rig.i["Pelvis"], a:b], on, fps, stage.scale, a/fps):
            shown = {k: round(float(np.abs(clock-x[k]*fps).argmin())/fps, 2) for k in ("sec", "frm", "to")}
            out.append(dict(x, cut=n+1, **shown))
    return out


def lines(found, most=40):
    """人が読む文"""
    L = [f"{x['sec']:7.2f}秒 {'カット'+str(x['cut'])+' ' if 'cut' in x else ''}{x['what']} {x['bone']} {x['value']} {x['unit']}（目安 {x['limit']}）" for x in found[:most]]
    return L+([f"ほか {len(found)-most} か所"] if len(found) > most else [])


def main(args):
    from pathlib import Path

    from .. import spec
    from ..drawn import Stage
    sys.stdout.reconfigure(encoding="utf8")
    folder = Path(args[0])
    s = Stage(spec.normalize(json.loads((folder/"project.json").read_text("utf8"))), folder, plan_only=True)
    v = s.spec["movie"]
    found = of_plan(s, s.plan(v["shots"], v["fps"], v["size"]))
    print(json.dumps(found, ensure_ascii=False, indent=1) if "--json" in args else "\n".join(lines(found)) or "目安を超えた所はありません")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
