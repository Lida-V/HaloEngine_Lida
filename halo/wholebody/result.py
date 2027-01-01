# Copyright (c) 2026 Lida
"""解いた結果を、骨の動きと数へまとめる。"""
import numpy as np

from halo.move.tools import log

from .skeleton import NODE, label


class Result:
    def __init__(s, man, r, D, P, dt, step):
        b = man.b
        R, p, a, lam, rib = r["v"]
        o, pr = r["o"], r["problem"]
        s.body, s.dt, s.step, s.h = man, dt, step, pr.h
        s.R, s.p, s.act, s.fine = R, p, a, o
        s.why, s.story = r["why"], r["story"]
        s.floor, s.spots, s.contact = o["floor"], o["y"], pr.act
        s.ref, s.ref_p = pr.R0, pr.p0
        s.free_fingers = []
        s.reaction = pr.reaction.report(o["reaction"]) if pr.reaction is not None else None
        if s.reaction and pr.reaction.keep:
            s.reaction["calibrated_over_mm"] = pr.clearance.report(o["st"])["over_mm"]
        s.targets, s.ground = pr.spot,pr.ground
        s.beyond = pr.J.beyond
        W = b.weight
        s.aid = o["aid"]/W                                       # 外から支えたことになる力（体重比）と、回す力（体重 × 1m の比）
        s.miss = o["miss"]/b.mass                                # 筋で出せなかった力 Nm/kg
        s.moved = np.degrees(np.linalg.norm(log(R@np.swapaxes(pr.R0, -1, -2)), axis=-1))
        # 骨ぜんぶへ広げる
        k = slice(None, None, step)
        turned = (R[k]@np.swapaxes(pr.R0[k], -1, -2)).transpose(1, 0, 2, 3)
        rig = b.rig
        seat = {int(i): j for j, i in enumerate(b.bone) if i >= 0}
        s.G = {}
        for q, name in enumerate(rig.names):
            j = q
            while j >= 0 and j not in seat:
                j = rig.p[j]
            s.G[name] = turned[seat[j]]@D[q] if j in seat else D[q].copy()
        for name in list(s.G):
            if name.startswith(("KneeBend.","ElbowBend.")):
                del s.G[name]
        s.pelvis = p[k]/b.k-rig.H[b.bone[0]]                     # rig.fk へ渡す、腰のずれ（骨格の単位）

    def report(s, edge=2):
        """主な数。edge: 端のコマは、前後が無いので数えない"""
        b, o = s.body.b, s.fine
        if not 1 <= edge <= (len(s.p)-1)//2:
            raise ValueError("前後に最低1刻みと、計測区間が必要です")
        c = slice(edge, -edge)
        aid = np.linalg.norm(s.aid[c, :3], axis=1), np.linalg.norm(s.aid[c, 3:], axis=1)/b.tall
        top = np.abs(s.miss[c]).max(0)
        rows = s.body.rows
        bad = {f"{label(NODE[rows[i][0]])}{'曲げ 横 ねじれ'.split()[rows[i][1]]}": round(float(top[i]), 3) for i in np.argsort(-top)[:6] if top[i] > .02}
        full = (s.act[c] > .95).mean(0)
        busy = {s.body.m.names[i]: round(float(full[i]), 2) for i in np.argsort(-full)[:8] if full[i] > .05}
        F = np.linalg.norm(s.floor.sum(1)[c], axis=1)/b.weight
        past = np.degrees(np.abs(o["past"][c])).max((0, 2))
        mean = s.moved[c].mean(0)
        return dict(解き終わり=s.why, 回数=len(s.story), 支え_体重比=dict(平均=_r(aid[0].mean(), 4), 最大=_r(aid[0].max(), 4)), 支える回し_体重身長比=dict(平均=_r(aid[1].mean(), 4), 最大=_r(aid[1].max(), 4)),
                    筋で出せない力_Nm_kg=bad, 筋が上限の割合=busy, 床の力_体重比=dict(平均=_r(F.mean(), 2), 最大=_r(F.max(), 2)), お手本からのずれ_度=dict(平均=_r(mean.mean(), 2), 最大=_r(s.moved[c].max(), 1), 場所=label(NODE[int(s.moved[c].max(0).argmax())])),
                    骨盤の移動_mm=_r(np.linalg.norm(s.p-s.ref_p, axis=1).max()*1000, 0), 可動域の外_度={label(NODE[i]): _r(past[i], 1) for i in np.argsort(-past)[:5] if past[i] > 1})


def _r(x, n):
    return round(float(x), n)
