# Copyright (c) 2026 Lida
"""MP27・28。編集した骨から決まる物（髪と布の揺れ・接触・ひざの補正・顔の角度補正・目印）を、変えたコマだけ作り直す。

揺れと布は前のコマの続きなので、編集前と編集後の骨で同じ計算をカットの頭から行い、その差だけを元の動きへ足す。
編集より前のコマは差が 0 になる。区間の終わりでは差を 0 へ戻し、範囲の外を元のまま残す。
"""
from copy import copy, deepcopy

import numpy as np

from .. import film
from ..core.coords import m_to_mm
from ..move.tools import exp, knee_angles, knee_keys, log, mv, ss5
from . import aftercare, direct


def runs(mask):
    d = np.diff(np.r_[0, np.asarray(mask).astype(int), 0])
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


class Derive:
    def __init__(self, stage, plans, main, dialogue=None):
        self.s, self.plans, self.main = stage, plans, main
        self.memo = {}
        self.guard = None
        self.gain = {n: self.swing(p, n, dialogue) for n, p in plans.items()}

    def swing(self, p, name, dialogue):
        """元の動きを作った時の揺れの列と強さ。揺れを解いていない動きでは空"""
        from ..move import retake
        if "dance_swing" in p.report and p.report["dance_swing"].get("tips"):      # MP31
            from ..dance.finish import rows
            return list(zip(rows(self.s.base), [t["gain"] for t in p.report["dance_swing"]["tips"]]))
        if "gains" in p.report.get("swing", {}):            # MP29 日常動作。対戦も swing を書くが、形が違う（dance_swing で受ける）
            return list(zip(p.report["swing"]["rows"], p.report["swing"]["gains"]))
        if not (self.s.base.chains or "retake" in p.report or dialogue):
            return []
        rows = retake.chains(self.s.base)
        if name == self.main and "retake" in p.report:
            gains = [t["gain"] for t in p.report["retake"]["swing"]["tips"]]
        elif dialogue and "swing_gain" in dialogue["actors"][name]:
            gains = dialogue["actors"][name]["swing_gain"]
        else:
            rows, gains = self.s.base.chains, [1.]*len(self.s.base.chains)
        return list(zip(rows, gains))

    def simulate(self, p, D, P, cut):
        """1カットの揺れ。{骨: (コマ,3,3)}。腕を布からよける処理は、手の位置を変えるので使わない"""
        from ..move.sway import sway
        a, n = cut
        r, sl = self.s.rig, slice(a, a+n)
        rows = [c for c, _ in self.rows]
        names = {b for c in rows for b in c["bones"]}
        G = {k: D[i, sl].copy() for i, k in enumerate(r.names) if k not in names}
        i = r.i["Pelvis"]
        shot = next(q for q, c in zip(p.shots, film.shot_frames(p.shots, p.fps)) if c == cut)
        sway(r, rows, G, P[i, sl]-r.H[i], p.fps, [(0, n)], self.s.scale,
             [shot.get("wind", self.s.spec["world"].get("wind"))], self.s.base, [True],
             physics=self.s.spec.get("physics"), floor_z=p.root[sl, 2, 3])
        return {b: np.array(G[b]) for b in names}

    def contact(self, p, D, P, cut):
        """1カットの布の接触補正。骨の配列と、補正の項目を返す"""
        from ..move.contact import ContactGuard
        if self.guard is None:
            self.guard = ContactGuard(self.s.base, self.s.scale, gap_mm=self.s.spec["physics"].get("ipc_gap_mm", 3.))
        a, n = cut
        g = self.guard
        D, P = D[:, a:a+n].copy(), P[:, a:a+n].copy()
        g.reset()
        keys = {}
        for f in range(n):
            g.apply(D[:, f], P[:, f], 1/p.fps)
            for k, v in g.belt.weights.items():
                keys.setdefault(k, np.zeros(n))[f] = v
        return D, P, keys, dict(g.stats)

    def base(self, kind, name, cut, fn):
        key = kind, name, cut
        if key not in self.memo:
            self.memo[key] = fn()
        return self.memo[key]

    def fade(self, mask, cut):
        """変えた区間の端で 0、中で 1。カットの端に届く側は弱めない"""
        out = np.zeros(cut[1])
        tail = max(2, round(.2*self.plans[self.main].fps))
        for a, b in runs(mask[cut[0]:cut[0]+cut[1]]):
            f = np.arange(a, b)
            t = min(tail, max(1, (b-a)//3))
            w = np.ones(b-a)
            if a > 0:
                w = np.minimum(w, ss5(a-1, a-1+t, f))
            if b < cut[1]:
                w = np.minimum(w, ss5(b, b-t, f))
            out[a:b] = w
        return out

    def chain(self, rows, base, D, P, before, after, cut, gain, fade, ids):
        """列の親から順に、元の向き × 計算どうしの差 で置く"""
        r, (a, n) = self.s.rig, cut
        sl = slice(a, a+n)
        D0 = base[0]
        for c, k in zip(rows, gain):
            for b in c["bones"]:
                i, j = r.i[b], r.p[r.i[b]]
                parent = r.names[j]
                def local(sim, whole):
                    up = sim[parent] if parent in sim else whole[j, sl]
                    return np.swapaxes(up, -1, -2)@sim[b]
                delta = log(np.swapaxes(local(before, D0), -1, -2)@local(after, D))
                keep = np.swapaxes(D0[j, sl], -1, -2)@D0[i, sl]
                new = D[j, sl]@keep@exp(delta*(fade*k)[:, None])
                D[i, ids], P[i, ids] = new[ids-a], (P[j]+mv(D[j], r.H[i]-r.H[j]))[ids]

    def plan(self, name, state, mask, cloth=True):
        """→ (新しい Plan, 記録)。mask のコマ以外は、元の配列と1ビットも変わらない"""
        s, p = self.s, self.plans[name]
        q = copy(p)
        q.D, q.P, q.w, q.report = state[0], state[1], dict(p.w), deepcopy(p.report)
        info = dict(role=name, frames=int(mask.sum()), swing=False, contact=False)
        if not mask.any():
            return q, info
        q.D, q.P = q.D.copy(), q.P.copy()
        for k, v in state[2].items():
            q.w[k] = v.copy()
        cuts = [c for c in film.shot_frames(p.shots, p.fps) if mask[c[0]:c[0]+c[1]].any()]
        self.rows = self.gain[name]
        if cloth and self.rows:
            rows, gain = zip(*self.rows)
            peak = 0.
            for cut in cuts:
                ids = np.flatnonzero(mask[cut[0]:cut[0]+cut[1]])+cut[0]
                a = self.base("swing", name, cut, lambda: self.simulate(p, p.D, p.P, cut))
                b = self.simulate(p, q.D, q.P, cut)
                rigid = q.P.copy()
                self.chain(rows, (p.D, p.P), q.D, q.P, a, b, cut, gain, self.fade(mask, cut), ids)
                tips = [s.rig.i[c["bones"][-1]] for c in rows]
                peak = max(peak, float(np.linalg.norm(q.P[tips]-rigid[tips], axis=2).max()))
            info.update(swing=True, swing_change_mm=round(m_to_mm(peak*s.scale), 3))
        if cloth and "ipc" in p.report:
            rep = []
            for cut in cuts:
                ids = np.flatnonzero(mask[cut[0]:cut[0]+cut[1]])+cut[0]
                fade = self.fade(mask, cut)
                D0, P0, k0, _ = self.base("contact", name, cut, lambda: self.contact(p, p.D, p.P, cut))
                D1, P1, k1, stats = self.contact(p, q.D, q.P, cut)
                bones = [s.rig.names[i] for i in self.guard.bones]
                sims = [{b: d[s.rig.i[b]] for b in bones} for d in (D0, D1)]
                chains, last = [], None
                for b, c in zip(bones, self.guard.chain):
                    if c != last:
                        chains.append(dict(bones=[]))
                        last = c
                    chains[-1]["bones"].append(b)
                self.chain(chains, (p.D, p.P), q.D, q.P, *sims, cut, [1.]*len(chains), fade, ids)
                sl = slice(cut[0], cut[0]+cut[1])
                for k in k0.keys() | k1.keys():
                    diff = k1.get(k, np.zeros(cut[1]))-k0.get(k, np.zeros(cut[1]))
                    v = np.broadcast_to(np.ravel(q.w.get(k, 0.)), (p.F,)).astype(float).copy()
                    v[ids] = np.clip(v[sl]+diff*fade, 0, None)[ids-cut[0]]
                    q.w[k] = v
                rep.append(stats)
            info.update(contact=True, contact_report=rep)
        self.keys(p, q, mask)
        if cloth:                                           # 足跡・布の重みと補正・雨
            info.update(aftercare.redo(s, p, q, mask))
            if getattr(q, "daily", None) == "主役" and hasattr(s.steps, "seat"):
                hip = s.rig.i["Pelvis"]
                if not (np.array_equal(p.P[hip], q.P[hip]) and np.array_equal(p.D[hip], q.D[hip])):
                    from ..daily.cloth import refit_seat
                    q = refit_seat(s, q, mask)
                    q.seat_frames = np.flatnonzero(mask)
                    info["seat_frames"] = len(q.seat_frames)
        return q, info

    def keys(self, p, q, mask):
        """骨の向きで決まる表情の項目と、カメラ・演出が使う目印"""
        s = self.s
        def put(name, value):
            v = np.broadcast_to(np.ravel(q.w.get(name, 0.)), (p.F,)).astype(float).copy()
            v[mask] = np.broadcast_to(np.ravel(value), (p.F,))[mask]
            q.w[name] = v
        for k, v in knee_keys(knee_angles(s.rig, q.D)).items():
            if k in p.w:
                put(k, v)
        anchors = film.anchors(s.rig, q.D, q.P, q.root, s.spec["character"]["body"]["height"], marks=s.marks)
        q.A = dict(p.A)
        for k, v in anchors.items():
            if isinstance(v, np.ndarray) and v.shape[:1] == (p.F,) and k in p.A:
                q.A[k] = np.array(p.A[k])
                q.A[k][mask] = v[mask]
        from ..shade import nose
        from ..stage import _angle_fix
        head = s.rig.i["Head"]
        eye = np.concatenate([c.eye for c in q.cams])
        moved = not (np.array_equal(p.D[head], q.D[head]) and np.array_equal(p.P[head], q.P[head]))
        if moved:
            for k, v in film.correct(q.cams, s.rig, q.D, q.P, q.root, q.w, gain=_angle_fix(s.look), marks=s.marks).items():
                if k in p.w:
                    put(k, v)
            if nose.HIDE in p.w:
                put(nose.HIDE, nose.hide(film.angles(s.rig, q.D, q.P, q.root, eye, s.marks)[0],
                                         px=s.pixels(q, q.size), part=s.base.parts.get("鼻の印")))


def apply(stage, plans, main, d, dialogue=None, progress=lambda m: None):
    """設計の edits を重ねる。CLI の試算と画面の確定が同じ関数を通る。→ (plans, 記録)"""
    core = direct.Direct(stage, plans, main, d["protect"])
    edits = core.check(d["edits"])
    states, frames, info = core.states(edits)
    maker = Derive(stage, plans, main, dialogue)
    out, made = dict(plans), []
    for name, mask in frames.items():
        if mask.any():
            progress(f"直接編集の揺れと布　{name}")
            out[name], r = maker.plan(name, states[name], mask)
            made.append(r)
    result = dict(edits=info, derived=made, changed={n: np.flatnonzero(m).tolist() for n, m in frames.items() if m.any()})
    from . import recheck
    from ..move.audit import Surface
    progress("置き物との新しい交差を検査")
    surfaces = [Surface(p, stage.rig, stage.scale) for p in stage.base.parts.values() if len(p.T)] if stage.world and stage.world.objects else []
    result["objects"] = {n: recheck.summary(recheck.drain(recheck.objects(stage, plans[n], out[n], frames[n], surfaces)))
                         for n in result["changed"]} if surfaces else {}
    result["ok"] = not any(result["objects"].values())
    if main in result["changed"] and d["task"]:
        progress("直接編集後の握りと支持を再検査")
        out[main] = recheck.task(stage, plans[main], out[main], frames[main])
        result["task_ok"] = out[main].report["performance"]["ok"]
    if frames[main].any() and hasattr(stage, "current"):
        stage.current = out[main]
    return out, result
