# Copyright (c) 2026 Lida
"""MP32・33。役・感情・疲労を1人ぶんの動作へ当て、守る条件を外した影響は戻して理由を残す。

順番  姿勢と腕・手先 → 運搬の解き直し → 手の時間配分 → 頭のそらし → 揺れ → 目と表情
両立の判定は揺れを解く前に済ませる。足・腰の骨はどの段でも動かさない。
"""
from copy import deepcopy
from copy import copy
from dataclasses import replace
from zlib import crc32
import re
import numpy as np

from .. import film
from ..core.coords import m_to_mm
from ..move import body as move_body
from ..move import check, retake
from ..move.tools import mv
from . import body, fatigue, gaze, ground, hands, roles

CARRY = "運搬の軌道"       # 手の軌道のうち、道具を持つ手の高さと肘
HELD = "高さ", "肘張り"
LOCAL = "姿勢", "手の軌道"   # 時間を区切って弱められる影響
WIDEN, LEFT = 3, .4        # 区切りを広げてよい回数と、影響が残る割合の下限。これより減るなら、区切らずに戻す
LIMIT = {"予備動作": (0., 1.), "タメ": (0., .9), "ツメ": (.1, 3.), "残心": (0., 1.), "肘の張り": (-.7, 3.), "高さ倍率": (.2, 2.)}
SAME = 1e-6
DEEPER_CM = 1.
PLACED_CM = 3.             # 体へ当てる手は、実際の面に合わせて置く。骨の太さで見る検査は、ここまでゆるめる


class Conflict(ValueError):
    """守る条件と両立しない影響。part・frame は利用者へ返す場所。frames: 守れなかったコマの全部（分かるとき）。"""
    def __init__(self, part, frame, reason, blame, frames=()):
        super().__init__(reason)
        self.part, self.frame, self.reason, self.blame = part, frame, reason, blame
        self.frames = {int(f) for f in frames}


class Actor:
    def __init__(self, stage, spec, who, shots, fps, *, protect=(), task=None, events=()):
        """spec: roles.validate の結果。task: {手, 時刻のコマ}。events: dialogue.schedule の発話。"""
        self.s, self.spec, self.who = stage, spec, who
        self.shots, self.fps = shots, fps
        self.placed = ""        # 体へ手を当てている側
        self.cuts = film.shot_frames(shots, fps)
        self.F = sum(n for _, n in self.cuts)
        self.protect = sorted(set(protect))
        self.seed = crc32(who.encode())
        self.side = 1 if (spec["役"].get(who) or {}).get("向き", "左") == "左" else -1
        self.task = task
        self.hand = None if task is None else "L" if task["手"] == "左" else "R"
        self.replies = [e["reply"] for e in events if e["listener"] == who and not e.get("ignored_by")
                        and e["reply"] < e["stop"]]
        speak = [e["start"] for e in events if e["speaker"] == who]
        cues = [round((film.shot_frames(shots, fps)[i][0]/fps+q["reaction"].get("cue", 0))*fps)
                for i, q in enumerate(shots) if q.get("reaction")]
        moments = self.replies+speak+cues
        if task:
            moments += [task["時刻"]["手を伸ばす"], task["時刻"]["離す"]]
        self.moments = sorted(set(f/fps for f in moments)) or roles.default_moments(self.cuts, fps)
        self.state = None
        if who in spec["疲労"]:
            hand = None if task is None else task["手"]
            self.state = fatigue.State(spec["疲労"][who], hand, np.arange(self.F)/fps)
        # 腕の解は肘の向きを前後8コマでならす（sword.reach）。その範囲も保護し、決めの姿勢を完全に残す。
        self.dead = 8.5/fps if task else 0.
        # 疲れの一息は、道具を離した後。行動の区切りが無ければ作品の時刻で決め、カットの分け方で変えない。
        sighs = () if self.state is None else [task["時刻"]["離す"]/fps+.1] if task else self.moments[:1] if moments else [.9]
        self.base = roles.resolve(spec, who, self.F, fps, self.moments, self.protect, self.state, self.dead, sighs)
        self.off, self.log = [], []
        self.eased = {}                             # 影響 → 守れなかったコマ。その前後だけ弱める（道具を運ぶ動作）
        self.cut_off = [[] for _ in self.cuts]      # カットごとに外した影響（道具を運ばない動作）
        self.rows, self.offset = [], None

    # 影響なしなら、呼び出し側は従来の経路をそのまま通る。
    @property
    def active(self):
        return bool(self.base.x or self.base.face)

    @property
    def fx(self):
        out = self.base.without([c for c in self.off if c != CARRY], [(a, n, c) for (a, n), c in zip(self.cuts, self.cut_off) if c])
        if CARRY in self.off:
            out.x = {k: v for k, v in out.x.items() if k not in HELD}
        for c, frames in self.eased.items():
            w = self._ease(frames)
            out.x = {k: v*w if roles.WHERE[k] == c and k not in HELD else v for k, v in out.x.items()}
        return out

    def _ease(self, frames):
        return roles.away(np.arange(self.F)/self.fps, np.array(sorted(frames))/self.fps)

    def _follow_camera(self, p, before, w):
        """頭の向きや笑顔が変わった分だけ、カメラの角度による顔の補正も動かす。"""
        from ..stage import _angle_fix
        if not len(getattr(p, "cams", ())):
            return p.w
        args = dict(gain=_angle_fix(self.s.look), marks=self.s.marks)
        a = film.correct(p.cams, self.s.rig, before.D, before.P, p.root, before.w, **args)
        b = film.correct(p.cams, self.s.rig, p.D, p.P, p.root, w, **args)
        w = dict(w)
        for k in b:
            d = np.asarray(b[k], float)-np.asarray(a.get(k, 0.), float)
            if np.abs(d).max() > 1e-12:
                old = np.broadcast_to(w.get(k, 0.), (p.F,))
                w[k] = np.where(d != 0, np.clip(old+d, 0, max(1., old.max())), old)
        return w

    def body(self, p):
        """足と腰を動かさずに、上体・腕・首の姿勢を替える。"""
        busy = None
        if self.task:
            e = self.task["時刻"]
            busy = e["離す"], min(self.F-1, e["手を戻す"]+round(.3*self.fps))
        q = body.posture(self.s.rig, p, self.fx, self.cuts, self.seed, self.state, self.hand, busy)
        q = hands.mood(self.s, q, self.fx, self.cuts, self.seed, self.hand)
        if q is not p:
            q.w = self._follow_camera(q, p, p.w)
        return q

    def settings(self, opts, authored, instruction, movie, style):
        """運搬の型の設定へ影響を足す。決めのコマは変えず、手書きの項目は変えない。"""
        from ..performance import timing
        fx = self.fx
        e = self.task["時刻"]
        a, b = e["握る"], e["離す"]
        new = dict(opts)
        def add(key, v):
            if key not in authored and abs(v) > 1e-12:
                new[key] = float(np.clip(new[key]+v, *LIMIT[key]))
        add("高さ倍率", fx.peak("高さ", a, b))
        add("肘の張り", fx.peak("肘張り", a, b))
        add("残心", fx.peak("余韻", b))
        add("予備動作", fx.peak("ため"))
        hold = fx.peak("ため", a, b)
        _, _, before = timing(instruction, movie, style, opts)
        if hold and not {"タメ", "ツメ"} & set(authored):
            # 決めを動かさないよう、待った分だけ持ち上げを短くする。3コマは残す。
            for x in np.linspace(hold, 0, 13)[:-1]:
                trial = dict(new, タメ=float(np.clip(new["タメ"]+x, *LIMIT["タメ"])))
                trial["ツメ"] = float(np.clip(opts["ツメ"]-(trial["タメ"]-opts["タメ"]), *LIMIT["ツメ"]))
                try:
                    _, _, r = timing(instruction, movie, style, trial)
                except ValueError:
                    continue
                if r["静止"] == before["静止"]:
                    new = trial
                    break
        return new

    def reach(self, p):
        if not self.task:
            return p
        e = self.task["時刻"]
        return body.reach(self.s.rig, p, self.hand, e["手を伸ばす"], e["触れる"],
                          self.fx.peak("緩み", e["手を伸ばす"], e["触れる"]))

    def head(self, p, looking=None):
        """looking: 会話の相手を見ている割合 (F,)。作業中は手元から目を離さず、相手を見る間だけそらす。"""
        if not self.active:
            return p
        fx = self.fx
        partner = np.zeros(self.F, bool) if looking is None else np.asarray(looking) > .5
        free = np.ones(self.F, bool)
        checks = []
        if self.task:
            e = self.task["時刻"]
            free[e["見る"]:e["離す"]+1] = False
            f = e["離す"]+round(.12*self.fps)
            if f < self.F:
                yaw, pitch = self._toward(p, f)
                checks.append((f, yaw, pitch))
        else:
            for a, n in self.cuts:
                checks.append((a+n//2, 0., -14.))
        free |= partner
        for f in self.protect:
            free[max(0, f-round(.2*self.fps)):f+round(.2*self.fps)+1] = False
        self.rows = gaze.schedule(fx, self.side, self.seed, free, self.replies, checks)
        keep = roles.notch(fx.t, [f/self.fps for f in self.protect], self.dead)
        self.offset = tuple(v*keep for v in gaze.offsets(fx, self.rows, self.seed, free))
        q = gaze.turn(self.s.rig, p, *self.offset[2:])
        if q is not p:
            q.w = self._follow_camera(q, p, p.w)
        return q

    def _toward(self, p, f):
        """置いた道具へ向ける角度。いまの頭と目からの差。"""
        goal = np.broadcast_to(self.s.tool["frames"][f, 1:4], (p.F, 3))
        yaw, pitch = film.angles(self.s.rig, p.D, p.P, p.root, goal, self.s.marks.eyes)
        y, z = gaze.decode(p.w, p.F, film.dims.strength(self.s.marks).look)
        return float(np.clip(yaw[f]-y[f], -24, 24)), float(np.clip(pitch[f]-z[f], -20, 12))

    def finish(self, p):
        """揺れと視線の計算が終わった後に、目・まばたき・表情だけを加える。骨は変えない。"""
        if self.offset is None:
            return p
        fx = self.fx
        quiet = np.zeros(self.F, bool)
        for f in self.protect:
            quiet[max(0, f-4):f+5] = True
        if self.task:
            k = self.task.get("決め", self.task["時刻"]["持ち上げる"])
            quiet[max(0, k-round(.2*self.fps)):k+round(.2*self.fps)+1] = True
        w = gaze.eyes(p.w, fx, self.offset, self.s.marks, quiet)
        w = gaze.expression(w, fx, self.s.marks)
        from copy import copy
        q = copy(p)
        q.w = w
        q.w = self._follow_camera(q, p, w)
        return q

    def compare(self, p, ref):
        """守る条件。ref は影響を加えない同じ段の解。違反は Conflict で知らせる。"""
        for err in self.conflicts(p, ref):
            raise err

    def cut_of(self, f):
        return next((i for i, (a, n) in enumerate(self.cuts) if a <= f < a+n), 0)

    def conflicts(self, p, ref):
        """守れなかった所を、条件の順・コマの順に全部返す。"""
        rig = self.s.rig
        moving = set(body.below(rig, "Spine"))
        lower = [i for i in range(len(rig.names)) if i not in moving]
        for a, b in ((p.D, ref.D), (p.P, ref.P)):
            if not np.array_equal(a[lower], b[lower]):
                for i, f in np.argwhere((a[lower] != b[lower]).reshape(len(lower), p.F, -1).any(2)):
                    yield Conflict(rig.names[lower[i]], int(f), "支持する足か腰の骨が変わりました", ["姿勢", "手の軌道"])
        swing = {b for c in retake.chains(self.s.base) for b in c["bones"]}
        ids = [i for i, n in enumerate(rig.names) if n not in swing]
        for f in self.protect:
            gap = np.maximum(np.abs(p.D[ids, f]-ref.D[ids, f]).max((1, 2)), np.abs(p.P[ids, f]-ref.P[ids, f]).max(1))
            if gap.max() > SAME:
                yield Conflict(rig.names[ids[int(gap.argmax())]], f, "保護した決めの姿勢が変わりました",
                               [CARRY, "間", "手の軌道", "姿勢", "視線"])
        old, new = (check.penetration(rig, q.D, q.P, self.s.scale) for q in (ref, p))
        for k, v in new.items():
            limit = old.get(k, dict(max_cm=0.))["max_cm"]+(PLACED_CM if k[5] in self.placed else DEEPER_CM)
            if v["max_cm"] > limit:
                deep = check.inside(rig, p.D, p.P, self.s.scale, k[5])
                found = []
                for a, n in self.cuts if len(self.cuts) > 1 else ():      # 限度は作品全体と同じ。どのカットかだけを分ける
                    q = check.penetration(rig, p.D[:, a:a+n], p.P[:, a:a+n], self.s.scale).get(k)
                    if q and q["max_cm"] > limit:
                        hit = np.flatnonzero(deep[a:a+n])
                        found.append((a+int(hit[0]) if len(hit) else a, q["max_cm"]))
                for f, cm in found or [(int(np.flatnonzero(deep)[0]) if deep.any() else None, v["max_cm"])]:
                    yield Conflict(k, f, f"腕が体へ {cm} cm 入ります", ["手の軌道", "姿勢"], np.flatnonzero(deep))
        if self.task:
            other = "R" if self.hand == "L" else "L"
            hit = on_table(self.s, p, other) & ~on_table(self.s, ref, other)
            if hit.any():
                yield Conflict("Hand."+other, int(np.flatnonzero(hit)[0]), "空いた手が机へ入ります", ["手の軌道", "姿勢"], np.flatnonzero(hit))
        if not hasattr(p, "touch") or p.touch is None:
            return
        before, after = margins(self.s, ref), margins(self.s, p)
        bad = [y for x, y in zip(before, after) if x["outside_mm"] is not None and
               (y["outside_mm"] is None or y["outside_mm"] > max(0., x["outside_mm"]+.5))]
        for y in bad:
            yield Conflict("支持の中心", y["frame"], f"支持面から {y['outside_mm']:.1f} mm 外れます", ["姿勢", "手の軌道"], [q["frame"] for q in bad])

    def settle(self, attempt):
        """attempt が条件を満たすまで、原因の影響だけを外す。守れなかった時間の前後だけで済めばそうし、だめなら全体から、
        1つで済む物を先に探す。道具を運ぶ動作は体がつながっているので、カットで切らず、なめらかに弱める。"""
        while True:
            try:
                return attempt()
            except Conflict as err:
                now = self.fx.x
                have = {roles.WHERE[k] for k in now} | ({CARRY} if set(HELD) & set(now) else set())
                options = [c for c in err.blame if c in have and c not in self.off]
                if not options:
                    raise ValueError(f"{self.who}: {err.reason}（{err.part}、{err.frame}コマ）。影響を外しても解消しません") from None
                for c in options if err.frames and err.blame[0] in LOCAL else ():
                    if c in LOCAL and (found := self.settle_near(c, err, attempt)) is not None:
                        return found
                for c in options:
                    self.off.append(c)
                    try:
                        found = attempt()
                    except Conflict:
                        self.off.pop()
                        continue
                    self._note(c, err)
                    return found
                self.off.append(options[0])
                self._note(options[0], err)

    def settle_near(self, c, err, attempt):
        """影響 c を、守れなかったコマの前後だけ弱めて解く。収まらなければ、広がった分だけ区切りを広げる。だめなら None。"""
        frames = set(err.frames)
        for _ in range(WIDEN):
            w = self._ease(frames)
            if w.mean() < LEFT:
                break
            self.eased[c] = frames
            try:
                found = attempt()
            except Conflict as e:
                if c not in e.blame or e.frames <= frames:
                    break
                frames = frames | e.frames
                continue
            self._note(c, err, near=np.flatnonzero(w < 1))
            return found
        self.eased.pop(c, None)
        return None

    def settle_cuts(self, solve, ref):
        """solve() が条件を満たすまで、不具合のあるカットからだけ、原因の影響を外す。道具を運ばない動作に使う。

        カットの間は体の動きがつながらないので、1つのカットの不具合を、ほかのカットへ広げない。"""
        def attempt():
            q, bad = solve(), {}
            for err in self.conflicts(q, ref):
                bad.setdefault(self.cut_of(err.frame or 0), err)
            return q, bad
        q, bad = attempt()
        while bad:
            k = min(bad)
            err, off = bad[k], self.cut_off[k]
            a, n = self.cuts[k]
            have = {roles.WHERE[x] for x, v in self.fx.x.items() if v[a:a+n].any()}
            options = [c for c in err.blame if c in have and c not in off]
            if not options:
                raise ValueError(f"{self.who}: {err.reason}（{err.part}、{err.frame}コマ）。影響を外しても解消しません") from None
            for c in options:
                off.append(c)
                q, now = attempt()
                if k not in now:
                    break
                off.pop()
            else:
                c = options[0]
                off.append(c)
                q, now = attempt()
            self._note(c, err, k)
            bad = now
        return q

    def _note(self, c, err, cut=None, near=None):
        row = dict(戻した影響=c, 部位=err.part, コマ=err.frame, 理由=err.reason)
        if cut is not None and len(self.cuts) > 1:
            row["カット"] = f"{cut+1} {self.shots[cut].get('name') or ''}".strip()
        if near is not None:
            row["範囲"] = [int(near[0]), int(near[-1])]
        self.log.append(row)

    def report(self):
        fx = self.fx
        r = dict(moments=[round(t, 3) for t in self.moments], reverted=self.log, look=self.rows, protected=self.protect,
                 effects={k: [round(float(v.min()), 3), round(float(v.max()), 3)] for k, v in sorted(fx.x.items())},
                 expression={k: round(float(v.max()), 3) for k, v in fx.face.items()})
        if self.state is not None:
            r["fatigue"] = self.state.report()
            r["fatigue"]["swap"] = fatigue.swap(self.state.spec, self.state.hand) if self.state.hand else None
        return r


def on_table(s, p, side, room=.025):
    """前腕から指先までが、道具を置く机の箱へ room m より近いコマ。"""
    boxes = [(lo, hi) for *_, lo, hi in retake.tables(s)]
    hand, fore = s.rig.i["Hand."+side], s.rig.i["Forearm."+side]
    tip = p.P[hand]+mv(p.D[hand], (s.rig.T[hand]-s.rig.H[hand])*1.6)
    line = np.concatenate([p.P[fore]+(p.P[hand]-p.P[fore])*u for u in (.35, .7)]+[p.P[hand]+(tip-p.P[hand])*u for u in (0, .5, 1)])
    line = np.einsum("fij,kfj->kfi", p.root[:, :3, :3], line.reshape(5, p.F, 3))+p.root[:, :3, 3]
    out = np.zeros(p.F, bool)
    for lo, hi in boxes:
        out |= ((line > lo-room) & (line < hi+room)).all(2).any(0)
    return out


def margins(s, p):
    """支持面の外へ出た量。道具を運ぶ場面は、道具の重さも含む既存の計算を使う。"""
    if "grasp" in p.report:
        return retake.support(s, p)
    model = move_body.Body(s.rig, s.scale)
    pel = s.rig.i["Pelvis"]
    rows = []
    for a, n in film.shot_frames(p.shots, p.fps):
        sl = slice(a, a+n)
        st = model.state(dict(zip(s.rig.names, p.D[:, sl])), p.P[pel, sl]-s.rig.H[pel], 1/p.fps)
        pts, on = move_body.support(model, st, {k: p.touch[k][sl] for k in "LR"})
        center, _ = move_body.zmp(st, model, 1/p.fps)
        out = m_to_mm(move_body.outside(center, pts, on))
        for i in range(n):
            ok = n >= 3 and on[i].any() and np.isfinite(out[i])
            rows.append(dict(frame=a+i, outside_mm=float(out[i]) if ok else None))
    return rows


def carry(s, actor, style, settings, authored, direction):
    """運搬の解。戻り値は (Plan, 使う設定, 演技指示)。s.current と道具の軌道も採用した解にそろえる。"""
    source = s.source
    movie = s.spec["movie"]
    ref = s.perform(style, settings)
    opts = ref.report["performance"]["settings"]
    if not actor.active:
        return ref, settings, direction
    path = s.tool["frames"].copy()
    fixed = ref.report["grasp"]["events"]
    actor.task["決め"] = ref.report["performance"]["key_frame"]
    def attempt():
        try:
            s.source = actor.body(source)
            new = actor.settings(opts, authored, s.instruction, movie, style)
            try:
                p = s.perform(style, new)
            except ValueError as e:
                f = re.match(r"(\d+)コマ目", str(e))
                raise Conflict("作業の手", int(f[1]) if f else None, str(e), [CARRY, "手の軌道", "姿勢", "間"]) from None
            r = p.report["performance"]
            for k, v in p.report["grasp"]["events"].items():
                # 運び終えるコマは、決めが遅い案で既存の時間配分が動かす。握り・解放・決めは固定。
                if k != "運び終える" and v != fixed[k]:
                    raise Conflict(k, v, f"{k} の時刻が {fixed[k]} から変わりました", ["間"])
            if ref.report["performance"]["contact"]["ok"] and not r["contact"]["ok"]:
                raise Conflict(r["contact"]["worst"]["part"], r["contact"]["worst"]["frame"], "握りの接触を保てません",
                               [CARRY, "手の軌道", "姿勢"])
            q = actor.reach(p)
            for f in actor.protect:
                if np.abs(s.tool["frames"][f]-path[f]).max() > SAME:
                    raise Conflict(actor.task["道具"], f, "保護した決めの道具の位置が変わりました", [CARRY, "間"])
            actor.compare(q, ref)
            return q, r
        finally:
            s.source = source
    q, r = actor.settle(attempt)
    if direction is not None:
        info = dict(direction.info, settings=r["settings"], intervals=r["intervals"])
        direction = replace(direction, info=info)
    s.current = q
    return q, r["settings"], direction


def plain(s, actor, p):
    """歩き・待機など、道具を持たない動作の姿勢。頭と揺れはこの後に解く。"""
    if not actor.active:
        return p
    if actor.task is None:
        return actor.settle_cuts(lambda: actor.body(p), p)
    def attempt():
        q = actor.body(p)
        actor.compare(q, p)
        return q
    return actor.settle(attempt)


def cast(s, spec, main, people, events, task, protect):
    """会話の全員ぶんの Actor。保護するコマは作業する主役の決めだけに掛ける。"""
    from .. import grasp
    movie = s.spec["movie"]
    out = {}
    for who in people:
        info = None
        if who == main and task:
            info = dict(手=task["手"], 道具=task["道具"], 時刻=dict(zip(grasp.EVENTS, grasp.validate(task, movie))))
        out[who] = Actor(s, spec, who, movie["shots"], movie["fps"], task=info, events=events,
                         protect=protect if who == main else ())
    return out


def swing(s, p):
    """髪・布を解き直す。骨列の無い人物はそのまま。"""
    if not retake.chains(s.base):
        return p
    return retake.safe_swing(s, p)[0]


def solo(s, d, spec, *, task=None, settings=None, direction=None):
    """会話のないカット。d: 解く設計、spec: 演技の指定。戻り値は (Plan, 役の報告)。"""
    movie = s.spec["movie"]
    who = names(d)[0]
    info = None
    if task:
        from .. import grasp
        ids = dict(zip(grasp.EVENTS, grasp.validate(task, movie)))
        info = dict(手=task["手"], 道具=task["道具"], 時刻=ids)
    actor = Actor(s, spec, who, movie["shots"], movie["fps"], protect=d["protect"], task=info)
    from ..motion_studio.aftercare import after     # 仕上げで骨が動くので、足跡・布の重みと補正・雨も合わせる
    if task:
        first = s.source
        handwritten = set(d["settings"] or {})
        p, _, direction = carry(s, actor, d["style"], settings, handwritten, direction)
        if not actor.active:
            s.current = after(s, first, retake.run(s, p, direction))
            return s.current, actor.report()
        s.current = p = actor.head(p)
        p = retake.run(s, p, direction)
        s.current = p = after(s, first, actor.finish(p))
        return p, actor.report()
    s.own_swing = bool(actor.active)
    shots, based = ground.apply(movie["shots"], spec, who, d["protect"], movie["fps"])      # 感情に合う土台の動き（指定した時だけ）
    actor.shots = shots
    p = s.plan(shots, movie["fps"], movie["size"])
    if actor.active:
        first = p
        loose = hands.unplaced(s.base, first)
        if loose is None:
            p = actor.head(plain(s, actor, p))
        else:                                                                             # 手を当てる前の腕へ姿勢を足してから、当て直す
            actor.placed = "".join(sorted({sd for _, sides, *_ in first.free for sd in sides}))
            q0 = copy(first)
            q0.D, q0.P = loose
            kept = {}
            def shape():
                kept["free"] = actor.body(q0)
                return placed(s, kept["free"], first, shots)
            actor.settle_cuts(shape, first)
            p = placed(s, actor.head(kept["free"]), first, shots)
        p = after(s, first, actor.finish(swing(s, p)))
    r = actor.report()
    if based:
        r["ground"] = based
    return p, r


def placed(s, p, first, shots):
    """頬・腰・胸などへ手を当てた写し。p: 手を当てる前の腕に、演技の姿勢を足した物"""
    q = copy(p)
    q.D, q.P = hands.again(s.base, p.D, p.P, first.D, shots, film.shot_frames(shots, p.fps), p.fps, s.scale)
    return q


def names(d):
    """設計に出る人物。会話が無いときは、指定に書いた1人の名前をそのまま使う。"""
    if d.get("daily"):
        from ..daily.studio import people
        return people(d["daily"])
    if d["dialogue"]:
        people = d["dialogue"].get("人物")
        if not isinstance(people, dict) or not people:
            raise ValueError("会話の人物を指定してください")
        return list(people)
    a = d.get("acting") or {}
    found = list(dict.fromkeys(k for part in ("役", "感情", "疲労") for k in a.get(part, {})))
    if len(found) > 1:
        raise ValueError("会話のない設計で指定できる役は1人です")
    return found or ["主役"]


def check_spec(d, fps):
    """設計の検査。範囲・人物・併用できない機能を、場面を組み立てる前に確かめる。"""
    a = d.get("acting")
    if a is None:
        return None
    if not isinstance(a, dict) or not a:
        raise ValueError("acting の指定が不正です")
    if d.get("ipc_gap_mm") is not None:
        raise ValueError("役・感情・疲労は IPC と併用できません。接触の補正が元の姿勢で解かれるためです")
    if any(q.get("timing") or q.get("speed", 1) != 1 for q in d["shots"]):
        raise ValueError("役・感情・疲労は、速度や静止の時間演出が無いカットで使えます")
    return roles.validate(deepcopy(a), names(d), 60. if d.get("daily") else sum(q["seconds"] for q in d["shots"]))      # 日常動作の長さは、手順を組んだ後に決まる
