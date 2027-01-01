# Copyright (c) 2026 Lida
"""MP28。1つの場面を開いたまま、直接編集の操作・取り消し・再生・確定時の再検査を行う。

表示の状態は3段階。古い計算を混ぜないため、画面へ出す姿勢はいつも今の edits から作った物だけを使う。
    操作中   動かしている1コマだけを解く。揺れと布は、付け根の骨と一緒に動くだけ
    仮       編集した全区間の骨を解いた。揺れと布はまだ解いていない
    確定     揺れ・布・表面・接地（運搬は握りと支持）・人物GLBまで検査した。全編を計算し直した結果と一致する
"""
from copy import copy, deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from time import perf_counter

import numpy as np

from .. import film
from ..core.coords import m_to_mm
from ..core.render import orbit, perspective
from ..film import output_match as match
from . import aftercare, dance, design, direct, recheck
from .derive import Derive

LITE = {"Pelvis", "Spine", "Chest", "UpperChest", "Neck", "Head"} | {
    f"{b}.{s}" for s in "LR" for b in ("Shoulder", "UpperArm", "ElbowBend", "Forearm", "Hand",
                                       "UpperLeg", "KneeBend", "LowerLeg", "Foot", "Toes")}
SIMPLE = ["画面は1画素1回の描画（本番は縦横2倍で描いて縮小）", "にじみ・被写界深度・雨・足跡・カットの演出（流線・閃光・作画）・字幕は出さない",
          "操作中の揺れと布は、付け根の骨と一緒に動くだけ", "選んでいない役は、指・表情・揺れの骨を手・頭・腰へまとめる"]


class Lite:
    """選んでいない役の簡易表示。骨を約20本へまとめ、主役と同じ1回の描画で GPU に変形させる"""
    def __init__(self, stage, count):
        self.s, rig = stage, stage.rig
        used = {b for p in stage.base.parts.values() for b, w in (p.W or {}).items() if np.any(w > 0)}
        near = {}
        for i, b in enumerate(rig.names):
            j = i
            while rig.names[j] not in LITE and rig.p[j] >= 0:
                j = rig.p[j]
            near[b] = rig.names[j]
        self.names = sorted({near[b] for b in used}, key=rig.i.get)
        self.ids = [rig.i[b] for b in self.names]
        room = 256-len(rig.names)
        self.count = min(count, room//max(1, len(self.names)))
        self.hidden = count-self.count
        self.parts = []
        for k in range(self.count):
            index = {f"{k}:{b}": len(rig.names)+k*len(self.names)+n for n, b in enumerate(self.names)}
            for p in stage.base.parts.values():
                if not p.W or not len(p.T):
                    continue
                q = copy(p)
                q.name, q.keys, W = f"live.{k}.{p.name}", {}, {}
                for b, w in p.W.items():
                    if b in near:
                        n = f"{k}:{near[b]}"
                        W[n] = W[n]+w if n in W else np.asarray(w)
                q.W = W
                stage.R.add(q, index)
                self.parts.append(q.name)

    def matrices(self, plans, f):
        rig = self.s.rig
        return [rig.matrices(p.D, p.P, f, p.root[f])[self.ids] for p in plans[:self.count]]


class Live:
    def __init__(self, project, plan, *, render=True, progress=lambda m: None):
        from .session import solve
        t = perf_counter()
        self.project, self.config, self.d, self.authored, self.pace = design.compile_plan(project, dict(plan, edits=[]))
        self.basis = (json.dumps(plan.get("edits", []), ensure_ascii=False))
        progress("作品と動きを計算")
        self.s, plans, self.main, self.dialogue = solve(self.project, self.config, self.d, render)
        self.base = dict(plans)
        self.core = direct.Direct(self.s, self.base, self.main, self.d["protect"])
        self.maker = Derive(self.s, self.base, self.main, self.dialogue)
        self.now, self.masks = dict(self.base), {n: np.zeros(p.F, bool) for n, p in self.base.items()}
        self.edits, self.info = [], []
        self.marks = dance.marks(self.config["movie"])
        self.past, self.future = [], []
        self.rev, self.settled, self.checked = 0, True, None
        self.stats = dict(prepare_s=round(perf_counter()-t, 2))
        self.lite = None
        self.seen = None, None
        self.film, self.reel = {}, None
        self.active = self.main
        self.surfaces = self.events = self.soles = None
        if plan.get("edits"):
            self.set(plan["edits"], remember=False)

    # ---- 編集 ----
    def set(self, edits, remember=True):
        """編集の一覧を入れ替える。両立しなければ Refused で、今の状態を変えない"""
        edits = self.core.check(dance.expand(deepcopy(edits), self.config["movie"]))
        states, masks, info = self.core.states(edits)
        now = {}
        for n in self.base:
            # 変わらない役は、確定済みの姿勢をそのまま使う。
            mine = [e for e in edits if (e["role"] or self.main) == n]
            if mine == [e for e in self.edits if (e["role"] or self.main) == n] and n in self.now:
                now[n] = self.now[n]
            else:
                now[n] = self.maker.plan(n, states[n], masks[n], cloth=False)[0]
        if remember:
            self.past.append(self.edits)
            self.future = []
        self.edits, self.info, self.now, self.masks = edits, info, now, masks
        self.states = states
        self.rev += 1
        self.settled = not any(m.any() for m in masks.values())
        self.checked = None
        return info

    def put(self, e, every=False):
        """1つの編集を足す。同じ id は置き換える。every なら、くり返す踊りの全部の周へ配る（取り消しは1回で済む）"""
        from .edits import merge
        if not every:
            return self.set(merge(self.edits, [e]))
        made = merge(self.edits, [e])
        e = next((x for x in made if x["id"] == e.get("id")), made[-1])
        name, at = dance.family(e["id"]), made.index(e)
        rest = [x for x in made if x is e or dance.family(x["id"]) != name]
        rows, r = [], self.core.role(e)
        for c, x in dance.repeat(dict(e, id=name), self.config["movie"]):
            if c:
                x["id"] = f"{name}@{c+1}" if c > 0 else f"{name}@{c}"
                if x.get("goal") is not None and x.get("space", "world") == "world":
                    x["goal"] = (np.asarray(x["goal"])+c*self.travel(r, x["frame"])).round(5).tolist()
            rows.append(x)
        at = rest.index(e)
        return self.set(rest[:at]+rows+rest[at+1:])

    def travel(self, r, f):
        """進み続ける踊りが、1周で動く量（世界 m）"""
        q = next(q for _, q, a, n in dance.shots(self.config["movie"]) if a <= f < a+n)
        from ..move.shape import of
        x = dance.score(q["motion"], of(self.s.rig)).move
        return r.R[f]@np.array([x[0], x[1], 0.])*self.s.scale

    def drop(self, name):
        return self.set([e for e in self.edits if e["id"] != name])

    def undo(self, redo=False):
        """取り消し・やり直し。計算は同じ関数を通るので、姿勢は元と完全に一致する"""
        a, b = (self.future, self.past) if redo else (self.past, self.future)
        if not a:
            return False
        target, here = a.pop(), self.edits
        self.set(target, remember=False)
        b.append(here)
        return True

    def plan(self):
        """今の編集を入れた設計"""
        return dict(self.authored, edits=deepcopy(self.edits))

    # ---- 確定 ----
    def settle(self):
        """揺れと布まで解く。確定時の姿勢は、この結果だけを使う"""
        if self.settled:
            return []
        rep = []
        for n, m in self.masks.items():
            if m.any():
                self.now[n], r = self.maker.plan(n, self.states[n], m)
                rep.append(r)
        if hasattr(self.s, "current"):
            self.s.current = self.now[self.main]
        self.settled = True
        self.derived = rep
        return rep

    def verify(self, output=True):
        """確定。output=True なら、人物GLBを書いて読み直す照合まで行う。少しずつ進める generator で、1歩ごとに (段, 進み) を返す。途中で編集が変わったら結果を捨てる"""
        rev = self.rev
        def stale():
            return rev != self.rev
        yield "揺れと布", 0.
        t = perf_counter()
        self.settle()
        s, p, q, mask = self.s, self.base[self.main], self.now[self.main], self.masks[self.main]
        from ..move import audit
        from . import contact, measure
        def surfaces(plan):
            aftercare.use(s, plan)
            return [v for v in (audit.Surface(x, s.rig, s.scale) for x in s.base.parts.values() if len(x.T)) if len(v.tri)]
        fitted = bool(getattr(p, "skins", None))        # 布の重みを映像へ合わせた作品は、編集の前後で重みが違う
        if self.surfaces is None or fitted:
            self.surfaces = surfaces(p)
        rows = measure.timeline(s, q)
        out = dict(rev=rev, frames=int(mask.sum()), seconds={})
        if "audit" in self.d["tools"] or self.d["task"]:
            if self.events is None:
                # 編集前の全編の検査。1つの作品につき1回だけ。
                self.events = []
                if self.d["task"]:
                    self.events = p.report["retake"]["events"]
                else:
                    for step in self._scan(None, p, np.ones(p.F, bool), []):
                        if stale():
                            self.events = None
                            return
                        yield "編集前の表面", step
                    self.events = self.found
            if fitted:
                self.surfaces = surfaces(q)
            for step in self._scan(p, q, mask, self.events):
                if stale():
                    return
                yield "表面", step
            out["events"] = self.found
            out["new"] = [e for e in self.found if audit.regressions(self.events, [e])]
            out["seconds"]["surface"] = round(perf_counter()-t, 2)
        if "contact" in self.d["tools"]:
            yield "接地", 0.
            if self.soles is None:
                self.soles = contact.trace(s, p, measure.timeline(s, p))
            out["soles"] = recheck.soles(s, p, q, mask, rows, self.soles)
            worst = [abs(v["gap_mm"]) for pair in out["soles"] for v in pair.values() if v["support"]]
            before = [abs(v["gap_mm"]) for pair in self.soles for v in pair.values() if v["support"]]
            out["sole_gap_mm"] = [max(before, default=None), max(worst, default=None)]
        aftercare.use(s, q)
        # 置き物との交差は、変えた役を全部見る。
        out["objects"] = {}
        for n, m in self.masks.items():
            if m.any() and s.world and s.world.objects:
                run, k = recheck.objects(s, self.base[n], self.now[n], m, self.surfaces), 0
                while True:
                    try:
                        next(run)
                    except StopIteration as end:
                        out["objects"][n] = recheck.summary(end.value)
                        break
                    if stale():
                        return
                    k += 1
                    yield "置き物との交差", k/int(m.sum())
        if self.d["task"]:
            yield "握りと支持", 0.
            if mask.any():
                checked = recheck.task(s, p, q, mask, out["events"])
                if stale():
                    return
                self.now[self.main] = s.current = q = checked
            out["task"] = q.report["retake"]["checks"]
        out["joints"] = self.joints(p, q, mask)
        if output and mask.any():
            box = {}
            work = Thread(target=self._output, args=(dict(self.now), box), daemon=True)
            work.start()
            while work.is_alive():              # 待つ間も画面は動かせる。編集が変われば結果を使わない
                if stale():
                    return
                work.join(.01)
                yield "人物GLBの書き出しと再読込", 0.
            if "error" in box:
                raise box["error"]
            out["glb"] = box["glb"]
        out["seconds"]["total"] = round(perf_counter()-t, 2)
        if stale():
            return
        out["ok"] = not out.get("new") and not out["joints"] and not any(out["objects"].values()) and all(v is not False for v in out.get("task", {}).values()) \
            and all(v["result"] == "合格" for v in out.get("glb", {}).values())
        self.checked = out
        yield "確定", 1.

    def _output(self, plans, box):
        """変えた役の GLB を一時フォルダへ書き、全コマの骨と表面を読み直して比べる"""
        try:
            box["glb"] = {}
            with TemporaryDirectory() as folder:
                for i, (n, p) in enumerate(plans.items()):
                    if self.masks[n].any():
                        frames = match.Frames(dance.pair.view(self.s, p), p)
                        path = Path(folder)/f"actor{i}.glb"
                        match.write_glb(frames, path)
                        r, _ = match.compare_glb(frames, path)
                        box["glb"][n] = dict(result=r["result"], surface_mm=r["max"]["surface"]["mm"])
        except Exception as err:
            box["error"] = err

    def _scan(self, *args):
        """1コマずつ進め、間で画面へ戻る。結果は self.found"""
        n, total = 0, max(1, int(recheck.windows(args[2], self.core.cuts, 2).sum()))
        run = recheck.steps(self.s, *args, self.surfaces)
        while True:
            try:
                next(run)
            except StopIteration as end:
                self.found = end.value
                return
            n += 1
            yield min(1., n/total)

    def joints(self, p, q, mask):
        """関節の可動範囲と孤立した回転（MP23・24 の計測）。編集前より悪くなった物だけを返す"""
        try:
            from . import joints
        except ImportError:
            return []
        rig, out = self.s.rig, []
        if joints.missing(rig):
            return []
        for a, n in self.core.cuts:
            sl = slice(a, a+n)
            if not mask[sl].any():
                continue
            touch = {sd: self.core.roles[self.main].touch[sd][sl] for sd in "LR"}
            def find(x):
                return (joints.out_of_range(rig, x.D[:, sl], touch, start=a)
                        + joints.spins(rig, x.D[:, sl], x.P[:, sl], self.s.scale, x.fps, a))
            old = {(e["kind"], e["joint"]): max(e.get("over", 0), e.get("degrees", 0), e.get("mm", 0)) for e in find(p)}
            for e in find(q):
                size = max(e.get("over", 0), e.get("degrees", 0), e.get("mm", 0))
                if size > old.get((e["kind"], e["joint"]), 0)+.5 and mask[max(0, e["first"]-1):e["last"]+2].any():
                    out.append(e)
        return out

    # ---- 表示 ----
    def prepare(self):
        """最初の描画。部品を送り、陰影の準備を済ませる"""
        t = perf_counter()
        s = self.s
        if len(self.base) > 1 and self.lite is None:
            self.lite = Lite(s, len(self.base)-1)
        self.look = dict(s.look, bloom=0.)
        self.draw(0, (480, 360))
        self.stats["first_draw_s"] = round(perf_counter()-t, 2)

    def camera(self, f, size, view=None):
        """本番カメラ、または人物のまわりの確認用カメラ → (view 行列, proj 行列, 目)"""
        key = self.rev, self.active, f, tuple(size), json.dumps(view, sort_keys=True) if view else None
        if self.seen[0] == key:
            return self.seen[1]
        self.seen = key, self._camera(f, size, view)
        return self.seen[1]

    def _camera(self, f, size, view):
        q = self.now[self.active]
        if view is None:
            p = self.now[self.main]
            c = next(c for c in p.cams if c.start <= f < c.start+c.n)
            i = f-c.start
            return c.view[i], perspective(c.fov(i), size[0]/size[1]), c.eye[i]
        at = np.asarray(view.get("target") if view.get("target") is not None else q.A["body"][f], float)
        eye, v = orbit(at, view.get("yaw", 20), view.get("pitch", 8), view.get("distance", 3.4)*self.s.scale)
        return v, perspective(view.get("fov", 32), size[0]/size[1]), eye

    def draw(self, f, size, view=None, preset=None, trial=None):
        """f コマ目を描く。trial は操作中の編集1つ（まだ edits に入れていない物）。→ 絵"""
        s, R = self.s, self.s.R
        s._ensure_scene()
        t = f/self.now[self.main].fps
        if s.world:
            for n, V in s.world.update(t).items():
                part = s._part(n)
                flat = s._flat_moving[n]
                R.add(part, V=V, recalc_normals=not flat, skip_weld=flat)
        q = self.now[self.active]
        aftercare.use(s, q)
        self.shortfall = 0.
        if trial is not None:
            name, D, P, eye, self.shortfall = self.core.pose(self.edits_before(trial), self.core.check([trial])[0], f)
            w = film.frame_of(q.w, f) | {k: float(v[0]) for k, v in eye.items()}
            from ..move.tools import knee_angles, knee_keys
            w |= {k: float(v[0]) for k, v in knee_keys(knee_angles(s.rig, D)).items() if k in q.w}
            self.shown = D[:, 0], P[:, 0]
            M = R.pose(s.base, D, P, 0, q.root[f], w)
        else:
            self.shown = q.D[:, f], q.P[:, f]
            M = R.pose(s.base, q.D, q.P, f, q.root[f], film.frame_of(q.w, f))
        if self.lite:
            others = [p for n, p in self.now.items() if n != self.active]
            R.bones(np.concatenate([M, *self.lite.matrices(others, f)]))
        v, proj, eye = self.camera(f, size, view)
        look = dict(self.look, preset=preset or self.look["preset"])
        lights = s.world.lights if s.world else ()
        return R.frame(v, proj, s.sky, look, size, ss=1, time=t, head=s.point(q, f, "head_center"), focus=q.A["body"][f], lamps=lights,
                       dim=getattr(s, "dim", (1, 1, 1)), world_dim=s.world.tint if s.world else (1, 1, 1), ground=s.ground, vignette=0.)

    def frame(self, f, size, view=None, preset=None):
        """再生用。描いた絵を覚え、姿勢が変わったコマだけを描き直す。覚えた絵は、描いた時の Plan と一緒に持って照合する"""
        reel = tuple(size), json.dumps(view, sort_keys=True) if view else None, preset, self.active
        if reel != self.reel:
            self.film, self.reel = {}, reel
        made = tuple(self.now[n] if self.masks[n][f] else None for n in self.now)
        hit = self.film.get(f)
        if hit and len(hit[0]) == len(made) and all(a is b for a, b in zip(hit[0], made)):
            return hit[1]
        img = self.draw(f, size, view, preset)
        if self.base[self.main].F*img.nbytes < 1.5e9:
            self.film[f] = made, img
        return img

    def edits_before(self, trial):
        """同じ id を直しているときは、それより前の編集の上で解く"""
        ids = [e["id"] for e in self.edits]
        return self.edits[:ids.index(trial["id"])] if trial.get("id") in ids else self.edits

    def screen(self, points, f, size, view=None):
        """世界の点 → 画面の画素と奥行き"""
        v, p, _ = self.camera(f, size, view)            # 同じ視点なら覚えた物を使う
        q = np.atleast_2d(points)@(p@v)[:, :3].T+(p@v)[:, 3]
        w = np.maximum(q[:, 3:], 1e-6)
        return np.c_[(q[:, :1]/w+1)*size[0]/2, (1-q[:, 1:2]/w)*size[1]/2, q[:, 3]]

    def move(self, at, start, end, f, size, view=None, axis=None):
        """画面の動きを、at を通る面（カメラに平行）か、世界の軸に沿った移動へ直す"""
        v, p, _ = self.camera(f, size, view)
        d = np.asarray(end, float)-start
        if axis is None:
            depth = self.screen(at, f, size, view)[0, 2]
            step = np.array([d[0]*2/size[0]/p[0, 0], -d[1]*2/size[1]/p[1, 1]])*depth
            return np.asarray(at)+v[:2, :3].T@step
        a, b = self.screen(np.stack([at, np.asarray(at)+np.eye(3)[axis]*.1]), f, size, view)[:, :2]
        line = b-a
        n = line@line
        return np.asarray(at)+np.eye(3)[axis]*(.1*(d@line)/n if n > 9 else 0.)

    def tip(self, part, f, role=None):
        """今の姿勢での部位の位置（世界 m）"""
        n = role or self.active
        return self.core.roles[n].tip(self.now[n].P, part, f)

    def close(self):
        if self.s.R is not None:
            self.s.R.clear()


def same(a, b):
    """2つの Plan の全コマの骨・項目が一致するか → 違う物の一覧"""
    bad = [k for k in ("D", "P") if not np.array_equal(getattr(a, k), getattr(b, k))]
    for k in a.w.keys() | b.w.keys():
        x, y = (np.broadcast_to(np.ravel(q.w.get(k, 0.)), (q.F,)) for q in (a, b))
        if not np.array_equal(x, y):
            bad.append(k)
    for k, v in a.A.items():
        if isinstance(v, np.ndarray) and not np.array_equal(v, b.A[k]):
            bad.append("A."+k)
    return bad


def distance(a, b):
    """2つの姿勢の付け根の最大差 mm"""
    return float(m_to_mm(np.abs(a.P-b.P).max()))
