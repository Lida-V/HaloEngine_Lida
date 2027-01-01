# Copyright (c) 2026 Lida
"""接地の瞬間を記録する。描画は時刻で読み出すだけなので、巻き戻しても重複しない。"""
from bisect import bisect_right
import math
import numpy as np
from ..core.coords import mm_to_m
from ..move.shape import of
from . import platforms, tracks

LIMIT = 64
EMPTY = np.empty((0, 8), np.float32)


def enabled(stage):
    return (stage.world is not None and stage.base is not None
            and stage.spec["world"].get("surfaces", {}).get("footprints", False))


def reset(world):
    """別の計画を解く前に元の地面を戻す。GPUへの送信は次の描画まで保留。"""
    if world is not None and getattr(world.ground, "deformation", None) is not None:
        world.ground.deformation.update(EMPTY)


class Steps:
    """時刻、足先へ向かう靴底の位置・角度・寸法。位置と長さは世界 m、角度は+Yから+Xへ rad。"""
    def __init__(self, stage, live=False):
        cfg = stage.spec["world"]["surfaces"]
        self.depth = mm_to_m(cfg["footprint_depth_mm"])
        self.life = cfg["footprint_life"]
        self.world = stage.world
        self.deformation = None
        if cfg.get("deform_footprints"):
            from .deformation import Deformation
            ground = self.world.ground
            renderer=getattr(stage,"R",None)
            if ground.deformation is None:
                if ((cfg.get("fluid_resident") or cfg.get("footprint_gpu")) and renderer is not None
                        and "world.ground" in renderer.mesh and hasattr(renderer.d,"hr_split_ground")):
                    from .ground_gpu import Tracks
                    ground.deformation=Tracks(self.world,renderer)
                else:
                    ground.deformation=Deformation(self.world)
            self.deformation = ground.deformation
        self.scale = stage.scale
        self.shape = of(stage.rig)
        self.joints = [[stage.rig.i[f"{n}.{sd}"] for n in ("Foot","Toes")] for sd in "LR"]
        self.live = live
        self.decks = []
        if not live and any(o.get("platform") for o in self.world.objects):
            parts = {p.name: p for p in self.world.parts}
            self.decks = [platforms.Deck(o, parts) for o in self.world.objects if o.get("platform")]
        self.clear()
        fluid = getattr(self.world, "fluid", None)
        if live and fluid is not None and self.deformation is not None: fluid.set_footprints(self)

    def clear(self):
        self.times, self.marks = [], []
        self.raised = [False, False]
        if self.deformation is not None: self.deformation.update(EMPTY)

    def sole(self, side, D, P):
        """靴底のかかと・指の付け根・つま先。つま先を曲げている時も独立に追う。"""
        f, t = self.joints[side]
        sh = self.shape
        heel = P[f] + D[f,:,0]*sh.heel - D[f,:,2]*sh.ankle
        ball = P[t] - D[t,:,2]*sh.toe_z
        toe = ball + D[t,:,0]*(sh.tip-sh.ball)
        return np.array([heel, ball, toe])

    def land(self, time, sole, root, decks, contact=None):
        pts = sole @ root[:3,:3].T + root[:3,3]
        xy = pts[[0,2],:2].mean(0)
        ground = self.world.ground
        # 地形そのものと、階段や敷石など立てる高さを別々に調べる。
        probe = np.vstack([pts[:,:2], xy])
        if contact is not None:
            z=contact
        elif getattr(self.deformation,"surface",None) is not None:
            # 少数の接地点は足元の子面だけで判定する。
            z=self.deformation.surface(*probe.T,force=not self.deformation.active)
        else:
            z=ground.surface(*probe.T)
        gap = pts[:,2] - z[:3]
        if not -.028 <= gap.min() <= .015: return
        if np.any(ground.walk_height(*probe.T,z) > z+.001): return
        for lake in self.world.lakes:
            if lake.q(*xy) < 1. and lake.level > z[3]: return
        for deck in decks:
            pose = tracks.sample(deck.obj, time)
            if any(z[3]-.001 <= h <= z[3]+platforms.STEP for h in deck.levels(xy, pose)): return
        dx, dy = pts[2,:2] - pts[0,:2]
        sh = self.shape
        self.times.append(time)
        self.marks.append((*xy, math.atan2(dx,dy), (sh.tip-sh.heel)*self.scale, 2*sh.half*self.scale, self.depth))
        if self.live and len(self.times) > LIMIT:
            self.times.pop(0)
            self.marks.pop(0)

    def advance(self, game, D, P):
        """操作中は120Hzの固定刻み。両足の上げ下げを別々に検出する。"""
        self._detect(game,D,P)
        if self.deformation is not None: self.deformation.update(self.at(game.time))

    def _detect(self, game, D, P):
        rider = game.rider
        if rider and (rider.airborne or rider.deck is not None):
            self.raised = [rider.airborne, rider.airborne]
            return
        fit = getattr(game,"sole_fit",None)
        for side in range(2):
            if getattr(fit,"supports",(None,None))[side] is not None:
                self.raised[side] = False
                continue
            sole = self.sole(side, D, P)
            h = sole[:,2].min()*self.scale
            if h > .030:
                self.raised[side] = True
            elif self.raised[side] and h < .012 and (fit is None or fit.pins[side] is not None):     # 振り出す足も床すれすれを通るので、足が床に着いてから付ける
                self.raised[side] = False
                self.land(game.time, sole, game.actor_transform() @ game.st.root, rider.decks if rider else ())

    def at(self, time):
        """(N,8) float32。最後の2成分は接地後の経過秒・残存率。"""
        end = bisect_right(self.times, time)
        start = max(end-LIMIT, bisect_right(self.times, time-self.life))
        if start == end: return EMPTY
        out = np.empty((end-start,8),np.float32)
        out[:,:6] = self.marks[start:end]
        age = time - np.asarray(self.times[start:end])
        out[:,6] = age
        fade = np.clip((1-age/self.life)*3,0,1)
        out[:,7] = fade*fade*(3-2*fade)
        return out

    def draw(self, renderer, time):
        """時刻順と逆順のどちらでも同じ地面を描く。流体側も同じ接地履歴から再生する。"""
        prints = self.at(time)
        if self.deformation is not None:
            self.deformation.update(prints)
            self.deformation.upload(renderer)
        fluid = getattr(self.world, "fluid", None)
        if fluid is not None and self.deformation is not None: fluid.set_footprints(self)
        renderer.footprints(prints)


def snowy(stage):
    """積もる雪に足跡を残す作品か（climate.json に雪があり、人物がいる）"""
    climate = getattr(stage, "climate", None)
    return climate is not None and climate.snowy and stage.world is not None and stage.base is not None


class Trail(Steps):
    """積もった雪に残る足跡（world/snowprint.py）。踏んだ場所と時刻だけを持ち、深さは天候の側が時刻から求める。

    位置は立っている面（敷石・石段を含む）の高さ。動く足場・池・跳んでいる間は残さない。
    """
    KEEP = 160                                              # 同時に見せる歩数

    def __init__(self, stage, live=False):
        self.world, self.scale, self.live, self.deformation = stage.world, stage.scale, live, None
        self.shape = of(stage.rig)
        self.joints = [[stage.rig.i[f"{n}.{sd}"] for n in ("Foot", "Toes")] for sd in "LR"]
        self.decks = [platforms.Deck(o, {p.name: p for p in self.world.parts}) for o in self.world.objects if o.get("platform")] if not live else []
        self.clear()

    def clear(self):
        self.times, self.marks, self.raised, self.begun = [], [], [False, False], False

    def land(self, time, sole, root, decks, contact=None):
        pts = sole @ root[:3, :3].T + root[:3, 3]
        xy = pts[[0, 2], :2].mean(0)
        z = np.asarray(self.world.height(*np.vstack([pts[:, :2], xy]).T), float)
        if not -.028 <= (pts[:, 2] - z[:3]).min() <= .015: return
        if any(lake.q(*xy) < 1. and lake.level > z[3] for lake in self.world.lakes): return
        if any(z[3] - .001 <= h <= z[3] + platforms.STEP for deck in decks for h in deck.levels(xy, tracks.sample(deck.obj, time))): return
        dx, dy = pts[2, :2] - pts[0, :2]
        self.times.append(float(time))
        self.marks.append(tuple(round(float(v), 5) for v in (*xy, z[3], math.atan2(dx, dy), (self.shape.tip - self.shape.heel) * self.scale, 2 * self.shape.half * self.scale)))
        if self.live and len(self.times) > self.KEEP:
            self.times.pop(0)
            self.marks.pop(0)

    def _detect(self, game, D, P):
        if not self.begun:                                  # 始めに立っている足も、雪を踏んでいる
            self.begun = True
            if not (game.rider and (game.rider.airborne or game.rider.deck is not None)):
                for side in range(2):
                    self.land(game.time, self.sole(side, D, P), game.actor_transform() @ game.st.root, game.rider.decks if game.rider else ())
        super()._detect(game, D, P)

    def at(self, time):
        """その時刻までの [(踏んだ秒, 足跡)]。古い順"""
        end = bisect_right(self.times, time + 1e-9)
        start = max(0, end - self.KEEP)
        return list(zip(self.times[start:end], self.marks[start:end]))


def trail(stage, plan, touch, sample_index, cuts):
    """動画の足跡。足が着いた瞬間と、カットの始めに着いている足を拾う"""
    out = Trail(stage)
    contacts = np.stack([np.asarray(touch[k], bool)[sample_index] for k in "LR"], axis=1)
    begin = contacts.copy()
    begin[1:] &= ~contacts[:-1]
    for start, _ in cuts: begin[start] = contacts[start]
    for f, side in np.argwhere(begin):
        out.land(f / plan.fps, out.sole(side, plan.D[:, f], plan.P[:, f]), plan.root[f], out.decks)
    return out


def timeline(stage, plan, touch, sample_index, cuts):
    """再生速度補正後のコマで、カットの中の離地→接地だけを拾う。"""
    steps = Steps(stage)
    contacts = np.stack([np.asarray(touch[k], bool)[sample_index] for k in "LR"], axis=1)
    begin = contacts.copy()
    begin[1:] &= ~contacts[:-1]
    for start, _ in cuts: begin[start] = False
    # 動画では着地候補をまとめて送り、動く足場と池だけ各時刻で判定する。
    events=[(f,steps.sole(side,plan.D[:,f],plan.P[:,f])) for f,side in np.argwhere(begin)]
    heights=[None]*len(events)
    if events and hasattr(steps.deformation,"surface"):
        p=np.stack([sole@plan.root[f][:3,:3].T+plan.root[f][:3,3] for f,sole in events])
        xy=np.concatenate([p[:,:,:2],p[:,[0,2],:2].mean(1,keepdims=True)],axis=1)
        heights=steps.deformation.surface(xy[:,:,0],xy[:,:,1],force=True)
    for (f,sole),z in zip(events,heights):
        steps.land(f/plan.fps,sole,plan.root[f],steps.decks,z)
    return steps
