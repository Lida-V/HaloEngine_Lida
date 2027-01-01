# Copyright (c) 2026 Lida
"""HM09・11。操作後の足裏と膝、胸郭から見た肩甲骨を読み取る。"""
import numpy as np
from . import contact
from .decks import Floors
from .gait_blade import Blades


class Monitor:
    def __init__(self,game):
        st = game.st
        self.blades = Blades(st.rig)
        self.surfaces,self.groups = contact.samples(st)
        self.floors = Floors(st.world)
        self.reset()

    def reset(self):
        self.previous = {}
        self.pins = {}
        self.time = None

    def sample(self,game):
        """復帰、飛び越し、逆再生では reset してから読む。床に近い点を支持指定と区別する。"""
        if self.time is not None and self.time>=game.time:
            self.reset()
        v = self.blades.live(game)
        st = game.st
        m = st.rig.matrices(game.D,game.P,0,game.actor_transform()@st.root)
        weights = dict(game.weights)
        from ..move.tools import knee_angles,knee_keys
        for k,x in knee_keys(knee_angles(st.rig,game.D)).items():
            if k in st.base.face.keys:
                weights[k] = max(weights.get(k,0.),float(x[0]))
        for k,x in st.base.drive(game.D).items():
            weights[k] = weights.get(k,0.)+float(np.ravel(x)[0])
        vertices = [sf.vertices(m,weights) for sf in self.surfaces]
        seq = {}
        for sd,parts in self.groups.items():
            if not parts:
                continue
            xyz = np.concatenate([vertices[j][ids] for j,ids in parts])
            _,hit,state = contact.track(self.floors,xyz,game.time,True,self.previous.get(sd))
            near = abs(hit["gap_mm"])<=contact.LIMIT_MM
            self.previous[sd] = state if near else None
            pin = game.sole_fit.pins["LR".index(sd)]
            anchor = None
            if pin and near and (pin.deck.key if pin.deck else None)==hit["platform"]:
                anchor = (hit["platform"],int(pin.point),*map(float,pin.xy))
            fixed = anchor is not None and anchor==self.pins.get(sd)
            self.pins[sd] = anchor
            hip,knee,foot = (game.P[st.rig.i[key+"."+sd],0] for key in ("UpperLeg","LowerLeg","Foot"))
            a,b = knee-hip,foot-knee
            seq[sd] = dict(gap_mm=hit["gap_mm"],platform=hit["platform"],near=near,
                           pinned=anchor is not None,pinned_step_mm=hit["step_mm"] if fixed else None,
                           step_mm=hit["step_mm"] if near else None,
                           knee_deg=float(np.degrees(np.arctan2(np.linalg.norm(np.cross(a,b)),a@b))))
        self.time = game.time
        return dict(time=game.time,speed=game.speed,scapula=v,feet=seq)
