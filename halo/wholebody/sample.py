# Copyright (c) 2027 Lida
"""動きの入力例。評価する人形・時間・速さは呼び出し側で選べる。"""
from types import SimpleNamespace

import numpy as np

from ..core.coords import root_matrix
from ..move import act, shape

SPANS = {"balance": (0.,2.5), "pirouette": (0.,3.2), "front": (18.94, 1.1), "step": (19.8, 1.4), "punch": (30.7, 1.2), "kick": (23.7, 1.6), "idle": (0., 1.5),
         "jump": (0., 2.), "turn": (0., 3.), "wave": (0., 1.5), "bow": (0., 1.5)}


def sample(base, scale, action, fps=30, seconds=None):
    rig = base.rig
    rig.shape = shape.measure(rig, base)
    start, duration = SPANS.get(action, (0., 1.2))
    count = round((duration if seconds is None else seconds)*fps)
    if count<5:
        raise ValueError("5コマ以上の区間が必要です")
    times = start+np.arange(count)/fps
    if action in ("balance","pirouette"):
        from . import ballet
        return getattr(ballet,action)(rig,scale,times,fps)
    if action in ("front","step","punch","kick"):
        from ..dance import form
        g,p,_,on,_ = form.generate(rig,dict(type="dance",form="天翼演武"),times,fps,scale)
    else:
        motion = dict(type="idle" if action in ("wave","bow") else action)
        g,p,_,on,_ = act.generate(rig,motion,times,fps,scale)
    D,P = rig.fk(g,p)
    if action in ("wave","bow"):
        from ..motion_studio import direct
        from ..production.motion_request import _actions
        shots = [dict(seconds=count/fps,motion=motion)]
        plan = SimpleNamespace(shots=shots, fps=fps, F=count, report={}, touch=on, props=[None],
                               root=np.tile(root_matrix(scale),(count,1,1)))
        role = direct.Role(SimpleNamespace(rig=rig,scale=scale,world=None),plan,"main",True)
        options,actions = (dict(wave="right"),dict(right=True)) if action=="wave" else (dict(bow=True),dict(bow=True))
        edits = direct.normalize(_actions(options,actions,0,count-1),[(0,count)],fps,rig.i)
        state = (D,P,{})
        for edit in edits:
            state,_,_ = role.apply(edit,state)
        D,P,_ = state
    return D,P,on
