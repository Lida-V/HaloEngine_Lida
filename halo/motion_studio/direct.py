# Copyright (c) 2026 Lida
"""MP27。解き終えた動きへ重ねる直接編集。画面と CLI は同じ記録・同じ計算を使う。

編集の記録（設計 JSON の edits に並べる。上から順に重ねる）:
    id       名前（省略時は e1, e2 …）
    role     役。省略・null は主役
    part     Hand.L Hand.R Foot.L Foot.R Pelvis gaze、関節の骨の名前、または指（Thumb・Index・Middle・Ring・Little に .L か .R）
    method   goal（手先・足先・腰・視線の目標点から解く）/ joint（関節を直接回す）/ finger（指を1本ずつ曲げる・開く）
    frame    直すコマ（出力の通し番号、0始まり）
    range    [始まり, 終わり]。この外は1コマも変えない
    hold     [始まり, 終わり]。編集が100%効く区間。range との間がつなぎ
    space    goal の座標系。world（m）/ chest（胸の関節から見た m。前・左・上）
             joint では parent（親の骨の軸）/ world（前・左・上の軸）
    follow   shift（元の軌道からのずれを足す）/ stay（目標点に留める）
    goal     [x, y, z] m。frame での目標
    turn     [前, 左, 上] の軸まわりの度。joint では回す量、goal では手先・腰の向きへ足す量
    bend     finger で足す曲げの度 [根元, 第2関節, 第1関節]。負で伸ばす
    spread   finger で足す開きの度
    wrist    follow（手首の曲がりを保ち、前腕に付いて行く。既定）/ keep（手の向きを世界で保つ）
    swivel   ひじ・ひざを、付け根と先を結ぶ線のまわりに回す度
    lean     true なら、届かない分だけ上体を倒す（手だけ）
    head     視線の移動を頭が受け持つ割合 0〜1
    keep     元の位置に固定する部位。支持足と、物を握っている手は自動で固定する
    constraint   カット先頭の世界位置で固定（lock）または手の最高点（highest）。goal 方式専用
    basis    作った時の総コマ数と fps。違う長さの動きへ当てるのを防ぐ
"""
from copy import copy, deepcopy
import json
import math

import numpy as np

from .. import film
from ..core.coords import m_to_mm, mm_to_m
from ..move.tools import between, exp, log, mv, ss5, unit, X, Z
from . import fingers

TIPS = {"Hand.L": "左手", "Hand.R": "右手", "Foot.L": "左足", "Foot.R": "右足"}
JOINTS = {"Spine": "背骨", "Chest": "胸の下", "UpperChest": "胸", "Neck": "首", "Head": "頭", "Pelvis": "腰",
          **{f"{k}.{s}": n+j for s, n in (("L", "左"), ("R", "右")) for k, j in
             (("Shoulder", "肩"), ("UpperArm", "上腕"), ("Forearm", "前腕"), ("Hand", "手首"),
              ("UpperLeg", "もも"), ("LowerLeg", "すね"), ("Foot", "足首"), ("Toes", "つま先"))}}
LABEL = JOINTS | TIPS | {"gaze": "視線"} | fingers.PARTS
GOALS = (*TIPS, "Pelvis", "gaze")
FIELDS = {"id", "role", "part", "method", "frame", "range", "hold", "space", "follow", "goal", "turn",
          "bend", "spread", "swivel", "wrist", "lean", "head", "keep", "basis", "constraint"}
RAMP = 2             # つなぎに要る最短のコマ数
TOL = mm_to_m(.05)   # 目標と固定の許容
STEP_DEG = 28.       # 編集で1コマに増えてよい関節の回転
LEAN_DEG = 32.       # 上体を倒す合計の上限
SLIDE = mm_to_m(.5)  # 支持中の足に許す1コマの移動
LIFT = mm_to_m(1.)   # 支持中の足に許す上下
WRIST = 88.
FOLD = 152.


class Refused(ValueError):
    """両立しない編集。元の動きは変えない。where に編集・部位・コマ・理由が入る"""
    def __init__(self, reason, part=None, frame=None, edit=None, **data):
        self.where = dict(edit=edit, part=part, frame=None if frame is None else int(frame), reason=reason, **data)
        place = "　".join(x for x in (edit and f"編集 {edit}", LABEL.get(part, part),
                                      None if frame is None else f"{int(frame)} コマ") if x)
        super().__init__(f"{place}　{reason}" if place else reason)


def _vector(v, label, limit):
    if not isinstance(v, (list, tuple)) or len(v) != 3 or any(
            type(x) not in (int, float) or not math.isfinite(x) or abs(x) > limit for x in v):
        raise ValueError(f"{label} は {limit} 以内の3つの数で指定してください")
    return [float(x) for x in v]


def _number(v, lo, hi, label):
    if type(v) not in (int, float) or not math.isfinite(v) or not lo <= v <= hi:
        raise ValueError(f"{label} は {lo}〜{hi}")
    return float(v)


def _pair(v, label):
    if not isinstance(v, (list, tuple)) or len(v) != 2 or any(type(x) is not int for x in v) or v[0] > v[1]:
        raise ValueError(f"{label} は [始まり, 終わり] の整数コマです")
    return [int(x) for x in v]


def _basis(e, total, fps):
    basis = e.setdefault("basis", dict(frames=total, fps=fps))
    if basis != dict(frames=total, fps=fps):
        raise ValueError(f"この編集は {basis.get('frames')} コマ・{basis.get('fps')} fps の動きで作られました。"
                         f"今は {total} コマ・{fps} fps です。速度や尺を戻すか、編集を作り直してください")


def normalize(edits, cuts, fps, bones=None, roles=None):
    """書き方を確かめ、省いた値を埋める。解く前に分かる誤りはここで止める"""
    if not isinstance(edits, list) or not all(isinstance(e, dict) for e in edits):
        raise ValueError("edits は編集の一覧です")
    total = cuts[-1][0]+cuts[-1][1]
    out, seen = [], set()
    for n, raw in enumerate(edits, 1):
        if set(raw)-FIELDS:
            raise ValueError("編集の項目が不正です "+", ".join(sorted(set(raw)-FIELDS)))
        e = deepcopy(raw)
        name = e.setdefault("id", f"e{n}")
        if not isinstance(name, str) or not name or name in seen:
            raise ValueError(f"編集の id は重複しない名前です {name}")
        seen.add(name)
        try:
            part = e.get("part")
            method = e.setdefault("method", "goal")
            e.setdefault("role", None)
            if e["role"] is not None and (not isinstance(e["role"], str) or (roles is not None and e["role"] not in roles)):
                raise ValueError(f"役がありません {e['role']}")
            if part in fingers.PARTS and "method" not in raw:
                method = e["method"] = "finger"
            if method not in ("goal", "joint", "finger"):
                raise ValueError("method は goal・joint・finger")
            if part not in dict(goal=GOALS, joint=JOINTS, finger=fingers.PARTS)[method]:
                raise ValueError(f"{method} で直せる部位ではありません {part}")
            if part != "gaze" and bones is not None and any(b not in bones for b in (fingers.bones(part) if method == "finger" else [part])):
                raise ValueError(f"この体に骨がありません {part}")
            if method == "finger":
                if set(e)-{"id", "role", "part", "method", "frame", "range", "hold", "bend", "spread", "basis"}:
                    raise ValueError("指の編集で書けるのは bend と spread です "+", ".join(sorted(set(e)-{"id", "role", "part", "method", "frame", "range", "hold", "bend", "spread", "basis"})))
                e["bend"] = _vector(e.get("bend", [0., 0., 0.]), "bend", 150)
                e["spread"] = _number(e.get("spread", 0.), -60, 60, "spread")
            elif "bend" in e or "spread" in e:
                raise ValueError("bend と spread は指の編集だけで使えます")
            f = e.get("frame")
            if type(f) is not int or not 0 <= f < total:
                raise ValueError(f"frame は 0〜{total-1} の整数です")
            a, n0 = next((a, c) for a, c in cuts if a <= f < a+c)
            last = a+n0-1
            if "range" not in e:
                w = max(RAMP+1, round(.3*fps))
                e["range"] = [max(a, f-w), min(last, f+w)]
            e["range"] = lo, hi = _pair(e["range"], "range")
            e["hold"] = h0, h1 = _pair(e.get("hold", [f, f]), "hold")
            e["range"], e["hold"] = [lo, hi], [h0, h1]
            if not a <= lo <= h0 <= f <= h1 <= hi <= last:
                raise ValueError(f"区間は range の中に hold、その中に frame を置き、同じカット {a}〜{last} に収めてください")
            # カットの端では、つなぎなしで始める・終えることができる。
            if (h0-lo < RAMP and not lo == h0 == a) or (hi-h1 < RAMP and not hi == h1 == last):
                raise ValueError(f"前後のつなぎに {RAMP} コマ以上必要です。カットの端まで効かせるときは range と hold の端をそろえます")
            if "constraint" in e:
                from .constraints import validate
                validate(e, a, last)
                _basis(e, total, fps)
                out.append(e)
                continue
            if method == "finger":
                _basis(e, total, fps)
                out.append(e)
                continue
            space = e.setdefault("space", "world" if method == "goal" else "parent")
            if space not in (("world", "chest") if method == "goal" else ("parent", "world")):
                raise ValueError(f"座標系が不正です {space}")
            if e.setdefault("follow", "shift") not in ("shift", "stay"):
                raise ValueError("follow は shift か stay")
            if part == "gaze":
                e["follow"] = "stay"
            if space == "chest" and part not in ("Hand.L", "Hand.R"):
                raise ValueError("胸から見た座標は手だけで使えます")
            if method == "goal":
                if e.get("goal") is None and (part == "gaze" or not any((e.get("turn"), e.get("swivel")))):
                    raise ValueError("goal の目標点が必要です")
                if e.get("goal") is not None:
                    e["goal"] = _vector(e["goal"], "goal", 600)
            elif e.get("goal") is not None or "swivel" in e or "lean" in e or "head" in e:
                raise ValueError("joint は turn の角度で指定します")
            if method == "joint" or e.get("turn") is not None:
                e["turn"] = _vector(e.get("turn"), "turn", 180)
            if part in ("Pelvis", "gaze") and ("swivel" in e or "lean" in e) or part == "gaze" and "turn" in e:
                raise ValueError("この部位に使えない指定があります")
            if part in ("Hand.L", "Hand.R") and method == "goal":
                if e.setdefault("wrist", "follow") not in ("follow", "keep"):
                    raise ValueError("wrist は follow か keep")
            elif "wrist" in e:
                raise ValueError("wrist は手の目標だけで使えます")
            if "swivel" in e:
                e["swivel"] = _number(e["swivel"], -180, 180, "swivel")
            if "lean" in e and (type(e["lean"]) is not bool or not part.startswith("Hand")):
                raise ValueError("lean は手の編集で true か false")
            if "head" in e:
                if part != "gaze":
                    raise ValueError("head は視線の編集だけで使えます")
                e["head"] = _number(e["head"], 0, 1, "head")
            keep = e.setdefault("keep", ["Foot.L", "Foot.R"] if part == "Pelvis" else [])
            if not isinstance(keep, list) or any(k not in TIPS for k in keep) or part in keep:
                raise ValueError("keep は動かす部位以外の Hand.L Hand.R Foot.L Foot.R")
            _basis(e, total, fps)
        except ValueError as err:
            raise ValueError(f"編集 {name}　{err}") from None
        out.append(e)
    return out


def weight(e, clock, cut):
    """編集の効き (F,)。時間演出で止まったコマは同じ値になり、静止が保たれる"""
    (a, b), (h0, h1) = e["range"], e["hold"]
    start, last = cut[0], cut[0]+cut[1]-1
    f = np.arange(a, b+1)
    x = clock[f]
    w = np.ones(len(f))
    for edge, full, open_ in ((a, h0, a == start), (b, h1, b == last)):
        if edge == full and open_:
            continue
        span = clock[full]-clock[edge]
        if abs(span) < 1e-6:
            raise Refused("時間が止まっている区間だけではつなげません。range を静止の外まで広げてください", e["part"], edge, e["id"])
        w = np.minimum(w, ss5(0, 1, (x-clock[edge])/span))
    out = np.zeros(len(clock))
    out[a:b+1] = w
    return out


class Bones:
    """骨の子孫と、列（骨, コマ）でまとめて回す計算"""
    def __init__(self, rig):
        self.rig = rig
        self.i = rig.i
        self.under = {}
        for name, k in rig.i.items():
            if name in JOINTS or name.startswith(("Skirt", "Hair")) or name.split(".")[0].rstrip("123") in fingers.NAMES:
                own = {k}
                for j, p in enumerate(rig.p):
                    if p in own:
                        own.add(j)
                self.under[name] = np.array(sorted(own))

    def turn(self, D, P, name, Q):
        ids = self.under[name]
        c = P[self.i[name]].copy()
        P[ids] = c+np.einsum("fij,bfj->bfi", Q, P[ids]-c)
        D[ids] = Q@D[ids]

    def shift(self, P, name, v):
        P[self.under[name]] += v

    def limb(self, tip):
        side = tip[-2:]
        return ("UpperArm"+side, "Forearm"+side) if tip.startswith("Hand") else ("UpperLeg"+side, "LowerLeg"+side)

    def bend(self, D, P, tip):
        """ひじ・ひざの曲げ（度）。反対向きは負"""
        u, k = (self.i[n] for n in self.limb(tip))
        t = self.i[tip]
        a, b = P[k]-P[u], P[t]-P[k]
        angle = np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), (a*b).sum(1)))
        # 休止の骨の軸で曲がる側を決める。脚は後ろへ、腕は前へ曲がる。
        want = mv(D[u], -X if tip.startswith("Foot") else X)
        sign = np.where((unit(b)*want).sum(1) < (unit(a)*want).sum(1)-1e-3, -1., 1.)
        return angle*sign

    @staticmethod
    def reach_limit(la, lb, span):
        """伸び切りの直前まで使う。初めから伸び切っていたコマは、その長さまで許す。"""
        return np.maximum((la+lb)*.9998, np.minimum(span, la+lb-1e-9))

    def reach(self, D, P, tip, goal, orient, spin=None):
        """2本の骨で先端を goal へ置く。曲げる面は保ち、最小の回転で動かす。戻り値は届かない長さ (F,)"""
        upper, lower = self.limb(tip)
        u, k, t = (self.i[n] for n in (upper, lower, tip))
        A = P[u].copy()
        a, b = P[k]-A, P[t]-P[k]
        la, lb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
        v = goal-A
        L = np.linalg.norm(v, axis=1)
        far = self.reach_limit(la, lb, np.linalg.norm(a+b, axis=1))
        near = np.abs(la-lb)*1.02+1e-6
        c = np.clip(L, near, far)
        e = v/np.maximum(L, 1e-9)[:, None]
        src = unit(a+b)
        M = between(src, e)
        if spin is not None:
            M = exp(e*spin[:, None])@M
        a1 = mv(M, a)
        pole = a1-(a1*e).sum(1)[:, None]*e
        size = np.linalg.norm(pole, axis=1)
        flat = size < 1e-4*la
        if flat.any():
            # まっすぐな腕・脚は、休止の骨の軸から曲がる側を決める。
            rest = mv(M@D[u], -X if tip.startswith("Hand") else X)
            rest = rest-(rest*e).sum(1)[:, None]*e
            pole = np.where(flat[:, None], rest, pole)
        pole = unit(pole)
        x = (la*la-lb*lb+c*c)/(2*c)
        y = np.sqrt(np.maximum(la*la-x*x, 0))
        knee = e*x[:, None]+pole*y[:, None]
        end = e*c[:, None]
        hand0 = np.swapaxes(D[k], -1, -2)@D[t]
        self.turn(D, P, upper, between(a1, knee)@M)
        self.turn(D, P, lower, between(P[t]-P[k], end-knee))
        if orient is not None:
            axis = unit(P[t]-P[k])
            Q = orient@np.swapaxes(D[t], -1, -2)
            if tip.startswith("Hand"):
                # 手首だけに集まるひねりの半分を前腕で受ける。軸のまわりなので手の位置は動かない。
                extra = log(orient@np.swapaxes(D[k]@hand0, -1, -2))
                self.turn(D, P, lower, exp(axis*((extra*axis).sum(1)*.5)[:, None]))
                Q = orient@np.swapaxes(D[t], -1, -2)
            self.turn(D, P, tip, Q)
        return np.maximum(L-far, 0)+np.maximum(near-L, 0)


class Role:
    """1役の、編集前の姿勢と、守る条件"""
    def __init__(self, stage, plan, name, main, protect=(), task=False):
        from ..dance.pair import view
        stage = view(stage, plan)                       # MP31。背丈の違う相手は、その人の倍率で測る
        self.s, self.p, self.name, self.main = stage, plan, name, main
        self.sk = Bones(stage.rig)
        self.cuts = film.shot_frames(plan.shots, plan.fps)
        self.clock = film.clock(plan.shots, plan.fps)
        at = np.clip(np.rint(self.clock).astype(int), 0, plan.F-1)
        self.touch = {sd: np.asarray(plan.touch[sd], bool)[at] for sd in "LR"}
        self.protect = sorted(set(protect))
        root = plan.root
        self.R, self.o = root[:, :3, :3]/stage.scale, root[:, :3, 3]
        # 握っている区間。作業は触れてから離すまで、持ち物のあるカットは全部。
        self.held = {h: np.zeros(plan.F, bool) for h in ("Hand.L", "Hand.R")}
        g = plan.report.get("grasp") if task else None
        if g:
            e = g["events"]
            self.held["Hand."+g["side"]][e["触れる"]:e["離す"]+1] = True
        for h, on in plan.report.get("dance_pair", {}).get("held", {}).items():     # MP31。2人でつないだ手
            self.held[h] |= np.asarray(on, bool)
        for (a, n), prop in zip(self.cuts, plan.props):
            if prop is not None:
                for h in self.held.values():
                    h[a:a+n] = True

    def cut(self, f):
        return next(c for c in self.cuts if c[0] <= f < c[0]+c[1])

    def skel(self, fs, x):
        """世界 → 骨格"""
        return np.einsum("fji,fj->fi", self.R[fs], x-self.o[fs])/self.s.scale

    def world(self, fs, x):
        return np.einsum("fij,fj->fi", self.R[fs], x)*self.s.scale+self.o[fs]

    def tip(self, P, part, f):
        """f コマ目の部位の世界の位置。P は全コマ。指は先の節の付け根"""
        i = self.sk.i["Head" if part == "gaze" else fingers.bones(part)[-1] if part in fingers.PARTS else part]
        return self.world([f], P[i, [f]])[0]

    def goal(self, e, D, P, f):
        """編集の目標を世界の点で返す（画面の印と、CLI の確かめに使う）"""
        if e.get("goal") is None:
            return self.tip(P, e["part"], f)
        g = np.asarray(e["goal"], float)
        if e["space"] == "chest":
            i = self.sk.i["UpperChest"]
            g = self.world([f], (P[i, f]+D[i, f]@(g/self.s.scale))[None])[0]
        return g

    # ---- 1つの編集を解く ----
    def solve(self, e, state, fs, w, strict=True):
        """state: (D, P, 視線の項目)。fs のコマだけを解いて返す。strict=False は操作中の表示用で、届く所まで寄せる"""
        D0, P0, eye0 = state
        sk, scale, part = self.sk, self.s.scale, e["part"]
        fs = np.asarray(fs, int)
        D, P = D0[:, fs].copy(), P0[:, fs].copy()
        eye = {k: v[fs].copy() for k, v in eye0.items()}
        if "constraint" in e:
            from .constraints import solve
            short = solve(self, e, D0, P0, D, P, fs, strict)
            return D, P, eye, short
        old = D.copy(), P.copy()
        k, focus, short = w[fs], e["frame"], np.zeros(len(fs))
        turn = np.radians(e["turn"]) if e.get("turn") is not None else None
        if e["method"] == "finger":
            fingers.solve(sk, D, P, part, e["bend"], e["spread"], k)
            return D, P, eye, short
        if e["method"] == "joint":
            i = sk.i[part]
            if e["space"] == "world":
                axis = np.broadcast_to(turn, (len(fs), 3))
            else:
                axis = mv(D[sk.rig.p[i]], turn)
            sk.turn(D, P, part, exp(axis*k[:, None]))
        elif part == "gaze":
            short = self.look(e, D, P, eye, fs, k)
        else:
            i = sk.i[part]
            want = self.wanted(e, D0, P0, fs, k)
            spin = None if turn is None else exp(turn*k[:, None])
            if part == "Pelvis":
                sk.shift(P, part, want-P[i])
                if spin is not None:
                    sk.turn(D, P, part, spin)
            else:
                if e.get("lean"):
                    self.lean(e, D0, P0, D, P, k, w)
                orient = None if e.get("wrist") == "follow" else old[0][i]
                if part.startswith("Hand"):
                    self.shoulder(D, P, part, want)
                short = sk.reach(D, P, part, want, orient,
                                 np.radians(e["swivel"])*k if e.get("swivel") else None)
                if spin is not None:
                    sk.turn(D, P, part, spin)
        self.pin(e, D, P, old, fs, strict)
        if strict and short.max() > (TOL/scale if part != "gaze" else 1e-6):
            j = int(short.argmax())
            if part == "gaze":
                raise Refused(f"目と頭を合わせても {short[j]:.1f} 度足りません", part, fs[j], e["id"], short_deg=round(float(short[j]), 2))
            near = self.world([focus], P[sk.i[part], fs == focus])[0]      # frame で届く所
            raise Refused(f"目標に {m_to_mm(short[j]*scale):.1f} mm 届きません", part, fs[j], e["id"],
                          short_mm=round(m_to_mm(short[j]*scale), 2), nearest_m=near.round(4).tolist(),
                          hint="lean を true にする、腰を先に動かす、または目標を nearest_m へ近づける" if part.startswith("Hand") and not e.get("lean") else
                               "腰を先に動かすか、目標を nearest_m へ近づける")
        sk.rig.helpers(D, self.same(D, old[0]))
        self.follow(D, P)
        return D, P, eye, short

    def same(self, D, D0):
        """曲げの変わらない側の補助の骨は、元のまま残す"""
        keep = {}
        for sd in ("L", "R"):
            for h, a, b in (("KneeBend.", "UpperLeg.", "LowerLeg."), ("ElbowBend.", "UpperArm.", "Forearm.")):
                if h+sd in self.sk.i and all(np.array_equal(D[self.sk.i[n+sd]], D0[self.sk.i[n+sd]]) for n in (a, b)):
                    keep[h+sd] = None
        return keep

    def follow(self, D, P):
        """補助の骨の付け根を、回した親に合わせる"""
        rig = self.sk.rig
        for name in ("KneeBend.L", "KneeBend.R", "ElbowBend.L", "ElbowBend.R"):
            if name in rig.i:
                i, p = rig.i[name], rig.p[rig.i[name]]
                P[i] = P[p]+mv(D[p], rig.H[i]-rig.H[p])

    def shoulder(self, D, P, part, want):
        """腕の向きの変化に、鎖骨と肩甲骨の実測の式（girdle）を合わせる"""
        from ..move.girdle import turn
        sd = part[-1]
        name = "Shoulder."+sd
        if name not in self.sk.under:
            return
        c, u = self.sk.i["UpperChest"], self.sk.i["UpperArm."+sd]
        inv = np.swapaxes(D[c], -1, -2)
        sg = 1 if sd == "L" else -1
        a, b = (mv(inv, unit(v-P[u])) for v in (P[self.sk.i[part]], want))
        delta = turn(b, sg)@np.swapaxes(turn(a, sg), -1, -2)
        self.sk.turn(D, P, name, D[c]@delta@inv)

    def wanted(self, e, D0, P0, fs, k):
        """各コマで先端を置く位置（骨格の座標）"""
        part, focus, scale = e["part"], e["frame"], self.s.scale
        want = P0[self.sk.i[part], fs].copy()
        if e.get("goal") is None:
            return want
        c = self.sk.i["UpperChest"]
        if e["follow"] == "shift":
            v = self.skel([focus], self.goal(e, D0, P0, focus)[None])[0]-P0[self.sk.i[part], focus]
            if e["space"] == "chest":
                v = mv(D0[c, fs]@D0[c, focus].T, v)
            return want+v*k[:, None]
        if e["space"] == "chest":
            at = P0[c, fs]+mv(D0[c, fs], np.asarray(e["goal"])/scale)
        else:
            at = self.skel(fs, np.broadcast_to(np.asarray(e["goal"], float), (len(fs), 3)))
        return want+(at-want)*k[:, None]

    def lean(self, e, D0, P0, D, P, k, w):
        """区間の全コマで肩から目標までが腕の長さに収まる、いちばん小さい角度だけ上体を倒す。頭の向きは保つ。
        1コマだけを解く操作中も、区間全体から同じ角度を決める"""
        sk = self.sk
        i, u, lower = (sk.i[n] for n in (e["part"], *sk.limb(e["part"])))
        chain = [n for n in ("Spine", "Chest", "UpperChest") if n in sk.under]
        fs = np.flatnonzero(w)
        kk, goal = w[fs], self.wanted(e, D0, P0, fs, w[fs])
        size = .985*(np.linalg.norm(P0[lower, fs]-P0[u, fs], axis=1)+np.linalg.norm(P0[i, fs]-P0[lower, fs], axis=1))
        start = np.stack([P0[sk.i[n], fs] for n in chain]+[P0[u, fs]])
        # 初めから伸び切っていたコマは、その長さまでを目安にする。
        size = np.maximum(size, np.linalg.norm(P0[i, fs]-start[-1], axis=1))
        j = int((np.linalg.norm(goal-start[-1], axis=1)-size).argmax())
        axis = np.cross(start[-1][j]-start[0][j], goal[j]-start[-1][j])
        if np.linalg.norm(axis) < 1e-9:
            return
        axis = unit(axis)

        def far(angle):
            q = start.copy()
            Q = exp(axis*(angle/len(chain)*kk)[:, None])
            for n in range(len(chain)):
                q[n+1:] = q[n]+np.einsum("fij,bfj->bfi", Q, q[n+1:]-q[n])
            return (np.linalg.norm(goal-q[-1], axis=1)-size).max()
        lo, hi = 0., np.radians(LEAN_DEG)
        if far(0.) <= 1e-9:
            return
        if far(hi) > 0:
            lo = hi       # 上限まで倒し、残りは腕で判定する
        else:
            for _ in range(30):
                mid = (lo+hi)/2
                lo, hi = (mid, hi) if far(mid) > 0 else (lo, mid)
            lo = hi
        head = sk.i["Head"]
        face = D[head].copy()
        for n in chain:
            sk.turn(D, P, n, exp(axis*(lo/len(chain))*k[:, None]))
        Q = face@np.swapaxes(D[head], -1, -2)
        sk.turn(D, P, "Neck", exp(log(Q)*.5))
        sk.turn(D, P, "Head", face@np.swapaxes(D[head], -1, -2))

    def look(self, e, D, P, eye, fs, k):
        """目標点へ、頭と目を割り振る。項目の混ぜ方は film の視線と同じ"""
        s = self.s
        limit = film.dims.strength(s.marks)
        at = np.broadcast_to(np.asarray(e["goal"], float), (len(fs), 3))
        root = self.p.root[fs]
        yaw, pitch = film.angles(s.rig, D, P, root, at, s.marks.eyes)
        share = e.get("head", .5)
        def split(v, lim, lo, hi):
            return np.clip(np.sign(v)*np.maximum(np.abs(v)*share, np.abs(v)-lim*.75), lo, hi)
        hy, hp = split(yaw, limit.eye_yaw, -65, 65), split(pitch, limit.eye_pitch, -32, 28)
        D2, P2 = film.turn_head(s.rig, D, P, hy, hp)
        y, p = film.angles(s.rig, D2, P2, root, at, s.marks.eyes)
        over = np.maximum(np.maximum(np.abs(y)-limit.eye_yaw, np.abs(p)-limit.eye_pitch), 0)
        full = film.face.look_keys(np.clip(y, -limit.eye_yaw, limit.eye_yaw), np.clip(p, -limit.eye_pitch, limit.eye_pitch), s.marks)
        for name, v in full.items():
            v = np.clip(v, 0, 1)
            eye[name] = eye.get(name, np.zeros(len(fs)))*(1-k)+v*k
        D3, P3 = film.turn_head(s.rig, D, P, hy*k, hp*k)
        D[:], P[:] = D3, P3
        return np.where(k > .999, over, 0.)

    def pin(self, e, D, P, old, fs, strict):
        """固定する手足を元の位置と向きへ戻す。支持足と握っている手は、指定が無くても守る"""
        sk, scale, part = self.sk, self.s.scale, e["part"]
        for tip in TIPS:
            if tip == part and e["method"] == "goal":
                continue
            i = sk.i[tip]
            off = np.linalg.norm(P[i]-old[1][i], axis=1).max()
            turned = np.abs(D[i]-old[0][i]).max()
            if off < 1e-12 and turned < 1e-12:
                continue
            explicit = tip in e["keep"]
            auto = (self.held[tip][fs] if tip.startswith("Hand") else self.touch[tip[-1]][fs]).any()
            if not (explicit or auto):
                continue
            own = part in (tip, *sk.limb(tip))        # その手足の関節を直接回したときは戻せない
            if own:
                if explicit and strict:
                    raise Refused("固定した手足の関節は回せません", part, e["frame"], e["id"], keep=tip)
                continue                              # 支持・握りは guard が位置のずれで判定する
            short = sk.reach(D, P, tip, old[1][i], old[0][i])
            if strict and short.max() > TOL/scale:
                j = int(short.argmax())
                why = "固定した" if explicit else "物を握っている" if tip.startswith("Hand") else "支持している"
                raise Refused(f"{why}{LABEL[tip]}に {m_to_mm(short[j]*scale):.1f} mm 届かなくなります", tip, fs[j], e["id"],
                              short_mm=round(m_to_mm(short[j]*scale), 2), hint="動かす量を減らすか、向きを変える")
            # 丸めの誤差を残さず、先の骨まで元の値に戻す。
            ids = sk.under[tip]
            good = short <= TOL/scale
            P[np.ix_(ids, good)] = old[1][np.ix_(ids, good)]
            D[np.ix_(ids, good)] = old[0][np.ix_(ids, good)]

    # ---- 全区間の判定 ----
    def apply(self, e, state):
        """1つの編集を全区間へ当てる。両立しなければ Refused。元の配列は書き換えない"""
        w = weight(e, self.clock, self.cut(e["frame"]))
        fs = np.flatnonzero(w)
        for f in self.protect:
            if w[f]:
                raise Refused("保護したコマです。range を保護コマの外へ縮めてください", e["part"], f, e["id"])
        hand = "Hand."+e["part"][-1] if e["method"] == "finger" else e["part"]
        if e["method"] in ("goal", "finger") and hand in self.held:
            hit = fs[self.held[hand][fs]]
            if len(hit):
                raise Refused(("2人で手をつないでいる" if "dance_pair" in self.p.report else "物を握っている")+"区間の手は動かせません", e["part"], hit[0], e["id"], frames=[int(hit[0]), int(hit[-1])],
                              hint="握りの前後だけに range を縮めるか、作業の置き先・時刻を変える")
        D1, P1, eye, _ = self.solve(e, state, fs, w)
        D0, P0, eye0 = state
        self.guard(e, state, fs, D1, P1)
        D, P = D0.copy(), P0.copy()
        D[:, fs], P[:, fs] = D1, P1
        keys = {}
        for k in eye:
            keys[k] = eye0[k].copy() if k in eye0 else np.zeros(self.p.F)
            keys[k][fs] = eye[k]
        return (D, P, keys), fs, self.measure(e, state, (D, P, keys), fs)

    def guard(self, e, state, fs, D, P):
        """支持足の滑り・握り・関節の向き・つなぎの急さ。悪くなった分だけを見る"""
        D0, P0, _ = state
        sk, scale, part = self.sk, self.s.scale, e["part"]
        if e["method"] == "finger":
            return self.guard_finger(e, state, fs, D, P)
        cut = self.cut(e["frame"])
        a, b = max(cut[0], fs[0]-1), min(cut[0]+cut[1], fs[-1]+2)
        for sd in "LR":
            tip = "Foot."+sd
            i = sk.i[tip]
            d = np.zeros((self.p.F, 3))
            d[fs] = mv(self.R[fs], P[i]-P0[i, fs])*scale
            tilt = np.zeros(self.p.F)
            tilt[fs] = np.degrees(np.linalg.norm(log(D[i]@np.swapaxes(D0[i, fs], -1, -2)), axis=1))
            on = self.touch[sd]
            if not np.any(on[fs]) or max(np.abs(d).max(), tilt.max()) < 1e-9:
                continue
            place = self.world(np.arange(self.p.F), P0[i])
            ground = np.zeros(self.p.F)
            for f in fs[on[fs]]:
                ground[f] = self.s.height(*(place[f]+d[f])[:2])-self.s.height(*place[f][:2]) if self.s.world else 0.
            lift = np.where(on, d[:, 2]-ground, 0.)
            f = int(np.abs(lift).argmax())
            if abs(lift[f]) > LIFT:
                raise Refused(f"支持中の足が {abs(m_to_mm(lift[f])):.1f} mm {'浮きます' if lift[f] > 0 else '沈みます'}",
                              tip, f, e["id"], hint="足が離れている区間だけに range を置く")
            pair = on[a:b-1] & on[a+1:b]
            slide = np.where(pair, np.linalg.norm(np.diff(d[a:b, :2], axis=0), axis=1), 0.)
            if len(slide) and slide.max() > SLIDE:
                f = a+int(slide.argmax())+1
                raise Refused(f"支持中の足が1コマで {m_to_mm(slide.max()):.1f} mm 滑ります", tip, f, e["id"],
                              hint="着いている間は hold を一定にし、つなぎを足が離れている間へ置く")
            f = int(np.where(on, tilt, 0).argmax())
            if on[f] and tilt[f] > 1.:
                raise Refused(f"支持中の足が {tilt[f]:.1f} 度傾きます", tip, f, e["id"])
        for tip, held in self.held.items():
            i, on = sk.i[tip], held[fs]
            if on.any():
                move = np.where(on, np.linalg.norm(P[i]-P0[i, fs], axis=1)*scale, 0)
                spin = np.where(on, np.abs(D[i]-D0[i, fs]).max((1, 2)), 0)
                if move.max() > TOL or spin.max() > 1e-4:
                    raise Refused(f"握っている手が {m_to_mm(move.max()):.1f} mm ずれます", tip, fs[int(max(move.argmax(), spin.argmax()))], e["id"])
        for tip in TIPS:
            new, old = sk.bend(D, P, tip), sk.bend(D0[:, fs], P0[:, fs], tip)
            name = "ひじ" if tip.startswith("Hand") else "ひざ"
            bad = (new < -4) & (new < old-1)
            if bad.any():
                j = int(np.argmin(np.where(bad, new, 0)))
                raise Refused(f"{name}が反対へ {-new[j]:.0f} 度曲がります", sk.limb(tip)[1], fs[j], e["id"])
            bad = (new > FOLD) & (new > old+1)
            if bad.any():
                j = int(np.argmax(np.where(bad, new, 0)))
                raise Refused(f"{name}を {new[j]:.0f} 度まで畳んでいます", sk.limb(tip)[1], fs[j], e["id"], hint="目標を体から離す")
            if tip.startswith("Hand"):
                k, i = sk.i[sk.limb(tip)[1]], sk.i[tip]
                axis = unit(sk.rig.H[i]-sk.rig.H[k])
                def wrist(D):
                    return np.degrees(np.arccos(np.clip((mv(D[k], axis)*mv(D[i], axis)).sum(1), -1, 1)))
                new, old = wrist(D), wrist(D0[:, fs])
                bad = (new > WRIST) & (new > old+1)
                if bad.any():
                    j = int(np.argmax(np.where(bad, new, 0)))
                    raise Refused(f"手首が {new[j]:.0f} 度折れます", tip, fs[j], e["id"], hint="turn で手の向きも変える")
        # つなぎ：親に対する回転の1コマの差が、元より急に増えていないか。
        from ..move.audit import angle, bones, local
        ids = [sk.i[n] for n in JOINTS if n in sk.i]
        full = D0[:, a:b].copy()
        full[:, fs-a] = D
        pos = P0[:, a:b].copy()
        pos[:, fs-a] = P
        q, r = local(sk.rig, full)[ids], local(sk.rig, D0[:, a:b])[ids]
        if q.shape[1] > 1:
            extra = angle(q[:, :-1], q[:, 1:])-angle(r[:, :-1], r[:, 1:])
            i, j = np.unravel_index(int(extra.argmax()), extra.shape)
            if extra[i, j] > STEP_DEG:
                name = [n for n in JOINTS if n in sk.i][i]
                raise Refused(f"前後のつなぎが急です（1コマで {extra[i, j]:.0f} 度増える）", name, a+j+1, e["id"], hint="range を広げる", steep=True)
            found = {(x["kind"], x["bone"], x["frame"]) for x in bones(sk.rig, D0[:, a:b], P0[:, a:b], int(a), scale)}
            for x in bones(sk.rig, full, pos, int(a), scale):
                if (x["kind"], x["bone"], x["frame"]) not in found:
                    raise Refused("1コマだけの跳びが出ます", x["bone"], x["frame"], e["id"], hint="range を広げる", event=x, steep=True)

    def guard_finger(self, e, state, fs, D, P):
        """指の可動範囲・指どうしの重なり・つなぎの急さ"""
        part, sk = e["part"], self.sk
        ids = np.unique(np.concatenate([sk.under[fingers.bones(f"{f}.{part[-1]}")[0]] for f in fingers.NAMES]+[[sk.i["Hand."+part[-1]]]]))
        whole = [np.zeros_like(D) for _ in range(1)]+[np.zeros_like(P)]
        whole[0][ids], whole[1][ids] = D[ids], P[ids]
        old = [state[0][:, fs], state[1][:, fs]]
        bad = fingers.check(sk.rig, part, whole, old, self.s.scale)
        if bad:
            raise Refused(bad[1], part, fs[bad[0]], e["id"], hint=bad[2])
        now, _ = fingers.angles(sk.rig, D, part)
        was, _ = fingers.angles(sk.rig, old[0], part)
        a, count = self.cut(e["frame"])
        edge = int(fs[0] > a), int(fs[-1] < a+count-1)      # カットの端では、前後につなぐ相手がない
        extra = np.abs(np.diff(np.pad(now-was, ((0, 0), edge)), axis=1))
        n, j = np.unravel_index(int(extra.argmax()), extra.shape) if extra.size else (0, 0)
        if extra.size and extra[n, j] > fingers.STEP_DEG:
            raise Refused(f"前後のつなぎが急です（1コマで {extra[n, j]:.0f} 度）", part, fs[min(j, len(fs)-1)], e["id"], hint="range を広げる", steep=True)

    def measure(self, e, before, after, fs):
        """直した量と、目標との差"""
        f, part = e["frame"], e["part"]
        bone = "Head" if part == "gaze" else fingers.bones(part)[-1] if part in fingers.PARTS else part
        i = self.sk.i[bone]
        move = np.linalg.norm(after[1][i, fs]-before[1][i, fs], axis=1)*self.s.scale
        out = dict(id=e["id"], role=self.name, part=part, frames=[int(fs[0]), int(fs[-1])], count=len(fs),
                   peak_mm=round(m_to_mm(move.max()), 3))
        spin = np.linalg.norm(log(after[0][i, fs]@np.swapaxes(before[0][i, fs], -1, -2)), axis=1)
        out["peak_deg"] = round(float(np.degrees(spin.max())), 2)
        x = np.concatenate([[0], move, [0]])
        out["blend_speed_m_s"] = round(float(np.abs(np.diff(x)).max()*self.p.fps), 3)
        if e["method"] == "finger":
            a, w = fingers.angles(self.sk.rig, after[0][:, [f]], part)
            out["bend_deg"], out["spread_deg"] = a[:, 0].round(1).tolist(), round(float(w[0]), 1)
            out["overlap_mm"] = round(float(fingers.overlap(self.sk.rig, after[0][:, [f]], after[1][:, [f]], part, self.s.scale)[0][0]), 1)
        if e["method"] == "goal" and part != "gaze" and e.get("goal") is not None:
            at = self.goal(e, before[0], before[1], f)
            now = self.tip(after[1], part, f)
            out["goal_error_mm"] = round(m_to_mm(np.linalg.norm(at-now)), 4)
        if part == "gaze":
            y, p = film.angles(self.s.rig, after[0][:, [f]], after[1][:, [f]], self.p.root[[f]], np.asarray([e["goal"]], float), self.s.marks.eyes)
            out["remaining_for_eyes_deg"] = [round(float(y[0]), 2), round(float(p[0]), 2)]
        return out


class Direct:
    """編集の並びを、役ごとに順番に重ねる。途中の状態を覚え、変わった所から解き直す"""
    def __init__(self, stage, plans, main, protect=()):
        self.s, self.plans, self.main = stage, dict(plans), main
        self.roles = {n: Role(stage, p, n, n == main, protect if n == main else (),
                              "grasp" in p.report and n == main) for n, p in plans.items()}
        first = plans[main]
        self.cuts, self.fps = film.shot_frames(first.shots, first.fps), first.fps
        self.eyes = tuple(film.face.look_keys(np.zeros(1), np.zeros(1), stage.marks))
        self.start = {n: (p.D, p.P, {k: np.broadcast_to(np.ravel(p.w[k]), (p.F,)).astype(float) for k in self.eyes if k in p.w})
                      for n, p in plans.items()}
        self.memo = {}

    def role(self, e):
        return self.roles[e.get("role") or self.main]

    def check(self, edits):
        return normalize(edits, self.cuts, self.fps, self.s.rig.i, self.roles)

    def states(self, edits):
        """→ ({役: 状態}, {役: 変えたコマ}, 編集ごとの測定)。編集前の配列は共有し、書き換えない"""
        now = {n: self.start[n] for n in self.roles}
        frames = {n: np.zeros(self.plans[n].F, bool) for n in self.roles}
        info, memo = [], {}
        for k, e in enumerate(edits):
            name = e.get("role") or self.main
            mine = [q for q in edits[:k+1] if (q.get("role") or self.main) == name]
            key = json.dumps(mine, sort_keys=True, ensure_ascii=False)
            hit = self.memo.get(key) or memo.get(key)
            if hit is None:
                hit = self.roles[name].apply(e, now[name])
            memo[key] = hit
            now[name] = hit[0]
            frames[name][hit[1]] = True
            info.append(hit[2])
        self.memo = memo
        return now, frames, info

    def pose(self, edits, trial, f):
        """操作中の1コマ。確定済みの edits の上へ trial を重ねる。→ (役, D, P, 視線, 足りない量, 理由)"""
        now, _, _ = self.states(edits)
        r = self.role(trial)
        w = weight(trial, r.clock, r.cut(trial["frame"]))
        if not w[f]:
            D, P, eye = now[r.name]
            return r.name, D[:, [f]], P[:, [f]], {k: v[[f]] for k, v in eye.items()}, 0.
        D, P, eye, short = r.solve(trial, now[r.name], [f], w, strict=False)
        return r.name, D, P, eye, float(short[0])
