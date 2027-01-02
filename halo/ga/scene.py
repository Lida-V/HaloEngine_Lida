"""Opt-in play interactions. All world coordinates are in metres."""
import math
import numpy as np
from .story import flags


def check(config, error):
    fields = {"rooms": {"bounds", "hide"}, "hinges": {"part", "pivot", "axis", "degrees", "when"},
              "focus": {"at", "radius", "distance"}, "beacons": {"at", "radius", "sound"}}
    def number(v):
        return type(v) in (int, float) and -1e6 < v < 1e6
    def vector(v, n):
        return isinstance(v, list) and len(v) == n and all(map(number, v))
    def name(v):
        return isinstance(v, str) and bool(v.strip())
    if not isinstance(config, dict) or set(config) - fields.keys() - {"span","paint"}:
        raise error("game.scene: rooms, hinges, focus, beacons, span, paint")
    if "paint" in config:
        p = config["paint"]
        if (not isinstance(p,dict) or set(p) != {"cell","layers"} or not number(p["cell"])
                or not 0 < p["cell"] <= 600 or not isinstance(p["layers"],list)
                or not p["layers"] or not isinstance(p["layers"][0],list) or not p["layers"][0]
                or any(not isinstance(row,list) or len(row)!=len(p["layers"][0])
                        or any(type(k) is not int or k not in range(4) for k in row)
                        for row in p["layers"])):
            raise error("game.scene.paint: cell, layers (0–3)")
    if "span" in config and not (number(config["span"]) and .22 <= config["span"] <= 4):
        raise error("game.scene.span: 0.22–4 m")
    for group, keys in fields.items():
        rows = config.get(group, [])
        if not isinstance(rows, list):
            raise error(f"game.scene.{group}: 配列が必要です")
        for i, q in enumerate(rows):
            at = f"game.scene.{group}[{i}]"
            if not isinstance(q, dict) or set(q) != keys:
                raise error(f"{at}: {sorted(keys)}")
            if group == "rooms":
                b = q["bounds"]
                if not (vector(b, 4) and b[0]<b[2] and b[1]<b[3] and isinstance(q["hide"], list)
                        and q["hide"] and all(map(name,q["hide"]))):
                    raise error(at)
            elif group == "hinges":
                if not (name(q["part"]) and vector(q["pivot"], 3) and vector(q["axis"], 3)
                        and math.hypot(*q["axis"]) > 1e-8 and number(q["degrees"])
                        and abs(q["degrees"]) <= 180 and flags(q["when"]) and q["when"]):
                    raise error(at)
            elif not (vector(q["at"], 3) and number(q["radius"]) and q["radius"] > 0):
                raise error(at)
            elif group == "focus" and not (number(q["distance"]) and q["distance"] >= .1):
                raise error(at)
            elif group == "beacons" and not name(q["sound"]):
                raise error(at)
    parts = [q["part"] for q in config.get("hinges", [])]
    if len(parts) != len(set(parts)):
        raise error("game.scene.hinges: 同じ部品が重複しています")
    return config


def hidden(scene, pos):
    x,y = pos
    return {name for q in scene.get("rooms", ()) for a,b,c,d in [q["bounds"]]
            if a <= x < c and b <= y < d for name in q["hide"]}


def rotate(vertices, q):
    from scipy.spatial.transform import Rotation
    a = np.array(q["axis"], float)
    rot = Rotation.from_rotvec(a * (math.radians(q["degrees"]) / np.linalg.norm(a)))
    return rot.apply(vertices - q["pivot"]) + q["pivot"]


def focus(scene, pos):
    here = ((math.dist(pos, q["at"][:2]), q) for q in scene.get("focus", ()))
    return min((q for d,q in here if d <= q["radius"]),
               key=lambda q: math.dist(pos,q["at"][:2]), default=None)


def pulse(q, pos, yaw):
    dx, dy = q["at"][0]-pos[0], q["at"][1]-pos[1]
    d = math.hypot(dx,dy)
    if d >= q["radius"]:
        return None
    f = d / q["radius"]
    angle = math.radians(yaw)
    return .12 + 1.08*f, 1-f, (dx*math.cos(angle)+dy*math.sin(angle))/max(d, .001)


class Interaction:
    def __init__(self, config, parts):
        self.config = config
        self.parts = {p.name:p for p in parts}
        missing = ({n for q in config.get("rooms", ()) for n in q["hide"]}
                   | {q["part"] for q in config.get("hinges", ())}) - self.parts.keys()
        if missing:
            raise ValueError(f"game.scene: 部品がありません {sorted(missing)}")
        self.radius = .22
        self.target = None
        self.zoom = 1.
        self.rotated = {}

    def step(self, play, dt, folded, observe):
        self.target = focus(self.config, play.pos) if observe else None
        if not self.target:
            self.zoom = 1.
        target = .22 if folded else self.config.get("span", .22)
        state = play.rules.scene_state
        before = state.get("radius", .22)
        self.radius = target if abs(target-before) <= dt*4 else before + math.copysign(dt*4,target-before)
        state["radius"] = self.radius
        timers = state.setdefault("sounds", {})
        for i,q in enumerate(self.config.get("beacons", ())):
            key = str(i)
            sound = pulse(q, play.pos, play.cam["yaw"])
            if sound is None:
                timers.pop(key, None)
            elif timers.get(key,0) > dt:
                timers[key] -= dt
            else:
                period,gain,pan = sound
                if q["sound"] not in play.bank.id:
                    raise ValueError(f"game.scene.beacons: {q['sound']}")
                play.bank.play(q["sound"],gain,pan,t=play.time)
                timers[key] = period

    def draw(self, play):
        from .story import available
        renderer = play.st.R
        for q in self.config.get("hinges", ()):
            p = self.parts[q["part"]]
            if available(q, play.rules.variables, {}):
                if p.name not in self.rotated:
                    self.rotated[p.name] = rotate(p.V, q)
                renderer.add(p, V=self.rotated[p.name])
            else:
                renderer.add(p, V=p.V)
        return hidden(self.config, play.pos)
