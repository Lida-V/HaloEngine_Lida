# Copyright (c) 2026 Lida
"""操作画面（play）の合図と、保存・再開（VS06・VS08）。

合図　作品フォルダの play.cues.json。ファイルが無ければ何もしない。
{"events": {"get": [{"id": "光る", "t": 0.1, "seconds": 0.5,
                     "out": [{"to": "fx", "type": "sparkle"}, {"to": "expression", "joy": 1}, {"to": "sound", "kind": "win"}]}]}}
- 名前は play.fx.json と同じ出来事と、場面の始まりの start。t は起きてからの秒で、1/120 秒の刻みで進む。
- to は fx（窓で使える作画）、expression（表情）、sound（音）、vfx（立体の効果）。
- 同じ出来事がまた起きたら、前の合図を止めて始めからやり直す。やり直しと場面の切り替えでは全部止める。

保存　F2 で保存、F3 で最後の保存から再開。置き場は work/saves/ で、作品フォルダには書かない。
遊びのある作品は --control quest で動かしたときに使える。
"""
from __future__ import annotations

import base64
import copy
import dataclasses
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import threading
import unicodedata

import numpy as np

from . import film, game, play_fx
from .control import cues, saves
from .control.edits import digest
from .film import sakuga
from .world.footwork import Footwork, Step
from .world.platforms import Deck
from .world.sole_fit import Plant

ROOT = Path(__file__).resolve().parents[1]
EVENTS = (*play_fx.EVENTS, "start")
CUE = {"id", "t", "seconds", "order", "out"}
SWITCH, SAVE, LOAD = 112, 113, 114                       # F1・F2・F3


# ---- 合図 ----

def read(folder, sound=None, names=()):
    """設定を読んで検査する。→ {出来事: 合図の表}。無ければ None"""
    path = Path(folder) / "play.cues.json"
    if not path.is_file():
        return None
    raw = json.loads(path.read_text("utf-8-sig"))
    if not isinstance(raw, dict) or set(raw) != {"events"} or not isinstance(raw["events"], dict):
        raise ValueError("play.cues.json: events に、起きたことの名前ごとに書いてください")
    out = {}
    for name, rows in raw["events"].items():
        at = f"play.cues.json.events.{name}"
        if name not in EVENTS:
            raise ValueError(f"{at}: 使えるのは {', '.join(EVENTS)}")
        if not isinstance(rows, list) or not all(isinstance(q, dict) for q in rows):
            raise ValueError(f"{at}: 合図の配列が必要です")
        for i, q in enumerate(rows):
            extra = set(q) - CUE
            if extra:
                raise ValueError(f"{at}[{i}]: 窓では使えない項目 {', '.join(sorted(extra))}。使えるのは {', '.join(sorted(CUE))}")
        try:
            rows = cues.check([dict(q, clock="film") for q in rows], 1)
            for q in rows:
                for item in q["out"]:
                    _output({k: v for k, v in item.items() if k != "to"}, item["to"], folder, sound, names)
        except ValueError as e:
            raise ValueError(f"{at}: {e}") from e
        if rows:
            n = math.ceil(max(q["t"]+(q["seconds"] or 0) for q in rows)*120)+2
            out[name] = cues.compile(rows, np.arange(n), [(0, n)], 120)
    return out


def _output(q, kind, folder, sound, names):
    if kind == "fx":
        if not sakuga.check(q, "fx") or q["type"] not in play_fx.KINDS:
            raise ValueError(f"fx.type: 窓で使えるのは {', '.join(sorted(play_fx.KINDS))}")
        if {"scope", "who", "seconds"} & set(q):
            raise ValueError("fx: scope・who は窓で使えません。長さは合図の seconds に書いてください")
    elif kind == "expression":
        from .film.face import TABLE
        if not q or set(q) - set(TABLE) or not all(type(v) in (int, float) and 0 <= v <= 1 for v in q.values()):
            raise ValueError(f"expression: 表情の名前と0〜1の強さが必要です。使えるのは {', '.join(TABLE)}")
    elif kind == "sound":
        if sound is not None:
            # 音の設計がある作品は、sound.json の events と同じ書き方。検査も同じ所を通す。
            from .acoustics import load
            load(folder, design=dict(json.loads((Path(folder) / "sound.json").read_text("utf-8-sig")), events=[dict(q, t=0)]))
        elif set(q) - {"kind", "gain", "pan", "ratio"} or q.get("kind") not in names:
            raise ValueError(f"sound: kind は {', '.join(sorted(names))}。ほかに gain, pan, ratio")
        else:
            for key, low, high in (("gain", 0, 4), ("pan", -1, 1), ("ratio", .1, 8)):
                cues._number(q.get(key, 1 if key != "pan" else 0), f"sound.{key}", low, high)
    else:
        from .vfx import PRESETS, cues as check
        if {"crater", "demolition", "t"} & set(q):
            raise ValueError("vfx: crater・demolition・t は合図では使えません")
        check([q])
        if q["source"] not in PRESETS and not (Path(folder) / q["source"]).is_file():
            raise ValueError(f"vfx.source: {q['source']} がありません。プリセット名か、作品フォルダのJSONを書いてください")


class Cues:
    """起きたことごとの進行。描画の間隔に関係なく、固定刻みで始まりと終わりを送る。"""
    def __init__(self, plans, folder, sim_plan=None):
        self.plans, self.live = plans, {}
        self.faces, self.effects = {}, {}
        self.fx, self.timelines, self.expressions = {}, {}, {}
        for name, plan in plans.items():
            for row in plan["cues"]:
                for j, item in enumerate(row["out"]):
                    key = f"{name}/{row['id']}/{j}"
                    settings = {k: v for k, v in item.items() if k != "to"}
                    if item["to"] == "fx":
                        length = (row["last"]-row["first"])/120
                        if settings["type"] in sakuga.LATE:
                            settings.setdefault("snap", True)           # 合図のコマから印を見せる
                        self.fx["cue:"+key] = [dict(settings, **(dict(seconds=length) if length else {}))]
                    elif item["to"] == "expression":
                        self.expressions[key] = settings
                    elif item["to"] == "vfx":
                        from .vfx.scene import Timeline
                        self.timelines[key] = Timeline([settings], folder, live=True, plan=sim_plan)

    def clear(self):
        self.live.clear()
        self.faces.clear()
        self.effects.clear()

    def _send(self, g, name):
        def sink(effect):
            q = effect.payload
            j = effect.key.source_id.rsplit(":", 1)[1]
            key, to = f"{name}/{q['id']}/{j}", q["to"]
            if effect.kind == "stop":
                self.faces.pop(key, None)
                self.effects.pop(key, None)
                if to == "fx" and g.sakuga:
                    g.sakuga.on.pop("cue:"+key, None)
            elif to == "fx":
                g.sakuga.hit("cue:"+key, g.time)
            elif to == "expression":
                self.faces.pop(key, None)
                self.faces[key] = q["settings"]
            elif to == "vfx":
                self.effects[key] = g.time
            elif g.audio:
                g.audio.queue.appendleft(dict(q["settings"], t=g.time-g.audio.start))
            else:
                s = q["settings"]
                g.bank.play(s["kind"], s.get("gain", 1.), s.get("pan", 0.), s.get("ratio", 1.), g.time)
        return sink

    def hit(self, g, name):
        """name が起きた。"""
        if name not in self.plans:
            return
        old = self.live.pop(name, None)
        if old:
            old.interrupt("restart", self._send(g, name))
        self.live[name] = cues.Conductor(self.plans[name])
        self._advance(g, name, 0)

    def _advance(self, g, name, tick):
        c = self.live[name]
        c.advance(tick, self._send(g, name))
        if c.state == "done":
            del self.live[name]

    def tick(self, g):
        for name in list(self.live):
            self._advance(g, name, self.live[name].tick+1)

    def face(self):
        """今の合図の表情。重なったら後から始まった物。長さの無い合図は、同じ出来事の終わりまで。"""
        live = [v for k, v in self.faces.items()]
        return live[-1] if live else None

    def layers(self, g, points, sky=None):
        """立体の効果。長さを書かない合図は、効果自身の長さで終わる。"""
        from .vfx.land import last                            # 効果が消えたあとも、倒れた草が起きるまで続ける
        out = []
        for key, start in list(self.effects.items()):
            line = self.timelines[key]
            if line.land is None and getattr(getattr(g, "st", None), "world", None):
                line.on(g.st.world.height)
            if not line.items[0].get("loop") and g.time-start >= max(line.instances[0].duration, last(line.instances[0].sim.design)):
                del self.effects[key]
                continue
            out.append(line.layers(g.time-start, points, 0, sky))
        return out

    def snapshot(self):
        return dict(live={k: c.snapshot() for k, c in self.live.items()}, faces=[[k, v] for k, v in self.faces.items()],
                    effects=dict(self.effects))

    def checked(self, data, now):
        """表情は重なった順番も保存する。全部確認するまで現在の合図は止めない。"""
        if (not isinstance(data, dict) or not isinstance(data.get("live"), dict)
                or not isinstance(data.get("faces"), list) or not isinstance(data.get("effects"), dict)):
            raise ValueError("保存した合図の一覧が不正です")
        live = {}
        for name, saved in data["live"].items():
            # 復元前に照合する。真偽値と数値が同値でも設定としては区別する。
            if (name not in self.plans or not isinstance(saved, dict)
                    or saves._bytes(saved.get("plan")) != saves._bytes(self.plans[name])):
                raise ValueError("保存した合図が今の設定にありません")
            live[name] = cues.Conductor.restore(saved)
        faces = {}
        for key, mix in data["faces"]:
            if (key in faces or key not in self.expressions or mix != self.expressions[key]
                    or not all(_number(v) for v in mix.values())):
                raise ValueError("保存した合図の表情が不正です")
            faces[key] = copy.deepcopy(mix)
        effects = {}
        for key, start in data["effects"].items():
            if key not in self.timelines or not _number(start) or not 0 <= start <= now:
                raise ValueError("保存した立体効果の合図または時刻が不正です")
            effects[key] = float(start)
        return live, faces, effects

    def restore(self, data, now=math.inf):
        self.live, self.faces, self.effects = self.checked(data, now)


def attach(g):
    """場面を作ったときに、合図を用意する。作画の絵もここで描いておく。"""
    folder = g.path.parent
    plans = read(folder, g.bank.design, g.bank.set)
    if not plans:
        return None
    out = Cues(plans, folder, getattr(g, "sim_plan", None))
    if out.fx:
        rows = play_fx.load(folder) or {}
        g.sakuga = play_fx.Overlay({**rows, **out.fx}, g.size[1])
    return out


def merge(layers):
    """立体の効果の層を1つにする。灯りの数の上限は合計に掛ける。"""
    from .vfx.body import MOST
    from .vfx.light import Layers, limit
    out, rows, worn, winds = Layers(), [], [], []
    for part in layers:
        out.extend(part)
        worn += getattr(part, "body", ())
        winds += getattr(part, "gusts", ())
        rows += list(getattr(part, "lamps", ()))
    out.lamps, out.gusts = limit(rows), winds
    out.body = worn[-MOST:]                                # 体に掛ける効果は、新しい物を残す
    return out


# ---- 保存と再開 ----

# 全部の刻みで続きが決まる値。ほかは設計から作り直せる。
GAME = ("pos", "yaw", "speed", "time", "cam", "face", "weights", "blink", "mood", "up", "flown", "sun", "preset", "effect_start",
        "_airborne", "_phys_acc", "_arm_deg", "_cam_dist", "_floor_rel", "was", "D", "P")
CLIPS = ("air", "move", "t", "mix")
RIDER = ("deck", "z", "pos", "airborne", "vz")
FIT = ("pins", "supports", "shift")
HANG = ("state", "last")
# 踏み替え中だけ作られる値もある。fit と feet は再開側が用意する。
WORK = ("plan", "rest", "kind", "deck", "time", "origin", "yaw", "rotations", "start",
        "offset", "from_decks", "start_z", "elapsed", "total", "swing")
REPLANT = ("hop", "held", "left")


def _pack(value, decks):
    """状態をJSONにできる形へ。配列は全ビットを保つ。"""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, np.generic):
        return _pack(value.item(), decks)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("状態に有限でない値があります")
        return value
    if isinstance(value, np.ndarray):
        a = np.ascontiguousarray(value)
        if a.dtype.kind not in "fiub" or (a.dtype.kind == "f" and not np.isfinite(a).all()):
            raise ValueError("状態に保存できない配列があります")
        a = a.astype(a.dtype.newbyteorder("<"))
        return {"$": "array", "type": a.dtype.str, "shape": list(value.shape), "data": base64.b64encode(a.tobytes()).decode("ascii")}
    if isinstance(value, (list, tuple)):
        return {"$": type(value).__name__, "rows": [_pack(v, decks) for v in value]}
    if isinstance(value, dict):
        return {"$": "dict", "rows": [[_pack(k, decks), _pack(v, decks)] for k, v in value.items()]}
    if isinstance(value, Deck):
        for i, deck in enumerate(decks):
            if deck is value:
                return {"$": "deck", "key": i}
        raise ValueError("今の場面に登録されていない足場があります")
    if isinstance(value, (Plant, Step)):
        return {"$": type(value).__name__, "rows": {f.name: _pack(getattr(value, f.name), decks) for f in dataclasses.fields(value)}}
    raise ValueError(f"状態に保存できない値があります: {type(value).__name__}")


def _unpack(value, decks):
    if not isinstance(value, dict):
        return value
    kind = value["$"]
    if kind == "array":
        dtype = np.dtype(value["type"])
        shape = value["shape"]
        if (dtype.kind not in "fiub" or not isinstance(shape, list)
                or any(type(n) is not int or n < 0 for n in shape)):
            raise ValueError("保存した配列の型または形が不正です")
        raw = base64.b64decode(value["data"], validate=True)
        if len(raw) != math.prod(shape)*dtype.itemsize:
            raise ValueError("保存した配列の長さが違います")
        array = np.frombuffer(raw, dtype).reshape(shape).astype(dtype.newbyteorder("="))
        if dtype.kind == "f" and not np.isfinite(array).all():
            raise ValueError("保存した配列に有限でない値があります")
        return array
    if kind == "deck":
        key = value.get("key")
        # 負の添字や真偽値でも別の足場が取れてしまうため、参照前に検査する。
        if type(key) is not int or not 0 <= key < len(decks):
            raise ValueError("保存した足場の番号が不正です")
        return decks[key]
    if kind == "dict":
        out = {}
        for k, v in value["rows"]:
            key = _unpack(k, decks)
            if key in out:
                raise ValueError("保存した辞書に同じ項目が複数あります")
            out[key] = _unpack(v, decks)
        return out
    if kind in ("Plant", "Step"):
        return {"Plant": Plant, "Step": Step}[kind](**{k: _unpack(v, decks) for k, v in value["rows"].items()})
    if kind not in ("list", "tuple"):
        raise ValueError(f"保存の中に知らない種類があります: {kind}")
    rows = [_unpack(v, decks) for v in value["rows"]]
    return tuple(rows) if kind == "tuple" else rows


def _take(obj, names, decks):
    return {n: _pack(getattr(obj, n), decks) for n in names if hasattr(obj, n)}


def _number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _check_clocks(play):
    """保存時も復元時も、次のコマで使う時刻の前後関係を調べる。"""
    from .play import FIXED_DT
    game = play["game"]
    now = game.get("time")
    if not _number(now) or now < 0:
        raise ValueError("進行の時刻が不正です")
    for source, key, label in ((game, "effect_start", "効果"), (play, "audio", "音声")):
        start = source.get(key, now)
        if not _number(start) or not 0 <= start <= now:
            raise ValueError(f"{label}の開始時刻が不正です")
    remainder = game.get("_phys_acc", 0.)
    if not _number(remainder) or not 0 <= remainder < FIXED_DT:
        raise ValueError("物理計算の残り時間が不正です")


def _overlay_fields(overlay, play, decks):
    """再生直後に読む作画の時刻と衝撃の位置。play.fx.json の編集で消えた指定は除く。"""
    on = _unpack(play["fx"], decks) if "fx" in play else {}
    if not isinstance(on, dict):
        raise ValueError("保存した作画の一覧が不正です")
    active = {}
    for name, event in on.items():
        rows = overlay.rows.get(name)
        if not rows:
            continue
        if (not isinstance(event, dict) or not _number(event.get("t"))
                or not 0 <= event["t"] <= play["game"]["time"] or not isinstance(event.get("at"), dict)):
            raise ValueError("保存した作画の開始時刻または位置の一覧が不正です")
        at = {}
        for index, point in event["at"].items():
            if type(index) is not int or index < 0:
                raise ValueError("保存した作画の番号が不正です")
            if index >= len(rows):
                continue
            if not isinstance(point, np.ndarray) or point.shape != (3,) or point.dtype.kind != "f":
                raise ValueError("保存した作画の位置が不正です")
            at[index] = point
        active[name] = dict(t=event["t"], at=at)
    return active


def _check_clips(values):
    """次の刻みで参照する歩行周期と、立つ・歩く・走るの割合を検査する。"""
    def phase(x):
        return _number(x) and 0 <= x <= 1

    times, mix = values.get("t"), values.get("mix")
    if (not phase(values.get("move")) or not isinstance(times, dict) or not phase(times.get("idle"))
            or "air" not in values or (values["air"] is not None and not phase(values["air"]))):
        raise ValueError("保存した動作の再生位置が不正です")
    if (not isinstance(mix, dict) or mix.keys() != {"idle", "walk", "run"}
            or not all(phase(x) for x in mix.values()) or not math.isclose(sum(mix.values()), 1., abs_tol=1e-6)):
        raise ValueError("保存した動作の混合率が不正です")


def _check_pose(g, fields):
    """初回の刻みより前は両方ともない。以後は全骨の回転と位置が1コマずつ必要。"""
    if "D" not in fields and "P" not in fields:
        return
    rotation, position = fields.get("D"), fields.get("P")
    if (not isinstance(rotation, np.ndarray) or rotation.dtype.kind != "f"
            or rotation.ndim != 4 or rotation.shape[1:] != (1, 3, 3) or not len(rotation)
            or not isinstance(position, np.ndarray) or position.dtype.kind != "f"
            or position.shape != (len(rotation), 1, 3)):
        raise ValueError("姿勢の回転と位置の配列が不正です")
    rig = getattr(g.st, "rig", None)
    if rig is not None and len(rotation) != len(rig.names):
        raise ValueError("姿勢の骨の本数が今の人物と違います")


def _fit_fields(g, play, decks):
    """足裏の固定点は左右で点数が異なる。次の接地計算より前に片足ずつ確かめる。"""
    fit = _fields(play, "fit", FIT, decks)
    pins, supports, shift = (fit.get(k) for k in FIT)
    if (not isinstance(pins, list) or len(pins) != 2
            or not isinstance(supports, list) or len(supports) != 2
            or any(d is not None and not isinstance(d, Deck) for d in supports)
            or not isinstance(shift, np.ndarray) or shift.shape != (2, 2) or shift.dtype.kind != "f"):
        raise ValueError("保存した左右の足場または足裏の補正量が不正です")
    for side, pin in enumerate(pins):
        if pin is None:
            continue
        if (not isinstance(pin, Plant) or (pin.deck is not None and not isinstance(pin.deck, Deck))
                or type(pin.point) is not int or not 0 <= pin.point < len(g.sole_fit.legs[side][2][0])
                or not isinstance(pin.xy, np.ndarray) or pin.xy.shape != (2,) or pin.xy.dtype.kind != "f"):
            raise ValueError("保存した足裏の固定点が不正です")
    return fit


def _check_steps(values, now):
    """方向転換・足場の移動を次の刻みから続けられるか調べる。"""
    plan = values.get("plan", [])
    if not isinstance(plan, list):
        raise ValueError("保存した踏み替えの一覧が不正です")
    if not plan:
        return  # 踏み替えが終わると前の計画の値は使わない。

    def array(a, shape):
        return isinstance(a, np.ndarray) and a.dtype.kind == "f" and a.shape == shape

    for step in plan:
        if (not isinstance(step, Step) or type(step.side) is not int or step.side not in (0, 1)
                or not array(step.start, (3,)) or not array(step.end, (3,))
                or not _number(step.duration) or step.duration <= 0
                or not _number(step.angle) or not _number(step.lift) or step.lift < 0):
            raise ValueError("保存した踏み替えの足または移動量が不正です")
    start, elapsed, total = (values.get(k) for k in ("time", "elapsed", "total"))
    if (not _number(start) or not 0 <= start <= now or not _number(elapsed)
            or not _number(total) or not 0 <= elapsed < total
            or not math.isclose(total, sum(s.duration for s in plan))):
        raise ValueError("保存した踏み替えの時間が不正です")
    kind, deck, sources = values.get("kind"), values.get("deck"), values.get("from_decks")
    if (kind not in ("turn", "transfer") or "deck" not in values
            or (deck is not None and not isinstance(deck, Deck)) or (kind == "transfer" and deck is None)
            or not isinstance(sources, list) or len(sources) != 2
            or any(d is not None and not isinstance(d, Deck) for d in sources)):
        raise ValueError("保存した踏み替えの足場が不正です")
    rotations, heights = values.get("rotations"), values.get("start_z")
    if (not _number(values.get("yaw")) or not array(values.get("origin"), (2,))
            or not array(values.get("offset"), (2,)) or not array(values.get("start"), (2, 3))
            or not isinstance(rotations, list) or len(rotations) != 2
            or not all(array(r, (2, 3, 3)) for r in rotations)
            or not isinstance(heights, list) or len(heights) != 2 or not all(map(_number, heights))):
        raise ValueError("保存した踏み替えの開始位置または向きが不正です")


def _work_fields(g, play, decks):
    """踏み直し途中の床の位置・残り秒数・足のずれはまとめて戻す。"""
    values = _fields(play, "work", WORK + REPLANT, decks)
    _check_steps(values, play["game"]["time"])
    if not any(k in values for k in REPLANT):
        return values  # 旧版の保存ではFootwork.clearの初期値を使う。
    hop, held, left = (values.get(k) for k in REPLANT)
    if (not isinstance(hop, list) or len(hop) != 2
            or not all(_number(t) and 0 <= t <= Footwork.HOP for t in hop)
            or not isinstance(held, list) or len(held) != 2
            or not isinstance(left, np.ndarray) or left.shape != (2, 2) or left.dtype.kind != "f"):
        raise ValueError("保存した踏み直しの残り時間または足のずれが不正です")
    for side, point in enumerate(held):
        if point is None:
            continue
        if (not hop[side] or not isinstance(point, (tuple, list)) or len(point) != 3
                or not _number(point[0]) or not _number(point[1]) or type(point[2]) is not int
                or not 0 <= point[2] < len(g.sole_fit.legs[side][2][0])):
            raise ValueError("保存した踏み直しの床の位置が不正です")
    return values


def _sway_fields(g, play, decks):
    """次の揺れ計算で使う配列と腕の補正を、進行に反映する前にそろえる。"""
    hang = _fields(play, "hang", HANG, decks)
    q, state = g.hang.q, hang.get("state")
    # Live.step はこの配列を倍精度のまま渡す。形だけ合う単精度配列は使えない。
    if (not isinstance(state, np.ndarray) or state.dtype != np.float64
            or state.shape != (2, q.N, q.M, 3) or not state.flags.c_contiguous):
        raise ValueError("保存した髪と布の本数または配列の型が不正です")
    last = hang.setdefault("last", None)
    if last is not None:
        if not isinstance(last, (tuple, list)) or len(last) != 2 or "was" not in play["game"]:
            raise ValueError("髪と布の直前の姿勢または位置が不正です")
        _check_pose(g, dict(D=last[0], P=last[1]))
    guard = g.hang.arm_guard
    sides = {row[0] for row in guard.sides} if guard else set()
    angles = _unpack(play["arms"], decks) if "arms" in play else dict.fromkeys(sides, 0.)
    if (not isinstance(angles, dict) or angles.keys() != sides
            or not all(_number(a) and 0 <= a <= math.radians(30) for a in angles.values())):
        raise ValueError("保存した腕と布の補正角が不正です")
    return hang, angles


def _check_controls(values):
    """旧版や初回の刻み前にない項目は省ける。ある場合は次の操作で使えるか調べる。"""
    sun, preset = values.get("sun"), values.get("preset")
    if sun is not None and (not isinstance(sun, dict) or sun.keys() != {"sun_yaw", "sun_pitch"}
                            or not all(_number(x) for x in sun.values())):
        raise ValueError("保存した太陽の向きが不正です")
    if preset is not None and (not isinstance(preset, str) or preset not in ("real", "toon")):
        raise ValueError("保存した描画の設定が不正です")
    distance = values.get("_cam_dist")
    if distance is not None and (not _number(distance) or distance <= 0):
        raise ValueError("保存したカメラの退避距離が不正です")
    face, mood = values.get("face"), values.get("mood")
    from .film.face import TABLE
    if face is not None and (not isinstance(face, str) or face not in TABLE):
        raise ValueError("保存した表情の名前が不正です")
    if "mood" in values and (not isinstance(mood, (list, tuple)) or len(mood) != 2
                             or (mood[0] is not None and (not isinstance(mood[0], str) or mood[0] not in TABLE))
                             or not _number(mood[1])):
        raise ValueError("保存した表情の切り替えが不正です")
    up = values.get("up")
    if "up" in values and (not isinstance(up, dict) or up.keys() != {"L", "R"}
                           or not all(isinstance(v, bool) for v in up.values())):
        raise ValueError("保存した左右の足の状態が不正です")
    if any(not isinstance(values[k], bool) for k in ("flown", "_airborne") if k in values):
        raise ValueError("保存したジャンプの状態が不正です")
    if "_floor_rel" in values and not _number(values["_floor_rel"]):
        raise ValueError("保存した床の高さが不正です")
    was = values.get("was")
    if "was" in values and (not isinstance(was, np.ndarray) or was.shape != (2,) or was.dtype.kind != "f"):
        raise ValueError("保存した直前の位置が不正です")


def _fields(play, section, names, decks, *, check_only=False):
    """保存できる項目だけを展開する。slot や機器、動作そのものは上書きしない。"""
    data = play[section]
    if not isinstance(data, dict):
        raise ValueError(f"保存した {section} の形式が不正です")
    extra = data.keys() - set(names)
    if extra:
        raise ValueError(f"保存した {section} に未知の項目があります: {sorted(extra)[0]}")
    # F2では直前に変換した全身の姿勢を展開し直さず、再開に必要な値だけを検査する。
    values = {name: _unpack(value, decks) for name, value in data.items()
              if not (check_only and section == "game" and name in ("D", "P"))}
    if section in ("game", "rider"):
        pos = values.get("pos")
        if not isinstance(pos, np.ndarray) or pos.shape != (2,) or pos.dtype.kind != "f":
            raise ValueError(f"保存した {section} の位置が不正です")
        for key in (("time", "yaw", "speed", "blink") if section == "game" else ("z", "vz")):
            if not _number(values.get(key)):
                raise ValueError(f"保存した {section}.{key} が不正です")
    if section == "game":
        _check_controls(values)
        cam, weights = values.get("cam"), values.get("weights")
        if (not isinstance(cam, dict) or not all(_number(cam.get(k)) for k in ("yaw", "pitch", "dist", "lens"))
                or cam["dist"] <= 0 or cam["lens"] <= 0):
            raise ValueError("保存したカメラの設定が不正です")
        if not isinstance(weights, dict) or not all(isinstance(k, str) and _number(v) for k, v in weights.items()):
            raise ValueError("保存した表情の重みが不正です")
    elif section == "clips":
        _check_clips(values)
    elif section == "rider" and "airborne" in values and not isinstance(values["airborne"], bool):
        raise ValueError("保存した足場からのジャンプの状態が不正です")
    return values


# movie の本番・下見で作る報告だけを除く。別フォルダの同名の設計は引き続き調べる。
MOVIE_REPORTS = {"motion.json", "movie.audio/audio.json", "movie_draft.audio/audio.json"}


def _same_scene_name(stage, name):
    """大小・濁点の別表記。別ファイルやリンクの別名はまとめない。"""
    if sys.platform != "darwin" or name == stage.name or not name or Path(name).name != name:
        return False
    if unicodedata.normalize("NFC", name).casefold() != unicodedata.normalize("NFC", stage.name).casefold():
        return False
    try:
        info = stage.lstat()
        return info.st_nlink == 1 and os.path.samestat(info, stage.with_name(name).lstat())
    except OSError:
        return False


def _scene_name(folder, scene):
    if sys.platform == "darwin":
        names = os.listdir(folder)
        if scene not in names:
            stage = folder / scene
            for name in names:
                if _same_scene_name(stage, name):
                    return name
    return scene


def stamp(target, scene=None):
    """続きの計算を変える設計の版。画面の見た目・静止画・動画の設定は含めない。
    フォルダなら project.json、JSON ファイルならそのファイルを場面の設計として読む。"""
    folder = Path(target)
    if scene is None:
        folder, scene = (folder, "project.json") if folder.is_dir() else (folder.parent, folder.name)
    return _stamp(folder, _scene_name(folder, scene))[0]


def _borrowed_character(raw):
    """人物を組む設計だけを照合する。呼び先の場面・カットや出力は持ち込まない。"""
    from .spec import borrow
    resolved, home = borrow(raw)
    # person.chain が読む体型・編集・衣装・髪・表情。確認図などのサブフォルダは走査しない。
    names = ("faces", "form", "outline", "edits", "shoes", "sew", "body", "hair", "deco",
             "mesh", "bends", "expressions", "morph")
    files = [home / (name + ".json") for name in names]
    files.extend((home / "models").glob("*.json"))
    parts = {p.relative_to(home).as_posix(): digest(p.read_bytes()) for p in files if p.is_file()}
    return [raw["character"], resolved["character"], parts]


_DIAGNOSTIC_FIELDS = {
    "診断", "checked", "quality", "絵", "記録", "png_sha256", "sheet", "zoom", "向き", "直した",
    "頂点変位", "操作数", "試行", "表情", "基準", "測定", "入力", "比較",
}


def _diagnostic_pair(path, data):
    """diagnostic.write が出したJSONと同名のPNGを確認。判別できない場合は設計に残す。"""
    from . import diagnostic
    try:
        row = json.loads(data, object_pairs_hook=saves._unique)
        if (not isinstance(row, dict) or not row.keys() <= _DIAGNOSTIC_FIELDS
                or row.get("checked") is not False or row.get("quality") != "未確認"
                or row.get("診断") not in ("edit", "expression", "deco", "sew-lines", "flicker")
                or not diagnostic._same_name(row.get("記録"), path) or not isinstance(row.get("絵"), str)
                or not isinstance(row.get("png_sha256"), str)):
            return False
        suffix = Path(row["絵"]).suffix
        if suffix.lower() != ".png":
            return False
        image = path.with_suffix(suffix)
        if not diagnostic._same_name(row["絵"], image) or saves._slot_info(path) is None:
            return False
        if (path.parent / "project.json").is_file():
            stem = path.stem.casefold()
            if stem in getattr(diagnostic, "_PROJECT_RECORDS", ()) or stem.startswith(("play.", "project.")):
                return False
        expected = saves._slot_info(image)
        if expected is None:
            return False
        with saves._open_slot(image, expected) as stream:
            if stream.read(8) != b"\x89PNG\r\n\x1a\n":
                return False
            stream.seek(0)
            if hashlib.file_digest(stream, "sha256").hexdigest() != row["png_sha256"]:
                return False
    except (OSError, ValueError, RecursionError):
        return False
    # PNGの照合中に、同名の設計が保存されていたら出力扱いにしない。
    if saves._read(path) != data:
        raise saves.SaveError(f"{path.name}: 診断の照合中に作品が変わっています")
    return True


def _portal_versions(root, scene, portals, recorded, path_key):
    """通常の設計一覧から外れた、作品内の門の行き先だけを補う。"""
    if not portals:
        return {}
    known = {path_key(name) for name in recorded}
    known.add(path_key(scene))
    extra = {}
    for portal in portals:
        name = portal["target"]
        if not name or name in extra:
            continue
        target = root / name
        if not target.is_relative_to(root) or path_key(name) in known:
            continue
        target = target.resolve()
        if not target.is_relative_to(root):
            continue
        if target.is_dir():
            target = (target / "project.json").resolve()
        if (not target.is_relative_to(root) or target.suffix.lower() != ".json"
                or path_key(target) in known or not target.is_file()):
            continue
        data = saves._read(target)
        if data is None:
            raise saves.SaveError(f"{name}: 照合中に門の行き先が変わっています")
        extra[name] = digest(data)
    return extra


def _stamp(folder, scene, reports=MOVIE_REPORTS, old_values=None):
    raw = json.loads((folder / scene).read_text("utf-8-sig"))
    # 場面自身と門の行き先は、動画の出力と同じ名前でも設計。消えた後も照合する。
    portals = game._check_portals((raw.get("game") or {}).get("portals") or [])
    root = folder.resolve()
    def path_key(name):
        path = os.path.abspath(root / name)
        return unicodedata.normalize("NFC", path).casefold() if sys.platform == "darwin" else os.path.normcase(path)
    targets = {path_key(p["target"]) for p in portals if p["target"]}
    targets.add(path_key(scene))
    outputs = {name for name in reports if path_key(name) not in targets}
    skip = {scene, "play.display.json", "play.fx.json", "lighting.json", "sound.json", "cues.json", "project.cues.json"}
    skip.update(outputs)

    def is_output(name, data):
        if not data or b'"png_sha256"' not in data or path_key(name) in targets:
            return False
        path = folder / name
        if path.parent.name.casefold() == "models" or path.name.casefold() == "project.json":
            return False
        if not _diagnostic_pair(path, data):
            return False
        if old_values is not None:
            old_values[name] = digest(data)
        return True

    out = saves.stamp(folder, include=lambda name: name not in skip and not name.endswith(".py"),
                      is_output=is_output)
    extra = _portal_versions(root, scene, portals, out, path_key)
    for key in ("character", "game", "physics", "world", "vfx"):
        value = raw.get(key)
        if key == "game" and extra:
            # 旧版は出力用フォルダなどにある移動先の版を持たない。門の指定自体は照合する。
            if old_values is not None:
                old_values[scene+":game"] = digest(json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf8"))
            value = [value, extra]
        if key == "character" and isinstance(value, dict) and "from" in value:
            # 旧保存には参照先の名前しかない。参照名が同じ場合に限り従来通り読み込む。
            if old_values is not None:
                old_values[scene+":character"] = digest(json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf8"))
            value = _borrowed_character(raw)
        # spec.normalizeと同じく、未指定とnullは空のworld。太陽だけの保存で版を変えない。
        if key == "world" and value is None:
            value = {}
        if key == "world" and isinstance(value, dict):
            value = {k: v for k, v in value.items() if k != "sky"}
        out[scene+":"+key] = digest(json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf8"))
    return out, outputs


def _checked_save(place, stage, *, active=None):
    """保存した進行と、照合した場面の現在の設計を返す。"""
    def read(design, scene, outputs, old):
        # 旧版が未指定のworldに記録したnullだけを互換扱いする。地形・風などは照合する。
        key = scene + ":world"
        if design.get(key) == digest(b"{}"):
            old[key] = digest(b"null")
        return saves.load(place, design, old_outputs=outputs, old_values=old)

    old = {}
    scene = _scene_name(stage.parent, stage.name)
    design, outputs = _stamp(stage.parent, scene, MOVIE_REPORTS, old)
    # 同じ場面では再生成せずに進行を戻す。別の窓が更新した作品と保存が
    # 互いに一致していても、起動中の設計にその進行を適用してはいけない。
    if active is not None and active != design:
        raise saves.SaveError(f"{place.name}: 開いた後に作品が変わっています。作品を開き直してください")
    try:
        return read(design, scene, outputs, old), design
    except saves._DesignMismatch as error:
        # 入力時の表記を記録した保存は、同じ実体のときだけ旧表記で全項目を再照合する。
        if sys.platform == "darwin":
            for key in error.names:
                other = key.removesuffix(":game")
                if other != key and _same_scene_name(stage.with_name(scene), other):
                    old = {}
                    alt, reports = _stamp(stage.parent, other, MOVIE_REPORTS, old)
                    return read(alt, other, reports, old), design
        # 旧版は project.json の項目と、別名の場面のファイル全体を記録した。
        if scene == "project.json" or not stage.with_name("project.json").is_file():
            raise
        old = {}
        legacy, outputs = _stamp(stage.parent, "project.json", outputs, old)
        if scene not in legacy:
            raise
        try:
            return read(legacy, "project.json", outputs, old), design
        except saves.SaveError:
            raise error from None


def _check_rider(rider):
    # 地面・空中を示す None と、足場の記録そのものが欠けた保存を区別する。
    if not isinstance(rider, dict) or "deck" not in rider:
        raise ValueError("足場の記録がありません")
    ref = rider["deck"]
    if ref is not None and (not isinstance(ref, dict) or ref.get("$") != "deck"):
        raise ValueError("足場の記録の形式が不正です")


def _check_ball_state(record, radius, velocity):
    """Acts.check が形を確認済みの、手元と放した後のボール。"""
    from .play import FIXED_DT

    def vector(values):
        # float への変換だけでは文字列や真偽値が数値として通ってしまう。
        if not all(_number(x) for x in values):
            raise ValueError("保存したボールの位置・速さ・向きには数値が必要です")
        length = math.hypot(*values)
        if not math.isfinite(length * length):
            raise ValueError("保存したボールの位置または速さが大きすぎます")
        return length

    for key in ("last", "was", "p", "w"):
        if record.get(key) is not None:
            vector(record[key])
    rotation = record["R"]
    if (any(not math.isclose(vector(row), 1., abs_tol=1e-6) for row in rotation)
            or not np.allclose(np.transpose(rotation) @ rotation, np.eye(3), atol=1e-6, rtol=0.)
            or np.linalg.det(rotation) < 0):
        raise ValueError("保存したボールの向きが不正です")
    # Ball.step は半径の35%を進むたびに刻む。壊れた半径や速度では残り時間が
    # 減らなくなる。通常数回の1固定ステップに1024分割まで余裕を持たせる。
    speed = vector(velocity)
    if (not math.isfinite(float(radius) * radius / record.get("mass", 1.))
            or .35 * radius / max(speed, 1.) < FIXED_DT / 1024):
        raise ValueError("保存したボールの大きさと速さでは物理計算を進められません")


def _check_action(g, effects):
    """動作やボールの記録を、保存の世代交代・現在の進行への反映より先に確かめる。"""
    if not isinstance(effects, dict):
        raise ValueError("保存した効果の記録が不正です")
    if "act" not in effects:
        return
    acts = getattr(g.clips, "acts", None)
    if acts is None or not isinstance(effects["act"], dict):
        raise ValueError("保存した動きが、今の作品にありません")
    try:
        action = acts.check(effects["act"])
    except (OverflowError, TypeError) as error:
        raise ValueError("保存した動きの数値または形式が不正です") from error
    # 旧版の再生側は動作だけを返す。現行版はその記録にもボールの初期値を補う。
    if "motion" in action:
        return
    if action["still"] < 0 or action["size"] <= 0 or (action["loose"] is not None and action["loose"]["t"] < 0):
        raise ValueError("保存したボールの時刻または大きさが不正です")
    _check_ball_state(action, action["size"], action["speed"])
    ball = action["loose"]
    if ball is not None:
        _check_ball_state(ball, ball["radius"], ball["v"])


def snapshot(g, *, check_resume=False):
    """今の進行の全部。作品が保存に対応しないときは理由を返す例外。"""
    if g.rules and g.quest is None:
        raise saves.SaveError("保存は --control quest で動かしたときに使えます")
    decks = g.rider.decks if g.rider else []
    # 従来の保存と同じく起点は作品ファイル。/var と /private/var などの別名をそろえてから差を取る。
    path, home = g.path.resolve(), g.home.resolve()
    # Mac・Linuxでは逆斜線も名前の一部。実際の区切りだけを / にそろえる。
    state = dict(stage=Path(os.path.relpath(path, home)).as_posix() if path.drive == home.drive else str(path),
                 game=_take(g, GAME, decks), clips=_take(g.clips, CLIPS, decks),
                 fit=_take(g.sole_fit, FIT, decks), work=_take(g.sole_fit.work, WORK, decks))
    if os.sep == "/" and "\\" in state["stage"]:
        state["literal_backslash"] = True
    # 踏み直しが終われば前の足のずれは使わない。通常の保存は旧版と同じ項目に保つ。
    if any(getattr(g.sole_fit.work, "hop", ())):
        state["work"].update(_take(g.sole_fit.work, REPLANT, decks))
    if g.rider:
        state["rider"] = _take(g.rider, RIDER, decks)
        _check_rider(state["rider"])
    if g.hang:
        state["hang"] = _take(g.hang, HANG, decks)
        if g.hang.arm_guard:
            state["arms"] = _pack(g.hang.arm_guard.angles, decks)
    if g.sakuga:
        state["fx"] = _pack(g.sakuga.on, decks)
    if g.audio:
        state["audio"] = _pack(g.audio.start, decks)
    _check_clocks(state)
    if check_resume:
        # 書き込みを始める前にF3と同じ検査を通す。巻き戻し用の一時記録には適用しない。
        _check_pose(g, {name: getattr(g, name) for name in ("D", "P") if name in state["game"]})
        _fields(state, "game", GAME, decks, check_only=True)
        _fields(state, "clips", CLIPS, decks)
        _fit_fields(g, state, decks)
        _work_fields(g, state, decks)
        if g.sakuga:
            _overlay_fields(g.sakuga, state, decks)
        if g.hang:
            _sway_fields(g, state, decks)
        if g.rider:
            _fields(state, "rider", RIDER, decks)
    from . import play_state
    effects = play_state.snapshot(g)
    if check_resume:
        _check_action(g, effects)
        play_state.check_snapshot(g, effects)
    if effects:
        state["effects"] = _pack(effects, decks)
    parts = dict(play=state)
    if g.quest is not None:
        parts["quest"] = g.quest
    if g.cues:
        parts["cues"] = g.cues.snapshot()
        if check_resume:
            g.cues.checked(parts["cues"], state["game"]["time"])
    return parts


class _InvalidEffects(ValueError):
    """進行を反映する前に効果の記録を拒否した。現在の場面の復元は不要。"""


def apply(g, state):
    """今の場面へ戻す。場面は先にそろえておく。"""
    from . import play_state
    play = state["play"]
    decks = g.rider.decks if g.rider else []
    if ("rider" in play) != bool(g.rider) or ("hang" in play) != bool(g.hang) or ("quest" in state) != (g.quest is not None):
        raise ValueError("保存した場面と今の場面の作りが違います")
    # 同じ場面では現在の人物に直接反映する。最後の項目まで確かめてから進行を動かす。
    game_fields = _fields(play, "game", GAME, decks)
    _check_pose(g, game_fields)
    try:
        effects = _unpack(play["effects"], decks) if "effects" in play else {}
        _check_action(g, effects)
        play_state._check_footprints(g, effects, game_fields["time"])
    except (ValueError, TypeError, KeyError, IndexError, OverflowError) as error:
        raise _InvalidEffects(str(error)) from error
    # 旧形式の保存にない時刻を、再開前の新しい進行から引き継がない。
    if hasattr(g, "effect_start"):
        game_fields.setdefault("effect_start", game_fields["time"])
    if hasattr(g, "_phys_acc"):
        game_fields.setdefault("_phys_acc", 0.)
    updates = [(g, game_fields),
               (g.clips, _fields(play, "clips", CLIPS, decks)),
               (g.sole_fit, _fit_fields(g, play, decks)),
               (g.sole_fit.work, _work_fields(g, play, decks))]
    if g.rider:
        _check_rider(play["rider"])
        updates.append((g.rider, _fields(play, "rider", RIDER, decks)))
    if g.hang:
        hang, angles = _sway_fields(g, play, decks)
        updates.append((g.hang, hang))
    if g.sakuga:
        updates.append((g.sakuga, {"on": _overlay_fields(g.sakuga, play, decks)}))
    if g.quest is not None:
        g.quest.restore(state["quest"])
        g.rules = g.quest.rules
        g.cast = game.Cast(g.rules, g.st)
        g.seen = None
    g.sole_fit.work.clear()
    for obj, values in updates:
        for name, value in values.items():
            setattr(obj, name, value)
    if g.hang and g.hang.arm_guard:
        g.hang.arm_guard.angles.update(angles)
    if g.contacts:
        g.contacts.seek(g.time)
    if g.damage:
        g.damage.restart(g.effect_start)
        g.damage.seek(g.time)
    if getattr(g, "dress", None):
        g.dress.reset()                             # 着替えは保存しない。着た姿から続ける
    if g.cues:
        if "cues" in state:
            g.cues.restore(state["cues"], g.time)
        else:
            g.cues.clear()
    if g.audio:
        g.audio.reset(g.time)
        g.audio.start = play.get("audio", g.time)
    if g.sun:
        g.sky |= g.sun
    if g.preset:
        g.look["preset"] = g.preset
    play_state.resume(g, effects)
    g.st.R.reset_history()


def _save_locations(home):
    """既定の書込先と、旧版の保存を読み出す場合だけ使う場所。"""
    def units(name):
        # 実際に渡す名前で数える。絵文字はUTF-16で2単位になる。
        if sys.platform in ("darwin", "win32"):
            return len(name.encode("utf-16-le")) // 2
        return len(os.fsencode(name))

    def location(project, *, legacy):
        text = str(project)
        # 旧版は大小の違いや ß と ss まで同じキー。新しい置き場は旧版とも区別する。
        key = digest(text.casefold().encode("utf8"))[:10] if legacy else digest(text.encode("utf8"))[:16]
        label = project.parent.name
        limit = 255 - len(key) - 1
        if sys.platform == "darwin" and units(label) > limit:
            # 濁点の分解表記だけで長さを超すと、別表記の控えも探せなくなる。
            # 同じ作品と確認できるときだけフォルダ名を合成し、旧版の識別子は保つ。
            composed = unicodedata.normalize("NFC", label)
            if composed != label and alias(project.parent.with_name(composed) / project.name):
                label = composed
        if units(label) > limit:
            # 旧版は短縮名に保存していないので、別作品の候補を作らない。
            if legacy:
                return None
            while units(label) > limit:
                label = label[:-1]
        return ROOT / "work/saves" / f"{label}-{key}" / "play.save"

    def alias(project):
        try:
            return project.samefile(home) and project.parent.samefile(home.parent)
        except OSError:
            return False

    # Macでは resolve 後も濁点の表記が残る。別作品をまとめないよう実体も確認する。
    projects = [home]
    if sys.platform == "darwin":
        variants = [Path(unicodedata.normalize(form, str(home))) for form in ("NFC", "NFD")]
        projects = [p for p in dict.fromkeys([*variants, home]) if p == home or alias(p)]
    old = tuple(dict.fromkeys(path for p in projects if (path := location(p, legacy=True)) is not None))
    # 同じ実体を指す表記だけをまとめる。ß と ss を別扱いするドライブもある。
    primary = projects[0]
    text = str(primary)
    for spelling in dict.fromkeys((text.casefold(), text.lower())):
        if spelling == text or alias(Path(spelling)):
            primary = Path(spelling)
            break
    return location(primary, legacy=False), old


_RESUME_BACKUPS = 20


def _has_slot(path):
    """既定の置き場が調べられないときは、空とみなして旧保存に戻らない。"""
    try:
        path.parent.lstat()
        if not path.parent.is_dir():
            raise saves.SaveError(f"保存先のフォルダを確認できません: {path.parent}")
        for n in range(_RESUME_BACKUPS + 1):
            try:
                (saves.older(path, n) if n else path).lstat()
            except FileNotFoundError:
                continue
            except OSError:
                # 本体を調べられない場合も、現行形式の正常な控えは探す。
                pass
            return True
    except FileNotFoundError:
        return False
    except OSError as error:
        raise saves.SaveError(f"保存先のフォルダを確認できません: {path.parent}（{error}）") from error
    return False


class Slot:
    """F2・F3。書き込みは別の処理で行い、画面を止めない。"""
    def __init__(self, home, path=None):
        self.path, self._legacy = (Path(path), ()) if path else _save_locations(Path(home))
        self.from_legacy = False
        self.job, self.error, self.warning = None, None, None
        self._resume_source = None
        self._known_slots = None
        self._backup_conflict = None
        self.busy = False                                # 再開の途中。場面を作り直しても、始まりの合図を出さない

    def wait(self):
        if self.job:
            self.job.join()
            self.job = None
        error, self.error = self.error, None
        warning, self.warning = self.warning, None
        if error:
            raise saves.SaveError(error)
        return warning

    def poll_save(self):
        """書き込みを待たず、完了した時だけ一度知らせる。"""
        if self.job is None or self.job.is_alive():
            return None
        try:
            return self.wait() or "保存しました"
        except saves.SaveError as e:
            return str(e)

    def save(self, g):
        self.wait()
        if self._backup_conflict:
            raise saves.SaveError(self._backup_conflict)
        # 保存の受付後に別の場面へ移動しても、受付時の場面と設計で照合する。
        stage, design = g.path, g.design
        path, resumed = self.path, self._resume_source
        check_folder = saves._folder_guard(path.parent)
        recovered = None
        if resumed is not None:
            recovered, check_destination, source, version, since = resumed
        # 本体からの再開は通常の世代交代。控えからの復旧時だけ本体を別名で残す。
        versions = self._known_slots
        if versions is None and recovered is None:
            versions = saves._save_versions(path, partial=True)
        try:
            data = saves.pack(snapshot(g, check_resume=True), design)
        except (TypeError, OverflowError, RecursionError) as e:
            raise saves.SaveError(f"進行を保存用に変換できませんでした（{e}）") from e

        def check_design():
            if stamp(stage) != design:
                raise saves.SaveError("開いた後に作品が変わっています。作品を開き直してください")
            check_folder()
            if resumed is not None:
                check_destination()
                if version is None or saves._slot_info(source) != version:
                    kind = "控え" if recovered is not None else "保存本体"
                    raise saves.SaveError(f"{source.name}: {since}に{kind}が変更されました。もう一度読み込んでください")
                if recovered is not None:
                    for place, expected in versions.items():
                        if saves._slot_info(place) != expected:
                            raise saves.SaveError(f"{place.name}: 再開後に新しい保存が変更されました。もう一度読み込んでください")

        def remember():
            # 初回は親も新しくできる。書き込んだ本体と親の両方を次のF2まで覚える。
            self._resume_source = (None, check_folder, path, None, "保存後")
            check_folder()
            destination = saves._folder_guard(path.parent)
            written = saves._slot_info(path)
            if written is None or saves._read(path) != data or saves._slot_info(path) != written:
                raise saves.SaveError(f"{path.name}: 保存直後に本体が変更されました。もう一度読み込んでください")
            destination()
            self._known_slots = saves._save_versions(path, partial=True)
            # 世代交代した控えは store が移動時の版を記録する。復旧元は再開時の版を使う。
            # 確定後に別の控えが入ったら、本体の保存成功は伝え、次の世代交代は止める。
            for place, current in self._known_slots.items():
                if place == path:
                    continue
                expected = version if recovered is not None and place == source else versions.get(place)
                if current != expected:
                    self._backup_conflict = f"控え {place.name} が変更されました。もう一度読み込んでください"
                    self.warning = "保存は完了しましたが、" + self._backup_conflict
                    break
            self._resume_source = (None, destination, path, written, "保存後")

        def write():
            try:
                check_folder()
                saves.store(path, data, recovered=recovered, check_design=check_design,
                            expected_slots=versions, on_saved=remember)
            except saves.CleanupError as e:
                self.warning = f"{self.warning}。{e}" if self.warning else str(e)
            except Exception as e:
                # 別スレッドの例外も次の画面へ伝える。終了しただけで成功扱いにしない。
                self.error = f"保存できませんでした（{str(e) or type(e).__name__}）"
        job = threading.Thread(target=write)
        try:
            job.start()
        except RuntimeError as e:
            raise saves.SaveError(f"保存を開始できませんでした（{e}）") from e
        self.job = job
        return len(data)

    def _candidates(self, home, *, observed=None):
        # 新形式の控えを最初にすべて試す。設計の不一致や復元失敗でも旧保存に飛ばない。
        allow_old = bool(self._legacy)
        if not allow_old or _has_slot(self.path):
            for place, state, error in saves._candidate_results(self.path, _RESUME_BACKUPS, observed=observed):
                yield False, place, state, str(error) if error is not None else None
                if not isinstance(error, saves._MissingOrDamaged):
                    allow_old = False
        elif observed is not None:
            # 現行の保存先が空だったため候補を読まずに旧版へ進む場合も、
            # 再開後に復旧した控えより前へ古い進行を書き込まない。
            for n in range(1, _RESUME_BACKUPS + 1):
                observed[saves.older(self.path, n)] = None
        if not allow_old:
            return
        # 旧版は別の作品も同じ名前になり得る。移動先の設計だけでは出発した作品を判別できない。
        old = []
        for source in self._legacy:
            if _has_slot(source):
                old.append(source)
            elif observed is not None:
                # 別表記の置き場が空でも、移行までに本体や控えが戻ると
                # 現行の保存がそちらより優先され、復旧した進行を開けなくなる。
                observed[source] = None
                for n in range(1, _RESUME_BACKUPS + 1):
                    observed[saves.older(source, n)] = None
        if not old:
            return
        for other in home.parent.iterdir():
            if (other.name.casefold() == home.name.casefold() and other.is_file()
                    and not other.samefile(home)):
                raise saves.SaveError(f"別の作品と旧保存の場所が重なります。作品を確認してください（{old[0]}）")
        # 合成表記と分解表記のどちらかに正常な控えだけ残っている場合もある。
        if observed is not None:
            # 控えだけの置き場は後回しになる。途中で再開先が決まっても、
            # 先の表記の本体が復旧したことを検出できるよう、並べる前に記録する。
            for source in old:
                try:
                    observed[source] = saves._slot_info(source)
                except (saves.SaveError, OSError):
                    observed[source] = None  # 控えは探し、本体の復旧は保存時に確認する。
        for source in sorted(old, key=lambda p: not p.is_file()):
            for place, state, error in saves._candidate_results(source, _RESUME_BACKUPS, observed=observed):
                yield True, place, state, str(error) if error is not None else None

    def load(self, g):
        """使える最も新しい保存へ戻す。失敗したら、今の進行を続ける。→ 使えなかった保存の理由"""
        self.wait()
        failed = []
        check_destination = saves._folder_guard(self.path.parent)
        try:
            previous = (self.path, saves._slot_info(self.path))
        except (OSError, saves.SaveError):
            # 本体を調べられなくても、正常な控えを探す。保存時には改めて検査する。
            previous = (self.path, None)
        observed = {}
        for legacy, place, state, reason in self._candidates(g.home, observed=observed):
            if reason is not None:
                failed.append(reason)
                continue
            try:
                target = state["play"].get("stage")
                if not isinstance(target, str) or not target or "\0" in target:
                    raise saves.SaveError(f"{place.name}: 保存した場面名が不正です")
                if sys.platform == "win32" and state["play"].get("literal_backslash"):
                    raise saves.SaveError(f"{place.name}: 名前に逆斜線を含む場面はWindowsで開けません")
                stage = (g.home.resolve() / target).resolve()
                if not stage.is_file():
                    raise saves.SaveError(f"{place.name}: 場面がありません {state['play']['stage']}")
                # 設計の照合中に保存が入れ替わることがあるので、再開直前は読み直す。
                # Python の値比較では True・1・1.0 が等しい。保存した型の変化も検出する。
                active = g.design if stage == getattr(g, "path", None) else None
                version = saves._slot_info(place)
                if version is None:
                    raise saves.SaveError(f"{place.name}: 再開中に保存が移動しました")
                checked, design = _checked_save(place, stage, active=active)
                if saves._bytes(checked) != saves._bytes(state):
                    raise saves.SaveError(f"{place.name}: 読み込み中に保存が変わりました")
                if place == self.path:
                    versions = saves._save_versions(self.path, partial=True)
                else:
                    # 再開元より新しい控えが欠番・破損から戻ることもある。再開元は別途照合する。
                    versions = {p: v for p, v in observed.items() if p != place}
                    # 1世代前で再開が決まっても、その先の控えは復旧後のF2で押し出され得る。
                    if place == saves.older(self.path, 1):
                        older = saves.older(self.path, 2)
                        try:
                            versions[older] = saves._slot_info(older)
                        except (saves.SaveError, OSError):
                            pass  # 読めない控えで再開を妨げない。戻れば確定後の照合で知らせる。
                self._switch(g, stage, state, design, source=(place, version))
                self.from_legacy = legacy
                self._known_slots = versions
                self._backup_conflict = None
                recovered = previous if place != self.path else None
                self._resume_source = (recovered, check_destination, place, version, "再開後")
                return failed
            except saves.SaveError as e:
                failed.append(str(e))
            except (ValueError, KeyError, TypeError, IndexError, AttributeError, RuntimeError, OSError, OverflowError) as e:
                failed.append(f"{place.name}: 戻せません（{e}）")
        raise saves.SaveError(" / ".join(failed) or "保存がありません")

    def _switch(self, g, stage, state, design, *, source):
        def check_scene(scene):
            # 保存の読み直しや移動先の準備中に更新された版に、古い進行を適用しない。
            if scene.design != design or stamp(stage) != design:
                raise saves.SaveError(f"{stage.name}: 再開中に作品が変わっています。作品を開き直してください")
            # 場面の組み立てや設計の照合中に、別の窓で進行を保存した場合も適用しない。
            place, version = source
            if saves._slot_info(place) != version:
                raise saves.SaveError(f"{place.name}: 再開中に保存が変わりました。もう一度読み込んでください")

        def restore(scene, before=None):
            # 進行や演出を反映する間に、再開元や作品の設計が替わることもある。
            check_scene(scene)
            try:
                apply(scene, state)
                check_scene(scene)
            except _InvalidEffects:
                # 不要な巻き戻しで、再生中の音や描画履歴を初期化しない。
                raise
            except Exception:
                if before is not None:
                    apply(scene, before)
                raise

        # 場面の準備や巻き戻しで再生中の音が途切れる前に、候補を除外する。
        _check_clocks(state["play"])
        self.busy = True
        try:
            if stage != g.path:
                from . import play_portal
                candidate = play_portal.prepare(g, dict(target=stage), restore=restore)
                play_portal.enter(g, candidate)
                return
            # 同じ場面では進行を直接更新するので、失敗に備えて値を控える。
            before = json.loads(saves.pack(snapshot(g), None).split(b"\n", 1)[1])["state"]
            restore(g, before)
        finally:
            self.busy = False


def switch(g, target):
    """固定刻みの間で進行方式を切り替える。作品や保存ファイルには書き込まない。"""
    from .control import QuestSession
    if target not in ("legacy", "quest"):
        raise ValueError("制御は legacy または quest です")
    if target == g.control:
        return
    if g.slot.busy or (g.rules is not None and (g.rules.state == "portal" or g.rules.next_stage)):
        raise ValueError("移動・再開中は切り替えられません")
    session = QuestSession.from_rules(g.rules, g.pos) if target == "quest" and g.rules is not None else None
    g.quest, g.control = session, target


def keys(g, i):
    """F1・F2・F3 を見て、画面の題に出す文を返す。何も無ければ None"""
    if g.slot is None:
        return None
    if i.hit[SWITCH] and not (i.hit[SAVE] or i.hit[LOAD]):
        try:
            switch(g, "quest" if g.control == "legacy" else "legacy")
            return "制御を切り替えました " + g.control
        except ValueError as e:
            return f"切り替えできません: {e}"
    if not (i.hit[SAVE] or i.hit[LOAD]):
        return g.slot.poll_save()
    # F3も入力処理の中で書き込み完了を待たない。
    notice = ""
    if g.slot.job is not None:
        if g.slot.job.is_alive():
            return "保存中です。完了後にもう一度押してください"
        # 通知する前に次のF2・F3が来ても、waitで前の保存の警告を消さない。
        if g.slot.warning:
            notice = f"前回の保存（{g.slot.warning}）。"
    try:
        if i.hit[SAVE]:
            g.slot.save(g)
            return notice + "保存中…"
        slot = g.slot
        skipped = slot.load(g)
        message = "旧保存から再開しました" if slot.from_legacy else "再開しました"
        return notice + message + (f"（使えない保存 {len(skipped)} 件をとばしました）" if skipped else "")
    except (saves.SaveError, ValueError, OSError) as e:
        return notice + ("保存できません: " if i.hit[SAVE] else "再開できません: ") + str(e)
