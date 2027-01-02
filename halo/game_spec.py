# Copyright (c) 2026 Lida
"""ゲームの設計値。配布前の検査と実行時で同じ規則を使う。"""
if __package__:
    from .spec import N, E, C, SpecError, _number, table
else:  # python halo/release_audit.py
    from spec import N, E, C, SpecError, _number, table

GAME = {"time": N(0, 3600, 0, "制限時間 秒（0 は無し）"), "life": N(1, 9, 3, "体力（相手に触れてよい数）"), "seed": N(0, 9999, 1, "散らばり方の種")}
GAME["gait_lead"] = N(0, 1, 0, "歩行と走行の切替時に胸と腕を先行させる割合")
GOAL = {"collect": N(1, 200, None, "集める数"), "defeat": N(1, 60, None, "倒す数"), "survive": N(1, 3600, None, "逃げ切る秒")}
PLACE = {"count": N(1, 60, 1, "数")}
ITEM = {"kind": E(["gem", "star", "flower", "heart"], "gem", "集める物（heart は体力が1戻り、集めた数には入らない）"), "color": C(None, "色"), "size": N(.3, 3, 1, "大きさ（倍）")} | PLACE
FOE = {"kind": E(["slime", "ghost"], "slime", "相手"), "color": C(None, "色"), "size": N(.4, 3, 1, "大きさ（倍）"), "speed": N(.1, 5, 1.7, "追う速さ m/秒（歩き 1.3、走り 3.2）"), "sight": N(0, 40, 6, "気づく距離 m（0 は追わない）")} | PLACE
COLORS = dict(gem="#4fc3ff", star="#ffd24a", flower="#ff8fb8", heart="#ff5a78", slime="#6fd08c", ghost="#c9b8ff", portal="#7ce8ff", talk="#ffe28a", notice="#ffd27a"); TOP = {"title", "start", "goal", "items", "foes", "portals", "talks", "scene"} | set(GAME)
PORTAL = {"radius": N(.3, 10, 1.1, "反応する半径 m"), "color": C(None, "色"), "require_done": ("bool", None, None, False, "目標達成後に有効にする"), "once": ("bool", None, None, True, "1度だけ反応する")}
TALK = {"kind": E(["talk", "notice"], "talk", "種類（talk は会話枠、notice は短い通知）"), "radius": N(.3, 10, 1.4, "反応する半径 m"), "duration": N(.5, 30, 3.5, "1行の表示秒"), "color": C(None, "色"), "once": ("bool", None, None, True, "1度だけ反応する"), "auto": ("bool", None, None, True, "近づくと自動で開く"), "require_done": ("bool", None, None, False, "目標達成後に有効にする")}


def _integer(path, value):
    """table で範囲を確かめた数値。1.0 は受け入れ、端数は切り捨てない。"""
    if int(value) != value:
        raise SpecError(f"{path}: 整数が必要です")
    return int(value)


def _xy(path, v):
    if not isinstance(v, (list, tuple)) or len(v) != 2 or not all(_number(x) and abs(x) <= 250 for x in v): raise SpecError(f"{path}: [x, y] を m で書いてください（−250〜250）")
    return [float(x) for x in v]


def _spread(path, q, rules):
    if not isinstance(q, dict): raise SpecError(f"{path}: オブジェクトで書いてください")
    more = {"at", "around", "radius"}; o = table(path, rules, {k: v for k, v in q.items() if k not in more}); o["around"] = _xy(f"{path}.around", q.get("around", [0, 0])); r = q.get("radius", [3, 12])
    if not isinstance(r, (list, tuple)) or len(r) != 2 or not all(_number(x) for x in r) or not 0 <= r[0] < r[1] <= 200: raise SpecError(f"{path}.radius: [内側, 外側] を m で書いてください")
    o["radius"] = [float(x) for x in r]; a = q.get("at")
    if a is not None:
        if not isinstance(a, list) or not a: raise SpecError(f"{path}.at: [[x, y], …] で書いてください")
        a = [_xy(f"{path}.at[{i}]", v) for i, v in enumerate(a)]; o["count"] = len(a)
        if "count" in q and q["count"] != len(a): raise SpecError(f"{path}: at の数（{len(a)}）と count（{q['count']}）が違います")
    o["at"] = a; o["count"] = _integer(f"{path}.count", o["count"]); return o


def _check_portals(raw):
    if not isinstance(raw, list): raise SpecError("game.portals: 配列で書いてください")
    out = []
    for i, q in enumerate(raw):
        p = f"game.portals[{i}]"
        if not isinstance(q, dict): raise SpecError(f"{p}: オブジェクトで書いてください")
        more = {"at", "target", "stage", "next_stage", "to", "spawn", "label"}
        o = table(p, PORTAL, {k: v for k, v in q.items() if k not in more})
        if "at" not in q: raise SpecError(f"{p}.at: [x, y] が必要です")
        o["at"] = _xy(f"{p}.at", q["at"])
        tgt = q.get("target", q.get("next_stage", q.get("stage", q.get("to"))))
        if tgt is not None and (not isinstance(tgt, str) or not tgt.strip() or len(tgt) > 120):
            raise SpecError(f"{p}.target: 1〜120文字の文字で書いてください")
        o["target"] = tgt.strip() if isinstance(tgt, str) else None
        o["spawn"] = _xy(f"{p}.spawn", q["spawn"]) if q.get("spawn") is not None else None
        lbl = q.get("label", "")
        if not isinstance(lbl, str) or len(lbl) > 40: raise SpecError(f"{p}.label: 40文字以内の文字で書いてください")
        o["label"] = lbl
        o["color"] = o["color"] or COLORS["portal"]
        out.append(o)
    return out


def _check_talks(raw):
    if not isinstance(raw, list): raise SpecError("game.talks: 配列で書いてください")
    out = []
    for i, q in enumerate(raw):
        p = f"game.talks[{i}]"
        if not isinstance(q, dict): raise SpecError(f"{p}: オブジェクトで書いてください")
        more = {"at", "id", "speaker", "text", "choices", "visits", "when"}
        o = table(p, TALK, {k: v for k, v in q.items() if k not in more})
        if "at" not in q: raise SpecError(f"{p}.at: [x, y] が必要です")
        o["at"] = _xy(f"{p}.at", q["at"])
        tid = q.get("id", f"talk{i}")
        if not isinstance(tid, str) or not tid.strip() or len(tid) > 40: raise SpecError(f"{p}.id: 1〜40文字の文字で書いてください")
        o["id"] = tid.strip()
        sp = q.get("speaker", "")
        if not isinstance(sp, str) or len(sp) > 24: raise SpecError(f"{p}.speaker: 24文字以内の文字で書いてください")
        o["speaker"] = sp
        txt = q.get("text")
        lines = [txt] if isinstance(txt, str) else txt
        if not isinstance(lines, list) or not lines or any(not isinstance(s, str) or not s.strip() or len(s) > 80 for s in lines):
            raise SpecError(f"{p}.text: 1〜80文字の文字か、その配列で書いてください")
        o["lines"] = [s.strip() for s in lines]
        o["color"] = o["color"] or COLORS[o["kind"]]
        o.update({k:q[k] for k in ("choices", "visits", "when") if k in q})
        out.append(o)
    if __package__:
        from .ga.story import validate
    else:
        from ga.story import validate
    validate(out, SpecError)
    return out


def check(g):
    """設計値の "game" を確かめ、足りない所を埋める"""
    if not isinstance(g, dict): raise SpecError("game: オブジェクトで書いてください")
    if set(g) - TOP: raise SpecError(f"game: 知らない項目 {', '.join(sorted(set(g) - TOP))}。使えるのは {', '.join(sorted(TOP))}")
    o = table("game", GAME, {k: v for k, v in g.items() if k in GAME})
    for key in ("life", "seed"):
        o[key] = _integer(f"game.{key}", o[key])
    o["title"] = g.get("title", "")
    if not isinstance(o["title"], str) or len(o["title"]) > 40: raise SpecError("game.title: 40文字以内の文字で書いてください")
    o["start"] = _xy("game.start", g.get("start", [0, 0]))
    for k, r in (("items", ITEM), ("foes", FOE)):
        if not isinstance(g.get(k, []), list): raise SpecError(f"game.{k}: 配列で書いてください")
        o[k] = [_spread(f"game.{k}[{i}]", q, r) for i, q in enumerate(g.get(k, []))]
    if "portals" in g: o["portals"] = _check_portals(g["portals"])
    if "talks" in g: o["talks"] = _check_talks(g["talks"])
    if "scene" in g:
        if __package__:
            from .ga.scene import check as check_scene
        else:
            from ga.scene import check as check_scene
        o["scene"] = check_scene(g["scene"], SpecError)
    q = g.get("goal")
    if not isinstance(q, dict) or not any(v is not None for v in q.values()):
        raise SpecError("game.goal: 勝つ条件を1つ以上書いてください（collect, defeat, survive, reach）")
    if set(q) - {"reach"} - set(GOAL): raise SpecError(f"game.goal: 使えるのは {', '.join(GOAL)}, reach")
    o["goal"] = {k: v for k, v in table("game.goal", GOAL, {k: v for k, v in q.items() if k != "reach"}).items() if v is not None}
    if "reach" in q: o["goal"]["reach"] = _xy("game.goal.reach", q["reach"])
    for key in ("collect", "defeat"):
        if key in o["goal"]:
            o["goal"][key] = _integer(f"game.goal.{key}", o["goal"][key])
    have = sum(i["count"] for i in o["items"] if i["kind"] != "heart"); soft = sum(f["count"] for f in o["foes"] if f["kind"] == "slime")
    if o["goal"].get("collect", 0) > have: raise SpecError(f"game.goal.collect: {o['goal']['collect']:g} 個集める決まりですが、集める物は {have} 個しかありません")
    if o["goal"].get("defeat", 0) > soft: raise SpecError(f"game.goal.defeat: {o['goal']['defeat']:g} 体倒す決まりですが、倒せる相手（slime）は {soft} 体しかいません")
    if o["time"] and o["goal"].get("survive", 0) > o["time"]: raise SpecError("game.goal.survive: 制限時間 time より長くて、勝てません")
    return o
