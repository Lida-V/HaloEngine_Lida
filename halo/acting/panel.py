# Copyright (c) 2026 Lida
"""Motion Studio の「役・感情・疲労」の入力欄。人物ごとに、役と感情を別々に替える。"""
from copy import deepcopy
import tkinter as tk
from tkinter import ttk

from . import fatigue, roles
from ..ui import theme as T
from ..ui.widgets import HaloSlider

NONE = "指定なし"
OWN = "（設計JSONの値）"
STAY = "なし"


def people(plan):
    if plan.get("dialogue"):
        return list(plan["dialogue"]["人物"])
    spec = plan.get("acting") or {}
    return [next((w for k in ("役", "感情", "疲労") for w in spec.get(k, {})), "主役")]


def read(spec, who):
    """入力欄の値。画面で表せない指定は OWN と表示し、触らなければそのまま残す。"""
    role = (spec.get("役") or {}).get(who, {})
    mood = (spec.get("感情") or {}).get(who, [])
    tired = (spec.get("疲労") or {}).get(who, {})
    traits = role.get("性格", NONE)
    steps = tired.get("経過", [])
    simple = len(steps) in (1, 2) and "回数" in steps[0] and "手" not in steps[0] and (len(steps) == 1 or "休止秒" in steps[1])
    return dict(性格=traits if isinstance(traits, str) else OWN, 役の強さ=role.get("強さ", 1.),
                感情=NONE if not mood else mood[0]["型"] if len(mood) == 1 else OWN, 感情の強さ=mood[0].get("強さ", 1.) if len(mood) == 1 else 1.,
                土台=mood[0].get("土台", STAY) if len(mood) == 1 else OWN if mood else STAY,
                回数=(steps[0]["回数"] if simple else OWN if steps else ""), 休止秒=steps[1]["休止秒"] if simple and len(steps) == 2 else "",
                部位=tired.get("部位", "腕"), 疲労の量=tired.get("量", 1.))


def write(spec, who, v):
    """1人ぶんの入力を指定へ戻す。指定なしにした項目だけを消す。"""
    d = deepcopy(spec)
    def put(key, value):
        rows = d.setdefault(key, {})
        if value:
            rows[who] = value
        else:
            rows.pop(who, None)
        if not rows:
            d.pop(key)
    role = dict((spec.get("役") or {}).get(who, {}))
    if v["性格"] == NONE:
        role.pop("性格", None)
        if not role.get("癖"):
            role = {}
    else:
        if v["性格"] != OWN:
            role["性格"] = v["性格"]
        role["強さ"] = float(v["役の強さ"])
    put("役", role)
    if v["感情"] != OWN:
        old = (spec.get("感情") or {}).get(who, [])
        row = dict(old[0]) if len(old) == 1 and old[0]["型"] == v["感情"] else {}
        put("感情", None if v["感情"] == NONE else [dict(row, 型=v["感情"], 強さ=float(v["感情の強さ"]))])
        for row in d.get("感情", {}).get(who, []):
            if v["土台"] in (STAY, OWN):
                row.pop("土台", None)
            else:
                row["土台"] = v["土台"] if v["土台"] == "自動" or v["感情"] == (old[0]["型"] if old else None) else "自動"      # 感情を替えたら、前の感情の土台は使えない
    if v["回数"] != OWN:
        row = dict((spec.get("疲労") or {}).get(who, {}))
        if str(v["回数"]).strip():
            steps = [dict(回数=float(v["回数"]))]
            if str(v["休止秒"]).strip():
                steps.append(dict(休止秒=float(v["休止秒"])))
            put("疲労", dict(row, 経過=steps, 部位=v["部位"], 量=float(v["疲労の量"])))
        else:
            put("疲労", None)
    return d


def show(desk, modal, field):
    """desk: 編集机。「反映」を押したときだけ設計へ戻す。"""
    names = people(desk.plan)
    state = dict(spec=deepcopy(desk.plan.get("acting") or {}), who=names[0])
    def keep():
        state["spec"] = write(state["spec"], state["who"], {k: x.get() for k, x in inputs.items()})
    def apply():
        keep()
        gain = {k: round(x.get(), 2) for k, x in gains.items() if abs(x.get()-1) > .004}
        spec = {k: v for k, v in state["spec"].items() if k != "影響" and v}
        if gain and spec:
            spec["影響"] = gain
        desk.attach("acting", spec or None)
    win = modal(desk.root, "役・感情・疲労", apply)
    box = ttk.Frame(win, padding=12)
    box.pack()
    who = field(box, "人物", names[0], names)
    inputs = {}
    for k, label, choice in [("性格", "役の性格", [NONE, *roles.ROLES]), ("役の強さ", "役の強さ  0〜1.5", None),
                             ("感情", "いまの感情", [NONE, *roles.EMOTION]), ("感情の強さ", "感情の強さ  0〜1.5", None),
                             ("土台", "感情に合う動きを選ぶ", [STAY, "自動"]),
                             ("回数", "疲労　作業の回数", None), ("休止秒", "疲労　その後の休止 秒", None),
                             ("部位", "疲労の部位", list(fatigue.BODY)), ("疲労の量", "疲労の量  0〜1.5", None)]:
        inputs[k] = field(box, label, "", choice)
    gains = {}
    head = ttk.Frame(box)
    head.pack(fill="x", pady=(12, 4))
    tk.Label(head, text="◆", bg=T.BG, fg=T.CRYSTAL, font=T.brand_font(8, "bold")).pack(side="left", padx=(0, 5))
    tk.Label(head, text="影響の強さ（全員に共通。0 で元の動きに戻る）", bg=T.BG, fg=T.HALO,
             font=T.ui_font(9, "bold")).pack(side="left")
    for k in roles.CHANNELS:
        row = ttk.Frame(box)
        row.pack(fill="x", pady=1)
        ttk.Label(row, text=k, width=12).pack(side="left")
        gains[k] = tk.DoubleVar(win, value=state["spec"].get("影響", {}).get(k, 1.))
        text = tk.Label(row, width=5, bg=T.BG, fg=T.CRYSTAL_BRIGHT, font=T.mono_font(9), anchor="e")
        HaloSlider(row, from_=0, to=1.5, resolution=0.01, variable=gains[k], height=26, bg=T.BG,
                   command=lambda _, k=k, t=text: t.config(text=f"{gains[k].get():.2f}")).pack(
            side="left", fill="x", expand=True)
        text.config(text=f"{gains[k].get():.2f}")
        text.pack(side="left")
    def load():
        for k, v in read(state["spec"], state["who"]).items():
            inputs[k].set(str(v))
    def change(*_):
        if who.get() in names and who.get() != state["who"]:
            keep()
            state["who"] = who.get()
            load()
    who.trace_add("write", change)
    load()
    return win, inputs, gains, who
