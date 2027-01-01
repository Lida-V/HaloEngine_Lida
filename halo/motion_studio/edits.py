# Copyright (c) 2026 Lida
"""MP27。画面なしで直接編集を試し、設計へ重ねる命令。画面の操作と同じ direct・derive を通る。

    python -m halo motion-studio 作品 --plan 設計.json --where 30               部位の位置と、守る条件を読む
    python -m halo motion-studio 作品 --plan 設計.json --edit 編集.json --init 新しい設計.json
    python -m halo motion-studio 作品 --plan 設計.json --drop e2 --init 新しい設計.json
"""
import json
from pathlib import Path

import numpy as np

from .. import film
from . import design
from . import fingers
from .direct import Direct, LABEL, Refused, TIPS


def read(text):
    """ファイルか JSON の文字列。1つでも一覧でもよい"""
    text = str(text)
    raw = text if text.lstrip()[:1] in ("{", "[") else Path(text).read_text("utf-8-sig")
    data = json.loads(raw)
    if isinstance(data, dict):
        data = data["edits"] if "edits" in data else [data]
    if not isinstance(data, list):
        raise ValueError("編集は JSON のオブジェクトか一覧です")
    return data


def merge(old, new):
    """同じ id は置き換え、無い id は後ろへ足す。id を省いた編集には空いた番号を付ける"""
    out = [dict(e) for e in old]
    at = {e.get("id"): i for i, e in enumerate(out)}
    for e in new:
        e = dict(e)
        if "id" not in e:
            e["id"] = next(f"e{n}" for n in range(1, len(out)+2) if f"e{n}" not in at)
        if e["id"] in at:
            out[at[e["id"]]] = e
        else:
            at[e["id"]] = len(out)
            out.append(e)
    return out


def where(core, f, edits=()):
    """f コマ目の部位の位置と、動かすときに守る条件"""
    states, _, _ = core.states(core.check(list(edits)))
    out = {}
    for name, r in core.roles.items():
        if not 0 <= f < r.p.F:
            raise ValueError(f"コマは 0〜{r.p.F-1}")
        D, P, _ = states[name]
        a, n = r.cut(f)
        parts = {k: dict(name=LABEL[k], m=r.tip(P, k, f).round(4).tolist()) for k in (*TIPS, "Pelvis", "gaze")}
        parts["gaze"]["name"] = "頭（視線の始点）"
        for sd in "LR":
            parts["Foot."+sd]["support"] = bool(r.touch[sd][f])
            parts["Hand."+sd]["held"] = bool(r.held["Hand."+sd][f])
        shape = {}
        for k in fingers.PARTS:                 # いまの指の角度。finger の bend・spread は、ここへ足す量
            if all(b in r.sk.i for b in fingers.bones(k)):
                v, w = fingers.angles(r.sk.rig, D[:, [f]], k)
                shape[k] = dict(name=LABEL[k], bend=v[:, 0].round(1).tolist(), spread=round(float(w[0]), 1))
        out[name] = dict(fingers=shape, main=name == core.main, cut=[a, a+n-1], parts=parts,
                         support={sd: spans(r.touch[sd]) for sd in "LR"},
                         held={h: spans(v) for h, v in r.held.items() if v.any()}, protect=r.protect)
    return out


def spans(mask):
    from .derive import runs
    return [[a, b-1] for a, b in runs(mask)]


def command(a, plan):
    """--where・--edit・--drop。解けない編集は、設計を書かずに理由を返す"""
    from .session import solve
    old = plan.get("edits", [])
    if a.drop:
        missing = set(a.drop)-{e.get("id") for e in old}
        if missing:
            raise ValueError("設計にない編集です "+", ".join(sorted(missing)))
        old = [e for e in old if e["id"] not in a.drop]
    new = merge(old, [e for text in a.edit or () for e in read(text)])
    path, c, d, authored, _ = design.compile_plan(a.project, dict(plan, edits=new))
    if a.init and a.init.exists():
        raise ValueError(f"既にある設計は上書きしません {a.init}")
    s, plans, main, dialogue = solve(path, c, d, False)
    core = Direct(s, plans, main, d["protect"])
    if a.where is not None:
        return dict(frame=a.where, fps=core.fps, frames=plans[main].F, roles=where(core, a.where, d["edits"]))
    from .derive import apply
    try:
        out, r = apply(s, plans, main, d, dialogue)
    except Refused as e:
        return dict(ok=False, error=str(e), refused=e.where, note="設計と元の動きは変えていません")
    r["changed"] = {n: [v[0], v[-1]] for n, v in r["changed"].items()}
    for q in r["derived"]:
        q.pop("contact_report", None)
    if a.init:
        design.save(a.init, dict(authored, edits=d["edits"]))
        r["plan"] = str(a.init)
    r["ok"] = r["ok"] and r.get("task_ok", True)
    return dict(edits_total=len(d["edits"]), **r,
                note="表面・布・出力の再検査は、この設計で試算すると行います")
