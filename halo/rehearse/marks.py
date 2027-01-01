# Copyright (c) 2026 Lida
"""動かして見つけた崩れを、確認画面の自動の印（halo notes --round）と、そのコマの姿勢にする。印を押すと、崩れたコマの姿で開く"""
import json

import numpy as np

from . import link, run

FIND = "動き"
MOST = 6


def _last(folder):
    """今の設定で確かめた、前の結果。設定が変わっていたら使わない（古い崩れに印を付けない）"""
    p = run.HOME / folder.name / _stage(folder) / "last.json"
    if not p.is_file(): return None
    r = json.loads(p.read_text("utf8")); return r if r["stamps"] == link.stamps(folder) else None


def _stage(folder): return "服" if link.body_ok(folder)[0] == "OK" else "体"


def name(q): return f"{q['motion']} {q['frame']}"


def poses(folder):
    """崩れたコマの姿勢 {"しゃがむ 34": (D, P)}"""
    r = _last(folder); F = run._frames(run.HOME / folder.name / _stage(folder)) if r else {}; out = {}
    for q in (r or {}).get("found", []):
        k = (q["motion"], q["frame"])
        if q["state"] in (run.BAD, run.WARN) and k in F and len(out) < MOST * 2: D, P = F[k]; out[name(q)] = np.asarray(D, float)[:, None], np.asarray(P, float)[:, None]
    return out


def marks(eyes):
    from .. import notes_auto as A
    s = eyes.scene; r = _last(s.folder); out = []
    for q in (r or {}).get("found", []):
        if q["state"] not in (run.BAD, run.WARN) or not q["at"] or q["check"] == "曲げ" or len(out) >= MOST: continue      # 曲げは、前からある「検査」の印に出る
        p = s.base.parts.get(q["part"]) or s.base.face; at = np.asarray(q["at"], float)
        if np.linalg.norm(p.V - at[0], axis=1).min() > .02: p = s.base.face
        v = [int(np.linalg.norm(p.V - x, axis=1).argmin()) for x in at]; m = [dict(kind="pin", at=[A.spot(s, p.name, p, k) for k in v])]; c = at.mean(0); see = A.look_at(s, m, float(np.degrees(np.arctan2(c[1], c[0]))), pose=name(q) if name(q) in s.poses else "立ち", wide=.4)
        out.append(dict(find=FIND, key=f"{FIND}:{run.key(q)}", value=q["value"], text=q["text"], want="・".join(f"{f['file']}：{f['how']}" for f in q["fix"])[:120], marks=m, view=see, score=40. if q["state"] == run.BAD else 12.))
    return out


def join():
    """自動の印に「動き」を、確認画面に崩れたコマの姿勢を足す。何度呼んでも同じ"""
    from .. import notes as N, notes_auto as A
    A.FIND.setdefault(FIND, marks); A.LIMIT.setdefault(FIND, 0.); A.UNIT.setdefault(FIND, "")
    if not getattr(N.poses, "rehearse", False):
        was = N.poses
        def more(rig, folder): return {**was(rig, folder), **poses(folder)}
        more.rehearse = True; more.hips = getattr(was, "hips", False); N.poses = more
