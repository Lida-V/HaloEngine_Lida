# Copyright (c) 2026 Lida
"""体型の違う人に着せる。models/*.json のどれか1つに "fit" を書くと、同じ models/ の服の寸法を、書いた時の体（marks）の上の値として読む。
着る人の体を marks の体へ写し、その上で仕立ててから、逆に戻す。寸法を1つずつ書き直さなくてよい。

"fit": {"marks": {…}}      marks は、服の寸法を書いた体の目印（fit.marks_of で測る）
目印の差が 2mm 以内なら、写さずにそのまま使う。"""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np


def marks_of(base, but=()):
    """人物の体の目印。but は数えない部品（着ている服）"""
    from ..make import wear_pattern as w
    m = dict(w._measure(SimpleNamespace(rig=base.rig, face=base.face, landmarks=base.landmarks, parts={n: p for n, p in base.parts.items() if n not in but})))
    # 足：かかとを上げた立ち方の体でも、かかとからつま先までを測る（床に着いた所だけでは、つま先側しか測れない）
    F, V = base.rig.H[base.rig.i["Foot.L"]], base.face.V; q = V[(V[:, 2] < F[2] - .01) & (V[:, 1] > 0) & (np.abs(V[:, 1] - F[1]) < .08)]
    if len(q) > 20: m["foot"] = (float(q[:, 0].min()), float(base.rig.H[base.rig.i["Toes.L"]][0]), float(q[:, 0].max()))
    return m


class Tailor:
    def __init__(s, base, marks):
        s._maps(marks_of(base), marks); s.V = s.to(base.face.V); s.at = {n: s.to(base.rig.H[i]) for n, i in base.rig.i.items()}

    def _maps(s, mine, marks):
        from ..make.wear_pattern import body_map
        s.marks = mine, marks; s.w, s.p = body_map(SimpleNamespace(marks=mine)), body_map(SimpleNamespace(marks=marks))

    # 写像は中に関数を持っていて保存できない。目印だけを残し、読むときに作り直す（組み立ての途中を残す halo/core/stages.py のため）
    def __getstate__(s): return {k: v for k, v in vars(s).items() if k not in ("w", "p")}
    def __setstate__(s, q): vars(s).update(q); s._maps(*s.marks)

    def to(s, V): return s.p.back(s.w.to(V))
    def back(s, V): return s.w.back(s.p.to(V))

    def dress(s, p, stand=False):
        """仕立てた部品を、着る人の体へ戻す"""
        from ..core.geom import normals
        p.V = s.back(p.V); p.N = normals(p.V, p.T, p.weld if getattr(p, "weld", None) is not None else None)
        if getattr(p, "shell", None): p.shell = {**p.shell, "form": s.back(p.shell["form"]), "snug": s.back(p.shell["snug"])}


def far(a, b):
    """2つの目印の差（m）。いちばん大きいもの"""
    d = [np.abs(np.asarray(a[k], float) - np.asarray(b[k], float)).max() for k in a if a.get(k) is not None and b.get(k) is not None]; return max(d) if d else 0.


def written(folder):
    """作品の服に書いた fit → [(ファイル名, fit)]"""
    q = [(f.name, json.loads(f.read_text("utf8")).get("fit")) for f in sorted((Path(folder) / "models").glob("*.json"))]; return [x for x in q if x[1]]


def read(folder, base, q=None):
    """作品の服に fit があれば、写す道具を返す。q は written の結果（省くと読む）"""
    q = written(folder) if q is None else q
    if not q: return None
    if len(q) > 1: raise ValueError(f"fit は1つのファイルにだけ書いてください（{'・'.join(n for n, _ in q)}）")
    m = q[0][1].get("marks") if isinstance(q[0][1], dict) else None; need = {"knee", "hip", "waist", "bust", "shoulder", "neck", "chin", "top", "y_shoulder", "y_wrist"}
    if not isinstance(m, dict) or need - set(m): raise ValueError(f"{q[0][0]}: fit の marks に、目印 {'・'.join(sorted(need - set(m or {})))} がありません")
    mine = marks_of(base); return None if far(mine, m) < .002 else Tailor(base, m)
