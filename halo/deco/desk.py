# Copyright (c) 2026 Lida
"""飾りを付けた人物の机（服の直しまで当てた sew.desk.Sewing に、deco.json の飾りと、あれば hair.json の髪を足した物）。約8秒かかるので、形だけ見るときは view.py を使う"""
import numpy as np
from ..sew.desk import Sewing
from . import data, make, spread


def hang(s, folder=None):
    """組み上がった机 s に、飾りを部品として足す → 名前。体の骨の番号は変わらない"""
    names = make.wear(s.shot.b, folder or s.folder); [_own(s, s.shot.b.parts[k]) for k in names]; return names


def _own(s, p):
    b, h = s.shot.b, s.shot; n = len(h.V); b.parts[p.name] = p; s.made = (*s.made, p.name); h.st.R.add(p, b.rig.i); s.parts.append((p.name, p)); h.names.append((p.name, p.name)); h.V = np.concatenate([h.V, p.V]); h.T = np.concatenate([h.T, np.asarray(p.T) + n]); h.id = np.concatenate([h.id, np.full(len(p.T), len(h.names) - 1)]); s.all = (h.T, h.id); s.worn = None; h.keys = {k: np.concatenate([v, np.zeros((len(p.V), 3))]) for k, v in h.keys.items()}


class DecoDesk(Sewing):
    hair = True

    def models(s):
        super().models(); s.deco = hang(s); f = s.folder / "hair.json"
        if s.hair and f.exists(): from .. import hair; _own(s, hair.Hair(s.shot.b, hair.load(f)).part())

    def open(s, sheet, amount=0., beat=None):
        """羽を開き具合 amount（-1 閉じる・0 立ち姿・1 開く）の形にする"""
        s.ready(sheet); D, P, root = s.shot.pose; s.stood = getattr(s, "stood", None) or (D.copy(), P.copy()); D, P = s.stood[0].copy(), s.stood[1].copy()
        for q in data.load(s.folder)["飾り"]:
            if q["種類"] == "翼" and not q.get("隠す"): spread.apply(s.shot.b.rig, D, P, q, amount, 0., beat)
        s.shot.pose = (D, P, root)
