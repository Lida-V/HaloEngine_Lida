# Copyright (c) 2026 Lida
"""限界の姿勢（limits.json）で止めた人物を、確認画面で回して見てもらう。画面の使い方と返事の形は、halo notes の --ask と同じ。

    python -m halo.rehearse projects/lida --ask 依頼.json
依頼.json の spots の pose に、限界の姿勢の名前（python -m halo.rehearse --list 限界）も書ける。体の動きの確認なので、見る所には、スカート・髪・羽などの上に着けた物を隠す組「上に着けた物」が自動で付く（"hide": [] と書けば着たまま）。
確認画面（halo/notes_ask.py）は変えず、人物を開く所で姿勢と組を足すだけ"""
import json
from pathlib import Path

OVER = "上に着けた物"


def poses(base, names, scale=1.):
    """{姿勢の名前: (D, P)}。姿勢まで曲げ終わった1コマ"""
    from . import limits
    from .takes import deepest
    out = {}
    for n in names: t = limits.solve(base, n, scale); f = deepest(t); out[n] = t.D[:, f:f + 1], t.P[:, f:f + 1]
    return out


def ready(q):
    """依頼を確かめて、体だけを見る組を足す → (依頼, 使う限界の姿勢)。q は変えない"""
    from . import limits
    spots = [dict(x) for x in q.get("spots", [])]; want = [n for n in dict.fromkeys(x.get("pose") for x in spots) if n and limits.known(n)]
    if not want: raise ValueError(f"spots の pose に、限界の姿勢がありません（使えるのは {'・'.join(limits.names())}）。ふつうの姿勢だけなら halo notes --ask を使ってください")
    for x in spots:
        if x.get("pose") in want: x.setdefault("hide", [OVER])
    return {**q, "spots": spots}, want


def run(folder, ask, hours=12., show=False, say=print):
    """画面を出して返事を待つ → 返事。ask は依頼の JSON の場所か、中身"""
    import tempfile
    from .. import notes, notes_ask
    from . import look
    q, want = ready(json.loads(Path(ask).read_text("utf8")) if isinstance(ask, (str, Path)) else ask); real = notes.Scene

    class Bent(real):
        def __init__(s, *a, **k):
            super().__init__(*a, **k); s.poses = {**s.poses, **poses(s.base, want, s.scale)}; s.more = {**s.more, OVER: sorted({p for g in look.hide_for(s, "体") for p in s.sets[g]})}

    with tempfile.TemporaryDirectory() as t:
        f = Path(t) / "依頼.json"; f.write_text(json.dumps(q, ensure_ascii=False), "utf8"); notes.Scene = Bent
        try: return notes_ask.run(folder, f, None, hours, show, say)
        finally: notes.Scene = real
