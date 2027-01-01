# Copyright (c) 2026 Lida
"""作画演出つきの Stage。カットの fx に書いた作画（halo/film/sakuga.py）を、描き終わった絵へ重ねる。
作画の指定が無い作品では、元の Stage と同じ絵になる。"""
from .film import sakuga
from . import stage


def split(shot, folder="."):
    """カット → (元の Stage に渡すカット, 作画の指定)。vfx の accent は、技の当たりの時刻と場所に置いた作画の指定に直す"""
    fx = list(shot.get("fx") or [])
    for q in shot.get("vfx") or []:
        if q.get("accent"):
            from .vfx.finish import accents
            fx += accents(q, folder)
    if len(fx) != len(shot.get("fx") or []): shot = dict(shot, fx=fx)
    mine = [q for q in fx if isinstance(q, dict) and q.get("type") in sakuga.KINDS]
    return (dict(shot, fx=[q for q in fx if q not in mine]), mine) if mine else (shot, mine)


def stops(mine):
    """インパクトフレームの間、動きと技を止める [[秒, 長さ]]"""
    return [[float(e.get("t", 0)), float(e.get("seconds", sakuga.KINDS["impact"][2]))] for e in mine if e["type"] == "impact" and e.get("hold", True)]


def validate(spec, cast=()):
    """組み立ての前に、作画の指定を全部調べる。cast: 会話の人物の名前"""
    from .film import effects
    shots = [(f"movie.shots[{i}]", q) for i, q in enumerate((spec.get("movie") or {}).get("shots", []))]
    stills = spec.get("stills") or []
    shots += [(f"stills[{k}]", q) for k, q in (stills.items() if isinstance(stills, dict) else enumerate(stills))]
    ids = {it.get("id"): it.get("count", 1) for it in (spec.get("world") or {}).get("items") or [] if isinstance(it, dict) and it.get("id")}
    for path, q in shots:
        if q.get("stretch"):
            effects.validate_stretch(q["stretch"], f"{path}.stretch")
            if not spec.get("character"):
                raise ValueError(f"{path}.stretch: 人物が必要です")
        if q.get("smear"):
            effects.validate_smear(q["smear"], f"{path}.smear")
            if not spec.get("character"):
                raise ValueError(f"{path}.smear: 人物が必要です")
        for n, e in enumerate(q.get("fx") or []):
            if sakuga.check(e, f"{path}.fx[{n}]") and not spec.get("character") and e["type"] not in ("cross", "bolt", "ring", "crack", "impact", "kanada", "rush"):
                raise ValueError(f"{path}.fx[{n}]: {e['type']} には人物が必要です")
            if isinstance(e, dict) and isinstance(e.get("front"), (list, tuple)):
                for name in e["front"]:
                    head, _, k = name.partition(":")
                    if head not in ids or k and not (k.isdigit() and int(k) < ids[head]):
                        raise ValueError(f"{path}.fx[{n}].front: {name!r} という配置物はありません。使えるのは {', '.join(sorted(ids)) or '（id を付けた配置物が無い）'}")
            if isinstance(e, dict) and "who" in e and e.get("type") in sakuga.KINDS and e["who"] not in cast:
                raise ValueError(f"{path}.fx[{n}].who: {e['who']!r} はいません。" + (f"使えるのは {', '.join(cast)}" if cast else "who は会話の動画（halo.dialogue）だけで使えます"))


class Stage(stage.Stage):
    own_swing = False                               # 髪と裾を後で自分で揺らす場面（会話・演技）は True
    company = None                                  # 会話の相手（halo.dialogue の Company）
    def __init__(s, spec, *a, cast=(), **k):
        validate(spec, cast)
        super().__init__(spec, *a, **k)

    def plan(s, shots, fps, size):
        pairs = [split(q, s.folder) for q in shots]
        rows, halt = [], {}
        for k, (a, b) in enumerate(pairs):
            if h := stops(b):
                own = a.get("timing") or {}
                rows.append(dict(a, timing=dict(own, holds=[*(own.get("holds") or []), *h])))
                halt[k] = h
            else: rows.append(a)
        from .dressing import scene as dressing
        worn = dressing.used(rows)                  # 服の着脱（撮り置き）
        P = super().plan([dressing.plain(q) for q in rows] if worn else rows, fps, size)
        from .swing import walk
        P = walk(s, P)                              # 歩き・走りで、取り込んだ人物の髪と裾を揺らす
        if worn: P = dressing.apply(s, P, rows)
        from .film import effects
        P.halt = {P.cams[k].start: effects.clock([dict(shots[k], timing=dict(holds=h))], fps) for k, h in halt.items()}      # 技の時刻も同じだけ止めて追いつかせる
        P.drawn = [b for _, b in pairs]
        P.stretch = effects.stretch_track(P.shots, fps, s.rig, P.D, P.P, P.root) if s.base else None
        P.smear = effects.smear_track(P.shots, fps, s.rig, P.D, P.P, P.root) if s.base else None
        return P

    def _batchable(s, P):
        # 残像は以前の姿勢を描き直す。前後のコマを使う演出や非剛体変形は先行させない。
        return (getattr(s.draw, "__func__", None) is Stage.draw and not s.company
                and not any(getattr(P, "drawn", None) or ())
                and not getattr(P, "stretch", None)
                and not getattr(P, "smear", None))

    def _picture(s, P, f, *a):
        if getattr(P, "dress", None): P.dress.draw(s, P, f)
        return super()._picture(P, f, *a)

    def draw(s, P, f, size=None, look=None):
        if s.company: s.company.pose(f)             # 残像は前のコマも描くので、相手の姿勢もそのコマに合わせる
        st = getattr(P, "stretch", None)
        sm = getattr(P, "smear", None)
        has_deform = bool(
            s.base and s.R is not None and (
                (st is not None and 0 <= f < len(st) and st[f] is not None)
                or (sm is not None and 0 <= f < len(sm) and sm[f] is not None)
            )
        )
        n = next(k for k, c in enumerate(P.cams) if c.start <= f < c.start + c.n)
        c = P.cams[n]
        if has_deform:
            from .film import effects
            q = P.shots[n]
            i = f - c.start
            M = effects.apply_deform(
                s.rig.matrices(P.D, P.P, f, P.root[f]), s.rig, P, q, f,
                eye=c.eye[i], include_foreshorten=True,
            )
            orig_frame = s.R.frame
            def _frame_with_deform(*a, **kw):
                s.R.bones(M)
                return orig_frame(*a, **kw)
            s.R.frame = _frame_with_deform
            try:
                img = super().draw(P, f, size, look)
            finally:
                s.R.frame = orig_frame
        else:
            img = super().draw(P, f, size, look)
        if not any(getattr(P, "drawn", None) or ()): return img
        if not P.drawn[n]: return img
        return sakuga.draw(s, P, f, img, c, f - c.start, P.shots[n], P.drawn[n], look or s.look)
