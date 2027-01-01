# Copyright (c) 2026 Lida
"""python -m halo overlap の段取り。途中の結果は work/overlap/<作品>/<組>/ に残し、入力が変わった段から先だけをやり直す"""
import json, os, sys, time
from contextlib import contextmanager
from pathlib import Path
import numpy as np
from ..notes import folder_of
from . import check, limb, person, rest, scene, show, solver, view
from .sheet import Axis, cut
from .spec import SKIN, cloths, read
ROOT = Path(__file__).resolve().parents[2]
FAR = 40.      # 立ち姿をほどくのに、布がこれ（mm）より動いたら、形が変わったとみなして止める


def say(*a): print(*a, file=sys.stderr, flush=True)      # 途中経過。結果の JSON は標準出力へ


def code():
    """計算の中身が変わったら、残した結果を使わない"""
    f = Path(__file__).parent; return [person.key((p.read_text("utf8"))) for p in (f / "sheet.py", f / "rest.py", f / "hard.py", f / "limb.py", f / "scene.py", f / "cling.py", f / "solver.py", f / "show.py", solver.CODE)]


class Work:
    def __init__(s, project, groups=None, file=None, out=None, fresh=False):
        s.folder = folder_of(project); s.file = file; s.J, L = read(s.folder); lost = set(groups or ()) - {g["name"] for g in L}
        if lost: raise ValueError(f"overlap.json に組「{'・'.join(sorted(lost))}」がありません（あるのは {'・'.join(g['name'] for g in L)}）")
        s.fresh = fresh; s.done = set(); s.out = Path(out) if out else ROOT / "work/overlap" / s.folder.name; s.p = person.load(s.folder, file); s.b = s.p.base; s.J, s.every = read(s.folder, s.b); s.groups = [g for g in s.every if not groups or g["name"] in groups]; s.who = person.stamp(s.folder, file); s.code = code(); s.moves = {}

    def dir(s, *a): d = s.out.joinpath(*a); d.mkdir(parents=True, exist_ok=True); return d

    def keep(s, f, key, make):
        """印 key が同じなら f を読む。違えば make() で作って残す → {名前: 配列}, 覚え書き"""
        note = f.with_suffix(".json")
        if f.is_file() and note.is_file() and (not s.fresh or f in s.done):
            q = json.loads(note.read_text("utf8"))
            if q["key"] == key:
                with np.load(f) as z: return {k: z[k] for k in z.files}, q["note"]
        t = time.time(); A, n = make(); n = {**n, "秒": round(time.time() - t, 1)}; me = f".{os.getpid()}.tmp"; np.savez(f.with_name(f.name + me + ".npz"), **A); note.with_name(note.name + me).write_text(json.dumps(dict(key=key, note=n), ensure_ascii=False, indent=1), "utf8"); note.unlink(missing_ok=True); os.replace(f.with_name(f.name + me + ".npz"), f); os.replace(note.with_name(note.name + me), note); s.done.add(f); return A, n

    def axis(s, g): return Axis(s.b, g["axis"])

    def solid(s, g, S, at="V"):
        """ほどく相手 {布: [点, 面]}。order に「体」があれば肌も入れる"""
        o = {n: [S[n][at].copy(), S[n]["T"]] for n in cloths(g)}
        if any(SKIN in x for x in g["order"]):
            L = scene.skin(s.b, g, S); o[SKIN] = [np.concatenate([p.V for p, _ in L]), np.vstack([t + a for (_, t), a in zip(L, np.cumsum([0] + [len(p.V) for p, _ in L]))])]
        return o

    def still(s, g): return (tuple(g["still"]) if g["rest_still"] == "keep" else ()) + (SKIN,)

    def stand(s, g):
        """立ち姿をほどく → ({布: dict(k, T, R, V)}, 覚え書き)"""
        S = scene.sheets(s.b, g); key = person.key(s.who, s.code[:2], {k: g[k] for k in ("move", "still", "hard", "order", "rest_still", "axis", "skin", "skin_with", "fine")})

        def make():
            A = s.solid(g, S, "R"); before = rest.left(A, s.still(g)); after = rest.untie(A, g["order"], s.axis(g), s.still(g), g["still"], say=say) if before else {}
            blocks = [f"{a}×{c}" for a, c in after if not (a in g["still"] and c in g["still"])]; far = {n: round(float(np.linalg.norm(A[n][0] - S[n]["R"], axis=1).max() * 1000), 2) for n in cloths(g)}; blocks += [f"{n}（{v:.0f} mm 動いた）" for n, v in far.items() if v > FAR]; return {n: A[n][0] for n in cloths(g)}, dict(前=table(before), 後=table(after), 解けない組=blocks, 動いた最大mm=far)
        A, note = s.keep(s.dir(g["name"]) / "rest.npz", key, make)
        for n in S: S[n]["V"] = A[n]
        return S, note

    def motion(s, name, file=None):
        """→ (元の動き, 計算に使う動き, 覚え書き)"""
        if name in s.moves: return s.moves[name]
        table_ = s.J["moves"]; f = s.dir("動き") / f"{name}.npz"

        def make():
            if file:
                with np.load(file) as z: return dict(D=z["D"], P=z["P"]), {"元": str(file)}
            say(f"動きを解く {name}"); D, P = person.solve(s.p, name, table_); return dict(D=D, P=P), {}
        A, note = s.keep(f, person.key(s.who, name, table_.get(name), [str(file), Path(file).stat().st_mtime_ns] if file else None), make); now = after = person.Motion(s.b, A["D"], A["P"]); o = s.J["open"]
        if o and name not in o["except"]:
            def part():
                C = {}
                for g in s.every:
                    S = scene.sheets(s.b, g)
                    if set(cloths(g)) & set(o["need_mm"]): C.update({n: (cut(scene.source(s.b, g, n), S[n]["k"]), S[n]["T"]) for n in S})
                m, q = limb.spread(now, o["bones"], C, {n: v / 1000 for n, v in o["need_mm"].items()}, o["most_deg"], say=say); return dict(D=m.D, P=m.P), dict(離した骨=q)
            B, q = s.keep(f.with_name(f"{name}_離す.npz"), person.key(s.who, note, person.key(A["D"].tobytes().hex()[:4000], float(A["P"].sum())), o, s.code[3]), part); after = person.Motion(s.b, B["D"], B["P"]); note = {**note, **q}
        s.moves[name] = now, after, note; return s.moves[name]

    def run(s, g, name, file=None):
        """ほどく → 解く → 表示用へ戻す → ({部品: 位置}, 立ち姿, 覚え書き)"""
        now, m, mn = s.motion(name, file); S, rn = s.stand(g); d = s.dir(g["name"], name); base = person.key(s.who, g, s.code, float(m.P.sum()), float(m.D.sum()), len(m))

        def make():
            if rn["解けない組"]: raise ValueError(f"組「{g['name']}」の立ち姿に、ほどけない重なりが残っています：{'・'.join(rn['解けない組'])}。overlap.json の order（内外の順）を見直してください")
            c, note = scene.build(s.b, g, S, s.axis(g), m, say); Y, q = solver.solve(c, g["solver"], say, check=False)
            if not q.get("有限", True): raise RuntimeError(f"計算の結果に、数でない値があります：{q}")
            O, th = show.show(s.b, g, S, c, Y, m, say); return O, dict(場面=note, 計算=q)
        Y, note = s.keep(d / "show.npz", base, make); return Y, S, dict(動き=mn, 立ち姿=rn, **note)


def table(o): return {f"{a}×{c}": dict(組=v[0], mm=round(v[1], 1), 深さmm=round(v[2], 2)) for (a, c), v in sorted(o.items(), key=lambda x: -x[1][1])}


def stand(w, untie=False):
    """立ち姿の重なりを測る（untie ならほどく）"""
    r = {}
    for g in w.groups:
        if untie: _, r[g["name"]] = w.stand(g)
        else: S = scene.sheets(w.b, g); r[g["name"]] = dict(布={n: len(S[n]["k"]) for n in S}, 重なり=table(rest.left(w.solid(g, S, "R"), w.still(g))))
    return dict(ok=not untie or not any(q["解けない組"] for q in r.values()), checked=untie, scope="rest", 立ち姿=r)


def run(a):
    """命令の入り口"""
    w = Work(a.project, a.group, a.person, a.out, a.fresh)
    if not a.move:
        if a.motion: raise ValueError("--motion は、--move 名前 と一緒に使ってください")
        return stand(w, a.untie)
    if a.motion and len(a.move) > 1: raise ValueError("--motion を使うときは、--move の名前は1つにしてください")
    r, ok = {}, True
    for name in a.move:
        Y, G, note = {}, {}, {}
        for g in w.groups: y, S, n = w.run(g, name, a.motion); G[g["name"]] = S, y; Y.update(y); note[g["name"]] = n
        now, after, _ = w.motion(name, a.motion); T = {}
        for g in w.groups: T.update({n: p.T for n, p in show.parts_of(w.b, g).items()})
        q = {}; fr = [int(x) for x in a.picture.split(",")] if a.picture else None; out = dict(検査=q)
        if fr and (bad := [f for f in fr if not 0 <= f < len(now)]): raise ValueError(f"コマ {bad} がありません（{name} は 0〜{len(now) - 1}）")
        if not a.no_check:
            for g in w.groups:
                S, y = G[g["name"]]; other = {n: (Y[n], T[n]) for n in Y if n not in y}; c = check.compare(w.b, g, S, now, after, y, a.every, other=other, say=say); c = check.judge(c, note[g["name"]]["計算"]); q[g["name"]] = c; ok &= c["判定"] != "不合格"; (w.dir(g["name"], name) / "report.json").write_text(json.dumps({**note[g["name"]], "検査": c}, ensure_ascii=False, indent=1), "utf8")
        for g in w.groups if a.picture or a.film else ():
            v = view.angles(g, name, now); d = w.dir(g["name"], name); L = list(range(len(now))) if a.film else fr; pics = view.titled(view.draw(w.p, w.groups, Y, now, after, v, L, say=say), name, v)
            if a.film: out.setdefault("動画", {})[g["name"]] = view.movie(d / f"{name}.mp4", pics)
            if fr or a.film: out.setdefault("図", {})[g["name"]] = view.picture(d / f"{name}.jpg", [pics[L.index(f)] for f in (fr or L[:: max(len(L) // 6, 1)])])
        out["計算"] = {k: n["計算"] for k, n in note.items()}; r[name] = out
    return dict(ok=bool(ok), checked=not a.no_check, scope="overlap", 動き=r, 結果の場所=str(w.out))
