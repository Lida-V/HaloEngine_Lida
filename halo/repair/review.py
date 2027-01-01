# Copyright (c) 2026 Lida
"""記録した直しの点検：1つ（左右の組は一緒に）ずつ外してみて、崩れが増えるか減るかを見る"""
import copy
import importlib
import os
import pickle
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ..bends.find import Pool as Workers
from ..core.geom import ROOT

LEAST = 1.      # 外したときの崩れの増え方・減り方が、これ以下なら「変わらない」とみなす（種類の重みを掛けた合計）【仮】
WORKS, IDLE, HARMS = "効いている", "効いていない", "悪くしている"


class Pool(Workers):
    """全部の直しを当てた人物を渡した計算役の集まり"""
    def __init__(s, kind, look, body, poses, workers):
        n = max(1, min(workers, len(poses), (os.cpu_count() or 2) - 2)); s.n = len(poses); s.d = Path(tempfile.mkdtemp(prefix="halo_review_")); f = s.d / "in.pkl"; o = copy.copy(look); o.last, o.found = [], []
        if kind == "bends": o.b = None
        else: o.whole = None
        with open(f, "wb") as h: pickle.dump((kind, o, body, poses), h, protocol=5)
        env = dict(os.environ, PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1"); s.log = open(s.d / "log.txt", "wb"); s.P = [subprocess.Popen([sys.executable, "-X", "utf8", "-m", "halo.repair.worker", str(f)], env=env, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=s.log) for _ in range(n)]

    def look(s, sets):
        """sets 外した形ごとの、違う部品 → 姿勢ごとの (全部当てた形の崩れ, [外した形の、変わった所])"""
        with ThreadPoolExecutor(len(s.P)) as ex: list(ex.map(lambda p: s._say(p, dict(sets=sets)), s.P))
        return s.ask([dict(pose=i) for i in range(s.n)])


class Replay:
    """直しを順に当てた記録。一部を外した形を、影響を受ける直しだけを当て直して作る（全部を当て直した形と同じになる）"""
    def __init__(s, mend, body, ops):
        s.mend, s.body, s.ops, s.log = mend, body, ops, []; now = dict(body.parts)
        for o in ops: new = s.one(now, o); s.log.append(new); now |= new
        s.parts = {n: p for n, p in now.items() if p is not body.parts[n]}

    def one(s, parts, o): b = copy.copy(s.body); b.parts = parts; return s.mend.trial(b, [o])

    def without(s, skip):
        """skip の番号を外した形 → 全部当てた形と違う部品 {名前: 部品}"""
        now, odd = dict(s.body.parts), set()      # odd：全部当てたときと違っている部品
        for i, (o, was) in enumerate(zip(s.ops, s.log)):
            if i in skip: odd |= set(was); continue
            reads = set(now) if o.get("carry") else {o.get("part"), o.get("to"), o.get("from"), *(o["of"] if isinstance(o.get("of"), list) else [o.get("of")])}; reads |= set(was); new = s.one(now, o) if reads & odd else was; odd |= {n for n in new if new[n] is not was.get(n)}; now |= new
        full = s.body.parts | s.parts; return {n: now[n] for n in odd if not same(now[n], full[n])}


def same(a, b):
    """形・重み・補正が同じ部品か"""
    eq = lambda x, y: x is y or set(x) == set(y) and all(x[k] is y[k] or np.array_equal(x[k], y[k]) for k in x)
    return (a.V is b.V or np.array_equal(a.V, b.V)) and eq(a.W, b.W) and eq(a.keys, b.keys)


def mirror(t):
    """名前の左右を入れ替える（Brow.L ⇔ Brow.R、eyeBlinkLeft ⇔ eyeBlinkRight）。左右の無い名前はそのまま"""
    swap = {".L": ".R", ".R": ".L", "Left": "Right", "Right": "Left"}; return re.sub(r"\.(L|R)\b|(Left|Right)$", lambda m: swap[m.group(0)], str(t))


def groups(ops):
    """直しの列 → 番号の組。左右だけが違う直しは、離れて書かれていても、細かい値が違っていても1組にする（片側だけを外さない）"""
    keys = lambda o: [str(k) for k in o.get("keys", [o.get("key")])]; out, used = [], set()
    for i, o in enumerate(ops):
        if i in used: continue
        a, k = str(o.get("part")), keys(o); sided = mirror(a) != a or mirror(k[0]) != k[0]
        j = next((j for j in range(i + 1, len(ops)) if j not in used and ops[j]["op"] == o["op"] and str(ops[j].get("part")) == mirror(a) and mirror(k[0]) in keys(ops[j])), None) if sided else None; out.append([i] if j is None else [i, j]); used.add(j)
    return out


def words(o):
    """直し1つを人が読む言葉に"""
    k = o.get("key") or "・".join(o.get("keys", [])[:3]); at = o.get("at") or o.get("spots"); z = f"　高さ {sum(x[2] for x in at) / len(at) * 100:.0f} cm" if at else ""; return f"{o.get('part')}　{o['op']}{'　' + k if k else ''}{z}"


def judge(effects, whole, check, least=LEAST):
    """effects 組ごとの「外したときに増える崩れ」→ (組ごとの判定, 外してよい組の番号)。悪くしている物から順に、一緒に外しても悪くならない所まで外す。check 外す組の列をいくつか渡すと、それぞれの崩れの合計を返す"""
    V = [HARMS if e < -least else IDLE if e <= least else WORKS for e in effects]; rest = sorted((i for i, v in enumerate(V) if v == HARMS), key=lambda i: effects[i]) + [i for i, v in enumerate(V) if v == IDLE]; drop, best = [], whole
    while rest:
        n = 0
        for t in check([drop + rest[:k + 1] for k in range(len(rest))]):
            if t > best + least: break
            best = min(best, t); n += 1
        drop += rest[:n]; rest = rest[n + 1:]      # 一緒に外すと悪くなる1つは残し、その先を続ける
    return V, sorted(drop)


def posed(kind, b, ops, workers=10, say=lambda x: None):
    """曲げ（bends）・表情（expressions）の直しの点検。b は、この種類の直しを当てる前の人物 → dict(rows, drop, whole, kept, none)"""
    find, mend, rep = (importlib.import_module(f"halo.{kind}.{n}") for n in ("find", "mend", "repair")); weight = rep.WEIGHT if kind == "bends" else find.RANK; look = find.Look(b); body = find.Body(b) if kind == "bends" else look.b; t = time.time(); tape = Replay(mend, body, ops); G = groups(ops)
    P = [*look.poses(also={p.group for p in find.Q.standard(b.rig)}), find.Q.Pose("立ち姿", 0, {})] if kind == "bends" else look.poses(angles=True); done = look.with_parts(tape.parts); shapes = lambda o, p: o.shape(p, set(tape.parts))[0]; moved = lambda p: (lambda x, y: any(np.abs(x[n] - y[n]).max(initial=0.) > 1e-6 for n in x))(shapes(look, p), shapes(done, p))
    load = lambda found: sum(weight.get(q["kind"], 0.) * float(q["size"].sum()) for L in found for q in L)
    with ThreadPoolExecutor(3) as ex: P = [p for p, m in zip(P, ex.map(moved, P)) if m]; sets = list(ex.map(lambda g: tape.without(set(g)), [*G, range(len(ops))]))      # 直しで形が変わる姿勢だけを調べる（指だけの姿勢も入れる）
    say(f"　{len(G)}組を、形が変わる{len(P)}の姿で比べる（{time.time() - t:.0f}秒）")
    if not P: return dict(rows=[dict(ops=g, what=words(ops[g[0]]) + ('（左右）' if len(g) > 1 else ''), state=IDLE, effect=0.) for g in G], drop=list(range(len(ops))), whole=0., kept=0., none=0., poses=0)
    with Pool(kind, done, body, P, workers) as pool:
        def totals(sets): R = pool.look(sets); return load([z for z, _ in R]), [load([rep.merge(z, r[a]) if r[a] else z for z, r in R]) for a in range(len(sets))]
        whole, S = totals(sets); none = S.pop(); E = [x - whole for x in S]; memo = {}
        def check(D): D = [tuple(d) for d in D]; memo.update(zip(D, totals([tape.without({i for g in d for i in G[g]}) for d in D])[1])); return [memo[d] for d in D]
        V, drop = judge(E, whole, check); kept = memo[tuple(d)] if drop and (d := next((k for k in memo if sorted(k) == drop), None)) else whole
    return dict(rows=[dict(ops=g, what=words(ops[g[0]]) + ('（左右）' if len(g) > 1 else ''), state=v, effect=round(e, 1)) for g, v, e in zip(G, V, E)], drop=[i for g in drop for i in G[g]], whole=round(whole, 1), kept=round(kept, 1), none=round(none, 1), poses=len(P))


def still(b, ops):
    """立ち姿の網目（mesh）の直しの点検。崩れは、見つかった数の合計で比べる"""
    from ..mesh import fix, repair as rep
    G = groups(ops); load = lambda p: sum(v[0] for k, v in rep.count(p).items() if k != "向き"); names = list(dict.fromkeys(o["part"] for o in ops if o["part"] in b.parts))
    def total(skip, only=None): return sum(load(fix.trial(b.parts[n], [o for i, o in enumerate(ops) if o["part"] == n and i not in skip])) for n in (only or names))
    with ThreadPoolExecutor(4) as pool: full = dict(zip(names, pool.map(lambda n: total((), [n]), names))); E = list(pool.map(lambda g: total(g, [ops[g[0]]["part"]]) - full[ops[g[0]]["part"]] if ops[g[0]]["part"] in full else 0., G))
    whole = sum(full.values()); V, drop = judge(E, whole, lambda D: [total({i for g in d for i in G[g]}) for d in D], .5); out = {i for g in drop for i in G[g]}; return dict(rows=[dict(ops=g, what=words(ops[g[0]]) + ('（左右）' if len(g) > 1 else ''), state=v, effect=float(e)) for g, v, e in zip(G, V, E)], drop=sorted(out), whole=float(whole), kept=float(total(out)) if out else float(whole), none=float(sum(load(b.parts[n]) for n in names)), poses=1)


def review(kind, b, ops, workers=10, say=lambda x: None): return still(b, ops) if kind == "mesh" else posed(kind, b, ops, workers, say)
