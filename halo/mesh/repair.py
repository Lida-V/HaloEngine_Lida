# Copyright (c) 2026 Lida
"""直す案を作り、試して、良くなって、ほかを悪くしない案だけを残す。

    r = repair(base)      # r["ops"] を mesh.json へ書けば、次の組み立てから直った網目になる
1) 部品ごとに数える  2) 掃除（重複・つぶれ・余分な面・裏返り・穴・骨の数）を1つずつ当て、ほかの種類が増えない物を採る
3) 自分に食い込んだ折れを、場所ごとに弱い案から試す  4) ほかの部品への食い込みと、曲げた姿勢の崩れが増えた所は、その場所の直しを外す
5) 動かしたときの裏返りは、見えない所も含めて1面も増やさない。掃除も含めて、増やす直しだけを外す（flip.py）"""
import copy, math, os, pickle, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

import numpy as np
from scipy.spatial import cKDTree

from . import find, fix, flip
from ..core.geom import ROOT, normals
from ..quality.cross import crossing, visible
from ..core.told import limit

MOVES, HIDDEN = (.3, .6, 1.), 1.6                                # 点を動かしてよい量を、弱い順に試す mm。HIDDEN は外から見えない所でだけ試す【仮】
GIVEUP = 8                                                       # 続けてこの数だけほどけなければ、残りの場所をやめる（帯の2枚が全長で交わる、など）
WAYS = (("smooth", 1), ("smooth", 2), ("both", 1), ("both", 2), ("push", 1))      # ほどき方と、広げる輪の数
HALF = .5                                                        # 食い込みが0にならない案は、これより減ったときだけ採る【仮】
CLASH = 1.5                                                      # ほかの部品への、見える食い込みが増えても見逃す長さ mm
BEND = {"食い込み": 1.5, "伸び": 3., "裏返り": .5}                    # 曲げた姿勢の崩れが増えても見逃す幅（halo bends と同じ）
LOOSE = ("shell", "untangle")                                     # 交差の直し。ほかは掃除
WORDS = dict(join="重複をまとめる", branch="余分な面を外す", turn="裏返りを返す", fill="穴ふさぎ", bones="骨の数", paste="貼り違いの直し", shell="布の裏を寄せる", untangle="折れをほどく")
CLEAN = (("裏返り", "turn"), ("貼り違い", "paste"), ("重複", "join"), ("つぶれ", "join"), ("枝分かれ", "branch"), ("穴", "fill"), ("骨", "bones"))


# 貼り違いは重複より先。直した角は隣の面の点と同じ値になり、重複として1つにまとまる
def count(p, tree=None): return {k: v for k, v in find.places(find.topo(p), tree).items()}
def worse(a, b): return [k for k in find.KINDS if k != "向き" and k in b and b[k][0] > (a[k][0] if k in a else 0)]


def clean(p, turn=None):
    """掃除 → (操作の列, 直した部品)。turn 裏返った面の場所"""
    ops, a = [], count(p)
    for kind, o in CLEAN:
        if o == "turn":
            if turn is None or not len(turn): continue
            t = find.topo(p); c = t.orient()[0]; i = np.array([np.linalg.norm(t.C - x, axis=1).argmin() for x in turn]); i = i[np.unique(c[i], return_index=True)[1]]; q = [dict(op="turn", part=p.name, at=t.C[i].round(5).tolist())]
        elif not a[kind][0]: continue
        else: q = [dict(op=o, part=p.name)]
        for L in ([q, q + [dict(op="fill", part=p.name)]] if o in ("join", "branch") else [q]):
            n = fix.trial(p, L); b = count(n)
            if (o == "turn" or b[kind][0] < a[kind][0]) and not worse(a, b): p, a = n, b; ops += L; break
    return ops, p


def loosen(p, eye=None, only=False, until=np.inf):
    """自分に食い込んだ折れを、場所ごとにほどく → (操作の列, 直した部品)。eye 外から見える食い込みの場所。only なら、見える所だけを直す"""
    t = find.topo(p); fixed, ok = fix.still(t), t.ok & ~t.zero; P, spots = t.P.copy(), []; tree = cKDTree(eye) if eye is not None and len(eye) else None
    for turn in range(3):
        c = find.crossing(P, t.G, GA=t.G, skipA=~ok, group=t.fcomp); X = ((c["p0"] + c["p1"]) / 2)[c["length"] > find.TOUCH]; n0 = len(X)
        if only: X = X[tree.query(X)[0] < fix.REACH] if tree and n0 else X[:0]
        got = miss = 0; see = tree.query(X)[0] < fix.REACH if tree and len(X) else np.zeros(len(X), bool); later = X[~see]; X = X[see]
        while time.time() < until:      # 見える所を先に、まわりに折れが多い所から
            if not len(X) or miss >= GIVEUP: X, later, miss = later, X[:0], 0
            if not len(X): break
            Y = X[np.linspace(0, len(X) - 1, min(len(X), 1500)).astype(int)]; x = Y[np.argmax([len(q) for q in cKDTree(Y).query_ball_point(Y, fix.REACH / 2)])].round(5); X, later = (q[np.linalg.norm(q - x, axis=1) >= fix.REACH * .9] for q in (X, later)); best = None
            for move in MOVES + ((HIDDEN,) if eye is not None and (tree is None or tree.query(x)[0] > fix.REACH) else ()):
                for how, rings in WAYS:
                    s = fix.Patch(t, P, t.P, x, move / 1000, rings, fixed, ok)
                    if not s.n0: continue
                    n, Y = s.run(how)
                    if n < s.n0 and (best is None or n < best[0]): best = n, s.n0, how, move, rings, s.u, Y
                    if n == 0: break
                if best and best[0] == 0: break
            if best and best[0] <= HALF * best[1]: P[best[5]] = best[6]; spots.append([*x.tolist(), *best[2:5]]); got += best[1] - best[0]; miss = 0
            else: miss += 1
        if got < .2 * n0 or got >= n0: break
    if not spots: return [], p
    ops = [dict(op="untangle", part=p.name, spots=spots)]; q = fix.trial(p, ops); a, b = count(p), count(q); return (ops, q) if b["交差"][0] < a["交差"][0] and not worse(a, b) else ([], p)


def one(job):
    """部品1つを直す（計算役が呼ぶ）"""
    p, until = job["part"], time.time() + job["seconds"]; a, q = clean(p, job.get("turn")); c, r = thin(q, job.get("keep")); b, r = loosen(r, job.get("eye"), job.get("only", False), until); return dict(name=p.name, late=time.time() > until, clean=a, loose=c + b, mid=slim(p, q), after=slim(p, r))


def thin(p, keep):
    """厚みを付けた布で、裏が表へ突き抜けた所を薄くする → (操作の列, 直した部品)。keep 動かさない側"""
    if keep is None: return [], p
    a = count(p); best = .95 * a["交差"][0], [], p
    for least in (fix.SLIM, .3, .5):
        ops = [dict(op="shell", part=p.name, keep=keep, least=least)]; q = fix.trial(p, ops); b = count(q)
        if b["交差"][0] < best[0] and not worse(a, b): best = b["交差"][0], ops, q
    return best[1:]


def outside(look, p):
    """厚みを付けた布の、外からよく見える側（shell の keep）。布でなければ None"""
    L = fix.layers(p)
    if L is None: return None
    N = normals(p.V, p.T, p.weld); k = np.linspace(0, len(L[0]) - 1, min(len(L[0]), 400)).astype(int); a, b = (visible(look.tree, p.V[i[k]], N[i[k]]).mean() for i in L); return "first" if a >= b else "last"


def slim(old, new): return {k: v for k, v in vars(new).items() if v is not vars(old).get(k)}
def thick(old, d): p = copy.copy(old); [setattr(p, k, v) for k, v in d.items()]; return p


class Crew:
    """計算役の集まり。部品を1つずつ配る"""
    def __init__(s, n):
        env = dict(os.environ, PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1"); s.log = tempfile.TemporaryFile()
        s.P = [subprocess.Popen([sys.executable, "-X", "utf8", "-m", "halo.mesh.worker"], env=env, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=s.log) for _ in range(n)]

    def __enter__(s): return s

    def __exit__(s, *e):
        for p in s.P:
            try: p.stdin.close(); p.wait(5)
            except (OSError, subprocess.TimeoutExpired): p.kill(); p.wait()
            p.stdout.close()
        s.log.close()

    def map(s, jobs, say=None):
        out, left, lock = [None] * len(jobs), iter(range(len(jobs))), Lock()
        def run(p):
            while True:
                with lock: i = next(left, None)
                if i is None: return
                try: pickle.dump(jobs[i], p.stdin, protocol=5); p.stdin.flush(); r = pickle.load(p.stdout)
                except (EOFError, OSError, pickle.UnpicklingError): s.log.seek(0); raise RuntimeError("網目の計算が止まりました\n" + s.log.read().decode("utf8", "replace")[-1500:]) from None
                if isinstance(r, str): raise RuntimeError("網目の計算が止まりました\n" + r)
                out[i] = r; say and say(r)
        with ThreadPoolExecutor(len(s.P)) as ex: [f.result() for f in [ex.submit(run, p) for p in s.P]]
        return out


# ------------------------------------------------------------ ほかの部品・曲げた姿勢への影響
def clashes(look, new, names):
    """names の部品と、ほかの部品との、外から見える食い込み → {(部品, 相手): (長さ mm, 場所)}。new 差し替える部品。髪と羽のように束を重ねた部品どうしは数えない"""
    tp = dict(look.tp) | {n: find.topo(p) for n, p in new.items()}; box = {n: (t.V.min(0), t.V.max(0)) for n, t in tp.items()}; out = {}
    todo = [(n, m) for n in names for m in tp if m != n and not (m in names and m < n) and not tp[m].laid and not (find.Q.strands(tp[n].part) and find.Q.strands(tp[m].part)) and (box[n][0] <= box[m][1]).all() and (box[m][0] <= box[n][1]).all()]
    def one(q):
        n, m = q; t, u = tp[n], tp[m]; c = crossing(t.V, t.part.T, u.V, u.part.T, skipA=~t.ok | t.zero, skipB=~u.ok | u.zero)
        if not len(c["i"]): return q, 0., np.zeros((0, 3))
        X = (c["p0"] + c["p1"]) / 2; v = visible(look.tree, X, t.N[c["i"]] + u.N[c["j"]]); return q, float(c["length"][v].sum()) * 1000, X[v]
    with ThreadPoolExecutor(6) as ex: out = {q: (s, X) for q, s, X in ex.map(one, todo)}
    return out


def bent(b, a, z, names, workers, minutes=None):
    """曲げた姿勢の崩れが、a（直す前の部品）より z（直した部品）で増えた所 → [(部品, 種類, 前, 後, 立ち姿での場所)]"""
    from ..bends import find as B, repair as R
    A = copy.copy(b); A.parts = dict(b.parts) | a; L = B.Look(A); names = {n for n in names if n in L.tp}
    if not names: return []
    P = L.poses(); M = L.with_parts({n: z[n] for n in names}); r = []
    for x in (L, M):
        with B.Pool(x, P, min(workers, len(P))) as pool: r.append([q[0] for q in pool.ask([dict(poses=[i], focus=sorted(names)) for i in range(len(P))])])
    S = [R.table(dict(enumerate(q))) for q in r]; out = []
    for k in S[1]:
        u, v = (sum(x[0] for x in s.get(k, {}).values()) for s in S)
        if k[0] not in BEND or v <= u + max(BEND[k[0]], .05 * u): continue
        X = []
        for q in (q for w in r[1] for q in w if (q["kind"], q["part"], q["other"], q["place"]) == k):
            for n, i in ((q["part"], q["i"]), (q["other"], q["j"])):
                if n in names and i is not None: t = L.tp[n]; X.append((n, t.P[t.E[i]].mean(1) if q["kind"] == "伸び" else t.C[i]))
        out.append((k, round(u, 1), round(v, 1), X))
    return out


def drop(r, n, X, far=.012):
    """部品 n の直しのうち、場所 X ごとにいちばん近い1か所を外す。近くに無ければ、布を薄くする直しを外す → 外した数"""
    ops = r[n]["loose"]; k = 0; left = len(X) > 0
    for q in ops:
        if "spots" not in q or not len(X): continue
        S = q["spots"]; d, i = cKDTree(np.array([x[:3] for x in S], float)).query(X); out = set(i[d < far].tolist()); left = (d >= far).any(); q["spots"] = [x for j, x in enumerate(S) if j not in out]; k += len(out)
    slab = [q for q in ops if q["op"] == "shell"]
    if left and slab and not k: ops = [q for q in ops if q["op"] != "shell"]; k += 1
    r[n]["loose"] = [q for q in ops if q["op"] == "shell" or q["spots"]]; return k


def repair(b, only=None, workers=10, minutes=None, poses=True, say=lambda s: None):
    """人物 b の網目を直す案を探す → {ops, parts, before, after, left, late: 時間で止めた部品, seconds}。only この部品だけ。minutes を省くと、部品ごとに最後まで試す（結果はPCの速さで変わらない）"""
    limit(minutes); span = math.inf if minutes is None else minutes * 60
    T = time.time(); look = find.Look(b.parts); E = look.events(only); by = {}
    for e in E: by.setdefault(e["part"], {})[e["kind"]] = e
    say(f"調べた：{len(look.tp)}部品・{len(by)}部品に不具合（{time.time() - T:.0f}秒）"); jobs = []
    for n, k in by.items():
        if not set(k) - {"向き"}: continue
        p, x = b.parts[n], k.get("交差"); jobs.append(dict(part=p, seconds=span, turn=k["裏返り"]["x"] if "裏返り" in k else None, eye=x["eye"] if x else None, only=bool(find.Q.strands(p)), keep=outside(look, p) if x and not find.Q.strands(p) else None))
    jobs.sort(key=lambda j: -len(j["part"].T) * (1 + 9 * ("交差" in by[j["part"].name])))
    with Crew(max(1, min(workers, len(jobs) or 1))) as crew: r = {q["name"]: q for q in crew.map(jobs)}
    late = [n for n, q in r.items() if q["late"]]; r = {n: r[n] for n in b.parts if n in r and r[n]["clean"] + r[n]["loose"]}; say(f"直す案：{len(r)}部品（{time.time() - T:.0f}秒）" + (f"　時間の上限で途中まで：{'・'.join(late)}（--minutes を外すと最後まで試す）" if late else ""))
    mid = {n: thick(b.parts[n], q["mid"]) for n, q in r.items()}; new = {n: thick(b.parts[n], q["after"]) for n, q in r.items()}; lost = []
    def redo(names): new.update({n: fix.trial(mid[n], r[n]["loose"]) for n in names})
    moved = lambda: [n for n in r if r[n]["loose"]]; base = clashes(look, mid, moved())
    ties = lambda p: len(find.own(find.topo(p))["i"]); knots = {n: ties(mid[n]) for n in moved()}
    for _ in range(3):      # ほかの部品へ食い込んだ所は、その場所の直しを外す
        hit = set()
        for (n, m), (s, X) in clashes(look, new, moved()).items():
            s0, X0 = base.get((n, m)) or base.get((m, n)) or (0., np.zeros((0, 3)))
            if s <= s0 + max(CLASH, .05 * s0): continue
            X = X[cKDTree(X0).query(X)[0] > .001] if len(X0) else X
            for a in (n, m):
                if a in r and len(X) and drop(r, a, X): hit.add(a); lost.append(f"{a}（{m if a == n else n} に食い込む）")
        if not hit: break
        redo(hit)
    say(f"ほかの部品への食い込みを確かめた（{time.time() - T:.0f}秒）"); still = flip.poses(b) if poses and r else None
    def level(names):
        """動かしたときの裏返りを増やす直しを外す"""
        jobs = [dict(do="calm", part=b.parts[n], ops=r[n]["clean"] + r[n]["loose"], rig=still[0], poses=still[1], seconds=span) for n in sorted(names, key=lambda n: -len(b.parts[n].T)) if r[n]["clean"] + r[n]["loose"]]
        if not jobs: return
        with Crew(min(workers, len(jobs))) as crew: out = crew.map(jobs)
        for q in out:
            n = q["name"]; q["late"] and n not in late and late.append(n); q["late"] and say(f"時間の上限で、裏返りに近い直しをまとめて外した：{n}（--minutes を外すと、1か所ずつ選ぶ）")
            if not q["off"] and q["weak"] is None: continue
            r[n].update(clean=[x for x in q["ops"] if x["op"] not in LOOSE], loose=[x for x in q["ops"] if x["op"] in LOOSE]); mid[n] = fix.trial(b.parts[n], r[n]["clean"]); redo([n]); knots[n] = ties(mid[n])
            if q["weak"] is not None: lost.append(f"{n}（布の裏を寄せるのを、厚みの下限 {q['weak']:g} mm まで弱めた。強いと裏返る）")
            for o in dict.fromkeys(o for o, _ in q["off"]): w = [k for x, k in q["off"] if x == o]; lost.append(f"{n}（{WORDS[o]} {len(w)}か所：{w[0]}{' など' if len(set(w)) > 1 else ''}で裏返る）")
    if still: level(r); say(f"動かしたときの裏返りを確かめた（{time.time() - T:.0f}秒）")
    touched = set()
    if poses and moved():
        for _ in range(3):
            hit = set()
            for k, u, v, X in bent(b, mid, new, moved(), workers):
                for n, x in X:
                    if drop(r, n, x): hit.add(n); lost.append(f"{n}（{k[3]}の{k[0]}が {u} → {v}）")
            if not hit: break
            redo(hit); touched |= hit
        say(f"曲げた姿勢を確かめた（{time.time() - T:.0f}秒）")
    todo = set(r)
    while todo:      # 一部を外した結果、直す前より減っていなければ、交差の直しを全部外す。外した部品は、裏返りをもう一度確かめる
        for n in todo:
            if r[n]["loose"] and ties(new[n]) >= knots[n]: r[n]["loose"] = []; new[n] = mid[n]; touched.add(n)
        todo, touched = touched, set(); still and level(todo)
    ops = [q for n in r for q in r[n]["clean"] + r[n]["loose"]]; c = copy.copy(b); c.parts = dict(b.parts) | {n: new[n] for n in r}; after = find.Look(c.parts); F = after.events(only)
    return dict(ops=ops, parts={n: new[n] for n in r}, before=find.total(E), after=find.total(F), events=E, left=F, lost=sorted(set(lost)), late=late, seconds=round(time.time() - T, 1), looks=(look, after))
