# Copyright (c) 2026 Lida
"""曲げたときの崩れを探す。姿勢ごとに、立ち姿には無かった 食い込み・伸び・裏返り を拾い、部品の組と動きごとにまとめる。

    look = Look(base)               # 髪・羽・物理で揺れる所は外す（動きの計算が受け持つ）
    events = look.scan()            # 悪い順。各件に、部品・相手・動き・いちばん悪い姿勢・場所・面の番号
数え方は halo/quality/pose.py（halo check）と同じ。こちらは、原因を調べて直すために面の番号まで残す。"""
import copy
import os
import pickle
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

import numpy as np

from ..core.geom import ROOT, unit
from ..quality import pose as Q
from ..quality.cross import _boxes, crossing, visible
from ..quality.limits import merge
from ..quality.mesh import overlay, strands
from ..quality.topo import Topo, clusters
from . import joint

LONG, MORE = 2.5, 3.       # 伸び：もとの何倍を超え、かつ何 mm を超えて伸びた辺を拾うか【仮】
SMALL = 1.5                # 食い込み：外から見える交線の合計がこれ未満の組は拾わない mm【仮】
PLACE = (("首", ("Neck", "Head", "Jaw")), ("肩", ("Shoulder", "UpperArm", "UpperChest")), ("肘", ("Elbow", "Forearm")), ("手", ("Hand", "Thumb", "Index", "Middle", "Ring", "Little")), ("胴", ("Chest", "Spine")), ("股", ("Pelvis", "Hips", "UpperLeg")), ("膝", ("Knee", "LowerLeg")), ("足", ("Foot", "Toe")))      # 場所の名前と、骨の名前の頭
SKIP = ("指",)             # 名前がこれで始まる動きは、頼まれたときだけ見る


class Later(dict):
    """聞かれたときに初めて計算する表"""
    def __init__(s, f): super().__init__(); s.f = f
    def __missing__(s, k): s[k] = v = s.f(k); return v


class Rest(dict):
    """立ち姿の交差。姿勢で交差した組だけを、初めて聞かれたときに調べる"""
    def __init__(s, tp): super().__init__(); s.tp = tp

    def get(s, k, default=None):
        if k not in s:
            a, b = (s.tp[n] for n in k); skip = [~t.ok | t.zero for t in (a, b)]
            s[k] = crossing(a.part.V, a.part.T, GA=a.G, skipA=skip[0], group=a.group) if a is b else crossing(a.part.V, a.part.T, b.part.V, b.part.T, skipA=skip[0], skipB=skip[1])
        return s[k]


def wanted(b, hair=False):
    """調べる部品。描かない部品・髪・全部が物理で揺れる部品は外す"""
    from ..hair import scene as hair_scene
    off = set(getattr(b, "helpers", ()) or ()); out = {}
    for n, p in b.parts.items():
        if n in off or not len(p.T) or not any(getattr(m, "visible", True) for m in p.mats): continue
        if not hair and (strands(p) or "Hair" in n or n.startswith(getattr(hair_scene, "HEAD", "髪"))): continue
        out[n] = p
    return out


def places(p):
    """点ごとの、体のどこか（PLACE の番号。どれでもなければ len(PLACE)）"""
    W = np.zeros((len(PLACE) + 1, len(p.V)))
    for k, w in p.W.items(): W[next((i for i, (_, h) in enumerate(PLACE) if k.startswith(h)), len(PLACE))] += np.asarray(w, float)
    return W.argmax(0)


class Look:
    """1人の人物を、姿勢ごとに調べる。parts を渡すと、その部品だけを見る"""
    def __init__(s, b, parts=None, limits=None):
        P = parts if parts is not None else wanted(b); s.b, s.rig, s.face, s.tp = b, b.rig, b.face.name, {n: Topo(p) for n, p in P.items()}
        for t in s.tp.values(): t.laid = overlay(t.part) is not None; t.first = np.unique(t.g, return_index=True)[1]
        s.lim = merge(limits); s.lim["sway_bones"] = tuple(x for c in getattr(b, "chains", None) or [] for x in c["bones"]); s.ready(); s.rest = Rest(dict(s.tp)); s.last = []; s.rings = None; s.place = {n: places(t.part) for n, t in s.tp.items()}

    def ready(s):
        s.skin = Q.Skin({n: t.part for n, t in s.tp.items()}, s.rig); s.soft = {}
        for n, t in s.tp.items():
            w = sum((np.asarray(x, float) for k, x in t.part.W.items() if k in s.lim["sway_bones"]), np.zeros(len(t.V))); s.soft[n] = (w[t.part.T] > .02).any(1)
        s.tp = {n: t for n, t in s.tp.items() if not s.soft[n].all()}

    def with_parts(s, parts):
        """parts だけを差し替えた写し。立ち姿の交差は、元の人物の物と比べ続ける"""
        o = copy.copy(s); o.tp = dict(s.tp); o.skin = copy.copy(s.skin); o.skin.A = dict(s.skin.A)
        for n, p in parts.items():
            if n not in o.tp: continue
            t = s.tp[n]
            if p.V is not t.part.V: k = Topo(p); k.laid, k.group, k.first = t.laid, t.group, t.first; o.tp[n] = k
            else: o.tp[n] = copy.copy(t); o.tp[n].part = p
            o.skin.A |= Q.Skin({n: p}, s.rig).A
        return o

    def poses(s, groups=None, also=None):
        """groups の動きだけ。省くと、指だけの動きを除く全部（also に書いた動きは入れる）"""
        P = [p for p in Q.standard(s.rig) if (p.group in groups if groups is not None else not p.group.startswith(SKIP) or p.group in (also or ()))]; Q.corrected(P, s.rig, s.correct); s.rings = joint.rings(s, P) if s.rings is None or also or groups else s.rings; return P

    def correct(s, rig, D):
        from .. import move
        w = dict(joint.amounts(s.b, D)); f = s.b.face
        for k, v in move.knee_keys(move.knee_angles(rig, D)).items():
            if k in f.keys: w.setdefault(k, v)
        return w

    def shape(s, pose, only=None):
        """(部品 → 動いた点, 骨の回転, 骨の位置)"""
        D, P = s.skin.solve(pose); return {n: s.skin.move(t.part, D, P, pose.all) for n, t in s.tp.items() if only is None or n in only}, D, P

    def touched(s, n, A, B):
        """部品 n の、形が A から B へ変わった所 → (面の印, 辺の印)。となりの面との折れも変わるので、1つ外の面まで入れる"""
        t = s.tp[n]; v = np.zeros(t.n, bool); v[t.g[np.abs(A - B).max(1) > 1e-9]] = True
        if v.any(): v[t.G[v[t.G].any(1)].ravel()] = True
        return v[t.G].any(1), v[t.E].any(1)

    def one(s, pose, focus=None, held=None, only=None):
        """1つの姿勢 → 見つけた物の列（まとめる前）。focus: この部品が関わる物だけ。held: 計算済みの形 {部品: 点}（focus の部品は計算し直す）。only: 変わった所 {部品: (面の印, 辺の印)}。書くと、そこが関わる物だけを調べる"""
        tp, rig, skin = s.tp, s.rig, s.skin; V, D, P = s.shape(pose, None if held is None else focus); V = V if held is None else {n: V.get(n, held.get(n)) for n in tp}; out = []; tree = Q.Lazy(tp, V); still = not pose.local
        def label(n):
            """面ごとの、一緒に動く塊の番号。形が変わる面は -1"""
            t = tp[n]
            if n not in skin.A or still: return np.full(len(t.G), -1 if n not in skin.A or n in (focus or ()) else 0)
            T = t.part.T; x = skin.label(n, T, D); keys = [t.part.keys[k] for k in pose.all if k in t.part.keys]; return np.where(np.any([np.abs(np.asarray(k)).max(1) > 1e-7 for k in keys], 0)[T].any(1), -1, x) if keys else x
        lab = Later(label)
        for n, t in tp.items():
            if n not in skin.A or still or t.laid or focus is not None and n not in focus or not (lab[n] < 0).any(): continue
            T = t.part.T
            mb = skin.main(n); loose = np.zeros(t.n, bool); loose[t.G[s.soft[n]].ravel()] = True; N0 = np.einsum("fab,fb->fa", D[mb[T]].mean(1), t.N); u, _ = Q.turned(t, N0, V[n]); u = np.flatnonzero(u & ~s.soft[n] & (True if only is None else only[n][0]))
            if len(u):
                q = V[n][T[u]]; m = unit(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])); u = u[visible(tree, q.mean(1), -m, 5e-5)]
                if len(u): out.append(dict(kind="裏返り", part=n, other=None, i=u, j=None, size=np.full(len(u), 1.), depth=np.zeros(len(u)), x=V[n][T[u]].mean(1)))
            r, dl, A = Q.stretch(t, V[n]); e = np.flatnonzero((r > LONG) & (dl > MORE / 1000) & ~loose[t.E].any(1) & (True if only is None else only[n][1]))
            if len(e):      # 服の下などに隠れた伸びは数えない
                q = np.cross(A[t.G[:, 1]] - A[t.G[:, 0]], A[t.G[:, 2]] - A[t.G[:, 0]]); N = np.zeros((t.n, 3)); [np.add.at(N, t.G[:, k], q) for k in range(3)]; m = A[t.E[e]].mean(1); e = e[visible(tree, m, unit(N[t.E[e]].sum(1)), 5e-4)]
            if len(e): out.append(dict(kind="伸び", part=n, other=None, i=e, j=None, size=dl[e] * 1000, depth=r[e], x=A[t.E[e]].mean(1)))
        hits, _ = Q.seen(tp, V, s.crosses(V, lab, focus, only), tree=tree, most=4000)
        for n, m, c, k, v in hits:
            i, j = c["i"][k], c["j"][k]; ok = np.zeros(len(i), bool)
            if n in skin.A and m in skin.A and not still:      # 曲げた関節の折れ目で触れ合う所は、崩れに数えない
                J0, S0, n0 = Q.natural(rig, pose, tp[n], skin.main(n), i); J1, S1, n1 = Q.natural(rig, pose, tp[m], skin.main(m), j); ok = (J0 >= 0) & (J0 == J1) & ((S0 != S1) | (n0 & n1))
                if n == m: ok |= Q.limbs(rig, pose, skin.main(n)[tp[n].part.T[i, 0]]) != Q.limbs(rig, pose, skin.main(m)[tp[m].part.T[j, 0]])
            w = ~ok & v
            if w.any(): out.append(dict(kind="食い込み", part=n, other=m, i=i[w], j=j[w], size=c["length"][k][w] * 1000, depth=c["depth"][k][w] * 1000, x=(c["p0"][k][w] + c["p1"][k][w]) / 2))
        return s.zoned(out) + (joint.find(s, pose, V, only) if s.rings and not still else [])

    def zoned(s, L):
        """見つけた物を、体のどこかで分ける（直す前の重みで決めるので、直している間も変わらない）"""
        out = []
        for q in L:
            t = s.tp[q["part"]]; z = s.place[q["part"]][t.part.T[q["i"], 0]] if q["kind"] != "伸び" else s.place[q["part"]][t.first[t.E[q["i"], 0]]]
            for k in np.unique(z): m = z == k; out.append(dict(kind=q["kind"], part=q["part"], other=q["other"], place=PLACE[k][0] if k < len(PLACE) else "ほか", i=q["i"][m], j=None if q["j"] is None else q["j"][m], size=q["size"][m], depth=q["depth"][m], x=q["x"][m]))
        return out

    def crosses(s, V, lab, focus=None, only=None):
        """立ち姿に無かった交差 [(部品, 相手, 交差, 番号)]。only: この面が関わる組だけ"""
        tp, N, out = s.tp, list(V), []; off = Later(lambda n: ~tp[n].ok | tp[n].zero | s.soft[n]); one = Later(lambda n: not len(lab[n]) or lab[n].min() >= 0 and lab[n].min() == lab[n].max()); ends = Later(lambda n: (V[n].min(0), V[n].max(0))); box = Later(lambda n: _boxes(V[n], tp[n].part.T)); boxes = box.__getitem__
        def around(n): lo, hi = boxes(n); x = only[n][0]; return lo[x].min(0), hi[x].max(0)
        part = Later(around)      # 変わった面だけの箱
        for a, n in enumerate(N):
            for m in N[a:]:
                if focus is not None and n not in focus and m not in focus or n == m and tp[n].laid: continue
                if n != m and not (Q._boxes_touch(ends[n], ends[m]) if only is None else any(Q._boxes_touch(part[x], ends[y]) for x, y in ((n, m), (m, n)) if x in only)): continue
                if one[n] and one[m] and (not len(lab[n]) or not len(lab[m]) or lab[n][0] == lab[m][0]): continue
                def cross(A, B): return crossing(V[n], tp[n].part.T, V[m], tp[m].part.T, labelA=lab[n], labelB=lab[m], skipA=A, skipB=B, boxA=boxes(n), boxB=boxes(m))
                x, y = (None, None) if only is None else (only.get(n, (None,))[0], only.get(m, (None,))[0])
                if only is None: c = crossing(V[n], tp[n].part.T, GA=tp[n].G, labelA=lab[n], skipA=off[n], group=tp[n].group, boxA=boxes(n)) if n == m else cross(off[n], off[m])
                elif n == m:      # 自分どうし：変わった面のまわりの箱に入る面だけを調べ、変わった面が関わる組を残す
                    if not x.any(): continue
                    lo, hi = boxes(n); near = ((lo <= hi[x].max(0)) & (hi >= lo[x].min(0))).all(1); c = crossing(V[n], tp[n].part.T, GA=tp[n].G, labelA=lab[n], skipA=off[n] | ~near, group=tp[n].group, boxA=boxes(n)); k = x[c["i"]] | x[c["j"]]; c = {q: v[k] for q, v in c.items()}
                else: L = ([cross(off[n] | ~x, off[m])] if x is not None and x.any() else []) + ([cross(off[n] if x is None else off[n] | x, off[m] | ~y)] if y is not None and y.any() else []); c = {q: np.concatenate([v[q] for v in L]) for q in L[0]} if L else None
                if c is not None and len(c["i"]) and len(k := Q._new(c, s.rest.get((n, m)), tp[n])): out.append((n, m, c, k))
        return out

    def scan(s, groups=None, workers=1, small=SMALL):
        """→ 件の列（悪い順）。s.last に姿勢、s.found に姿勢ごとの細かい結果が残る"""
        s.last = P = s.poses(groups)
        if workers > 1 and len(P) > 3:
            with Pool(s, P, workers) as pool: s.found = pool.all(range(len(P)))
        else:
            with ThreadPoolExecutor(4) as ex: s.found = list(ex.map(s.one, P))
        return gather(P, s.found, small)


def gather(poses, found, small=SMALL):
    """姿勢ごとの結果 → 部品の組・動きごとの件。悪い順"""
    E = {}
    for p, L in zip(poses, found):
        for q in L:
            c = clusters(q["x"], .03)
            for k in np.unique(c):
                m = c == k; side = "左" if q["x"][m][:, 1].mean() > .02 else "右" if q["x"][m][:, 1].mean() < -.02 else "中央"; key = q["kind"], q["part"], q["other"], q["place"], p.group, side
                e = E.setdefault(key, dict(kind=q["kind"], part=q["part"], other=q["other"], place=q["place"], motion=p.group, side=side, by={}, worst=None)); d = e["by"].setdefault(p.name, dict(count=0, size=0.)); d["count"] += int(m.sum()); d["size"] = d["size"] + float(q["size"][m].sum()) if q["kind"] != "伸び" else max(d["size"], float(q["size"][m].max()))
                w = e["worst"] if e["worst"] and e["worst"]["pose"] == p.name else dict(pose=p.name, i=[], j=[], x=[], depth=0., size=0.)
                w["i"].append(q["i"][m]); w["x"].append(q["x"][m]); w["depth"] = max(w["depth"], float(q["depth"][m].max())); w["size"] += float(q["size"][m].sum())
                if q["j"] is not None: w["j"].append(q["j"][m])
                if q["kind"] == "痩せ": w["ratio"], w["joint"] = [*w.get("ratio", ()), *q["ratio"][m].tolist()], [*w.get("joint", ()), *q["joint"][m].tolist()]
                if e["worst"] is None or w["size"] >= e["worst"]["size"]: e["worst"] = w
    out = []
    for e in E.values():
        w = e["worst"]; w["i"], w["x"] = np.unique(np.concatenate(w["i"])), np.concatenate(w["x"]); w["j"] = np.unique(np.concatenate(w["j"])) if w["j"] else None
        e["total"] = sum(d["count"] for d in e["by"].values()); e["size"] = sum(d["size"] for d in e["by"].values()) if e["kind"] != "伸び" else max(d["size"] for d in e["by"].values())
        if e["kind"] != "食い込み" or e["size"] >= small: out.append(e)
    rank = {"食い込み": 1., "伸び": 4., "裏返り": 8., "痩せ": 3.}; out.sort(key=lambda e: -rank[e["kind"]] * e["size"]); return out


class Body:
    """計算役へ渡す人物。直す操作が使う物だけを持つ"""
    def __init__(s, b): s.parts, s.rig, s.helpers, s.name, s.rule = dict(b.parts), b.rig, getattr(b, "helpers", ()), b.face.name, joint.rule(b)
    @property
    def face(s): return s.parts[s.name]
    def drive(s, D): return s.rule(s.rig, D) if s.rule else {}


class Pool:
    """計算役の集まり。人物を1度だけ渡し、姿勢や直す案を配って、同時に調べる"""
    def __init__(s, look, poses, workers):
        n = max(1, min(workers, (os.cpu_count() or 2) - 2)); s.d = Path(tempfile.mkdtemp(prefix="halo_bends_")); f = s.d / "in.pkl"; b = look.b; o = copy.copy(look); o.b = None; o.last, o.found = [], []
        with open(f, "wb") as h: c = Body(b); pickle.dump((o, c, poses), h, protocol=5)
        env = dict(os.environ, PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1"); s.log = open(s.d / "log.txt", "wb")
        s.P = [subprocess.Popen([sys.executable, "-X", "utf8", "-m", "halo.bends.worker", str(f)], env=env, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=s.log) for _ in range(n)]

    def __enter__(s): return s

    def __exit__(s, *e):
        for p in s.P:
            try: p.stdin.close()
            except OSError: pass
        for p in s.P:
            try: p.wait(5)
            except subprocess.TimeoutExpired: p.kill(); p.wait()
            p.stdout.close()
        s.log.close()
        for f in s.d.glob("*"): f.unlink()
        s.d.rmdir()

    def _say(s, p, job):
        try: pickle.dump(job, p.stdin, protocol=5); p.stdin.flush(); r = pickle.load(p.stdout)
        except (EOFError, OSError, pickle.UnpicklingError): s.log.flush(); raise RuntimeError("曲げの計算が止まりました\n" + (s.d / "log.txt").read_text("utf8", "replace")[-1500:]) from None
        if isinstance(r, str): raise RuntimeError("曲げの計算が止まりました\n" + r)
        return r

    def ask(s, jobs):
        """仕事 {poses: 姿勢の番号の列, ops: 試す操作, name: 案の名前} の列 → 結果の列（同じ順）。ops が無ければ姿勢ごとの結果、あれば (書き換わる部品の名前, 姿勢ごとの結果)。空いた計算役へ次々に渡す"""
        out, left, lock = [None] * len(jobs), iter(range(len(jobs))), Lock()
        def run(p):
            while True:
                with lock: i = next(left, None)
                if i is None: return
                out[i] = s._say(p, jobs[i])
        with ThreadPoolExecutor(len(s.P)) as ex: [f.result() for f in [ex.submit(run, p) for p in s.P]]
        return out

    def all(s, poses): """姿勢ごとに分けて配る → 姿勢の順の結果"""; return [r[0] for r in s.ask([dict(poses=[i]) for i in poses])]

    def keep(s, ops):
        """決まった操作を、全部の計算役の人物へ当てる"""
        with ThreadPoolExecutor(len(s.P)) as ex: list(ex.map(lambda p: s._say(p, dict(keep=ops)), s.P))
