# Copyright (c) 2026 Lida
"""速報の図：体の形や直しを1か所変えたとき、服・髪・飾りを組み直さずに、すぐ確認図を出す。

    python -m halo.quick projects/<名前> --sheet body8 --views 0,2,4        速報の図（parts/速報.png）
    python -m halo.quick projects/<名前> --exact                            速報と、組み直した正確な形との差（mm）も出す
    python -m halo.quick projects/<名前> --keep                             描画の準備をしたまま待つ。次からの命令は、ここが答えるので速い（終わりは --stop）

前に最後まで組んだ人物（person.build が毎回残す）と、今の設計値を比べ、変わった手順だけを計算する。その手順で肌・骨・曲げの補正が動いた分を、
前の人物の肌・服・髪・飾りへ伝える。服の縫い直し・髪のよけ直し・突き抜けの直しはしないので、形を決めるまでの目安に使い、最後は必ず組み直した図で確かめる。

速報にできるのは、form.json・outline.json・edits.json の手順の値を変えた・足した・消したとき。点の数が変わる手順（refine・split・hand の爪など）を
変えたとき、服や髪のファイルを変えたとき、前に組んだ物が無いときは、理由を返して、ふつうに組む。"""
import contextlib
import copy
import json
import re
import time
from pathlib import Path

import numpy as np

from .core import stages

NEAR, FAR = .010, .060       # 肌からこの距離までの物は同じだけ動かし、ここまで離れたら動かさない m【仮】
SHIFT = .06                  # 前の人物の肌が、手順の後からこれより離れていたら、点の番号が対応していないとみなす m【仮】
COLOR = (" shade",)          # 点の位置でなく、色や画像を変える手順
MOVE = 1e-7                  # これより小さい動きは、動いていないとみなす m


class Cannot(ValueError):
    """速報にできない理由"""


# ---- 前に組んだ人物の控え ------------------------------------------------------
def _file(q): return stages.DIR / "last" / (stages._key(q.name, str(q.folder), stages.plain(q.base)) + ".json")


def note(q):
    """最後まで組めた段の列を控える。person.build が呼ぶ"""
    if not stages.enabled() or not q.report.get("saved", True) or q.report.get("used") is None and not q.report.get("ran"): return
    try:
        p = _file(q); text = json.dumps([[n, a] for n, _, a, _ in q.steps], ensure_ascii=False)
        if not p.is_file() or p.read_text("utf8") != text: stages._write(p, text.encode("utf8"))
    except OSError: pass       # 控えが無くても、組み立ては続ける


# ---- 変わった手順 --------------------------------------------------------------
def _same(a, b): return re.sub(r"^形 \d+ ", "形 ", a[0]) == re.sub(r"^形 \d+ ", "形 ", b[0]) and a[-1] == b[-1]


def _step(name, args, folder):
    """控えの設計値から、手順を作り直す。作り直せない段は Cannot"""
    from . import edit, person
    from .body import form
    v = json.loads(args)
    if re.match(r"形 \d+ ", name): return lambda s: form.step(s["b"], v[1], folder, s["keep"])
    if name == "形の仕上げ": return lambda s: form.end(s["b"], [{k: {}} for k in v], s.pop("keep"))
    if name == "体の線": return person._outline(v)
    if name == "お尻の輪": return person._seat(v)
    if name == "付け根の線": return person._crease(*v)
    if name == "腰を留める": return person._pin(v)
    if name == "比率": return person._figure(v)
    if name == "直し": return lambda s: edit.apply(s["b"], v)
    raise Cannot(f"「{name}」の変更は、組み直しが要ります")


def changed(q):
    """今の段の列 q と、前に最後まで組んだ列 → (前の列, 違いの始まり, 前の終わり, 今の終わり)"""
    try: old = json.loads(_file(q).read_text("utf8"))
    except (OSError, ValueError): raise Cannot("前に最後まで組んだ人物がありません")
    new = [[n, a] for n, _, a, _ in q.steps]; i = 0
    while i < min(len(old), len(new)) and _same(old[i], new[i]): i += 1
    a, b = len(old), len(new)
    while min(a, b) > i and _same(old[a - 1], new[b - 1]): a -= 1; b -= 1
    p = stages.Chain(q.name, q.base, q.folder); p.first = getattr(q, "first", None); fn = {tuple(x): s[1] for x, s in zip(new, q.steps)}
    for n, args in old: p.steps.append((n, fn.get((n, args)) or (_step(n, args, q.folder) if len(p.steps) < a else None), args, False))
    both = [q for q in old[i:a] if any(_same(q, r) for r in new[i:b])]      # 間にあって、変えていない手順は、前後の両方で計算する
    for n, _ in [q for q in old[i:a] + new[i:b] if not any(_same(q, r) for r in both)]:
        if n.endswith(COLOR): raise Cannot(f"「{n}」は肌の色の手順なので、組み直しが要ります")
        if not re.match(r"形 \d+ |形の仕上げ$|体の線$|お尻の輪$|付け根の線$|比率$|直し$", n): raise Cannot(f"「{n}」の変更は、組み直しが要ります")
    if not p.ready(): raise Cannot("設計値のほかに、服・髪・コードなどのファイルも変わっているか、前の人物の保存が残っていません")
    return p, i, a, b


def _until(q, n):
    p = stages.Chain(q.name, q.base, q.folder); p.steps = q.steps[:n]; return p


# ---- 動いた分を伝える ----------------------------------------------------------
def _delta(x, y):
    """同じ部品の、手順の前の値 x と後の値 y → 動いた分 (点, {補正: 差}, {骨: 重みの差})"""
    if len(x.V) != len(y.V) or not np.array_equal(x.T, y.T): raise Cannot(f"{x.name} の点や面が変わる手順です")
    zero = np.zeros((len(x.V), 3)); K = {}
    for k in {*x.keys, *y.keys}:
        u, v = x.keys.get(k), y.keys.get(k)
        if u is v: continue
        d = np.asarray(zero if v is None else v, float) - np.asarray(zero if u is None else u, float)
        if np.abs(d).max(initial=0.) > MOVE: K[k] = d
    W = {k: d for k in {*x.W, *y.W} if np.abs(d := np.asarray(y.W.get(k, zero[:, 0]), float) - np.asarray(x.W.get(k, zero[:, 0]), float)).max(initial=0.) > 1e-6}
    return y.V - x.V, K, W


def carry(b, old, new):
    """前の人物 b に、手順の前後（old → new、どちらも Base）の違いを伝える → 動いた部品 {名前: 最大 mm}"""
    from scipy.spatial import cKDTree
    from .body.hand_form import sync
    from .core import geom
    moved, name = {}, new.face.name; dV, dK, dW = _delta(old.face, new.face); skin = b.face; n = len(dV)
    if len(skin.V) < n or np.median(np.linalg.norm(skin.V[:n] - old.face.V, axis=1)) > SHIFT: raise Cannot("前の人物の肌と、点の番号が対応しません")
    live = (np.abs(dV).max(1) > MOVE) | np.any([np.abs(d).max(1) > MOVE for d in dK.values()] or [np.zeros(n, bool)], 0) | np.any([np.abs(d) > 1e-6 for d in dW.values()] or [np.zeros(n, bool)], 0)
    if live.any():
        at = skin.V[:n].copy(); tree = cKDTree(at); hot = cKDTree(at[live])
        for m, p in b.parts.items():
            if p is skin: i, w = np.arange(n), None
            elif m in old.parts and m in new.parts and len(old.parts[m].V) == len(p.V): continue       # 目・口など、体の手順が自分で動かす部品は下で
            else: i = None
            V = p.V; d0 = V.copy() if i is None else None
            if i is None: far = np.flatnonzero(hot.query(V, distance_upper_bound=FAR + .02)[0] < FAR + .02); own = far
            else: own = np.arange(n, len(V)); far = np.flatnonzero(live)
            if not len(far) and not len(own): continue
            U, K, G = np.zeros_like(V, dtype=float), {}, {}
            if i is not None: U[:n] = dV; K = {k: np.zeros((len(V), 3)) for k in dK}; [K[k].__setitem__(slice(0, n), d) for k, d in dK.items()]
            if len(own):
                r, j = tree.query(V[own], k=4); h = 1 / np.maximum(r, 1e-5) ** 2; h /= h.sum(1, keepdims=True); fade = np.ones(len(own)) if i is not None else np.clip((FAR - r[:, 0]) / (FAR - NEAR), 0, 1); fade = fade * fade * (3 - 2 * fade); mix = lambda d: np.einsum("nk,nkc->nc", h, d[j]) * fade[:, None]
                U[own] = mix(dV)
                for k, d in dK.items():
                    if i is not None: K[k][own] = mix(d)
                    elif k in p.keys and (e := mix(d)).any(): K[k] = np.zeros((len(V), 3)); K[k][own] = e
            if i is not None and dW:
                for k, d in dW.items(): G[k] = np.zeros(len(V)); G[k][:n] = d; G[k][own] = np.einsum("nk,nk->n", h, d[j]) if len(own) else 0
            _put(p, U, K, G, geom)
            most = max(float(np.linalg.norm(U, axis=1).max(initial=0.)), *(float(np.linalg.norm(d, axis=1).max()) for d in K.values()), 0.) if K else float(np.linalg.norm(U, axis=1).max(initial=0.))
            if most > MOVE: moved[m] = round(most * 1000, 2)
    for m, x in old.parts.items():
        y, p = new.parts.get(m), b.parts.get(m)
        if m == name or y is None or p is None or len(p.V) != len(x.V): continue
        U, K, G = _delta(x, y)
        if np.abs(U).max(initial=0.) > MOVE or K or G: _put(p, U, K, G, geom); moved[m] = round(float(np.linalg.norm(U, axis=1).max(initial=0.)) * 1000, 2)
    A, B, R = old.rig, new.rig, b.rig; hit = False
    for q, k in A.i.items():
        if q in B.i and q in R.i:
            for t in ("H", "T"):
                d = getattr(B, t)[B.i[q]] - getattr(A, t)[k]
                if np.abs(d).max() > MOVE: getattr(R, t)[R.i[q]] += d; hit = True
    if hit: sync(R)
    return moved


def _put(p, U, K, G, geom):
    """部品へ、点・補正・重みの動いた分を足す。陰影の向きは、面の向きが変わった分だけ回す"""
    hot = np.abs(U).max(1) > MOVE
    if hot.any():
        g = p.weld if getattr(p, "weld", None) is not None else geom.weld(p.V); V = p.V + U
        if getattr(p, "N", None) is not None:
            own = np.zeros(len(p.V), bool); own[p.T[hot[p.T].any(1)]] = True; T = p.T[own[p.T].any(1)]; near = np.unique(T)      # 動いた面の点の、まわりの面まで使って、向きの差を出す
            if len(near):
                _, back = np.unique(g[near], return_inverse=True); at = np.full(len(p.V), -1); at[near] = np.arange(len(near)); S = at[T]
                a, b = (geom.normals(X[near], S, back) for X in (p.V, V)); k = own[near]; N = p.N.copy(); n = N[near[k]] + (b - a)[k]; N[near[k]] = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9); p.N = N
        p.V = V
    if K: p.keys = dict(p.keys, **{k: np.asarray(p.keys[k], float) + d if k in p.keys else d for k, d in K.items()})
    if G:
        W = {k: np.asarray(p.W.get(k, np.zeros(len(p.V))), float) + G.get(k, 0.) for k in {**p.W, **G}}; W = {k: np.maximum(v, 0) for k, v in W.items()}; t = np.maximum(sum(W.values()), 1e-9); p.W = {k: v / t for k, v in W.items()}


# ---- 人物 ----------------------------------------------------------------------
WORN = ("V", "N", "keys", "W")      # carry が差し替える、部品の値


class Base:
    """前の人物を1度だけ読み、直しを当てる前の値を覚えておく。次の直しは、元へ戻してから伝える"""
    def __init__(s, old):
        s.old, s.text, last = old, [x[2] for x in old.steps], old.run(); s.b, s.made, s.shoes = last["b"], last.get("made", []), last.get("shoes"); s.kept = {n: tuple(getattr(p, k, None) for k in WORN) for n, p in s.b.parts.items()}; s.now = dict(s.kept); s.H, s.T = s.b.rig.H.copy(), s.b.rig.T.copy(); s.x, s.names = {}, []

    def intact(s): return all(n in s.b.parts and all(a is getattr(s.b.parts[n], k, None) for a, k in zip(v, WORN)) for n, v in s.now.items())
    def back(s):
        from .body.hand_form import sync
        for n, v in s.kept.items():
            for a, k in zip(v, WORN): setattr(s.b.parts[n], k, a)
        R = s.b.rig
        if not (np.array_equal(R.H[:len(s.H)], s.H) and np.array_equal(R.T[:len(s.T)], s.T)): R.H[:len(s.H)] = s.H; R.T[:len(s.T)] = s.T; sync(R)

    def change(s, q, i, a, b):
        """今の段の列 q の i〜b 番目（前の列では i〜a 番目）の違いを伝える → 記録"""
        t = time.time(); s.back(); A, B = ([[x[0], x[2]] for x in L] for L in (s.old.steps[i:a], q.steps[i:b])); s.names = [x[0] for x in B if not any(_same(x, y) for y in A)] or [f"{x[0]}（消した）" for x in A if not any(_same(x, y) for y in B)]; moved = {}
        if not i == a == b:
            if a not in s.x: s.x[a] = _until(s.old, a).run()["b"]; [s.x.pop(n) for n in list(s.x)[:-3]]      # 直す前の形は、3つの手順まで覚えておく
            y = _until(q, b); y.light = True; moved = carry(s.b, s.x[a], y.run()["b"])
        s.now = {n: tuple(getattr(p, k, None) for k in WORN) for n, p in s.b.parts.items()}
        return dict(used=s.old.steps[-1][0], ran=[f"速報 {n}" for n in s.names], seconds=round(time.time() - t, 2), made=s.made, shoes=s.shoes, quick=dict(変えた手順=s.names, 動いた部品=moved), base=s)


def person(c, folder, **k):
    """速報の人物 → (Base, 記録)。変わっていなければ前の人物そのもの。できないときは Cannot"""
    from . import person as P
    q = P.chain(c, folder, **k); old, i, a, b = changed(q); s = Base(old); return s.b, s.change(q, i, a, b)


@contextlib.contextmanager
def using(say=lambda s: None):
    """この中で場面や確認の台を組むと、人物は速報になる。できないときは理由を say へ渡して、ふつうに組む"""
    from . import person as P
    real, got = P.build, {}
    def build(c, folder, *, cached=True, **k):
        if cached and stages.enabled():
            try: b, r = person(c, folder, **k); got.update(r["quick"], 速報=True); return b, r
            except Cannot as e: got.update(速報=False, 理由=str(e)); say(f"速報にできません：{e}。組み直します")
        return real(c, folder, cached=cached, **k)
    P.build = build
    try: yield got
    finally: P.build = real


def gap(quick, exact):
    """速報の形と、組み直した形の差。部品ごとに、点の差の中央値・95%・最大 mm。立ち姿と、曲げの補正を1つずつ掛けた形の中で、いちばん大きい物（点や面の並びが違う部品は、立ち姿の面までの距離）"""
    from .core.geom import Tree
    out = {}
    for n, p in exact.parts.items():
        q = quick.parts.get(n)
        if q is None: continue
        if len(q.V) == len(p.V) and np.array_equal(q.T, p.T): D = [q.V - p.V]; D += [D[0] + np.asarray(q.keys.get(k, 0.), float) - np.asarray(p.keys.get(k, 0.), float) for k in {*p.keys, *q.keys} if k.startswith("Pose.")]
        else: D = [Tree(p.V, p.T).near(q.V)[0] - q.V]
        L = [np.linalg.norm(np.broadcast_to(d, (len(q.V), 3)), axis=1) for d in D]; out[n] = [round(float(max(f(d) for d in L)) * 1000, 2) for f in (np.median, lambda d: np.quantile(d, .95), lambda d: d.max(initial=0.))]
    return out


# ---- 命令 ----------------------------------------------------------------------
PORT = 47641


def _again(board):
    """待ち受け中の2回目から：場面と描画の準備はそのままで、動いた部品だけを差し替える → 記録。できなければ None"""
    from . import person as P, see
    s = (board.shot.st.person or {}).get("base")
    if s is None or not s.intact(): return None
    q = P.chain(see._board_spec(board.folder, board.person, board.base)["character"], board.folder, ops=...); old, i, a, b = changed(q)
    if [x[2] for x in old.steps] != s.text: return None
    was = s.now; r = s.change(q, i, a, b); board._shot_key = None
    if any(s.now[n][3] is not was[n][3] for n in was): return None      # 骨の重みは、登録し直さないと変わらない
    R = board.shot.st.R
    for n in was:
        if n in R.mesh and any(x is not y for x, y in zip(s.now[n], was[n])): R.add(s.b.parts[n], edited=True); R.shape.pop(n, None)      # 送り直すと立ち姿の形に戻るので、曲げの補正を掛け直させる
    board.worn = None; board.memo, board.pic = {}, {}; return dict(r["quick"], 速報=True)


def draw(project, q, board=None):
    from . import see
    t = time.time(); got = None
    if board is not None:
        try: got = _again(board)
        except Cannot: pass
    if got is None:
        with using(lambda s: print(s, flush=True)) as got:
            if board is None: board = see.Board(project)
            else: board.build()
    r = see.answer(board, dict(q, out=q.get("out") or str(board.folder / "parts" / "速報.png"))); quick = got.get("速報") and got.get("変えた手順")
    return board, dict(got, **{k: v for k, v in r.items() if k not in ("直す所", "秒")}, 秒=round(time.time() - t, 1), 注意="形を決めるまでの目安です。最後は、組み直した図で確かめてください" if quick else "組み直した形と同じです")


def _exact(project):
    """速報の人物と、組み直した人物の差"""
    from . import person as P, see
    folder = Path(project).resolve(); folder = folder if folder.is_dir() else folder.parent; c = see._board_spec(folder, None, None)["character"]; b, r = person(c, folder); t = time.time(); z, _ = P.build(c, folder); D = gap(b, z); L = sorted(D.items(), key=lambda x: -x[1][1])
    return dict(r["quick"], 組み直しの秒=round(time.time() - t, 1), **{"差 mm [中央値, 95%, 最大]": dict(L[:12])}, 肌=D.get(z.face.name))


def main(argv=None):
    import argparse, sys
    from multiprocessing.connection import Client, Listener
    p = argparse.ArgumentParser(prog="python -m halo.quick", description="速報の図"); p.add_argument("project"); p.add_argument("--sheet"); p.add_argument("--views"); p.add_argument("--mode", default="model"); p.add_argument("--look"); p.add_argument("--zoom"); p.add_argument("--size", type=int, nargs=2, default=(480, 480)); p.add_argument("--out"); p.add_argument("--exact", action="store_true"); p.add_argument("--keep", action="store_true"); p.add_argument("--stop", action="store_true"); a = p.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"): sys.stdout.reconfigure(encoding="utf-8")
    num = lambda t, f: [f(x) for x in t.split(",")] if t else None; folder = Path(a.project).resolve(); folder = folder if folder.is_dir() else folder.parent; q = {k: v for k, v in dict(sheet=a.sheet, views=num(a.views, int), mode=a.mode, look=a.look, zoom=num(a.zoom, float), size=list(a.size), out=a.out and str(Path(a.out).resolve())).items() if v}
    show = lambda r: print(json.dumps(r, ensure_ascii=False, default=str), flush=True); key = str(folder).encode()
    if a.exact: show(_exact(folder)); return 0
    if not a.keep:
        try:
            with Client(("127.0.0.1", PORT), authkey=key) as c: c.send("stop" if a.stop else q); r = c.recv()
            show(r); return int("error" in r)
        except (ConnectionRefusedError, OSError, EOFError): pass
        except Exception as e:      # 別の作品が待っている
            if type(e).__name__ != "AuthenticationError": raise
        if a.stop: show(dict(終わり=True)); return 0
        show(draw(folder, q)[1]); return 0
    board, r = draw(folder, q); show(r)
    with Listener(("127.0.0.1", PORT), authkey=key) as l:
        print("待っています", flush=True)
        while True:
            try:
                with l.accept() as c:
                    q = c.recv()
                    if q == "stop": c.send(dict(終わり=True)); return 0
                    try: board, r = draw(folder, q, board); c.send(r)
                    except Exception as e: c.send(dict(error=f"{type(e).__name__}: {e}"))
            except Exception as e: print("受け取れませんでした", type(e).__name__, flush=True)


if __name__ == "__main__":
    import sys
    try: sys.exit(main())
    except ValueError as e: print(f"できません：{e}", file=sys.stderr); sys.exit(2)
