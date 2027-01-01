# Copyright (c) 2026 Lida
"""布を直して、すぐ見る。

    python -m halo sew projects/<名前>                                   布とひだの一覧
    python -m halo sew projects/<名前> --do '{"op":"fold","view":["body8",4],"at":[-10,52],"add":{"drop":20}}'
    python -m halo sew projects/<名前> --views 0,2,4 --zoom .5,.68,.5     設定画（色・無地）と今の3Dを並べる
    python -m halo sew projects/<名前> --undo 1
    python -m halo sew projects/<名前> --check                           突き抜け・ひだのぶつかり・裏返り
    python -m halo sew projects/<名前> --bend                            腕・腰・ひざを曲げて、服の縁から出る肌の面積
`python -m halo see projects/<名前> --keep` で組み立てたまま待たせておくと、上の命令はその物に聞く（1回1〜3秒）。

直す所の指し方：view と at（絵の目盛りの [横, 高さ] cm。--mode ruler と同じ）か、part と at（[裾の線の割合 s, 縫い目0〜裾1 の割合 t]。ひだなら s だけ）。
  fold    ひだ1本。set・add に depth・round・flare・start・lean・lobes・drop（mm・度）、add に left・right（端を動かす mm）
  split・merge  2本に分ける（ratio）・右隣とまとめる
  hem     裾の線を、まわり r（mm）ごと mm だけ下げる（負で上げる）
  edge    布全体の裾の形（set に kind・height・width）
  petal   花びら1枚（set・add に at・from・to・half・shape・gap・out・when・cup・fold・skew）。part と番号 at（1 から）でも指せる
  grab    面をつかんで move [横, 下, 外] mm。まわり r mm    lift 外へ mm    smooth ならす
直しは作品の sew.json に積み重なる。元の設計値は変えない。"""
import json
from pathlib import Path
from uuid import uuid4
import numpy as np
from .. import graphics
from ..edit import Desk, apply
from ..file_move import move_new
from . import cloth

FACE = ("T", "mat", "quads", "N")      # 服を着せると変わる肌の値（下ばきの下の面を外す・縁で引っ込める）


def fresh(q):
    """部品の値の控え。着せる処理が足す重み・表情・曲げの補正が、使い回すたびに重ならないようにする"""
    return {k: ({a: (b.copy() if isinstance(b, np.ndarray) else b) for a, b in v.items()} if type(v) is dict else list(v) if type(v) is list else v) for k, v in q.items()}


def _check_history(edits):
    if not isinstance(edits, list) or any(
            not isinstance(row, dict) or not isinstance(row.get("part"), str)
            or not isinstance(row.get("op"), str) for row in edits):
        raise ValueError("sew.json の部品名と操作を確認してください")


def _history(path):
    before = graphics.save_state(path)
    edits = graphics.read_saved_json(path, array=True) if before is not None else []
    if graphics.save_state(path) != before:
        raise ValueError("読み込み中に sew.json が変更されました")
    _check_history(edits)
    return before, edits


def _save_history(path, original, edits):
    _check_history(edits)
    before, previous = original
    if edits:
        text = graphics.save_json(path, edits, before, indent=None, array=True)
        edits = json.loads(text)  # Pythonから渡された座標のタプルもJSONでは配列になる。
    elif before is not None:
        # 最後の直しを取り消す。名前を移してから照合し、直前に入った別保存は戻す。
        moved = path.with_name(f".sew-{uuid4().hex}.json")
        if graphics.save_state(path) != before:
            raise ValueError("取り消し中に sew.json が変更されました")
        move_new(path, moved)
        try:
            state, actual = _history(moved)
            if (state is None or state[:4] != before[:4] or state[-1] != before[-1]
                    or actual != previous or graphics.save_state(moved) != state):
                raise ValueError("取り消し直前に sew.json が変更されました")
            moved.unlink()
        except (ValueError, OSError):
            try:
                move_new(moved, path)
            except OSError as restore:
                raise ValueError(f"別の保存を確認してください（{path}、{moved}）") from restore
            raise
    saved = _history(path)
    if saved[1] != edits:
        raise ValueError("保存直後に sew.json が変更されました。再読込してください")
    return saved


class Sewing(Desk):
    """Desk に、変わった布だけを作り直す renew を足した物"""
    def models(s):
        from .. import person, poly
        h, b = s.shot, s.shot.b
        if getattr(s, "bare", None) is None or s.bare["shot"] is not h:
            s.bare = dict(shot=h, V=h.V, all=s.all, names=list(h.names), parts=list(s.parts), skin=b.face.V.copy(), face={k: (v.copy() if isinstance(v := getattr(b.face, k, None), np.ndarray) else v) for k in FACE}, keys=dict(h.keys), own=dict(b.parts)); s.done = getattr(s, "done", {})
        s.turn = getattr(s, "turn", 0) + 1      # 開くときと、最初の直しは、保存した段から組む（結果も残る）。続けて直すときは、変わった布だけを作り直す
        if s.defer_edits != True and (s.turn <= 2 or person.worn(h.spec["character"], s.folder, s.ops, s.person is not None)): return super().models()
        real, ver = poly.build, {}
        def build(q, file, against):
            text = json.dumps(q, ensure_ascii=False, sort_keys=True); mine = [d["name"] for d in q["parts"]]; ops = [o for o in cloth.edits(s.folder) if o["part"] in mine]; key = hash((text, json.dumps(ops, sort_keys=True), s.bare["skin"].tobytes(), *(ver[n] for n in ver if f'"{n}"' in text))); old = s.done.get(str(file))
            if not old or old[0] != key:
                r0 = dict(against["rims"]); L = real(q, file, against); s.done[str(file)] = old = (key, L, {k: v for k, v in against["rims"].items() if k not in r0 or r0[k] is not v}, {k: against["face"][k] for k in mine if k in against["face"]}, [fresh(vars(p)) for p in L])
            for p, q0 in zip(old[1], old[4]): vars(p).clear(); vars(p).update(fresh(q0)); against["parts"][p.name] = (p.V, p.T); ver[p.name] = key
            against["rims"].update(old[2]); against["face"].update(old[3]); return old[1]
        poly.build = build
        try: super().models()
        finally: poly.build = real

    def renew(s):
        """服だけを作り直す"""
        h, b, R, q = s.shot, s.shot.b, s.shot.st.R, s.bare; old = {n: (b.parts[n].T, len(b.parts[n].V)) for n in s.made if n in b.parts}; h.V, s.all, h.names[:], s.parts, h.keys = q["V"], q["all"], list(q["names"]), list(q["parts"]), dict(q["keys"]); b.parts.clear(); b.parts.update(q["own"]); b.face.V = q["skin"].copy(); [setattr(b.face, k, v.copy() if isinstance(v, np.ndarray) else v) for k, v in q["face"].items()]; s.made = (); s.snug = (); add = R.add
        def put(p, *a, **k):
            if p.name in R.mesh and (p.name not in old or len(R.mesh[p.name][1]) != len(p.V) or old[p.name][1] != len(p.V) or not np.array_equal(old[p.name][0], p.T) or old[p.name][0] is not p.T): R.show(p.name, False); del R.mesh[p.name], R._mesh_cache[p.name]
            return add(p, *a, **k)
        R.add = put
        try: s.models()
        finally: del R.add
        s.ever = getattr(s, "ever", set()) | set(old)
        for n in s.ever - set(s.made): n in R.mesh and R.show(n, False); R.mesh.pop(n, None); R._mesh_cache.pop(n, None)
        s.ever |= set(s.made)
        s.kept.update({n: (b.parts[n].V, b.parts[n].N) for n in s.made}); own = [o for o in s.ops if o.get("parts")]; s._put(apply(b, [dict(o, parts=k) for o in own if (k := [n for n in s.made if n.startswith(tuple(o["parts"]))])]) if own else ())

    # ---- 場所
    def cloths(s, petals=False): return {n: s.shot.b.parts[n] for n in s.made if hasattr(s.shot.b.parts.get(n), "petals")} if petals else {n: s.shot.b.parts[n] for n in s.made if hasattr(s.shot.b.parts.get(n), "cloth")}

    def seen(s, sheet, i):
        """布ごとに、表の点の (絵の横 cm, 高さ cm, 手前 m)"""
        s.ready(sheet); _, c = s.panel(sheet, i); o, out = 0, {}
        for n, p in s.parts:
            if hasattr(p, "cloth"): V = s.shot.V[o:o + len(p.V)][:p.grid[0] * p.grid[1]]; out[n] = np.c_[V @ c["r"] * 100, V @ c["u"] * 100, V @ c["n"]]
            elif hasattr(p, "petals"): V = s.shot.V[o:o + len(p.V)]; out[n] = np.c_[V @ c["r"] * 100, V @ c["u"] * 100, V @ c["n"]]
            o += len(p.V)
        return out

    def find(s, view, at, part=None):
        """絵の上の1点 → (布の名前, s, t)。いちばん手前の布"""
        best = None
        for n, X in s.seen(*view).items():
            if part and n != part: continue
            d = np.hypot(X[:, 0] - at[0], X[:, 1] - at[1]); k = np.flatnonzero(d < max(d.min() + .4, .8))
            if not len(k) or d.min() > 3: continue
            j = k[X[k, 2].argmax()]; P = s.shot.b.parts[n]
            if hasattr(P, "petals"):
                if best is None or X[j, 2] > best[0]: best = (X[j, 2], n, int(P.own[j]) + 1, 0.)
                continue
            C = P.cloth
            if best is None or X[j, 2] > best[0]: best = (X[j, 2], n, float(C["s"].ravel()[j]), float(C["t"].ravel()[j]))
        if best is None: raise ValueError(f"{view} の {at}（cm）に布がありません")
        return best[1:]

    def table(s, part=None):
        """布ごとのひだの一覧"""
        out = {}
        for n, p in s.cloths().items():
            if part and n != part: continue
            C = p.cloth; g = C["guide"]; out[n] = [dict(ひだ=i + 1, s=round((f["s0"] + f["s1"]) / 2 / g.size, 3), 角度=round(float(g.ang((f["s0"] + f["s1"]) / 2))), 幅mm=round((f["s1"] - f["s0"]) * 1000), 深さ=round(f["depth"]), 丸まり=round(f["round"]), 下がり=round(f["drop"]), 絵から=f["own"]) for i, f in enumerate(C["folds"])]
        for n, p in s.cloths(True).items():
            if not part or n == part: out[n] = [dict(f, 花びら=i + 1) for i, f in enumerate(p.petals)]
        return out

    def do(s, op, view=None, at=None, part=None, **k):
        if op not in (*cloth.OPS, "petal"): return super().do(op, view, at, **k)
        q = dict(op=op)
        if view: n, a, t = s.find(view, at, part); q.update(part=n, at=a if op == "petal" else round(a, 4) if op in ("fold", "split", "merge", "hem") else [round(a, 4), round(t, 3)])
        else:
            parts = {**s.cloths(), **s.cloths(True)}
            if part not in parts: raise ValueError(f"part に布の名前を書いてください（{'、'.join(parts)}）")
            q.update(part=part); at is None or q.update(at=at)
        q.update(k)
        s._change_sew(lambda edits: edits + [q])
        return q

    def keep_sew(s, edits):
        path = s.folder / "sew.json"
        _save_history(path, _history(path), edits)

    def _change_sew(s, change):
        path = s.folder / "sew.json"
        original = _history(path)
        edits = change(original[1])
        saved = _save_history(path, original, edits)
        try:
            s.renew()
        except Exception:
            # 再計算の間に他の操作で直した履歴に、古い版を書き戻さない。
            if _history(path) != saved:
                raise ValueError("再計算中に sew.json が変更されました。再読込してください")
            _save_history(path, saved, original[1])
            s.renew()
            raise
        if _history(path) != saved:
            raise ValueError("再計算中に sew.json が変更されました。再読込してください")
        return len(edits)

    def undo_sew(s, n=1):
        if type(n) is not int or n < 0:
            raise ValueError("取り消す数は0以上の整数で指定してください")
        if not n:
            return len(_history(s.folder / "sew.json")[1])
        return s._change_sew(lambda edits: edits[:max(0, len(edits) - n)])

    def compare(s, views, out, sheet="body8", size=(620, 620), zoom=(.5, .5, 1.), cols=4, fix=True):
        """向きごとに 上：設定画の色と3D、下：設定画の無地と3Dの無地"""
        from PIL import Image
        s.fix = fix; R = []
        for i in views: z = zoom[i] if isinstance(zoom, dict) else zoom; g = s.relief(sheet, i, size, z, "gray")[0]; R.append(np.concatenate([np.concatenate([s.art(sheet, i, size, z), s.draw(sheet, i, size, z)], 1), g], 0))
        R += [np.full_like(R[0], 255)] * (-len(R) % min(cols, len(R))); k = min(cols, len(R)); Path(out).parent.mkdir(parents=True, exist_ok=True); Image.fromarray(np.concatenate([np.concatenate(R[a:a + k], 1) for a in range(0, len(R), k)], 0)).save(out); return str(out)


def answer(d, q):
    """1回の頼みに答える。q: do [直し…]・undo・list・renew・views・zoom・size・out"""
    import time
    t = time.perf_counter(); r = {}
    if q.get("renew"): d.renew()
    if q.get("undo"): r["残した直し"] = d.undo_sew(int(q["undo"]))
    if q.get("do"): r["直した"] = [d.do(**dict(o)) for o in q["do"]]
    if q.get("bend"):
        from . import bend
        r["曲げ"] = bend.run(d); bend.show(r["曲げ"])
    if q.get("check"):
        from . import check
        r["確認"] = check.desk(d)
    if q.get("lines"):
        from ..line_compare import cloth as compare_lines
        if q.get("list"): r["布"] = d.table(q.get("part"))
        return r | compare_lines(d, q)
    if q.get("inspect"):
        from ..inspect_maps import report
        if q.get("list"): r["布"] = d.table(q.get("part"))
        return r | report(d, q.get("sheet", "body8"), q, "sew")
    if q.get("list") or not any(k in q for k in ("do", "undo", "views", "renew", "check", "bend")): r["布"] = d.table(q.get("part"))
    if q.get("views"): r["絵"] = d.compare(q["views"], q.get("out") or d.folder / "parts" / "服の並べ見.png", q.get("sheet", "body8"), tuple(q.get("size") or (620, 620)), tuple(q.get("zoom") or (.5, .5, 1.)), fix=q.get("fix", True))
    r["秒"] = round(time.perf_counter() - t, 2); return r
