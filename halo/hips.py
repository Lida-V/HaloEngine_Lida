# Copyright (c) 2026 Lida
"""股・脚の付け根・お尻を測り、図と値の案を出す（python -m halo hips <作品>）。測り方は halo/body/hips.py、直す設定は作品の outline.json の crease・rings・straddle・steady・hip。
服を着せる前の体で、立ち姿・脚を左右へ開いた姿（180度近い開脚まで）・片脚を前へ上げた姿（ひざが胸の近くに来るまで）を測り、目安から外れた所だけに値の案を作って、今と並べる。作品は --write を付けたときだけ変える。
保存した人物から自動で見つける印は join（python -m halo notes <作品> --round の「股とお尻」）"""
import json
import pickle
from pathlib import Path

import numpy as np

from .body import hips as H
from .loops import moved

KEYS = "crease", "rings", "straddle", "steady", "hip"
FIND = "股とお尻"
AFTER = "お尻の輪", "付け根の線", "腰を留める", "直し", "皿の輪", "網目の輪", "揺れ"      # 組み立てで、この段より前が「直す前の体」
DROP = 14, 18, 22, 26      # crease の drop（mm）を、小さい方から試す
NEARLY = 1.      # crease は、いちばん良い値から これ（mm）以内に入る、いちばん小さい drop を選ぶ。目安ぎりぎりの値にすると、線が股の底の手前で終わる
MORE = {"rings": [{"across": a, "up": u} for a, u in ((.5, .8), (.7, .9), (.9, 1.))], "straddle": [{"hollow": 5, "reach": v} for v in (.55, .7, .8)], "steady": [{"waist": 1, "shade": True}], "hip": [{}]}
# 骨の目印：股の関節から、女性の平均の寸法で置いた目安（m。±1〜2cm）。恥骨の下端・上端、尾骨の先、坐骨
BONES = {"恥骨の下端": (.032, 0, -.043), "恥骨の上端": (.053, 0, -.008), "尾骨の先": (-.076, 0, -.015), "坐骨": (-.030, .058, -.072)}
CLOTH, SKIN, NOW, NEW = (206, 203, 228), (240, 232, 226), (150, 150, 158), (30, 110, 220)


# ── 体を用意する ─────────────────────────────────────────

def body(folder):
    """服を着せる前・股とお尻を直す前の体と、体の比率（無ければ None）と、作品に書いてある直し"""
    from . import edit, person, spec
    from .body import outline
    c = spec.normalize(json.loads((folder / "project.json").read_text("utf8")))["character"]
    if not (folder / "models").exists(): c = {**c, "outfit": {**c["outfit"], "type": "none", "socks": "none"}, "hair": {**c["hair"], "style": "none"}}      # 組み込みの服は体と一緒に作られ、隠れた肌の面が外れているので、外して見る
    q = person.chain(c, folder, shade=True); names = [x[0] for x in q.steps]; at = names[next(i for i, n in enumerate(names) if n in AFTER) - 1]; b = person.build(c, folder, shade=True, upto=at)[0]; return b, getattr(q, "figure", None), edit.saved_ops(folder) if "直し" in names else None, {k: v for k, v in (outline.load(folder) or {}).items() if k in KEYS}


def finish(raw, q, figure=None, ops=None, lit=True):
    """直す前の体 raw へ、設定 q（KEYS だけ）を組み立てと同じ順に当てた体。lit=False は、陰影の向きを作らない（形だけを見るとき。約半分の時間）"""
    from . import edit
    from .body import crease, hip_bend, seat_rings, steady, straddle
    b = pickle.loads(pickle.dumps(raw, 5))
    if not lit: b.face.nkeys = None
    if "rings" in q: seat_rings.apply(b, q["rings"])
    if "crease" in q: crease.apply(b, q["crease"], figure)
    if "steady" in q: steady.pin(b, q["steady"])
    if ops: edit.apply(b, ops)
    if figure:
        from .body import figure as F
        b.figure = figure; F.apply(b)
    if "straddle" in q: straddle.apply(b, q["straddle"])
    if "hip" in q and hip_bend.fits(b): hip_bend.apply(b, q["hip"])
    if "steady" in q and lit: steady.light(b, q["steady"])
    return b


# ── 値の案 ──────────────────────────────────────────────

def bad(m): return [k for k, v in m.items() if not v["良い"]]


def plan(raw, had, figure=None, ops=None, say=None):
    """→ (設定, 当てた体, 測った数, 見送った訳)。had は作品に書いてある設定（残す）。目安に入っている項目には何も足さない"""
    q = {k: dict(v) for k, v in had.items()}; b = finish(raw, q, figure, ops); m = H.measure(b, False); base = H.folds(b); no = {}; last = None
    far = lambda r: sum(max(0., v["値"] - H.LIMIT[k][0]) / H.LIMIT[k][0] for k, v in r.items() if v["値"] is not None)      # 目安までの外れ
    for key in KEYS:      # 組み立てで当てる順に決める
        now = {k: v for k, v in m.items() if H.LIMIT[k][2] == key}
        if not bad(now): continue
        good = []
        for t in ([{**q.get(key, {}), "drop": d} for d in DROP if d >= q.get(key, {}).get("drop", 0)] if key == "crease" else [{**q.get(key, {}), **v} for v in MORE[key]]):
            c = finish(raw, {**q, key: t}, figure, ops, key in ("steady", "hip")); r = H.measure(c, False, key); f = H.folds(c); worse = {n: f"{base[n]}→{f[n]}" for n in f if f[n] > base[n] + H.ROOM["内もも" not in n]}
            if say: say(f"  {key} {json.dumps(t, ensure_ascii=False)}：" + "　".join(f"{k} {v['値']}{H.LIMIT[k][1]}" for k, v in r.items()) + (f"　× 折れが増える {worse}" if worse else ""))
            if worse or far(now) - far(r) <= .02: continue
            good.append((t, r, f)); last = ({**q, key: t}, c) if key == "hip" else None      # hip は最後の段で時間も掛かるので、試した体をそのまま使う
            if key != "crease" and not bad(r): break
        if not good: no[key] = "四角の並びが読めない網目なので、当てられません" if raw.face.quads is None or not len(raw.face.quads) else "試した値では、目安に近づかないか、別の所が折れました"; continue
        line = lambda x: max(v["値"] for v in x[1].values()); q[key], r, base = min(good, key=lambda x: far(x[1])) if key != "crease" else next(x for x in good if line(x) <= min(map(line, good)) + NEARLY); m = {**m, **r}
    if q != had: b = last[1] if last and last[0] == q else finish(raw, q, figure, ops); m = H.measure(b, False)
    return q, b, m, no


# ── 図 ─────────────────────────────────────────────────

def cut(h, axis, at):
    """肌を平面で切った線分 (n, 2, 3)。長さは太ももの骨 38cm の体での m、原点は股の関節の高さのまん中"""
    V, T = h.R, h.F; d = V[:, axis] - at; s = d[T] > 0; T = T[s.any(1) & ~s.all(1)]; out = []
    for i in range(3): a, b = T[:, i], T[:, (i + 1) % 3]; m = (d[a] > 0) != (d[b] > 0); w = np.where(m, d[a] / np.where(m, d[a] - d[b], 1), np.nan)[:, None]; out.append(V[a] + (V[b] - V[a]) * w)
    P = np.stack(out, 1); k = np.argsort(np.isnan(P[:, :, 0]), 1, kind="stable")[:, :2]; return np.take_along_axis(P, k[:, :, None], 1) if len(P) else np.zeros((0, 2, 3))


def sections(rows, path):
    """rows [(見出し, 体)]（1つか2つ）の、骨盤まわりの断面を重ねた図。真下から見た絵の代わりに、水平に切った線で股の底を見る"""
    import cv2
    from . import flow
    S = 34; Hs = [H.Hip(b) for _, b in rows]; cr = (Hs[-1].cr - Hs[-1].at[2]) / Hs[-1].s if Hs[-1].cr is not None else -.05; joint = (0, Hs[0].side, 0); cells = []
    J = {"股の関節": joint, **BONES}
    for title, note, axis, at, (x0, x1, y0, y1), marks in (
        ("横から：体のまん中", "右が前", 1, .0005, (-13, 13, -14, 6), ("恥骨の下端", "恥骨の上端", "尾骨の先")), ("正面：付け根の線の所", "前から見る", 0, .055, (-13, 13, -14, 6), ()), ("正面：股の関節の所", "前から見る", 0, 0., (-13, 13, -14, 6), ("股の関節",)), ("正面：坐骨の所", "前から見る", 0, -.030, (-13, 13, -14, 6), ("坐骨",)),
        ("水平：股の底のすぐ上", "上が前", 2, cr + .004, (-13, 13, -14, 9), ("恥骨の下端",)), ("水平：股の底の 1.5cm 上", "上が前", 2, cr + .015, (-13, 13, -14, 9), ("恥骨の下端",)), ("水平：お尻の丸みの所", "上が前", 2, -.005, (-13, 13, -14, 9), ("尾骨の先",)), ("水平：お尻の下の折れ目", "上が前", 2, cr - .018, (-13, 13, -14, 9), ("坐骨",))):
        u, v = {0: (1, 2), 1: (0, 2), 2: (1, 0)}[axis]; W, D = (x1 - x0) * S, (y1 - y0) * S; im = np.full((D, W, 3), 255, np.uint8); P = lambda p: (int(round((p[u] * 100 - x0) * S * 8)), int(round((y1 - p[v] * 100) * S * 8)))
        for k in range(x0, x1 + 1): cv2.line(im, ((k - x0) * S, 0), ((k - x0) * S, D), (228, 230, 236) if k % 5 else (200, 203, 214), 1)
        for k in range(y0, y1 + 1): cv2.line(im, (0, (y1 - k) * S), (W, (y1 - k) * S), (228, 230, 236) if k % 5 else (200, 203, 214), 1)
        for h, c in zip(Hs, (NOW, NEW) if len(Hs) > 1 else (NEW,)):
            for a, b in cut(h, axis, at): cv2.line(im, P(a), P(b), c, 5, cv2.LINE_AA, 3)
        T = []
        for n in marks:
            for sd in (1, -1) if J[n][1] else (1,): p = P((J[n][0], J[n][1] * sd, J[n][2])); cv2.circle(im, p, 8 * 8, (214, 60, 60), -1, cv2.LINE_AA, 3); T += [(p[0] // 8 + 13, p[1] // 8 - 12, 18, n, (180, 40, 40))] if sd == 1 else []
        cells.append((flow.text(im, T) if T else im, title, note))
    h = min(c[0].shape[0] for c in cells); cells = [(c[0][:h], *c[1:]) for c in cells]; im = flow.board("骨盤まわりの断面（1ます1cm）　" + ("灰＝" + rows[0][0] + "　青＝" + rows[1][0] if len(rows) > 1 else "青＝" + rows[0][0]) + "　赤＝骨の目印（女性の平均の寸法で置いた目安）", cells, 4); return _save(im, path)


def pictures(rows, path):
    """rows [(見出し, 体)] を、立ち姿・開いた姿・片脚を上げた姿で並べた網目の図。下ばきの所を布の色で塗る"""
    from . import flow
    from .modeling import pair_triangles
    from .quality.pose import crouch
    cells = []
    for lab, b in rows:
        h = H.Hip(b); F = pair_triangles(h.F)[0]; C = h.R[np.maximum(F, 0)].mean(1); u = np.unique(F[F >= 0]); at = np.full(len(h.V), -1); g = np.unique(h.g[u], return_inverse=True)[1].ravel(); at[u] = g; first = np.zeros(g.max() + 1, int); first[g] = u; Q = np.where(F >= 0, at[np.maximum(F, 0)], -1); tint = [CLOTH if -.125 < z < .078 else SKIN for z in C[:, 2]]
        for title, V, yaw, pitch, dz in (("立ち・正面", h.V, 0, 0, 0), ("立ち・後ろ", h.V, 180, 0, 0), ("脚を35度開く・正面", h.moved(*h.open(35)), 0, 0, 0), ("左脚を85度上げる・斜め後ろ", h.moved(*h.up(85)), 130, 0, 0), ("左脚を85度上げる・後ろ", h.moved(*h.up(85)), 180, 0, 0), ("左ひざを胸へ上げる・横", h.moved(*h.up(130)), 60, 0, 0), ("左右の開脚・正面", h.moved(*h.open(88)), 0, 0, 0), ("しゃがんでひざを開く・斜め後ろ", h.moved("しゃがむ125度", crouch(125)), 150, 0, 0), ("脚を横へ66度・横", h.moved(*h.open(66)), 80, 0, 0)):
            cells.append((flow.wire(V[first], Q, yaw, pitch, (460, 460), at=h.at + [0, 0, (-.03 + dz) * h.s], span=.44 * h.s, tint=tint, line=.45, poles=False), f"{lab}　{title}", ""))
    return _save(flow.board("股とお尻：立ち姿と、動かした姿", cells, 9), path)


def _save(im, path):
    import cv2
    path.parent.mkdir(parents=True, exist_ok=True); cv2.imencode(path.suffix, im[:, :, ::-1], [1, 92])[1].tofile(path); return path


# ── 命令 ────────────────────────────────────────────────

def report(rows):
    """rows [(見出し, 数)] を1つの表にして出す"""
    for k, (hi, unit, key, what) in H.LIMIT.items():
        print(f"{k}　" + " → ".join(f"{lab} {'読めない' if m[k]['値'] is None else str(m[k]['値']) + unit}{'' if m[k]['値'] is None else ' ○' if m[k]['良い'] else ' ×'}" for lab, m in rows) + f"　（目安 {hi:g}{unit} まで）\n　　{what}")


def run(project, out=None, write=False, now=False, say=lambda t: print(t, flush=True)):
    from .body import outline
    folder = Path(project); folder = folder if folder.is_dir() else folder.parent; out = Path(out or Path("work/hips") / folder.resolve().name); raw, figure, ops, had = body(folder); a = finish(raw, had, figure, ops); m = H.measure(a, False); rows = [("今", a)]; nums = [("今", m)]; new, no = {}, {}
    if not now and bad(m):
        say("目安から外れた所の値を試します"); q, b, r, no = plan(raw, had, figure, ops, say)
        if q != had: new = {k: v for k, v in q.items() if v != had.get(k)}; rows.append(("案", b)); nums.append(("案", r))
    if all(v["値"] is None for v in m.values()): print("股の面が、肌の部品にありません（服と一体の素体）。測れません"); return dict(ok=False, 今={}, 外れ=[], 案={}, 見送り={"全部": "股の面が、肌の部品にありません"})
    report(nums); print("図", sections(rows, out / "断面.jpg"), "・", pictures(rows, out / "姿.jpg"))
    for k, v in no.items(): print(f"見送り {k}：{v}")
    out.mkdir(parents=True, exist_ok=True); (out / "数.json").write_text(json.dumps(dict(nums), ensure_ascii=False, indent=1), "utf8"); d = moved(a, rows[-1][1]) if new else None
    if new: print(f"案：{json.dumps(new, ensure_ascii=False)}\n立ち姿の面の動き：99%が {d[0]}mm 以内、最大 {d[1]}mm。図を見て、形が良ければ --write で入れてください")
    if new and write:
        f = folder / outline.FILE; q = json.loads(f.read_text("utf8")) if f.is_file() else {}
        if f.is_file(): (out / "前の_outline.json").write_text(f.read_text("utf8"), "utf8")
        q.update(new); outline.validate(q); f.write_text(json.dumps(q, ensure_ascii=False).replace("}, ", "},\n ") + "\n", "utf8"); print(f"{f} に書きました。服を着せた姿と、曲げたときの崩れ（python -m halo bends {project}）を見てください")
    elif new: print(f"作品は変えていません。--write で {outline.FILE} に書きます")
    elif not now: print("直す所はありません" if not bad(m) else "値の案は作れませんでした")
    return dict(ok=True, 今={k: v["値"] for k, v in m.items()}, 外れ=bad(m), 案=new, 案の数={k: v["値"] for k, v in nums[-1][1].items()} if new else None, 見送り=no, 面の動きmm=d, 図=str(out))


def register(p):
    p.add_argument("project"); p.add_argument("--now", action="store_true", help="今の体を測るだけ"); p.add_argument("--write", action="store_true", help="案を作品の outline.json に書く"); p.add_argument("--out", help="図と数の保存先（省くと work/hips/<作品>）")


def command(a): return run(a.project, a.out, a.write, a.now)


# ── 自動の印と、確認画面の姿勢 ─────────────────────────────────

POSES = {"脚を開く（20度）": ("open", 20), "脚を大きく開く（35度）": ("open", 35), "左脚を85度上げる": ("up", 85), "左ひざを胸へ上げる": ("tuck", 130), "左右の開脚": ("open", 88), "前後の開脚": ("stride", 176), "しゃがんでひざを開く": ("crouch", 125), "脚を横へ上げる（66度）": ("open", 66)}
SEEN = {      # 項目: (見る姿勢, 左右の向き, 印を付ける所（左。股の関節から m、高さは股の底から）, 直し方の説明)
    "付け根の線の下の端": ("立ち", 0, ((.08, .020, .011), (.08, .040, .036)), "お腹と ももの間の線を、股の底の近くまで続ける"), "お尻の輪": ("立ち", 180, None, "網目の輪を、丸みの頂点へ寄せる（形は変わらない）"),
    "内ももの垂れ": ("脚を大きく開く（35度）", 0, ((.02, .015, -.060), (.02, .015, -.120)), "内ももを、股から ひざへ張った線にする"), "腰の縁の段": ("左脚を85度上げる", 180, ((-.09, .045, .138), (-.09, -.045, .138)), "腰の後ろを、骨盤に留める"), "お尻の陰影": ("左脚を85度上げる", 130, None, "お尻の陰影の向きを決め直す"),
    "ももの細り": ("左ひざを胸へ上げる", 45, ((.06, .09, -.030), (.06, .09, -.070)), "骨と肉の模型で、ももの上側の厚みを保つ"), "お尻の角": ("左ひざを胸へ上げる", 90, ((-.08, .07, .010),), "骨と肉の模型で、お尻を丸く張らせる"), "しゃがんだお尻の角": ("しゃがんでひざを開く", 150, ((-.08, .09, .020),), "骨と肉の模型で、曲げながら外へ開く向きの形も作る"), "腰の外側の溝": ("脚を横へ上げる（66度）", 80, ((.0, .06, .110),), "腰の外側の皮膚の縮みを、広い範囲へ配る"), "開脚の内もも": ("左右の開脚", 0, ((.0, .02, -.060), (.0, .02, -.120)), "骨と肉の模型で、内ももを股から ひざへ張った線にする"), "左右の差": ("立ち", 0, ((.06, .05, .030),), "左右で違う値を書いていないか、手順を見る")}


def poses(rig):
    """確認画面と自動の印で選べる、脚を開く・上げる姿勢 {名前: (D, P)}。腕は、体に掛からないように少し上げる"""
    from .quality.pose import X, apart, crouch, raised, rot, stride, tucked, world
    arm = {"UpperArm.L": rot(X, 25), "UpperArm.R": rot(X, -25)}; return {n: rig.fk(world(rig, {**arm, **dict(open=apart, up=raised, tuck=tucked, stride=stride, crouch=crouch)[k](d)}), np.zeros((1, 3))) for n, (k, d) in POSES.items()}


def marks(eyes):
    """保存した人物の、股とお尻の崩れ → 印の並び（halo/notes_auto.py の FIND）"""
    from scipy.spatial import cKDTree
    from . import notes_auto as A
    s = eyes.scene; b = s.base; h = H.Hip(b); tight = H.tight(b); m = H.measure(b, h=h); out = []
    if not bad(m): return out
    off = {"スカート"} & set(getattr(s, "sets", ())) if tight else set()      # 下ばきを履いていれば、スカートを外した視点にする。付けたままだと、崩れが布の下に隠れて見えない
    P = [(p, np.unique(p.T)) for p in (b.face, *tight)]; own = np.concatenate([np.full(len(i), k) for k, (_, i) in enumerate(P)]); ids = np.concatenate([i for _, i in P]); tree = cKDTree(np.concatenate([(np.asarray(p.V, float)[i] - h.at) / h.s for p, i in P])); cr = (h.cr - h.at[2]) / h.s      # 見えている肌と、肌に沿う布の点
    def pin(q): k = int(tree.query(q)[1]); p = P[own[k]][0]; return A.spot(s, p.name, p, int(ids[k]))
    for k in bad(m):
        hi, unit, key, what = H.LIMIT[k]; pose, yaw, at, want = SEEN[k]; v = m[k]["値"]
        if k == "お尻の陰影": pins = [A.spot(s, p.name, p, int(i)) for p, L in h.rough[-1:] for i in L[:: max(1, len(L) // 4)][:4]]
        elif at is None: pins = [pin([-.10, sd * m[k]["詳しく"]["左"]["頂点cm"][0] / 100 / h.s, (m[k]["詳しく"]["左"]["頂点cm"][1] / 100 - h.at[2]) / h.s]) for sd in (1, -1)]
        else: pins = [pin([x, y * sd, z + cr]) for sd in ((1,) if "上げる" in pose else (1, -1)) for x, y, z in at]
        M = [dict(kind="pin", at=pins)]; view = A.look_at(s, M, yaw, 0., pose=pose, clay=True, wide=.5); out.append(dict(find=FIND, key=f"{FIND} {k}", value=v, text=f"{k}：{v}{unit}（目安 {hi:g}{unit} まで）。{what}", want=want + (f"。outline.json の {key}（python -m halo hips <作品> で値の案と図）" if key else ""), marks=M, view=dict(view, hidden=sorted({*view["hidden"], *off})), score=2. + min(v / hi, 4.)))
    return out


def join():
    """自動の印に「股とお尻」を、確認画面に脚を開く・上げる姿勢を足す。何度呼んでも同じ"""
    from . import notes as N, notes_auto as A
    A.FIND.setdefault(FIND, marks); A.LIMIT.setdefault(FIND, 0.); A.UNIT.setdefault(FIND, "")
    if FIND not in A.ALWAYS: A.ALWAYS = (*A.ALWAYS, FIND)      # 全体の形の違いなので、細かい印の数に押し出されない
    if not getattr(N.poses, "hips", False):
        was = N.poses
        def more(rig, folder): return {**was(rig, folder), **poses(rig)}
        more.hips = True; N.poses = more


def with_marks(command):
    """halo notes の命令を、印と姿勢を足してから動かす"""
    def go(a): join(); return command(a)
    return go
