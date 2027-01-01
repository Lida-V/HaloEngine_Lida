# Copyright (c) 2026 Lida
"""ひざ・ひじの曲がり方を、骨と肉の動きから作り直す道具の入口。今の曲がり方を測り、図にし、設定を作品へ書く。

  python -m halo joints <作品>                 今の曲がり方と、作り直した案を、数と図で並べる（作品は変えない）
  python -m halo joints <作品> --only ひざ      ひざだけ（ひじ も同じ）
  python -m halo joints <作品> --joint 45       関節の位置を変えた案（--only と一緒に。ひざは --smooth も）
  python -m halo joints <作品> --write          案の設定を <作品>/outline.json に書く。次の組み立てから使われる
  python -m halo joints <作品> --now            今の姿だけを測る（作り直した案は組まない）
  --out フォルダ                               図と数の置き場所（省くと work/joints/<作品名>）

作り直しの中身は halo/body/kneecap.py（ひざ）・elbow.py（ひじ）・cover.py（ひざを覆う服）・flesh.py（肉の模型）
  joint   関節の位置。ひざは前の面から、ひじは後ろの面からの、太さに対する割合（%）
  smooth  ひざの皿の両わきに彫った溝を、曲げたときにならす長さ（mm）
表の見方（左右の悪い方を出す）
  突き抜け   いちばん外の面どうしが交わる線の長さ cm。関節の前後 20cm で、布や肌が互いに 0.5mm より深く入り込んでいる所（面の細かさで変わらないように、数でなく長さで見る）
  見える肌   服で隠れているはずの肌が、外から見える面積 cm²（立ち姿で隠れている人だけ測る）
  広がり     内側で押された肉が、横へ出た量 mm
  陰影       面の向きと、描く陰影の向きのずれ（度。95%の点がこの値まで）
  つぶれ     斜めにつぶれた四角の割合 %
数が良くても、見た目が良いとは限らない。必ず図を見る。試験は tests/bodyfit_check.py と tests/joints_check.py"""
import json
from pathlib import Path

import numpy as np

from .body.cover import seams

JOINTS = {"ひざ": ("knee", "LowerLeg", {"joint": 50, "smooth": 60}, (45, 90, 120, 140)), "ひじ": ("elbow", "Forearm", {"joint": 42}, (45, 90, 120, 145))}
AROUND = .10       # 関節からこの長さまでを測る m
REACH = .2         # 突き抜けを見る範囲（関節から m）。深く曲げると、ゆとりのある服は手首・足首の近くまで触れる
EYES = 64          # 見える肌を数える向きの数
SEEN = 3           # この数より少ない向きからしか見えない面は数えない（面と面のさかいを光線がすり抜けた物）


def pose(b, name, sd, deg):
    """関節だけを deg 度曲げた骨 → (回転, 位置, 補正の効き具合)"""
    from .body import fix
    r = b.rig; D, P = r.fk(fix.pose_G(r, fix.poses()[JOINTS[name][0] + "90"], float(deg), sd), np.zeros((1, 3)))[:2]; w = {k: float(np.ravel(v)[0]) for k, v in b.drive(D).items()}; return D, P, {k: v for k, v in w.items() if abs(v) > 1e-6}


def across(b, sd, deg):
    """腕を70度下ろし、前腕を水平に deg 度回した骨。ひじの折れる向きから外れるので、曲げの補正は一部しか効かない"""
    from .move.tools import X, Z, deg as turn
    r = b.rig; s = 1 if sd == "L" else -1; D, P = r.fk({f"UpperArm.{sd}": turn(X, np.array([-70. * s])), f"Forearm.{sd}": turn(Z, np.array([-float(deg) * s]))}, np.zeros((1, 3)))[:2]; w = {k: float(np.ravel(v)[0]) for k, v in b.drive(D).items()}; return D, P, {k: v for k, v in w.items() if abs(v) > 1e-6}


def shape(b, p, at):
    """曲げた部品 p → (点, 点ごとの骨の回転の混ぜ, 骨で曲げる前の点)"""
    from .body import turn
    D, P, w = at; X = p.V + sum((p.keys[k] * v for k, v in w.items() if k in p.keys), np.zeros_like(p.V)); return *turn.skinned(p, b.rig, D, P, X), X


def shade(p, at, A, X):
    """曲げた部品 p の、描く陰影の向き"""
    from .core.geom import normals
    w = at[2]; g = seams(p); T = np.asarray(p.T); n0 = normals(p.V, T, g); N = (p.N if p.N is not None else n0) + normals(X, T, g) - n0
    for k, (i, d) in (p.nkeys or {}).items():
        if "*" in k: a, z = k.split("*"); a = w.get(a, 0.); s = 4 * a * w.get(z, 0.) if z else 0.
        else: s = w.get(k, 0.)
        if s > 1e-4: N[i] = N[i] + d * s
    N = np.einsum("nij,nj->ni", A, N); return N / np.maximum(np.linalg.norm(N, axis=1), 1e-9)[:, None]


def limb(b, p, name, sd):
    """部品 p の点が、sd 側の脚（腕）か"""
    from .body.cover import _limb
    return _limb(p, sd, JOINTS[name][0]) > .5


def outer(b, name, sd="L"):
    """関節のまわりで、いちばん外に見える物 → (部品, その外の面)。関節を一周おおって沿う服があれば服、無ければ肌"""
    from .body.cover import _outer, radial, wraps
    from .body.elbow import SLEEVE
    f = b.face; J = JOINTS[name][0]; at = b.rig.H[b.rig.i[f"{JOINTS[name][1]}.{sd}"]]; best = None; ax = 2 if name == "ひざ" else 1; size = lambda o: np.linalg.norm(o, axis=1); k = limb(b, f, name, sd) & (np.abs(f.V[:, ax] - at[ax]) < .03); R = float(np.median(size(radial(b, f.V[k], J, sd))))
    for p in b.parts.values():
        h = wraps(b, p, J, sd)
        if h is None or h > max(1.6 * R, R + SLEEVE if name == "ひじ" else 0) or (best and h <= best[2]): continue      # 離れて垂れる服は測らない（ひじは、一緒に解く長袖までを測る）
        k = limb(b, p, name, sd) & (size(p.V - at) < .24); T = np.asarray(p.T); T = T[k[T].all(1)]; g = seams(p); m = g.max() + 1; X = np.zeros((m, 3)); X[g] = p.V; i = np.unique(g[k]); o = radial(b, X[i], J, sd); T = T[_outer(X, g[T], m, i, size(o), o)[g][T].all(1)]
        if len(T) > 50: best = p, T, h
    if best: return best[:2]
    T = np.asarray(f.T); return f, T[(limb(b, f, name, sd) & (size(f.V - at) < .24))[T].all(1)]


def visible(b, name, sd, deg):
    """関節のまわりの肌のうち、服の外から見える面積 cm²。ひじは、腕を下ろして前腕を横へ回した姿も見て、大きい方を返す"""
    return max(_visible(b, name, sd, at) for at in ([pose(b, name, sd, deg)] + ([across(b, sd, deg)] if name == "ひじ" and deg else [])))


def _visible(b, name, sd, q0):
    from .core.geom import Tree
    k = np.arange(EYES) + .5; f = np.arccos(1 - 2 * k / EYES); a = np.pi * (1 + 5 ** .5) * k; eyes = np.stack([np.cos(a) * np.sin(f), np.sin(a) * np.sin(f), np.cos(f)], 1); V, T, n = [], [], 0; j = b.rig.i[f"{JOINTS[name][1]}.{sd}"]; at0 = b.rig.H[j]; at = q0[1][j, 0]; F = None
    for p in b.parts.values():
        if not len(p.T) or not p.W or not (p is b.face or any(m.visible for m in p.mats)): continue
        q = shape(b, p, q0)[0]; t = np.asarray(p.T); V.append(q); T.append(t[(np.linalg.norm(q - at, axis=1) < .45)[t].any(1)] + n)
        if p is b.face: near = np.linalg.norm(p.V - at0, axis=1) < AROUND; F = t[near[t].all(1)] + n
        n += len(q)
    if F is None or not len(F): return 0.
    V, T = np.concatenate(V), np.concatenate(T); N = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); A = np.linalg.norm(N, axis=1); N = N / np.maximum(A, 1e-15)[:, None]; c = V[F].mean(1) + N * 2e-5; see = np.zeros(len(F), int); tree = Tree(V, T)
    for e in eyes: i = np.flatnonzero(N @ e > .05); see[i] += ~np.isfinite(np.ravel(tree.ray(c[i], np.broadcast_to(e, (len(i), 3)), .45)[0]))
    return float(A[see >= SEEN].sum() * 5e3)


def measure(b, name):
    """関節 name の曲がり方 → {部品, 度ごとの数}"""
    from .body.cover import pierced
    from .core.geom import normals
    from .modeling import pair_triangles
    out = {}; part, covered = {}, visible(b, name, "L", 0) < 1.
    for sd in "LR":
        p, S = outer(b, name, sd); part[sd] = p.name
        if covered and p is b.face: return None      # 見えるのは広く垂れる袖やすそだけで、中の肌を測っても意味がない
        j = b.rig.H[b.rig.i[f"{JOINTS[name][1]}.{sd}"]]; ax = 2 if name == "ひざ" else 1; cross = 1 if name == "ひざ" else 2; d = np.abs(p.V[:, ax] - j[ax]); T = S[(d < AROUND)[S].all(1)]; g = seams(p); u = np.unique(S); i = np.unique(T)
        if len(T) < 50: return None      # ゆったりした服の中に隠れていて、測れる面が無い
        Q = [q for q in pair_triangles(T)[0] if len(q) == 4 and min(q) >= 0]; Q = np.array(Q).reshape(-1, 4)
        slim = lambda V: 0. if not len(Q) else (lambda e: float((np.degrees(np.arccos(np.clip(-(np.roll(e, 1, 1) * e).sum(2), -1, 1))) - 90).__abs__().max(1).__gt__(55).mean() * 100))((lambda e: e / np.maximum(np.linalg.norm(e, axis=2), 1e-12)[..., None])(np.roll(V[Q], -1, 1) - V[Q]))
        for deg in (0, *JOINTS[name][3]):
            q0 = pose(b, name, sd, deg); V, A, X = shape(b, p, q0); N = shade(p, q0, A, X); n = np.zeros_like(V); n[:] = normals(V, S, g); off = np.degrees(np.arccos(np.clip((N[i] * n[i]).sum(1), -1, 1))); r = dict(突き抜け=pierced(V, S[(d < REACH)[S].all(1)], g), 広がり=float(np.ptp(V[i, cross]) * 1000), 陰影=float(np.percentile(off, 95)), つぶれ=slim(V))
            if covered: r["見える肌"] = visible(b, name, sd, deg)
            q = out.setdefault(deg, {}); [q.__setitem__(k, max(q.get(k, 0), v)) for k, v in r.items()]
    for deg in JOINTS[name][3]:      # 広がりとつぶれは、伸ばしたときとの差
        for k in ("広がり", "つぶれ"): out[deg][k] -= out[0][k]
    return dict(部品=part["L"], 度={d: {k: round(v, 1) for k, v in q.items()} for d, q in out.items() if d})


def picture(rows, name, path):
    """rows [(見出し, 人物, 数)] を、角度ごとに並べた網目の図"""
    import cv2
    from . import flow
    cells = []; rows = [x for x in rows if x[2]]
    if not rows: return None
    for lab, b, r in rows:
        p, S = outer(b, name); at = b.rig.H[b.rig.i[f"{JOINTS[name][1]}.L"]]; ax = 2 if name == "ひざ" else 1; F = S[(np.abs(p.V[:, ax] - at[ax]) < .17)[S].all(1)]
        for deg in (0, *JOINTS[name][3]):
            V = shape(b, p, pose(b, name, "L", deg))[0]; q = r["度"].get(deg); yaw, pitch = (90, 0) if name == "ひざ" else (0, 89); cells.append((flow.wire(V, F, yaw, pitch, (420, 420), at=at, span=.40, line=.5, poles=False), f"{lab}　{deg}度", "" if not q else f"突き抜け {q['突き抜け']}cm　陰影 {q['陰影']}度" + (f"　見える肌 {q['見える肌']}" if "見える肌" in q else "")))
    im = flow.board(f"{name}（{'本人の左横' if name == 'ひざ' else '真上'}から。{rows[0][2]['部品']}）", cells, 1 + len(JOINTS[name][3])); path.parent.mkdir(parents=True, exist_ok=True); cv2.imencode(path.suffix, im[:, :, ::-1], [1, 92])[1].tofile(path); return path


def report(lab, name, r):
    if r is None: return print(f"{name} {lab}：ゆったりした服の中に隠れていて、測れる面がありません")
    print(f"{name} {lab}（{r['部品']}）"); [print(f"   {d:3d}度  " + "　".join(f"{k} {v}" for k, v in q.items())) for d, q in r["度"].items()]


def stood(a, b):
    """伸ばした姿の、二人の面の差の最大 (部品, mm)。輪を足した服もあるので、相手の面までの距離で測る"""
    from .core.geom import Tree
    top = "", 0.
    for n, p in a.parts.items():
        q = b.parts.get(n)
        if q is None or not len(p.V) or not len(q.T) or (len(p.V) == len(q.V) and np.array_equal(p.V, q.V)): continue
        i = np.unique(q.T); X = q.V[i if len(p.V) != len(q.V) else i[np.abs(p.V - q.V)[i].max(1) > 1e-7]]      # 服の下などで面を外した所の、使われていない点は見ない
        if not len(X): continue
        T = np.asarray(p.T) if len(p.T) else None; T = getattr(a, "skin_T", None) if p is a.face and getattr(a, "skin_T", None) is not None else T
        if T is None: continue
        d = float(np.linalg.norm(Tree(p.V, T).near(X)[0] - X, axis=1).max() * 1000); top = max(top, (n, round(d, 2)), key=lambda x: x[1])
    return top


def build(folder):
    from . import person, spec
    c = spec.normalize(json.loads((folder / "project.json").read_text("utf8")))["character"]; return person.build(c, folder, shade=True)[0]


def fits(b, n):
    """この人物の関節 n を作り直せるか"""
    from .body import elbow, kneecap
    return {"ひざ": kneecap, "ひじ": elbow}[n].fits(b)


WORSE = 1., .5      # これより増えたら悪くなったとみなす：突き抜け cm・見える肌 cm²


def settle(b, name, q):
    """最初から入れた設定（auto）を当てる。曲げの補正を持たない素体では何もせず、曲げて測って悪くなる服（網目の粗い自動の服など）では元のまま残す → 使う人物。残した訳は b.unbent に書く"""
    from copy import deepcopy
    from .body import elbow, kneecap
    if not fits(b, name): return b
    new = deepcopy(b)
    try: {"ひざ": kneecap, "ひじ": elbow}[name].apply(new, q)
    except ValueError:      # 服で隠れた肌は外してあるので、体と服の組み合わせによっては関節の面を測れない（小柄の体に自動の服、標準の体にひざ丈の靴や半袖）。頼まれた設定ではないので、組み立ては止めない
        b.unbent = {**getattr(b, "unbent", {}), name: "服で隠した肌が外してあり、関節の前後の面を測れないので、元の曲がり方のままにしています"}; return b
    u, v = measure(b, name), measure(new, name)
    if u is None or v is None: return new      # 広い服の中に隠れていて測れない
    u, v = u["度"], v["度"]; bad = [d for d in u if any(v[d].get(k, 0) > u[d].get(k, 0) + w for k, w in zip(("突き抜け", "見える肌"), WORSE))]
    if not bad: return new
    b.unbent = {**getattr(b, "unbent", {}), name: f"この服では、{'・'.join(map(str, bad))}度に曲げたとき食い込みか見える肌が増えるので、元の曲がり方のままにしています"}; return b


def begin(folder):
    """新しい作品に、ひざ・ひじの設定を最初から入れる（halo new が呼ぶ）。もう outline.json があれば変えない → 書いたファイル"""
    from .body import outline as O
    f = Path(folder) / O.FILE
    if f.exists(): return None
    q = {k: {**v, "auto": True} for k, _, v, _ in JOINTS.values()}; O.validate(q); f.write_text(json.dumps(q, ensure_ascii=False, separators=(", ", ": ")).replace(', "elbow', ',\n "elbow') + "\n", "utf8"); return str(f)


def run(project, out=None, write=False, only=None, joint=None, smooth=None, now=False):
    from . import trial
    from .body import outline as O
    folder = Path(project); folder = folder.parent if folder.is_file() else folder; only = tuple(only or JOINTS); out = Path(out or Path("work/joints") / folder.resolve().name); f = folder / O.FILE; had = json.loads(f.read_text("utf8")) if f.is_file() else {}; O.validate(had)
    if (joint is not None or smooth is not None) and len(only) != 1: raise ValueError("--joint・--smooth は、--only ひざ か --only ひじ と一緒に書いてください")
    if smooth is not None and only != ("ひざ",): raise ValueError("--smooth はひざだけの値です")
    new = {}
    for n in only:
        k, _, base, _ = JOINTS[n]; q = dict(had.get(k) or base); q.update({} if joint is None else {"joint": joint}); q.update({} if smooth is None else {"smooth": smooth})
        if q != had.get(k): new[k] = q
    O.validate({**had, **new}); a = build(folder); rows = {n: [("今", a, measure(a, n))] for n in only}; rest = None; copy = out / "写し"
    if new and not now:
        out.mkdir(parents=True, exist_ok=True)
        try: trial.copy(folder, copy); (copy / O.FILE).write_text(json.dumps({**had, **new}, ensure_ascii=False), "utf8"); b = build(copy); rest = stood(a, b); print(f"伸ばした姿の差：最大 {rest[1]}mm（{rest[0] or '同じ'}）"); [rows[n].append(("案", b, measure(b, n))) for n in only if JOINTS[n][0] in new]
        finally: copy.exists() and trial.drop(copy, out)
    for n in only: [report(lab, n, r) for lab, _, r in rows[n]]; print("   図", picture(rows[n], n, out / f"{n}.jpg"))
    for n in only:
        if not fits(a, n): print(f"{n}：この素体は、作り直しに使う曲げの補正を持っていないので、outline.json の設定は飛ばしています（標準の素体 std_full などでは効きます）")
        elif n in getattr(a, "unbent", {}): print(f"{n}：{a.unbent[n]}")
        elif not now and JOINTS[n][0] not in new: print(f"{n}：outline.json の {json.dumps({JOINTS[n][0]: had[JOINTS[n][0]]})} で、もう作り直してあります")
    (out / "数.json").write_text(json.dumps({n: {lab: r for lab, _, r in rows[n]} for n in only}, ensure_ascii=False, indent=1), "utf8")
    if new and write and not now:
        if f.is_file(): (out / "前の_outline.json").write_text(f.read_text("utf8"), "utf8")
        f.write_text(json.dumps({**had, **new}, ensure_ascii=False, separators=(", ", ": ")).replace(', "', ',\n  "') + "\n", "utf8"); print(f"{f} に書きました：{json.dumps(new)}。消せば元の曲がり方に戻ります")
    elif new and not now: print(f"作品は変えていません。--write で {O.FILE} に {json.dumps(new)} を書きます")
    return dict(ok=True, 数={n: {lab: r for lab, _, r in rows[n]} for n in only}, 案=new, 伸ばした姿の差=rest)


def register(p):
    p.add_argument("project"); p.add_argument("--only", nargs="+", choices=tuple(JOINTS), help="見る関節（省くと両方）"); p.add_argument("--joint", type=float, help="関節の位置を変えた案（%%。--only と一緒に）"); p.add_argument("--smooth", type=float, help="ひざの溝をならす長さ mm"); p.add_argument("--write", action="store_true", help="案の設定を作品の outline.json に書く"); p.add_argument("--now", action="store_true", help="今の姿だけを測る"); p.add_argument("--out", help="図と数の置き場所（省くと work/joints/<作品名>）")


def command(a):
    r = run(a.project, a.out, a.write, a.only, a.joint, a.smooth, a.now); return {k: r[k] for k in ("ok", "案", "伸ばした姿の差")}      # 数は、上の表と 数.json
