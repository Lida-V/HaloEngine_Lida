# Copyright (c) 2026 Lida
"""素足（ひざから下だけ）を、シェーダー付き・グレースケール・ワイヤーフレームで写す。halo.foot_move の図と動画。

靴や服は写さない。全身の動きは python -m halo.rehearse で見る（決まりは docs/動きと構造の検証.md）。ここの図は、足を直すときの寄り。"""
import copy
import threading
from pathlib import Path

import numpy as np

from . import foot_move as M, notes
from .rehearse import look as LK

VIEWS = (("外", 90, 3), ("内", 270, 3), ("斜め前", 40, 20), ("後ろ", 180, 6), ("斜め後ろ", 145, 12), ("足の裏", 150, -45))
SHOW = ("平らに立つ", "つま先立ち 30", "つま先立ち 45", "つま先立ち 60", "限界まで伸ばす", "伸ばして丸める", "限界まで反らす", "指だけ反らす", "指だけ丸める", "足の裏を内へ", "足の裏を外へ")
# 動画の道筋：(秒, 足首, つま先, 内へ)。角度は平らに立った素足から
PATH = ((0, 0, 0, 0), (.5, 0, 0, 0), (1.5, 55, 55, 0), (2.0, 55, 55, 0), (3.0, 0, 0, 0), (3.8, 0, 60, 0), (4.6, 0, 0, 0), (5.4, 0, -45, 0), (6.0, 0, 0, 0), (7.2, 75, 0, 0), (8.0, 75, -45, 0), (9.0, 0, 0, 0), (10.0, -32, 40, 0), (11.0, 0, 0, 0), (11.8, 10, 0, 32), (12.8, 10, 0, -20), (13.6, 0, 0, 0))


def bare(b, sides="LR", knee=.30, names=("ToeNail", "足の爪")):
    """ひざから下の肌と足の爪だけの人物（写し）"""
    c = copy.copy(b); c.parts = {}; low = min(b.rig.H[b.rig.i[f"Toes.{s}"]][2] for s in sides)
    for n, p in b.parts.items():
        if not len(p.T) or not (p is b.face or any(k in n for k in names)): continue
        w = sum((np.asarray(v, float) for k, v in p.W.items() if k[-1] in sides and k.split(".")[0].rstrip("0123456789") in LK.PART["足"]), np.zeros(len(p.V))); f = (w[p.T].min(1) > .6) & (p.V[p.T][:, :, 2].max(1) < low + knee)
        if not f.any(): continue
        q = copy.copy(p); q.T, q.mat = p.T[f], np.asarray(p.mat)[f]; Q = p.quads if isinstance(p.quads, np.ndarray) else None; on = np.zeros(len(p.V), bool); on[q.T] = True; q.quads = None if Q is None else Q[on[np.maximum(Q, 0)].all(1)]; c.parts[n] = q
    return c


class Scene(notes.Scene):
    """保存した人物 q（halo.notes の写し）の、素足だけの場"""
    def __init__(s, q, b, sides):
        s.folder = Path("."); s.R = None; s._busy = threading.Lock(); s.sky, s.look, s.root, s.scale = (q[k] for k in ("sky", "look", "root", "scale")); s.pose_name, s.face, s.look_name, s.fix = "休止", "なし", "toon", False; s.yaw, s.pitch, s.dist, s.target, s.size = 0., 4., 1., np.zeros(3), (400, 400); s.base = bare(b, sides); s.groups, s.stamps, s.sent, s.hidden, s._frame, s._rest, s.more = {}, {}, False, set(), {}, {}, {}; s.has = {k for p in s.base.parts.values() for k in p.keys}; r = b.rig; s.poses = {"休止": (np.repeat(np.eye(3)[None, None], len(r.names), 0), np.asarray(r.H)[:, None])}

    level = 0.

    def pose(s, down, back, inward=0., sides="L"):
        G = {}
        for sd in sides: G |= M.rotations(s.base.rig, down, back, inward, sd, s.level)
        D, P = s.base.rig.fk(G, np.zeros((1, 3))); return D[:, 0], P[:, 0]

    def cloud(s, D, P):
        from .rehearse.takes import posed_parts
        return np.concatenate([x[np.unique(p.T)] for p, x in posed_parts(s.base, D[:, None], P[:, None], set())]) @ s.root[:3, :3].T + s.root[:3, 3]


def board(rows, path, title=""):
    """[(見出し, [絵…])] を縦に並べて保存する"""
    from PIL import Image, ImageDraw
    from .core.fonts import font
    h = 30; W = max(sum(i.shape[1] for i in r) for _, r in rows); H = sum(max(i.shape[0] for i in r) + h for _, r in rows) + 40; im = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(im); d.text((10, 6), title, font=font(24, True), fill=(24, 28, 44)); y = 40
    for t, r in rows:
        d.text((8, y + 4), t, font=font(18, True), fill=(60, 66, 90)); x = 0
        for i in r: im.paste(Image.fromarray(np.asarray(i)[..., :3].astype(np.uint8)), (x, y + h)); x += i.shape[1]
        y += max(i.shape[0] for i in r) + h
    im.save(path); return str(path)


def sheet(s, folder, side="L", names=SHOW, views=VIEWS, size=(330, 330), say=print):
    """姿勢ごとの寄り。1枚に1つの見た目 → 図のパス"""
    J = []
    for n in names:
        D, P = s.pose(*M.POSES[n], side); X = s.cloud(D, P); k = 1 if side == "L" else -1
        for _, y, p in views: J.append((D, P, set(), LK.fit(s, X, y * k, p, size, .04), size))
    r = LK.draw(s, J, shader="toon", say=say); m = len(views); return [board([(n, [q[z] for q in r[i * m:i * m + m]]) for i, n in enumerate(names)], Path(folder) / f"足_{z}.png", f"素足　{z}　（{'・'.join(v[0] for v in views)}）") for z in LK.SKINS]


def film(s, path, side="L", fps=24, size=(420, 460), views=((90, 6), (300, 16)), say=print):
    """PATH の動き。上下に見る向き、左右に3種類の見た目"""
    from .film import video
    T = np.array(PATH, float); t = np.arange(0, T[-1, 0], 1 / fps); i = np.clip(np.searchsorted(T[:, 0], t, "right") - 1, 0, len(T) - 2); u = (t - T[i, 0]) / (T[i + 1, 0] - T[i, 0]); u = u * u * (3 - 2 * u); A = T[i, 1:] * (1 - u)[:, None] + T[i + 1, 1:] * u[:, None]; K = [s.pose(*a, side) for a in A]; X = np.concatenate([s.cloud(D, P)[::3] for D, P in K[:: fps // 4]]); k = 1 if side == "L" else -1; V = [LK.fit(s, X, y * k, p, size, .03) for y, p in views]; r = LK.draw(s, [(D, P, set(), v, size) for D, P in K for v in V], shader="toon", say=say, fine=1); m = len(V); F = [np.concatenate([np.concatenate([r[j * m + a][z] for z in LK.SKINS], 1) for a in range(m)], 0) for j in range(len(K))]; Path(path).parent.mkdir(parents=True, exist_ok=True); video.write(Path(path), iter([np.ascontiguousarray(f) for f in F]), fps); return str(path)


SHOD = ("靴", "足首の", "Shoe", "Boot")      # 靴を脱いだ姿で外す部品


def unshod(project):
    """保存した人物の場（halo.notes の Scene）を、靴だけ脱いだ全身にして返す。服はそのまま、足は靴をはく前の体の形・補正・爪に替える。
    足の動きを、全身が映る状態で確かめるために使う（靴の中の肌は、靴の形へ押し込んである）"""
    return undress(notes.Scene(project))


def undress(s):
    """人物の場 s の靴を脱がせる（s を変えて返す）。靴の無い作品なら、そのまま返す"""
    from .rehearse.limits import barefoot
    a = barefoot(s.folder)
    if a is None: return s
    b = copy.copy(s.base); b.parts = {n: p for n, p in s.base.parts.items() if not any(k in n for k in SHOD)}; p = copy.copy(b.face); f = a.face; b.parts[p.name] = p; r, z = b.rig, a.rig
    if len(p.V) != len(f.V): raise ValueError("靴をはく前の体と、点の数が違います。人物を組み直してください: python -m halo notes <作品> --build")
    p.V, p.N = np.array(p.V, float), None if p.N is None else np.array(p.N, float); p.keys, p.W = dict(p.keys), dict(p.W); mine = [k for k in {*p.keys, *f.keys} if k.startswith(("Pose.ankle", "Pose.foot", "Pose.toe"))]; nails = copy.copy(a.parts["Body_ToeNails"]) if "Body_ToeNails" in a.parts else None
    if nails is not None: nails.V = np.array(nails.V, float); nails.keys = {k: np.array(v, float) for k, v in nails.keys.items()}
    for n in mine: p.keys[n] = np.array(p.keys.get(n, np.zeros_like(p.V)), float)
    for n in {k for k in {*p.W, *f.W} if k.startswith(("Foot", "Toes", "LowerLeg"))}: p.W[n] = np.array(p.W.get(n, np.zeros(len(p.V))), float)
    for sd, sg in (("L", 1), ("R", -1)):      # 体つきの比率を直した分（拡大と移動）を、足首の上の動いていない肌から読んで、素足へ掛ける
        H = z.H[z.i[f"Foot.{sd}"]]; side = f.V[:, 1] * sg > 0; ring = np.flatnonzero(side & (f.V[:, 2] > H[2] + .07) & (f.V[:, 2] < H[2] + .12) & np.isin(np.arange(len(f.V)), np.unique(p.T))); X, Y = np.asarray(f.V[ring], float), p.V[ring]; x, y = X.mean(0), Y.mean(0); k = float(((X - x) * (Y - y)).sum() / ((X - x) ** 2).sum()); go = lambda q: (np.asarray(q, float) - x) * k + y; low = np.flatnonzero(side & (f.V[:, 2] < H[2] + .075)); p.V[low] = go(f.V[low])
        if p.N is not None: p.N[low] = f.N[low]
        for n in mine: p.keys[n][low] = np.asarray(f.keys[n], float)[low] * k if n in f.keys else 0.
        for n in p.W:
            if n.startswith(("Foot", "Toes", "LowerLeg")): p.W[n] = np.array(p.W[n], float); p.W[n][low] = np.asarray(f.W[n], float)[low] if n in f.W else 0.
        if nails is not None:
            m = nails.V[:, 1] * sg > 0; nails.V[m] = go(nails.V[m])
            for v in nails.keys.values(): v[m] *= k
    if getattr(f, "nkeys", None): p.nkeys = {**(p.nkeys or {}), **{k: v for k, v in f.nkeys.items() if any(x in k for x in ("Pose.ankle", "Pose.foot", "Pose.toe"))}}
    if nails is not None: b.parts[nails.name] = nails
    r.foot = getattr(z, "foot", False); r.__dict__.pop("_single_pose", None); s.base = b; s.sent = False; s.groups = {k: [n for n in v if n in b.parts] for k, v in s.groups.items()}; s.groups = {k: v for k, v in s.groups.items() if v}; s.more = {k: [n for n in v if n in b.parts] for k, v in s.more.items()}; s.has = {k for q in b.parts.values() for k in q.keys}; return s


def standing(s, name="立ち"):
    """場 s の姿勢 name を、素足で平らに立った姿にする → (D, P)。ヒールの分だけ上がっていた足首とつま先を戻す"""
    from .rehearse.limits import barefoot
    r = s.base.rig; a = barefoot(s.folder); level = M.report(a)[2].level if a is not None else 0.; D, P = (np.array(x, float) for x in s.poses[name])
    for sd in "LR":
        shin, foot, toe = (r.i[f"{n}.{sd}"] for n in ("LowerLeg", "Foot", "Toes")); G = M.rotations(r, 0, 0, side=sd, level=level); g = [np.asarray(G[f"{n}.{sd}"])[0] for n in ("Foot", "Toes")]
        for k in range(D.shape[1]): D[foot, k] = D[shin, k] @ g[0]; D[toe, k] = D[shin, k] @ g[1]; P[toe, k] = P[foot, k] + D[foot, k] @ (np.asarray(r.H[toe]) - np.asarray(r.H[foot]))
    return D, P


BARE = "素足で立つ"


def ask(folder, q, hours=12., show=False, say=print):
    """靴を脱いだ全身を、確認画面で回して見てもらう → 返事。依頼 q の書き方は halo.rehearse の --ask と同じ。姿勢には「素足で立つ」と、限界の姿勢の名前が書ける"""
    import json, tempfile
    from pathlib import Path
    from . import notes_ask
    from .rehearse import ask as A, limits
    q = json.loads(Path(q).read_text("utf8")) if isinstance(q, (str, Path)) else dict(q); spots = [dict(x) for x in q.get("spots", [])]; want = [n for n in dict.fromkeys(x.get("pose") for x in spots) if n and limits.known(n)]; real = notes.Scene
    for x in spots: x.setdefault("pose", BARE); x.setdefault("hide", [A.OVER])

    class Bare(real):
        def __init__(s, *a, **k):
            super().__init__(*a, **k); undress(s); s.poses = {**s.poses, BARE: standing(s), **A.poses(s.base, want, s.scale)}; s.more = {**s.more, A.OVER: sorted({p for g in LK.hide_for(s, "体") for p in s.sets[g]})}

    with tempfile.TemporaryDirectory() as t:
        f = Path(t) / "依頼.json"; f.write_text(json.dumps({**q, "spots": spots}, ensure_ascii=False), "utf8"); notes.Scene = Bare
        try: return notes_ask.run(folder, f, None, hours, show, say)
        finally: notes.Scene = real


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(prog="python -m halo.foot_view", description="靴を脱いだ全身を、確認画面で回して見てもらう"); p.add_argument("project", help="作品フォルダ"); p.add_argument("--ask", required=True, metavar="依頼.json", help="書き方は halo/notes_ask.py の先頭。pose は「素足で立つ」か、限界の姿勢の名前（python -m halo.rehearse --list 限界）"); p.add_argument("--hours", type=float, default=12.); a = p.parse_args(argv); return ask(a.project, a.ask, a.hours) and 0


def draw(q, b, sole, out, folder=None, movie=None, say=print):
    """halo.foot_move から呼ぶ。q: 保存した人物、b: 体、sole: 測った足、out: 測った値"""
    s = Scene(q, b, sole.side); s.level = sole.level; done = []
    if folder:
        from PIL import Image, ImageDraw
        from .core.fonts import font
        folder = Path(folder); folder.mkdir(parents=True, exist_ok=True); im = []
        for n in ("平らに立つ", "つま先立ち 30", "つま先立ち 45", "つま先立ち 60"):
            i = Image.fromarray(np.ascontiguousarray(M.sole_map(sole, sole.at(*M.POSES[n]), out[n]))); g = out[n]; ImageDraw.Draw(i).text((8, 6), f"{n}\n{g['area']:.0f} cm2　最大 {g['peak']:.0f} kPa", font=font(16), fill=(30, 34, 50)); im.append(np.asarray(i))
        done.append(board([("青は軽く、赤は 140 kPa。黒い点は押す中心", im)], folder / "足の裏の圧力.png", "素足で立ったときの足の裏（片足に体重の半分）")); done += sheet(s, folder, sole.side, say=say)
    if movie: done.append(film(s, movie, sole.side, say=say))
    say and say("\n".join(done)); return done


if __name__ == "__main__":
    raise SystemExit(main())
