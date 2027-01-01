# Copyright (c) 2026 Lida
"""顔の見比べ。表情・口の動き × 向きを1枚に並べる。前の版・設定画とも、同じ大きさにそろえて並べる。

    python -m halo faces projects/<作品> --out 図.png                                   表情7種 × 正面・左右45度（髪つきの人物）
      --show 口|あご|顔|頭|上半身|全身　--yaw 0 45 -90　--pitch 20　--wide 50（写す幅 mm）
      --mix smile あ お "てへぺろ:tehe=.6" "上へ:tongueOut=1+tongueUp=1"                       表情の名前か、名前:項目=量+項目=量
      --ring 15                                                                         1つの表情のまま、15度おきに一周する
      --bare                                                                            髪と飾りを外す
      --base 素体の名前 …                                                                組み立て前の、頭だけの素体で描く（速い）。2つ書くと上下に並べ、違う画素を数える
      --before 人物.pkl                                                                 前に控えた人物（work/cache/notes/<作品>.pkl の写し）を上の段に並べる
      --refs                                                                            設定画（<作品>/face/refs.json）を、瞳の位置と間隔をそろえて一番上に並べる
    python -m halo faces projects/<作品> --outline                                      設定画の顔の輪郭を読み、高さごとの幅を今の3Dと並べた表にする
    python -m halo tongue projects/<作品> --out 図.png --video 動画.mp4                  舌の形の一覧と、動きの動画

refs.json： [{"name": "設定画 上半身", "image": "design/….png", "eyes": [[左x, y], [右x, y]]}, …]　eyes は画面の左・右の瞳のまん中（画素）
大きさは瞳の間隔だけで決める。あご先まで合わせると、目の離れすぎや顔の長さの違いが見えなくなる。"""
import json
from pathlib import Path
import numpy as np
from ..core.geom import ROOT
MIX = ("なし", "blink", "joy", "a", "angry", "sad", "surprised")
TONGUE = ("出しかけ:tongueOut=.35", "出す:tongueOut=1", "てへぺろ:tehe=1", "べー:beh=1", "上:tongueOut=1+tongueUp=1", "左:tongueOut=1+tongueLeft=1", "右下:tongueOut=1+tongueRight=1+tongueDown=.7", "尖らす:tongueOut=1+tongueNarrow=1", "広げる:tongueOut=1+tongueWide=1")
KANA = {"あ": "a", "い": "i", "う": "u", "え": "e", "お": "o"}
SHOW = {"口": ("mouth", -.004, 52., (.84, 1.)), "あご": ("chin", .022, 150., (.62, 1.)), "顔": ("chin", .062, 210., (1., 1.)), "頭": ("chin", .085, 330., (1., 1.)), "上半身": ("chin", -.17, 620., (1.2, 1.)), "全身": ("chin", -.60, 1050., (1.75, 1.))}      # 見る所：目印・そこから上へ m・写す幅 mm・(縦横の比, 予備)


def mixes(L):
    """["smile", "名前:項目=量+…"] → [(名前, 表情, 項目)]"""
    from ..film.face import TABLE
    from ..spec import EXPR
    out = []
    for a in L:
        n, sep, m = a.partition(":"); d = {}
        if not sep and n != "なし":      # 名前だけのとき。知らない名前を黙って通すと、ふだんの顔が「あ」として並ぶ
            m, sep = KANA.get(n, n) + "=1", ":"
            if KANA.get(n, n) not in TABLE: raise ValueError(f'--mix "{a}" という表情はありません（使えるのは {"・".join([*KANA, *TABLE])}）。項目で書くときは 名前:項目=量')
        for x in (m if sep else "").split("+"):
            if x:
                k, _, v = x.partition("=")
                try: d[k.strip()] = float(v or 1)
                except ValueError: raise ValueError(f'--mix "{a}" の {x} が読めません。項目=量 と書いてください')
        out.append((EXPR.get(n, n), {k: v for k, v in d.items() if k in TABLE}, {k: v for k, v in d.items() if k not in TABLE}))
    return out


class Head:
    """組み立て前の素体の頭。draw(混ぜ方, 横の向き, 上下, 中心 m, 写す幅 m, 大きさ) → 画像"""
    def __init__(s, name, project):
        from ..core.base import Base
        from ..film import dims
        s.b, s.name = Base(name), name; s.lim, s.has = dims.limits(s.b), {k for p in s.b.parts.values() for k in p.keys}; s.scene = json.loads((Path(project) / "project.json").read_text("utf8")); s.gun = None
    def mark(s, k): return np.asarray(s.b.landmarks[k], float)
    def pupils(s): from .trace import pupils; return np.asarray(pupils(s.b), float)
    def draw(s, mix, yaw, pitch, at, wide, size):
        from ..film.face import solve
        from ..film.view import shown
        from .turn import Shoot, cams
        s.gun = s.gun or Shoot(s.name, scene=s.scene); w = {k: float(np.ravel(v)[0]) for k, v in solve(dict(mix[1]), dict(mix[2]), s.lim).items()}; w |= {k: float(x[0]) for k, x in shown(-yaw, pitch, w).items() if k in s.has}
        c = cams(s.b.landmarks, [(yaw, pitch)])[0] | {"o": np.asarray(at, float).tolist(), "h": wide * size[1] / size[0]}; a = np.asarray(s.gun(c, w, size)); return (a.clip(0, 1) * 255).astype(np.uint8)[..., :3] if a.dtype.kind == "f" else a[..., :3]


class Person:
    """組み立てた人物（halo notes が控えている物）"""
    def __init__(s, project, pkl=None, hide=()):
        from .. import notes as N
        from ..film import dims
        old = N.snapshot_path
        if pkl: N.snapshot_path = lambda f: Path(pkl)
        try: s.s = N.Scene(project)
        finally: N.snapshot_path = old
        s.N, s.b = N, s.s.base; s.s.hidden = set(hide); s.lim = dims.limits(s.b)
    def _at(s, p): return (s.s.root @ np.r_[np.asarray(p, float), 1.])[:3]
    def mark(s, k): return s._at(s.b.landmarks[k])
    def pupils(s): from .trace import pupils; return np.array([s._at(p) for p in pupils(s.b)])
    def draw(s, mix, yaw, pitch, at, wide, size):
        q = s.s; q.yaw, q.pitch, q.target, q.mix = -float(yaw), float(pitch), np.asarray(at, float), (mix[1], mix[2], s.lim); q.dist = wide * size[1] / size[0] / 2 / np.tan(np.radians(s.N.FOV / 2))
        try: return np.asarray(q.draw(size, 2))[..., :3]
        finally: q.mix = None


def _tag(a, t, big=20):
    from PIL import Image, ImageDraw
    from ..core.fonts import font
    im = Image.fromarray(np.ascontiguousarray(a)); q = ImageDraw.Draw(im); f = font(big, True); q.rectangle((0, 0, q.textlength(t, font=f) + 14, big * 1.45), fill="white"); q.text((7, 1), t, font=f, fill=(170, 30, 50)); return np.asarray(im)


def _grid(rows):
    w = max(sum(a.shape[1] for a in r) for r in rows); return np.concatenate([np.concatenate([*r, np.full((r[0].shape[0], w - sum(a.shape[1] for a in r), 3), 255, np.uint8)], 1) for r in rows])


def refs(project):
    f = Path(project) / "face/refs.json"
    if not f.exists(): raise ValueError(f"{f} がありません。設定画の瞳の位置を書いてください（書き方は halo/face/sheet.py の先頭）")
    L = json.loads(f.read_text("utf8"))
    for q in L:
        p = Path(q["image"]); q["path"] = p if p.is_absolute() else Path(project) / p
        if not q["path"].exists(): raise ValueError(f'設定画 {q["path"]} が見つかりません')
    return L


def art(q, size, gap, down):
    """設定画を、瞳の間隔 gap（画素）・瞳の高さ down（コマの中心から上へ何画素）にそろえて切り出す。頭の傾きも直す"""
    from PIL import Image
    a, b = np.array(q["eyes"], float); c = (a + b) / 2; x, y = (b - a) / gap; W, H = size; return np.asarray(Image.open(q["path"]).convert("RGB").transform(size, Image.AFFINE, (x, -y, c[0] - x * W / 2 + y * (H / 2 - down), y, x, c[1] - y * W / 2 - x * (H / 2 - down)), 3, fillcolor=(255, 255, 255)))


def run(project, out=None, mix=None, show="顔", yaw=None, pitch=0., wide=None, ring=None, bare=False, base=(), before=None, ref=False, cell=None, sources=None):
    """図を書き、違う画素の数などを返す"""
    from PIL import Image
    if show not in SHOW: raise ValueError(f"--show は {'・'.join(SHOW)} から選んでください")
    M = mixes(mix or (["なし"] if ring else MIX)); hide = ("髪", "羽と飾り") if bare else (); src = sources or [(n, Head(n, project)) for n in base] or ([("前", Person(project, before, hide))] if before else []) + [("今", Person(project, None, hide))]
    k, up, w0, (r, _) = SHOW[show]; W = (wide or w0) / 1000; Y = [((i * ring + 180) % 360) - 180 for i in range(int(round(360 / ring)))] if ring else list(yaw or (0., 45., -45.)); n = 8 if ring else len(M); cw = int(cell or np.clip(2600 // n, 220, 560)); size = (cw, int(cw * r)); rows, pics = [], []
    for name, h in src:
        at = h.mark(k) + [0, 0, up]; P = [(m, y) for y in Y for m in M]; I = [h.draw(m, y, pitch, at, W, size) for m, y in P]; pics.append(I); head = f"{name}　" if len(src) > 1 else ""
        T = [_tag(a, head + (m[0] + "　" if len(M) > 1 or not ring else "") + f"{y:g}度", max(14, cw // 18)) for a, (m, y) in zip(I, P)]; rows += [T[i:i + n] for i in range(0, len(T), n)]
    rep = {}
    if ref:
        h = src[-1][1]; e = h.pupils(); at = h.mark(k) + [0, 0, up]; g = cw / W; Q = refs(project); rows.insert(0, [_tag(art(q, size, float(np.linalg.norm(e[1] - e[0])) * g, float(e[:, 2].mean() - at[2]) * g), q["name"], max(14, cw // 18)) for q in Q])
    if len(pics) == 2:
        D = [np.abs(a.astype(int) - b.astype(int)).max(2) for a, b in zip(*pics)]; rep["違う画素"] = {f"{m[0]} {y:g}度": [int((d > 1).sum()), int(d.max())] for d, (m, y) in zip(D, [(m, y) for y in Y for m in M]) if (d > 1).any()} or "なし"
    a = _grid(rows)
    if out: o = Path(out); o.parent.mkdir(parents=True, exist_ok=True); Image.fromarray(a).save(o, **({"quality": 93} if o.suffix.lower() in (".jpg", ".jpeg") else {})); rep["図"] = str(o)
    return rep


def outline(project, base=None):
    """設定画の輪郭を読み、瞳からあご先までの高さ（割合）ごとの半分の幅を、今の3Dと並べる。単位は 瞳の間隔の半分 = 1。3Dは素体の頭を平行投影で測る"""
    from PIL import Image
    from . import trace
    name = base or json.loads((Path(project) / "project.json").read_text("utf8"))["character"]["base"]; b, T = trace.head(name); e = np.asarray(trace.pupils(b), float); chin = np.asarray(b.landmarks["chin"], float); half = abs(e[1] - e[0])[1] / 2; mid = e[:, 1].mean(); V = b.face.V.astype(float); E = np.concatenate([V[T[:, [i, (i + 1) % 3]]] for i in range(3)]); R = {}; t = np.round(np.arange(.45, .96, .05), 2)
    def width3(z):
        a, c = E[:, 0], E[:, 1]; k = (a[:, 2] - z) * (c[:, 2] - z) <= 0; u = (z - a[k, 2]) / np.where(np.abs(c[k, 2] - a[k, 2]) < 1e-9, 1e-9, c[k, 2] - a[k, 2]); return np.abs(a[k, 1] + u * (c[k, 1] - a[k, 1]) - mid).max() / half
    z0 = e[:, 2].mean(); R["今の3D"] = [round(float(width3(z0 + (chin[2] - z0) * v)), 3) for v in t]
    for q in refs(project):
        A = np.asarray(Image.open(q["path"]).convert("RGB")); a, c = np.array(q["eyes"], float); o = (a + c) / 2; d = np.linalg.norm(c - a) / 2; tilt = -np.arctan2(*(c - a)[::-1]); C = o + d * 1.12 * np.array([np.sin(tilt), np.cos(tilt)]); X = []      # 口のあたりから、放射状に最初の肌の線までたどる
        for g in np.radians(np.arange(-178, 4, 1.)):
            v = trace.line(A, C, g + tilt, .6 * d, 2.6 * d)
            if np.isfinite(v): p = (C + v * np.array([np.cos(g + tilt), -np.sin(g + tilt)]) - o) / d; X.append((p[0] * np.cos(tilt) - p[1] * np.sin(tilt), p[0] * np.sin(tilt) + p[1] * np.cos(tilt)))
        X = np.array(X); y1 = X[:, 1].max() if len(X) else np.nan; row = []
        for v in t:
            s = [X[(X[:, 0] * g > .02) & (np.abs(X[:, 1] - v * y1) < .06)][:, 0] * g for g in (-1, 1)]; s = [float(np.median(p)) for p in s if len(p)]; row.append(round(float(np.mean(s)), 3) if s else None)
        R[q["name"]] = row; R[q["name"] + " 瞳→あご先"] = round(float(y1), 3)
    R["今の3D 瞳→あご先"] = round(float((z0 - chin[2]) / half), 3); return {"高さの割合（瞳0・あご先1）": t.tolist(), **R, "読み方": "幅も長さも、瞳の間隔の半分を 1 とした値。空の所は、髪に隠れて線が読めなかった高さ"}


DEMO = [{"t": 0, "out": 0}, {"t": .3, "over": .35, "out": 1, "up": -.3}, {"t": 1.1, "move": "左右", "times": 2, "seconds": 1.8}, {"t": 3.1, "move": "上下", "times": 2, "seconds": 1.8}, {"t": 5.1, "over": .3, "shape": -1}, {"t": 5.7, "over": .3, "shape": .9}, {"t": 6.3, "over": .3, "shape": 0}, {"t": 6.7, "move": "ぐるり", "times": 2, "seconds": 2.}, {"t": 8.8, "over": .3, "out": 0, "up": 0}]


def tongue(project, out=None, video=None, base=None, show="口", fps=24):
    """舌の形の一覧と、動きの動画（左が正面、右が斜め45度）"""
    import subprocess
    from ..film.video import ffmpeg
    from . import tongue as T
    rep = run(project, out, list(TONGUE), show, (0., 45., -90.), base=[base] if base else ()) if out else {}
    if video:
        h = Head(base, project) if base else Person(project); k, up, w, (r, _) = SHOW[show]; at = h.mark(k) + [0, 0, up]; size = (640, 2 * int(640 * r / 2)); n = int(9.4 * fps); X = T.track([{"tongue": DEMO}], [(0, n)], fps); o = Path(video); o.parent.mkdir(parents=True, exist_ok=True)
        p = subprocess.Popen([ffmpeg(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0] * 2}x{size[1]}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(o)], stdin=subprocess.PIPE)
        for i in range(n):
            m = ("", {}, {a: float(v[i]) for a, v in X.items()}); p.stdin.write(np.ascontiguousarray(np.concatenate([h.draw(m, y, 0., at, w / 1000, size) for y in (0., 45.)], 1)).tobytes())
        p.stdin.close()
        if p.wait(): raise RuntimeError("動画を書き出せませんでした")
        rep["動画"] = str(o)
    return rep
