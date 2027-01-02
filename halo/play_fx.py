# Copyright (c) 2026 Lida
"""ゲームの窓に出す作画演出。作品フォルダの play.fx.json に、起きたことごとの作画を書く。ファイルが無ければ何も出さない。
{"standard": true, "events": {"get": [{"type": "sparkle"}], "stomp": [{"type": "ring", "at": "feet", "t": 0.1}]}}
書き方はカットの fx と同じで、t は起きてからの秒。standard は下の STANDARD を使い、events に書いた分だけ差し替える（空の並びで消す）。
記号と衝撃は、作画のコマを読み込みのときに描いておき、遊んでいる間は、拡大・回転して置くだけにする。
描き分け・残像・背景の線（INK）は、人物の範囲をGPUの中で作り、絵をCPUへ戻さずに重ねる（engine/halo_hud.cpp。いまは Direct3D だけ）。
照れ線・涙・どんより・筆の軌跡・土煙は使えない。"""
import ctypes
import json
import math
import numpy as np

from .film import anchors, sakuga
from .film.camera import project
from .film.manga import INK as BLACK, WHITE, Layer, rgb

GAME = ("get", "stomp", "hurt", "win", "lose", "talk", "notice", "portal")
FACE = ("smile", "joy", "angry", "sad", "surprised", "shy")
EVENTS = (*GAME, "choice_a", "choice_b", "jump", "land", *FACE)
SPRITES = {k for k, v in sakuga.KINDS.items() if v[1] == "記号"} | {"ring", "crack", "cross", "bolt"}
INK = {k for k, v in sakuga.KINDS.items() if v[1] == "描き分け" and k != "grade"} | {"afterimage", "speed", "focus", "burst"}      # 人物の範囲が要る種類
KINDS = SPRITES | INK
SLOTS = 32                                                                           # 残像の控えの数（毎秒24枚）
STANDARD = {
    "get": [dict(type="sparkle", seconds=.8)],
    "stomp": [dict(type="ring", at="feet", size=.5, seconds=.35), dict(type="cross", at="feet", size=.5, seconds=.25)],
    "hurt": [dict(type="surprise", seconds=.6), dict(type="sweat", seconds=1.2, side="left")],
    "win": [dict(type="note", seconds=3.), dict(type="sparkle", seconds=3., side="left")],
    "lose": [dict(type="dizzy", seconds=2.5)],
    "notice": [dict(type="exclaim", seconds=.8)],
    "joy": [dict(type="note")], "angry": [dict(type="anger", seconds=1.6)], "sad": [dict(type="sigh")],
    "surprised": [dict(type="surprise"), dict(type="exclaim", side="left")], "shy": [dict(type="heart")],
}


def load(folder):
    """作品フォルダの設定を読んで検査する。無ければ None"""
    p = folder / "play.fx.json"
    if not p.exists(): return None
    q = json.loads(p.read_text("utf-8-sig"))
    if not isinstance(q, dict) or set(q) - {"standard", "events"}: raise ValueError("play.fx.json: 書けるのは standard と events です")
    if type(q.get("standard", False)) is not bool: raise ValueError("play.fx.json.standard: true か false")
    ev = q.get("events", {})
    if not isinstance(ev, dict): raise ValueError("play.fx.json.events: 起きたことの名前ごとに書いてください")
    for name, rows in ev.items():
        path = f"play.fx.json.events.{name}"
        if name not in EVENTS: raise ValueError(f"{path}: 使えるのは {', '.join(EVENTS)}")
        if not isinstance(rows, list): raise ValueError(f"{path}: 作画の並び [ … ] で書いてください")
        for n, e in enumerate(rows):
            if not sakuga.check(e, f"{path}[{n}]") or e["type"] not in KINDS: raise ValueError(f"{path}[{n}].type: 窓で使えるのは {', '.join(sorted(KINDS))}")
            for k in ("scope", "who"):
                if k in e and (k == "who" or e["type"] in SPRITES): raise ValueError(f"{path}[{n}].{k}: 窓では使えません")
            if e.get("front") is True: raise ValueError(f"{path}[{n}].front: 窓では、残す物の id を並べてください（例：[\"desk\"]）")
            if e["type"] == "afterimage" and e.get("count", 3) * e.get("step", 3) > SLOTS - 4: raise ValueError(f"{path}[{n}].count: 窓の残像は count × step が {SLOTS - 4} までです")
            if e["type"] in ("focus", "speed", "burst") and e.get("count", 1) > 400: raise ValueError(f"{path}[{n}].count: 400 まで")
    return {**(STANDARD if q.get("standard") else {}), **ev}


def missing(game, rows):
    """作品の配置物に無い front の名前を見つける"""
    keys = {o["key"] for o in (game.st.world.objects if game.st.world else ())}
    keys |= {k.rsplit(":", 1)[0] for k in keys}
    for name, v in rows.items():
        for n, e in enumerate(v):
            for z in e.get("front") or ():
                if z not in keys: raise ValueError(f"play.fx.json.events.{name}[{n}].front: {z!r} という配置物はありません")


FPS, REF = 24, 128.                                                                  # 作画のコマの数／秒と、記号を描いておくときの頭の半径


class View:
    """窓の1コマぶんの、カメラと追う点"""
    def __init__(s, game, view, root):
        st = game.st
        s.view, s.size, s.lens, s.asp = view, game.size, float(game.cam["lens"]), game.size[0] / game.size[1]
        s.A = {k: v[0] for k, v in anchors(st.rig, game.D, game.P, root, st.spec["character"]["body"]["height"], marks=st.marks).items() if np.ndim(v) == 2}
        a = math.radians(game.yaw)
        s.move = np.array([math.sin(a), -math.cos(a), 0]) * game.speed                # 進む向きと速さ m/秒
        i = st.rig.i["Head"]
        s.face = root[:3, :3] @ (game.D[i, 0] @ (st.base.landmarks["head_center"] - st.rig.H[i]) + game.P[i, 0]) + root[:3, 3]

    def px(s, X): return project(s.view, s.lens, s.asp, X) * s.size

    def anchor(s, at):
        if not isinstance(at, str): return np.asarray(at, float)
        if at not in s.A: raise ValueError(f"fx.at: {at!r} は使えません。使えるのは {', '.join(sorted(s.A))} または [x,y,z]")
        return s.A[at]

    def ahead(s, X): return float(-(s.view[2, :3] @ X + s.view[2, 3]))

    def heading(s, e):
        """流れの向き（画面のラジアン）。書いていなければ、人物が進んでいる向き"""
        if "angle" in e: return math.radians(e["angle"])
        d = s.px(s.A["hips"] + s.move * .1) - s.px(s.A["hips"])
        return math.atan2(d[1], d[0]) if np.linalg.norm(d) > 3 * s.size[1] / 720 else 0.

    def head(s):
        a, b = s.px(s.face), s.px(s.A["crown"])
        r = float(np.linalg.norm(s.A["crown"] - s.face)) * s.size[1] / (2 * max(s.ahead(s.face), .05) * 13.5 / s.lens) * 1.02
        up = b - a
        n = np.linalg.norm(up)
        return a, r, up / n if n > .25 * r else np.array([0., -1.])


class _Still:
    """描いておくときの、動かない頭と点"""
    img = None
    class P: fps = FPS
    def __init__(s, c, h): s.c, s.size, s.k = np.asarray(c, float), (h, h), h / 720
    def head(s): return s.c, REF, np.array([0., -1.])
    def px(s, X): return s.c
    def anchor(s, at): return None
    def region(s, scope): return None


def bake(e, height):
    """1つの指定 → コマごとの [(絵の段, 中心から左上まで)]。段は半分ずつ小さい絵。色は濃さを掛けた物"""
    import cv2
    kind = e["type"]
    group, life = sakuga.KINDS[kind][1], float(e.get("seconds", sakuga.KINDS[kind][2]))
    sign = group == "記号"
    side = int((10 if sign else 1) * REF * e.get("size", 1.) + 600) if sign else int(height * (1.5 * e.get("size", 1.) + .1))
    L, at, out = Layer((side, side)), _Still((side / 2, side / 2), 720 if sign else height), []
    step = e.get("step", 2) if sign else 1                                          # 記号は2コマ打ち
    n = max(1, math.ceil(life * FPS / step - 1e-6))
    for j in range(n):
        u = min(j * step / FPS + 1e-6, life - 1e-6)
        L.wipe()
        sakuga.paint(L, [(0, 0, kind, e, u, life, at)], FPS)
        if L.used is None or not L.a[L.used].any():
            out.append(None)
            continue
        ys, xs = L.used
        a = np.clip(L.a[ys, xs] + .5, 0, 255).astype(np.uint8)
        a = np.pad(a, ((1, 1), (1, 1), (0, 0)))
        o, rows = np.array([xs.start - 1 - side / 2, ys.start - 1 - side / 2]), [a]
        if not sign: rows.append(_points(a))                                        # 広い面は、色のある画素だけを持つ
        while sign and min(rows[-1].shape[:2]) > 24 and len(rows) < 4: rows.append(cv2.resize(rows[-1], None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA))
        out.append((rows, o))
    return step / FPS, life, out


def _points(a):
    """色×濃さ の絵 → (行, 列, 色×濃さ, そのまま書ける色)"""
    y, x = np.nonzero(a[..., 3] > 2)
    q = a[y, x]
    t = q.astype(np.float32)
    t[:, :3] *= 255 / t[:, 3:]
    return y, x, q, np.minimum(t + .5, 255).astype(np.uint8)


class _Black:
    """遊びの物（宝石・敵など）を、範囲の絵へ黒で描かせる代役"""
    def __init__(s, cut): s.c, s.made, s.d = cut, {}, cut.R.d
    @property
    def mesh(s):
        s.c.R._bind()
        return s.c.R.mesh
    def add(s, part, **k):
        if part.name not in s.made: s.made[part.name] = s.c.flat(part, (0, 0, 0))
        s.c.R.add(s.made[part.name], **k)


class Ink:
    """人物の範囲が要る作画（描き分け・残像・背景の線）。範囲も途中の絵もGPUの中だけで扱い、CPUへ戻さない。
    その種類が出ている間だけ、人物を塗り分けた絵をもう1枚描く"""
    def __init__(s, game, rows):
        s.st, s.d = game.st, game.st.R.d
        names = {n for e in rows for n in e.get("front", ())}
        s.front = frozenset(o["key"] for o in (s.st.world.objects if s.st.world else ()) if o["key"] in names or o["key"].rsplit(":", 1)[0] in names)
        if not s.d.hd_ink_ready(): raise RuntimeError("人物の範囲を使う作画を準備できません")
        s.cut = sakuga.Cutout(s.st, s.front)
        s.cut.look = dict(s.cut.look, contact=0., contact_shadow=0.)
        s.black, s.taken, s.last, s.slot, s.ready = _Black(s.cut), [], -1., 0, False
        s.kept = {}                                                                  # 線の表。描き直すコマまで使い回す

    def range(s, g, view, proj, root, w, tolerance, head, focus):
        """塗り分けた絵を描いて、GPUの中へ写す"""
        st, R = s.st, s.cut.R
        if st.world:
            for n, V in st.world.update(g.time).items():
                for tag, p in s.cut.tools.get(n) or [(None, st._part(n))]: R.add(p, V=V, recalc_normals=False, skip_weld=True)
        if g.rules: g.cast.draw(s.black, g.time)
        R.pose(st.base, g.D, g.P, 0, root, w, tolerance=tolerance)
        R.frame(view, proj, s.cut.sky, s.cut.look, g.size, ss=1, head=head, focus=focus, time=g.time, vignette=0., wind=st.spec["world"].get("wind"), read=False)
        s.ready = bool(s.d.hd_cut())

    def keep(s, now, v):
        """残像の控えを取る。毎秒24枚まで"""
        if now < s.last: s.taken.clear()
        if s.taken and now - s.last < .99 / FPS: return
        if s.d.hd_keep(s.slot):
            X = v.A["hips"]
            s.taken = [q for q in s.taken if q[1] != s.slot] + [(now, s.slot, X, v.px(X), v.ahead(X), v.lens)]
            s.slot, s.last = (s.slot + 1) % SLOTS, now

    def draw(s, rows, now, v):
        """rows: [(指定, 経過, 長さ)] を重ねる順に。直前に描いた絵へ、GPUの上で重ねる"""
        ops, data, at = [], [], 0
        w, h = v.size
        k_ = h / 720
        def op(kind, e, a, scope="all", p=(), rows_=None, slot=-1, color2=WHITE):
            nonlocal at
            q = np.zeros(28, np.float32)
            q[:4] = kind, ("all", "person", "background").index(e.get("scope", scope)), a, bool(e.get("front"))
            q[4:7] = w, h, k_
            q[8:11] = rgb(e.get("color", sakuga.KINDS[e["type"]][3] or WHITE)) / 255
            q[12:15] = rgb(e.get("color2", color2)) / 255
            q[16:16 + len(p)] = p
            q[26] = slot
            if rows_ is not None:
                z = np.asarray(rows_, np.float32).reshape(-1, 4)
                q[24:26] = at, len(z)
                data.append(z)
                at += len(z)
            ops.append(q)
        center = lambda e: v.px(v.anchor(e.get("at", sakuga.KINDS[e["type"]][4]))) + np.asarray(e.get("offset", (0, 0)), float) * h
        turn = lambda e, u, step: int(u * FPS / e.get("step", step))
        def table(e, key, make):
            """中心からの位置で作った表 (n,4)。同じコマの間は作り直さない"""
            old = s.kept.get(id(e))
            if old is None or old[0] is not e or old[1] != key: old = s.kept[id(e)] = e, key, make()
            return old[2]
        def shift(z, c):
            """線の始まりと終わり（1行おき）を、画面の位置へずらす"""
            z = z.copy()
            z[::2] += np.tile(np.asarray(c, np.float32), 2)
            return z
        lines = lambda rows: np.array([r for q in rows for r in q], np.float32).reshape(-1, 4)
        for e, u, life in rows:
            kind, a = e["type"], sakuga.fade(e, u, life)
            if a <= 0: continue
            if kind == "backdrop": op(0, e, a, p=[float("color2" in e)])
            elif kind == "silhouette": op(1, e, a)
            elif kind == "duotone": op(2, e, a, color2="#ffe9dc")
            elif kind == "halftone":
                t = math.radians(e.get("angle", 45))
                op(3, e, a, p=[7.2 * k_ * e.get("size", 1.), math.cos(t), math.sin(t), e.get("level", .62)])
            elif kind == "hatch":
                tab = sakuga.hatch_table(e, turn(e, u, 3))
                op(4, e, a, p=[6.2 * k_ * e.get("size", 1.), math.radians(e.get("angle", -52)), k_],
                   rows_=np.r_[[[p0, p1, 0, 0] for p0, p1, _ in tab], np.c_[np.stack([z for *_, z in tab], 1), np.zeros(97)]])
            elif kind == "rim": op(7, e, a, p=sakuga.rim_step(e, v.head()[1], k_))
            elif kind == "afterimage":
                n, gap = int(e.get("count", 3)), int(e.get("step", 3))
                for j in range(n, 0, -1):                                           # 古い物から
                    want = now - j * gap / FPS
                    q = min(s.taken, key=lambda q: abs(q[0] - want), default=None)
                    if q is None or abs(q[0] - want) > .8 / FPS: continue
                    z = v.ahead(q[2]) / q[4] * q[5] / v.lens                          # カメラが動いた分だけ、位置と大きさを合わせる
                    o = q[3] - v.px(q[2]) * z
                    op(5, e, .72 * a * (1 - (j - 1) / (n + .6)), p=[z, o[0], o[1], float("color" in e)], slot=q[1])
            elif kind == "speed":
                u, th = int(u * FPS) / FPS, v.heading(e)
                op(10, e, a, "background", color2=BLACK, rows_=table(e, (u, round(th, 2), v.size), lambda: lines(((*A, *B), (z, 1, b, deep)) for A, B, z, deep, b in sakuga.speed_lines(e, u, v.size, k_, th))))
            elif kind == "focus":
                R, t = math.hypot(w, h), turn(e, u, 2)
                op(10, e, a, "background", rows_=shift(table(e, (t, v.size), lambda: lines(((*(d * r0), *(d * R)), (z, 0, 1, 0)) for d, r0, z in sakuga.focus_lines(e, t, h, k_))), center(e)))
            elif kind == "burst":
                c, t = center(e), turn(e, u, 2)
                def flash():
                    star, far = sakuga.burst_shape(e, t, h, k_)
                    return star, lines(((*(d * r0), *(d * (r0 + long))), (z, 2, 1, 1)) for d, r0, long, z in far)
                star, far = table(e, (t, v.size), flash)
                star = star + c
                op(6, e, a, "background", p=[len(star), .25 if w * h >= 500_000 else .125], rows_=np.c_[star, np.roll(star, -1, 0)])
                op(10, e, a, "background", rows_=shift(far, c))
        if not ops or not s.ready: return False
        z = np.ascontiguousarray(np.concatenate(data) if data else np.zeros((0, 4), np.float32), np.float32)
        q = np.ascontiguousarray(ops, np.float32)
        s.d.hd_ink.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        if not s.d.hd_ink(len(q), q.ctypes.data, len(z), z.ctypes.data if len(z) else None): raise RuntimeError("人物の範囲を使う作画を重ねられません")
        return True

    def look(s, size):
        """重ねた後の絵を読み戻す（記録と試験だけ）"""
        o = np.empty((size[1], size[0], 3), np.uint8)
        s.d.hd_look.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        if not s.d.hd_look(*size, o.ctypes.data): raise RuntimeError("絵を読み戻せません")
        return o


class Overlay:
    """起きたことを受け取り、その間だけ作画の絵を重ねる"""
    ink = None
    def __init__(s, rows, height=720):
        s.rows, s.on, s.used, s.pixels, s.hud, s.height = rows, {}, None, None, None, height
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(4) as pool:
            jobs = {name: [pool.submit(bake, e, height) if e["type"] in SPRITES else None for e in v] for name, v in rows.items()}
            s.art = {name: [q and q.result() for q in v] for name, v in jobs.items()}

    def prepare(s, game):
        """人物の範囲が要る種類の準備。使えない描画方式では、その種類だけを外して知らせる"""
        rows = [e for v in s.rows.values() for e in v if e["type"] in INK]
        missing(game, s.rows)
        if not rows: return
        if not hasattr(game.st.R.d, "hd_ink"):
            from .core.gpu import lack
            print(lack("ゲームの窓の描き分け・残像・集中線", "engine/build.cmd で描画DLLを作り直してください"))
            return
        s.ink = Ink(game, rows)

    def inked(s, now):
        """いま出ている、人物の範囲が要る指定 → [(指定, 経過, 長さ)]。待っている残像があれば控えも要る"""
        out, wait = [], False
        if s.ink:
            for name, w in s.on.items():
                for n, e in enumerate(s.rows[name]):
                    if e["type"] not in INK: continue
                    life = float(e.get("seconds", sakuga.KINDS[e["type"]][2]))
                    u = now - w["t"] - float(e.get("t", 0)) + 1e-6
                    if 0 <= u < life: out.append((sakuga.ORDER[sakuga.KINDS[e["type"]][1]], len(out), e, u, life))
                    wait |= e["type"] == "afterimage" and u < life
        return [q[2:] for q in sorted(out, key=lambda q: q[:2])], wait

    def clear(s):
        s.on.clear()
        if s.ink: s.ink.taken.clear()

    def hit(s, name, t):
        """name が起きた。同じことが続けて起きたら、始めからやり直す"""
        if s.rows.get(name): s.on[name] = dict(t=t, at={})

    def todo(s, now, view):
        """→ [(重ねる順, 番号, 絵の段, 左上までのずれ, 中心, 大きさ, 上の向き)]"""
        out, head = [], None
        for name, w in list(s.on.items()):
            left = False
            for j, (e, made) in enumerate(zip(s.rows[name], s.art[name])):
                if made is None:                                                    # GPUで重ねる種類。長さだけ見る
                    left |= now - w["t"] - float(e.get("t", 0)) + 1e-6 < float(e.get("seconds", sakuga.KINDS[e["type"]][2]))
                    continue
                step, life, art = made
                group = sakuga.KINDS[e["type"]][1]
                u = now - w["t"] - float(e.get("t", 0)) + 1e-6
                left |= u < life
                if not 0 <= u < life: continue
                q = art[min(int(u / step), len(art) - 1)]
                if group == "記号":
                    head = head or view.head()
                    c, k, up = head[0], head[1] / REF, head[2]
                else:                                                               # 衝撃は、起きた場所に残る
                    X = w["at"].setdefault(j, view.anchor(e.get("at", sakuga.KINDS[e["type"]][4])))
                    if view.ahead(X) < .05: continue                                # カメラの後ろ
                    c, k, up = view.px(X), view.size[1] / s.height, np.array([0., -1.])
                if q: out.append((sakuga.ORDER[group], len(out), *q, c, k, up))
            if not left: del s.on[name]
        return sorted(out, key=lambda x: x[:2])

    def draw(s, now, view, hud):
        """→ 重ねる絵 (高さ,幅,4)。出す物が無ければ None"""
        import cv2
        v = view() if s.on else None
        rows = s.todo(now, v) if v else []
        if not rows and s.used is None: return None
        w, h = v.size if v else s.pixels.shape[1::-1]
        if s.pixels is None or s.pixels.shape[:2] != (h, w) or s.hud is not hud:      # 体力などの表示が変わったら、下地から作り直す
            s.hud, s.used = hud, None
            s.pixels = np.zeros((h, w, 4), np.uint8) if hud is None else np.array(hud)
        elif s.used: s.pixels[s.used] = 0 if hud is None else hud[s.used]
        s.used, box = None, []
        flat = s.pixels.reshape(-1, 4)
        for _, _, levels, o, c, k, up in rows:
            if isinstance(levels[-1], tuple) and k == 1.:                           # 衝撃：大きさも向きも変わらないので、画素を移すだけ
                (y, x, q, plain), at = levels[1], np.rint(c + o).astype(int)
                H, W = levels[0].shape[:2]
                x0, y0, x1, y1 = max(at[0], 0), max(at[1], 0), min(at[0] + W, w), min(at[1] + H, h)
                if x1 <= x0 or y1 <= y0: continue
                y, x = y + at[1], x + at[0]
                if x0 > at[0] or y0 > at[1] or x1 < at[0] + W or y1 < at[1] + H:
                    keep = (x >= 0) & (x < w) & (y >= 0) & (y < h)
                    y, x, q, plain = y[keep], x[keep], q[keep], plain[keep]
            else:
                rows_ = [z for z in levels if not isinstance(z, tuple)]
                n = 0
                while n + 1 < len(rows_) and k * 2 ** (n + 1) <= 1.: n += 1
                a = rows_[n]
                g = k * rows_[0].shape[1] / a.shape[1]                              # この段の1画素が、画面の何画素か
                R = np.array([[-up[1], -up[0]], [up[0], -up[1]]])                     # 絵の上 (0,-1) を up へ
                M = np.c_[R * g, c + R @ (o * k)]
                q = np.array([[0, 0], [a.shape[1], 0], [0, a.shape[0]], [a.shape[1], a.shape[0]]]) @ M[:, :2].T + M[:, 2]
                x0, y0 = np.maximum(np.floor(q.min(0)).astype(int), 0)
                x1, y1 = np.minimum(np.ceil(q.max(0)).astype(int) + 1, (w, h))
                if x1 <= x0 or y1 <= y0: continue
                M[:, 2] -= [x0, y0]
                y, x, q, plain = _points(cv2.warpAffine(a, M, (int(x1 - x0), int(y1 - y0)), flags=cv2.INTER_LINEAR))
                y, x = y + y0, x + x0
            box.append((x0, y0, x1, y1))
            i = y * w + x
            if hud is not None:                                                     # 文字は作画より上に出す
                keep = hud.reshape(-1, 4)[i, 3] == 0
                i, q, plain = i[keep], q[keep], plain[keep]
            old = flat[i]
            both = np.flatnonzero(old[:, 3])
            if len(both):                                                           # 先に描いた作画と重なる所だけ混ぜる
                d, z = old[both].astype(np.float32), q[both].astype(np.float32)
                d[:, :3] *= d[:, 3:] / 255
                d = d * (1 - z[:, 3:] / 255) + z
                d[:, :3] *= 255 / d[:, 3:]
                plain = plain.copy()
                plain[both] = np.minimum(d + .5, 255).astype(np.uint8)
            flat[i] = plain
        if box:
            x0, y0, x1, y1 = *np.min(box, 0)[:2], *np.max(box, 0)[2:]
            s.used = slice(int(y0), int(y1)), slice(int(x0), int(x1))
        return s.pixels if rows else None


def blend(o, over):
    """読み戻した絵へ重ねる"""
    ys, xs = np.flatnonzero(over[..., 3].any(1)), np.flatnonzero(over[..., 3].any(0))
    out = o[..., :3].copy()
    if len(ys):
        w = slice(ys[0], ys[-1] + 1), slice(xs[0], xs[-1] + 1)
        q = over[w].astype(np.uint16)
        out[w] = (out[w] * (255 - q[..., 3:]) + q[..., :3] * q[..., 3:] + 127) // 255
    return out
