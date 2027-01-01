# Copyright (c) 2026 Lida
"""設定画と3Dを、エンジンの中で同じカメラに重ねて見る。直すための道具で、点は付けない。

    python -m halo see projects/<名前>                 窓を開く
    python -m halo see projects/<名前> --keep          組み立てたまま待つ（別の端末から --ask で何度でも聞ける）
    python -m halo see projects/<名前> --ask body8 --views 0,2 --mode guide --zoom .5,.3,.4 [--reload]
    python -m halo see projects/<名前> --ask body8 --views 0,1,2,4 --mode inspect    5種と照合、PNGとJSONを保存

見え方（mode）  art 絵 / model 3D / half 半透明 / guide 補正ガイド / side 絵・3D・ガイドを横に並べる
補正ガイド      赤＝絵の線、青＝3Dの線、矢印＝3Dをどこへ動かすと絵に近づくか（緑 小さい・橙・赤 大きい）
窓の操作        ← → 向き　↑ ↓ シート　1〜4 見え方　Space 押す間だけ絵　ホイール 拡大　ドラッグ 移動　C 無地　F 角度の補正　R 作り直し　Esc 終わる
絵は向きごとに少しずつ違う。線へぴったり合わせず、複数の向きで同じ方へずれている所だけを直す。

シートは design/<名前>.png と <名前>.json（cols と、向きごとの cams）。cams に o・r・u・n が無ければ、yaw・pitch と人物の背丈・外形から決める。
シートに描かれていない部品は、json の hide（部品名の先頭の並び。羽や長い髪など）で3D側も隠す。arms（度）で腕の開き、hands で手の形（relax 力を抜いた手・open・fist など）、swing（度）で腕を後ろへ振る角度、elbow [外, 前]（度）でひじから先の開きと曲げをそろえる（人の腕は、下ろすとひじから先が10〜15度外へ開く。まっすぐのまま比べると、肩が大きく見える）。span（m）は絵の人物の下端と上端の高さ。書くと、3Dの背丈を変えてもカメラが動かない。"""
import json, sys, time
from pathlib import Path
import numpy as np
MODES = ("art", "model", "half", "guide", "side")
PORT = 47831


def rgb(h): return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], np.uint8)


def lines(a, s=1.):
    """絵の線と外形。a (高さ,幅,3) → 線の点・外形の点。どちらも (x, y, 法線x, 法線y)"""
    import cv2
    from .part import ground
    m = (np.asarray(ground(a)) > 0).astype(np.float32); g = cv2.GaussianBlur(a.astype(np.float32).min(2), (0, 0), .8 * s); r = cv2.GaussianBlur(g, (0, 0), 3.2 * s) - g; d = lambda i, j: cv2.Sobel(cv2.GaussianBlur(g, (0, 0), 1.1 * s), cv2.CV_32F, i, j, ksize=5); th = .5 * np.arctan2(2 * d(1, 1), d(2, 0) - d(0, 2)); nx, ny = np.cos(th), np.sin(th); y, x = np.indices(g.shape, np.float32); f = lambda t: cv2.remap(r, (x + t * nx).astype(np.float32), (y + t * ny).astype(np.float32), 1)
    k = (r > 7) & (r >= f(1.)) & (r > f(-1.)); n, l, st, _ = cv2.connectedComponentsWithStats(k.astype(np.uint8), connectivity=8); k &= np.isin(l, 1 + np.flatnonzero(st[1:, 4] > 11 * s)); q = np.argwhere(k); L = np.c_[q[:, ::-1], nx[k], ny[k]]
    b = cv2.GaussianBlur(m, (0, 0), 2 * s); gx, gy = cv2.Sobel(b, cv2.CV_32F, 1, 0), cv2.Sobel(b, cv2.CV_32F, 0, 1); e = (m > 0) & (cv2.erode(m, np.ones((3, 3))) < 1); e[:2], e[-2:], e[:, :2], e[:, -2:] = 0, 0, 0, 0; q = np.argwhere(e); v = np.c_[gx[e], gy[e]]; v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-9; return L, np.c_[q[:, ::-1], v]


def moves(art, mine, far, step):
    """3Dの線 → 絵の線の矢印。同じ向きの線だけを組にし、近所でならして、ばらばらな組は捨てる。[(始点 x,y, 動き x,y)]"""
    from scipy.spatial import cKDTree
    out = []
    for A, B, double in ((art[1], mine[1], False), (art[0], mine[0], True)):
        if len(A) < 20 or len(B) < 20: continue
        ang = lambda P: np.c_[P[:, 2] ** 2 - P[:, 3] ** 2, 2 * P[:, 2] * P[:, 3]] if double else P[:, 2:]; w = far * .9; reach = far * (.45 if double else 1.); d, i = cKDTree(np.c_[A[:, :2], w * ang(A)]).query(np.c_[B[:, :2], w * ang(B)], distance_upper_bound=reach); ok = np.isfinite(d); P = B[ok, :2]; D = A[i[ok], :2] - P
        if len(P) < 20: continue
        N = B[ok, 2:]; D = N * (D * N).sum(1, keepdims=True); cell = np.unique((P / step).astype(int), axis=0, return_index=True)[1]; tree = cKDTree(P)
        for c in cell:
            q = tree.query_ball_point(P[c], step * .8); v = np.median(D[q], 0); spread = np.median(np.linalg.norm(D[q] - v, axis=1))
            if len(q) > 6 and spread < max(.55 * np.linalg.norm(v), 1.5): out.append([*P[c], *v])
    return np.array(out).reshape(-1, 4)


def _watched_paths(folder, sheets, char=None):
    """reload() で変更監視するソースと設定・素材ファイルの組を返す"""
    from .core.geom import ROOT
    root = Path(__file__).parent
    code = sorted(
        p for sub in ("make", "body", "shade", "core", "world", "modeling")
        for p in (root / sub).glob("*.py")
    ) + [root / "stage.py", root / "person.py", root / "spec.py", root / "part.py", root / "carry.py", root / "modifiers.py", root / "poly.py", root / "fast.py"]
    cfg = [folder / "project.json"]
    if (folder / "parts.json").exists():
        cfg.append(folder / "parts.json")
    for p in sheets.values():
        cfg.append(p)
        cfg.append(p.with_suffix(".png"))
    from . import person
    from .maps import path
    source = person.home(char, folder)
    assets = [folder / "modifiers.json"] + [source / n for n in ("faces.json", "edits.json", "shoes.json", "form.json", "sew.json", "deco.json", "hair.json")]
    assets += sorted((source / "models").glob("*.json"))
    # 表示用のシートでも、肌や手を作る入力なら、画像だけの変更で組み直す。
    form = source / "form.json"
    if form.is_file():
        for step in json.loads(form.read_text("utf8")) or ():
            item = (step.get("shade") or step.get("hand")) if isinstance(step, dict) else None
            if isinstance(item, dict) and isinstance(item.get("sheet"), str) and item["sheet"]:
                f = source / "design" / item["sheet"]
                assets.extend((f.with_suffix(".json"), f.with_suffix(".png"), path(f, "parts")))
    if char:
        bdir = ROOT / "assets/base" / char["base"]
        assets += [bdir / n for n in ("base.json", "base.npz", "pose.npz")]
        if char["hair"].get("style") == "chart" and char["hair"].get("chart"):
            assets.append(ROOT / "assets/hair" / f"{char['hair']['chart']}.json")
    return code, cfg, assets


def _board_spec(folder, person, base):
    from . import spec as S
    d = json.loads((folder / "project.json").read_text("utf8"))
    cfg = folder / "parts.json"
    if person:
        p = S.read_part(folder, person).get("person") or {}
    else:
        if cfg.exists(): S.read_design(folder, "parts")
        p = {}
    c = dict(d["character"], **({"base": base} if base else {}))
    for k, v in p.items():
        c[k] = dict(c.get(k) or {}, **v) if isinstance(v, dict) else v
    return S.normalize(dict(d, character=c))


def stand(rig, arms=78, hands=None, swing=0, elbow=None):
    """シートと同じ立ち姿：腕を下ろす角度、手の形、腕を後ろへ振る角度、ひじから先の (外への開き, 前への曲げ) 度 → (D, P, root)"""
    from .face.turn import arms_down
    D, P, root = arms_down(rig, arms)
    if swing:
        a = np.radians(swing); B = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        for n in rig.names:
            if n[-2:] in (".L", ".R") and n.startswith(("UpperArm", "Forearm", "Hand", "ElbowBend", "Thumb", "Index", "Middle", "Ring", "Little")): j, o = rig.i[n], rig.H[rig.i["UpperArm" + n[-2:]]]; D[j, 0] = B @ D[j, 0]; P[j, 0] = o + B @ (P[j, 0] - o)
    if hands and hands != "open":
        from .body.hands import hand
        G = {}
        for sd in "LR": R = D[rig.i[f"UpperArm.{sd}"], 0]; G |= {n: R[None] for n in rig.names if n.endswith("." + sd) and n.startswith(("UpperArm", "Forearm", "Hand", "ElbowBend"))}; G |= {k: np.asarray(v).reshape(1, 3, 3) for k, v in hand(rig, hands, sd, world=R).items()}
        D, P = rig.fk(G, np.zeros((1, 3)))
    if elbow:
        u, v = np.radians(elbow[0]), np.radians(elbow[1])
        for sd, g in (("L", 1), ("R", -1)):
            A = np.array([[1, 0, 0], [0, np.cos(u), -g * np.sin(u)], [0, g * np.sin(u), np.cos(u)]]); B = np.array([[np.cos(v), 0, -np.sin(v)], [0, 1, 0], [np.sin(v), 0, np.cos(v)]]); T = A @ B; o = P[rig.i[f"Forearm.{sd}"], 0].copy(); a = np.arccos(np.clip((np.trace(T) - 1) / 2, -1, 1)); e = np.array([T[2, 1] - T[1, 2], T[0, 2] - T[2, 0], T[1, 0] - T[0, 1]]) / max(2 * np.sin(a), 1e-9); K = np.array([[0, -e[2], e[1]], [e[2], 0, -e[0]], [-e[1], e[0], 0]]); half = np.eye(3) + np.sin(a / 2) * K + (1 - np.cos(a / 2)) * K @ K
            for n in rig.names:
                if n.endswith("." + sd) and n.startswith(("Forearm", "Hand", "ElbowBend", "Thumb", "Index", "Middle", "Ring", "Little")): j = rig.i[n]; M = half if n.startswith("ElbowBend") else T; D[j, 0] = M @ D[j, 0]; P[j, 0] = o + M @ (P[j, 0] - o)
    return D, P, root


class Board:
    def __init__(s, project, person=None, look="toon", base=None):
        s.base = base
        s.folder = Path(project).resolve(); s.folder = s.folder if s.folder.is_dir() else s.folder.parent; s.person, s.look, s.fix, s.memo, s.pic = person, look, True, {}, {}
        s._code_stamps = None; s._cfg_stamps = None; s._asset_stamps = None; s._shot_key = None; s._last_reload = None
        s.sheets = {p.stem: p for p in sorted((s.folder / "design").glob("*.json")) if p.with_suffix(".png").exists() and '"cams"' in p.read_text("utf8")}
        if not s.sheets: raise ValueError("design/ に、向き（cams）の付いたシートがありません")
        s.build()

    def build(s):
        from .core import cache
        from .part import Shot
        norm = _board_spec(s.folder, s.person, s.base)
        code_files, cfg_files, asset_files = _watched_paths(s.folder, s.sheets, norm.get("character"))
        code_now = cache.file_stamps(code_files)
        cfg_now = cache.file_stamps(cfg_files)
        asset_now = cache.file_stamps(asset_files)
        shot_key = cache.digest("see.board", norm.get("character"), norm.get("look"), cache.stamp_files(code_files + asset_files)) if cache.enabled() else None
        if cache.enabled() and getattr(s, "shot", None) is not None and s._shot_key == shot_key:
            # 変更が無ければ、組み立て済み Shot・描画器をそのまま使い回す
            sheet_changed = any(
                (k.endswith(".png") or k.endswith(".json")) and cfg_now.get(k) != (s._cfg_stamps or {}).get(k) and Path(k).parent.name == "design"
                for k in set(cfg_now) | set(s._cfg_stamps or {})
            )
            if sheet_changed:
                s.pic, s.memo = {}, {}
            s._code_stamps, s._cfg_stamps, s._asset_stamps = code_now, cfg_now, asset_now
            s._last_reload = dict(changed=[], rebuilt=False, cache=dict(cache.CACHE.last.get("character", {})))
            return
        s.shot = Shot(norm, next(iter(s.sheets.values())).with_suffix(".png"), s.folder, partial=s.person is not None, defer_edits=getattr(s, "defer_edits", False)); s.memo, s.pic, s.worn, s.all = {}, {}, None, (s.shot.T, s.shot.id); b = s.shot.b; s.parts = [(n, p) for n, p in b.parts.items() if n not in getattr(b, "helpers", ()) and any(getattr(q, "visible", True) for q in p.mats)]
        s._code_stamps, s._cfg_stamps, s._asset_stamps, s._shot_key = code_now, cfg_now, asset_now, shot_key
        s._last_reload = dict(changed=[], rebuilt=True, cache=dict(cache.CACHE.last.get("character", {})))

    def reload(s):
        """変更されたモジュールと段階だけを読み直して、組み立て直す"""
        from .core import cache
        norm = _board_spec(s.folder, s.person, s.base)
        code_files, cfg_files, asset_files = _watched_paths(s.folder, s.sheets, norm.get("character"))
        changed_code, _ = cache.changed_files(code_files, s._code_stamps)
        changed_cfg, _ = cache.changed_files(cfg_files, s._cfg_stamps)
        changed_asset, _ = cache.changed_files(asset_files, s._asset_stamps)
        changed = sorted(set(changed_code + changed_cfg + changed_asset))
        if not changed and cache.enabled() and getattr(s, "shot", None) is not None:
            s._last_reload = dict(changed=[], rebuilt=False, cache=dict(cache.CACHE.last.get("character", {})))
            return s._last_reload
        if changed_code:
            # 変更のあるモジュールがあれば関連パッケージを読み直す（段階キャッシュ自体は mtime/size キーで該当段階以降だけ自動無効化）
            top = ("make", "body", "shade", "stage", "person", "carry", "poly", "fast")
            for k in [k for k in sys.modules if k.startswith(tuple(f"halo.{n}" for n in top))]:
                del sys.modules[k]
            for n in top:      # パッケージの側にも古い物が残る。外さないと from . import stage が古いまま
                if hasattr(sys.modules["halo"], n): delattr(sys.modules["halo"], n)
            from .core import stages
            stages.RELOADED[0] = time.time()       # ここより前に書き換わったコードは、これから新しい中身で読み込む
        s.build()
        s._last_reload["changed"] = changed
        return s._last_reload

    def cams(s, sheet):
        return json.loads(s.sheets[sheet].read_text("utf8"))

    def ready(s, sheet):
        """シートに合わせて、隠す部品と腕の開きを決める"""
        q = s.cams(sheet); k = (tuple(q.get("hide", ())), q.get("arms"), q.get("hands"), q.get("swing", 0), tuple(q.get("elbow") or ()))
        if k == s.worn: return q
        from .face.turn import arms_down
        s.worn = k; b = s.shot.b; R = s.shot.st.R; off = lambda n: any(str(n).startswith(h) for h in k[0]); s.shot.pose = stand(b.rig, 78 if k[1] is None else k[1], k[2], k[3], k[4]); D, P, _ = s.shot.pose; H = b.rig.H; V, F = [], np.zeros(len(s.shot.V), bool); o = 0; drv = {a: float(np.ravel(x)[0]) for a, x in b.drive(D).items()}
        kept = s.__dict__.setdefault("_stood", {}); was = kept.pop(k, None); was = was[1] if was and all(x.shape == y.shape and np.array_equal(x, y) for x, y in zip(was[0], (D, P, H))) and was[2] == drv else {}      # 同じ立ち姿の前の結果から、動いていない点を使い回す
        done = {}
        for n, p in s.parts:
            i = [b.rig.i[a] for a in p.W]; old = was.get(n); m = slice(None); use = [*p.W.items(), *((a, p.keys[a]) for a, x in drv.items() if a in p.keys and abs(x) > 1e-4)]
            if old and len(old[1]) == len(use) and all(x[0] == y[0] and x[1] is y[1] for x, y in zip(old[1], use)) and len(old[0]) == len(p.V): m = np.flatnonzero((old[0] != p.V).any(1)) if old[0] is not p.V else np.zeros(0, int)
            if isinstance(m, slice) or len(m):
                W = np.stack([p.W[a][m] for a in p.W], 1); W = W / np.maximum(W.sum(1, keepdims=True), 1e-9); q0 = p.V[m]; rest = q0 + sum((x * p.keys[a][m] for a, x in drv.items() if a in p.keys and abs(x) > 1e-4), np.zeros_like(q0)); v = np.zeros_like(rest)
                for a, j in enumerate(i):
                    t = np.flatnonzero(W[:, a])
                    if len(t): v[t] += W[t, a:a + 1] * ((rest[t] - H[j]) @ D[j, 0].T + P[j, 0])
            if old and not isinstance(m, slice):
                w = old[2]
                if len(m): w = w.copy(); w[m] = v
                v = w
            done[n] = (p.V, use, v); V.append(v); F[o:o + len(p.V)] = off(n); o += len(p.V)
        s.shot.V = np.concatenate(V); kept[k] = ((D, P, H), done, drv); [kept.pop(a) for a in list(kept)[:-4]];      # 覚えるのは4つの立ち姿まで
        cut, s.gone = getattr(s, "_cut", None), F
        if cut is None or cut[0] is not s.all[0] or cut[1] is not s.all[1] or not np.array_equal(cut[2], F): t = ~F[s.all[0]].any(1); cut = s._cut = (*s.all, F, s.all[0][t], s.all[1][t])      # 隠す部品が同じなら、面の並びも同じ
        s.shot.T, s.shot.id = cut[3:]
        for n, p in s.parts: R.show(p.name, not off(n))
        return q

    def panel(s, sheet, i):
        """1コマ (高さ,幅,3) と、そのカメラ dict(o, r, u, n, h: コマの高さ m)"""
        import cv2
        from PIL import Image
        from .part import ground
        s.ready(sheet); k = (sheet, i)
        if k in s.pic: return s.pic[k]
        Image.MAX_IMAGE_PIXELS = None; q = s.cams(sheet); f = ("im", sheet)
        if f not in s.pic: s.pic[f] = Image.open(s.sheets[sheet].with_suffix(".png")).convert("RGB")
        im, c = s.pic[f], dict(q["cams"][i])
        from .maps import box
        a = np.asarray(im.crop(box(q, i, *im.size)))
        if a.shape[0] > 1400: a = cv2.resize(a, (int(a.shape[1] * 1400 / a.shape[0]), 1400), interpolation=cv2.INTER_AREA)
        if "o" in c: c.update({x: np.array(c[x], float) for x in "orun"}); c["o"], c["h"] = c["o"] * s.shot.k, c["h"] * s.shot.k
        else:      # 背丈と、頭の左右の中心を合わせる
            y, p = np.radians(c["yaw"]), np.radians(c.get("pitch", 0)); c["n"] = np.array([np.cos(y) * np.cos(p), -np.sin(y) * np.cos(p), np.sin(p)]); c["r"] = np.array([np.sin(y), np.cos(y), 0.]); c["u"] = np.cross(c["n"], c["r"]); m = np.asarray(ground(a)) > 0; ys = np.flatnonzero(m.sum(1) > 2); t, b = ys[0], ys[-1]; V = s.shot.V[~s.gone]; up = V @ c["u"]; low, high = q.get("span") or (up.min(), up.max()); c["h"] = (high - low) / (b - t) * len(a)
            mm = c["h"] / len(a)
            vertical = c["u"] * (high - (len(a) / 2 - t) * mm)
            if "x" in c:      # 足首で左右を固定したシート。輪郭合わせの結果は使わない
                c["o"] = vertical + c["r"] * c["x"]
            else:
                head = m[t + int(.05 * (b - t)):t + int(.12 * (b - t))]
                x = np.argwhere(head)[:, 1]
                hv = V[(up > up.max() - .12 * (up.max() - up.min())) & (up < up.max() - .05 * (up.max() - up.min()))] @ c["r"]
                c["o"] = c["r"] * ((hv.max() + hv.min()) / 2 - ((x.min() + x.max()) / 2 - a.shape[1] / 2) * mm) + vertical
                I = s.shot.seen(dict(c, o=c["o"] / s.shot.k, h=c["h"] / s.shot.k, pitch=c.get("pitch", 0)), 360)[0] >= 0
                g = cv2.resize(m.astype(np.uint8), (int(360 * a.shape[1] / a.shape[0]), 360), interpolation=0) > 0
                j = (g.shape[1] - 360) // 2
                g = g[:, j:j + 360] if j >= 0 else np.pad(g, ((0, 0), (-j, 360 - g.shape[1] + j)))
                best = min(range(-30, 31), key=lambda x: (np.roll(I, x, 1) != g).sum())
                c["o"] -= c["r"] * best / 360 * c["h"]
        s.pic[k] = a, c; return s.pic[k]

    def art(s, sheet, i, size, zoom=(.5, .5, 1.)):
        import cv2
        a, _ = s.panel(sheet, i); H, W = a.shape[:2]; k = H * zoom[2] / size[1]; x0, y0 = zoom[0] * W - size[0] / 2 * k, zoom[1] * H - size[1] / 2 * k; M = np.array([[k, 0, x0 + k / 2 - .5], [0, k, y0 + k / 2 - .5]]); return cv2.warpAffine(a, M, size, flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP if k > 1 else cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderValue=[int(v) for v in np.median(a[3:9].reshape(-1, 3), 0)])

    def draw(s, sheet, i, size, zoom=(.5, .5, 1.), look=None, read=True):
        from . import stage
        from .core.render import look_at, ortho
        from .film.view import weights
        a, c = s.panel(sheet, i); S_ = s.shot; h = c["h"] * zoom[2]; o = c["o"] + c["r"] * (zoom[0] - .5) * c["h"] * a.shape[1] / a.shape[0] + c["u"] * (.5 - zoom[1]) * c["h"]; w = lambda v: np.array([v[1], -v[0], v[2]]); t = w(o); D, P, root = S_.pose; have = {k for p in S_.b.parts.values() for k in p.keys}; key = {n: float(x[0]) for n, x in weights(-c["yaw"], c.get("pitch", 0)).items() if n in have} if s.fix else {}
        sky = dict(S_.st.sky, clouds=0., stars=0., top="#e8eaee", horizon="#e8eaee", sun_color="#ffffff", sun_yaw=float((-c["yaw"] - 14 + 180) % 360 - 180)); L = dict(stage.with_look(look or s.look, S_.st.look), bloom=0.); S_.st.R.pose(S_.b, D, P, 0, root, key); return S_.st.R.frame(look_at(t + 10 * w(c["n"]), t, 0.), ortho(h, size[0] / size[1], .1, 60.), sky, L, size, head=t, focus=t, vignette=0., read=read)

    def guide(s, sheet, i, size, zoom=(.5, .5, 1.)):
        """補正ガイド：透明な絵 (高さ,幅,4) と、直す所の一覧（大きい順）"""
        import cv2
        k = (sheet, i, size, tuple(np.round(zoom, 4)), s.fix)
        if k in s.memo: return s.memo[k]
        W, H = size; A, B = s.art(sheet, i, size, zoom), s.draw(sheet, i, size, zoom, "toon"); q = max(.7, H / 900); la, lb = lines(A, q), lines(B, q); mm = s.panel(sheet, i)[1]["h"] * zoom[2] / H * 1000; M = moves(la, lb, H * .075, H * .034); o = np.zeros((H, W, 4), np.uint8)
        for P, col, r in ((lb[0], (60, 110, 235), 0), (lb[1], (60, 110, 235), 1), (la[0], (225, 40, 70), 0), (la[1], (225, 40, 70), 1)):
            x, y = P[:, 0].astype(int), P[:, 1].astype(int); [o.__setitem__((np.clip(y + dy, 0, H - 1), np.clip(x + dx, 0, W - 1)), (*col, 255)) for dx in range(r + 1) for dy in range(r + 1)]
        size_ = np.linalg.norm(M[:, 2:], axis=1); small, big = H * .006, H * .02
        for (x, y, u, v), d in zip(M, size_):
            if d < small: continue
            col = (30, 170, 90) if d < big * .6 else (245, 140, 20) if d < big * 1.4 else (235, 20, 20); e = max(d, H * .014) / d; cv2.arrowedLine(o, (int(x), int(y)), (int(x + u * e), int(y + v * e)), (*col, 255), max(1, int(round(1.6 * q))), cv2.LINE_AA, tipLength=.35)
        s.memo[k] = o, s.told(sheet, i, size, zoom, M[size_ >= small], mm); return s.memo[k]

    def told(s, sheet, i, size, zoom, M, mm):
        """矢印を部品ごとにまとめて言葉にする。左右は画面の向き"""
        if not len(M): return []
        a, c = s.panel(sheet, i); px = 420; I = s.shot.seen(dict(c, o=c["o"] / s.shot.k, h=c["h"] / s.shot.k, pitch=c.get("pitch", 0)), px)[0]; W, H = size; r = a.shape[1] / a.shape[0]; X = ((zoom[0] - .5) * r + (M[:, 0] / H - W / H / 2) * zoom[2] + .5) * px; Y = (zoom[1] - .5 + (M[:, 1] / H - .5) * zoom[2] + .5) * px; G = {}
        for x, y, m in zip(X, Y, M):
            b = I[max(0, int(y) - 4):int(y) + 5, max(0, int(x) - 4):int(x) + 5]; b = b[b >= 0]
            if len(b): v, n = np.unique(b, return_counts=True); G.setdefault((s.shot.names[v[n.argmax()]], int(m[1] / H * 4), m[0] > W / 2), []).append(m)
        out = []
        for (n, row, right), v in G.items():
            v = np.array(v); d = np.median(v[:, 2:], 0) * mm; l = float(np.hypot(*d)); out.append(dict(部品=" / ".join(map(str, n)) if isinstance(n, (tuple, list)) else str(n), 所=f"{'上' if row == 0 else '中の上' if row == 1 else '中の下' if row == 2 else '下'}・{'右' if right else '左'}", 横mm=round(float(d[0]), 1), 上mm=round(float(-d[1]), 1), 矢印=len(v), _=l * min(len(v), 6)))
        return [{k: v for k, v in q.items() if k != "_"} for q in sorted(out, key=lambda q: -q["_"])]

    def show(s, sheet, i, mode="guide", size=(700, 700), zoom=(.5, .5, 1.), look=None):
        mix = lambda a, o: (a * (1 - o[..., 3:] / 255.) + o[..., :3] * (o[..., 3:] / 255.)).astype(np.uint8)
        if mode == "art": return s.art(sheet, i, size, zoom)
        if mode == "half": return (s.art(sheet, i, size, zoom) * .5 + s.draw(sheet, i, size, zoom, look) * .5).astype(np.uint8)
        if mode == "guide": return mix(s.draw(sheet, i, size, zoom, look) * .45 + 255 * .55, s.guide(sheet, i, size, zoom)[0])
        if mode == "side": return np.concatenate([s.show(sheet, i, m, size, zoom, look) for m in ("art", "model", "guide")], 1)
        return s.draw(sheet, i, size, zoom, look)


def answer(b, q):
    """1回の頼みに答える。q: sheet, views, mode, zoom, size, look, fix, reload, out"""
    if "sew" in q: from .sew import desk; return desk.answer(b, q["sew"])
    if "hair" in q: from .hair import desk; return desk.answer(b, q["hair"])
    t = time.perf_counter()
    if q.get("reload"): b.reload()
    b.fix = q.get("fix", True); sheet = q.get("sheet") or next(iter(b.sheets)); R, todo = [], {}
    if sheet not in b.sheets: raise ValueError(f"シートがありません: {sheet}（{'・'.join(b.sheets)}）")
    n = len(b.cams(sheet)["cams"])
    size, zoom, mode = tuple(q.get("size") or (620, 620)), tuple(q.get("zoom") or (.5, .5, 1.)), q.get("mode") or "guide"
    if mode == "inspect":
        from .inspect_maps import report
        return report(b, sheet, q)
    for i in q.get("views") or range(n):
        R.append(b.show(sheet, i, mode, size, zoom, q.get("look")))
        if mode in ("guide", "side"): todo[f"{i}（{b.cams(sheet)['cams'][i]['yaw']:.0f}°）"] = b.guide(sheet, i, size, zoom)[1][:q.get("top", 6)]
        if mode in ("normal", "depth") and hasattr(b, "relief"): todo[f"{i}（{b.cams(sheet)['cams'][i]['yaw']:.0f}°）"] = b.relief(sheet, i, size, zoom, mode)[1][:q.get("top", 6)]
    c = 1 if mode == "side" else min(4, len(R)); R += [np.full_like(R[0], 255)] * (-len(R) % c); from PIL import Image; out = Path(q.get("out") or b.folder / "parts" / "重ね見.png"); out.parent.mkdir(parents=True, exist_ok=True); Image.fromarray(np.concatenate([np.concatenate(R[k:k + c], 1) for k in range(0, len(R), c)])).save(out); return dict(絵=str(out), 直す所=todo, 秒=round(time.perf_counter() - t, 2))


def keep(b):
    """組み立てたまま待つ。この PC の中からだけ受ける"""
    from multiprocessing.connection import Listener
    with Listener(("127.0.0.1", PORT), authkey=str(b.folder).encode()) as l:
        print("待っています", flush=True)
        while True:
            try:
                with l.accept() as c:
                    q = c.recv()
                    if q == "stop": c.send(dict(終わり=True)); return
                    try: c.send(answer(b, q))
                    except Exception as e: c.send(dict(error=f"{type(e).__name__}: {e}"))
            except (EOFError, OSError, Exception) as e: print("受け取れませんでした", type(e).__name__, flush=True)


def ask(project, q):
    """待っている物があれば聞く。無ければ、その場で組み立てて答える"""
    from multiprocessing.connection import Client
    p = Path(project).resolve(); p = p if p.is_dir() else p.parent
    try:
        with Client(("127.0.0.1", PORT), authkey=str(p).encode()) as c: c.send(q); r = c.recv()
    except ConnectionRefusedError: r = answer(Board(project, q.get("person"), base=q.get("base")), q) if q != "stop" else dict(終わり=True)
    if "error" in r: raise ValueError(r["error"])
    return r


def window(project, person=None, size=(1280, 900), script=None, base=None):
    from .window import Input, choose
    b = Board(project, person, base=base); win = choose("native", b.shot.st.R.d); e = Input(); S_ = list(b.sheets); a, i, mode, z, dirty, seen, hold = 0, 0, 3, [.5, .5, 1.], True, None, None; n = 0
    if not win.open(*size, "LidaHaloEngine", int(script is None)): raise RuntimeError("窓を開けません")
    try:
        while True:
            win.poll(e); hit = lambda k: e.hit[k]
            if script and script(n, e) is False: break
            if e.closed or hit(27): break
            size = (max(e.w, 64), max(e.h, 64)); old = (a, i, mode, tuple(z), size, b.look, b.fix)
            if hit(38) or hit(40): a, i = (a + (1 if hit(40) else -1)) % len(S_), 0
            i = (i + bool(hit(39)) - bool(hit(37))) % len(b.cams(S_[a])["cams"])
            for k in range(4): mode = k if hit(ord("1") + k) else mode
            if e.wheel: z[2] = float(np.clip(z[2] * .88 ** e.wheel, .04, 1.4))
            if e.left: p = b.panel(S_[a], i)[0].shape; z[0] -= e.dx / size[1] * z[2] * p[0] / p[1]; z[1] -= e.dy / size[1] * z[2]
            if hit(ord("C")): b.look = "clay" if b.look == "toon" else "toon"
            if hit(ord("F")): b.fix = not b.fix
            if hit(ord("R")): win.title("LidaHaloEngine — 作り直しています"); win.overlay(); b.reload(); win.d = b.shot.st.R.d if win.kind == "native" else win.d; seen = None
            m = "art" if e.down[32] else MODES[mode]; now = (a, i, m, tuple(z), size, b.look, b.fix); calm = now == hold; hold = now
            if m == "guide" and not calm: m = "half"      # 動かしている間は軽い方で見せる
            if (now, m) != seen:
                b.pic.pop(("im", None), None); A = b.art(S_[a], i, size, z); H, W = A.shape[:2]
                o = None if m == "model" else np.dstack([A, np.full((H, W), 255 if m == "art" else 128, np.uint8)]) if m in ("art", "half") else b.guide(S_[a], i, size, z)[0]; seen = (now, m); win.overlay(o); c = b.cams(S_[a])["cams"][i]; win.title(f"{S_[a]}  {i + 1}番  {c['yaw']:.0f}°/{c.get('pitch', 0):.0f}°  {dict(art='絵', model='3D', half='半透明', guide='補正ガイド')[m]}  角度の補正 {'あり' if b.fix else 'なし'}")
            win.present(lambda read: b.draw(S_[a], i, size, z, read=read), script is None); n += 1
    finally: win.overlay(); win.close()
    return dict(コマ=n)
