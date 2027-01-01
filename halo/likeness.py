# Copyright (c) 2026 Lida
"""元の設定画と3Dを直接比べる（間に清書したシートを挟まない）。

    python -m halo likeness projects/<名前>      → parts/likeness/ に 結果.json・<絵>.png

likeness.json：[{"name": "上半身", "image": "design/bust.png", "face": [x0, y0, x1, y1], "yaw": [-30, 30], "pitch": [-15, 15]}]
face は絵の顔の四角（まゆの上〜あご先、画素）。同じ読み取り器で、絵と3Dの両方から 28 点を読むので、読み取り器の癖は打ち消し合う。
カメラの向きは総当たりで探す。大きさ・傾き・位置だけを合わせ、残った差を mm で返す（形の比率の差が残る）。
絵の側の読みのばらつきも測り、それより小さい差は「差あり」としない。"""
import json
from pathlib import Path
import numpy as np
G = {"あごの輪郭": [0, 1, 3, 4], "あご先": [2], "右まゆ": [5, 6, 7], "左まゆ": [8, 9, 10], "右目": range(11, 17), "左目": range(17, 23), "鼻": [23], "口": range(24, 28)}
SURE = ("あご先", "右目", "左目", "鼻", "口")      # 向きと大きさを合わせるのに使う部位。まゆと頬の輪郭は、髪に隠れて読みがゆれる
BLUR = 2.5      # 読みのばらつき mm がこれを超える部位は判定しない
LIMIT = dict(平均=1.5, 最大=3.)      # mm【仮】。3Dの頭（あご〜頭頂 約 0.2m）での値


def fit(p, q, w=None):
    """q を回転・拡大・移動だけで p に合わせる → (合わせた q, 倍率)"""
    w = np.ones(len(p)) if w is None else w; w = w / w.sum(); a, b = (w[:, None] * p).sum(0), (w[:, None] * q).sum(0); P, Q = p - a, q - b; m = (w * (P[:, 0] + 1j * P[:, 1]) * np.conj(Q[:, 0] + 1j * Q[:, 1])).sum() / (w * (Q ** 2).sum(1)).sum(); z = (Q[:, 0] + 1j * Q[:, 1]) * m; return np.stack([z.real, z.imag], 1) + a, abs(m)


def read(im, box, n=9):
    """四角を少しずつ変えて読む → (28点の中央値, ばらつき px)"""
    from .face import net
    s = max(box[2] - box[0], box[3] - box[1]); d = [(x, y, k) for x in (-.05, 0, .05) for y in (-.05, 0, .05) for k in (0,)][:n]; r = net.landmarks28(im, [(box[0] + x * s, box[1] + y * s, box[2] + x * s, box[3] + y * s) for x, y, _ in d])
    if r is None: raise RuntimeError("顔の28点を読むモデルが、このPCにありません。python -m halo models get animeface で取得できます")
    m = np.median(r[..., :2], 0); return m, np.sqrt(((r[..., :2] - m) ** 2).sum(2).mean(0)), r[..., 2].mean(0)


def measures(p):
    """形の比率。目〜あご先の高さを1とする"""
    c = lambda i: p[list(i)].mean(0); a, b = c(G["右目"]), c(G["左目"]); u = (b - a) / np.linalg.norm(b - a); v = np.array([-u[1], u[0]]); e = (a + b) / 2; h = (p[2] - e) @ v; w = lambda i, d: np.ptp(p[list(i)] @ d) / h
    return dict(目の間隔=np.linalg.norm(b - a) / h, 目の幅=(w(G["右目"], u) + w(G["左目"], u)) / 2, 目の高さ=(w(G["右目"], v) + w(G["左目"], v)) / 2, 鼻の高さ=(p[23] - e) @ v / h, 口の高さ=(c(G["口"]) - e) @ v / h, 口の幅=w(G["口"], u), まゆの高さ=(e - (c(G["右まゆ"]) + c(G["左まゆ"])) / 2) @ v / h, 頬の幅=w([0, 4], u), あごの幅=w([1, 3], u))


def art(items):
    """絵どうしの比べ。清書したシートを基準に使う前に、設定画との比率の差を見る。items: {名前: (画像, 顔の四角)}"""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None; return {n: measures(read(np.asarray(Image.open(p).convert("RGB")), b)[0]) for n, (p, b) in items.items()}


class Model:
    """3Dを、好きな向きの平行投影で描く。顔の高さが span の中央に来る"""
    PX, SPAN = 512, .30
    def __init__(s, folder, look="toon"):
        from . import spec as SP, stage
        from .face.turn import arms_down
        s.sp = SP.normalize(json.loads((Path(folder) / "project.json").read_text("utf8"))); s.st = st = stage.Stage(s.sp, folder, world=False, detail="元"); s.b = b = st.base; s.D, s.P, s.root = arms_down(b.rig); s.on = s.sp["look"].get("angle_fix", 1.); s.have = {k for p in b.parts.values() for k in p.keys}
        w = lambda v: s.root[:3, :3] @ np.asarray(v, float) + s.root[:3, 3]; e, c = w(b.landmarks["head_center"]), w(b.landmarks["chin"]); s.t = np.array([e[0], e[1], (e[2] + c[2]) / 2]); s.L = dict(stage.with_look(look, st.look), bloom=0.); s.sky = dict(st.sky, clouds=0., stars=0., top="#e8eaee", horizon="#e8eaee", sun_color="#ffffff", sun_yaw=-14.); g = .10 / s.SPAN * s.PX; s.box = [s.PX / 2 - g, s.PX / 2 - g, s.PX / 2 + g, s.PX / 2 + g]; s.memo = {}
    def draw(s, yaw, pitch):
        from .core.render import ortho, look_at
        from .film.view import weights
        q = {n: float(x[0]) * s.on for n, x in weights(yaw, pitch).items() if n in s.have}; s.st.R.pose(s.b, s.D, s.P, 0, s.root, q); a, e = np.radians([yaw, pitch]); d = np.array([np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)]); return s.st.R.frame(look_at(s.t + 4 * d, s.t), ortho(s.SPAN, 1, .1, 20.), s.sky, s.L, (s.PX, s.PX), head=s.t, focus=s.t, vignette=0.)
    def points(s, yaw, pitch):
        k = (round(float(yaw), 2), round(float(pitch), 2))
        if k not in s.memo: s.memo[k] = read(s.draw(*k), s.box, 1)[0]
        return s.memo[k]
    def ready(s, K):
        """何枚もの向きを、1回でまとめて読む（1枚ずつの約10倍速い）"""
        from .face import net
        K = [k for k in dict.fromkeys((round(float(y), 2), round(float(x), 2)) for y, x in K) if k not in s.memo]
        if not K: return
        im = np.concatenate([s.draw(*k) for k in K], 1); r = net.landmarks28(im, [(s.box[0] + i * s.PX, s.box[1], s.box[2] + i * s.PX, s.box[3]) for i in range(len(K))])
        for i, k in enumerate(K): s.memo[k] = r[i, :, :2] - [i * s.PX, 0]
    def pose(s, p, w, yaws, pitches):
        """絵の点 p にいちばん合う向き → (残り mm, yaw, pitch)"""
        best = None
        def go(Y, X):
            nonlocal best
            Y, X = np.round(Y / 2.5) * 2.5, np.round(X / 2.5) * 2.5; s.ready([(y, x) for y in Y for x in X])
            for y in Y:
                for x in X:
                    q = s.points(y, x); z, m = fit(p, q, w); e = float(np.sqrt((w * ((z - p) ** 2).sum(1)).sum() / w.sum()) / m * s.SPAN * 1000 / s.PX)
                    if best is None or e < best[0]: best = (e, float(y), float(x))
        go(np.arange(yaws[0], yaws[1] + 1, 10), np.arange(pitches[0], pitches[1] + 1, 10)); _, y, x = best; go(y + np.array([-5, -2.5, 0, 2.5, 5]), x + np.array([-5, 0, 5])); return best


def panels(folder, sheet, limit=50):
    """シートのコマごとに、指定の向き（同名の json）と、絵から読んだ向き・大きさ・位置の差を返す。両目が見える向きだけ。残りは目で見る"""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None; sheet = Path(sheet); m = json.loads(sheet.with_suffix(".json").read_text("utf8")); im = Image.open(sheet).convert("RGB"); n = m["cols"]; W = im.width // n; M = Model(folder); from .core.base import Base; L = Base(m["base"]).landmarks; mid = (np.array(L["head_center"]) + L["chin"]) / 2; sure = np.isin(np.arange(28), [j for a in SURE for j in G[a]]); out = []
    for i, c in enumerate(m["cams"]):
        if abs(c["yaw"]) > limit: continue
        a = np.asarray(im.crop([i % n * W, i // n * W, i % n * W + W, i // n * W + W])); d = mid - c["o"]; k = W / c["h"]; x, y = W / 2 + d @ c["r"] * k, W / 2 - d @ c["u"] * k; g = .10 * k; p, nz, su = read(a, [x - g, y - g, x + g, y + g], 5); w = np.clip(su, .05, 1) * sure; e, yaw, pit = M.pose(p, w, (-c["yaw"] - 30, -c["yaw"] + 30), (c["pitch"] - 20, c["pitch"] + 20)); q, r = fit(p, M.points(yaw, pit), w); out.append(dict(指定=[c["yaw"], c["pitch"]], 実際=[-yaw, pit], 大きさ倍=round(float(r / (k * M.SPAN / M.PX)), 3), 残りmm=round(e, 1)))
    return out


def run(folder, look="toon"):
    from PIL import Image, ImageDraw
    from .spec import read_design, SpecError
    folder = Path(folder)
    cfg = read_design(folder, "likeness")
    # 後続の画像が読めない場合も先頭の採点図を作る前に止める。
    for i, c in enumerate(cfg):
        try:
            with Image.open(folder / c["image"]) as im:
                width, height = im.size
        except (OSError, ValueError) as e:
            raise SpecError(f"likeness.json[{i}].image: {c['image']} を読めません。指定例 design/front.png") from e
        x0, y0, x1, y1 = c["face"]
        if x1 <= 0 or y1 <= 0 or x0 >= width or y0 >= height:
            raise SpecError(f"likeness.json[{i}].face: 顔の範囲が画像外です。指定例 [0,0,{width},{height}]")
    M_ = Model(folder, look); draw, box3, px, span = M_.draw, M_.box, M_.PX, M_.SPAN; out = folder / "parts" / "likeness"; out.mkdir(parents=True, exist_ok=True); res = []
    for c in cfg:
        im = np.asarray(Image.open(folder / c["image"]).convert("RGB")); p, noise, sure = read(im, c["face"]); weight = np.clip(sure, .05, 1) * np.isin(np.arange(28), [j for a in SURE for j in G[a]])
        _, y, x = M_.pose(p, weight, c.get("yaw", [-30, 30]), c.get("pitch", [-15, 15]))
        a = draw(y, x); q, n3, _ = read(a, box3); z, m = fit(p, q, weight); mm = span * 1000 / px / m; d = (z - p) * mm; nz = np.hypot(noise * mm, n3 * span * 1000 / px); size = np.hypot(*d.T); g = {n: dict(mm=round(float(size[list(i)].mean()), 1), 右へ=round(float(d[list(i), 0].mean()), 1), 下へ=round(float(d[list(i), 1].mean()), 1), 読みのばらつき=round(float(nz[list(i)].mean()), 1)) for n, i in G.items()}; A, B = measures(p), measures(q); r = {n: dict(絵=round(float(A[n]), 3), 三D=round(float(B[n]), 3), 差パーセント=round(float(100 * (B[n] / A[n] - 1)), 1)) for n in A}
        for v in g.values(): v["判定"] = "判定不能" if v["読みのばらつき"] > BLUR else "範囲内" if v["mm"] <= LIMIT["最大"] else "範囲外"
        see = [v["mm"] for v in g.values() if v["判定"] != "判定不能"]; skip = [n for n, v in g.items() if v["判定"] == "判定不能"]; ok = np.mean(see) <= LIMIT["平均"] and max(see) <= LIMIT["最大"]; res.append(dict(name=c["name"], 向き=[float(y), float(x)], 平均mm=round(float(np.mean(see)), 2), 判定不能=skip, 部位=g, 比率=r, 数値=("範囲外" if not ok else "未確認" if skip else "範囲内"), 目視="未確認"))
        s = max(c["face"][2] - c["face"][0], c["face"][3] - c["face"][1]) * 1.5; cx, cy = (c["face"][0] + c["face"][2]) / 2, (c["face"][1] + c["face"][3]) / 2; W = 720; f = W / s; crop = Image.fromarray(im).crop([int(cx - s / 2), int(cy - s / 2), int(cx + s / 2), int(cy + s / 2)]).resize((W, W), 3)
        u = lambda e: (e - [cx - s / 2, cy - s / 2]) * f; R = np.linalg.lstsq(np.c_[z, np.ones(28)], q, rcond=None)[0]; big = Image.fromarray(a); pts = np.array([[0, 0], [1, 0], [0, 1]]) * W / f + [cx - s / 2, cy - s / 2]; e = np.c_[pts, np.ones(3)] @ R; M = [(e[1] - e[0])[0] / W, (e[2] - e[0])[0] / W, e[0][0], (e[1] - e[0])[1] / W, (e[2] - e[0])[1] / W, e[0][1]]; side = big.transform((W, W), Image.AFFINE, M, Image.BICUBIC); mix = Image.blend(crop, side, .5); T = [crop, side, mix]
        for i, pic in enumerate(T):
            dr = ImageDraw.Draw(pic)
            for e1, e2 in zip(u(p), u(z)):
                if i != 1: dr.ellipse([*(e1 - 4), *(e1 + 4)], outline=(230, 60, 0), width=2)
                if i != 0: dr.ellipse([*(e2 - 4), *(e2 + 4)], outline=(0, 90, 230), width=2)
                if i == 2: dr.line([*e1, *e2], fill=(0, 160, 0), width=2)
        Image.fromarray(np.concatenate([np.asarray(v) for v in T], 1)).save(out / f"{c['name']}.png")
    (out / "結果.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), "utf8"); return res
