# Copyright (c) 2026 Lida
"""顔づくり。1枚の絵から、その顔をした素体を作る。
  from halo import face
  J = face.read("絵.png")                    目印を読む（元の絵の画素の辞書）
  face.overlay("絵.png", J, "図.png")        重ねて見る。ずれていれば J（JSON）の点を直す
  face.from_image("絵.png", "名前", side="横顔.png", marks="目印.json")   assets/base/<名前>/ を作る
  face.retopo(V, T, marks)                   任意の頭へ、全面四角の区分けした網目を張る
  face.head(V, T, marks)                     目も口も無い頭から、鼻・まぶた・唇・口の中・表情つきの頭を作る"""
import json
from pathlib import Path
import numpy as np


def read(img, box=None, seed=None): from . import look as r; return r.read(img, box, seed)
def overlay(img, J, path=None): from . import look as r; return r.overlay(img, J, path)


# 【エリース由来】F0 土台の既定が elyse。奥行き・網目・表情・口の中は、ここで選んだ素体の物になる
def from_image(img, name, base="lida_face", side=None, marks=None, box=None, seed=None, eyes="both", side_box=None, work=None, color=None, size=1.):
    """正面の絵（あれば横顔 side）から新しい素体を作り、報告の辞書を返す。
    base: 土台の素体。既定は規則から作った標準の頭（あごが顎関節で動き、下がりすぎない。tests/face_jaw.py）
    marks: 手で直した目印（辞書か JSON のパス）。無ければ自動で読む。eyes: "both" か、きれいに読めた方の "L"/"R"（本人の左右）
    box・side_box: 絵の中で使う四角 (x0,y0,x1,y1)。三面図から切り出すとき。work: 目印・重ね図・報告を書くフォルダ（既定 work/face/<name>）"""
    from ..core.geom import ROOT
    from . import look as r, fit as F, build as B, paint
    from PIL import Image
    w = Path(work or ROOT / "work/face" / name); w.mkdir(parents=True, exist_ok=True); crop = lambda p, b: (lambda a: a if b is None else a[int(b[1]):int(b[3]), int(b[0]):int(b[2])].copy())(r.load(p) if not isinstance(p, np.ndarray) else p); im = crop(img, box)
    J = json.loads(Path(marks).read_text("utf8")) if isinstance(marks, (str, Path)) else marks or r.read(im, seed=seed); J["color"] |= color or {}; (w / "目印.json").write_text(json.dumps(J, ensure_ascii=False, indent=1), "utf8"); r.overlay(im, J, w / "目印.png")
    raw = B.Raw(base); f = raw.face; F.use(raw); b = F.measure(raw.view()); t = F.to_mm(J, b, eyes, size); P, bad = None, []
    if side is not None: S = r.side(crop(side, side_box), skin=J["color"].get("skin")); (w / "横顔.json").write_text(json.dumps(S), "utf8"); P = F.side_mm(S, t, b); u = b["iris"][1] - b["chin"][1]; bad = [f"{a}の高さが {v / u:.0%} ずれています" for a, v in (("鼻の付け根", P["nasion"][1] - t["iris"][1]),) if abs(v) > .4 * u]
    if side is not None and bad: raise RuntimeError(f"横顔の読み取りが正面の絵と合いません（{'、'.join(bad)}）。{w / '横顔.json'} の点を絵と見比べるか、別の横顔の絵を渡してください")
    fn, m, b0, W = B.make(raw, t, P); rep = dict(name=name, face_mm=round(float(2 * (m["iris"][1] - m["chin"][1])) * raw.u, 1), px_per_mm=round(1 / t["scale"] / raw.u, 2), errors={}, marks_from="渡した目印" if marks else "渡したおおよその位置（目印モデルより粗いことがある）" if seed is not None else "目印モデル")
    I, hl = paint.iris(im, J, "L" if eyes == "both" else eyes)
    def extra(raw, out, info, d):
        Image.fromarray(I).save(d / "iris.png"); info["images"]["iris"] = "iris.png"; info["materials"] |= {n: dict(color=[1, 1, 1, 1], image="iris", vcol=False) for n in raw.named("iris")}
        for s, g in (("L", 1), ("R", -1)):
            i = raw.i[raw.find("iris", s)]; v = out[f"{i}_V"] * 1000; q = t["iris"]; out[f"{i}_uv"] = np.c_[.5 + (v[:, 1] - g * q[0]) / q[2] / 2.08, .5 - (v[:, 2] - q[1]) / q[3] / 2.08].astype(np.float32)
            if hl is not None:   # 大きいハイライトを絵の場所と大きさへ
                i = raw.i[raw.find("glint", s)]; v = out[f"{i}_V"].astype(float) * 1000; c = (v.min(0) + v.max(0)) / 2; h = np.ptp(v[:, 1:], axis=0).mean() / 2; k = np.clip(hl[2] * q[2] / h, .4, 3.); y, z = g * q[0] + hl[0] * q[2] + (v[:, 1] - c[1]) * k, q[1] - hl[1] * q[3] + (v[:, 2] - c[2]) * k; x = v[:, 0] - F.ball(g * v[:, 1], v[:, 2], W.t, W.ky) + F.ball(g * y, z, W.t, W.ky); out[f"{i}_V"] = (np.c_[x, y, z] / 1000).astype(np.float32)
        paint.skin(raw, out, info, out[f"{raw.i[f]}_V"].astype(float) * 1000, m, J["color"], b)
        L = info["landmarks"]; q = lambda p: float(np.nan_to_num(F.hits(m["tree"], *p)[0], nan=110.)) / 1000; e = m["iris"]; L["eye"] = [float(F.ball(e[0], e[1], W.t, W.ky)) / 1000, e[0] / 1000, e[1] / 1000]; p = m["mouth"][4]; L["mouth"] = [q(p + [0, .5]), 0, p[1] / 1000]; L["nose"] = [q(m["nose"]), 0, m["nose"][1] / 1000]; L["chin"] = [q(m["chin"] + [0, 1.5]), 0, m["chin"][1] / 1000]; L |= {k: raw.real(L[k]).tolist() for k in ("eye", "mouth", "nose", "chin")}
    meta = dict(source=str(img) if not isinstance(img, np.ndarray) else None, base=base, color=J["color"] | dict(iris_image=True), errors=rep["errors"], place=dict(scale=float(t["scale"] * raw.u), center=[float(v) for v in t["center"]], R=t["R"].tolist(), chin=float(raw.real([0, 0, t["H"][1] / 1000])[2] * 1000)), own=["iris.png"]); d = B.save(raw, fn, name, meta, extra, W); rep["errors"] = report(name, t, raw); (lambda p, i: (i["face_look"].update(errors=rep["errors"]), p.write_text(json.dumps(i, ensure_ascii=False, indent=1), "utf8")))(d / "base.json", json.loads((d / "base.json").read_text("utf8"))); rep["dir"] = str(d); (w / "報告.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), "utf8"); return rep


def report(name, t, raw):
    """保存した物を測り直した、目印ごとのずれ。mm: 平均、max_mm: 最大、max_px: 元の絵の画素、max_pct: 顔の高さ（目からあごの2倍）に対する %"""
    from . import fit as F, build as B
    m = F.measure(B.Raw(name, raw).view()); u = raw.u; H = 2 * (m["iris"][1] - m["chin"][1]); return {k: dict(mm=round(float(np.mean(v)) * u, 2), max_mm=round(float(np.max(v)) * u, 2), max_px=round(float(np.max(v) / t["scale"]), 1), max_pct=round(float(np.max(v) / H * 100), 2)) for k, v in F.errors(m, t).items()}


def retopo(V, T, marks, **k): from . import quad; return quad.retopo(V, T, marks, **k)


def head(V, T, marks, density="mid", **k):
    """目も口も無い頭（halo-body の頭）と目印（body の face_marks か marks.json）→ 顔のある全面四角の頭 blank.Head。首の輪は渡された点に一致する"""
    from . import blank; return blank.head(V, T, marks, density, **k)


def save(b, h, name, **k):
    """体（halo.body の Body）と head() の頭をつなぎ、眼球・まつ毛・眉・歯・舌・耳・頭の UV も入れた素体を assets/base/<name>/ に書く。
    project.json の character.base に名前を書くと使える。戻り値 (フォルダ, つないだ結果)"""
    from . import parts; return parts.save(b, h, name, **k)
