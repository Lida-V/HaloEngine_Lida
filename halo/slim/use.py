# Copyright (c) 2026 Lida
"""ふだん使う軽い人物と、元の人物の使い分け。

作品のフォルダに slim.json があると、静止画・動画・ゲーム・GLB は、組み上がった人物を slim.json のとおりに軽くして使う。
設計値（form.json・models/・hair.json など）と、組み上がった元の人物は変えない。
  slim.json  {"使う": "基本" か "元", "素体": 名前, "用途": …, "部品": {…}, "髪が変わったとき": {…}, "隠れた面": "外す"}   "使う" を省くと、部品があれば "基本"。素体の違う人物（同行者など）には掛けない
  slim.npz   軽くした面の控え。減らす計算のライブラリが無い端末でも、同じ面を使える
人物を別の作品から呼ぶ作品（character.from）は、自分のフォルダに {"使う": "元"} だけの slim.json を置くと、その作品だけ元の人物になる。"""
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from . import cut, guide
ROOT = Path(__file__).resolve().parents[2]
FILE, FACES = "slim.json", "slim.npz"
KINDS = ("基本", "元")
WORDS = {"使う", "素体", "用途", "部品", "髪が変わったとき", guide.HIDDEN, guide.CLOSER, guide.FINGERS, guide.SWING}
NEAR = 5e-5         # m。控えを取った時と、見本の点がこれより離れていたら、形が変わったとみなす


def read(folder):
    """1つの作品の slim.json（無ければ None）"""
    f = Path(folder) / FILE
    if not f.is_file(): return None
    try: q = json.loads(f.read_text("utf-8-sig"))
    except json.JSONDecodeError as e: raise ValueError(f"{f} を読めません：{e}") from e
    if not isinstance(q, dict) or set(q) - WORDS: raise ValueError(f"{f} に書けるのは {'・'.join(sorted(WORDS))} だけです")
    if q.get("使う", "基本") not in KINDS: raise ValueError(f"{f} の「使う」は {'・'.join(KINDS)} のどちらかで書いてください")
    return q


def plan(folder, home=None):
    """→ (軽くする設定か None, どちらを使うか)。設定は人物のある作品（home）の物だけを使い、呼ぶ側の作品は「使う」だけを決められる"""
    folder, home = Path(folder), Path(home or folder); q = read(home) or {}; spec = q if "部品" in q else None; call = (read(folder) or {}) if folder.resolve() != home.resolve() else {}
    return spec, (call.get("使う") or q.get("使う", "基本")) if spec else "元"


def tied(folder):
    """着脱を使う作品か。着脱の撮り置きは元の人物の点で計算してあるので、軽い人物では再生できない（docs/着脱.md）"""
    d = Path(folder)
    if (d / "play.dress.json").is_file(): return True
    try: q = json.loads((d / "project.json").read_text("utf-8-sig"))
    except (OSError, ValueError): return False
    rows = [*((q.get("movie") or {}).get("shots") or []), *(q.get("stills") or [])] if isinstance(q, dict) else []
    return any(isinstance(x, dict) and ("dress" in x or isinstance(x.get("motion"), dict) and x["motion"].get("type") == "dressing") for x in rows)


def name_of(b): return (getattr(b, "info", None) or {}).get("name")


def mark(p):
    """部品の形の印。面の並びと材質、見本の点の位置"""
    n = len(p.V); h = hashlib.sha256(np.asarray(p.T, np.int32).tobytes()); h.update(np.asarray(p.mat, np.int32).tobytes())
    return h.hexdigest()[:16], np.asarray(p.V, np.float32)[np.linspace(0, n - 1, min(n, 200)).astype(int)]


def rule(spec): return hashlib.sha256(json.dumps([spec["部品"], spec.get("髪が変わったとき"), spec.get(guide.HIDDEN), spec.get(guide.CLOSER), *(spec[w] for w in (guide.FINGERS, guide.SWING) if w in spec)], sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def keep(at, b, spec, got):
    """軽くした面を作品へ控える。b は軽くする前の人物、got は {部品: (面, 材質)}"""
    o = {"決まり": np.array(rule(spec)), "名前": np.array(list(got))}
    for i, (n, (T, m)) in enumerate(got.items()): a, v = mark(b.parts[n]); o |= {f"{i}_T": np.asarray(T, np.int32), f"{i}_m": np.asarray(m, np.int16), f"{i}_a": np.array(a), f"{i}_v": v}
    f = Path(at) / FACES; t = f.with_suffix(f".{os.getpid()}.tmp")
    with open(t, "wb") as h: np.savez_compressed(h, **o)
    os.replace(t, f); return f


def kept(at, b, spec):
    """作品の控えのうち、今の形に使える物 → {部品: (面, 材質)}"""
    try:
        with np.load(Path(at) / FACES) as z:
            if str(z["決まり"]) != rule(spec): return {}
            out = {}
            for i, n in enumerate(z["名前"].tolist()):
                if n not in b.parts: continue
                a, v = mark(b.parts[n]); w = z[f"{i}_v"]
                if a == str(z[f"{i}_a"]) and v.shape == w.shape and np.abs(v - w).max() < NEAR: out[n] = z[f"{i}_T"].astype(np.int64), z[f"{i}_m"].astype(np.asarray(b.parts[n].mat).dtype)
            return out
    except (OSError, KeyError, ValueError): return {}


def basic(b, folder, home=None, detail=None):
    """人物を、作品の決まりに合わせて軽くする（その場で変える）→ 記録。detail は "元"・"基本"・None（作品の決まり）"""
    if detail not in (None, *KINDS): raise ValueError(f"detail は {'・'.join(KINDS)} のどちらかで書いてください")
    at = Path(home or folder); spec, use = plan(folder, at); why = None
    if spec and spec.get("素体", name_of(b)) != name_of(b): spec, use = None, "元"      # 同じ作品の、別の素体の人物
    told = Path(folder).resolve() != at.resolve() and "使う" in (read(folder) or {})
    if spec and detail is None and use == "基本" and not told and tied(folder): use, why = "元", "着脱の撮り置きは、元の人物で計算してある"
    use = detail or use; r = dict(使った="元", 前=guide.count(b), 後=guide.count(b))
    if spec is None and use == "基本": raise ValueError("この作品には、軽い版の設定がありません。python -m halo.slim <作品> --for 用途 で作ってください")
    if use == "元": return r | ({"理由": why} if why else {})
    spec = {**spec, "部品": {n: v for n, v in spec["部品"].items() if n in b.parts}}; full = read(at); got = kept(at, b, full); want = {n: v for n, v in spec["部品"].items() if n not in got and v != guide.ONE and (v[0] if isinstance(v, (list, tuple)) else v)}; lack, new = [], {}
    if want:      # 形が変わった部品（髪型・服など）だけを計算し直す
        try: new = guide.faces(b, {**spec, "部品": want, **{w: {n: v for n, v in (spec.get(w) or {}).items() if n in want} for w in (guide.CLOSER, guide.FINGERS, guide.SWING)}}, ROOT / "work/cache/slim")
        except ValueError as e:
            from ..geo import SETUP
            if str(e) != SETUP: raise
            lack = list(want); r["理由"] = f"{'・'.join(lack)} は元の細かさのまま。減らす計算の{SETUP}"
    slim = getattr(b, "slim", {}) if want else {}
    guide.put(b, {**got, **new}); guide.ones(b, spec["部品"]); b.slim = slim      # 計算し直した部品の写し（照れの赤みなど）は、控えでなく新しい面を使う
    r.update(使った="基本", 後=guide.count(b), 控え=len(got), 計算=[n for n in want if n not in lack], そのまま=lack); return r


def bake(b, folder):
    """今の人物（軽くする前）から、作品の slim.npz を作る → 記録"""
    spec = read(folder)
    if not spec or "部品" not in spec: raise ValueError(f"{folder} の slim.json に「部品」がありません")
    was = {n: (np.asarray(p.T), np.asarray(p.mat)) for n, p in b.parts.items()}; a = guide.count(b); got = guide.faces(b, spec)
    f = keep(folder, b, spec, got); return dict(控え=str(f), 素体=name_of(b), MB=round(f.stat().st_size / 1e6, 2), 前=a, 後=a + sum(len(got[n][0]) - len(was[n][0]) for n in got) - sum(len(was[n][0]) - len(cut.stacked(b.parts[n])[0]) for n, v in spec["部品"].items() if v == guide.ONE and n in b.parts and cut.stacked(b.parts[n])))


def switch(folder, use):
    """作品のふだんの人物を「基本」か「元」に切り替える"""
    if use not in KINDS: raise ValueError(f"使えるのは {'・'.join(KINDS)} です")
    q = read(folder)
    if use == "基本" and not (q and "部品" in q): raise ValueError("この作品には、軽い版の設定がありません")
    f = Path(folder) / FILE; t = f.with_suffix(".tmp"); t.write_text(json.dumps({"使う": use, **{k: v for k, v in (q or {}).items() if k != "使う"}}, ensure_ascii=False, indent=1) + "\n", "utf8"); os.replace(t, f)
