# Copyright (c) 2026 Lida
"""人物のポリゴンを、用途に合わせて下げる。形・見た目・計算に影響の無い所から順に下げ、影響が出る手前で止まる。

    python -m halo.slim projects/lida                                  今の数と、下げやすい順の内訳
    python -m halo.slim projects/lida --for ソロゲーム --out 新規フォルダ    下げて、前後の図・記録・設定（slim.json）を書く。作品は変えない

    … --push 1     目標に届かないとき、近くで見比べると分かる変化まで許して続ける
    … --only 固い 飾り    下げる段を絞る

用途：映像／ソロゲーム 寄り／ソロゲーム／複数人ゲーム／VRChat PC／VRChat PC 最高／VRChat スマホ（目標の数とずれの上限は guide.PURPOSE）
順番：固い（動いても形が変わらない物）→ 飾り（体や服に付いて曲がる細かい物）→ 髪 → 布（表と裏を一緒に）→ 表情（目・口・まゆ）→ 肌（揺れとへこみの計算に要る細かさは残す）

段ごとに測る物
  形    元の面とのずれ mm（用途の画面で 1 画素より小さい上限から始める）
  見た目  ふだんのシェーダーで 立ち・腕上げ・ひざ曲げ・前かがみの 12 枚（肌と表情は、7 つの表情も）を描き、色が変わった画素。原因の部品だけを、守りを強めてやり直す
  計算   体の太さ・足の接地の寸法が動かないこと、体の肌に決めた数を残すこと
作品に置いて、ふだんの人物にする（use.py）
    python -m halo.slim projects/lida --set 設定のslim.json    設定を作品へ入れ、軽くした面の控え slim.npz を作る。静止画・動画・ゲーム・GLB が軽い人物になる
    python -m halo.slim projects/lida --use 元                 元の人物に戻す（基本 で軽い人物へ）
設計値と元の人物は変わらない。元を直したら、変わった部品だけが次の組み立てで計算し直される"""
import argparse
import json
import shutil
from pathlib import Path
import numpy as np


def picture(r, out, views=("全身 前", "頭 斜め", "手", "全身 後ろ", "ひざを曲げる")):
    """前後の図：いちばん上が今、下へ、減らした段ごと"""
    from PIL import Image, ImageDraw
    from ..core.fonts import font
    V = [v for v in views if v in r["絵"][0][2]]; n = r["絵"][0][2][V[0]].shape[0]; im = Image.new("RGB", (len(V) * (n + 6), len(r["絵"]) * (n + 48)), (250, 250, 252)); d = ImageDraw.Draw(im)
    for j, (t, c, q) in enumerate(r["絵"]):
        d.text((12, j * (n + 48) + 6), f"{t}　{c:,} ポリゴン", font=font(30, True), fill=(60, 40, 50))
        for i, v in enumerate(V): im.paste(Image.fromarray(q[v].astype(np.uint8)), (i * (n + 6), j * (n + 48) + 48))
    im.save(out); return out


def tell(r):
    """人にもAIにも分かる、次の一手つきのまとめ"""
    from .guide import LEVELS, WHY
    L = [f"{r['用途']}：{r['前']:,} → {r['後']:,} ポリゴン"]; g = r["目標"]
    for t in dict.fromkeys(x["範囲"] for x in r["段"]):
        q = [x for x in r["段"] if x["範囲"] == t]; L.append(f"［{t} 範囲］{q[0]['前']:,} → {q[-1]['後']:,}")
        for x in q: L.append(f"・{x['段']}：{x['前'] - x['後']:,} 減った" + (f"（色が変わった画素 最大 {max(x['見た目'].values(), default=0):.2f}%：{max(x['見た目'], key=x['見た目'].get)}）" if x["見た目"] else ""))
    L.append("今の内訳：" + "・".join(f"{k} {v:,}" for k, v in r["今の内訳"].items()) + f"。体の肌（揺れとへこみの計算に使う）{r['体の肌']:,}")
    if g and r["後"] > g[1]:
        k = max(r["今の内訳"], key=r["今の内訳"].get); L.append(f"目標の上（{g[1]:,}）まで、あと {r['後'] - g[1]:,}。面を抜くだけでは、ここから先は見た目が変わる。いちばん多いのは {k}（{WHY[k]}）。細かい凹凸を絵へ移して、板から作り直すと下げられる")
        if len({x["範囲"] for x in r["段"]}) < len(LEVELS): L.append(f"見た目の変化を許すなら --push {len({x['範囲'] for x in r['段']})}")
    elif g: L.append(f"目標（{g[0]:,}〜{g[1]:,}）に入った")
    return "\n".join(L)


def main(argv=None):
    from . import guide, sort
    from .. import notes
    ap = argparse.ArgumentParser(prog="python -m halo.slim", description="人物のポリゴンを、用途に合わせて、影響の無い所から下げる"); ap.add_argument("project"); ap.add_argument("--for", dest="purpose", choices=list(guide.PURPOSE), help="用途"); ap.add_argument("--out", help="図・記録・設定を書く新しいフォルダ"); ap.add_argument("--set", dest="put", help="この slim.json を作品へ入れて、ふだんの人物にする"); ap.add_argument("--use", choices=("基本", "元"), help="ふだんの人物を、軽い版（基本）か、元に切り替える"); ap.add_argument("--only", nargs="*", choices=guide.STAGES, help="下げる段を絞る"); ap.add_argument("--push", type=int, default=0, choices=range(len(guide.LEVELS)), help="目標に届かないとき、見た目の変化をどこまで許すか（0 変わらない範囲、1 近くで見比べると分かる、2 ふつうに見ても分かる）"); a = ap.parse_args(argv)
    try:
        if a.out and Path(a.out).exists(): raise ValueError(f"{a.out} は既にあります。新しいフォルダ名にしてください")
        if a.use:
            from . import use
            use.switch(a.project, a.use); print(f"{a.project} のふだんの人物：{a.use}"); return 0
        s = notes.Scene(a.project); old = s.old()
        if old: print(f"注意：人物を組んだ後に変わったファイルがあります（{'・'.join(old[:5])}）。先に python -m halo notes {a.project} --build")
        if a.put:
            from . import use
            if old: raise ValueError("人物が今の設計より古いので、先に組み直してください")
            q = use.read(Path(a.put).parent) if Path(a.put).name == use.FILE else json.loads(Path(a.put).read_text("utf8")); f = Path(a.project) / use.FILE
            if f.is_file(): shutil.copy2(f, f.with_suffix(".json.bak"))
            f.write_text(json.dumps({"使う": "基本", "素体": use.name_of(s.base), **{k: v for k, v in q.items() if k not in ("使う", "素体")}}, ensure_ascii=False, indent=1) + "\n", "utf8"); r = use.bake(s.base, a.project); print(f"{r['前']:,} → {r['後']:,} ポリゴン。書いた物：{f}・{r['控え']}（{r['MB']}MB）"); return 0
        if not a.purpose:
            K = sort.kinds(s.base); t = sort.table(s.base, K); print(f"今 {guide.count(s.base):,} ポリゴン。下げやすい順："); [print(f"・{k} {v:,}：{guide.WHY[k]}（{'・'.join(sorted((n for n, q in K.items() if q[0] == k), key=lambda n: -len(s.base.parts[n].T))[:5])}）") for k, v in t.items() if v]; return 0
        r = guide.run(s, a.purpose, tuple(k for k in guide.STAGES if not a.only or k in a.only), push=a.push); print(tell(r))
        if a.out:
            o = Path(a.out); o.mkdir(parents=True); picture(r, o / "前後.png"); (o / "slim.json").write_text(json.dumps(r["設定"], ensure_ascii=False, indent=1) + "\n", "utf8"); (o / "記録.json").write_text(json.dumps({k: v for k, v in r.items() if k != "絵"}, ensure_ascii=False, indent=1) + "\n", "utf8"); print(f"書いた物：{o}（前後.png・slim.json・記録.json）")
        return 0
    except (ValueError, FileNotFoundError) as e: print(e); return 2
