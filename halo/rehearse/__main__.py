# Copyright (c) 2026 Lida
import argparse
import json
import sys

from . import link, run
from .takes import MOVES


def main(argv=None):
    p = argparse.ArgumentParser("python -m halo.rehearse", description="直した形を動かして確かめ、直す所を返す"); p.add_argument("target", help="作品のフォルダか、物の設計（assets/models/*.json）"); p.add_argument("--stage", choices=list(link.STAGES), help="体の動き／服の動き。書かなければ、体の「OK」があれば服、無ければ体"); p.add_argument("--ok-body", metavar="言葉", help="体の動きを見た人の「OK」を残す（その人の言葉をそのまま書く）。これで服の動きへ進める"); p.add_argument("--all", action="store_true", help="変わった所だけでなく、全部を確かめる"); p.add_argument("--check", nargs="+", choices=link.ALL, help="検査を選ぶ"); p.add_argument("--motion", nargs="+", metavar="動き", help="動きを選ぶ"); p.add_argument("--build", action="store_true", help="設定が変わっていたら、人物を組み直してから確かめる")
    p.add_argument("--case", action="append", default=[], help="本番を変えずに、写しで案を試す：名前=ファイル:項目=値"); p.add_argument("--sheet", metavar="フォルダ", help="動きごとの全身の図（シェーダー付き・グレースケール・ワイヤーフレーム）と、見つけた所の寄り"); p.add_argument("--list", nargs="?", const="", metavar="図.png", help="限界の姿勢と全身の動きの一覧。図の名前を書くと、全部の姿を1枚に描く"); p.add_argument("--movie", action="store_true", help="--sheet と一緒に、全身の動画も作る"); p.add_argument("--ask", metavar="依頼.json", help="限界の姿勢で止めた人物を、確認画面で回して見てもらう（書き方は halo notes の --ask と同じ。pose に限界の姿勢の名前を書ける）"); p.add_argument("--workers", type=int, default=0); p.add_argument("--stuff", nargs="*", default=[], help="物の材質：部品=材質"); p.add_argument("--push", type=float, default=30., help="物の上の端を横から押す力 N"); p.add_argument("--json", action="store_true")
    from . import workflow
    workflow.options(p)
    a = p.parse_args(argv)
    if a.pose or a.focus or a.review:
        return workflow.main(a, p)

    from . import limits
    if bad := [m for m in a.motion or () if m not in MOVES and not limits.known(m)]: p.error(f"知らない動き {'・'.join(bad)}（使えるのは {'・'.join(MOVES)}。限界の姿勢は --list）")
    if a.list is not None:
        for k, L in (("姿勢", limits.poses()), ("動き", limits.moves())): print(f"■ {k}（{len(L)}）"); [print(f"　{n}　見る所：{limits.entry(n)['見る']}") for n in L]
        if a.list:
            from ..notes import Scene
            print("図：" + limits.picture(Scene(a.target), a.list, a.motion or None))
        return 0
    if a.target.endswith(".json"): r = run.thing(a.target, dict(x.split("=", 1) for x in a.stuff), a.push); print(json.dumps(r, ensure_ascii=False, indent=1) if a.json else f"{r['物']}　{r['重さkg']}kg　重心 {r['重心m']}\n" + run.table(r)); return 1 if any(q["state"] == run.BAD for q in r["found"]) else 0
    if a.ok_body:
        import time
        from ..notes import folder_of
        link.approve(folder_of(a.target), a.ok_body, time.strftime("%Y-%m-%d %H:%M")); print("体の動きの「OK」を残しました。次からは服の動きを確かめます"); return 0
    if a.ask:
        from .ask import run as show
        print(json.dumps(show(a.target, a.ask), ensure_ascii=False, indent=1)); return 0
    if a.case:
        R = run.cases(a.target, a.case, a.check, a.motion); K = list(dict.fromkeys(run.key(q) for r in R.values() for q in r["found"] if q["state"] != run.OK))
        for n, r in R.items(): print(f"■ {n}\n" + run.table(r))
        if len(R) > 1: print("■ 並べると"); [print("　" + k.replace("|", "　") + "　" + "　".join(f"{n} {next((q['value'] for q in r['found'] if run.key(q) == k), '-')}" for n, r in R.items())) for k in K[:40]]
        return 0
    r = run.person(a.target, a.check, a.motion, a.all, a.workers, a.build, a.sheet, stage=a.stage, movie=a.movie); print(json.dumps(r, ensure_ascii=False, indent=1, default=float) if a.json else run.table(r) + f"\n{r['秒']}秒"); return 1 if any(q["state"] == run.BAD for q in r["found"]) else 0


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr): s.reconfigure(encoding="utf-8")
    sys.exit(main())
