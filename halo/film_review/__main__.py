"""python -m halo.film_review 検査済みフォルダ --out 確認ページ"""
import argparse
import json
from pathlib import Path
from ..reconsider.history import read
from .build import prepare
from .decision import apply


def parser(prog=None):
    p = argparse.ArgumentParser(prog=prog,description="試写の確認ページ作成と回答の反映")
    p.add_argument("folder",type=Path,help="人物の制作元・検査済みの出力・演出確認のフォルダ")
    p.add_argument("--out",type=Path,help="新しい出力先")
    p.add_argument("--review",type=Path,help="回答に使った確認ページのフォルダ")
    p.add_argument("--answer",type=Path,help="画面で保存した回答JSON")
    p.add_argument("--run",action="store_true",help="回答で許可された再探索を実行")
    p.add_argument("--intent",help="試写で伝えたい演出。既存の人物制作結果またはAP11出力を評価")
    p.add_argument("--request",type=Path,help="作品から初稿も制作する場合の依頼JSON")
    p.add_argument("--improve",action="store_true",help="元を保持して演技の別案を自動比較")
    p.add_argument("--trials",type=int,help="別案の上限。省略時は1")
    p.add_argument("--cue",choices=["smile","greeting"],help="笑顔、または笑顔と連動する挨拶の別案を作る")
    p.add_argument("--contact",nargs=2,action="append",help="意図した接触の部品名を2つ指定")
    p.add_argument("--revise",help="確認済みの初稿に対する修正指示。例　笑顔で会釈して右手を振って")
    p.add_argument("--feedback",type=Path,help="演出確認ページで保存した再調整の回答")
    p.add_argument("--plan",action="store_true",help="再制作の計画だけを表示")
    p.add_argument("--resume-scores",action="store_true",help="未計測の画像だけ再評価する")
    return p


def main(argv=None):
    p = parser()
    a = p.parse_args(argv)
    if a.resume_scores:
        if (not a.out or a.intent is not None or a.revise is not None or a.feedback or a.request or a.plan
                or a.answer or a.review or a.cue or a.improve or a.contact or a.run or a.trials is not None):
            p.error("再評価には元の確認ページと --out だけを指定してください")
        from .resume import retry
        print(json.dumps(retry(a.folder,a.out),ensure_ascii=False,indent=2))
        return
    if a.revise is not None or a.feedback:
        if (a.revise is not None and a.feedback or a.request or a.improve or a.cue or a.answer
                or a.review or a.run or a.contact or a.trials is not None or not a.plan and not a.out):
            p.error("修正指示または再調整の回答を1つ指定し、--out または --plan を付けてください")
        from .revise import run
        reply = read(a.feedback) if a.feedback else None
        if a.feedback and not isinstance(reply,dict):
            p.error("回答はJSONオブジェクトで指定してください")
        result = run(a.folder,a.out.resolve() if a.out else None,note=a.revise,answer=reply,
                     preview=a.plan,intent=a.intent)
        print(json.dumps(result,ensure_ascii=False,indent=2))
        return
    if a.plan or not a.out:
        p.error("出力先を --out で指定してください。--plan は再制作用です")
    if a.intent is not None:
        if a.answer or a.review or a.run or (a.trials is not None and not a.improve):
            p.error("演出評価と既存の回答反映を分けてください。試行上限には --improve が必要です")
        from .direct import make
        result = make(a.folder.resolve(),a.out.resolve(),intent=a.intent,request=a.request,
                      allow=a.improve,budget=a.trials if a.trials is not None else 1,
                      cue=a.cue,declared=a.contact or ())
        print(json.dumps(result,ensure_ascii=False,indent=2))
        return
    if a.request or a.improve or a.cue or a.contact or a.trials is not None:
        p.error("演出評価には --intent が必要です")
    if a.answer and not a.review and not a.run:
        from .stage_page import respond
        print(json.dumps(respond(a.folder.resolve(),read(a.answer),a.out.resolve()),ensure_ascii=False,indent=2))
        return
    if bool(a.answer)!=bool(a.review) or (a.run and not a.answer):
        p.error("回答反映には --review と --answer の両方が必要です")
    src,out = a.folder.resolve(),a.out.resolve()
    if a.answer:
        result = apply(src,a.review.resolve(),read(a.answer),out,a.run)
    else:
        sheet = prepare(src,out)
        result = dict(page=str(out/"index.html"),counts=sheet["counts"],human=sheet["human"],
                      technical_ok=sheet["technical_ok"],recommendation=sheet["recommendation"])
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
