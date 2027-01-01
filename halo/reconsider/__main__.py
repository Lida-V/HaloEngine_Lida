"""python -m halo.reconsider 検査済みフォルダ --out 新規フォルダ"""
import argparse
import json
from .pipeline import run


def main():
    parser = argparse.ArgumentParser(description="採用した歩行の交差と変形を再検査")
    parser.add_argument("folder")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--plan",action="store_true",help="変更せず対象だけを確認")
    group.add_argument("--out",help="新しい出力先")
    parser.add_argument("--protect",nargs="+",type=int,default=[],help="変更しないコマ")
    parser.add_argument("--exclude",nargs="+",default=[],help="変更しない部品")
    parser.add_argument("--withdraw",nargs="+",choices=["wing","surface","inside"],default=[],
                        help="今回以降、この履歴で使わない補正")
    args = parser.parse_args()
    result = run(args.folder,args.out,protect=args.protect,exclude=args.exclude,withdraw=args.withdraw)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
