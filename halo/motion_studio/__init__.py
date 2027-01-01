# Copyright (c) 2026 Lida
"""MP14。CLI と編集机で同じ設計・同じ計算を使う。"""
from pathlib import Path


def register(add):
    from . import bodies
    bodies.register(add)
    x = add("motion-studio", command, "モーション制作机。設計・試算・検査・比較", False)
    x.add_argument("project", nargs="?", help="作品フォルダまたは project.json")
    mode = x.add_mutually_exclusive_group()
    mode.add_argument("--gui", action="store_true", help="編集机を開く")
    mode.add_argument("--init", type=Path, help="設計のひな形を新規保存")
    mode.add_argument("--blind", nargs=2, type=Path, metavar=("A","B"), help="案名を伏せた会話・役の比較動画と回答票")
    mode.add_argument("--compare", nargs=2, type=Path, metavar=("A", "B"), help="保存済みの結果フォルダ")
    x.add_argument("--plan", type=Path, help="設計JSON")
    x.add_argument("--sample", type=Path, help="--blind に添える、同じ役の別の動作の結果")
    x.add_argument("--pace", choices=("standard","source"), help="日常の基準速度（新規設計の既定）または原速")
    x.add_argument("--surface", help="表面を局所補正する部品名。破綻検査と併用")
    x.add_argument("--pins", type=Path, help="区間ごとの表面追従を指定した JSON（pins 配列）")
    x.add_argument("--handoff", action="store_true", help="着地・支持点の切替・離地の前後で足滑りを補正")
    x.add_argument("--out", type=Path, help="結果の新規フォルダ")
    x.add_argument("--tools", nargs="+", choices=["body", "contact", "muscle", "audit", "visibility", "gait"],
                   help="計測項目を置き換える")
    x.add_argument("--edit", action="append", help="直接編集のJSON（ファイルか文字列）。設計の edits へ足す。同じ id は置き換え")
    x.add_argument("--drop", action="append", help="設計から外す編集の id")
    x.add_argument("--contacts", type=Path, help="触れてよい相手・部位・時間のJSON（{\"contacts\": [...]}）。--touch も有効になる")
    x.add_argument("--where", type=int, metavar="コマ", help="部位の位置と、支持・握り・保護の区間を読む")
    for flag, label in [("joints", "関節と支持の故障を原因から直して再検査"), ("pierce", "顔・体・服の貫通を追跡して補正（体型により数秒〜数分）"), ("touch", "道具・人・地面との接触を検査して補正"), ("settle", "支持足の高さを微調整して再検査"), ("video", "無音の確認動画"), ("glb", "人物GLBと再読込照合"), ("views", "主役の4方向と無地")]:
        x.add_argument("--"+flag, action="store_true", help=label)


def command(a):
    from .design import read, save, initial, check
    from .results import compare
    if (a.handoff or a.pins) and (a.compare or a.blind or not a.project):
        raise ValueError("支持点と区間補正には作品を指定してください")
    if a.pace and (a.compare or a.blind or not a.project):
        raise ValueError("--pace は作品を指定してください")
    if a.surface is not None and (a.compare or a.blind or not a.project):
        raise ValueError("--surface は作品を指定してください")
    if a.blind:
        from .blind import prepare
        if a.project or a.plan or a.tools or a.joints or a.pierce or a.touch or a.contacts or a.settle or a.video or a.glb or a.views or not a.out:
            raise ValueError("印象評価は --blind A B --out 新しいフォルダ を指定してください")
        return prepare(*a.blind,a.out,a.sample)
    if a.sample:
        raise ValueError("--sample は --blind と一緒に指定してください")
    if a.compare:
        if a.project or a.plan or a.tools or a.joints or a.pierce or a.touch or a.contacts or a.settle or a.video or a.glb or a.views:
            raise ValueError("比較は --compare A B と必要なら --out のみ指定します")
        result = compare(*a.compare)
        if a.out:
            save(a.out/"comparison.json", result)
        return result
    if not a.project:
        if a.init or a.plan or a.out or a.tools or a.joints or a.pierce or a.touch or a.contacts or a.settle or a.video or a.glb or a.views:
            raise ValueError("作品を指定してください")
        a.gui = True
    plan = read(a.plan) if a.plan else initial(a.project) if a.project else None
    if plan is not None:
        if a.pace:
            plan["pace"] = a.pace
        if a.surface is not None:
            plan["surface"] = a.surface
        if a.handoff:
            plan["handoff"] = True
        if a.pins:
            value = read(a.pins)
            if not isinstance(value,dict) or not isinstance(value.get("pins"),list):
                raise ValueError("--pins には pins 配列のある JSON を指定してください")
            plan["pins"] = value["pins"]
        if a.tools:
            plan["tools"] = a.tools
        if a.contacts:
            plan.update(contacts=read(a.contacts).get("contacts"), touch=True)
        for key in ("joints", "pierce", "touch", "settle", "video", "glb", "views"):
            if getattr(a,key):
                plan[key] = True
    if a.edit or a.drop or a.where is not None:
        if plan is None or a.gui:
            raise ValueError("直接編集は作品を指定し、--gui なしで使います")
        from .edits import command as edit
        return edit(a, plan)
    if a.gui:
        from .desk import open_desk
        return open_desk(a.project, plan, a.out)
    if a.init:
        check(a.project, plan)
        save(a.init, plan)
        return dict(plan=str(a.init))
    from .session import run
    import os,sys
    def progress(message):
        if os.environ.get("HALO_STUDIO_PROGRESS")=="1":
            print("MP14 "+message,file=sys.stderr,flush=True)
    return run(a.project, plan, a.out, progress)
