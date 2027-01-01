"""AI制作の入口。画面や対話セッションがなくても実行できる。"""
import json
from pathlib import Path


def _unique(pairs):
    """依頼と工程表で同じキーの後勝ちを防ぐ。"""
    data = {}
    for key,value in pairs:
        if key in data:
            raise ValueError("同じ指定が重複しています "+key)
        data[key] = value
    return data


def run(source, request, out=None, **kwargs):
    """CLIとPythonから同じ指示で計画・実行する。従来の操作名なしの入力も受け付ける。"""
    if kwargs.pop("ai",False):
        from . import dialogue
        return dialogue.run(source,request,out,**kwargs)
    if isinstance(request,dict) and "clarification" in request:
        from . import clarify
        if (set(request)!={"clarification","answer"} or kwargs.get("auto") or kwargs.get("whole_body")
                or any(kwargs.get(k) is not None for k in ("goal","max_trials","resume","direction","match_video"))):
            raise ValueError("質問への回答には元の質問と回答を一つずつ指定してください")
        return clarify.resume(source,request["clarification"],request["answer"],
                              out=out,preview=kwargs.get("plan_only",False))
    if kwargs.get("resume") is not None:
        path = Path(kwargs["resume"])
        stored = json.loads(path.read_bytes(),object_pairs_hook=_unique)
        if not isinstance(stored,dict):
            raise ValueError("再開には保存した工程表を指定してください")
        kind = stored.get("kind")
        if kind in ("scene","model.edit","world.edit","world.film") or "direct" in stored:
            if (request is not None or kwargs.get("auto") or kwargs.get("whole_body")
                    or any(kwargs.get(k) is not None for k in ("goal","max_trials","direction","match_video"))):
                raise ValueError("再開時は新規依頼・自動改善を併用できません")
            if kind=="world.film":
                from . import world_film
                return world_film.run(source,None,out,plan_only=kwargs.get("plan_only",False),resume=path)
            if kind=="world.edit":
                from . import world_edit
                return world_edit.run(source,None,out,plan_only=kwargs.get("plan_only",False),resume=path)
            if kind=="scene":
                from . import workflow
                return workflow.resume(source,path,out,kwargs.get("plan_only",False))
            from . import direct,routing
            chosen = direct.choice(stored.get("request") if kind=="model.edit" else stored["direct"])
            return routing.invoke(source,chosen,out,preview=kwargs.get("plan_only",False),resume=path)
    if isinstance(request,dict) and "operation" in request:
        from . import routing,direct
        if (kwargs.get("auto") or kwargs.get("whole_body") or any(
                kwargs.get(k) is not None for k in ("goal","max_trials","resume","direction","match_video"))):
            raise ValueError("操作名付きの依頼では自動改善や再開を同時に指定できません")
        return routing.invoke(source,direct.choice(request),out,preview=kwargs.get("plan_only",False))
    if (isinstance(request,str) and not kwargs.get("auto")
            and not kwargs.get("whole_body") and all(kwargs.get(k) is None
                for k in ("goal","max_trials","resume","direction","match_video"))):
        from .routing import identify,invoke,blocked_reason
        choice = identify(request,source)
        if choice:
            return invoke(source,choice,out,preview=kwargs.get("plan_only",False))
        # 複合指示が解けなかったとき、人物単体の解析で別の原因を返さない。
        if reason := blocked_reason(request):
            raise ValueError(reason)
    return _run(source, request, out, **kwargs)


def _run(source, request, out=None, **kwargs):
    if kwargs.get("direction") is not None:
        kwargs["whole_body"] = True
    auto = kwargs.pop("auto",False) or kwargs.get("match_video") is not None or kwargs.get("whole_body",False)
    if not auto and (kwargs.get("goal") is not None or kwargs.get("max_trials") is not None):
        raise ValueError("目標と試行数の指定には --auto または --repair が必要です")
    if str(source) == "new-actor":
        source = Path(__file__).resolve().parents[2]/"projects/production/character"
    source = Path(source)
    if source.is_dir():
        source /= "project.json"
    if source.name == "project.json":
        from .actor import run as execute
        kwargs["auto"] = auto
    else:
        if auto:
            raise ValueError("--auto は人物用です。小物は既定で反復します")
        kwargs.pop("goal",None)
        kwargs.pop("max_trials",None)
        from .execute import run as execute
    try:
        return execute(source,request,out,**kwargs)
    except (IndexError, TypeError, OverflowError, KeyError, AttributeError) as exc:
        raise ValueError("原本または依頼の形式を確認してください " + str(exc)) from exc


def command(a):
    revision = getattr(a,"ai_from",None)
    if revision is not None and (not revision.strip() or not (a.ai or a.ai_stdio)):
        raise ValueError("--ai-from は --ai または --ai-stdio と検査済みの出力先を指定してください")
    changes = getattr(a,"ai_updates",False)
    if changes and (not a.ai_stdio or a.plan):
        raise ValueError("--ai-updates は --ai-stdio と --out の実行用です")
    if getattr(a,"ai",False) or getattr(a,"ai_stdio",False):
        if (not a.source or not a.text or a.answer is not None or a.auto or a.repair or a.whole
                or a.catalog or a.framing or a.mesh_check or any(v is not None for v in
                (a.request,a.resume,a.find,a.direction,a.match,a.goal,a.max_trials,a.part))):
            raise ValueError("--ai は対象・依頼文と --plan または --out で指定してください")
        from .dialogue import stdio
        return run(a.source,a.text,a.out,ai=True,plan_only=a.plan,ask=stdio() if a.ai_stdio else None,
                   updates=stdio(updates=True) if changes else None,revision=revision)
    answer = getattr(a,"answer",None)
    if answer is not None and (not a.request or a.auto or a.repair or a.whole or a.match or a.resume or
                               a.catalog or a.find is not None or a.text is not None):
        raise ValueError("--answer は質問がある検索結果の --request と一緒に指定してください")
    if getattr(a,"mesh_check",False):
        if (not a.repair or not a.source or a.text or a.auto or a.request or a.resume or a.catalog or a.find is not None
                or a.whole or a.direction or a.match or a.goal or a.max_trials is not None or a.part or a.framing):
            raise ValueError("--mesh-check は検査済みの人物に --repair と一緒に指定してください")
        from .detail import run as check_mesh
        return check_mesh(a.source,a.out,plan_only=a.plan)
    if getattr(a,"direction",None) is not None:
        a.whole = True
    if a.whole:
        if a.match or a.goal or a.part or a.framing or a.catalog or a.find is not None:
            raise ValueError("--whole には見本・部分目標・検索を併用できません")
        if not a.repair:
            a.auto = True
    if a.match:
        if a.goal or a.part or a.framing or a.catalog or a.find is not None:
            raise ValueError("--match は見本の眼幅と頭の動き専用です")
        if not a.repair:
            a.auto = True
    if (a.goal or a.max_trials is not None) and not (a.auto or a.repair):
        raise ValueError("目標と試行数の指定には --auto または --repair が必要です")
    if a.max_trials is not None and a.max_trials<1:
        raise ValueError("試行数の上限は1以上の整数です")
    options = dict(goal=json.loads(Path(a.goal).read_bytes()) if a.goal else None,max_trials=a.max_trials)
    if a.goal and not isinstance(options["goal"],dict):
        raise ValueError("目標はJSONオブジェクトで指定してください")
    if a.auto and (a.repair or a.find is not None or a.catalog):
        raise ValueError("--auto は人物の制作時に指定してください")
    if a.repair:
        if not a.source or a.text or a.request or a.resume or a.catalog or a.find is not None:
            raise ValueError("--repair には検査済みの人物の出力先を一つ指定してください")
        if a.whole:
            from .whole import run as whole
            return whole(a.source,a.out,plan_only=a.plan,max_trials=a.max_trials,direction=a.direction)
        if a.match:
            from .match import run as match
            return match(a.source,a.out,a.match,plan_only=a.plan,max_trials=a.max_trials)
        from .refine import run as repair
        return repair(a.source,a.out,a.plan,a.part,a.framing,**options)
    if a.part is not None or a.framing:
        raise ValueError("--part と --framing は --repair と一緒に指定してください")
    if a.catalog or a.find is not None:
        if (a.catalog and (a.source or a.find is not None)) or any(v is not None for v in (a.text,a.request,a.resume,a.out)) or a.plan:
            raise ValueError("検索と制作は別々に指定してください")
        from .routing import search
        return search(a.registry,a.find,a.source)
    if not a.source or sum(x is not None for x in (a.text,a.request,a.resume))!=1:
        raise ValueError("設計JSONと、依頼文・--request・--resumeのいずれか一つが必要です")
    request = json.loads(Path(a.request).read_bytes(),object_pairs_hook=_unique) if a.request else a.text
    if answer is not None:
        if not isinstance(request,dict) or "clarification" not in request:
            raise ValueError("確認が必要な --find の検索結果がありません")
        request = {"clarification":request["clarification"],"answer":answer}
    if a.whole:
        options.update(whole_body=True,direction=a.direction)
    if a.match:
        options["match_video"] = a.match
    return run(a.source, request, a.out, plan_only=a.plan, resume=a.resume, auto=a.auto, **options)


def register(add, commands):
    cmd = add("produce",command,"AI制作。複数部品の一括編集、人物制作と動作編集、自然環境の編集から撮影までの連続実行、条件分岐と照明・複数の粒子・効果音付きの人物映像、ゲーム検査を別版で実行する",False)
    cmd.set_defaults(registry=commands)
    cmd.add_argument("source",nargs="?",help="新規の人物は new-actor、既存の作品フォルダ、project.json または小物の設計JSON")
    cmd.add_argument("text",nargs="?",help="例 幅だけ20cmにして。高さと色はそのまま")
    ai_modes = cmd.add_mutually_exclusive_group()
    cmd.add_argument("--ai-from",help="同じ原本の検査済み出力から、指定した条件だけを変更して別版を作る")
    cmd.add_argument("--ai-updates",action="store_true",help="--ai-stdio で実行前、人物の姿勢・揺れの計算後、環境の保存後、街の工程間にホストから変更・継続・中止を受け取る")
    ai_modes.add_argument("--ai-stdio",action="store_true",help="ホストの対話AIと標準入出力のJSON行で選択と照合を行う")
    ai_modes.add_argument("--ai",action="store_true",help="端末内の対話AIが対象・機能一覧・原文から引数を選択し、照合してから計画または実行")
    cmd.add_argument("--request",help="AIの直接指定JSON、または --answer と組み合わせる検索結果JSON")
    cmd.add_argument("--answer",help="--find が返した質問への回答。原本と依頼を照合し、その条件だけを補う")
    cmd.add_argument("--out",help="新規フォルダ")
    cmd.add_argument("--plan",action="store_true",help="工程を確認する。--out で再開用に保存")
    cmd.add_argument("--repair",action="store_true",help="人物の検査に応じて構図、関節、重み、局所的な表面補正を順に試す")
    cmd.add_argument("--direction",help="演出意図。PC内の画像言語モデルで試写を評価し全身を補正する")
    cmd.add_argument("--mesh-check",action="store_true",help="人物GLBの面を補正し、全コマの全身交差、肩の外幅、顔の見え方を再検査")
    cmd.add_argument("--whole",action="store_true",help="見本なしで全身の形状、髪、衣装、手足と重心を評価して別版を試す")
    cmd.add_argument("--match",metavar="MP4",help="同じ構図の見本動画に合わせ、目のメッシュと頭の回転を自動補正")
    cmd.add_argument("--auto",action="store_true",help="人物の制作から検査後の別案比較まで進める")
    cmd.add_argument("--goal",help="人物の数値目標JSON。省略すると全体の技術検査を目標にする")
    cmd.add_argument("--max-trials",type=int,help="補正試行数の上限。省略時は目標到達または停滞まで")
    cmd.add_argument("--framing",action="store_true",help="構図だけを再検査し画角を調整")
    cmd.add_argument("--part",help="補正する部品名。省略時は検査結果から選択")
    cmd.add_argument("--resume",help="plan.jsonを原本と照合。箱・人物・街の映像・音・ゲームの検査済み工程を再利用。環境編集と編集後の撮影は最初から再計算")
    cmd.add_argument("--catalog",action="store_true",help="対応操作と使用条件、直接指定の入力例")
    cmd.add_argument("--find",help="目的やコマンド名から候補と引数を検索。対象指定時は対応する制作計画も確認。実行しない")
