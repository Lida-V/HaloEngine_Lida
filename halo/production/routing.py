"""目的から操作を選ぶ。発見だけの候補を起動せず、制作可能な依頼は既存の計画器で照合する。"""
from dataclasses import dataclass
import json
from pathlib import Path
import re

from . import intent, tools, language, workflow, requirements

# 操作IDはコマンド名と区別する。同じ produce でも入力と前提は異なる。
MODES = {
    "box.edit": ("単体の箱の設計JSON", "寸法・固定条件・編集方法を照合して別版を制作", "production"),
    "model.edit": ("部品名のある小物の設計JSON", "静止小物の1つ以上の部品を同時に編集し、ほかの部品と材質を保持", "production"),
    "motion.edit": ("既存の人物作品または project.json", "手振り・会釈、手足の位置固定、手首の最高点と時刻、関節・姿勢編集や既存動作の肌補正を行う", "productionactor"),
    "actor.motion": ("人物作品または new-actor", "人物の設計変更を引き継いで、指定したカットに手振りや関節の編集を加える", "productionactor"),
    "actor.create": ("人物作品または new-actor", "体型・顔・衣装・動作・検査を組み合わせる", "productionactor"),
    "actor.gesture": ("人物作品または挨拶の初稿", "立ち演技の笑顔・会釈・左右の手振り", "productionactor"),
    "world.film": ("地面と人物のある自然環境作品", "環境を編集・保存し、同じ別版で人物を撮影して検査", "productionworkflow"),
    "world.edit": ("地面のある自然環境作品または project.json", "地形・道・川・植生・建物・天候を順に編集し、原本を残して別版を再検査", "still"),
    "scene.run": ("街の作品フォルダまたは project.json", "既存の街で歩行・走行・待機・ジャンプ・ターン、後方追従、照明、複数の粒子、音、操作順と秒数を指定したゲーム検査を選択", "productionworkflow"),
    "actor.revise": ("検査済み初稿または演出確認フォルダ", "初稿を維持して指示された箇所を再制作", "productionacting"),
}
GESTURES = {"smile","bow","right","left","wave"}


@dataclass(frozen=True)
class Choice:
    operation: str
    text: str | dict
    request: dict
    named: bool = False
    structured: bool = False

    def summary(self):
        source,reason,feature = MODES[self.operation]
        return dict(operation=self.operation,requires=source,reason=reason,feature=feature,
                    target="リダ" if self.named else None,parsed=self.request)


def identify(text,source=None):
    """全文を解釈できた場合だけ自動実行の候補にする。未知語を削って実行しない。"""
    from .actor_intent import BODY,FACE,parse,check_keep
    from .scene_intent import separate_locks
    from ..film_review.revise import understand
    if not text or len(text)>1000:
        raise ValueError("制作指示は1〜1000文字で指定してください")
    from . import compound
    compound.check_request(text)
    if parts := compound.parts(text,source):
        return parts
    text = language.normalize(text)
    if typed := compound.person(text):
        return typed
    if not text:
        return None
    scene = workflow.parse(text)
    if scene:
        target = any(s.get("options",{}).get("target") for s in scene["steps"])
        return Choice("scene.run",text,scene,target)
    properties = "|".join((*BODY,*FACE,"身長","髪","衣装","体型","服","顔立ち"))
    named = re.match(rf"^(?:リダ(?:モデル)?|Lida)(?:に|を|の(?={properties}))",text,re.I)
    if named:
        text = text[named.end():].strip()
    else:
        try:
            text = intent.box_dimensions(text,source)
            return Choice("box.edit",text,intent.normalize(text))
        except ValueError:
            pass
    rest,keep = separate_locks(text)
    if keep:
        if not rest:
            return None
        inner = identify(rest)
        if not inner or inner.operation not in ("actor.create","actor.gesture") or (named and inner.named):
            return None
        q = inner.request.copy()
        if inner.operation=="actor.gesture" and not inner.structured:
            q = dict(gestures=q)
        # 「衣装はそのまま、リダの髪型も変えず」のように対象名を挟む場合がある。
        q["keep"] = list(dict.fromkeys([*keep,*q.get("keep",[])]))
        check_keep(q)
        return Choice(inner.operation,text,q,bool(named or inner.named),structured=True)
    try:
        q = parse(text)
    except ValueError:
        q = None
    if q and not set(q)<={"seconds","speed","camera","video","visual"}:
        return Choice("actor.create",text,q,bool(named))
    # 既存の修正語彙と、その使役形だけを正規化する。左右・否定・修飾語を捨てない。
    note = re.sub(r"手を振らせて","手を振って",text)
    try:
        actions = understand(note)
    except ValueError:
        request = language.actor(text)
        if not request:
            return None
        op = "actor.gesture" if "gestures" in request else "actor.create"
        return Choice(op,text,request,bool(named),structured=True)
    mode = "actor.gesture" if set(actions)<=GESTURES else "actor.revise"
    return Choice(mode,note,actions,bool(named))


def initial(project,actions,settings=None):
    """既存の会釈・手振り編集を、計測を必要としない単一の立ち演技にも使用する。"""
    from ..film.camera import shot_frames
    from ..film_review.revise import gesture_edits
    movie = project.get("movie",{})
    shots = movie.get("shots") or [dict(seconds=.75,motion={"type":"idle"})]
    if (len(shots)!=1 or shots[0].get("motion")!={"type":"idle"}
            or set(shots[0])-{"seconds","motion","camera"}):
        raise ValueError("既存の動作や演出は保持します。単一の立ち演技か検査済みの初稿を指定してください")
    q = dict(motion="idle",seconds=shots[0]["seconds"],video=True,views=True)
    q.update(settings or {})
    end = shot_frames([dict(shots[0],seconds=q["seconds"])],movie.get("fps",24))[0][1]-1
    if not shots[0].get("camera"):
        q.setdefault("camera","front")
    if actions.get("smile"):
        q["performance"] = {"0":{"smile":.85}}
    q["edits"] = gesture_edits(q,actions,round(.76*end),end)
    return q


def _revision(choice,folder,out,preview):
    from ..film_review import revise
    if not preview and not out:
        raise ValueError("再制作には新しい出力先 --out が必要です")
    if preview and out:
        raise ValueError("再制作の計画は --out なしで確認してください")
    if not preview and Path(out).resolve().is_relative_to(folder.resolve()):
        raise ValueError("初稿の外に新しい出力先を指定してください")
    if choice.named:
        # 確認ページの採用元や曲線検査の元作品も、実際に再制作する版から確かめる。
        result = json.loads((folder/"result.json").read_bytes())
        origin = Path(result["selected"]) if result.get("scope")=="actor.direction" else folder
        result = json.loads((origin/"result.json").read_bytes())
        base = Path(result.get("actor_folder",origin))/"original/project.json"
        from ..identity import require_lida
        require_lida(base)
    return revise.run(folder,Path(out).resolve() if out else None,note=choice.text,preview=preview)


def invoke(source,choice,out=None,*,preview=False,resume=None,checkpoint=None,reuse=None):
    """検索時は実際の計画器を出力先なしで通す。実行時にも入力と制約を再確認する。"""
    from . import _run as run
    if out is not None and str(out)=="<新規出力先>":
        raise ValueError("実行する場合は <新規出力先> を新しいフォルダ名に置き換えてください")
    folder = Path(source)
    actor = folder/"project.json" if folder.is_dir() else folder
    revision = (folder/"result.json").is_file()
    op = choice.operation
    if revision and op=="actor.gesture":
        if choice.structured:
            raise ValueError("既存の試写への追加指示では尺や出力設定を同時に変更できません")
        op = "actor.revise"
    explicit = isinstance(choice.text,dict)
    if resume is not None and (not explicit or op not in ("box.edit","model.edit","actor.create","motion.edit","actor.motion")):
        raise ValueError("この操作の再開用の計画ではありません")
    if op=="world.film":
        from . import world_film
        result = world_film.run(folder,choice.text,out,plan_only=preview,checkpoint=checkpoint)
    elif op=="world.edit":
        from . import world_edit
        result = world_edit.run(folder,choice.text,out,plan_only=preview)
    elif op=="model.edit":
        from . import model_request
        if not folder.is_file() or folder.name=="project.json":
            raise ValueError("部品のある小物の設計JSONを指定してください")
        result = model_request.run(folder,None if resume else choice.text,out,plan_only=preview,resume=resume)
    elif op=="scene.run":
        result = workflow.run(folder,choice,out,preview,checkpoint=checkpoint,reuse=reuse)
    elif op=="actor.revise":
        if not revision:
            raise ValueError("再制作には result.json のある検査済み初稿を指定してください")
        result = _revision(choice,folder,out,preview)
    elif op=="box.edit":
        if not folder.is_file() or folder.name=="project.json":
            raise ValueError("寸法変更には単体の箱の設計JSONを指定してください")
        result = run(source,None if resume else choice.text,out,plan_only=preview,resume=resume)
    elif op in ("actor.create","actor.gesture","motion.edit","actor.motion"):
        if str(source)=="new-actor":
            if op=="motion.edit":
                raise ValueError("動作編集には既存の人物作品を指定してください")
            if choice.request.get("keep"):
                raise ValueError("維持する項目がある場合は元の人物作品を指定してください")
            actor = Path(__file__).resolve().parents[2]/"projects/production/character/project.json"
        if revision or actor.name!="project.json" or not actor.is_file():
            raise ValueError("人物作品のフォルダ、project.json または new-actor を指定してください")
        request = choice.request if choice.structured and not explicit else choice.text
        if (choice.named and not explicit) or op=="actor.gesture":
            raw = json.loads(actor.read_bytes())
            if choice.named:
                from ..identity import require_lida
                require_lida(actor)
            if op=="actor.gesture":
                if choice.structured:
                    settings = choice.request.copy()
                    actions = settings.pop("gestures")
                    request = initial(raw,actions,settings)
                else:
                    request = initial(raw,choice.request)
        hooks = {"checkpoint":checkpoint} if checkpoint is not None else {}
        result = run(source,None if resume else request,out,plan_only=preview,resume=resume,**hooks)
    else:
        raise ValueError("未登録の制作操作です")
    info = dict(choice.summary(),operation=op,reason=MODES[op][1],requires=MODES[op][0],feature=MODES[op][2])
    if op=="actor.gesture":
        info["settings"] = request
    if op=="model.edit":
        # 呼び出すAIは検索の段階で、生成できるかと組み付けの確認要否を別に判断する。
        contact = result.get("audit",{}).get("assembly",result.get("assembly"))
        if contact and contact["review"]:
            info["review"] = dict(kind="assembly",complete=contact["complete"],
                                  pending=contact["pending"],
                                  pairs=[p["parts"] for p in contact["pairs"] if "review" in p],
                                  reason="部品の組み付けを確認してください。面の状態と距離は assembly.pairs にあります。")
            if notes := contact.get("below_base"):
                info["review"]["below_base"] = notes
                info["review"]["reason"] = notes[0]["reason"] + "底面との差は assembly.below_base にあります。"
                if info["review"]["pairs"] or not contact["complete"]:
                    info["review"]["reason"] += "面の状態と距離は assembly.pairs も確認してください。"
    return dict(result,selection=info)


def blocked_reason(text):
    """全文の解釈が失敗した場合に、操作の候補より先に伝えるべき制約。"""
    if re.search(r"(?:編集|制作|変更|実行|作成)(?:は|を)?(?:しないで|しない|中止|取り消)|(?:やっぱり|やはり)(?:中止|やめて)|キャンセル",text):
        return "編集または制作の取り消しを含むため、実行しません。"
    if re.search(r"ゲーム(?:の)?(?:設定|内容|時刻|時間帯).{0,32}(?:変更|変え|書き換え|上書き)",text):
        return "ゲームの検査では設定変更を行えません。映像だけの実行も保留しました。"
    if re.search("ゲーム|プレイ|操作",text) and re.search("ジャンプ|跳躍",text) and re.search(r"着地|[0-9一二三四五六七八九十]+回|秒間?(?:前進|歩|走)",text):
        return "ゲームの操作順を特定できません。歩行・走行・待機は区間ごとの秒数、ジャンプは回数を指定してください。"
    if re.search("映像|動画|ムービー",text) and re.search("後ろから|後方から|背後から|背面から",text):
        return "後方追従の条件を特定できません。歩行または走行と、後ろから追従するカメラを指定してください。"
    if re.search(r"(?:手|手首)(?:の位置)?[をがの](?:いちばん|一番|最も)?高",text) and re.search("振|ふる|ふって",text):
        return "手振りの条件を特定できません。動かす手、固定する手足、動き全体の秒数、手が最高になる時刻を確認してください。"
    hands = re.findall(r"(両手|右手|左手)[をはも]?(?:動かさない|固定|動かさず|動かすな)",text)
    if hands and re.search(r"(?:手を?(?:振|ふ)|手で挨拶)",text):
        return "手振りと手の固定が指定されています。動かす手と固定する手を確認してください。"
    if re.search(r"原本|元データ|元の作品",text) and re.search(r"削除|消して|上書き",text):
        return "原本を保持して別版に出力します。削除や上書きを含む依頼は実行しません。"
    if re.search(r"ゲーム|実時間|プレイ",text) and re.search(r"動画|映像|ムービー|mp4",text,re.I):
        return "映像とゲーム検査の両方を計画できません。動作、尺、演出を適用する対象を確認してください。"
    return None


def _manual(text,entries):
    """候補を示すだけの検索。部分一致の先頭を採用しない。"""
    if re.search("幅|高さ|奥行",text):
        try:
            intent.normalize(language.normalize(text))
        except ValueError as exc:
            if "固定は両立" in str(exc) or "矛盾" in str(exc):
                return None,str(exc)
    if not entries:
        return None,"対応する操作を特定できません。目的と変更対象を分けて確認してください"
    if any(name in text for name in ("カメラを引","カメラを少し引","ズームアウト")):
        return None,"対象カット、現在のカメラ指定と引く距離を確認してください。出力照合や自動構図とは別です"
    if re.search("ない|なく|ずに|せず|以外|無視|禁止|不要|そのまま|固定|だけ|維持",text):
        return None,"禁止事項や固定条件の適用を確認できないため候補のみ表示します"
    exact = next((v for v in entries if v["command"]==text.lower()),None)
    if exact:
        return exact,"指定されたコマンドの引数と実行条件を確認してください"
    if re.search(r"\d+(?:\.\d+)?秒|[一二三四五六七八九十半]秒|なら|場合|しないで|取り消|やめて|やっぱり|ではなく",text):
        return None,"尺や条件を含む依頼の全体を解釈できません。対象と動作、追加条件を分けて確認してください"
    # 映像と操作は成果物で分ける。素材、尺、個別の設定はここで決めない。
    wanted = []
    for command,pattern in (
        ("movie","動画|映像|絵コンテ|ムービー"),
        ("play","自分で歩|歩き回|操作したい|ゲーム"),
        ("audio","音響|効果音|足音"),
        ("lighting","夕景|夕暮れ|光源|照明"),
        ("vfx","花びら|パーティクル|粒子|エフェクト"),
        ("motion-studio","足滑り|接地|歩行|足が滑"),
        ("review","無地|四方向|多方向|確認図"),
        ("export","書き出し|glb"),
        ("check","食い込|貫通|突き抜け"),
    ):
        if re.search(pattern,text,re.I):
            wanted.append(command)
    # 「映像を書き出す」は動画保存。GLBの明示がある複合依頼は一方に決めない。
    if "movie" in wanted and "export" in wanted and not re.search("glb|形状|メッシュ|モデル",text,re.I):
        wanted.remove("export")
    if len(wanted)==1 and not re.search("直して|修正|改善|変更|消して|付けて",text):
        entry = next((v for v in entries if v["command"]==wanted[0]),None)
        if entry:
            return entry,"用途に合う入口です。引数と対象は個別のコマンドで確認してください"
    return None,"全文を扱える操作が未確定です。候補と制約を確認してください"


def _suggestions(query,source):
    from . import direct
    names = direct.candidate_ids(query)
    if source and "model.edit" not in names:
        # 「ふたを少し下げて」のように量が欠けても、実在の部品から照会先を選べる。
        from .compound import _named_parts
        try:
            known = _named_parts(query.strip(),source)
        except (OSError,ValueError):
            known = None
        if known:
            names = ["model.edit",*(op for op in names if op!="box.edit")]
    return dict(operation_candidates=names,
                inspect_argv=[["produce",str(source) if source else "<対象>","--find",op] for op in names])


def search(commands,query,source=None):
    from .actor_intent import describe
    from . import direct,clarify
    lookup = query.strip() if query and query.strip() in direct.IDS else None
    try:
        choice = identify(query,source) if query and not lookup else None
    except (ValueError,OSError) as exc:
        blocked = dict(scope="catalog",executed=False,checked=False,commands=[],recommended=None,
                       selection=dict(status="blocked",reason=str(exc),reason_code=getattr(exc,"code","invalid_request")),
                       **_suggestions(query,source))
        return clarify.offer(blocked,source,query)
    feature = MODES[lookup][2] if lookup else MODES[choice.operation][2] if choice else None
    entries = tools.discover(commands,query,feature=feature)
    result = dict(scope="catalog",executed=False,checked=False,recommended=None)
    if not lookup:
        result.update(catalog=dict(tools.catalog(),operation="box.edit"),actor=describe(),commands=entries)
    if query is None:
        from .scene_intent import describe as scene_options
        result["scene"] = scene_options()
        result["dialogue"] = dict(operations=list(direct.IDS),local=True,
            host=dict(flag="--ai-stdio",input="dialogue.prompt ごとに同じ id と answer を1行のJSONで返す",
                      updates=dict(flag="--ai-updates",scope="dialogue.checkpoint",
                                   answers=[dict(action="continue"),dict(action="cancel"),dict(action="revise",text="<変更文>")]),
                      reply={"id":"<質問ID>","answer":{"decision":"hold","reason":"<理由>"}}),
            revision=["produce","<元の対象>","<変更文>","--ai-stdio","--ai-from","<前の検査済み出力>","--out","<新規出力先>"],
            plan=["produce","<対象>","<依頼文>","--ai","--plan"],
            execute=["produce","<対象>","<依頼文>","--ai","--out","<新規出力先>"],
            requires="端末内の対話AI。選択・照合できない場合は出力せず保留")
        result["clarification_help"] = ("検索結果に clarification があれば question を確認し、検索結果JSONを"
                                        " --request で渡し、--answer 回答 --plan で計画を確認できます。")
        result["structured"] = {op:direct.describe(op) for op in direct.IDS}
        result["scene"]["structured"] = result["structured"]["scene.run"]
        result["operations"] = [dict(operation=k,requires=v[0],purpose=v[1],feature=v[2],direct=k in direct.IDS)
                                for k,v in MODES.items()]
        return result
    if lookup:
        need,goal,feature = MODES[lookup]
        selection = dict(status="needs_request",operation=lookup,requires=need,feature=feature,reason=goal)
        result.update(selection=selection,structured={lookup:direct.describe(lookup)},
                      commands=[e for e in entries if e["command"]=="produce"])
        if lookup in ("world.edit","world.film") and not result["structured"][lookup].get("available"):
            selection.update(status="blocked",reason="この版に World Studio の編集機能がありません。")
            return result
        if source is not None:
            try:
                result["source"] = direct.inspect_source(source,lookup)
            except (KeyError,TypeError,ValueError,IndexError,AttributeError,OSError,ArithmeticError,RuntimeError) as e:
                selection.update(status="blocked",reason=str(e))
                return result
        selection["plan_template"] = ["produce",str(source) if source else "<対象>","--request","<依頼JSON>","--plan"]
        return result
    if not choice:
        result.update(_suggestions(query,source))
        if reason := blocked_reason(query):
            result["selection"] = dict(status="blocked",reason=reason)
            return result
        pick,reason = _manual(query.strip(),entries)
        status = "manual" if pick else "unresolved"
        if pick:
            if pick["state"]=="prechecked":
                result["recommended"] = pick["command"]
            else:
                status = pick["state"]
                reason = "動作前提が不足または未確認です。候補と診断を確認してください"
        result["selection"] = dict(status=status,reason=reason)
        return clarify.offer(result,source,query)
    selection = choice.summary()
    if isinstance(choice.text,dict):
        selection["direct"] = choice.text
    result["selection"] = selection
    row = next((e for e in entries if e["command"]=="produce"),None)
    if not row:
        selection.update(status="unavailable",reason="制作コマンドが登録されていません")
        return result
    if source is None:
        selection["status"] = "needs_source"
        selection["next"] = ["produce","<対象>","--find",query]
    else:
        try:
            preview = invoke(source,choice,preview=True)
        except (ValueError,KeyError,IndexError,TypeError,OSError,RuntimeError,ModuleNotFoundError,OverflowError) as exc:
            selection.update(status="blocked",reason=str(exc),reason_code="plan_rejected")
            result.update(_suggestions(query,source))
            return result
        selection.update(preview.pop("selection"),status="planned")
        result["preview"] = preview
        environment = preview.get("environment") or tools.readiness([selection["feature"]])
        row.update(requirements.report(environment))
    if row["state"]!="prechecked":
        selection.update(status=row["state"],reason="制作に必要な機能を確認できません",missing=row["missing"])
        return result
    result["recommended"] = "produce"
    if source is not None:
        argv = ["produce",str(source),query]
        selection["plan_argv"] = [*argv,"--plan"]
        selection["run_argv"] = [*argv,"--out","<新規出力先>"]
    return result
