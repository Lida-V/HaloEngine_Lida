"""確認ページの指示から保護範囲を維持して別案を作る。明示した語彙の範囲だけ実行。"""
import re
import sys
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from . import direct,performance,stage_page
from ..core.replay import Replay
from ..production.execute import save
from ..reconsider.history import read,digest


def understand(note):
    if not isinstance(note,str) or not 1<=len(note.strip())<=300:
        raise ValueError("修正指示は1〜300文字で指定してください")
    # 未知の依頼を読み飛ばして一部だけ実行しない。
    text = re.sub(r"[\s、。,.！!・]+","",note)
    actions = {}
    def take(pattern,key):
        nonlocal text
        if re.search(pattern,text):
            actions[key] = True
            text = re.sub(pattern,"",text)
    take("(?:(?:挨拶|演技|笑顔)の(?:出だし|始まり)|(?:挨拶|演技)の?開始時の表情と全身の連動)(?:を(?:自然に|滑らかに|なめらかに))?","opening")
    take("笑顔(?:は|を)(?:そのまま(?:に)?|維持して|残して|変えずに)","keep_smile")
    take("笑顔に(?:合わせて|あわせて|連動して|連動させて)|笑顔で|笑顔を(?:加えて|つけて)","smile")
    take("会釈|うなず(?:いて|き|く)|頷いて|お辞儀|上体を(?:少し)?前に傾けて","bow")
    text = re.sub("もう少し|ほんの少し","少し",text)
    smooth = "([左右]?)手(?:の手振り|振り|の振り方|を振る動き)を(?:もっと|少し)?(?:自然に|なめらかに|滑らかに|ゆっくりに)"
    sides = set(re.findall(smooth,text))-{""}
    if len(sides)>1:
        raise ValueError("再調整する手振りを片側だけ指定してください")
    if sides:
        actions["smooth_side"] = "L" if "左" in sides else "R"
    take(smooth,"smooth")
    take("右手を?(?:少し)?(?:小さく|軽く)?(?:振って|振り|振る|ふって)|右手振り","right")
    take("左手を?(?:少し)?(?:小さく|軽く)?(?:振って|振り|振る|ふって)|左手振り","left")
    take("手振り|手を(?:振って|振る|ふって)","wave")
    take("重心を?(?:少し)?左(?:側)?(?:へ|に)","lean_left")
    take("重心を?(?:少し)?右(?:側)?(?:へ|に)","lean_right")
    take("重心移動|重心を移して","balance")
    take("(?:支持足|足元|両足|足裏)(?:と床|の床)?(?:のずれ|のズレ|の沈み|の浮き|を床に合わせて|の接地)|接地補正|足滑り","floor")
    take("(?:長)?手袋の(?:変形異常|変形|つぶれ|潰れ)","glove")
    take("(?:肌の|歩行の)?(?:変形異常|面のつぶれ|面の潰れ|肌の変形)","surface")
    rest = re.sub("してください|お願いします|ください|直して|改善して|調整して|修正して|修正|改善|加えて|つけて|移動して|移して|寄せて|合わせて|少し|小さく|軽く|して|し|を|と|も|や","",text)
    if (rest or not actions or set(actions)=={"keep_smile"} or ("keep_smile" in actions and "smile" in actions) or ("left" in actions and "right" in actions)
            or ("lean_left" in actions and "lean_right" in actions)):
        raise ValueError("未対応または曖昧な指示です。会釈・左右の手振り・重心・支持足・変形異常を指定してください")
    return actions


def floor_edits(record):
    """両足支持で同じ高さにずれた場合、腰と左右の足に同じ並進を加える。"""
    rows = record["timeline"]
    sole = [r.get("sole",{}).get(side,{}) for r in rows for side in "LR"]
    if not all(x.get("support") and x.get("platform") is None and x.get("gap_mm") is not None for x in sole):
        return []
    gaps = [x["gap_mm"] for x in sole]
    if np.ptp(gaps)>.01 or not 2.<abs(gaps[0])<=2.75:
        return []
    dz = -float(np.sign(gaps[0]))*.0008
    return [dict(part=k,method="goal",goal=(np.array(rows[0][k])+[0,0,dz]).tolist(),
                 frame=0,range=[0,len(rows)-1],hold=[0,len(rows)-1],follow="shift")
            for k in ("Pelvis","Foot.L","Foot.R")]


def gesture_edits(q,actions,peak,end,timeline=None,floor_shift=0.):
    """初稿の会釈・手振りと再制作に同じ関節指定を使う。重心移動には実測が必要。"""
    edits = []
    if set(actions)-{"smile","keep_smile","floor","surface","glove","smooth","smooth_side"}:
        if q.get("motion")!="idle" or not 9<=peak<=end-3:
            raise ValueError("手振りと重心は笑顔の前後に余裕がある立ち演技で試してください")
        nod,lift,shift = round(peak*.62),peak-2,round(peak*.77)
        span = [0,end]
        if actions.get("bow"):
            edits += [dict(part="Head",method="joint",turn=[0,6.,0],frame=nod,range=[1,end-1]),
                      dict(part="UpperChest",method="joint",turn=[0,2.,-2.],frame=nod,range=span)]
        side = "L" if actions.get("left") else "R"
        sign = 1 if side=="R" else -1
        if {"balance","lean_left","lean_right"} & actions.keys():
            if timeline is None:
                raise ValueError("重心移動には初稿の計測が必要です")
            lean = 1 if actions.get("lean_left") else -1 if actions.get("lean_right") else sign
            hip = np.array(timeline[shift]["Pelvis"])
            goal = hip+[.009*lean,-.004,-.001+floor_shift]
            edits.append(dict(part="Pelvis",method="goal",goal=goal.tolist(),frame=shift,range=span))
        if {"left","right","wave"} & actions.keys():
            edits += [dict(part="Hand."+side,method="goal",space="chest",goal=[.17,-.33*sign,.21],
                           swivel=46.*sign,frame=lift,range=span,hold=[lift,end]),
                      dict(part="Forearm."+side,method="joint",space="world",turn=[-16.*sign,0,0],
                           frame=peak,range=[peak-4,end]),
                      dict(part="Hand."+side,method="joint",space="world",turn=[-10.*sign,0,0],
                           frame=peak+1,range=[peak-3,end])]
    return edits


def compose(q,record,actions,smile):
    if (len(record["cuts"])!=1 or q.get("protect") or record["plan"].get("protect")
            or record["frames"]<15 or not q.get("video")):
        raise ValueError("保護のない15コマ以上の単一カットの試写を指定してください")
    job = dict(q,video=True,views=True,spin=False)
    end = record["frames"]-1
    edits = []
    floor_shift = 0.
    if actions.get("opening"):
        from .opening import align
        if set(actions)-{"opening","surface"} or smile.get("span",0)<=.02:
            raise ValueError("挨拶の出だしには動きのある笑顔が必要です。肌の変形以外は別に指定してください")
        job = align(job,record)
        if actions.get("surface"):
            job["surface"] = [*job.get("surface",[]),"Face.Skin"]
            job["drape_search"] = True
        return job
    if actions.get("smooth"):
        if (set(actions)-{"smooth","smooth_side","keep_smile","glove"} or q.get("motion")!="idle"
                or smile.get("span",0)<=.02):
            raise ValueError("手振りの再調整には笑顔のある立ち演技を指定してください")
        from .gesture import options
        next(options(q.get("edits",[]),smile["frame"],end))
        if "smooth_side" in actions and q["edits"][-3]["part"]!="Hand."+actions["smooth_side"]:
            raise ValueError("指定した側と初稿の手振りが違います。元の演技を保持します")
    if (set(actions)=={"surface"} and "Face.Skin" in q.get("surface",[])
            and record.get("surface",{}).get("applied")
            and any(e.get("part")=="Face.Skin" and e["kind"]=="collapse"
                    for e in record["audit"]["after"])):
        # 過去の補正を残し、つぶれが残る場合にだけ別の面・区間を再探索する。
        return dict(job,surface=[*q["surface"],"Face.Skin"],drape_search=True)
    if actions.get("floor"):
        edits = floor_edits(record) if q.get("motion")=="idle" else []
        if edits:
            floor_shift = edits[0]["goal"][2]-record["timeline"][0]["Pelvis"][2]
        if not edits:
            job["settle"] = True
            if q.get("motion")=="walk":
                job["support_step"] = True
    if actions.get("surface") or actions.get("glove"):
        layers = list(q.get("surface",[]))
        if actions.get("surface") and "Face.Skin" not in layers:
            layers.append("Face.Skin")
        if actions.get("glove"):
            parts = {e.get("part") for e in record["audit"]["after"]}
            gloves = [k for k in ("長手袋","手袋のしわ") if k in parts]
            if not gloves:
                raise ValueError("検査済みの手袋に修正対象がありません")
            layers.extend(k for k in gloves if k not in layers)
        job["surface"] = layers
    dynamic = smile.get("span",0)>.02
    if actions.get("keep_smile") and not smile.get("peak",0)>.02:
        raise ValueError("維持する笑顔が見つかりません")
    if actions.get("smile") and not dynamic:
        if q.get("performance") or record["plan"]["shots"][0].get("expression"):
            raise ValueError("元の表情が指定されています")
        job["performance"] = {"0":{"smile":.85}}
    peak = smile["frame"] if dynamic else round(.76*end)
    edits.extend(gesture_edits(q,actions,peak,end,record.get("timeline"),floor_shift))
    if edits:
        prior = q.get("edits",[])
        if {x["part"] for x in prior}&{x["part"] for x in edits}:
            raise ValueError("同じ部位に既存の演出があります")
        job["edits"] = prior+edits
    if not actions.get("smooth") and all(job.get(k)==q.get(k) for k in ("edits","performance","surface","support_step","settle")):
        raise ValueError("指定済みのため再制作を保留します")
    return job


def check_smile(first,after):
    """再採点でも候補に戻らないよう、固定条件の違反を別案の技術検査に残す。"""
    expected = first["performance"].get("smile_track")
    if not expected or expected!=after["performance"].get("smile_track"):
        after["technical_ok"] = False
        reason = "笑顔の固定を確認できません。口角の動きと時刻を再確認してください"
        if reason not in after["issues"]:
            after["issues"] = [*after["issues"],reason]
        return False
    return True


def run(folder,out,*,note=None,answer=None,preview=False,intent=None):
    # 接触検査・曲線探索の進捗と、AIが読むCLIのJSONを分ける。
    with redirect_stdout(sys.stderr):
        return _run(folder,out,note=note,answer=answer,preview=preview,intent=intent)


def _run(folder,out,*,note,answer,preview,intent):
    from .. import production
    from ..production import actor,tools
    folder = Path(folder).resolve()
    result = read(folder/"result.json")
    decision = None
    declared = []
    if result.get("scope")=="actor.direction":
        if answer is None:
            answer = dict(version=digest(folder/"result.json")+digest(folder/"media.json"),
                          visual="revise",note=note)
        with TemporaryDirectory() as temp:
            decision = stage_page.respond(folder,answer,Path(temp)/"reply")
        if decision["visual"]!="revise":
            raise ValueError("再調整の回答だけ再制作できます")
        note = decision["note"]
        folder = Path(decision["selected"])
        item = next(x for x in [result["initial"]]+[s["item"] for s in result["trials"]]
                    if x["folder"]==str(folder))
        declared = [r["parts"] for r in item["contacts"] if r["declared"]]
    elif answer is not None:
        raise ValueError("回答には元の演出確認ページが必要です")
    actions = understand(note)
    intent = (intent or note).strip()
    if not 1<=len(intent)<=300:
        raise ValueError("演出意図は1〜300文字で指定してください")
    studio,record,report,arcs = direct.checked_source(item) if decision is not None else direct.locate(folder)
    source_version = direct._source_version(record,report,arcs)
    if "歩行" in note:
        shots = record["plan"]["shots"]
        if len(shots)!=1 or shots[0]["motion"]["type"]!="walk":
            raise ValueError("歩行の修正には歩行の初稿を指定してください")
    plan = dict(scope="actor.revision.plan",executed=False,checked=False,source=str(folder),
                note=note,actions=actions,intent=intent,decision=decision,
                glb=digest(studio/"motion.glb"),declared=declared)
    if arcs is not None:
        if set(actions)!={"surface"}:
            raise ValueError("曲線検査後の再制作は変形異常の再探索に対応しています")
        from . import fine
        plan["method"] = "fine_area"
        plan["environment"] = tools.readiness(["productionmesh","render","movie"])
        if preview:
            return plan
        if any(not item["ok"] for item in plan["environment"].values()):
            raise ValueError("曲線検査の再制作に必要な機能を確認してください")
        out.mkdir(parents=True,exist_ok=False)
        save(out/"revision.json",plan)
        result = fine.repair(folder,out/"surface")
        save(out/"result.json",result)
        return result
    original = folder/"original"
    base = read(folder/"plan.json")
    q = base["request"]
    if isinstance(q,str):
        from ..production.actor_intent import parse
        q = parse(q)
    if not isinstance(q,dict):
        raise ValueError("再制作には構造化された初稿の依頼が必要です")
    from ..motion_studio import design
    project = original/"project.json"
    check = actor.plan(project,q)[0]
    if check["inputs"]!=base["inputs"]:
        raise ValueError("初稿のモデルが変更されています")
    expected = design.inputs(project,check["studio"])
    for stored in (base["studio"],read(studio/"plan.json"),record["plan"]):
        if design.inputs(project,stored)!=expected:
            raise ValueError("初稿の計測と制作設定が一致しません")
    smile = performance.timing(record,Replay(studio/"motion.glb"))[0]["face"].get("mouthSmile",{})
    # 動作の指定で既定の試写を出した初稿も、実際の保存設定で再制作する。
    q = dict(q,video=check["studio"]["video"])
    job = compose(q,record,actions,smile)
    if actions.get("opening"):
        from ..identity import is_lida
        if base.get("changes") or not is_lida(project):
            raise ValueError("造形変更のないリダの挨拶を指定してください")
    if actions.get("smooth"):
        from .gesture import select
        if base.get("changes"):
            raise ValueError("造形が変更された初稿のため手振りを保留します")
        edits,search = select(project,base["studio"],q["edits"],smile["frame"],record["frames"]-1)
        plan["search"] = search
        job["edits"] = edits
        if actions.get("glove"):
            counts = search["options"][search["selected"]]["faces"]
            job["surface"] = [k for k in job["surface"] if k in q.get("surface",[]) or counts.get(k,1)]
            if not job["surface"]:
                job.pop("surface")
    elif {"wave","left","right"} & actions.keys():
        from .gesture import prepare
        job,search = prepare(project,job,record["frames"])
        if search:
            plan["search"] = search
    revised = actor.plan(project,job)[0]
    keys = [*tools.requirements(revised),"productionacting","vision"]
    plan.update(request=job,smile=smile,environment=tools.readiness(keys),
                operations=[*revised["operations"],"compare"],
                visual="画像評価はPC内のLocalLLMを使用。応答できなければ採否を保留")
    if preview:
        return plan
    missing = [k for k,v in plan["environment"].items() if not v["ok"]]
    if missing:
        raise ValueError("再制作に必要な機能を確認してください "+"、".join(missing))
    out.mkdir(parents=True,exist_ok=False)
    save(out/"revision.json",plan)
    trial = out/"candidate"
    made = production.run(original,job,trial)
    if not made.get("checked"):
        reason = made.get("error","検査が完了しませんでした")
        save(out/"result.json",dict(state="hold",ok=False,checked=False,selected=str(folder),reason=reason))
        raise ValueError("再制作した動作を保留し初稿を維持します　"+reason)
    if read(trial/"plan.json")["inputs"]!=base["inputs"]:
        raise ValueError("再制作中に元のモデルが変更されました")
    first = direct.measure(folder,intent,out/"initial",declared)
    if first["performance"]["glb"]!=plan["glb"] or first["source_sha256"]!=source_version:
        raise ValueError("再制作中に元の動作または計測・判定の記録が変わりました")
    after = direct.measure(trial,intent,out/"check-001",declared)
    if actions.get("keep_smile"):
        check_smile(first,after)
    if actions.get("opening"):
        from .opening import measure
        old = measure(Replay(studio/"motion.glb"),record)
        new = measure(Replay(trial/"studio/motion.glb"),read(trial/"studio/result.json"))
        save(out/"opening.json",dict(before=old,after=new))
        first["performance"]["opening"] = old
        after["performance"]["opening"] = new
    verdict = direct.compare(first,after,intent)
    step = dict(method="revision",changes=job,item=after,keep_smile=bool(actions.get("keep_smile")),**verdict)
    report = direct.finish(out,first,"candidate" if step["preferred"] else "hold",[step])
    return dict(report,executed=True,checked=True)

