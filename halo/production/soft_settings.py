"""AI制作の人物物理。既存の人物設定だけを変更し、ゲームの許可は書き換えない。"""
import argparse
import json
from pathlib import Path
import re
import unicodedata

from ..softbody import settings as cfg

OP = "actor.physics"
HELP = dict(operation=OP, purpose="人物ごとの揺れ、手指の接触、袖、強さと復元時間を調整",
            example="頬と二の腕の接触だけ、弱め", outputs=[cfg.PROFILE],
            game="ゲーム起動時の許可は別途必要。AIからは変更不可")
WORDS = dict(face="頬|ほお|ほっぺ|顔",upper_arm="二の腕|上腕",thigh="太もも|太腿|大腿",
             skin="腹部|お腹|おなか|腰|^肌",chest="胸",seat="お尻|臀部|おしり")


def edit(actor,old,request):
    p = dict(old)
    if isinstance(request,dict):
        if set(request)!={"operation","options"} or request["operation"]!=OP:
            raise ValueError("actor.physics と options を指定してください")
        values = request["options"]
        if not isinstance(values,dict) or not values or values.keys()-(p.keys()-{"character","version"}):
            raise ValueError("人物の物理設定だけを指定してください")
        p.update(values)
        return cfg.validate(p,actor)
    if not isinstance(request,str) or not request.strip():
        raise ValueError("部位と演算を指定してください")
    text = unicodedata.normalize("NFKC",request).lower()
    if re.search("自動適用|許可|予算|ゲームに追加|ゲームで有効|起動時|登場人物全員|一括適用",text):
        raise ValueError("ゲームの採用範囲は物理演算パネルで設定してください")
    if re.search("物理(?:演算)?を?(?:すべて|全部|全て)?(?:無効|オフ|off|停止)",text):
        return cfg.defaults(actor)
    mentioned = False
    selected_kinds = set()
    if ("だけ" in text or "のみ" in text) and re.search("接触|揺れ|押|触|弾力",text):
        p = cfg.defaults(actor)
    for clause in re.split(r"[、,。\n]|(?:にして|にする)から",text):
        areas = [a for a,pattern in WORDS.items() if re.search(pattern,clause)]
        if not areas:
            continue
        off = bool(re.search("なし|不要|しない|除外|無効|オフ|off|止め|切る|外す",clause))
        touch = bool(re.search("手|指|接触|触|押|へこ|凹|袖",clause))
        sway = bool(re.search("揺|ゆれ|弾力|慣性",clause))
        if not touch and not sway and not off:
            if re.search("弱|控え|強",clause) and all(a in p["touch"] or a in p["sway"] for a in areas):
                continue
            raise ValueError("部位に対して接触か揺れを指定してください")
        for kind,selected in (("touch",touch),("sway",sway)):
            if not selected and not (off and not touch and not sway):
                continue
            if not off:
                selected_kinds.add(kind)
            targets = set(p[kind])
            if off:
                targets.difference_update(areas)
            else:
                targets.update(areas)
            p[kind] = [a for a in cfg.LABELS if a in targets]
        if "袖" in clause and not off:
            if "upper_arm" not in areas or actor.get("outfit",{}).get("sleeve")!="long":
                raise ValueError("長袖と二の腕を確認し、独自衣装は部品名を直接指定してください")
            p["layers"] = {**p["layers"],"upper_arm":"Halo_Sleeve{side}"}
        mentioned = True
    p["layers"] = {a:v for a,v in p["layers"].items() if a in p["touch"] or a in p["sway"]}
    if not p["layers"]:
        p["friction"] = 0.
    if not (p["touch"] or p["sway"]):
        p["volume"] = False
    if "軽量" in text:
        p.update(volume=False,friction=0.)
        mentioned = True
    if "体積" in text:
        p["volume"] = not bool(re.search("体積[^、。]*(?:なし|不要|しない|off|オフ|無効)",text))
        mentioned = True
    if "摩擦" in text:
        p["friction"] = 0. if re.search("摩擦[^、。]*(?:なし|不要|off|オフ|無効)",text) else .35
        mentioned = True
    if re.search("弱め|控えめ|弱く|強め|強く",text):
        factor = .65 if re.search("弱め|控えめ|弱く",text) else 1.3
        if p["touch"] and (not selected_kinds or "touch" in selected_kinds):
            p["depth_mm"] = round(min(12,max(.5,p["depth_mm"]*factor)),3)
        if p["sway"] and (not selected_kinds or "sway" in selected_kinds):
            p["inertia"] = round(min(2,max(.1,p["inertia"]*factor)),3)
        mentioned = True
    for unit,key in (("mm|ミリメートル","depth_mm"),("ms|ミリ秒","release_ms")):
        match = re.search(r"(-?\d+(?:\.\d+)?)\s*(?:"+unit+r")",text)
        if match:
            p[key] = float(match[1])
            mentioned = True
    if not mentioned:
        raise ValueError("物理設定の対象が不明です。例「頬と二の腕の接触だけ、弱め」")
    return cfg.validate(p,actor)


def infer(actor,old,text,ask):
    """対話AIが部位と強さを選ぶ。許可・ファイル名・任意命令は出力に含めない。"""
    if not isinstance(text,str) or not 0<len(text)<=1000:
        raise ValueError("物理の依頼文を1〜1000文字で指定してください")
    if re.search("自動適用|起動時|許可|予算|全員|一括適用",text):
        raise ValueError("ゲームの許可はAIから変更できません")
    fields = {k:v for k,v in old.items() if k not in ("character","version")}
    prompt = ("人物物理の設定を選択。返答はJSON一つ {\"operation\":\"actor.physics\","
              "\"options\":{変更する項目だけ}}。不明なら空のoptions。手指接触はtouch、揺れはsway。"
              "値は部位キーの配列。swayにはface不可。本人の指と肌、袖の指定は別。"
              "layersは接触対象から衣装部品名への辞書。長袖の二の腕はHalo_Sleeve{side}。"
              "『だけ』は他の演算を外す。軽量化ではvolume=false、friction=0。"
              "接触だけなら弱めはdepth_mm=4、強めは8。inertiaを出力しない。"
              "揺れだけなら弱めはinertia=0.65、強めは1.3。depth_mmを出力しない。"
              "戻りはrelease_msで10〜300。数値が指定された場合はそのまま。"
              "部位="+json.dumps(cfg.LABELS,ensure_ascii=False)+" 現在="+json.dumps(fields,ensure_ascii=False)
              +" 依頼="+json.dumps(text,ensure_ascii=False))
    expected = edit(actor,old,text)
    keys = [k for k in fields if old[k]!=expected[k]]
    if not keys:
        return old
    prompt += (" optionsには次の項目だけを必ず出力してください "+json.dumps(keys)
               +"。袖を指定されない限り衣服を追加しない。")
    reply = ask(prompt)
    if not isinstance(reply,dict):
        raise ValueError("設定をJSONで取得できませんでした")
    candidate = edit(actor,old,reply)
    # 明示した部位と除外指定を規則でも検査し、他部位への拡大を防ぐ。
    for key in ("sway","touch","layers","volume"):
        if key in ("sway","touch") and set(candidate[key])==set(expected[key]):
            candidate[key] = expected[key]
        if candidate[key]!=expected[key]:
            raise ValueError("AIの対象と依頼の部位が一致しないため未保存です")
    for key in ("friction","depth_mm","release_ms","inertia"):
        if (key=="release_ms" or key=="depth_mm" and re.search(r"\d\s*(?:mm|ミリメートル)",unicodedata.normalize("NFKC",text).lower())) and candidate[key]!=expected[key]:
            raise ValueError("指定値と異なります "+key)
        if expected[key]==old[key] and candidate[key]!=old[key]:
            raise ValueError("未指定の調整を検出しました "+key)
        if expected[key]!=old[key] and (expected[key]-old[key])*(candidate[key]-old[key])<=0:
            raise ValueError("AIの調整方向を確認してください "+key)
    return candidate


def run(source,request,out=None,*,plan_only=False,apply=False,ask=None):
    root = Path(source)
    if root.name=="project.json":
        root = root.parent
    actor = cfg.character(root)
    old = cfg.load(root)
    after = infer(actor,old,request,ask) if ask else edit(actor,old,request)
    if sum((plan_only,apply,out is not None))!=1:
        raise ValueError("--plan、--out または --apply の一つを選択してください")
    changed = {k:dict(before=old[k],after=after[k]) for k in old if old[k]!=after[k]}
    result = dict(ok=True,operation=OP,executed=not plan_only,profile=after,changed=changed,
                  game_policy_changed=False,features=cfg.options(after))
    if apply:
        if cfg.load(root)!=old:
            raise ValueError("編集中に人物設定が変更されました")
        cfg.save(root,after)
        result["output"] = str(root/cfg.PROFILE)
    elif out is not None:
        target = Path(out)
        target.mkdir(parents=True,exist_ok=False)
        cfg.store(target/cfg.PROFILE,after)
        result["output"] = str(target/cfg.PROFILE)
    return result


def command(argv):
    parser = argparse.ArgumentParser(prog="halo produce",description=HELP["purpose"])
    parser.add_argument("source",type=Path)
    parser.add_argument("text",nargs="?")
    parser.add_argument("--physics",action="store_true")
    parser.add_argument("--ai",action="store_true")
    parser.add_argument("--find")
    parser.add_argument("--request",type=Path)
    parser.add_argument("--plan",action="store_true")
    parser.add_argument("--out",type=Path)
    parser.add_argument("--apply",action="store_true")
    if argv in (["--physics","--catalog"],["--catalog","--physics"]):
        print(json.dumps(HELP,ensure_ascii=False))
        return 0
    a = parser.parse_args(argv)
    if sum(x is not None for x in (a.find,a.request,a.text))!=1:
        parser.error("依頼文、--find、--request の一つを指定してください")
    try:
        if a.find is not None and (a.apply or a.out):
            raise ValueError("検索では設定を変更できません")
        if a.find==OP:
            print(json.dumps(dict(operation=OP,tool=HELP,executed=False),ensure_ascii=False))
            return 0
        request = cfg.read(a.request) if a.request else a.find if a.find is not None else a.text
        ask = None
        if a.ai and a.find is None:
            from .critique import ask as local
            def ask(prompt):
                return local(prompt,[])
        result = run(a.source,request,a.out,plan_only=a.plan or a.find is not None,apply=a.apply,ask=ask)
        if a.find is not None:
            result["tool"] = HELP
        print(json.dumps(result,ensure_ascii=False,indent=2))
    except (OSError,ValueError,TypeError,KeyError) as exc:
        parser.error(str(exc))
    return 0
