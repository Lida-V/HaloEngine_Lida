"""AP08. 人物の設計変更と動作を、既存の単位と Motion Studio の設計へ変換。"""
from copy import deepcopy
import re
import unicodedata
from .. import spec
from ..core.coords import mm_to_m
from ..move.act import SPEED, TYPES

BODY = {"肩幅":"shoulder_width","腕の長さ":"arm_length","手の大きさ":"hand_scale",
        "腰幅":"hip_width","ウエスト幅":"waist_width","腕の太さ":"arms","脚の太さ":"legs"}
FACE = {"目の大きさ":"eye_scale","目の縦幅":"eye_height","口幅":"mouth_width","耳の大きさ":"ear_scale"}
MOTIONS = {"歩かせて":"walk","歩いて":"walk","歩く":"walk","歩行":"walk","走らせて":"run",
           "歩かせる":"walk","走らせる":"run","走って":"run","走る":"run","走行":"run","待機":"idle","立ち姿":"idle","ジャンプ":"jump",
           "跳躍":"jump","ターン":"turn","方向転換":"turn","スピン":"spin"}
DESIGN = {"hair":spec.HAIR,"eyes":spec.EYES,"outfit":spec.OUTFIT,"crown":spec.CROWN,"wings":spec.WINGS}
HAIR = {"ボブ":"bob","ロングヘア":"long","ポニーテール":"ponytail","ツインテール":"twintail"}
DRESS = {"ドレス":"dress","ガウン":"gown","ボディスーツ":"bodysuit"}
NUMBER = r"(\d+(?:\.\d+)?)"


KEEP = ("body","face","hair","outfit","original")


def check_keep(q):
    keep = q.get("keep",[])
    if not isinstance(keep,list) or any(k not in KEEP for k in keep):
        raise ValueError("維持するのは体型、顔立ち、髪型、衣装、原本から選んでください")
    for name in keep:
        if name in q or name=="face" and "eyes" in q:
            label = {"body":"体型","face":"顔立ち","hair":"髪型","outfit":"衣装"}.get(name,name)
            raise ValueError(label+"の維持と変更を同時に指定できません")


def describe():
    return dict(source="project.json または new-actor", whole="見本なしで全身を検査・補正。--whole", direction="演出意図と試写をPC内で比較。--direction", match="同じ構図と尺のMP4で目の大きさと頭の向きを補正", goal=["collapse","stretch","sole_gap_mm","sole_step_mm","framing","visual"], design={k:list(v) for k,v in DESIGN.items()},
                sequence=["motion","seconds","speed","expression","look_at_camera"], body=["height","at_hip",*BODY.values()], face=list(FACE.values()),
                motion=list(TYPES), speed_m_s=SPEED, units="height はm。体型と顔は基準素体に対する倍率",
                checks=["audit","contact","gait","glb","full_cross"],
                cross_check="出力したGLBの整数コマで非共面交差を検査。貫通補正は行わない",
                pierce="貫通を追跡して補正。検査だけなら cross_check を指定",
                keep=list(KEEP), optional=["visual","seconds","speed","cross_check","pierce","video","views","spin","settle","edits","protect","camera","support_step","surface","skin_repair","outline_mm","ease_tracks","stride_balance","drape_search","performance","handoff","pins"])


def parse(text):
    s = unicodedata.normalize("NFKC",text).lower()
    if re.search(r"\d\s+\d",s):
        raise ValueError("数値内の空白を確認してください")
    s = re.sub(r"\s+","",s)
    if "→" in s or "->" in s:
        pieces = [parse(x) for x in re.split("→|->",s)]
        q = pieces[0]
        # 交差検査はカットの演出設定ではなく、出力した動作全体に適用する。
        for item in pieces[1:]:
            if item.pop("cross_check",False):
                q["cross_check"] = True
        items = [{k:q.pop(k) for k in ("seconds","motion","speed") if k in q}, *pieces[1:]]
        return dict(q,sequence=items)
    q = {}
    def take(pattern, key, convert):
        nonlocal s
        matches = list(re.finditer(pattern,s))
        if not matches:
            return
        if len(matches)!=1 or key in q:
            raise ValueError("重複した指定 "+key)
        q[key] = convert(matches[0])
        s = re.sub(pattern,"",s)
    take(r"身長[をは]?"+NUMBER+"(センチ|cm|mm|m)", "body",
         lambda m:{"height":mm_to_m(float(m[1])*{"センチ":10,"cm":10,"mm":1,"m":1000}[m[2]])})
    for section,table in (("body",BODY),("face",FACE)):
        for word,key in table.items():
            take(word+"[をは]?"+NUMBER+"倍",key,lambda m:float(m[1]))
            if key in q:
                q.setdefault(section,{})[key] = q.pop(key)
    take(r"(?:秒速"+NUMBER+r"(?:m|メートル)|"+NUMBER+r"m/(?:s|秒))","speed",lambda m:float(m[1] or m[2]))
    take(NUMBER+"秒間?","seconds",lambda m:float(m[1]))
    take(r"(?:(?:髪型|髪形|髪|ヘアスタイル)[をは]?)?("+"|".join(HAIR)+")","hair",lambda m:{"style":HAIR[m[1]]})
    take(r"(?:(?:衣装|服装|服)[をは]?)?("+"|".join(DRESS)+")","outfit",lambda m:{"type":DRESS[m[1]]})
    take("|".join(MOTIONS),"motion",lambda m:MOTIONS[m[0]])
    take(r"(?:全身の?)?貫通(?:が(?:ない|無い)か|の有無)?(?:だけ|のみ)?[をもの]?(?:検査|確認|チェック|調べて)(?:だけ|のみ)?",
         "cross_check",lambda m:True)
    take("動画付き|動画も|動画を出して","video",lambda m:True)
    take("表情を見やすく|両目を見やすく","visual",lambda m:True)
    take("正面から全身|全身を正面から","camera",lambda m:"front")
    take("全身を追従|全身を追って|追従カメラ","camera",lambda m:"follow")
    take("固定カメラ|カメラはそのまま","camera",lambda m:"source")
    if q.keys() & {"hair","outfit","body","face"}:
        s = re.sub(r"に(?:変えて|変更して|変更する|変更)|変更して|変更","",s)
    rest = re.sub(r"この人物|このキャラクター|このキャラ|にして|にする|してください|ください|して|[にをでのと、。,]","",s)
    if rest:
        raise ValueError("未解釈の人物指示「"+rest+"」。例　身長を162cmにして肩幅を1.04倍に、2秒間歩かせて")
    return q


def shot_for(item, original=None):
    if not isinstance(item,dict) or set(item)-{"motion","seconds","speed","expression","look_at_camera"}:
        raise ValueError("各カットには動作、秒数、速度、表情、カメラ目線を指定できます")
    if original is None and not {"motion","seconds"}<=set(item):
        raise ValueError("各カットに動作と秒数を指定してください")
    shot = deepcopy(original or {})
    if "motion" in item:
        if item["motion"] not in TYPES:
            raise ValueError("動作は "+"・".join(TYPES))
        shot["motion"] = dict(type=item["motion"])
    if "speed" in item:
        motion = shot.get("motion")
        kind = motion.get("type") if isinstance(motion,dict) else None
        if kind not in SPEED or type(item["speed"]) not in (int,float) or not SPEED[kind][0]<=item["speed"]<=SPEED[kind][1]:
            raise ValueError("速度は歩行0.35〜1.9、走行1.9〜4.5 m/sです")
        motion["speed"] = item["speed"]
    if "seconds" in item:
        if type(item["seconds"]) not in (int,float) or not 0<item["seconds"]<=120:
            raise ValueError("尺は0秒超、120秒以内です")
        shot["seconds"] = item["seconds"]
    if "expression" in item:
        shot["expression"] = deepcopy(item["expression"])
        for key in shot["expression"]:
            if not isinstance(key,dict) or not 0<=key.get("t",0)<shot["seconds"]:
                raise ValueError("表情の開始時刻はカット内で指定してください")
    if "look_at_camera" in item:
        if type(item["look_at_camera"]) is not bool:
            raise ValueError("カメラ目線は真偽値です")
        shot["look_at_camera"] = item["look_at_camera"]
    return shot


def convert(raw, request):
    q = parse(request) if isinstance(request,str) else request
    if not isinstance(q,dict) or set(q)-{*DESIGN,"keep","sequence","body","face","motion","seconds","speed","cross_check","pierce","video","views","spin","settle","edits","protect","camera","visual","support_step","surface","skin_repair","outline_mm","ease_tracks","stride_balance","drape_search","performance","handoff","pins"}:
        raise ValueError("人物の指定項目は produce --catalog の actor を参照してください")
    check_keep(q)
    if "outline_mm" not in q and not any(q.get(k) for k in (*DESIGN,"sequence","body","face","motion","edits","cross_check","pierce","settle","pins","handoff","skin_repair","performance")):
        raise ValueError("体型・顔・動作・検査・補正のいずれかを指定してください")
    for key in ("visual","cross_check","pierce","video","views","spin","settle","support_step","skin_repair"):
        if key in q and type(q[key]) is not bool:
            raise ValueError(key+" は真偽値です")
    model = deepcopy(raw)
    source = spec.normalize(deepcopy(raw))["character"]
    if not source or not isinstance(model.get("character"),dict):
        raise ValueError("人物のある作品を指定してください")
    changes = {}
    if "outline_mm" in q:
        old = spec.normalize(deepcopy(raw))["look"]["outline_mm"]
        model.setdefault("look",{})["outline_mm"] = q["outline_mm"]
        changes["look.outline_mm"] = dict(before=old,after=q["outline_mm"])
    for section, keys in (("body",{"height","at_hip",*BODY.values()}),("face",set(FACE.values()))):
        fields = q.get(section,{})
        if not isinstance(fields,dict) or set(fields)-keys:
            raise ValueError(section+" の対象外の項目です")
        for key,val in fields.items():
            if type(val) not in (float,int):
                raise ValueError(key+" は数値です")
            old = source[section][key]
            model["character"].setdefault(section,{})[key] = val
            changes[section+"."+key] = dict(before=old,after=val)
    for section, rules in DESIGN.items():
        fields = q.get(section,{})
        if not isinstance(fields,dict) or set(fields)-set(rules):
            raise ValueError(section+" の対象外の項目です")
        for key,val in fields.items():
            model["character"].setdefault(section,{})[key] = val
            changes[section+"."+key] = dict(before=source[section][key],after=val)
    movie = model.setdefault("movie",{})
    movie.setdefault("fps",24)
    movie.setdefault("size",[640,480])
    shots = movie.get("shots") or [dict(seconds=2.,motion=dict(type="idle"))]
    single = {k:q[k] for k in ("motion","seconds","speed") if k in q}
    if "sequence" in q:
        sequence = q["sequence"]
        if single or not isinstance(sequence,list) or not sequence:
            raise ValueError("sequence には動作と尺をカットごとにまとめてください")
        if len(shots)!=1 or set(shots[0])-{"motion","seconds","camera"}:
            raise ValueError("既存の複数カットや演出を置き換えることはできません")
        camera = shots[0].get("camera")
        shots = [shot_for(x) for x in sequence]
        if camera is not None:
            for shot in shots:
                shot["camera"] = deepcopy(camera)
    elif single:
        if len(shots)!=1:
            raise ValueError("動作の変更には1カットの作品を指定してください")
        shots = [shot_for(single,shots[0])]
    if "performance" in q:
        from .critique import apply
        apply(shots,q["performance"])
    movie["shots"] = shots
    config = spec.normalize(deepcopy(model))
    camera = q.get("camera","follow" if q.get("visual") or "sequence" in q or q.get("motion") in ("walk","run","jump") else "source")
    if camera not in ("follow","front","source"):
        raise ValueError("camera は follow、front、source のいずれかです")
    if camera in ("follow","front"):
        if len(shots)!=1 and "sequence" not in q:
            raise ValueError("既存の複数カットのカメラを保護します")
        height = config["character"]["body"]["height"]
        aspect = movie["size"][0]/movie["size"][1]
        for shot in shots:
            shot["camera"] = dict(target="hips",yaw=0 if camera=="front" else 48,pitch=5,lens=45,
                                  distance=round(2.85*height/min(1,aspect),5))
        spec.normalize(deepcopy(model))
    walking = any(isinstance(x.get("motion"),dict) and x["motion"].get("type") in ("walk","run","turn") for x in shots)
    # 既存の動作を調べるだけなら足の位置を変えず、描画も要求しない。
    check_only = q.get("cross_check") and not (single or changes or "sequence" in q or any(
        q.get(k) for k in ("edits","pierce","visual","performance","pins","handoff","surface","skin_repair")))
    tools = ["audit","body","contact"] + (["gait"] if walking else [])
    studio = dict(version=1,pace="source",shots=shots,tools=tools,glb=True,
                  settle=q.get("settle",walking and not check_only),pierce=q.get("pierce",False),
                  video=q.get("video",q.get("visual",False) or "sequence" in q or "motion" in q or bool(q.get("edits"))),
                  views=q.get("views",not check_only),
                  edits=q.get("edits",[]),protect=q.get("protect",[]))
    for key in ("pins","handoff"):
        if key in q:
            studio[key] = deepcopy(q[key])
    if "stride_balance" in q:
        studio["stride_balance"] = deepcopy(q["stride_balance"])
    if "ease_tracks" in q:
        studio["ease_tracks"] = deepcopy(q["ease_tracks"])
    if "support_step" in q:
        studio["support_step"] = q["support_step"]
    if "drape_search" in q:
        studio["drape_search"] = q["drape_search"]
    if q.get("skin_repair"):
        studio["skin_repair"] = True
    if "surface" in q:
        if not isinstance(q["surface"],list) or not q["surface"]:
            raise ValueError("surface は補正する部品名の配列です")
        studio["surface"] = list(q["surface"])
    return model, dict(changes=changes, **({"keep":q["keep"]} if q.get("keep") else {}), studio=studio, spin=q.get("spin",bool(changes)),
                       **({"cross_check":True} if q.get("cross_check") else {}),
                       camera=camera, **({"visual":True} if q.get("visual") else {}), camera_explicit="camera" in q)
