"""AP11。人物の構造化依頼を、既存の人物制作と同じ設計値に展開する。"""
from copy import deepcopy

from .. import film, spec
from ..core.geom import ROOT
from . import actor_intent as actor


_DESIGN = {
    "body":{k:spec.BODY[k] for k in ("height","at_hip",*actor.BODY.values())},
    "face":{k:spec.FACE[k] for k in actor.FACE.values()},
    **actor.DESIGN,
}
_FLAGS = ("cross_check","video","views","spin")
_SINGLE = {"motion","seconds","speed"}
_CAMERA = ("source","follow","front")
_OPTIONS = {*_DESIGN,*_FLAGS,*_SINGLE,"outline_mm","sequence","camera","keep","protect"}
_INTEGER = {"hair.strands","hair.seed","outfit.pleats","outfit.gown_seed"}


def describe():
    def field(path,rule):
        kind,a,b,_,label = rule
        item = dict(type="integer" if path in _INTEGER else kind,label=label)
        if kind=="num":
            item.update(minimum=a,maximum=b)
        if kind=="enum":
            item["values"] = list(a)
        return item
    design = {name:{k:field(name+"."+k,r) for k,r in rules.items()} for name,rules in _DESIGN.items()}
    return dict(example=dict(operation="actor.create",target="lida_face",options=dict(
                    eyes=dict(iris="#35869A"),keep=["body","hair","outfit"],motion="idle",
                    seconds=.75,video=False,views=True,spin=False)),
                required=["operation","options"],target=["lida_face"],options=sorted(_OPTIONS),
                design=design,outline_mm=field("outline_mm",spec.LOOK["outline_mm"]),
                motion=list(actor.TYPES),speed_m_s=actor.SPEED,seconds="1コマ以上120秒以下",
                camera=list(_CAMERA),boolean=list(_FLAGS),keep=list(actor.KEEP),
                sequence=dict(required=["motion","seconds"],optional=["speed","expression","look_at_camera"],
                              expression=dict(keys=list(spec.EXPR),strength=[0,1],time="カット内の t と over（秒）")),
                constraints=[
                    "target 省略時は元作品の人物。身長は m、色は #RRGGBB。keep は設計を維持する項目。",
                    "設計、動作または cross_check を指定。sequence と単独の motion は併用不可。",
                    "既存の複数カットや演出は置き換えない。既存カメラの変更には明示指定が必要。",
                    "protect は制作後の動作で補正を禁止するコマ番号（0始まり）。",
                    "人物GLBは常に出力。cross_check は整数コマの貫通検査。関節編集や自動改善は別操作。"])


def _fields(obj,allowed,path):
    if type(obj) is not dict or not obj or not obj.keys()<=allowed:
        raise ValueError(path+" は指定可能な項目を持つオブジェクトです")


def _design(q):
    if "outline_mm" in q:
        spec._one("outline_mm",spec.LOOK["outline_mm"],q["outline_mm"])
    for section,rules in _DESIGN.items():
        if section not in q:
            continue
        _fields(q[section],rules.keys(),section)
        for key,value in q[section].items():
            path = section+"."+key
            if value is None or path in _INTEGER and type(value) is not int:
                raise ValueError(path+" の型を確認してください")
            spec._one(path,rules[key],value)


def _shot(item,sequence):
    if sequence:
        _fields(item,_SINGLE|{"expression","look_at_camera"},"sequence")
    if type(item.get("motion")) is not str or item["motion"] not in actor.TYPES:
        raise ValueError("動作は "+"・".join(actor.TYPES)+" から指定してください")
    if "expression" in item:
        keys = item["expression"]
        if type(keys) is not list or not keys:
            raise ValueError("expression は表情キーの配列です")
        for key in keys:
            if type(key) is not dict or not key.keys() & spec.EXPR.keys():
                raise ValueError("表情キーに表情を指定してください")
        spec._shot("sequence",dict(seconds=item.get("seconds"),expression=keys))
    # 速度、尺、視線は自然文のカット、表情の型と強度は作品の検査と共通。
    shot = actor.shot_for(item,None if sequence else {})
    for key in shot.get("expression",[]):
        if key.get("t",0)+key.get("over",0)>shot["seconds"]:
            raise ValueError("表情の変化がカットの末尾を超えています")


def parse(request):
    """入力だけで確定する項目。原本・出力先・任意の実行命令を options に混ぜない。"""
    _fields(request,{"operation","target","options"},"人物の依頼")
    if request.get("operation")!="actor.create" or request.get("target","lida_face")!="lida_face":
        raise ValueError("operation は actor.create、対象指定は lida_face のみです")
    q = request.get("options")
    _fields(q,_OPTIONS,"options")
    for name in _FLAGS:
        if name in q and type(q[name]) is not bool:
            raise ValueError(name+" は真偽値です")
    if q.get("camera","source") not in _CAMERA:
        raise ValueError("camera は source、follow、front のいずれかです")
    actor.check_keep(q)
    keep = q.get("keep",[])
    if len(set(keep))!=len(keep):
        raise ValueError("keep の項目が重複しています")
    protect = q.get("protect",[])
    if (type(protect) is not list or any(type(f) is not int or f<0 for f in protect)
            or len(set(protect))!=len(protect)):
        raise ValueError("protect は重複のない0以上の整数の配列です")
    _design(q)
    if "sequence" in q:
        if q.keys() & _SINGLE or type(q["sequence"]) is not list or not q["sequence"]:
            raise ValueError("sequence はカットの配列です。単独の動作・尺・速度との併用はできません")
        for item in q["sequence"]:
            _shot(item,True)
    elif q.keys() & _SINGLE:
        _shot({k:q[k] for k in _SINGLE if k in q},False)
    elif not (q.keys() & {*_DESIGN,"outline_mm"} or q.get("cross_check")):
        raise ValueError("人物の設計、動作、貫通検査のいずれかを指定してください")
    return deepcopy(q)


def prepare(raw,request):
    """計画に使う原本そのもので照合。再開時にも同じ展開と確認を行う。"""
    q = parse(request)
    character = raw.get("character") if isinstance(raw,dict) else None
    if not isinstance(character,dict) or character.get("from"):
        raise ValueError("人物の設計を持つ元作品を指定してください")
    if "target" in request and character.get("base")!=request["target"]:
        raise ValueError("対象作品の人物はリダではありません")
    if "hair" in q:
        if type(character.get("hair",{})) is not dict:
            raise ValueError("元作品の髪の設定を確認してください")
        hair = {**(character.get("hair") or {}),**q["hair"]}
        if "chart" in q["hair"] and hair.get("style")!="chart":
            raise ValueError("髪の設計図には style=chart が必要です")
        if hair.get("style")=="chart":
            chart = spec._one("hair.chart",spec.HAIR["chart"],hair.get("chart"))
            if not chart or not (ROOT/"assets/hair"/(chart+".json")).is_file():
                raise ValueError("髪の設計図がありません")
    movie = raw.get("movie",{})
    if not isinstance(movie,dict):
        raise ValueError("元作品の movie を確認してください")
    shots = movie.get("shots",[])
    if type(shots) is not list or not all(isinstance(s,dict) for s in shots):
        raise ValueError("元作品のカット一覧を確認してください")
    fps = movie.get("fps",24)
    if type(fps) is not int or not 8<=fps<=60:
        raise ValueError("元作品の movie.fps は8〜60の整数です")
    if any(s.get("seconds",1)<1/fps for s in q.get("sequence",[q])):
        raise ValueError("各カットには1コマ以上の尺が必要です")
    if shots and ("motion" in q or "sequence" in q):
        prior = shots[0].get("motion",{})
        if (len(shots)!=1 or shots[0].keys()-{"motion","seconds","camera"}
                or not isinstance(prior,dict) or prior.keys()-{"type"}):
            raise ValueError("元作品の複数カット・演出・個別の動作設定を保護します")
    if any("camera" in s for s in shots):
        if any(type(s.get("camera",{})) is not dict for s in shots):
            raise ValueError("元作品のカメラ設定を確認してください")
        q.setdefault("camera","source")
        moving = any("to" in s.get("camera",{}) for s in shots)
        retime = "sequence" in q or "seconds" in q and q["seconds"]!=shots[0].get("seconds")
        if (q["camera"]!="source" and len(shots)>1) or moving and (retime or q["camera"]!="source"):
            raise ValueError("元作品の複数カット・移動カメラを保護します")
    # 除外コマの上限は元作品のfpsと、今回の動作全体のコマ数から求める。
    if q.get("protect"):
        _,info = actor.convert(raw,q)
        total = sum(n for _,n in film.shot_frames(info["studio"]["shots"],fps))
        if max(q["protect"])>=total:
            raise ValueError(f"protect のコマ番号は0〜{total-1}です")
    return q


def choice(request):
    from .routing import Choice
    return Choice("actor.create",text=deepcopy(request),request=parse(request),
                  named="target" in request,structured=True)
