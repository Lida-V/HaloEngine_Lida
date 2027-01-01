"""人物の制作設定と、ゲーム設計者が明示的に採用した範囲を分離する。"""
import hashlib
import json
import math
from pathlib import Path
import tempfile

PROFILE = "actor.physics.json"
POLICY = "play.physics.json"
LABELS = {"face":"頬","upper_arm":"二の腕","thigh":"太もも","skin":"腹部","chest":"胸","seat":"お尻"}
SWAY = ("upper_arm","thigh","skin","chest","seat")
MAX_TARGETS = 6
MAX_WEAR = 8          # 1か所の揺れに付いて動く服の数


def unique(pairs):
    result = {}
    for k,v in pairs:
        if k in result:
            raise ValueError("重複した物理設定 "+k)
        result[k] = v
    return result


def read(path):
    if path.stat().st_size>65536:
        raise ValueError("物理設定が64 KiBを超えています")
    return json.loads(path.read_text("utf-8-sig"),object_pairs_hook=unique)


def store(path,data):
    text = json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2)+"\n"
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        new = Path(tmp)/path.name
        new.write_text(text,"utf8")
        new.replace(path)


def identity(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,
                                     allow_nan=False,separators=(",",":")).encode()).hexdigest()


def project(folder):
    data = json.loads((folder/"project.json").read_text("utf-8-sig"),object_pairs_hook=unique)
    if not isinstance(data,dict) or not isinstance(data.get("character"),dict) or not data["character"]:
        raise ValueError("人物のある作品を選択してください")
    return data


def resolve(actor):
    if "from" in actor:
        from ..spec import borrow
        return borrow({"character":actor})[0]["character"]
    return actor


def character(folder):
    return resolve(project(folder)["character"])


def scene_key(raw):
    return identity({k:raw.get(k) for k in ("name","character","game","physics","world")})


def defaults(actor):
    return dict(version=1,character=identity(actor),sway=[],touch=[],layers={},volume=False,
                friction=0.,inertia=1.,depth_mm=6.,release_ms=60.)


def number(value,lo,hi):
    if type(value) not in (int,float) or not math.isfinite(value) or not lo<=value<=hi:
        raise ValueError(f"数値は {lo}〜{hi} の範囲です")
    return value


def names(values,allowed):
    if (not isinstance(values,list) or not all(isinstance(x,str) and x in allowed for x in values)
            or len(values)!=len(set(values))):
        raise ValueError("未対応または重複した物理項目があります")
    return values


def worn(value):
    """服の指定（部品名1つ、または名前の一覧）→ 名前の一覧"""
    return [value] if isinstance(value,str) else list(value)


def validate(profile,actor):
    if (not isinstance(profile,dict) or profile.keys()!=defaults(actor).keys()
            or type(profile["version"]) is not int or profile["version"]!=1
            or profile["character"]!=identity(actor)):
        raise ValueError("人物の設計または設定の版が違います。設定を見直してください")
    names(profile["sway"],SWAY)
    names(profile["touch"],LABELS)
    layers = profile["layers"]
    if not isinstance(layers,dict) or not set(layers)<=set(profile["touch"]+profile["sway"]):
        raise ValueError("着衣の指定には同じ部位の接触または揺れが必要です")
    for area,value in layers.items():
        if not isinstance(value,(str,list)) or not 1<=len(worn(value))<=MAX_WEAR:
            raise ValueError(f"衣服は部品名1つか、{MAX_WEAR}つまでの一覧で指定してください")
        if isinstance(value,list) and area in profile["touch"]:
            raise ValueError("接触で押す部位の衣服は1つだけ指定できます")
        for name in worn(value):
            if (not isinstance(name,str) or not name.strip() or len(name)>96 or
                    set(name.replace("{side}",""))&set("{}\r\n")):
                raise ValueError("衣服の部品名を確認してください")
        if len(set(worn(value)))!=len(worn(value)):
            raise ValueError("同じ衣服が重複しています")
    if type(profile["volume"]) is not bool:
        raise ValueError("体積保持は真偽値です")
    number(profile["friction"],0,2)
    if profile["friction"] and not layers:
        raise ValueError("摩擦には衣服が必要です")
    if profile["volume"] and not (profile["sway"] or profile["touch"]):
        raise ValueError("体積保持には演算する部位が必要です")
    number(profile["inertia"],.1,2)
    number(profile["depth_mm"],.5,12)
    number(profile["release_ms"],10,300)
    return profile


def load(folder):
    actor = character(folder)
    path = folder/PROFILE
    return validate(read(path),actor) if path.exists() else defaults(actor)


def save(folder,profile):
    store(folder/PROFILE,validate(profile,character(folder)))


def options(profile):
    result = [kind+"."+name for kind in ("sway","touch") for name in profile[kind]]
    for area in profile["layers"]:
        if area in profile["touch"]:
            result.append("layers."+area)
        if area in profile["sway"]:
            result.append("follow."+area)
    return result


def policy(profile,scene,allow,budget=3.,limit=3):
    names(allow,options(profile))
    if not allow or type(limit) is not int or not 1<=limit<=MAX_TARGETS:
        raise ValueError("採用する部位と件数上限を指定してください")
    if sum(key.startswith(("sway.","touch.")) for key in allow)>limit:
        raise ValueError("採用する演算がゲーム側の件数上限を超えています")
    for key in allow:
        kind,area = key.split(".")
        if ((kind=="layers" and "touch."+area not in allow)
                or (kind=="follow" and "sway."+area not in allow)):
            raise ValueError("衣服だけの採用はできません")
        if kind=="touch" and area in profile["layers"] and "layers."+area not in allow:
            raise ValueError("着衣の接触は衣服と併せて指定してください")
    return dict(version=1,scene=scene,approved=identity(profile),allow=allow,
                budget_ms=number(budget,.1,12),limit=limit)


def authorize(folder,allow,budget=3.,limit=3):
    """ゲーム設計者専用。制作設定の保存・AIの依頼処理からは呼ばない。"""
    raw = project(folder)
    profile = validate(read(folder/PROFILE),resolve(raw["character"]))
    store(folder/POLICY,policy(profile,scene_key(raw),allow,budget,limit))


def disable(folder):
    store(folder/POLICY,dict(version=1,allow=[]))


def approved(folder,actor,raw=None):
    """許可がない場合、人物プロファイルやメッシュを読まない。"""
    path = folder/POLICY
    if not path.exists():
        return None
    gate = read(path)
    if gate==dict(version=1,allow=[]):
        return None
    if not isinstance(gate,dict) or set(gate)!={"version","scene","approved","allow","budget_ms","limit"}:
        raise ValueError("ゲームの物理許可に不明な項目があります")
    profile = validate(read(folder/PROFILE),resolve(actor))
    scene = scene_key(project(folder) if raw is None else raw)
    if type(gate["version"]) is not int or gate!=policy(profile,scene,gate["allow"],gate["budget_ms"],gate["limit"]):
        raise ValueError("設計変更後のためゲームの物理許可を再確認してください")
    return profile,gate


def movie(profile):
    """制作専用。ゲーム側の許可は読まない。"""
    cfg = dict(enabled=bool(options(profile)),volume=profile["volume"])
    if profile["sway"]:
        cfg["fit"] = {("waist" if a=="skin" else a):dict(inertia=profile["inertia"])
                      for a in profile["sway"]}
    if profile["touch"]:
        cfg["hands"] = dict(areas=profile["touch"],max_mm=profile["depth_mm"],release_ms=profile["release_ms"])
    if profile["layers"]:
        cfg["clothing"] = sorted({n.replace("{side}",side) for v in profile["layers"].values()
                                  for n in worn(v) for side in "LR"})
        cfg["contact"] = dict(friction=profile["friction"])
    return cfg
