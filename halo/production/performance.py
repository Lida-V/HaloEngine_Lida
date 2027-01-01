"""立ち演技の手足の固定、手首の最高点、出力した関節位置の照合。"""
from copy import deepcopy
import re

from ..core.coords import m_to_mm
# 長い計算後も、検査する側と呼ばれる側は同じ時点の版を使う。
from . import expressive_motion


_POINT = r"(?:[左右両](?:手|足)首?)"
_LOCK = re.compile(rf"({_POINT}(?:(?:と|や|・|、){_POINT})*)[はをも]?"
                   r"(?:固定(?:したまま|して|する|し|で)?|動かさずに?|動かさないで?|そのまま(?:にして|で)?|位置を変えずに?)")
_TIME = r"(?:(?:開始|最初|スタート|冒頭)から)?(?:(?P<time>\d+(?:\.\d+)?)秒(?:後|時点)?|(?P<frame>\d+)(?:コマ|フレーム)目?)"
_HAND = r"(?P<side>[左右])手首?"
_TOP = r"(?:一番|いちばん|最も)高(?:い位置に|く)"
_END = r"(?:ように(?:して|作って|制作して|する)?|にして|に置いて|で|に)?"
_NUM = r"[+-]?\d+(?:\.\d+)?"
_XYZ = re.compile(rf"世界座標\(({_NUM})[,、]({_NUM})[,、]({_NUM})\)m")
_HIGH = [
    re.compile(rf"{_TIME}[でに]{_HAND}の最高点[をは]世界座標\((?P<x>{_NUM})/(?P<y>{_NUM})/(?P<z>{_NUM})\)mにして"),
    re.compile(rf"{_TIME}[でに]{_HAND}[がをは](?:{_TOP}(?:なる|上げて|上げる|して)|最高点に(?:達する|して)){_END}"),
    re.compile(rf"{_HAND}(?:の最高点[はをが]?|が{_TOP}なるの[はが]){_TIME}(?:のところ|の時点)?{_END}"),
    re.compile(rf"{_TIME}[でに]{_HAND}(?:の(?:最高点|高さ)[はを]|[をは](?:高さ)?)"
               rf"(?P<height>\d+(?:\.\d+)?)(?P<unit>mm|ミリ|cm|センチ|m)(?:まで上げて|にして|になる|に上げて){_END}"),
]
_JOINT = {"手":"Hand","足":"Foot"}
_HANDS = {"left":"Hand.L","right":"Hand.R"}
_ALLOWED = {kind+"."+side for kind in _JOINT.values() for side in "LR"}
_LIMIT_MM = 1.


def group_coordinates(text):
    """世界座標の3成分を囲む括弧内の読点だけを、指示の区切りから除く。"""
    return _XYZ.sub(r"世界座標(\1/\2/\3)m",text)


def mentioned(text):
    return _LOCK.search(text) or any(p.search(text) for p in _HIGH)


def read(text, motion):
    """1節ずつ消費。手の左右や時刻を補わず、未対応の文は呼び出し側で保留する。"""
    if m := _LOCK.match(text):
        locks = motion.setdefault("constraints",{}).setdefault("lock",[])
        for side,kind in re.findall(r"([左右両])([手足])",m[1]):
            locks.extend(_JOINT[kind]+"."+s for s in {"左":"L","右":"R","両":"LR"}[side])
        return m
    for pattern in _HIGH:
        if m := pattern.match(text):
            table = motion.setdefault("constraints",{})
            if "highest" in table:
                raise ValueError("手の最高点は1か所だけ指定してください")
            h = dict(part="Hand.L" if m["side"]=="左" else "Hand.R")
            h.update(dict(time=float(m["time"])) if m["time"] else dict(frame=int(m["frame"])))
            if "x" in m.groupdict():
                h["goal"] = [float(m[axis]) for axis in "xyz"]
            if "height" in m.groupdict():
                h["height_m"] = float(m["height"])/{"m":1,"cm":100,"センチ":100,"mm":1000,"ミリ":1000}[m["unit"]]
            table["highest"] = h
            return m


def opposite_lock(o):
    """手振りと反対の手だけを固定し、支持足や世界座標の目標を指定していない。"""
    hand = {"left":"Hand.R", "right":"Hand.L"}.get(o.get("wave"))
    return bool(hand and not o.get("protect") and o.get("constraints")=={"lock":[hand]})


def validate(o):
    c = o["constraints"]
    if type(c) is not dict or not c or c.keys()-{"lock","highest"}:
        raise ValueError("constraints には lock、highest の一方または両方を指定してください")
    if o.get("edits") or (o.get("refine") and not opposite_lock(o)):
        raise ValueError("固定・最高点指定と直接編集は併用できません。自動接地との併用は反対の手だけを固定した保護コマなしの手振りに限ります")
    locked = c.get("lock",[])
    if ("lock" in c and (type(locked) is not list or not locked or
            any(type(x) is not str or x not in _ALLOWED for x in locked) or len(set(locked))!=len(locked))):
        raise ValueError("lock は重複のない Hand.L、Hand.R、Foot.L、Foot.R の一覧です")
    hand = _HANDS.get(o.get("wave"))
    if not hand and not o.get("bow"):
        raise ValueError("手足の固定には手振りか会釈を指定してください")
    if hand in locked:
        raise ValueError("振る手と固定する手が同じです")
    if "highest" not in c:
        return
    h = c["highest"]
    if (type(h) is not dict or h.keys()-{"part","frame","time","height_m","goal"}
            or not hand or h.get("part")!=hand or "peak" in o):
        raise ValueError("highest は振る手と同じ part に指定し、前腕の peak とは分けてください")
    if (len(h.keys() & {"frame","time"})!=1 or
            "frame" in h and (type(h["frame"]) is not int or h["frame"]<0) or
            "time" in h and (type(h["time"]) not in (float,int) or not 0<=h["time"]<=120)):
        raise ValueError("最高点の時刻は開始からの秒数 time または通しコマ frame で指定してください")
    if "height_m" in h and ("goal" in h or type(h["height_m"]) not in (int,float) or not -600<=h["height_m"]<=600):
        raise ValueError("height_m は世界座標の高さ[m]です。goal とは併用できません")
    if "goal" in h and (type(h["goal"]) is not list or len(h["goal"])!=3 or
            any(type(x) not in (float,int) or not -600<=x<=600 for x in h["goal"])):
        raise ValueError("goal には世界座標の XYZ [m] を指定してください")


def resolve(o, fps):
    c = deepcopy(o["constraints"])
    h = c.get("highest",{})
    if "time" in h:
        n = h.pop("time")*fps
        if abs(n-round(n))>1.e-7:
            raise ValueError("手首が最高点に達する時刻は整数コマになる秒数で指定してください")
        h["frame"] = round(n)
    return c


def measure(c, points, fps):
    """初期位置からのずれと最高点を全コマで照合。支持足と床の距離は別に判定する。"""
    import numpy as np
    issues = []
    locks = list(c.get("lock",[]))
    from ..motion_studio import fingers
    locks += ["Toes."+part[-1] for part in locks if part.startswith("Foot.")]
    for hand in c.get("lock",[]):
        if hand.startswith("Hand."):
            for finger in fingers.NAMES:
                locks.extend(b for b in fingers.bones(finger+"."+hand[-1]) if b in points)
    result = dict(lock_max_mm={},limit_mm=_LIMIT_MM,issues=issues)
    for name in locks:
        p = points[name]
        dev = float(m_to_mm(np.linalg.norm(p-p[0],axis=1).max()))
        if not np.isfinite(dev):
            raise ValueError(name+" の位置を計測できません")
        result["lock_max_mm"][name] = dev
        if dev>_LIMIT_MM:
            issues.append(f"{name} の固定位置からのずれが最大{dev:.4f} mmです")
    if "highest" in c:
        h = c["highest"]
        p = points[h["part"]]
        frame = h["frame"]
        if not np.isfinite(p).all() or not 0<=frame<len(p):
            raise ValueError("手首の最高点を計測できません")
        z = p[:,2]
        peak = int(z.argmax())
        actual = dict(part=h["part"], requested_frame=frame, frame=peak, time=peak/fps,
                      position_m=p[peak].tolist(), lift_mm=float(m_to_mm(z[peak]-z[0])))
        # 先頭から静止、あるいは指定コマの後も同じ高さが続く場合は時刻を保証しない。
        if peak!=frame or np.count_nonzero(z==z[peak])!=1:
            issues.append("手首の最高点が指定コマだけに現れません")
        if "goal" in h or "height_m" in h:
            diff = np.linalg.norm(p[frame]-h["goal"]) if "goal" in h else abs(z[frame]-h["height_m"])
            actual["error_mm"] = float(m_to_mm(diff))
            if actual["error_mm"]>_LIMIT_MM:
                issues.append(f"指定コマの手首が目標位置から{actual['error_mm']:.4f} mmずれています")
        result["highest"] = actual
    return result


def verify(path, job, record):
    """前腕の回転や演技の設定値ではなく、GLBから復元した世界座標と時刻を検査する。"""
    import numpy as np
    from ..core.coords import glb_to_world
    from ..core.glb import Glb
    from ..core.replay import Replay
    request = job["direct"]
    o = (request["steps"][-1] if request["operation"]=="actor.motion" else request)["options"]
    fps,frames = job["timing"]["fps"],job["timing"]["frames"]
    replay = Replay(path)
    if (frames!=replay.frames or frames!=record["frames"] or fps!=record["fps"] or
            not np.allclose(replay.times,np.arange(frames)/fps,atol=1.e-5,rtol=0)):
        raise ValueError("手足を検査するGLBの時刻が計画と異なります")
    g = Glb(path)
    bind = np.linalg.inv(g.acc(g.j["skins"][0]["inverseBindMatrices"]).reshape(-1,4,4).transpose(0,2,1))
    positions = glb_to_world((replay.matrices@bind)[...,:3,3])
    points = {name:positions[:,i] for i,name in enumerate(replay.bones)}
    c = resolve(o,fps) if "constraints" in o else {}
    try:
        result = measure(c,points,fps)
        if "wave_size" in o or "mouth" in o:
            cut = record["cuts"][o.get("shot",0)]
            if o.get("wave"):
                result["wave"] = expressive_motion.wave(o["wave"],job["studio"]["edits"],
                    record["direct"]["edits"],points,replay,cut[0],result["issues"],small="wave_size" in o)
            if "mouth" in o:
                result["mouth"] = expressive_motion.mouth(o["mouth"],replay,cut,result["issues"])
    except KeyError as exc:
        raise ValueError(f"演技を確認する骨・表情または記録がありません {exc}") from exc
    if o.get("smile") and "mouth" not in o:
        from ..film_review import opening
        smile = result["smile"] = opening.measure(replay,record)
        if smile["mouthSmile"] is None or not smile["strength"]>.1:
            result["issues"].append("笑顔の変化を確認できません")
    result.update(ok=not result["issues"],frames=frames,fps=fps)
    return result
