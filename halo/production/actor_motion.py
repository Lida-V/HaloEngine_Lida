"""AP11。人物の設計を次の動作編集へ渡し、一つの制作・復元単位にまとめる。"""
from copy import deepcopy

from . import actor_intent, actor_request, motion_request


def describe():
    return dict(example=dict(operation="actor.motion",target="lida_face",steps=[
            dict(operation="actor.create",options=dict(eyes=dict(iris="#35869A"),spin=False,
                 keep=["body","hair"],protect=[0])),
            dict(operation="motion.edit",options=dict(wave="left",peak=13,smile=True,keep=["outfit"],
                 edits=[dict(part="Head",method="joint",turn=[0,6,0],frame=8,range=[2,14],hold=[7,9])]))]),
        required=["operation","steps"],target=["lida_face"],steps=["actor.create","motion.edit"],
        constraints=[
            "steps に人物制作、動作編集の2依頼をこの順に指定。同じ人物に対する1回の制作と検査になる。",
            "各工程の options は --find actor.create と --find motion.edit を参照。target は省略時に元作品の主役。",
            "keep と protect は両方の工程で有効。video と views は明示した値を優先し、工程間の矛盾は拒否。",
            "カットは人物制作で確定する。カットのない作品では動作編集の seconds で立ち姿の長さを指定できる。",
            "新規の立ち姿は手振り・会釈が既定0.75秒、bow_after_wave=true なら2秒、その他の直接編集は2秒。複数カットの演技には shot が必要。",
            "編集は制作後の通しコマで指定。既存のカメラ・表情を保護する。"])


def choice(request):
    from .routing import Choice
    if (type(request) is not dict or request.keys()-{"operation","target","steps"}
            or request.get("operation")!="actor.motion" or request.get("target","lida_face")!="lida_face"
            or type(request.get("steps")) is not list or len(request["steps"])!=2):
        raise ValueError("actor.motion は actor.create、motion.edit の2工程を順に指定してください")
    first,second = request["steps"]
    a,b = actor_request.parse(first),motion_request.choice(second).request
    keep = list(dict.fromkeys(a.get("keep",[])+b.get("keep",[])))
    actor_intent.check_keep(dict(a,keep=keep))
    for key in ("video","views"):
        if key in a and key in b and a[key]!=b[key]:
            raise ValueError(key+" の出力指定が工程間で矛盾しています")
    if "seconds" in b and ("sequence" in a or "seconds" in a or a.get("motion","idle")!="idle"):
        raise ValueError("尺は人物のカットと動作編集の一方で指定してください")
    return Choice("actor.motion",text=deepcopy(request),request=dict(steps=deepcopy(request["steps"]),keep=keep),
                  named=any("target" in r for r in (request,first,second)),structured=True)


def convert(raw,request):
    """設計上で全工程を先に検査。形と動きの両方を含む通常の人物制作計画へ展開する。"""
    selected = choice(request)
    first,second = selected.request["steps"]
    a,b = first["options"],second["options"]
    if selected.named:
        first["target"] = second["target"] = "lida_face"
    if selected.request["keep"]:
        a["keep"] = b["keep"] = selected.request["keep"]
    protected = sorted(set(a.get("protect",[])+b.get("protect",[])))
    if protected:
        a["protect"] = b["protect"] = protected
    for key in ("video","views"):
        if key in a:
            b[key] = a[key]
    # 先に立ち姿の尺を確定し、保護コマ・演技の範囲を同じ時間軸で判定する。
    movie = raw.get("movie",{}) if type(raw) is dict else None
    if type(movie) is not dict:
        raise ValueError("人物作品の movie を確認してください")
    if not movie.get("shots") and "sequence" not in a and a.get("motion","idle")=="idle":
        fps = movie.get("fps",24)
        if "seconds" in b and type(fps) is int and 8<=fps<=60:
            frames = b["seconds"]*fps
            if abs(frames-round(frames))>1.e-7:
                raise ValueError("秒数は整数コマになる値を指定してください")
        a.setdefault("motion","idle")
        a.setdefault("seconds",motion_request.idle_seconds(b))
        a.setdefault("camera","front")
        b.pop("seconds",None)
    design = actor_request.prepare(raw,first)
    intermediate,_ = actor_intent.convert(raw,design)
    final,edit = motion_request.convert(intermediate,second)
    # 復元・再制作でも元の人物から同じ変更を作れるよう、展開後の依頼を記録する。
    expanded = {**design,**edit["expanded_request"]}
    model,info = actor_intent.convert(raw,expanded)
    if model!=final or info["studio"]!=edit["studio"]:
        raise ValueError("人物制作と動作編集のカット、出力、または設計が一致しません")
    return model,info,expanded
