"""AP11。対話から得た街の制作条件を、自然文に戻さず既存の工程へ渡す。"""
from copy import deepcopy
import math

from . import scene_intent

_SCENE = scene_intent.describe()
_KEEP = sorted(set(_SCENE["keep"].values()))
_SOUNDS = sorted(set(_SCENE["sound"].values()))
_PARTICLES = sorted(set(_SCENE["vfx"].values()))
_TIMES = sorted(set(_SCENE["lighting"].values()))
_CAMERA_FLAGS = ("fixed","rear_follow","front")
_EFFECT_FLAGS = ("silent","no_music","no_vfx","full_frame")
_FLAGS = _CAMERA_FLAGS+_EFFECT_FLAGS
_OPTIONS = ("target","keep","lighting","vfx","amount","interval","intervals","layers","sounds","gain","levels",
            "only","exclude","frame_objects","reduce_overlap",*_FLAGS)


def describe():
    """機能一覧のための入力例。実行用のパスや保存先は受け取らない。"""
    example = dict(operation="scene.run",steps=[
        dict(kind="film",seconds=2,options=dict(motion="run",target="lida_face",keep=["outfit"],
            lighting="morning",layers=[dict(vfx="snow",amount=.5),dict(vfx="sakura",amount=1.)],
            sounds=["step","wind"],levels=dict(step=.75,wind=.5),no_music=True)),
        dict(kind="game",seconds=2.5)])
    from . import game_sequence
    return dict(example=example,steps="film と game を各1回まで、配列の順に実行。どちらか一方も可",
                game=dict(required=["kind","seconds"],seconds=[2,30],fps=60,
                          optional_options=["target"],target=["lida_face"],
                          verify_jump="任意の真偽値。移動に加えジャンプ入力を含む検査で腰の上昇を確認",
                          controls=game_sequence.describe()),
                film=dict(required=["kind","seconds","options"],seconds=[.25,30],fps=24,
                          minimum_seconds=dict(jump=1,turn=1),required_options=["motion"],
                          optional_options=list(_OPTIONS),motion=list(_SCENE["motion"]),
                          target=["lida_face"],keep=list(_KEEP),lighting=list(_TIMES),boolean=list(_FLAGS),
                          frame_objects=["tree","rock"],reduce_overlap=[True],
                          vfx=list(_PARTICLES),amount=list(_SCENE["amount"]),sounds=list(_SOUNDS),
                          interval=dict(unit="seconds",example=[.25,.75],fps=24),
                          intervals=dict(unit="seconds",example=[[0,.25],[.75,1]],fps=24),
                          gain=list(_SCENE["gain"])),
                constraints=[
                    "秒数は整数コマになる値。game は既存のゲームの実時間検査のみ。",
                    "歩行・走行の正面追従は front、後方追従は rear_follow。両者と fixed はどれか1つまで。",
                    "頭から靴まで・全身を画面に収める依頼は film.options.full_frame=true。人物の頂点が全コマで画面内か検査する。遮蔽解消は保証しない。大きさの維持には全身を検査済みの参照版と撮影方向の変更依頼が必要。",
                    "frame_objects は全身に加えて画面に収めたい木・岩の種類を配列で指定。指定種の配置物すべて。"
                    "full_frame:true と正面か後方からの追従が必要。風のある木も対象。見えにくいときは配置を保ちカメラの別案を比較。個体指定や重なり解消の保証は未対応。",
                    "重なりや隠れをなるべく減らす指定には film.options.reduce_overlap:true を追加。"
                    "対象は frame_objects の全種類。指定がなければ省略。重なりの上限や完全な解消は指定できない。",
                    "game.controls 指定時は区間の合計を seconds に指定（1〜30秒）。verify_jump とは併用不可。",
                    "target を省くと原本の人物を使用。keep に lighting を含めたら照明変更は不可。",
                    "粒子は vfx と任意の amount、または layers に同じ形式で各種1回まで。no_vfx と併用不可。",
                    "粒子ごとの interval は任意の [開始秒,終了秒]。出力コマの表示時刻が開始以上・終了未満の間だけ表示。"
                    "単一の vfx は options 直下、複数なら layers の各要素に指定。範囲は尺内で1コマ以上。",
                    "同じ粒子の複数の表示区間は interval の代わりに intervals:[[開始秒,終了秒],…]。"
                    "時間順で間に1コマ以上の空白を挟む。量は全区間共通で、同種の layers を複製しない。",
                    "音は sounds に指定。音量は共通の gain または個別の levels。silent と併用不可。",
                    "only は sounds と同じ音だけを許可し、exclude は禁止する音を指定。idle に step は不可。"])


def _fields(obj,required,optional,path):
    allowed = required|set(optional)
    if type(obj) is not dict or not required<=obj.keys() or not obj.keys()<=allowed:
        raise ValueError(f"{path} の必須項目または指定できる項目を確認してください")


def _number(value,limits,path):
    lo,hi = limits
    if type(value) not in (int,float) or not lo<=value<=hi:
        raise ValueError(f"{path} は {lo}〜{hi} の数値です")


def _one(value,allowed,path):
    if type(value) is not str or value not in allowed:
        raise ValueError(f"{path} に指定できる値は "+", ".join(allowed))


def _items(value,allowed,path):
    if type(value) is not list or not 1<=len(value)<=len(allowed):
        raise ValueError(f"{path} は1〜{len(allowed)}件の配列です")
    for item in value:
        _one(item,allowed,path)
    if len(set(value))!=len(value):
        raise ValueError(f"{path} に重複があります")


def _particles(opts,seconds):
    from .scene_effects import display_spans
    if "layers" in opts:
        layers = opts["layers"]
        if type(layers) is not list or not 1<=len(layers)<=len(_PARTICLES):
            raise ValueError("layers は効果ごとに1〜3件の配列です")
        if {"vfx","amount","interval","intervals"} & opts.keys():
            raise ValueError("単一の粒子指定と layers は併用できません")
        for layer in layers:
            _fields(layer,{"vfx"},{"amount","interval","intervals"},"layers")
            display_spans(layer,seconds)
        _items([layer["vfx"] for layer in layers],_PARTICLES,"layers.vfx")
        for layer in layers:
            _number(layer.get("amount",1.),_SCENE["amount"],"layers.amount")
    elif "vfx" in opts:
        _one(opts["vfx"],_PARTICLES,"vfx")
        _number(opts.get("amount",1.),_SCENE["amount"],"amount")
        display_spans(opts,seconds)
    elif {"amount","interval","intervals"} & opts.keys():
        raise ValueError("量・表示区間には vfx の指定が必要です")
    if opts.get("no_vfx") and ("layers" in opts or "vfx" in opts):
        raise ValueError("粒子の禁止と追加を同時に指定できません")


def _sounds(opts):
    for key in ("sounds","only","exclude"):
        if key in opts:
            _items(opts[key],_SOUNDS,key)
    sounds = set(opts.get("sounds",[]))
    if (sounds.intersection(opts.get("exclude",[])) or "only" in opts and set(opts["only"])!=sounds
            or sounds and opts.get("silent")):
        raise ValueError("指定した効果音が禁止・限定・無音の条件と競合しています")
    if "step" in sounds and opts["motion"]=="idle":
        raise ValueError("待機に足音は指定できません")
    if "gain" in opts or "levels" in opts:
        if not sounds or ("gain" in opts and "levels" in opts):
            raise ValueError("sounds を指定し、音量は全体か個別のどちらかを選んでください")
        if "gain" in opts:
            _number(opts["gain"],_SCENE["gain"],"gain")
        else:
            levels = opts["levels"]
            _fields(levels,set(),sounds,"levels")
            if not levels:
                raise ValueError("levels には音ごとの倍率を指定してください")
            for value in levels.values():
                _number(value,_SCENE["gain"],"levels")


def follow_mode(opts,motion):
    """構造化指示と実行計画で、追従の向きと固定の競合を同じ条件で検査する。"""
    for key in _CAMERA_FLAGS:
        if key in opts and type(opts[key]) is not bool:
            raise ValueError(f"{key} は真偽値です")
    scene_intent.validate_camera(opts,motion)
    if opts.get("front"):
        if opts.get("fixed") or opts.get("rear_follow") or motion not in ("walk","run"):
            raise ValueError("正面追従は歩行・走行の映像用です。固定カメラや後方追従と併用できません")
        return "front"
    if opts.get("rear_follow"):
        return "rear_follow"


def _film(opts,seconds):
    from . import scene_scale
    _fields(opts,{"motion"},(*_OPTIONS,"height_ratios"),"film.options")
    scene_scale.validate(opts,round(seconds*24))
    _one(opts["motion"],_SCENE["motion"],"motion")
    if opts["motion"] in ("jump","turn") and seconds<1:
        raise ValueError("ジャンプ・方向転換には1秒以上が必要です")
    for key in _EFFECT_FLAGS:
        if key in opts and type(opts[key]) is not bool:
            raise ValueError(f"{key} は真偽値です")
    if "reduce_overlap" in opts and (opts["reduce_overlap"] is not True or "frame_objects" not in opts):
        raise ValueError("reduce_overlap は frame_objects の全種類を対象に true だけを指定できます")
    if "frame_objects" in opts:
        from . import world_frame
        world_frame.validate(opts)
    else:
        follow_mode(opts,opts["motion"])
    if "target" in opts:
        _one(opts["target"],["lida_face"],"target")
    if "keep" in opts:
        _items(opts["keep"],_KEEP,"keep")
    if "lighting" in opts:
        _one(opts["lighting"],_TIMES,"lighting")
        if "lighting" in opts.get("keep",[]):
            raise ValueError("照明の変更と維持を同時に指定できません")
    _particles(opts,seconds)
    _sounds(opts)


def parse(request):
    """全工程を検査してから渡す。片方だけ有効な場合はどちらも開始しない。"""
    _fields(request,{"operation","steps"},(),"街の依頼")
    _one(request["operation"],["scene.run"],"operation")
    steps = request["steps"]
    if type(steps) is not list or not 1<=len(steps)<=2:
        raise ValueError("steps は映像とゲーム検査の1〜2件の配列です")
    seen = set()
    for step in steps:
        _fields(step,{"kind","seconds"},{"options","verify_jump","controls"},"steps")
        kind,seconds = step["kind"],step["seconds"]
        _one(kind,["film","game"],"kind")
        if kind in seen:
            raise ValueError("同じ種類の工程は1回までです")
        seen.add(kind)
        game = kind=="game"
        if "verify_jump" in step and (not game or type(step["verify_jump"]) is not bool):
            raise ValueError("verify_jump は game 工程の真偽値です")
        fps = 60 if game else 24
        minimum = 2 if game else .25
        if "controls" in step:
            if not game or "verify_jump" in step:
                raise ValueError("controls は game 工程だけに指定でき、verify_jump とは併用できません")
            minimum = 1
        _number(seconds,(minimum,30),kind+".seconds")
        if not math.isclose(seconds,round(seconds*fps)/fps,abs_tol=1e-8):
            raise ValueError(f"{fps}fpsの整数コマになる秒数を指定してください")
        if game:
            if "controls" in step:
                from . import game_sequence
                game_sequence.validate(step["controls"],seconds)
            if "options" in step:
                _fields(step["options"],{"target"},(),"game.options")
                _one(step["options"]["target"],["lida_face"],"target")
        else:
            _film(step.get("options"),seconds)
    return dict(steps=deepcopy(steps))


def choice(request):
    from .routing import Choice
    parsed = parse(request)
    named = any("target" in step.get("options",{}) for step in parsed["steps"])
    return Choice("scene.run",text=deepcopy(request),request=parsed,named=named,structured=True)
