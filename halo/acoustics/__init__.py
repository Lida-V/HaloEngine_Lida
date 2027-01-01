"""音響の設計。設定なしの作品では従来の再生と movie.audio を使う。"""
import json
import math
import re
from pathlib import Path

BUSES = ("physics", "actor", "environment", "effects", "game", "bgm")
# 基準寸法20cmでの共振周波数、振幅が1/eになる秒数、摩擦の帯域上端
PRESETS = {"metal": (720, .29, 8800), "wood": (340, .063, 3800),
           "glass": (1230, .21, 10700), "stone": (510, .032, 5600),
           "rubber": (110, .019, 1300)}
GAME = ("get", "stomp", "hurt", "win", "lose")
KINDS = ("hit", "slide", "roll", "step", "land", "cloth", "gear", "splash", "clip", *GAME,"blast","debris")


def bus(name):
    if name == "bgm": return "bgm"
    if name in ("wind", "leaves", "rain", "water"): return "environment"
    if name.startswith(("step_", "land_")) or name == "gear" or name.startswith("cloth"): return "actor"
    return "game"


def fields(obj, names, path):
    if not isinstance(obj, dict): raise ValueError(f"{path}: JSONオブジェクトを指定してください")
    for k in obj:
        if k not in names: raise ValueError(f"{path}.{k}: 未定義です。使用可能 {', '.join(names)}")


def num(v, path, lo=0, hi=4):
    if type(v) not in (float, int) or not lo <= v <= hi or not math.isfinite(v):
        raise ValueError(f"{path}: {lo}〜{hi} の有限な数を指定してください")
    return v


def vector(v, path):
    if not isinstance(v, list) or len(v) != 3: raise ValueError(f"{path}: [x,y,z] が必要です")
    return [num(x, path, -1e6, 1e6) for x in v]


def request(clip):
    return dict(caption=dict(description=clip["prompt"]), seconds=clip["seconds"])


NOISE_BANDS = (0,120,250,500,1000,1500,2000,3000,4000,6000,8000,12000,16000)


def measured_path(folder,name):
    if not isinstance(name,str) or not re.fullmatch(r"[\w-]{1,64}",name) or name in PRESETS:
        raise ValueError("推定材質には既定材質と異なる英数字・_・-の名前を指定してください")
    return Path(folder)/"sounds"/"materials"/(name+".json")


def check_measurement(m):
    """音響材質の基本情報・測定区間・共鳴成分を外部ライブラリなしで確認する。"""
    fields(m,("version","size","hits","seconds","modes","noise","level","spectrum","broad","microphones",
              "metal_bands","modal_levels","spatial_bands","calibration_db","calibration_weight"),"測定材質")
    if m.get("version")!=1: raise ValueError("未対応の測定材質です")
    num(m.get("size"),"size",.001,1000)
    num(m.get("seconds"),"seconds",.1,2.)
    hits=m.get("hits")
    if not isinstance(hits,list) or not 1<=len(hits)<=32: raise ValueError("測定区間が必要です")
    for t in hits: num(t,"hits",0,86400)
    modes=m.get("modes")
    if not isinstance(modes,list) or not 1<=len(modes)<=24: raise ValueError("共鳴成分は1〜24個")
    for item in modes:
        if not isinstance(item,list) or len(item)!=3: raise ValueError("共鳴成分の列数が異なります")
        num(item[0],"周波数",40,18000)
        num(item[1],"減衰秒",.003,3)
        num(item[2],"振幅",0,8)
    n=m.get("level")
    if not isinstance(n,list) or not 12<=len(n)<=400: raise ValueError("音量推移の長さを確認してください")
    return modes, n


def check_bus_settings(cfg):
    """配布前にも検査する音響の項目名・出力設定・系統別音量。"""
    fields(cfg, ("mix","materials","assign","rigid","clips","events","space","seed","actor",
                 "environment","gear","device","movie","barriers","elastic","water_detail","cloth_motion",
                 "cloth_parts","gear_parts","contacts","bubble_energy","weak_hits","measured","resonators","processors",
                 "fabric","footwear","gait","flow_accent","vfx_audio","realtime","hearing"), "sound")
    if "hearing" in cfg:
        from .hearing.presets import validate as validate_hearing
        validate_hearing(cfg)
    if type(cfg.get("vfx_audio",False))!=bool: raise ValueError("vfx_audio は真偽値")
    for k in ("actor","environment","movie"):
        if type(cfg.setdefault(k, True)) is not bool: raise ValueError(f"sound.{k}: true / false")
    if cfg.setdefault("device","cpu") not in ("cpu","cuda"): raise ValueError("sound.device: cpu / cuda")
    if type(cfg.setdefault("seed", 1)) is not int or cfg["seed"] < 0: raise ValueError("sound.seed: 0以上の整数")
    num(cfg.setdefault("gear",0), "sound.gear")
    mix = cfg.setdefault("mix",{})
    fields(mix, ("master", *BUSES), "sound.mix")
    for k,v in mix.items(): num(v, "sound.mix."+k)


def check_event(e, p, clips):
    """時刻・位置・音量と効果音の参照を検査。材質と実ファイルは呼び出し側で照合。"""
    fields(e,("t","kind","pos","velocity","material","gain","size","clip","ground","local","axis","priority",
              "speed","hardness","support","contact_ms","range","directivity","facing","duration","in","blend",
              "fabric","footwear","gait","extent","hear"),p)
    if "hear" in e:
        from .hearing.presets import tone
        tone(e["hear"],p+".hear")
    for key,lo,hi in (("speed",0,1000),("hardness",0,1),("contact_ms",.01,50),("extent",0,1000)):
        if key in e: num(e[key],key,lo,hi)
    if type(e.get("priority",1))!=int or not 0<=e.get("priority",1)<=9: raise ValueError(p+".priority: 0〜9の整数")
    if e.get("kind") not in KINDS: raise ValueError(p+".kind: "+", ".join(KINDS))
    if e["kind"]=="clip" or "clip" in e:
        if not isinstance(e.get("clip"),str) or e["clip"] not in clips: raise ValueError(p+".clip: 登録した音源名が必要です")
    if e.get("ground","stone") not in ("grass","dirt","stone","sand","snow"): raise ValueError(p+".ground: 未定義の地面")
    num(e.get("t"),p+".t",0,86400)
    num(e.get("size",.2),p+".size",.001,1000)
    num(e.get("gain",1),p+".gain")
    for k in ("pos","velocity","local","axis"):
        if k in e: vector(e[k],p+"."+k)
    if "axis" in e and not any(e["axis"]): raise ValueError(p+".axis: 0以外の方向が必要です")


def check_clip(name, c):
    """音響の読込と配布前検査で使う。省略した設定を補う。"""
    p="sound.clips."+name
    if not re.fullmatch(r"[\w-]{1,64}",name): raise ValueError(p+": 英数字、文字、_、- を使用してください")
    fields(c,("prompt","seconds","gain","on","trim","mode","candidate"),p)
    if type(c.get("candidate",False))!=bool or (c.get("candidate") and "on" in c):
        raise ValueError("候補の自動発音はできません")
    if "prompt" in c or "seconds" in c:
        if not isinstance(c.get("prompt"),str) or not c["prompt"].strip(): raise ValueError(p+".prompt: 効果音の説明が必要です")
        t=num(c.get("seconds"),p+".seconds",.1,180)
        if abs(round(t,1)-t)>1e-8: raise ValueError(p+".seconds: 0.1秒単位")
    num(c.setdefault("gain",1),p+".gain")
    num(c.setdefault("trim",0),p+".trim",0,180)
    if c.setdefault("mode","layer") not in ("layer","replace"): raise ValueError(p+".mode: layer / replace")
    if "on" in c and c["on"] not in KINDS[:8]: raise ValueError(p+".on: "+", ".join(KINDS[:8]))


def load(folder, *, plan=False, design=None):
    folder = Path(folder)
    path = folder / "sound.json"
    if design is None and not path.is_file(): return None
    cfg = json.loads(path.read_text("utf-8-sig") if design is None else json.dumps(design))
    check_bus_settings(cfg)
    if cfg.get("vfx_audio"):
        from .production import cues
        spec=json.loads((folder/"project.json").read_text("utf-8-sig"))
        cfg.setdefault("events",[]).extend(cues(spec))
    num(cfg.get("flow_accent",0),"flow_accent",0,4)
    if type(cfg.setdefault("weak_hits",False))!=bool: raise ValueError("sound.weak_hits: true / false")
    contacts=cfg.setdefault("contacts",[])
    if not isinstance(contacts,list): raise ValueError("sound.contacts: 配列が必要です")
    seen=set()
    for c in contacts:
        fields(c,("a","b","kind","friction","gap","gain"),"sound.contacts")
        if any(not isinstance(c.get(k),str) or not c[k] for k in ("a","b")):
            raise ValueError("sound.contacts: a と b の部品名が必要です")
        pair=frozenset([c["a"],c["b"]])
        if len(pair)!=2 or pair in seen: raise ValueError("sound.contacts: 部品の組が重複しています")
        seen.add(pair)
        if c.setdefault("kind","cloth") not in ("cloth","gear"): raise ValueError("contacts.kind: cloth / gear")
        num(c.setdefault("friction",.45),"contacts.friction",0,2)
        num(c.setdefault("gap",.003),"contacts.gap",.00001,.03)
        num(c.setdefault("gain",1),"contacts.gain")
    num(cfg.setdefault("bubble_energy",0),"sound.bubble_energy",0,1)
    for k in ("cloth_parts","gear_parts"):
        names=cfg.setdefault(k,[])
        if not isinstance(names,list) or any(not isinstance(n,str) or not n for n in names) or len(names)!=len(set(names)):
            raise ValueError(f"sound.{k}: 重複のない部品名の配列が必要です")
    num(cfg.setdefault("cloth_motion",0),"sound.cloth_motion")
    water=cfg.setdefault("water_detail",0)
    if type(water)!=int or not 0<=water<=64: raise ValueError("sound.water_detail: 0〜64の整数")
    if cfg["bubble_energy"] and not water: raise ValueError("bubble_energy は water_detail の指定が必要です")
    space = cfg.setdefault("space",{})
    fields(space, ("ref","doppler","room","decay","wet","transmission","geometry","tracking","head_radius","paths","hrtf","bounces","mesh_edges",
                   "zones","portals","surfaces","edge_paths"), "sound.space")
    if "hearing" in cfg:
        space["tracking"]=True
        from .hearing.presets import resolve as listening
        if listening(cfg["hearing"])["simulate"] is not None: space.setdefault("geometry",True)      # 計算した空間では壁の遮りも形から求める
    for k in ("tracking","paths","mesh_edges"):
        if type(space.setdefault(k,False))!=bool: raise ValueError(f"sound.space.{k}: true / false")
    if type(space.setdefault("bounces",1))!=int or space["bounces"] not in (1,2):
        raise ValueError("sound.space.bounces: 1 または 2")
    if (space["bounces"]==2 or space["mesh_edges"]) and not space["paths"]:
        raise ValueError("sound.space.paths を有効にしてください")
    num(space.setdefault("head_radius",0),"sound.space.head_radius",0,.2)
    if space.setdefault("hrtf","off") not in ("kemar","off") or (space["hrtf"]=="kemar" and space["head_radius"]):
        raise ValueError("sound.space.hrtf: off または kemar。kemar では head_radius を省いてください")
    if type(space.setdefault("geometry",False)) is not bool: raise ValueError("sound.space.geometry: true / false")
    if space["mesh_edges"] and not space["geometry"]: raise ValueError("mesh_edges には geometry が必要です")
    from .rooms import validate as validate_rooms
    validate_rooms(space)
    for k,default,lo,hi in (("ref",2,.01,1000),("doppler",1,0,2),("room",6,1,100),
                            ("decay",.65,.05,6),("wet",0,0,1),("transmission",.28,0,1)):
        num(space.setdefault(k,default),"sound.space."+k,lo,hi)
    for k in ("materials","assign","clips","elastic"):
        if not isinstance(cfg.setdefault(k,{}),dict): raise ValueError(f"sound.{k}: 名前と設定の辞書が必要です")
    for k in ("barriers","events"):
        if not isinstance(cfg.setdefault(k,[]),list): raise ValueError(f"sound.{k}: 配列が必要です")
    for i,b in enumerate(cfg["barriers"]):
        p=f"sound.barriers[{i}]"
        fields(b,("min","max","transmission","reflection","velocity","absorption"),p)
        absorption=b.setdefault("absorption",[0.,0.,0.])
        if not isinstance(absorption,list) or len(absorption)!=3: raise ValueError(p+".absorption: 低・中・高の3値")
        for v in absorption: num(v,p+".absorption",0,1)
        vector(b.setdefault("velocity",[0,0,0]),p+".velocity")
        num(b.setdefault("reflection",.55),p+".reflection",0,1)
        lo,hi=(vector(b.get(k),p+"."+k) for k in ("min","max"))
        if any(a>=z for a,z in zip(lo,hi)): raise ValueError(p+": min < max が必要です")
        num(b.setdefault("transmission",space["transmission"]),p+".transmission",0,1)
    mats=dict(PRESETS)
    for name,m in cfg["materials"].items():
        p="sound.materials."+name
        fields(m,("hz","decay","rough"),p)
        mats[name]=tuple(num(m.get(k),p+"."+k,a,b) for k,a,b in
                         (("hz",30,12000),("decay",.003,2),("rough",200,19000)))
    from .elastic import validate
    for name,m in cfg["elastic"].items():
        validate(m,"sound.elastic."+name)
        mats.setdefault(name,(720,m["decay"],8000))
    names=cfg.get("measured",[])
    if not isinstance(names,list): raise ValueError("sound.measured: 推定材質名の配列が必要です")
    cfg["measured"]={}
    for name in names:
        from .measured import filename,validate as validate_measured
        file=filename(folder,name)
        if name in mats: raise ValueError("sound.measured: 既存の材質名と重複しています")
        if not file.is_file(): raise ValueError(f"sound.measured: {name} の測定ファイルがありません")
        m=validate_measured(json.loads(file.read_text("utf-8-sig")))
        cfg["measured"][name]=m
        mats[name]=(*m["modes"][0][:2],8000)
    from .resonator import register
    register(cfg,mats)
    cfg["materials"]=mats
    if "rigid" in cfg:
        from ..physics import RigidWorld
        if not isinstance(cfg["rigid"],dict): raise ValueError("sound.rigid: 剛体の設計を指定してください")
        try: world=RigidWorld.from_spec(cfg["rigid"])
        except (ValueError,TypeError,KeyError) as e: raise ValueError(f"sound.rigid: {e}") from e
        if not 1/2000 <= world.dt <= .05: raise ValueError("sound.rigid.dt: 0.0005〜0.05 秒")
        bodies={b.name for b in world.bodies}
    else: bodies=set()
    for k,v in cfg["assign"].items():
        if k not in bodies or not isinstance(v,str) or v not in mats:
            raise ValueError(f"sound.assign.{k}: 剛体名と材質名を確認してください")
    for name,c in cfg["clips"].items():
        check_clip(name, c)
        p="sound.clips."+name
        if not plan and not c.get("candidate") and not (folder/"sounds"/"cues"/(name+".wav")).is_file():
            raise ValueError(p+f": sounds/cues/{name}.wav がありません。halo audio --import-wav で登録してください")
    for i,e in enumerate(cfg["events"]):
        p=f"sound.events[{i}]"
        check_event(e, p, cfg["clips"])
        from .resonator import SUPPORT
        if "support" in e and e["support"] not in SUPPORT: raise ValueError("support が不正です")
        if "clip" in e:
            if cfg["clips"][e["clip"]].get("candidate") and not (folder/"sounds"/"cues"/(e["clip"]+".wav")).is_file():
                raise ValueError("未登録の候補は採用できません")
        if not isinstance(e.get("material","metal"),str) or e.get("material","metal") not in mats: raise ValueError(p+".material: 未定義の材質")
    from .production import validate as validate_production
    if not isinstance(cfg.get("processors",{}),dict): raise ValueError("processors は系統ごとの辞書")
    validate_production(cfg)
    from .realtime import settings
    settings(cfg)
    return cfg
