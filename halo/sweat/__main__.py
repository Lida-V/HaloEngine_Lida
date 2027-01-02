# Copyright (c) 2027 Lida
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from . import PARTS, Climate, simulate
from .art import Art
from .physics import Physics
from .glands import Detail

PRESETS = {
    "run": dict(climate=dict(air=34,rh=82,par=4.8),phases=[dict(seconds=1200)]),
    "rest": dict(climate=dict(air=24,rh=50,par=1.2)),
    "stress": dict(climate=dict(air=27,rh=60,par=1.3,stress=1),phases=[dict(seconds=300)]),
    "spicy": dict(climate=dict(air=28,rh=65,par=1.3,taste=1),phases=[dict(seconds=300)]),
    "recover": dict(climate=dict(air=34,rh=82,par=4.8),
                    phases=[dict(seconds=1200),dict(seconds=600,air=24,rh=50,par=1.25,wind=1.)])}


def save(body,out,settings):
    out.mkdir(parents=True,exist_ok=False)
    (out/"settings.json").write_text(json.dumps(settings,ensure_ascii=False,indent=2),"utf8")
    with (out/"regions.csv").open("w",encoding="utf-8-sig",newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["region","area_m2",*body.history[0]])
        for record in body.history:
            for i,name in enumerate(PARTS):
                writer.writerow([name,body.area[i],record["seconds"],
                                 *(v[i] for k,v in record.items() if k!="seconds")])


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m halo sweat",description="17部位の発汗計算と肌表面の描画")
    p.add_argument("project",nargs="?",help="作品フォルダ。省略すると計算のみ")
    p.add_argument("--gui",action="store_true",help="操作画面")
    p.add_argument("--check",action="store_true",help="ライブラリの試運転")
    source = p.add_mutually_exclusive_group()
    source.add_argument("--preset",choices=PRESETS,default="run")
    source.add_argument("--config",type=Path,help="体格と時系列のJSON")
    for name in Climate.__annotations__:
        p.add_argument("--"+name,type=float)
    p.add_argument("--minutes",type=float,help="一定条件での計算時間")
    p.add_argument("--mp40",choices=["walk","idle"],help="第1区間の発熱を標準素体の筋計算から求める")
    p.add_argument("--cue",choices=["rise","fade","beat"],help="見た目の汗量を下見動画の秒数に合わせて変化")
    p.add_argument("--region",action="append",default=[],metavar="head=1.5",help="部位別の見た目の汗量")
    p.add_argument("--out",type=Path,help="新規フォルダ")
    p.add_argument("--save-glands",action="store_true",help="最終コマの全汗腺をNPZに保存")
    p.add_argument("--save-state",action="store_true",help="最終コマの液滴・布・髪の状態をNPZに保存")
    p.add_argument("--pore",action="append",type=int,default=[],help="追跡する汗腺ID。複数指定可")
    p.add_argument("--wetmap",action="store_true",help="肌・毛髪・衣服内外の水分分布を描画")
    p.add_argument("--swatch",action="store_true",help="布だけの80 mm角の浸透試験")
    p.add_argument("--part",help="--swatch で使う materials の部品名")
    for name in (*Art.__annotations__,*Physics.__annotations__,*Detail.__annotations__):
        p.add_argument("--"+name,type=float)
    p.add_argument("--wetting",choices=("legacy","live","bake"),default="legacy",
                   help="濡れの計算を従来・軽量・高精度から選ぶ")
    p.add_argument("--wet-cache",action="store_true",help="全コマの滴を wet.hwc へ焼き込む")
    from .tears import Settings,MODES
    p.add_argument("--tears",choices=MODES,default="off",help="涙の演出")
    p.add_argument("--tears-only",action="store_true",help="演出用の汗を止めて涙だけ表示")
    p.add_argument("--tear-expression",choices=("neutral","sad","joy"),default="neutral",help="涙の下見の表情")
    for key,value in vars(Settings()).items():
        if key!="mode":
            p.add_argument("--tear-"+key.replace("_","-"),type=str if isinstance(value,str) else float,default=value)
    p.add_argument("--tear-wipe",choices=("off","left","right"),default="off",help="下見用の拭う手")
    p.add_argument("--pinch",action="store_true",help="懸垂滴の液橋と衛星滴")
    p.add_argument("--no-satellite",action="store_true",help="液橋の破断を保ち、衛星滴だけを抑制")
    p.add_argument("--neck-slow",type=float,default=1.,help="首が細る区間のみ時間を引き延ばす倍率")
    p.add_argument("--skin-measured",help="手首の前進角 skin / skin_wet または指定CSVの測定ID")
    p.add_argument("--skin-measurements",type=Path,help="肌の実測CSVを差し替える")
    p.add_argument("--wet-device",choices=("auto","cpu","gpu"),help="共通薄膜計算のデバイス")
    p.add_argument("--dry-hair",action="store_true",help="髪は濡らさない")
    p.add_argument("--dry-cloth",action="store_true",help="衣服は濡らさない")
    p.add_argument("--sweat-only",action="store_true",help="髪と服を両方保護")
    p.add_argument("--drip",choices=("off","auto","nose","chin"),default="off",help="顔から滴る位置")
    p.add_argument("--drop-mm",type=float,default=3.,help="離脱時の目標直径 mm")
    p.add_argument("--fill",type=float,default=.8,help="十分に濡れたときの成長時間 秒")
    p.add_argument("--bow",type=float,default=0.,help="下見での前傾角 °")
    p.add_argument("--floor",choices=("off","tile","wood","fabric"),default="off")
    p.add_argument("--floor-z",type=float,default=0.,help="水平床の高さ m")
    p.add_argument("--splash",type=float,default=1.,help="二次飛沫の強さ")
    p.add_argument("--shot",choices=("face","follow","floor"),default="face")
    p.add_argument("--look",choices=["real","toon","clay"])
    p.add_argument("--symbol",action="store_true",help="漫画の汗記号")
    p.add_argument("--seed",type=int,default=5)
    p.add_argument("--size",type=int,default=800)
    p.add_argument("--yaw",type=float,default=14.)
    p.add_argument("--framing",type=float,default=.70)
    p.add_argument("--video",action="store_true")
    p.add_argument("--fps",type=int,choices=(24,25,30,48,50,60),help="下見の映像fps")
    p.add_argument("--hz",type=int,default=0,choices=(0,96,100,120,150,192,200,240,300),
                   help="水と接触の計算Hz。映像fpsの整数倍。0は各コマで1回")
    p.add_argument("--scene-steps",type=int,choices=range(1,9),help="作品カットの1コマを指定回数に分割")
    p.add_argument("--motion",choices=("idle","walk","run","spin","jump"),help="下見の動き")
    p.add_argument("--scene",action="store_true",help="作品の動画カット・カメラ・背景を使用")
    p.add_argument("--seconds",type=float,default=3.,help="下見動画の秒数")
    p.add_argument("--timeline",type=float,help="生理計算の再生開始秒。省略時は最終状態から描画")
    p.add_argument("--rate",type=float,default=1.,help="映像1秒あたりの生理時間")
    from .sources import arguments,settings as water_settings
    arguments(p)
    from . import cleft
    cleft.arguments(p)
    args = p.parse_args(argv)
    from ..wetting import gpu
    if args.wet_device: gpu.configure(args.wet_device)
    if args.gui:
        from .desk import open_desk
        return open_desk(args.project,tear_start=args.tears_only,water_start=args.water_only)
    if args.check:
        print(json.dumps(simulate({"phases":[{"seconds":10}]}).summary()))
        return
    settings = (json.loads(args.config.read_text("utf-8-sig")) if args.config else
                json.loads(json.dumps(PRESETS[args.preset])))
    args.sources = water_settings(p,args,settings)
    args.chest = cleft.settings(p,args,settings)
    if "tears" in settings:
        import sys
        options = {token.split("=")[0] for token in (sys.argv[1:] if argv is None else argv)}
        values = settings.pop("tears")
        if not isinstance(values,dict): p.error("tears は設定オブジェクトです")
        for key,x in values.items():
            if key not in Settings.__annotations__ and key not in ("only","expression","wipe"):
                p.error(f"涙の不明な項目 {key}")
            dest = {"mode":"tears","only":"tears_only"}.get(key,"tear_"+key)
            if "--"+dest.replace("_","-") not in options: setattr(args,dest,x)
        if type(args.tears_only)!=bool or args.tear_expression not in ("neutral","sad","joy"):
            p.error("涙の only または expression")
    if args.tears_only and args.tears=="off": args.tears = "single"
    if args.tears_only: args.symbol = False
    if args.tear_wipe not in ("off","left","right"): p.error("涙の wipe は off / left / right")
    if args.tear_wipe!="off" and (args.scene or args.tears=="off"):
        p.error("手の自動演技は涙の下見用です。作品では作品の手を使います")
    if args.tears!="off":
        if not args.project or args.swatch: p.error("涙には人物の作品を指定してください")
        if args.tears_only and args.drip!="off": p.error("涙だけのときは汗の滴下位置を「なし」にしてください")
        try: Settings.read(args)
        except (TypeError,ValueError) as e: p.error(str(e))
        if args.tear_wipe_profile!="standard":
            from .wipe_fit import load_profile
            try: load_profile(args.tear_wipe_profile)
            except ValueError as e: p.error(str(e))
        if args.scene and args.tear_blink>=0: p.error("作品では作品の瞬きを使います")
        if args.wetting=="legacy": args.wetting = "live"
    if not (.5<=args.drop_mm<=8 and .1<=args.fill<=30 and 0<=args.bow<=85
            and -100<=args.floor_z<=100 and 0<=args.splash<=3):
        p.error("滴径0.5〜8 mm、成長0.1〜30秒、前傾0〜85°、床高±100 m、飛沫0〜3")
    if not 1<=args.neck_slow<=500 or (args.neck_slow!=1 and not args.pinch):
        p.error("--neck-slow は --pinch で1〜500倍")
    if args.no_satellite and not args.pinch: p.error("--no-satellite は --pinch と併用してください")
    if args.pinch and (args.drip=="off" or args.wetting=="legacy"):
        p.error("--pinch は --drip と --wetting live または bake を指定してください")
    if args.scene and (args.bow or args.shot!="face"):
        p.error("作品のカットでは作品側で前傾とカメラを指定してください")
    floor_view = (args.shot=="floor" and args.sources.enabled and args.sources.pool is None)
    if args.shot!="face" and (args.floor=="off" or (args.drip=="off" and args.tears=="off" and not floor_view)):
        p.error("追跡・床の下見には --drip または --tears と --floor を指定してください")
    if not args.project and (args.bow or args.drip!="off" or args.floor!="off"):
        p.error("前傾・滴下・床には人物を指定してください")
    if args.scene_steps and (not args.scene or args.hz):
        p.error("--scene-steps は --scene と組み合わせます。--hz との併用はできません")
    if args.scene and (args.fps or args.motion):
        p.error("--scene では作品の fps と動きを使用します")
    if args.pore and (min(args.pore)<0 or not args.project): p.error("人物と0以上の汗腺IDを指定してください")
    if not args.project and (args.wet_cache or args.wetting!="legacy"):
        p.error("--wet-cache と --wetting には作品フォルダを指定してください")
    if not args.project and (args.video or args.scene or args.symbol or args.save_glands
                             or args.save_state or args.wetmap or args.motion or args.fps):
        p.error("描画には作品フォルダが必要です")
    if not (.5<=args.seconds<=60
            and 256<=args.size<=4096 and args.size%2==0 and .06<=args.framing<=2
            and -360<=args.yaw<=360 and 0<args.rate<=7200 and args.seed>=0):
        p.error("描画条件が範囲外です。サイズは256〜4096の偶数")
    for category,cls in (("climate",Climate),("art",Art),("physics",Physics),("detail",Detail)):
        for key in cls.__annotations__:
            if getattr(args,key) is not None:
                settings.setdefault(category,{})[key] = getattr(args,key)
    if args.dry_hair or args.sweat_only: settings.setdefault("detail",{})["wet_hair"] = 0
    if args.dry_cloth or args.sweat_only: settings.setdefault("detail",{})["wet_cloth"] = 0
    if args.part and not args.swatch: p.error("--part は --swatch 用です")
    if args.swatch:
        if args.project or args.mp40: p.error("--swatch は作品を指定せずに実行してください")
        from .swatch import run
        out = args.out or Path("work/Sweat")/datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        return run(settings,out,args.part)
    if args.minutes is not None:
        settings["phases"] = [dict(seconds=args.minutes*60)]
    if args.cue:
        if args.scene: p.error("作品のカットでは art.keys で時刻を指定してください")
        art = settings.setdefault("art",{})
        if art.get("keys"): p.error("演出キーと --cue は両方指定できません")
        peak = art.get("amount",1.)
        points = {"rise":[(0,0),(.8,peak)],"fade":[(0,peak),(.95,0)],
                  "beat":[(0,0),(.35,peak),(.62,peak),(.95,0)]}[args.cue]
        art.update(amount=points[0][1],keys=[dict(time=t*args.seconds,amount=a) for t,a in points[1:]])
    for override in args.region:
        key,sep,value = override.partition("=")
        if not sep or key not in PARTS: p.error("部位指定は head=1.5 など")
        settings.setdefault("art",{}).setdefault("regions",{})[key] = float(value)
    if args.mp40:
        from .physics import standard_load
        phase = settings.setdefault("phases",[{"seconds":900}])[0]
        if args.par is not None or "muscle_W" in phase:
            p.error("筋発熱と手動負荷はどちらか一方を選択してください")
        phase.update(muscle_W=standard_load(args.mp40),par=1.)
    measured = None
    if args.skin_measurements and not args.skin_measured: p.error("肌の測定IDを --skin-measured で指定してください")
    if args.skin_measured:
        from ..wetting.calibrate import fit
        if not args.skin_measurements and args.skin_measured not in ("skin","skin_wet"):
            p.error("標準の肌は skin または skin_wet です")
        params = settings.setdefault("physics",{})
        try:
            measured = fit(args.skin_measured,args.skin_measurements,base=Physics(**params))
            params.update({k:float(getattr(measured.law,k)) for k in measured.identified})
            Physics(**params)
        except (ValueError,OSError) as e: p.error(str(e))
    body = simulate(settings)
    if (args.save_glands or args.pore) and not body.detail.density: p.error("汗腺密度を正にしてください")
    args.style = body.track.points[0].style
    if args.timeline is not None and not 0<=args.timeline<=body.time:
        p.error("再生開始秒が計算範囲外です")
    out = args.out or Path("work/Sweat")/datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    if args.tears!="off":
        settings["tears"] = dict(**vars(Settings.read(args)),only=args.tears_only,expression=args.tear_expression,wipe=args.tear_wipe)
    if args.project: settings["chest"] = vars(args.chest)
    if args.sources.enabled: settings["water"] = vars(args.sources)
    save(body,out,settings)
    result = dict(body.summary(),library="pythermalcomfort 4.9.1 + CoolProp 7.2.0",
                  physics=vars(body.physics),detail=vars(body.detail),output=str(out),options=vars(args))
    if args.project:
        from .render import render
        result.update(render(args,body,out))
        if result.get("credit"):
            (out/"CREDITS.txt").write_text(result["credit"]+"\n","utf8")
    if measured: result["calibration"] = measured.as_dict()
    result["wet_device"] = gpu.status()
    data = json.dumps(result,ensure_ascii=False,indent=2,default=str,allow_nan=False)
    (out/"summary.json").write_text(data,"utf8")
    print(data)


if __name__=="__main__":
    main()
