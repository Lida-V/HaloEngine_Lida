# Copyright (c) 2027 Lida
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from . import PARTS, Climate, simulate
from .art import Art
from .physics import Physics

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
    p.add_argument("--region",action="append",default=[],metavar="head=1.5",help="部位別の見た目の汗量")
    p.add_argument("--out",type=Path,help="新規フォルダ")
    for name in (*Art.__annotations__,*Physics.__annotations__):
        p.add_argument("--"+name,type=float)
    p.add_argument("--look",choices=["real","toon","clay"])
    p.add_argument("--symbol",action="store_true",help="漫画の汗記号")
    p.add_argument("--seed",type=int,default=5)
    p.add_argument("--size",type=int,default=800)
    p.add_argument("--yaw",type=float,default=14.)
    p.add_argument("--framing",type=float,default=.70)
    p.add_argument("--video",action="store_true")
    p.add_argument("--scene",action="store_true",help="作品の動画カット・カメラ・背景を使用")
    p.add_argument("--seconds",type=float,default=3.,help="下見動画の秒数")
    p.add_argument("--timeline",type=float,help="生理計算の再生開始秒。省略時は最終状態から描画")
    p.add_argument("--rate",type=float,default=1.,help="映像1秒あたりの生理時間")
    args = p.parse_args(argv)
    if args.gui:
        from .desk import open_desk
        return open_desk(args.project)
    if args.check:
        print(json.dumps(simulate({"phases":[{"seconds":10}]}).summary()))
        return
    if not args.project and (args.video or args.scene or args.symbol):
        p.error("描画には作品フォルダが必要です")
    if not (.5<=args.seconds<=60
            and 256<=args.size<=4096 and args.size%2==0 and .06<=args.framing<=2
            and -360<=args.yaw<=360 and 0<args.rate<=7200 and args.seed>=0):
        p.error("描画条件が範囲外です。サイズは256〜4096の偶数")
    settings = (json.loads(args.config.read_text("utf-8-sig")) if args.config else
                json.loads(json.dumps(PRESETS[args.preset])))
    for category,cls in (("climate",Climate),("art",Art),("physics",Physics)):
        for key in cls.__annotations__:
            if getattr(args,key) is not None:
                settings.setdefault(category,{})[key] = getattr(args,key)
    if args.minutes is not None:
        settings["phases"] = [dict(seconds=args.minutes*60)]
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
    body = simulate(settings)
    args.style = body.track.points[0].style
    if args.timeline is not None and not 0<=args.timeline<=body.time:
        p.error("再生開始秒が計算範囲外です")
    out = args.out or Path("work/Sweat")/datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    save(body,out,settings)
    result = dict(body.summary(),library="pythermalcomfort 4.9.1 + CoolProp 7.2.0",
                  physics=vars(body.physics),output=str(out),options=vars(args))
    if args.project:
        from .render import render
        result.update(render(args,body,out))
        if result.get("credit"):
            (out/"CREDITS.txt").write_text(result["credit"]+"\n","utf8")
    data = json.dumps(result,ensure_ascii=False,indent=2,default=str,allow_nan=False)
    (out/"summary.json").write_text(data,"utf8")
    print(data)


if __name__=="__main__":
    main()
